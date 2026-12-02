"""Trace budget vs evidence depth / diversity, and a per-claim budget predicted before any trace is generated.

Everything here uses the vote family (plurality of the traces read, label classes of train only) and dataset order.
Part A  descriptive, test split: claims split into thirds by
          evidence depth      total words over all evidence snippets
          evidence diversity  1 - mean pairwise Jaccard of the snippets' word sets (claims with < 2 snippets: own group)
        per group: vote Macro-F1 at K = 1, 3, 5, 10, 20, mean oracle budget (first K after which the vote never changes),
        share of claims that need more than 1 trace, and mean traces read by Beta stopping (t = 0.95).
Part B  budget predictor: logistic regression on pre-generation features only (number of snippets, log evidence words,
        diversity, log claim words, number of numbers in the claim), trained on train + validation to predict
        "hard" = oracle budget > 1. Policy: the fraction q of test claims with the highest predicted risk read 20 traces,
        the rest read 3. Compared at equal average cost with (i) the same split chosen at random (mean of 50 draws)
        and (ii) fixed K. Also AUROC of the predictor for "hard" on test.
Outputs: results/trace_budget_evidence_groups.csv, results/trace_budget_predictor.csv
"""
import json, os, re, numpy as np, pandas as pd, warnings
from scipy.special import betainc
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERD = ["False", "True", "Conflicting"]; VL = {c: i for i, c in enumerate(VERD)}; T = 20
FILES = {"english": ("English", ["train.json", "validation.json", "test.json"]),
         "arabic": ("Arabic", ["clef2026_gpt4_o_mini_train_arabic.json", "clef2026_gpt4_o_mini_val_arabic.json", "clef_arabic_test_gold_labels-final.json"]),
         "spanish": ("Spanish", ["spanish_train.json", "spanish_val.json", "clef_spanish_test_final_with_gold_labels.json"])}
LOW_K, HIGH_K = 3, 20; QS = [0.1, 0.2, 0.3, 0.4, 0.5]; NUM = re.compile(r"\d[\d.,]*")

def load_json(path):
    s = open(path, encoding="utf-8").read()
    try: return json.loads(s)
    except json.JSONDecodeError:   # English train.json: one entry lost its '"Reasoning_traces": [' key
        return json.loads(re.sub(r'\{\s*\nx?(\s+)"(?![A-Za-z_]+"\s*:)', r'{\n        "Reasoning_traces": [\n\1"', s))

def f1(y, p, nc):
    cm = np.bincount(y * nc + p, minlength=nc * nc).reshape(nc, nc); tp = np.diag(cm); d = cm.sum(0) + cm.sum(1)
    return float(np.mean(np.where(d > 0, 2 * tp / np.maximum(d, 1), 0.0)))

def split_data(items, cls_v):
    N = len(items); verd = np.full((N, T), -1); n = np.zeros(N, int)
    for r, it in enumerate(items):
        v = [VL.get(x, -1) for x in it["Verdict_list"][:T]]; verd[r, :len(v)] = v; n[r] = len(v)
    cnt = np.cumsum(verd[:, :, None] == np.array(cls_v)[None, None, :], 1)            # votes for the label classes
    lead = cnt.argmax(2); s = np.sort(cnt, 2); a, b = s[:, :, -1], s[:, :, -2]
    final = lead[np.arange(N), np.maximum(n, 1) - 1]
    ks = np.arange(1, T + 1)[None, :]
    oracle = np.where((lead != final[:, None]) & (ks <= n[:, None]), ks, 0).max(1) + 1
    conf = 1 - betainc(a + 1.0, b + 1.0, 0.5); c = (conf > 0.95) & (ks <= n[:, None])
    beta = np.where(c.any(1), c.argmax(1) + 1, n)
    feats = []
    for it in items:
        ev = [str(e) for e in (it.get("evidences") or []) if str(e).strip()]; w = [set(e.lower().split()) for e in ev]
        jac = [len(w[i] & w[j]) / max(len(w[i] | w[j]), 1) for i in range(len(w)) for j in range(i + 1, len(w))]
        feats.append([len(ev), np.log1p(sum(len(e.split()) for e in ev)), (1 - np.mean(jac)) if jac else np.nan,
                      np.log1p(len(str(it["claim"]).split())), len(NUM.findall(str(it["claim"])))])
    return dict(lead=lead, oracle=oracle, beta=beta, n=n, X=np.array(feats, float),
                evw=np.array([sum(len(str(e).split()) for e in (it.get("evidences") or [])) for it in items]))

def run(lang, G, PR):
    folder, files = FILES[lang]; S = [load_json(os.path.join(P, "task 2", "data", folder, f)) for f in files]
    lab = lambda it: str(it.get("label", it.get("Label")))
    classes = [c for c in VERD if c in {lab(it) for it in S[0]}]; nc = len(classes); cls_v = [VL[c] for c in classes]
    D = [split_data(s, cls_v) for s in S]; y = [np.array([classes.index(lab(it)) for it in s]) for s in S]
    te, yt = D[2], y[2]; N = len(yt)
    print(f"\n== {lang}: test {N} claims | classes {classes} | test evidence words median {np.median(te['evw']):.0f} "
          f"vs train {np.median(D[0]['evw']):.0f} | test snippets mean {te['X'][:, 0].mean():.1f} vs train {D[0]['X'][:, 0].mean():.1f}")
    # ---- Part A: groups ----
    div = te["X"][:, 2]; depth = te["evw"]
    groupings = [("evidence depth (words)", depth, np.ones(N, bool)), ("evidence diversity", div, ~np.isnan(div))]
    for name, val, ok in groupings:
        cuts = np.quantile(val[ok], [1 / 3, 2 / 3])
        grp = np.where(~ok, "fewer than 2 snippets", np.where(val <= cuts[0], "low", np.where(val <= cuts[1], "middle", "high")))
        for g in ["low", "middle", "high", "fewer than 2 snippets"]:
            m = grp == g
            if m.sum() < 20: continue
            rng_ = (val[m].min(), val[m].max()) if g != "fewer than 2 snippets" else (np.nan, np.nan)
            row = {"language": lang, "grouping": name, "group": g, "n_claims": int(m.sum()), "range_lo": rng_[0], "range_hi": rng_[1]}
            for K in [1, 3, 5, 10, 20]: row[f"f1_K{K}"] = f1(yt[m], te["lead"][m, K - 1], nc)
            row.update(oracle_mean=te["oracle"][m].mean(), share_need_gt1=(te["oracle"][m] > 1).mean(), beta95_mean=te["beta"][m].mean(),
                       acc_K20=float(np.mean(te["lead"][m, -1] == yt[m])))
            G.append(row)
    # ---- Part B: predictor ----
    Xtr = np.vstack([D[0]["X"], D[1]["X"]]); htr = np.r_[D[0]["oracle"], D[1]["oracle"]] > 1
    fill = np.nanmean(Xtr[:, 2]); prep = lambda X: np.c_[np.nan_to_num(X, nan=fill), np.isnan(X[:, 2])]
    sc = StandardScaler().fit(prep(Xtr)); m = LogisticRegression(max_iter=3000, class_weight="balanced").fit(sc.transform(prep(Xtr)), htr)
    risk = m.predict_proba(sc.transform(prep(te["X"])))[:, 1]; hard = te["oracle"] > 1
    auc = roc_auc_score(hard, risk) if 0 < hard.mean() < 1 else np.nan
    print(f"   hard (oracle > 1): train {htr.mean():.3f} | test {hard.mean():.3f} | predictor AUROC on test {auc:.3f}")
    rng = np.random.default_rng(0); f20 = f1(yt, te["lead"][:, -1], nc)
    for q in QS:
        k_hard = int(round(q * N)); order = np.argsort(-risk, kind="stable")
        Kp = np.full(N, LOW_K); Kp[order[:k_hard]] = HIGH_K
        fp = f1(yt, te["lead"][np.arange(N), Kp - 1], nc)
        fr = np.mean([f1(yt, te["lead"][np.arange(N), np.where(np.isin(np.arange(N), rng.choice(N, k_hard, replace=False)), HIGH_K, LOW_K) - 1], nc) for _ in range(50)])
        cost = Kp.mean(); kf = int(round(cost)); ff = f1(yt, te["lead"][:, kf - 1], nc)
        PR.append({"language": lang, "q_hard": q, "mean_traces": cost, "f1_predicted_budget": fp, "f1_random_budget": fr,
                   "fixed_K_same_cost": kf, "f1_fixed_K": ff, "f1_all20": f20, "auroc_hard": auc,
                   "hard_share_test": hard.mean(), "hard_share_train": htr.mean(),
                   "recall_of_hard": float(hard[order[:k_hard]].sum() / max(hard.sum(), 1))})

if __name__ == "__main__":
    G, PR = [], []
    for lang in FILES: run(lang, G, PR)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    G, PR = pd.DataFrame(G), pd.DataFrame(PR)
    G.to_csv(os.path.join(P, "results", "trace_budget_evidence_groups.csv"), index=False)
    PR.to_csv(os.path.join(P, "results", "trace_budget_predictor.csv"), index=False)
    print(G.round(3).to_string(index=False)); print(PR.round(4).to_string(index=False))
