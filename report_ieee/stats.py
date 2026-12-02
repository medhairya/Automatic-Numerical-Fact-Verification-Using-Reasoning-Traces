import json, os, numpy as np, sys
sys.stdout.reconfigure(encoding="utf-8")
P = r"e:/Projects/Automatic Numerical Fact Verification Using Reasoning Traces/task 2/data"
F = {"English": ["train.json","validation.json","test.json"],
     "Arabic": ["clef2026_gpt4_o_mini_train_arabic.json","clef2026_gpt4_o_mini_val_arabic.json","clef_arabic_test_gold_labels-final.json"],
     "Spanish": ["spanish_train.json","spanish_val.json","clef_spanish_test_final_with_gold_labels.json"]}
out = {}
for lang, fs in F.items():
    for split, fn in zip(["train","val","test"], fs):
        try: d = json.load(open(os.path.join(P, lang, fn), encoding="utf-8"))
        except Exception as e: print(lang, split, "ERR", e); continue
        lab = [str(it.get("label", it.get("Label"))) for it in d]
        V = [[str(x) for x in it["Verdict_list"][:20]] for it in d]
        nev = [len(it.get("evidences") or []) for it in d]
        evw = [sum(len(str(e).split()) for e in (it.get("evidences") or [])) for it in d]
        acc = np.mean([np.mean([x == g for x in v]) for v, g in zip(V, lab) if v])
        maj = []; una = []; una_ok = []; zero = []; unaT=[]; unaT_ok=[]
        for v, g in zip(V, lab):
            c = {k: v.count(k) for k in set(v)}; m = max(c, key=c.get); maj.append(m == g)
            u = len(c) == 1; una.append(u)
            if u: una_ok.append(m == g)
            if u and m == "True": unaT_ok.append(g == "True")
            zero.append(g not in v)
        conf_zero = np.mean([g not in v for v, g in zip(V, lab) if g == "Conflicting"]) if "Conflicting" in lab else float("nan")
        labs = {k: lab.count(k) for k in ["True","False","Conflicting"]}
        print(f"{lang:8s} {split:5s} N={len(d):5d} {labs} ntr={np.mean([len(v) for v in V]):.1f} ev#med={np.median(nev):.0f} evw_med={np.median(evw):.0f} "
              f"trace_acc={acc:.3f} maj_acc={np.mean(maj):.3f} unanimous={np.mean(una):.3f} una_correct={np.mean(una_ok):.3f} "
              f"P(T|unaT)={np.mean(unaT_ok) if unaT_ok else float('nan'):.3f} zero_correct={np.mean(zero):.3f} conf_zero={conf_zero:.3f} uniq_claims={len(set(it['claim'].strip() for it in d))}")
