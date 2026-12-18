"""Refresh results/report/data.json for the partial-results artifact: Phase 3 runs and the SFT-resume curves.
Phase 1 / parity entries already in data.json are kept.

    python3 results/report/build_data.py && render (see render.sh)
"""
import glob, json, os, re
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
D = json.load(open(f"{HERE}/data.json"))

def summ(s, ks):
    return {"passk": [s["passk"][str(k)] for k in ks], "coverage": s["coverage"], "kl": s["kl_uniform"],
            "distinct": s["distinct"], "eff": s["eff_solutions"]}

D["phase3"] = {}
for t in ["sat", "subset", "latin", "queens"]:
    runs = sorted(glob.glob(f"{ROOT}/results/phase3_{t}/*_s[0-9].json"))
    meth, base, ks = {}, None, None
    for f in runs:
        m, s = re.match(r"(.+)_s(\d)\.json", os.path.basename(f)).groups()
        d = json.load(open(f))
        ks = ks or [k for k in d["ks"]]
        base = base or summ(d["base"]["heldout"]["summary"], ks)
        meth.setdefault(m, {})[int(s)] = summ(d["rl"]["heldout"]["summary"], ks)
    D["phase3"][t] = {"ks": ks, "base": base, "methods": {m: [v[i] for i in sorted(v)] for m, v in meth.items()}}

for t in ["subset", "latin"]:
    log = f"{ROOT}/tiny-passk-tasks/runs/{t}/resume_gpu.log"
    pts = [json.loads(l) for l in open(log) if l.startswith("{")]
    D[f"sft_{t}"]["new"] = [[p["step"], p["pass1"]] for p in pts]
json.dump(D, open(f"{HERE}/data.json", "w"))
print({t: {m: len(v) for m, v in x["methods"].items()} for t, x in D["phase3"].items()})
