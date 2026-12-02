"""Does attention-derived structure add discrimination beyond host availability?
(1) incremental value: logistic models host vs host+metric, spatial-block CV (1-degree
blocks, 5 folds x 20 reps) and likelihood-ratio tests; (2) host-matched pseudo-absences."""
from pathlib import Path as _Path
ROOT = _Path(__file__).resolve().parents[2]   # repository root
import json, glob, numpy as np, pandas as pd, sys
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(_Path(__file__).parent)); from laci_core import z01
R = str(ROOT/"results")
D = pd.read_csv(f"{R}/windows_results.csv")
D["ATT"] = z01(0.4*z01(D.spectral_gap) - 0.3*z01(D.modularity) + 0.3*z01(D.edge_betweenness))  # attention-only LACI
D["lh"] = np.log1p(D.host_ha)
CL = ["SHDI","ED","CONTAG","MESH","AI","COHESION","LPI","IJI"]
def zs(v): v = np.asarray(v, float); return (v - np.nanmean(v))/np.nanstd(v)
def blocks(df):
    b = (np.floor(df.longitude).astype(int)).astype(str)+"_"+(np.floor(df.latitude).astype(int)).astype(str)
    ub = b.unique(); pf = df.groupby(b).y.mean()[ub]; return b.values, list(ub[np.argsort(pf.values, kind="stable")])
def cv_auc(df, feats, reps=20):
    X = np.column_stack([zs(df[f]) for f in feats]); y = df.y.values; b, order0 = blocks(df); out = []
    for rep in range(1, reps+1):
        rs = np.random.RandomState(100+rep); o = list(order0)
        for i in range(0, len(o)-1, 2):
            if rs.rand() < .5: o[i], o[i+1] = o[i+1], o[i]
        fm = {k: j % 5 for j, k in enumerate(o)}; f = np.array([fm[k] for k in b])
        for k in range(5):
            te, tr = f == k, f != k
            if len(set(y[te])) < 2 or len(set(y[tr])) < 2: continue
            m = LogisticRegression(max_iter=2000).fit(X[tr], y[tr]); out.append(roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]))
    return float(np.mean(out)), float(np.std(out))
def lrt(df, base, extra):
    y = df.y.values
    def ll(feats):
        X = np.column_stack([zs(df[f]) for f in feats]); m = LogisticRegression(C=1e6, max_iter=5000).fit(X, y)
        p = np.clip(m.predict_proba(X)[:, 1], 1e-12, 1-1e-12); return np.sum(y*np.log(p)+(1-y)*np.log(1-p))
    s = 2*(ll(base+extra)-ll(base)); return float(s), float(stats.chi2.sf(s, len(extra)))
out = {}
for name, df in [("random_PA", D[D.type != "pseudo_absence_matched"]), ("matched_PA", D[D.type != "pseudo_absence"])]:
    df = df.reset_index(drop=True)
    if (df.y == 0).sum() < 30: continue
    res = {"n_presence": int(df.y.sum()), "n_pa": int((df.y == 0).sum()),
           "host_pa_median": float(df.host_ha[df.y == 0].median()), "host_pres_median": float(df.host_ha[df.y == 1].median())}
    res["auc_univariate"] = {m: round(max(roc_auc_score(df.y, df[m]), 1-roc_auc_score(df.y, df[m])), 3) for m in ["LACI","ATT","host_ha"]+CL}
    res["cv_host"] = cv_auc(df, ["lh"])
    res["cv_host_plus"] = {m: cv_auc(df, ["lh", m]) for m in ["ATT"]+CL}
    res["lrt_host_plus"] = {m: lrt(df, ["lh"], [m]) for m in ["ATT"]+CL}
    out[name] = res
json.dump(out, open(f"{R}/incremental.json", "w"), indent=1)
for k, v in out.items():
    print(k, {a: v[a] for a in ["n_presence","n_pa","host_pa_median","host_pres_median"]})
    print("  univariate", v["auc_univariate"]); print("  host-only CV", v["cv_host"])
    print("  host+metric CV", {m: round(a[0], 3) for m, a in v["cv_host_plus"].items()})
    print("  LRT p", {m: f"{a[1]:.1e}" for m, a in v["lrt_host_plus"].items()})
