"""Evaluation on the real windows (mirror of R/05 LACI + R/07_evaluation.R)."""
from pathlib import Path as _Path
ROOT = _Path(__file__).resolve().parents[2]   # repository root
import glob, json, numpy as np, pandas as pd, geopandas as gpd, rasterio
from scipy import stats
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
import sys; sys.path.insert(0, str(_Path(__file__).parent))
from laci_core import z01

WS = str(ROOT/"data")
R = str(ROOT/"results")
CL = ["TA","NP","PD","LPI","ED","AREA_MN","SHDI","SHEI","CONTAG","IJI","AI","COHESION","DIVISION","MESH"]
LEAD = ["LACI","SHDI","ED","CONTAG","MESH","AI"]
win = pd.read_csv(f"{WS}/derived/windows_utm18_slots.csv")
D = pd.read_csv(f"{WS}/derived/window_features_embeddings.csv.gz").sort_values("slot").drop_duplicates("slot")
_m = pd.read_csv(f"{R}/matched_pa.csv")[["slot","window_id","longitude","latitude","type","cx10","cy10"]]
win = pd.concat([win, _m], ignore_index=True)
D = win.merge(D, on="slot"); D = D[D.retained].reset_index(drop=True)
with rasterio.open(f"{WS}/host/solanaceae_host_total.tif") as s:
    D["host_ha"] = np.maximum([v[0] for v in s.sample(zip(D.longitude, D.latitude))], 0)
with rasterio.open(f"{WS}/host/solanaceae_hosts_stack.tif") as s:
    hs = np.array([v for v in s.sample(zip(D.longitude, D.latitude))]); hnames = list(s.descriptions)
for j, n in enumerate(hnames): D[f"h_{n}"] = hs[:, j]

def laci(df, w=(0.4, -0.3, 0.3), host=True):
    hw = np.log1p(df.host_ha) if host else 1.0
    raw = w[0]*z01(df.spectral_gap*hw) + w[1]*z01(df.modularity*hw) + w[2]*z01(df.edge_betweenness*hw)
    return z01(raw)
D["LACI"] = laci(D)
D["presence"] = (D.type == "presence").astype(int)
DM = D[D.type == "pseudo_absence_matched"].copy(); D = D[D.type != "pseudo_absence_matched"].reset_index(drop=True)
D["LACI"] = laci(D); DM["y"] = 0; DM["density"] = 0
occ = pd.read_csv(f"{WS}/occurrences/Bactericera_cockerelli_Colombia_consolidated.csv")
om = gpd.GeoSeries(gpd.points_from_xy(occ.longitude, occ.latitude), crs=4326).to_crs(3116)
wm = gpd.GeoSeries(gpd.points_from_xy(D.longitude, D.latitude), crs=4326).to_crs(3116)
T = cKDTree(np.c_[om.x, om.y]); XY = np.c_[wm.x, wm.y]
D["density"] = [len(v) for v in T.query_ball_point(XY, 5000)]
D["density_z"] = (D.density - D.density.mean()) / D.density.std()
D["y"] = (D.density > 0).astype(int)
res = {"n_windows": int(len(D)), "n_presence": int(D.presence.sum()), "n_pseudo": int((1-D.presence).sum()),
       "y_equals_presence": bool((D.y == D.presence).all())}

# DeLong AUC + CI
def delong(y, s):
    pos, neg = s[y == 1], s[y == 0]; m, n = len(pos), len(neg)
    a = roc_auc_score(y, s)
    if a < 0.5: pos, neg, a = -pos, -neg, 1 - a
    V10 = np.array([(np.sum(p > neg) + 0.5*np.sum(p == neg)) / n for p in pos])
    V01 = np.array([(np.sum(pos > q) + 0.5*np.sum(pos == q)) / m for q in neg])
    se = np.sqrt(V10.var(ddof=1)/m + V01.var(ddof=1)/n)
    return a, a - 1.96*se, a + 1.96*se, V10, V01
def delong_paired(y, s1, s2):
    a1, _, _, X1, Y1 = delong(y, s1); a2, _, _, X2, Y2 = delong(y, s2)
    m, n = len(X1), len(Y1)
    S10 = np.cov(np.vstack([X1, X2])); S01 = np.cov(np.vstack([Y1, Y2]))
    var = (S10[0,0]+S10[1,1]-2*S10[0,1])/m + (S01[0,0]+S01[1,1]-2*S01[0,1])/n
    z = (a1-a2)/np.sqrt(var); return a1-a2, 2*(1-stats.norm.cdf(abs(z)))

P = D[D.presence == 1]
sp = []
for m in CL:
    r, p = stats.spearmanr(P.LACI, P[m], nan_policy="omit"); sp.append((m, r, p))
sp = pd.DataFrame(sp, columns=["metric","rho","p"]); sp["p_bonf"] = np.minimum(sp.p*len(CL), 1); sp["abs"] = sp.rho.abs()
sp = sp.sort_values("abs", ascending=False)
roc = []
for m in ["LACI"] + CL:
    s = D[m].values.astype(float); ok = np.isfinite(s)
    a, lo, hi, _, _ = delong(D.y.values[ok], s[ok])
    sgn = 1 if roc_auc_score(D.y.values[ok], s[ok]) >= 0.5 else -1
    roc.append((m, a, lo, hi, average_precision_score(D.y.values[ok], sgn*s[ok]),
                abs(stats.spearmanr(s[ok], D.density_z.values[ok])[0])))
roc = pd.DataFrame(roc, columns=["metric","AUC","lo","hi","AP","abs_rho_target"]).sort_values("AUC", ascending=False)
best = roc[roc.metric != "LACI"].iloc[0].metric
okb = np.isfinite(D[best].values)
dl = delong_paired(D.y.values[okb], D.LACI.values[okb], D[best].values[okb])
res["delong_vs_best"] = {"best": best, "diff": dl[0], "p": dl[1]}

Xrf = D[["LACI"] + CL].fillna(D[["LACI"] + CL].median())
rf = RandomForestClassifier(1000, random_state=2024, n_jobs=-1, oob_score=True).fit(Xrf, D.presence)
pi = permutation_importance(rf, Xrf, D.presence, n_repeats=5, random_state=2024, n_jobs=-1)
imp = pd.Series(np.maximum(pi.importances_mean, 0), index=Xrf.columns); imp = (imp/imp.sum()).sort_values(ascending=False)
res["rf_oob"] = rf.oob_score_

D["q"] = pd.qcut(D.LACI, 5, labels=False)
quint = D.groupby("q").y.mean()

# random vs spatial-block CV
def auc_fold(s, y, tr, te):
    if len(set(y[te])) < 2 or len(set(y[tr])) < 2: return np.nan
    s = s if roc_auc_score(y[tr], s[tr]) >= 0.5 else -s
    return roc_auc_score(y[te], s[te])
D["block"] = (np.floor(D.longitude).astype(int)).astype(str) + "_" + (np.floor(D.latitude).astype(int)).astype(str)
blocks = D.block.unique(); pf = D.groupby("block").y.mean()[blocks]; order0 = list(blocks[np.argsort(pf.values, kind="stable")])
cv = []
for rep in range(1, 21):
    rs = np.random.RandomState(200+rep); fr = rs.permutation(np.resize(np.arange(5), len(D)))
    rs = np.random.RandomState(100+rep); ordv = list(order0)
    for i in range(0, len(ordv)-1, 2):
        if rs.rand() < 0.5: ordv[i], ordv[i+1] = ordv[i+1], ordv[i]
    fmap = {b: k % 5 for k, b in enumerate(ordv)}; fb = D.block.map(fmap).values
    for k in range(5):
        for m in LEAD:
            s = D[m].values.astype(float); y = D.y.values
            cv.append((rep, k, m, auc_fold(s, y, fr != k, fr == k), auc_fold(s, y, fb != k, fb == k)))
cv = pd.DataFrame(cv, columns=["rep","fold","metric","random","block"])
cvs = cv.groupby("metric").agg(random_mean=("random","mean"), random_sd=("random","std"), block_mean=("block","mean"),
      block_sd=("block","std"), block_lo=("block", lambda v: np.nanpercentile(v, 2.5)), block_hi=("block", lambda v: np.nanpercentile(v, 97.5)),
      n_block_folds=("block", lambda v: int(np.isfinite(v).sum()))).reindex(LEAD)
res["n_blocks"] = int(len(blocks))

# Moran's I (presence windows, inverse distance within 20 km, row-standardised, 999 permutations)
pxy = XY[D.presence.values == 1]; tr = cKDTree(pxy); pairs = tr.query_pairs(20000, output_type="ndarray")
d = np.linalg.norm(pxy[pairs[:,0]] - pxy[pairs[:,1]], axis=1); wgt = 1/np.maximum(d, 1)
n = len(pxy); rowsum = np.bincount(pairs[:,0], wgt, n) + np.bincount(pairs[:,1], wgt, n)
def moran(x):
    z = x - x.mean(); w_ij = wgt / np.where(rowsum[pairs[:,0]] > 0, rowsum[pairs[:,0]], 1); w_ji = wgt / np.where(rowsum[pairs[:,1]] > 0, rowsum[pairs[:,1]], 1)
    num = np.sum(w_ij*z[pairs[:,0]]*z[pairs[:,1]] + w_ji*z[pairs[:,1]]*z[pairs[:,0]])
    S0 = np.sum(w_ij) + np.sum(w_ji); return n/S0*num/np.sum(z**2)
mor = {}
rs = np.random.RandomState(1)
for m in LEAD:
    x = P[m].values.astype(float); x = np.where(np.isfinite(x), x, np.nanmedian(x)); I = moran(x)
    perm = [moran(rs.permutation(x)) for _ in range(199)]
    mor[m] = (I, (1+np.sum(np.array(perm) >= I))/200)

E = P[[c for c in P.columns if c.startswith("e") and c[1:].isdigit()]].values
Zs = (E - E.mean(0)) / E.std(0); cl = fcluster(linkage(Zs, "ward"), 5, "maxclust")
kw = stats.kruskal(*[P.LACI.values[cl == k] for k in range(1, 6)])
ward = pd.DataFrame({"mode": cl, "LACI": P.LACI.values}).groupby("mode").LACI.agg(["count","median"])

# departments
dep = gpd.read_file(f"{WS}/boundaries/Departamentos2010WGS84.shp").to_crs(3116)
pg = gpd.GeoDataFrame(P[["slot"]], geometry=gpd.points_from_xy(P.longitude, P.latitude), crs=4326).to_crs(3116)
P = P.assign(dept=gpd.sjoin_nearest(pg, dep[["DEPARTAMEN","geometry"]]).groupby(level=0).DEPARTAMEN.first().values)
deprho = {k: (int(len(g)), float(stats.spearmanr(g.LACI, g.SHDI)[0]) if len(g) >= 30 else None) for k, g in P.groupby("dept")}

# host table (windows whose centre cell is occupied by each host)
host = {n: (int((D[f"h_{n}"] > 0).sum()), float(D.LACI[D[f"h_{n}"] > 0].mean()) if (D[f"h_{n}"] > 0).any() else None,
            float(D.LACI[D[f"h_{n}"] > 0].median()) if (D[f"h_{n}"] > 0).any() else None) for n in hnames}

# descriptor distributions (presence windows)
desc = P[["spectral_gap","modularity","edge_betweenness","strength_mean","clustering_w","n_communities","link_density"]].describe(percentiles=[.5]).T[["50%","min","max"]]

# sensitivity
def auc_l(v): return roc_auc_score(D.y, v)
base = auc_l(D.LACI)
sens = {"weights_spectral_0_1": [], "host_off": auc_l(laci(D, host=False))}
for ws in np.linspace(0, 1, 11):
    rest = 1 - ws; sens["weights_spectral_0_1"].append((round(ws,1), auc_l(laci(D, (ws, -0.5*rest, 0.5*rest)))))
best_classic_auc = roc[roc.metric != "LACI"].AUC.max()
# bootstrap of LACI normalisation (200 resamples)
rs = np.random.RandomState(7); boot = []
for b in range(200):
    idx = rs.choice(len(D), len(D), replace=True); sub = D.iloc[idx]
    hw = np.log1p(D.host_ha)
    def zz(v, ref): lo, hi = ref.min(), ref.max(); return np.clip((v-lo)/(hi-lo), 0, 1)
    raw = 0.4*zz(D.spectral_gap*hw, sub.spectral_gap*np.log1p(sub.host_ha)) - 0.3*zz(D.modularity*hw, sub.modularity*np.log1p(sub.host_ha)) + 0.3*zz(D.edge_betweenness*hw, sub.edge_betweenness*np.log1p(sub.host_ha))
    boot.append(stats.spearmanr(raw, D.LACI)[0])
boot = np.array(boot)

out = dict(res=res, spearman=sp.to_dict("records"), roc=roc.to_dict("records"), rf_importance=imp.round(4).to_dict(),
           quintiles=quint.round(3).to_dict(), cv=cvs.round(3).reset_index().to_dict("records"),
           moran={k: [round(v[0],3), round(v[1],4)] for k, v in mor.items()},
           ward={"kruskal_p": float(kw.pvalue), "modes": ward.round(3).reset_index().to_dict("records")},
           dept_rho=deprho, host=host, descriptors=desc.round(4).reset_index().to_dict("records"),
           sensitivity={"base_auc": base, "host_off": sens["host_off"], "weights": sens["weights_spectral_0_1"],
                        "best_classic_auc": best_classic_auc},
           bootstrap={"median_rho": float(np.median(boot)), "p05": float(np.percentile(boot,5)), "share_rho_ge_0.9": float((boot>=0.9).mean())})
json.dump(out, open(f"{R}/results.json","w"), indent=1, default=float)
_all = pd.concat([D, DM], ignore_index=True)
_all.drop(columns=[c for c in _all.columns if c.startswith("e") and c[1:].isdigit()]).to_csv(f"{R}/windows_results.csv", index=False)
pd.DataFrame(E, index=P.slot).to_csv(f"{R}/embeddings_presence.csv")
print(json.dumps({k: out[k] for k in ["res","roc","cv","moran","rf_importance"]}, indent=0, default=float)[:3500])

# ---- extra outputs for figures: k-sensitivity, bootstrap envelope, spatial-block JSON ----
from laci_core import descriptors as _desc
import os
sens_k = []
for k in [4, 6, 8, 12, 16, 20]:
    if k == 8: sens_k.append((8, float(base))); continue
    fk = f"{R}/desc_k{k}.csv"
    if not os.path.exists(fk): continue
    T = D[["slot","host_ha"]].merge(pd.read_csv(fk), on="slot")
    sens_k.append((k, float(roc_auc_score(D.y, laci(T)))))
out["sens_k"] = sens_k
# bootstrap envelope per presence window (200 resamples of the normalisation set)
rs = np.random.RandomState(7); hw = np.log1p(D.host_ha.values); Bm = []
cols3 = [("spectral_gap",0.4),("modularity",-0.3),("edge_betweenness",0.3)]
for b in range(200):
    idx = rs.choice(len(D), len(D), replace=True); raw = 0
    for c, w in cols3:
        v = D[c].values*hw; ref = v[idx]; raw = raw + w*np.clip((v-ref.min())/(ref.max()-ref.min()), 0, 1)
    Bm.append(raw)
Bm = np.array(Bm); Bm = (Bm - Bm.min(1, keepdims=True))/(Bm.max(1, keepdims=True)-Bm.min(1, keepdims=True))
pm = D.presence.values == 1
env = pd.DataFrame({"mean": Bm[:, pm].mean(0), "sd": Bm[:, pm].std(0)}).sort_values("mean").reset_index(drop=True)
env.to_csv(f"{R}/bootstrap_envelope.csv", index=False)
rk = [stats.spearmanr(Bm[b, pm], D.LACI.values[pm])[0] for b in range(200)]
out["bootstrap"]["rank_rho_presence_median"] = float(np.median(rk)); out["bootstrap"]["share_rank_rho_ge_0.95"] = float(np.mean(np.array(rk) >= 0.95))
sb = {"meta": {"n_blocks": res["n_blocks"], "k_folds": 5, "reps": 20},
      "results": {r["metric"]: {"random_auc_mean": r["random_mean"], "random_auc_sd": r["random_sd"], "block_auc_mean": r["block_mean"],
                                "block_auc_sd": r["block_sd"], "block_auc_lo": r["block_lo"], "block_auc_hi": r["block_hi"]} for r in out["cv"]}}
json.dump(sb, open(f"{R}/spatial_block_results.json", "w"), indent=1, default=float)
json.dump(out, open(f"{R}/results.json", "w"), indent=1, default=float)
print("sens_k", sens_k, "boot", out["bootstrap"])
