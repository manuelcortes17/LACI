"""Process real Sentinel-2 chips in batches: Prithvi (NumPy) -> attention graph
descriptors (igraph) -> k-means classes -> 14 landscape metrics.
usage: python python/analysis_run/step_a_bundle.py data/chips/chips_00.bin [start end]"""
from pathlib import Path as _Path
ROOT = _Path(__file__).resolve().parents[2]   # repository root
import sys, glob, os, json, numpy as np, pandas as pd, rasterio
from rasterio.windows import from_bounds
from sklearn.cluster import KMeans
sys.path.insert(0, os.path.dirname(__file__))
from prithvi_np import PrithviNP, MEAN, STD
from laci_core import descriptors, landscape_metrics

import struct
bfile = sys.argv[1]; A0 = int(sys.argv[2]) if len(sys.argv)>2 else 0; A1 = int(sys.argv[3]) if len(sys.argv)>3 else 10**9
OUT = str(ROOT/"results"); os.makedirs(OUT + "/attn", exist_ok=True)
NC, W, X0, Y0 = 57, 2240, 200000, 1500000
model = PrithviNP(str(ROOT/"data/prithvi/Prithvi_EO_V2_tiny_TL.pt"))

def chips():
    d = open(bfile, "rb").read(); p = 0; n = 0
    while p < len(d):
        i, L = struct.unpack("<ii", d[p:p+8]); p += 8
        if A0 <= n < A1:
            with rasterio.MemoryFile(d[p:p+L]) as m, m.open() as src:
                yield i, src.read().astype(np.float32)
        p += L; n += 1

rows = []
for i, x in chips():
    ok = x is not None and x.shape == (6, 224, 224) and not (x == -9999).any()
    rec = dict(slot=i, retained=bool(ok))
    if ok:
        emb, am, al = model.forward((x - MEAN[:, None, None]) / STD[:, None, None])
        np.save(f"{OUT}/attn/{i:04d}_mean.npy", am.astype(np.float32))
        rec.update({f"e{j+1:03d}": float(v) for j, v in enumerate(emb)})
        rec.update(descriptors(am, 8))
        v = x.reshape(6, -1).T
        km = KMeans(6, n_init=3, random_state=42).fit(v)
        rec.update(landscape_metrics(km.labels_.reshape(224, 224)))
        rec.update({f"refl_{b}": float(np.median(x[k])) for k, b in enumerate(["B2","B3","B4","B8","B11","B12"])})
    rows.append(rec)
pd.DataFrame(rows).to_csv(f"{OUT}/part_{os.path.basename(bfile)}_{A0}.csv", index=False)
print(f"done {bfile}: retained {sum(r['retained'] for r in rows)}/{len(rows)}")
