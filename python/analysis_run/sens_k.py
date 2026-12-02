from pathlib import Path as _Path
ROOT = _Path(__file__).resolve().parents[2]   # repository root
import sys,numpy as np,pandas as pd,glob
sys.path.insert(0, str(_Path(__file__).parent)); from laci_core import descriptors, load_attention
R=str(ROOT/"results"); k=int(sys.argv[1]); a,b=int(sys.argv[2]),int(sys.argv[3])
sl=sorted(int(f.split("/")[-1][:4]) for f in glob.glob(R+"/attn/*_mean.npy"))[a:b]
rows=[]
for s in sl:
    d=descriptors(load_attention(s),k); rows.append((s,d["spectral_gap"],d["modularity"],d["edge_betweenness"]))
pd.DataFrame(rows,columns=["slot","spectral_gap","modularity","edge_betweenness"]).to_csv(f"{R}/desc_k{k}_{a}.csv",index=False); print(k,a,len(rows))
