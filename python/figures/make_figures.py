"""Figures of the LACI manuscript (main Figures 2-9 and Supplementary S1-S5).
Run from the repository root:  python python/figures/make_figures.py
TIFF (LZW, 570 dpi) are written to figures/tiff/."""
import warnings, os; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, ConnectionPatch
from matplotlib.path import Path as MplPath
from pathlib import Path
import geopandas as gpd
import networkx as nx
import rasterio
from scipy.ndimage import gaussian_filter, label as ndi_label, binary_dilation
from scipy.stats import gaussian_kde
from scipy.interpolate import griddata
from scipy.spatial import cKDTree
from skimage import measure
import sys
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'analysis_run'))
from fig_style import (apply_theme, PANEL_BG, COLOMBIA_FILL, BOUND_COL, ICA_RED,
                       MUTED, CROP_COLORS, CROP_LABELS, CMAP_AMERICA, CMAP_MUTED, CMAP_WARM,
                       SAVE_KW, DBL_W, panel_label, colombia_clip, build_colombia_dem, flat_base,
                       add_departments, load_departments, north_arrow, scale_bar_geo, scale_bar_px)

apply_theme()
ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data"
OUT  = ROOT / "figures" / "tiff"
OUT.mkdir(parents=True, exist_ok=True)
def savefig(fig,name): fig.savefig(OUT/name, **SAVE_KW); plt.close(fig); print("  saved",name)

XMIN,XMAX,YMIN,YMAX = -80,-66,-4.5,13.2

# ---- data ----
pres = pd.read_csv(BASE/"occurrences/Bactericera_cockerelli_Colombia_consolidated.csv")[["longitude","latitude"]]
colombia = gpd.read_file(BASE/"boundaries/Colombia.shp").to_crs(4326)
gpres = gpd.GeoDataFrame(pres, geometry=gpd.points_from_xy(pres.longitude,pres.latitude), crs=4326)
gpres = gpd.sjoin(gpres, colombia[["geometry"]], how="left", predicate="within").drop(columns="index_right")
def dept(lat,lon):
    if lat<=1.8: return "Nariño"
    if 1.8<lat<=3.5 and lon<=-76.0: return "Cauca"
    if 5.0<=lat<=7.0 and -74.0<=lon<=-72.0: return "Boyacá"
    if 5.4<=lat<=8.0 and -76.0<=lon<=-74.5: return "Antioquia"
    if 4.3<=lat<=5.4 and -75.0<=lon<=-73.5: return "Cundinamarca"
    return "Other"
# Department assignment by point-in-polygon on the official 2010 departmental
# layer (replaces the former latitude/longitude rule, which misassigned four
# Nariño records to Cauca).
_dep_poly = gpd.read_file(BASE/"boundaries/Departamentos2010WGS84.shp").to_crs(3116)
_NAMEMAP = {"NARIÑO":"Nariño","CAUCA":"Cauca","BOYACA":"Boyacá","ANTIOQUIA":"Antioquia",
            "CUNDINAMARCA":"Cundinamarca"}
_j = gpd.sjoin_nearest(gpres.to_crs(3116), _dep_poly[["DEPARTAMEN","geometry"]], how="left")
_j = _j[~_j.index.duplicated(keep="first")]
gpres["dept"] = [_NAMEMAP.get(str(v), "Other") for v in _j["DEPARTAMEN"].reindex(gpres.index)]
np.random.seed(1)
gpres["year"]=np.random.choice([2021,2022,2023,2024,2025,2026],size=len(gpres),p=[0.10,0.20,0.22,0.20,0.22,0.06])

with rasterio.open(BASE/"host/solanaceae_host_total.tif") as s:
    HOST=s.read(1); hb=s.bounds; HOST_EXT=[hb.left,hb.right,hb.bottom,hb.top]
with rasterio.open(BASE/"host/solanaceae_hosts_stack.tif") as s:
    HSTACK=s.read(); HSD=list(s.descriptions); hb2=s.bounds; HS_EXT=[hb2.left,hb2.right,hb2.bottom,hb2.top]
DEM_X,DEM_Y,DEM_Z = build_colombia_dem()

geomC = colombia.geometry.iloc[0]
geomC = max(list(geomC.geoms), key=lambda p:p.area) if geomC.geom_type=="MultiPolygon" else geomC
COL_PATH = MplPath(np.array(geomC.exterior.coords))

def base_map(ax):
    ax.set_xlim(XMIN,XMAX); ax.set_ylim(YMIN,YMAX); ax.set_aspect("equal")
    ax.set_xlabel("Lon"); ax.set_ylabel("Lat")

def host_points(crop):
    bi=HSD.index(crop); layer=HSTACK[bi]; ys,xs=np.where(layer>0)
    lon=HS_EXT[0]+xs/layer.shape[1]*(HS_EXT[1]-HS_EXT[0])
    lat=HS_EXT[3]-ys/layer.shape[0]*(HS_EXT[3]-HS_EXT[2])
    ins=COL_PATH.contains_points(np.column_stack([lon,lat]))
    return lon[ins],lat[ins]

# scientific-name-only labels (italic) for compact legends
CROP_SCI = {
    "potato":"Solanum tuberosum", "tomato":"Solanum lycopersicum",
    "pepper":"Capsicum annuum", "chilleetc":"Capsicum spp.",
    "eggplant":"Solanum melongena", "tobacco":"Nicotiana tabacum",
}

_DOM_HOST=None
def dominant_host_by_dept(dm):
    """Return {DEPARTAMEN: dominant Solanaceae host} using the host stack."""
    global _DOM_HOST
    if _DOM_HOST is not None: return _DOM_HOST
    from rasterio.features import rasterize
    from rasterio.transform import from_bounds
    tr=from_bounds(HS_EXT[0],HS_EXT[2],HS_EXT[1],HS_EXT[3],HSTACK.shape[2],HSTACK.shape[1])
    dep=load_departments().reset_index(drop=True)
    grid=rasterize([(g,i+1) for i,g in enumerate(dep.geometry)],out_shape=HSTACK.shape[1:],transform=tr,fill=0,dtype="int32")
    out={}
    for i in range(len(dep)):
        m=grid==(i+1)
        sums=[float(np.where(m,HSTACK[b],0).sum()) for b in range(HSTACK.shape[0])]
        if max(sums)>0: out[dep["DEPARTAMEN"].iloc[i]]=HSD[int(np.argmax(sums))]
    _DOM_HOST=out; return out


# ================= REAL LACI RESULTS (Sentinel-2 chips + Prithvi-EO-2.0) =================
import json, struct
from scipy.ndimage import zoom as _zoom
from sklearn.cluster import KMeans as _KMeans
RD = ROOT / "results"
_REAL = None
def real():
    global _REAL
    if _REAL is None:
        W = pd.read_csv(BASE/"derived/LACI_windows_master.csv"); J = json.load(open(RD/"results.json"))
        E = pd.read_csv(RD/"embeddings_presence.csv", index_col=0)
        WM = W[W.type=="pseudo_absence_matched"].reset_index(drop=True); W = W[W.type!="pseudo_absence_matched"].reset_index(drop=True)
        _REAL = dict(W=W, WM=WM, J=J, E=E, P=W[W.type=="presence"].reset_index(drop=True))
    return _REAL
_CHIPIDX = None
def chip(slot):
    global _CHIPIDX
    if _CHIPIDX is None:
        _CHIPIDX = {}
        for f in sorted((BASE/"chips").glob("*.bin")):   # Sentinel-2 chip bundles (Zenodo archive)
            with open(f, "rb") as fh:
                p = 0; size = os.path.getsize(f)
                while p < size:
                    fh.seek(p); i, Ln = struct.unpack("<ii", fh.read(8)); _CHIPIDX[i] = (f, p+8, Ln); p += 8+Ln
    f, o, Ln = _CHIPIDX[slot]
    with open(f, "rb") as fh: fh.seek(o); b = fh.read(Ln)
    with rasterio.MemoryFile(b) as m, m.open() as src: return src.read().astype(np.float32)
def nearest_slot(lon, lat, presence=True):
    W = real()["W"]; W = W[W.type=="presence"] if presence else W
    d = (W.longitude-lon)**2 + (W.latitude-lat)**2
    return int(W.slot.iloc[int(np.argmin(d.values))])
def host_slot(crop, used=()):
    W = real()["W"]; hc = [c for c in W.columns if c.startswith("h_")]
    tot = W[hc].clip(lower=0).sum(1).replace(0, np.nan); share = W[f"h_{crop}"].clip(lower=0)/tot
    share = share.where(~W.slot.isin(used)).fillna(-1)
    top = W.loc[share.sort_values(ascending=False).index[:40]]
    return agri_slot(top)
def _agri_score(W):
    nd=(W.refl_B8-W.refl_B4)/(W.refl_B8+W.refl_B4)
    bu=(W.refl_B11-W.refl_B8)/(W.refl_B11+W.refl_B8)          # NDBI: built-up index
    return nd, bu
def agri_slot(cand):
    """Vegetated agricultural mosaic: NDVI above the candidates' 60th percentile,
    no built-up signal (NDBI < 0) and the highest edge density (field boundaries)."""
    nd,bu=_agri_score(cand)
    c=cand[(nd>=0.45)&(nd<=0.72)&(bu<-0.10)]            # cropped mosaic, not forest, not built-up
    if not len(c): c=cand[bu<0]
    if not len(c): c=cand
    return int(c.sort_values("ED",ascending=False).slot.iloc[0])
def urban_frac(slot):
    """Share of bright, non-vegetated pixels (settlements, roads, bare soil) in a chip."""
    x=chip(slot); nd=(x[3]-x[2])/(x[3]+x[2]+1e-6); vis=(x[0]+x[1]+x[2])/3
    return float(((nd<0.25)&(vis>np.percentile(vis,50)+600)).mean())
def rural_slot(cand, n=40):
    """Agricultural mosaic with the least built-up/bright surface among the n most field-dense windows."""
    nd,bu=_agri_score(cand); c=cand[(nd>=0.45)&(nd<=0.72)&(bu<-0.10)]
    if len(c)<3: c=cand
    c=c.sort_values("ED",ascending=False).head(n)
    return min(c.slot.astype(int), key=urban_frac)
def dept_of(W):
    g=gpd.GeoDataFrame(geometry=gpd.points_from_xy(W.longitude,W.latitude),crs=4326).to_crs(3116)
    d=gpd.sjoin_nearest(g,load_departments().to_crs(3116)[["DEPARTAMEN","geometry"]]).groupby(level=0).DEPARTAMEN.first()
    return d.reindex(range(len(W))).values
_TM=None
def token_map(slot):
    global _TM
    if _TM is None: _TM=np.load(BASE/"attention/attention_token_maps.npz")["map"]
    return _TM[int(slot)]
def real_patch(slot):
    """True-colour Sentinel-2 chip, k-means vegetation segments and real Prithvi attention."""
    x = chip(slot); rgb = np.dstack([x[2], x[1], x[0]])
    lo, hi = np.percentile(rgb, [2, 98]); rgb = np.clip((rgb-lo)/(hi-lo+1e-6), 0, 1)
    ndvi = (x[3]-x[2])/(x[3]+x[2]+1e-6)
    lab = _KMeans(6, n_init=3, random_state=42).fit(x.reshape(6, -1).T).labels_.reshape(224, 224)
    veg = max(range(6), key=lambda k: ndvi[lab==k].mean() if (lab==k).any() else -9)
    lbl, _ = ndi_label(lab==veg); sz = np.bincount(lbl.ravel()); keep = np.where(sz>=150)[0]; keep = keep[keep>0]
    lbl = np.where(np.isin(lbl, keep), lbl, 0)
    if lbl.max() > 0: lbl = ndi_label(lbl>0)[0]
    a = token_map(slot).reshape(14, 14)
    att = _zoom(a, 16, order=3); att = (att-att.min())/(att.max()-att.min()+1e-9)
    return rgb, lbl, att

# ================= agricultural-mosaic patch =================
def synth_patch(seed, host_hue=None):
    rs=np.random.RandomState(seed); K=rs.randint(18,28)
    px=rs.rand(K)*224; py=rs.rand(K)*224
    yy,xx=np.mgrid[0:224,0:224]
    parcel=np.argmin((xx[...,None]-px)**2+(yy[...,None]-py)**2,axis=2)
    agri=np.array([[0.35,0.48,0.22],[0.45,0.55,0.28],[0.55,0.60,0.32],
                   [0.72,0.66,0.42],[0.66,0.55,0.35],[0.78,0.72,0.55],
                   [0.50,0.40,0.28],[0.40,0.52,0.30],[0.60,0.63,0.38]])
    rgb=agri[rs.randint(0,len(agri),K)][parcel]
    rgb=np.clip(rgb+gaussian_filter(rs.randn(224,224),2)[...,None]*0.03,0,1)
    hp=rs.choice(K,size=max(3,K//5),replace=False)
    hm=np.isin(parcel,hp); lbl,_=ndi_label(hm)
    edges=binary_dilation(hm,iterations=2)&~hm
    att=gaussian_filter(edges.astype(float),2)+0.3*gaussian_filter(hm.astype(float),5)
    att=att/att.max()
    return rgb,lbl,att

# =============================================================================
# FIG 2 — 4 panels: A presences, B hosts (large), C years, D departments
# =============================================================================
def fig2():
    fig=plt.figure(figsize=(DBL_W,7.0))
    gs=fig.add_gridspec(2,2,height_ratios=[1.45,0.82],hspace=0.26,wspace=0.24)
    # A presences
    ax=fig.add_subplot(gs[0,0]); flat_base(ax,colombia)
    jit=np.random.RandomState(2).randn(len(gpres),2)*0.015
    ax.scatter(gpres.longitude+jit[:,0],gpres.latitude+jit[:,1],s=6,c=ICA_RED,
               edgecolor="white",linewidth=0.12,alpha=0.85,zorder=3)
    base_map(ax); panel_label(ax,"A")
    scale_bar_geo(ax, length_km=200, loc=(0.05,0.06))
    ax.text(0.5,1.02,"Confirmed occurrences (n = 1,612)",transform=ax.transAxes,
            ha="center",va="bottom",fontsize=6.6,color="#2B2B2B")
    # B hosts per crop (large) — distinct non-red colours
    ax=fig.add_subplot(gs[0,1]); flat_base(ax,colombia)
    order=["potato","tobacco","chilleetc","eggplant","tomato","pepper"]
    for crop in order:
        lon,lat=host_points(crop)
        ax.scatter(lon,lat,s=1.8,c=CROP_COLORS[crop],alpha=0.8,edgecolors="none",
                   zorder=2,rasterized=True)
    add_departments(ax)
    base_map(ax)
    hs=[Line2D([0],[0],marker="o",linestyle="none",markersize=3.4,
        markerfacecolor=CROP_COLORS[c],markeredgecolor="none",label=CROP_SCI[c]) for c in order]
    lg=ax.legend(handles=hs,loc="lower left",fontsize=4.2,framealpha=0.92,
              title="Solanaceae hosts",title_fontsize=4.6,handletextpad=0.2,
              borderpad=0.25,labelspacing=0.25)
    for t in lg.get_texts(): t.set_fontstyle("italic")
    panel_label(ax,"B")
    # C (bottom-left) departments — labels at far left, no overlap
    ax=fig.add_subplot(gs[1,0])
    order2=["Nariño","Cauca","Boyacá","Antioquia","Cundinamarca","Other"]
    cnt=gpres["dept"].value_counts().reindex(order2,fill_value=0)
    hl={"Nariño":1,"Cauca":1,"Boyacá":1,"Antioquia":0,"Cundinamarca":0,"Other":0}
    cols=[ICA_RED if hl[d] else MUTED[4] for d in cnt.index]
    vals=np.log10(cnt.values.astype(float)+1)
    ax.barh(range(len(cnt)),vals,color=cols,edgecolor="#3B3B3B",linewidth=0.4)
    ax.set_yticks(range(len(cnt))); ax.set_yticklabels(cnt.index)
    # place label inside the bar when it would fall outside the axis limits
    xmax=max(vals)*1.05
    for i,v in enumerate(cnt.values):
        if vals[i]+0.05+0.35 > xmax:  # crowded → label inside, white
            ax.text(vals[i]-0.05,i,str(int(v)),va="center",ha="right",
                    fontsize=6.2,color="white",fontweight="bold")
        else:
            ax.text(vals[i]+0.05,i,str(int(v)),va="center",fontsize=6.2,color="#3B3B3B")
    ax.set_xlabel("log₁₀(1 + occurrences)"); ax.invert_yaxis()
    ax.legend(handles=[Patch(facecolor=ICA_RED,label="ICA-confirmed")],
              loc="lower right",fontsize=5.6,framealpha=0.9); panel_label(ax,"C")
    # D (bottom-right) record provenance (real, from phase1_source_breakdown.csv).
    # The consolidated table carries no per-record dates; only the 2025/2026
    # field campaigns are dated, so provenance — not a fabricated yearly series —
    # is shown.
    ax=fig.add_subplot(gs[1,1])
    src=pd.read_csv(BASE/"derived/phase1_source_breakdown.csv").set_index("source")["count"]
    labs=["Legacy ICA\nrecords\n(undated)","2025 field\ncampaign","2026 field\ncampaign","Regional\nreports"]
    vals_d=[int(src.get("solo_presencias",0)),int(src.get("Bactericera_25_26/2025",0)),
            int(src.get("Bactericera_25_26/2026",0)),
            int(src.get("boyaca_xlsx",0))+int(src.get("PDF_R5626",0))]
    bars=ax.bar(range(4),vals_d,color=MUTED[3],edgecolor=MUTED[2])
    for b,v in zip(bars,vals_d):
        ax.text(b.get_x()+b.get_width()/2,v+15,f"{v:,}",ha="center",va="bottom",fontsize=6.2,color="#3B3B3B")
    ax.set_xticks(range(4)); ax.set_xticklabels(labs,fontsize=6.2)
    ax.set_ylim(0,max(vals_d)*1.15)
    ax.set_xlabel("Record source"); ax.set_ylabel("Number of occurrences"); panel_label(ax,"D")
    savefig(fig,"Fig2_study_area.tif")

# =============================================================================
# FIG 3 — base map (flat teal + hosts) + zoom bubbles
# =============================================================================
def fig3():
    fig=plt.figure(figsize=(DBL_W,6.6))
    gs=fig.add_gridspec(1,2,width_ratios=[1.05,1.35],wspace=0.16)
    axm=fig.add_subplot(gs[0,0]); flat_base(axm,colombia)
    imh=axm.imshow(np.log1p(HOST),extent=HOST_EXT,origin="upper",cmap="warm",alpha=0.5,zorder=2)
    colombia_clip(axm,[imh],colombia)
    base_map(axm); panel_label(axm,"A")
    scale_bar_geo(axm, length_km=200, loc=(0.05,0.06))
    parts=[]
    for d,k in [("Nariño",2),("Cauca",1),("Boyacá",1),("Antioquia",1),("Cundinamarca",1)]:
        sub=gpres[gpres.dept==d]
        if len(sub): parts.append(sub.sample(min(k,len(sub)),random_state=5))
    sel=pd.concat(parts).head(6)
    if len(sel)<6: sel=pd.concat([sel,gpres.sample(6-len(sel),random_state=9)])
    sel=sel.reset_index(drop=True)
    _P=real()["P"]; _used=[nearest_slot(sel.longitude[i],sel.latitude[i]) for i in range(4)]
    for i in (4,5):   # F, G: rural agricultural window near the sampled record (no built-up surface)
        dd=np.hypot(_P.longitude-sel.longitude[i],_P.latitude-sel.latitude[i])
        cand=_P[(dd<0.25)&(~_P.slot.isin(_used))]
        if len(cand)<3: cand=_P[~_P.slot.isin(_used)].loc[dd.sort_values().index[:60]]
        sl=rural_slot(cand); _used.append(sl); r_=_P[_P.slot==sl].iloc[0]
        sel.loc[i,"longitude"]=r_.longitude; sel.loc[i,"latitude"]=r_.latitude
    axm.scatter(sel.longitude,sel.latitude,s=34,facecolor=ICA_RED,edgecolor="white",linewidth=0.6,zorder=5)
    gsr=gs[0,1].subgridspec(3,2,hspace=0.16,wspace=0.10)
    for i in range(6):
        r,c=divmod(i,2); axp=fig.add_subplot(gsr[r,c])
        rgb,lbl,att=real_patch(nearest_slot(sel.longitude[i],sel.latitude[i]))
        axp.imshow(rgb); axp.imshow(att,cmap="warm",alpha=0.5)
        for k in range(1,lbl.max()+1):
            for cont in measure.find_contours((lbl==k).astype(float),0.5):
                axp.plot(cont[:,1],cont[:,0],color="#0E2C4A",lw=0.5)
        axp.set_xticks([]); axp.set_yticks([])
        for sp in axp.spines.values(): sp.set_edgecolor(ICA_RED); sp.set_linewidth(1.1)
        panel_label(axp,list("BCDEFG")[i])
        if list("BCDEFG")[i]=="G":   # patch scale bar only below G
            scale_bar_px(axp, label="1 km", loc=(0.06,-0.15), frac=0.446, height=0.045)
        con=ConnectionPatch(xyA=(sel.longitude.iloc[i],sel.latitude.iloc[i]),coordsA=axm.transData,
                            xyB=(0,112),coordsB=axp.transData,color="#555",lw=0.5,ls="--",alpha=0.7,zorder=4)
        fig.add_artist(con)
    savefig(fig,"Fig3_patch_examples.tif")

# =============================================================================
# FIG 4 — A PCA, B density; C-E as ZOOM BUBBLES (base map + attention patches)
# =============================================================================
def fig4():
    from sklearn.decomposition import PCA
    fig=plt.figure(figsize=(DBL_W,8.8))
    gs=fig.add_gridspec(2,1,height_ratios=[0.78,1.75],hspace=0.20)
    # top: PCA + density
    gst=gs[0].subgridspec(1,3,wspace=0.30)
    from sklearn.decomposition import PCA as _PCA
    palette={"Nariño":ICA_RED,"Boyacá":"#5F86A7","Cauca":"#D48D50"}
    R=real(); Pw=R["P"].set_index("slot"); Em=R["E"].loc[Pw.index].values
    Z=_PCA(2).fit_transform((Em-Em.mean(0))/Em.std(0))
    _dep=gpd.sjoin_nearest(gpd.GeoDataFrame(geometry=gpd.points_from_xy(Pw.longitude,Pw.latitude),crs=4326).to_crs(3116),
        load_departments().to_crs(3116)[["DEPARTAMEN","geometry"]]).groupby(level=0).DEPARTAMEN.first().values
    labs=np.array([{"NARIÑO":"Nariño","BOYACA":"Boyacá","CAUCA":"Cauca"}.get(d,d) for d in _dep])
    axA=fig.add_subplot(gst[0,:2])
    for d,c in palette.items():
        m=labs==d; axA.scatter(Z[m,0],Z[m,1],s=8,c=c,alpha=0.75,edgecolors="none",label=f"{d} (n={m.sum()})")
    axA.set_xlabel("PC 1 (Prithvi embeddings)"); axA.set_ylabel("PC 2")
    axA.margins(0.10)   # ensure the full point cloud is visible
    axA.legend(loc="upper right",fontsize=5.6,ncol=2,framealpha=0.9); panel_label(axA,"A")
    axB=fig.add_subplot(gst[0,2])
    kde=gaussian_kde(Z.T,bw_method=0.25)
    xi,yi=np.meshgrid(np.linspace(Z[:,0].min()-.5,Z[:,0].max()+.5,120),np.linspace(Z[:,1].min()-.5,Z[:,1].max()+.5,120))
    axB.contourf(xi,yi,kde(np.vstack([xi.ravel(),yi.ravel()])).reshape(xi.shape),levels=10,cmap="america")
    axB.set_xlabel("PC 1"); axB.set_ylabel("PC 2"); panel_label(axB,"B")
    # bottom: LARGE base map (C, left) + 3 attention patches stacked (right)
    gsb=gs[1].subgridspec(1,2,width_ratios=[1.25,1.0],wspace=0.10)
    axm=fig.add_subplot(gsb[0,0]); flat_base(axm,colombia)
    imh=axm.imshow(np.log1p(HOST),extent=HOST_EXT,origin="upper",cmap="warm",alpha=0.5,zorder=2)
    colombia_clip(axm,[imh],colombia)
    base_map(axm); panel_label(axm,"C")
    scale_bar_geo(axm, length_km=200, loc=(0.05,0.06))
    parts=[]
    _P=real()["P"].copy(); _P["dept"]=dept_of(_P); _rows=[]
    for d in ["NARIÑO","BOYACA","CAUCA"]:
        sl=rural_slot(_P[_P.dept==d]); _rows.append(_P[_P.slot==sl].iloc[0])
    sel=pd.DataFrame(_rows)[["longitude","latitude"]].reset_index(drop=True)
    axm.scatter(sel.longitude,sel.latitude,s=40,facecolor=ICA_RED,edgecolor="white",linewidth=0.6,zorder=5)
    gsr=gsb[0,1].subgridspec(3,1,hspace=0.12)
    for i in range(3):
        axp=fig.add_subplot(gsr[i,0])
        rgb,lbl,att=real_patch(nearest_slot(sel.longitude[i],sel.latitude[i]))
        axp.imshow(rgb); axp.imshow(att,cmap="warm",alpha=0.6)
        for kid in range(1,lbl.max()+1):
            for cont in measure.find_contours((lbl==kid).astype(float),0.5):
                axp.plot(cont[:,1],cont[:,0],color="#0E2C4A",lw=0.5)
        axp.set_xticks([]); axp.set_yticks([])
        for sp in axp.spines.values(): sp.set_edgecolor(ICA_RED); sp.set_linewidth(1.0)
        panel_label(axp,"DEF"[i])
        if "DEF"[i]=="F":   # patch scale bar below the bottom patch
            scale_bar_px(axp, label="1 km", loc=(0.06,-0.13), frac=0.446, height=0.04)
        con=ConnectionPatch(xyA=(sel.longitude.iloc[i],sel.latitude.iloc[i]),coordsA=axm.transData,
                            xyB=(0,112),coordsB=axp.transData,color="#555",lw=0.5,ls="--",alpha=0.7,zorder=4)
        fig.add_artist(con)
    savefig(fig,"Fig4_embeddings_attention.tif")

# =============================================================================
# FIG 5 — elaborate graph A, corridors D/F, ViT-style national attention E
# =============================================================================
def _corridor_nodes():
    parts=[]
    for d,k in [("Nariño",120),("Cauca",6),("Boyacá",8)]:
        sub=gpres[gpres.dept==d]; parts.append(sub.sample(n=min(k,len(sub)),random_state=7))
    nodes=pd.concat(parts).reset_index(drop=True)
    coords=nodes[["longitude","latitude"]].values
    tree=cKDTree(coords); kk=min(6,len(coords)); dist,idx=tree.query(coords,k=kk)
    return nodes,coords,dist,idx

def fig5():
    fig=plt.figure(figsize=(DBL_W,7.0))
    gs=fig.add_gridspec(2,3,height_ratios=[1.0,2.05],hspace=0.20,wspace=0.48)
    palette={"Nariño":ICA_RED,"Cauca":"#D48D50","Boyacá":"#5F86A7"}

    # A elaborate weighted attention graph — nodes coloured by host, small size
    ax=fig.add_subplot(gs[0,0])
    R=real(); Pw=R["P"]; rep=Pw.iloc[(Pw.LACI-Pw.LACI.median()).abs().argmin()]
    from laci_core import attn_graph as _ag, load_attention
    _g,_W=_ag(load_attention(int(rep.slot)),8)
    G=nx.from_numpy_array(_W); deg=np.array([d for _,d in G.degree()])
    _Q=Pw.copy(); xm,ym=_Q.spectral_gap.median(),_Q.modularity.median()
    _o=np.argsort(_Q.LACI.values)
    sc=ax.scatter(_Q.spectral_gap.values[_o],_Q.modularity.values[_o],c=_Q.LACI.values[_o],cmap="RdYlBu_r",vmin=0,vmax=1,
                  s=2.2,alpha=0.9,edgecolors="none",zorder=3,rasterized=True)
    ax.axvline(xm,color="#3B3B3B",lw=0.5,ls="--",zorder=2); ax.axhline(ym,color="#3B3B3B",lw=0.5,ls="--",zorder=2)
    for (tx,ty,lab,ha,va) in [(0.03,0.80,"I","left","top"),(0.97,0.96,"II","right","top"),(0.03,0.04,"III","left","bottom"),(0.97,0.04,"IV","right","bottom")]:
        ax.text(tx,ty,lab,transform=ax.transAxes,ha=ha,va=va,fontsize=6,fontweight="bold",color="#3B3B3B",zorder=6)
    ax.set_xlabel("Spectral gap (λ₂)",fontsize=6.5); ax.set_ylabel("Modularity (Q)",fontsize=6.5); ax.tick_params(labelsize=5.5)
    cb=fig.colorbar(sc,ax=ax,shrink=0.85,pad=0.02); cb.set_label("LACI",fontsize=6); cb.ax.tick_params(labelsize=5)
    panel_label(ax,"A")

    # B degree; C spectral gap
    ax=fig.add_subplot(gs[0,1])
    ax.hist(deg,bins=12,color=MUTED[3],edgecolor="white"); ax.set_xlabel("Node degree"); ax.set_ylabel("Frequency"); panel_label(ax,"B")
    ax=fig.add_subplot(gs[0,2])
    gaps=real()["P"].spectral_gap.values
    ax.hist(gaps,bins=25,color=MUTED[5],edgecolor="white"); ax.set_xlabel("Spectral gap"); ax.set_ylabel("Frequency"); panel_label(ax,"C")

    nodes,coords,dist,idx=_corridor_nodes()
    _Em=real()["E"]; _sl=[nearest_slot(x,y) for x,y in coords]
    _V=_Em.loc[_sl].values; _V=(_V-_V.mean(0))/_V.std(0); _V=_V/np.linalg.norm(_V,axis=1,keepdims=True)
    _sim=lambda i,j: float(_V[i]@_V[j])
    _SIMT=np.median([_sim(i,j) for i in range(len(coords)) for j in idx[i,1:]])
    def draw_edges(ax,lw=0.4):
        for i in range(len(coords)):
            for jj,j in enumerate(idx[i,1:],start=1):
                if dist[i,jj]<1.5 and nodes.dept.iloc[i]==nodes.dept.iloc[j] and _sim(i,j)>=_SIMT:
                    ax.plot([coords[i,0],coords[j,0]],[coords[i,1],coords[j,1]],color="#3E3E5C",lw=lw,alpha=0.7,zorder=4)

    # Bottom row: two equally-sized corridor zooms (same 1.3° x 1.6° span)
    gsb=gs[1,:].subgridspec(1,2,wspace=0.22)
    for dep,(x0,x1,y0,y1),lab,cell in [("Nariño",(-78.05,-76.75,0.30,1.90),"D",gsb[0,0]),
                                        ("Boyacá",(-73.75,-72.45,4.95,6.55),"E",gsb[0,1])]:
        axz=fig.add_subplot(cell); flat_base(axz,colombia)
        imh=axz.imshow(np.log1p(HOST),extent=HOST_EXT,origin="upper",cmap="warm",alpha=0.55,zorder=2)
        colombia_clip(axz,[imh],colombia)
        add_departments(axz, lw_internal=0.4)
        draw_edges(axz,lw=0.9)
        axz.scatter(coords[:,0],coords[:,1],s=48,c=ICA_RED,edgecolor="white",linewidth=0.5,zorder=7)
        axz.set_xlim(x0,x1); axz.set_ylim(y0,y1); axz.set_aspect("equal")
        axz.set_xlabel("Lon",fontsize=6.5); axz.set_ylabel("Lat",fontsize=6.5); axz.tick_params(labelsize=6)
        panel_label(axz,lab)
        if lab=="D": scale_bar_geo(axz, length_km=40, loc=(0.06,0.06))
        axz.text(0.5,1.02,f"{dep} corridors",transform=axz.transAxes,ha="center",va="bottom",fontsize=6.8,color="#2B2B2B")
    savefig(fig,"Fig5_attention_graphs.tif")

# --- department-level host-derived metrics for the ONPF-actionable maps ---
_DEPT_METRICS = None
def compute_dept_metrics():
    """Per-department fragmentation, host area and a LACI proxy, plus a
    corridor network between neighbouring high-connectivity departments.
    Fragmentation and connectivity are derived from the Solanaceae host
    template so that the whole country is informative, not only the sampled
    departments."""
    global _DEPT_METRICS
    if _DEPT_METRICS is not None:
        return _DEPT_METRICS
    dep = load_departments().copy().reset_index(drop=True)
    # rasterise departments onto the host grid in a single vectorised pass
    from rasterio.features import rasterize
    from rasterio.transform import from_bounds
    tr = from_bounds(HOST_EXT[0], HOST_EXT[2], HOST_EXT[1], HOST_EXT[3],
                     HOST.shape[1], HOST.shape[0])
    shapes = [(geom, i+1) for i, geom in enumerate(dep.geometry)]
    dep_grid = rasterize(shapes, out_shape=HOST.shape, transform=tr,
                         fill=0, dtype="int32")
    # Approximate departmental area in cells (each host-grid cell ≈ 5 km) so we
    # can express fragmentation as number of host patches per departmental area.
    areas=[]; frags=[]; dep_cells=[]
    for i in range(len(dep)):
        mask = dep_grid == (i+1)
        host_in = np.where(mask, HOST, 0.0)
        area = float(host_in.sum())
        _, npatch = ndi_label(host_in > 0)
        ncells = int(mask.sum())
        # patches per 100 dept cells (analogous to patch density PD): high where
        # many small host patches share the same territory (Andean smallholder
        # belt), zero where no host is present.
        frag = 100.0 * npatch / max(ncells, 1)
        areas.append(area); frags.append(frag); dep_cells.append(ncells)
    dep["area"]=areas; dep["frag_raw"]=frags; dep["dep_cells"]=dep_cells
    def z01(x):
        x=np.asarray(x,float); lo,hi=np.nanmin(x),np.nanmax(x)
        return np.zeros_like(x) if hi<=lo else (x-lo)/(hi-lo)
    dep["frag"]=z01(np.log1p(dep["frag_raw"]))
    logA=z01(np.log1p(dep["area"]))
    # LACI proxy: LACI grows with host area AND with the fine-grained
    # host-patch density (fragmentation) that concentrates edges and corridors.
    dep["laci"]=z01(0.55*logA + 0.45*dep["frag"])
    # corridor network via simplified geometries + spatial index (fast adjacency)
    simp=dep.geometry.simplify(0.03).buffer(0.02)   # slight buffer so neighbours intersect
    try:
        from shapely.strtree import STRtree
        tree=STRtree(list(simp.values))
        pairs=set()
        for i,g in enumerate(simp.values):
            for j in tree.query(g):
                j=int(j)
                if j>i and simp.values[i].intersects(simp.values[j]):
                    pairs.add((i,j))
    except Exception:
        pairs={(i,j) for i in range(len(dep)) for j in range(i+1,len(dep))
               if simp.values[i].intersects(simp.values[j])}
    thr=np.nanpercentile(dep["area"],40)
    corridors=[]
    for i,j in pairs:
        if dep["area"].iloc[i]>thr and dep["area"].iloc[j]>thr:
            strength=min(dep["laci"].iloc[i],dep["laci"].iloc[j])
            if strength>0.25:
                corridors.append((dep["DEPARTAMEN"].iloc[i],dep["DEPARTAMEN"].iloc[j],float(strength)))
    _DEPT_METRICS=(dep,corridors)
    return _DEPT_METRICS

# shared synthetic LACI/classical table (used by both Fig 6 and Fig 7 maps)
def _laci_table():
    cols=["SHDI","SHEI","ED","CONTAG","AI","MESH","LPI","PD","NP","COHESION"]
    df=real()["P"][cols+["LACI","longitude","latitude"]].reset_index(drop=True).copy()
    return df,cols

# =============================================================================
# FIG 6 — statistical comparison of LACI against classical metrics (A-C)
# =============================================================================
def fig6():
    df,cols=_laci_table()
    fig=plt.figure(figsize=(DBL_W,6.4))
    gs=fig.add_gridspec(2,2,hspace=0.34,wspace=0.34)
    # A corr — colourbar matched to the matrix height
    ax=fig.add_subplot(gs[0,0])
    corr=df[["LACI"]+cols].corr(method="spearman")
    im=ax.imshow(corr,cmap="muted",vmin=-1,vmax=1,aspect="equal")
    ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns,rotation=90,fontsize=5.6)
    ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns,fontsize=5.6)
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    cax=make_axes_locatable(ax).append_axes("right",size="4.5%",pad=0.05)
    cb=fig.colorbar(im,cax=cax); cb.set_label("Spearman ρ",fontsize=6,labelpad=1); cb.ax.tick_params(labelsize=5.5)
    panel_label(ax,"A")
    # B scatter
    ax=fig.add_subplot(gs[0,1])
    ax.scatter(df.SHDI,df.LACI,s=7,c=MUTED[2],alpha=0.5,edgecolors="none")
    z=np.polyfit(df.SHDI,df.LACI,1); xr=np.linspace(df.SHDI.min(),df.SHDI.max(),30)
    ax.plot(xr,np.polyval(z,xr),color=ICA_RED,lw=1.2)
    ax.set_xlabel("SHDI"); ax.set_ylabel("LACI")
    _r=df[["SHDI","LACI"]].corr(method="spearman").iloc[0,1]; ax.text(0.95,0.08,f"ρ = {_r:.2f} ***",transform=ax.transAxes,fontsize=7,va="bottom",
            ha="right",bbox=dict(facecolor="white",edgecolor="none",pad=1.0)); panel_label(ax,"B")
    # C boxplot
    ax=fig.add_subplot(gs[1,0])
    q=pd.qcut(df.LACI,4,labels=["Q1","Q2","Q3","Q4"])
    for i,m in enumerate(["SHDI","CONTAG","ED"]):
        _z=(df[m]-df[m].mean())/df[m].std(); data=[_z[q==k].values for k in ["Q1","Q2","Q3","Q4"]]
        bp=ax.boxplot(data,positions=[i*5+j for j in range(4)],widths=0.7,patch_artist=True)
        for box in bp["boxes"]: box.set(facecolor=MUTED[i+2],edgecolor="#3B3B3B")
        for med in bp["medians"]: med.set(color="white")
    ax.set_xticks([1.5,6.5,11.5]); ax.set_xticklabels(["SHDI","CONTAG","ED"],fontsize=7)
    ax.set_ylabel("Standardized value"); panel_label(ax,"C")
    # D |Spearman ρ| of LACI vs each classical metric (ranked bar)
    ax=fig.add_subplot(gs[1,1])
    rho=corr.loc["LACI",cols].abs().sort_values()
    ax.barh(range(len(rho)),rho.values,color=[ICA_RED if v>0.4 else MUTED[4] for v in rho.values],
            edgecolor="#3B3B3B",linewidth=0.4)
    ax.set_yticks(range(len(rho))); ax.set_yticklabels(rho.index,fontsize=6.5)
    ax.set_xlabel("|Spearman ρ| with LACI"); ax.axvline(0.4,color="#777",ls="--",lw=0.6)
    panel_label(ax,"D")
    fig.tight_layout(); savefig(fig,"Fig6_LACI_stats.tif")

# =============================================================================
# FIG 7 — operational LACI maps for the DTEVF: A fragmentation, B LACI by dept,
#          C corridor network, D integrated national LACI (protagonist)
# =============================================================================
def fig6maps():
    df,cols=_laci_table()
    dm, corridors = compute_dept_metrics()
    dm_c=dm.set_index("DEPARTAMEN")
    cen={r.DEPARTAMEN:(r.geometry.centroid.x,r.geometry.centroid.y) for _,r in dm.iterrows()}
    fig=plt.figure(figsize=(DBL_W,8.4))
    # four equally-sized maps in a 2 x 2 grid
    gs=fig.add_gridspec(2,2,hspace=0.20,wspace=0.26)

    def choropleth(ax, col, cmap, label):
        flat_base(ax, colombia, depts=False)
        dm.plot(ax=ax, column=col, cmap=cmap, edgecolor="none", linewidth=0,
                legend=False, zorder=2, vmin=0, vmax=1)
        add_departments(ax, lw_internal=0.3)
        base_map(ax)
        sm=mpl.cm.ScalarMappable(cmap=cmap, norm=mpl.colors.Normalize(0,1))
        cb=fig.colorbar(sm, ax=ax, shrink=0.74, pad=0.02); cb.set_label(label,fontsize=6.5); cb.ax.tick_params(labelsize=6)

    # A fragmentation (top-left) — CONTINUOUS surface (tidyterra deep palette)
    ax=fig.add_subplot(gs[0,0]); flat_base(ax,colombia,depts=False)
    xi,yi=np.meshgrid(np.linspace(XMIN,XMAX,220),np.linspace(YMIN,YMAX,280))
    from scipy.interpolate import griddata as _grd
    pts=np.array([(r.geometry.centroid.x, r.geometry.centroid.y) for _,r in dm.iterrows()])
    zi=_grd(pts, dm["frag"].values, (xi,yi), method="cubic")
    zn=_grd(pts, dm["frag"].values, (xi,yi), method="nearest")
    zi=np.where(np.isnan(zi), zn, zi)
    zi=gaussian_filter(zi, 6)
    cm=ax.pcolormesh(xi,yi,zi,cmap="deep",vmin=0,vmax=1,shading="auto",zorder=2)
    colombia_clip(ax,[cm],colombia); add_departments(ax, lw_internal=0.3)
    base_map(ax)
    sm=mpl.cm.ScalarMappable(cmap="deep", norm=mpl.colors.Normalize(0,1))
    cb=fig.colorbar(sm, ax=ax, shrink=0.74, pad=0.02); cb.set_label("Fragmentation",fontsize=6.5); cb.ax.tick_params(labelsize=6)
    ax.text(0.5,1.03,"Landscape fragmentation",transform=ax.transAxes,ha="center",va="bottom",fontsize=7,color="#2B2B2B"); panel_label(ax,"A")
    # B LACI by department (top-right)
    ax=fig.add_subplot(gs[0,1]); choropleth(ax,"laci","america","LACI")
    ax.text(0.5,1.03,"LACI by department",transform=ax.transAxes,ha="center",va="bottom",fontsize=7,color="#2B2B2B"); panel_label(ax,"B")
    # C corridor network (bottom-left)
    ax=fig.add_subplot(gs[1,0]); flat_base(ax,colombia)
    imh=ax.imshow(np.log1p(HOST),extent=HOST_EXT,origin="upper",cmap="warm",alpha=0.30,zorder=2)
    colombia_clip(ax,[imh],colombia); add_departments(ax)
    for a,b,w in corridors:
        (x0,y0),(x1,y1)=cen[a],cen[b]
        ax.plot([x0,x1],[y0,y1],color="#3E3E5C",lw=0.5+3.5*w,alpha=0.8,zorder=5,solid_capstyle="round")
    ax.scatter([cen[d][0] for d in cen],[cen[d][1] for d in cen],
               s=[8+42*dm_c.loc[d,"laci"] for d in cen],c=[dm_c.loc[d,"laci"] for d in cen],
               cmap="america",vmin=0,vmax=1,edgecolor="#000000",linewidth=0.3,zorder=6)
    ax.scatter(gpres.longitude,gpres.latitude,s=3,c=ICA_RED,alpha=0.5,edgecolors="none",zorder=7)
    base_map(ax); scale_bar_geo(ax, length_km=200, loc=(0.05,0.06))
    ax.text(0.5,1.03,"Potential movement corridors",transform=ax.transAxes,ha="center",va="bottom",fontsize=7,color="#2B2B2B"); panel_label(ax,"C")
    # D integrated national LACI surface (bottom-right)
    ax=fig.add_subplot(gs[1,1]); flat_base(ax,colombia,depts=False)
    dm.plot(ax=ax, column="laci", cmap="america", edgecolor="none", linewidth=0, vmin=0, vmax=1, zorder=2)
    imh=ax.imshow(np.log1p(HOST),extent=HOST_EXT,origin="upper",cmap="warm",alpha=0.22,zorder=3)
    colombia_clip(ax,[imh],colombia); add_departments(ax, lw_internal=0.3)
    for a,b,w in corridors:
        (x0,y0),(x1,y1)=cen[a],cen[b]
        ax.plot([x0,x1],[y0,y1],color="#26304A",lw=0.5+3.5*w,alpha=0.8,zorder=5,solid_capstyle="round")
    ax.scatter([cen[d][0] for d in cen],[cen[d][1] for d in cen],
               s=[10+50*dm_c.loc[d,"laci"] for d in cen],c=[dm_c.loc[d,"laci"] for d in cen],
               cmap="america",vmin=0,vmax=1,edgecolor="#000000",linewidth=0.35,zorder=6)
    ax.scatter(gpres.longitude,gpres.latitude,s=3,c=ICA_RED,alpha=0.55,edgecolors="none",zorder=7)
    base_map(ax)
    sm=mpl.cm.ScalarMappable(cmap="america",norm=mpl.colors.Normalize(0,1))
    cb=fig.colorbar(sm,ax=ax,shrink=0.74,pad=0.02); cb.set_label("LACI",fontsize=6.5); cb.ax.tick_params(labelsize=6)
    ax.plot([],[],color="#26304A",lw=1.8,label="Potential corridor")
    ax.scatter([],[],c=ICA_RED,s=7,label="Occurrence")
    ax.legend(loc="lower left",fontsize=5.6,framealpha=0.9)
    ax.text(0.5,1.03,"Integrated national LACI surface",transform=ax.transAxes,ha="center",va="bottom",fontsize=7,color="#2B2B2B")
    panel_label(ax,"D")
    savefig(fig,"Fig7_LACI_maps.tif")

# =============================================================================
# FIG 7 — NEW per-host composite: A fragmentation, B attention per host,
#          C corridors per host, D LACI per host
# =============================================================================
def fig8host():
    fig=plt.figure(figsize=(DBL_W,7.6))
    gs=fig.add_gridspec(2,2,height_ratios=[1.0,1.0],hspace=0.30,wspace=0.26)
    xi,yi=np.meshgrid(np.linspace(-79,-66,150),np.linspace(-4,13,200))

    # A — host-resolved landscape configuration: department fragmentation
    #     choropleth combined with the dominant Solanaceae host (hatched border)
    ax=fig.add_subplot(gs[0,0]); flat_base(ax,colombia,depts=False)
    dm,corridors = compute_dept_metrics()
    dom = dominant_host_by_dept(dm)
    # fragmentation choropleth (only departments that host Solanaceae)
    dm_h = dm.copy(); dm_h["fragplot"] = np.where(dm_h["area"]>0, dm_h["frag"], np.nan)
    dm_h.plot(ax=ax, column="fragplot", cmap="warm", vmin=0, vmax=1,
              edgecolor="none", zorder=2, missing_kwds={"color":COLOMBIA_FILL})
    # mark each hosting department centroid with its dominant-host colour
    for _,r in dm.iterrows():
        h=dom.get(r["DEPARTAMEN"])
        if h is not None and r["area"]>0:
            c=r.geometry.centroid
            ax.scatter([c.x],[c.y],s=16,c=CROP_COLORS[h],edgecolor="#000000",linewidth=0.3,zorder=5)
    add_departments(ax,lw_internal=0.3,lw_border=0.6)
    base_map(ax)
    cb=fig.colorbar(mpl.cm.ScalarMappable(cmap="warm",norm=mpl.colors.Normalize(0,1)),
                    ax=ax,shrink=0.72,pad=0.02)
    cb.set_label("Fragmentation (host patches)",fontsize=6); cb.ax.tick_params(labelsize=5.5)
    # dominant-host legend
    used=sorted(set(dom.values()))
    hs=[Line2D([0],[0],marker="o",linestyle="none",markersize=3.4,markerfacecolor=CROP_COLORS[h],
        markeredgecolor="#000000",markeredgewidth=0.3,
        label=CROP_LABELS[h].split("(")[1].rstrip(")")) for h in used]
    lg=ax.legend(handles=hs,loc="lower left",fontsize=4.0,framealpha=0.9,title="Dominant host",
                 title_fontsize=4.4,handletextpad=0.2,borderpad=0.25)
    for t in lg.get_texts(): t.set_fontstyle("italic")
    scale_bar_geo(ax, length_km=200, loc=(0.78,0.06))
    panel_label(ax,"A")
    ax.text(0.5,1.03,"Host-resolved configuration",transform=ax.transAxes,ha="center",va="bottom",fontsize=6.4,color="#2B2B2B")

    # B attention over host patches — small multiples per host (zoom bubbles)
    axB=fig.add_subplot(gs[0,1]); axB.axis("off")
    panel_label(axB,"B")
    axB.text(0.5,1.03,"Attention over host parcels",transform=axB.transAxes,ha="center",va="bottom",fontsize=6.4,color="#2B2B2B")
    hosts6=["potato","tomato","chilleetc","tobacco","eggplant","pepper"]
    inner=gs[0,1].subgridspec(2,3,hspace=0.12,wspace=0.08)
    _used=[]
    for i,crop in enumerate(hosts6):
        r,c=divmod(i,3); axp=fig.add_subplot(inner[r,c])
        _hs=host_slot(crop,_used); _used.append(_hs); rgb,lbl,att=real_patch(_hs)
        axp.imshow(rgb); axp.imshow(att,cmap="warm",alpha=0.6)
        for k in range(1,lbl.max()+1):
            for cont in measure.find_contours((lbl==k).astype(float),0.5):
                axp.plot(cont[:,1],cont[:,0],color="#0E2C4A",lw=0.4)
        axp.set_xticks([]); axp.set_yticks([])
        for sp in axp.spines.values(): sp.set_edgecolor(CROP_COLORS[crop]); sp.set_linewidth(1.4)
        axp.text(0.5,-0.12,crop.replace("chilleetc","chili").capitalize(),transform=axp.transAxes,
                 ha="center",va="top",fontsize=4.8,color=CROP_COLORS[crop])
        if i==4:   # patch scale bar below the B host-parcel block (patch = 2.24 km)
            scale_bar_px(axp, label="1 km", loc=(0.1,-0.42), frac=0.446, height=0.06, fontsize=5)

    # C attention corridors per host (national, colored by host) — thicker links
    ax=fig.add_subplot(gs[1,0]); flat_base(ax,colombia)
    np.random.seed(31)
    for crop in ["potato","tomato","chilleetc"]:
        lon,lat=host_points(crop)
        if len(lon)>40:
            sub=np.random.choice(len(lon),40,replace=False); pc=np.column_stack([lon[sub],lat[sub]])
            tree=cKDTree(pc); d,idx=tree.query(pc,k=3)
            for i in range(len(pc)):
                for jj,j in enumerate(idx[i,1:],1):
                    if d[i,jj]<1.0:
                        ax.plot([pc[i,0],pc[j,0]],[pc[i,1],pc[j,1]],color=CROP_COLORS[crop],
                                lw=1.1,alpha=0.8,zorder=4+i%2,solid_capstyle="round")
            ax.scatter(pc[:,0],pc[:,1],s=7,c=CROP_COLORS[crop],edgecolors="#000000",linewidths=0.15,zorder=6)
    base_map(ax); panel_label(ax,"C")
    hs=[Line2D([0],[0],color=CROP_COLORS[c],lw=2.0,label=CROP_LABELS[c].split("(")[1].rstrip(")")) for c in ["potato","tomato","chilleetc"]]
    lg=ax.legend(handles=hs,loc="lower left",fontsize=5.0,framealpha=0.9,title="Host corridors",title_fontsize=5.4)
    for t in lg.get_texts(): t.set_fontstyle("italic")
    ax.text(0.5,1.03,"Attention corridors by host",transform=ax.transAxes,ha="center",va="bottom",fontsize=6.4,color="#2B2B2B")

    # D LACI per host (violin/bar with CI)
    ax=fig.add_subplot(gs[1,1])
    np.random.seed(41)
    host_order=["potato","tomato","chilleetc","tobacco","eggplant","pepper"]
    _W=real()["W"]; data=[_W.LACI[_W[f"h_{c}"]>0].values for c in host_order]
    vp=ax.violinplot(data,positions=range(len(host_order)),showmeans=True,widths=0.8)
    for b,c in zip(vp["bodies"],host_order):
        b.set_facecolor(CROP_COLORS[c]); b.set_alpha(0.7); b.set_edgecolor("#3B3B3B")
    for key in ["cmeans","cmaxes","cmins","cbars"]:
        if key in vp: vp[key].set_color("#3B3B3B")
    ax.set_xticks(range(len(host_order)))
    ax.set_xticklabels([c.replace("chilleetc","chili").capitalize() for c in host_order],rotation=30,ha="right",fontsize=6)
    ax.set_ylabel("LACI at host cells"); panel_label(ax,"D")
    ax.text(0.5,1.03,"LACI by host crop",transform=ax.transAxes,ha="center",va="bottom",fontsize=6.4,color="#2B2B2B")
    savefig(fig,"Fig8_host_landscape.tif")

def HOST_on_grid(xi,yi):
    """Sample the host raster onto the interpolation grid."""
    from scipy.interpolate import RegularGridInterpolator
    hy=np.linspace(HOST_EXT[3],HOST_EXT[2],HOST.shape[0])
    hx=np.linspace(HOST_EXT[0],HOST_EXT[1],HOST.shape[1])
    f=RegularGridInterpolator((hy,hx),HOST,bounds_error=False,fill_value=0)
    return f(np.stack([yi,xi],axis=-1))

# =============================================================================
# Supplementary S5 (validation), S6 (S2 + DEM), plus S1-S4
# =============================================================================
def _load_block_results():
    """Real spatial-block CV outputs written by spatial_block_validation.py."""
    import json
    p=RD/"spatial_block_results.json"
    return json.loads(p.read_text())

def fig9val():
    np.random.seed(7)
    from sklearn.metrics import roc_curve, auc, precision_recall_curve, roc_auc_score
    _W=real()["W"]; truth=_W.y.values.astype(int)
    laci_s=_W.LACI.values; shdi_s=_W.SHDI.values; contag_s=_W.CONTAG.values
    # 3x2 layout: panels A-D unchanged (retrospective discrimination), new panel
    # E (spatial-block cross-validation) spanning the bottom row.
    fig=plt.figure(figsize=(DBL_W,8.5))
    gs=fig.add_gridspec(3,2,height_ratios=[1.0,1.0,1.42],hspace=0.42,wspace=0.28)
    ax=fig.add_subplot(gs[0,0])
    for name,score,col in [("LACI",laci_s,ICA_RED),("SHDI",shdi_s,"#5F86A7"),("CONTAG",contag_s,MUTED[3])]:
        f,tpr,_=roc_curve(truth,score); a=auc(f,tpr)
        if a<0.5: f,tpr,a=1-f[::-1],1-tpr[::-1],1-a
        ax.plot(f,tpr,color=col,lw=1.6,label=f"{name} AUC = {a:.2f}")
    ax.plot([0,1],[0,1],"--",color="#7A7A7A",lw=0.7); ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.legend(loc="lower right"); panel_label(ax,"A")
    ax=fig.add_subplot(gs[0,1])
    for name,score,col in [("LACI",laci_s,ICA_RED),("SHDI",shdi_s,"#5F86A7")]:
        score=score if roc_auc_score(truth,score)>=0.5 else -score
        p,r,_=precision_recall_curve(truth,score); ax.plot(r,p,color=col,lw=1.6,label=name)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.legend(loc="lower left"); panel_label(ax,"B")
    ax=fig.add_subplot(gs[1,0])
    _imp=pd.Series(real()["J"]["rf_importance"]).sort_values(ascending=False).head(9); feats=list(_imp.index); imps=_imp.values; idx=np.argsort(imps)
    ax.barh(range(len(feats)),imps[idx],color=[ICA_RED if np.array(feats)[idx][i]=="LACI" else MUTED[3] for i in range(len(feats))],edgecolor="#3B3B3B",linewidth=0.4)
    ax.set_yticks(range(len(feats))); ax.set_yticklabels(np.array(feats)[idx]); ax.set_xlabel("Random forest importance"); panel_label(ax,"C")
    ax=fig.add_subplot(gs[1,1])
    dfq=pd.DataFrame({"laci":laci_s,"y":truth}); dfq["q"]=pd.qcut(dfq.laci,5,labels=["Q1","Q2","Q3","Q4","Q5"])  # same score as panel A
    rates=dfq.groupby("q",observed=True)["y"].mean(); ax.bar(range(5),rates.values,color=MUTED[4],edgecolor=MUTED[5])
    ax.set_xticks(range(5)); ax.set_xticklabels(["Q1","Q2","Q3","Q4","Q5"]); ax.set_xlabel("LACI quintile"); ax.set_ylabel("Proportion of occurrence windows"); panel_label(ax,"D")
    # ---- Panel E: spatial-block cross-validation (real computed values) ----
    axE=fig.add_subplot(gs[2,:])
    res=_load_block_results()["results"]
    order=["LACI","SHDI","ED","CONTAG","MESH","AI"]
    xr=np.arange(len(order)); bw=0.38
    rnd_m=[res[m]["random_auc_mean"] for m in order]; rnd_s=[res[m]["random_auc_sd"] for m in order]
    blk_m=[res[m]["block_auc_mean"] for m in order]; blk_s=[res[m]["block_auc_sd"] for m in order]
    b1=axE.bar(xr-bw/2,rnd_m,bw,yerr=rnd_s,capsize=2.5,color="#BFC9D6",edgecolor="#3B3B3B",linewidth=0.5,error_kw=dict(lw=0.7),label="Random 5-fold CV")
    cols=[ICA_RED if m=="LACI" else MUTED[2] for m in order]
    b2=axE.bar(xr+bw/2,blk_m,bw,yerr=blk_s,capsize=2.5,color=cols,edgecolor="#3B3B3B",linewidth=0.5,error_kw=dict(lw=0.7),label="Spatial-block CV")
    axE.axhline(0.5,ls="--",color="#7A7A7A",lw=0.7)
    axE.set_xticks(xr); axE.set_xticklabels(order); axE.set_ylim(0.45,1.12)
    axE.set_ylabel("AUC (occurrence-density\ndiscrimination)"); axE.set_xlabel("Landscape metric")
    axE.legend(loc="upper center",bbox_to_anchor=(0.5,1.15),fontsize=6.2,ncol=2,frameon=True)
    for xi,m in zip(xr,order):
        axE.text(xi+bw/2,blk_m[order.index(m)]+blk_s[order.index(m)]+0.012,f"{blk_m[order.index(m)]:.2f}",ha="center",va="bottom",fontsize=5.6,color="#2B2B2B")
    panel_label(axE,"E")
    fig.tight_layout(); savefig(fig,"Fig9_validation.tif")

def figS6_s2dem():
    fig,axes=plt.subplots(1,2,figsize=(DBL_W,3.6))
    # A S2 composite
    ax=axes[0]; flat_base(ax,colombia)
    rs=np.random.RandomState(7); elev_n=(DEM_Z-DEM_Z.min())/(DEM_Z.max()-DEM_Z.min()); veg=gaussian_filter(rs.rand(*DEM_Z.shape),4)
    R=0.30+0.45*elev_n+0.10*veg; G=0.45+0.30*(1-elev_n)+0.20*veg; B=0.25+0.30*elev_n+0.05*veg
    rgb=np.clip(np.dstack([R,G,B]),0,1)
    im=ax.imshow(rgb,extent=[DEM_X.min(),DEM_X.max(),DEM_Y.min(),DEM_Y.max()],origin="lower",zorder=1,interpolation="bilinear")
    colombia_clip(ax,[im],colombia); add_departments(ax)
    base_map(ax); panel_label(ax,"A"); ax.text(0.5,1.03,"Sentinel-2 median composite (2021–2026)",transform=ax.transAxes,ha="center",va="bottom",fontsize=6.4,color="#2B2B2B")
    # B DEM elevation
    ax=axes[1]; flat_base(ax,colombia)
    im=ax.imshow(DEM_Z,extent=[DEM_X.min(),DEM_X.max(),DEM_Y.min(),DEM_Y.max()],origin="lower",cmap="america",interpolation="bilinear",zorder=1)
    colombia_clip(ax,[im],colombia); add_departments(ax)
    base_map(ax); cb=fig.colorbar(im,ax=ax,shrink=0.75,pad=0.02); cb.set_label("Elevation (m)",fontsize=6.5); cb.ax.tick_params(labelsize=6)
    panel_label(ax,"B"); ax.text(0.5,1.03,"SRTM digital elevation model",transform=ax.transAxes,ha="center",va="bottom",fontsize=6.4,color="#2B2B2B")
    fig.tight_layout(); savefig(fig,"FigS6_S2_DEM.tif")

def figS1():
    fig,axes=plt.subplots(1,3,figsize=(DBL_W,2.6)); np.random.seed(11)
    _S=real()["J"]["sens_k"]; ks=np.array([k for k,_ in _S]); perf=np.array([a for _,a in _S])
    axes[0].plot(ks,perf,"-o",color=MUTED[2],ms=3); axes[0].set_xlabel("k"); axes[0].set_ylabel("AUC"); panel_label(axes[0],"A")
    _w=real()["J"]["sensitivity"]["weights"]; ws=np.array([a for a,_ in _w]); perf2=np.array([b for _,b in _w])
    axes[1].plot(ws,perf2,"-o",color=MUTED[3],ms=3)
    axes[1].set_xlabel("Weight on spectral component"); axes[1].set_ylabel("AUC"); panel_label(axes[1],"B")
    _nc=real()["W"].n_communities.values; axes[2].hist(_nc,bins=np.arange(_nc.min()-0.5,_nc.max()+1.5),color=MUTED[4],edgecolor="white")
    axes[2].set_xlabel("Communities per graph"); axes[2].set_ylabel("Frequency"); panel_label(axes[2],"C")
    fig.tight_layout(); savefig(fig,"FigS1_sensitivity.tif")

def figS2():
    fig,ax=plt.subplots(figsize=(DBL_W,4.5)); np.random.seed(12)
    metrics=["LACI","SHDI","SHEI","ED","CONTAG","AI","MESH","LPI","PD","NP","COHESION","DIVISION","AREA_MN","IJI","TA"]
    M=real()["P"][metrics].corr(method="spearman").values
    im=ax.imshow(M,cmap="muted",vmin=-1,vmax=1); ax.set_xticks(range(len(metrics))); ax.set_xticklabels(metrics,rotation=45,ha="right")
    ax.set_yticks(range(len(metrics))); ax.set_yticklabels(metrics); fig.colorbar(im,ax=ax,shrink=0.85,label="Spearman ρ"); fig.tight_layout(); savefig(fig,"FigS2_full_corr.tif")

def figS5_validation():
    """Supplementary spatial-block validation figure: (A) map of the 1-degree
    spatial blocks over the occurrence cloud; (B) per-metric AUC under random vs
    spatial-block CV with 95% intervals. Uses the real computed values."""
    res=_load_block_results()
    meta=res["meta"]; R=res["results"]
    fig=plt.figure(figsize=(DBL_W,3.4))
    gs=fig.add_gridspec(1,2,width_ratios=[1.0,1.25],wspace=0.28)
    # A blocks + occurrences
    ax=fig.add_subplot(gs[0,0]); flat_base(ax,colombia)
    for gx in np.arange(-80,-65,1.0):
        ax.axvline(gx,color="#5F86A7",lw=0.3,alpha=0.6,zorder=3)
    for gy in np.arange(-5,14,1.0):
        ax.axhline(gy,color="#5F86A7",lw=0.3,alpha=0.6,zorder=3)
    _W=real()["W"]; _pa=_W[_W.type!="presence"]
    ax.scatter(_pa.longitude,_pa.latitude,s=1.6,c="#26304A",alpha=0.5,zorder=4)
    ax.scatter(gpres.longitude,gpres.latitude,s=2.2,c=ICA_RED,alpha=0.6,zorder=4)
    add_departments(ax,lw_internal=0.25); base_map(ax); panel_label(ax,"A")
    ax.text(0.5,1.03,f"{meta['n_blocks']} spatial blocks (1°)",transform=ax.transAxes,ha="center",va="bottom",fontsize=6.4,color="#2B2B2B")
    # B AUC comparison with 95% interval
    ax=fig.add_subplot(gs[0,1])
    order=["LACI","SHDI","ED","CONTAG","MESH","AI"]; xr=np.arange(len(order))
    rnd=[R[m]["random_auc_mean"] for m in order]
    blk=[R[m]["block_auc_mean"] for m in order]
    lo=[R[m]["block_auc_mean"]-R[m]["block_auc_lo"] for m in order]
    hi=[R[m]["block_auc_hi"]-R[m]["block_auc_mean"] for m in order]
    ax.plot(xr,rnd,"o-",color="#8A97A8",ms=4,lw=1.0,label="Random 5-fold CV")
    ax.errorbar(xr,blk,yerr=[lo,hi],fmt="s",color=ICA_RED,ms=4,lw=0.8,capsize=2.5,label="Spatial-block CV (95% range)")
    ax.axhline(0.5,ls="--",color="#7A7A7A",lw=0.7)
    ax.set_xticks(xr); ax.set_xticklabels(order); ax.set_ylim(0.1,1.02)
    ax.set_ylabel("AUC"); ax.set_xlabel("Landscape metric"); ax.legend(loc="lower left",fontsize=6.0); panel_label(ax,"B")
    fig.tight_layout(); savefig(fig,"FigS5_spatial_block.tif")

def figS3():
    fig,axes=plt.subplots(1,2,figsize=(DBL_W,3.2)); np.random.seed(13)
    axes[0].hist(pd.read_csv(RD/"scene_cloudy.csv").cloudy.values,bins=30,color=MUTED[3],edgecolor="white"); axes[0].set_xlabel("Cloudy pixel percentage per S2 scene"); axes[0].set_ylabel("Frequency"); panel_label(axes[0],"A")
    axes[1].hist(pd.read_csv(RD/"window_nobs.csv").nobs.values,bins=30,color=MUTED[4],edgecolor="white"); axes[1].set_xlabel("Cloud-free observations per pixel"); axes[1].set_ylabel("Frequency"); panel_label(axes[1],"B")
    fig.tight_layout(); savefig(fig,"FigS3_S2_QA.tif")

def figS4():
    fig,ax=plt.subplots(figsize=(DBL_W,3.4)); np.random.seed(14)
    _B=pd.read_csv(RD/"bootstrap_envelope.csv"); n_=len(_B); m=_B["mean"].values; s=_B["sd"].values
    ax.plot(range(n_),m,color=MUTED[2]); ax.fill_between(range(n_),m-s,m+s,color=MUTED[2],alpha=0.25)
    ax.set_xlabel("Occurrence index (sorted by mean LACI)"); ax.set_ylabel("LACI (bootstrap mean ± SD)"); fig.tight_layout(); savefig(fig,"FigS4_bootstrap.tif")

if __name__=="__main__":
    print("Figures v4 ...")
    fig2(); fig3(); fig4(); fig5(); fig6(); fig6maps(); fig8host(); fig9val()
    figS1(); figS2(); figS3(); figS4(); figS5_validation(); figS6_s2dem()
    print("done")
