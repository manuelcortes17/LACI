"""
Shared cartographic identity for the LACI manuscript, reproducing exactly the
visual language of the LACI project:
  - ggplot2 gray theme: panel background grey90 (#E5E5E5), white major gridlines,
    no minor gridlines
  - Colombian territory base fill teal #449c8c
  - coord_equal aspect
  - tidyterra hypsometric "america" palette for continuous surfaces
Source of truth: the official GitHub repository
https://github.com/AgroQuant-ICA/Potential-Distribution-of-Bactericera-cockerelli
"""
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# ---- Exact identity constants from the reference repository ----
PANEL_BG      = "#E5E5E5"     # ggplot2 grey90 (panel, with white gridlines)
GRID_COL      = "white"
COLOMBIA_FILL = "#9E9E9E"     # territory fill: grey darker than the grey90 panel
BOUND_COL     = "#000000"     # departmental / national divisions: thin black
DEPT_LINE     = "#000000"

# ---- tidyterra hypsometric "america" palette (land hypsometric tints) ----
AMERICA = ["#3E7B4F", "#6DA361", "#9BC079", "#C9D98F", "#E4E0A3",
           "#E2C77E", "#CBA25C", "#A97C45", "#835B34", "#F2ECE3"]
CMAP_AMERICA = LinearSegmentedColormap.from_list("america", AMERICA, N=256)

# Muted qualitative palette (tidyterra muted) for categories / correlations
MUTED = ["#C6B4B1", "#A58873", "#5C706A", "#A1C1A1", "#7B90A4",
         "#4C6A92", "#D1C78D", "#A49760", "#B98A76", "#6B8E7B"]
CMAP_MUTED = LinearSegmentedColormap.from_list("muted", MUTED, N=256)

# Warm sequential for host density (single-hue, atlas style)
WARM = ["#F5EFE3", "#EAD3A8", "#DCAE6E", "#C9803F", "#A9542B", "#7C3320"]
CMAP_WARM = LinearSegmentedColormap.from_list("warm", WARM, N=256)

# tidyterra scale_fill_whitebox_c("deep") — deep-water blues → yellow → red
DEEP = ["#3A2C63","#3E4B90","#3E71A9","#4A98B8","#68B5B4","#95CC9B",
        "#C8DD82","#F0D96F","#F09E48","#D45B29","#8D2E14"]
CMAP_DEEP = LinearSegmentedColormap.from_list("deep", DEEP, N=256)

# Per-crop qualitative colours for the six Solanaceae hosts.
# Red is deliberately excluded (reserved for occurrence points).
CROP_COLORS = {
    "potato":  "#7B4B23",   # papa — brown
    "tomato":  "#E0A030",   # tomate — amber
    "pepper":  "#E8C84B",   # pimentón — yellow
    "chilleetc":"#8A6BB0",  # ají — purple
    "eggplant":"#3F6FA3",   # berenjena — blue
    "tobacco": "#5F8D4E",   # tabaco — green
}
CROP_LABELS = {
    "potato":"Potato (Solanum tuberosum)",
    "tomato":"Tomato (Solanum lycopersicum)",
    "pepper":"Pepper (Capsicum annuum)",
    "chilleetc":"Chili (Capsicum spp.)",
    "eggplant":"Eggplant (Solanum melongena)",
    "tobacco":"Tobacco (Nicotiana tabacum)",
}

# ICA-confirmed department accent
ICA_RED = "#B33A1E"

SAVE_KW = dict(dpi=570, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
DBL_W = 7.2   # inches, 183 mm double column
SGL_W = 3.5   # inches, 89 mm single column

def apply_theme():
    for cm in (CMAP_AMERICA, CMAP_MUTED, CMAP_WARM, CMAP_DEEP):
        mpl.colormaps.register(cm, force=True)
    plt.rcParams.update({
        "axes.facecolor":  PANEL_BG,
        "figure.facecolor":"white",
        "axes.edgecolor":  "white",
        "axes.linewidth":  0.8,
        "axes.grid":       True,
        "grid.color":      GRID_COL,
        "grid.linewidth":  0.6,
        "axes.axisbelow":  True,
        "axes.labelcolor": "#2B2B2B",
        "xtick.color":     "#2B2B2B",
        "ytick.color":     "#2B2B2B",
        "font.family":     "DejaVu Sans",
        "font.size":       8,
        "axes.labelsize":  8,
        "legend.fontsize": 7,
        "axes.titlesize":  0,
    })

def panel_label(ax, letter, pad=0.02, bg="white"):
    ax.text(pad, 1-pad, letter, transform=ax.transAxes,
            fontsize=9, fontweight="bold", va="top", ha="left",
            bbox=dict(facecolor=bg, edgecolor="none", pad=1.4, alpha=0.85))

def colombia_clip(ax, artists, colombia):
    """Clip artists to Colombia mainland polygon."""
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as MplPath
    geom = colombia.geometry.iloc[0]
    if geom.geom_type == "MultiPolygon":
        geom = max(list(geom.geoms), key=lambda p: p.area)
    verts = np.array(geom.exterior.coords)
    codes = [MplPath.MOVETO] + [MplPath.LINETO]*(len(verts)-2) + [MplPath.CLOSEPOLY]
    patch = PathPatch(MplPath(verts, codes), transform=ax.transData,
                      facecolor="none", edgecolor="none", linewidth=0)
    ax.add_patch(patch)
    for a in artists:
        a.set_clip_path(patch)
    return patch

def build_colombia_dem(res=0.04):
    """Synthetic but geographically plausible Andean relief.

    NB: as of v4 the hillshade base is no longer used in the manuscript maps
    (replaced by a flat teal territory fill).
    Retained only for the optional supplementary S2/DEM figure.
    """
    from scipy.ndimage import gaussian_filter
    x = np.arange(-79.5, -66.0, res); y = np.arange(-4.5, 13.2, res)
    X, Y = np.meshgrid(x, y)
    lon_occ = -77.6 + 0.06*(Y-1.0); occ = 3000*np.exp(-((X-lon_occ)**2)/0.35 - ((Y-4.0)**2)/80)
    lon_cen = -76.3 + 0.05*(Y-1.0); cen = 3800*np.exp(-((X-lon_cen)**2)/0.30 - ((Y-4.5)**2)/80)
    lon_ori = -75.0 + 0.10*(Y-1.0); ori = 3400*np.exp(-((X-lon_ori)**2)/0.45 - ((Y-4.5)**2)/100)
    snsm = 5000*np.exp(-((X+73.7)**2)/0.10 - ((Y-10.85)**2)/0.20)
    mac  = 1500*np.exp(-((X+73.9)**2)/0.15 - ((Y-2.7)**2)/0.35)
    base = 150 + np.random.RandomState(3).randn(*X.shape)*20
    noise = gaussian_filter(np.random.RandomState(5).randn(*X.shape), sigma=2)*80
    dem = np.clip(base + occ+cen+ori+snsm+mac + noise, 0, 6000)
    return X, Y, dem

def north_arrow(ax, x=0.93, y=0.93, size=0.09, color="#000000"):
    """Simple solid black triangle pointing north (no letter)."""
    from matplotlib.patches import Polygon as _Poly
    w=size*0.42
    tri=[(x, y), (x-w/2, y-size), (x+w/2, y-size)]
    ax.add_patch(_Poly(tri, closed=True, transform=ax.transAxes,
                       facecolor=color, edgecolor=color, linewidth=0.4,
                       zorder=10, clip_on=False))

def _fmt_km(v):
    return (f"{v:g}")

def _checker_double(ax, fx, fy, frac, n, height, ec_lw=0.35):
    """Two-row black/white checkerboard bar (offset rows), thin and small."""
    seg=frac/n; h=height/2.0
    for i in range(n):
        top="black" if i%2==0 else "white"
        bot="white" if i%2==0 else "black"
        ax.add_patch(plt.Rectangle((fx+i*seg,fy+h),seg,h,transform=ax.transAxes,
                     facecolor=top,edgecolor="black",linewidth=ec_lw,zorder=9,clip_on=False))
        ax.add_patch(plt.Rectangle((fx+i*seg,fy),seg,h,transform=ax.transAxes,
                     facecolor=bot,edgecolor="black",linewidth=ec_lw,zorder=9,clip_on=False))

def scale_bar_geo(ax, length_km=200, loc=(0.05,0.06), height=0.016, n=4,
                  fontsize=5.0):
    """Small, thin, DOUBLE-row checkerboard scale bar for a geographic
    (lon/lat, degrees) axis, in the project style.
    `length_km` total length (≈200 km for the Colombian extent)."""
    import numpy as _np
    x0,x1=ax.get_xlim(); y0,y1=ax.get_ylim()
    km_per_deg_lon=111.32*_np.cos(_np.radians((y0+y1)/2.0))
    frac=(length_km/km_per_deg_lon)/(x1-x0)      # bar length as axes fraction
    fx,fy=loc; seg=frac/n
    _checker_double(ax, fx, fy, frac, n, height)
    for i in (0, n):
        ax.text(fx+i*seg, fy+height+0.005, _fmt_km(length_km/n*i),
                transform=ax.transAxes, ha="center", va="bottom",
                fontsize=fontsize, color="#000000", zorder=9)
    ax.text(fx+frac+0.010, fy+height/2, "km", transform=ax.transAxes, ha="left",
            va="center", fontsize=fontsize, color="#000000", zorder=9)

def scale_bar_px(ax, label="1 km", loc=(0.05,0.06), frac=0.45, height=0.05,
                 n=4, fontsize=6):
    """Small, thin, DOUBLE-row checkerboard scale bar for a pixel-space patch.
    `frac` is the bar length as a fraction of the patch width; `label` is the
    total ground length it represents."""
    fx,fy=loc
    _checker_double(ax, fx, fy, frac, n, height, ec_lw=0.45)
    ax.text(fx+frac/2, fy+height+0.02, label, transform=ax.transAxes, ha="center",
            va="bottom", fontsize=fontsize, color="#000000", fontweight="bold", zorder=9)

import geopandas as _gpd
_DEPTS = None
def load_departments():
    """Official 32-department layer (Departamentos2010WGS84.shp), cached."""
    global _DEPTS
    if _DEPTS is None:
        from pathlib import Path as _P
        base = _P(__file__).resolve().parents[2] / "data" / "boundaries"
        _DEPTS = _gpd.read_file(base/"Departamentos2010WGS84.shp").to_crs(4326)
    return _DEPTS

_DEPT_DISSOLVED = None
def dept_outline():
    """Cached national outline derived from the departments layer (single
    source of truth for the international border — avoids a doubled outline)."""
    global _DEPT_DISSOLVED
    if _DEPT_DISSOLVED is None:
        _DEPT_DISSOLVED = load_departments().dissolve()
    return _DEPT_DISSOLVED

def add_departments(ax, lw_internal=0.35, lw_border=None, color=DEPT_LINE, zorder=6):
    """Draw fine black boundary lines from the departments layer only.
    `d.boundary` already contains the international perimeter exactly once,
    so no separate dissolved outline is added — this avoids the doubled,
    thickened international border."""
    load_departments().boundary.plot(ax=ax, color=color, linewidth=lw_internal, zorder=zorder)

def flat_base(ax, colombia=None, depts=True):
    """Grey territory fill (from the departments layer) on the grey90 panel,
    with fine black departmental divisions and a single national outline."""
    ax.set_facecolor(PANEL_BG)
    load_departments().plot(ax=ax, facecolor=COLOMBIA_FILL, edgecolor="none",
                            linewidth=0, alpha=1.0, zorder=1)
    if depts:
        add_departments(ax)
