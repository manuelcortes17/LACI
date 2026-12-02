"""NumPy re-implementation of the Prithvi-EO-2.0 encoder (PrithviViT, terratorch):
Conv3d patch embedding (1x16x16) -> + frame-0 sincos pos-embed -> CLS -> 12 timm Blocks
(LayerNorm eps 1e-5, qkv bias, 3 heads, exact-erf GELU) -> final LayerNorm.
Weights are read straight from the released .pt (zip + pickle) without torch."""
from pathlib import Path as _Path
ROOT = _Path(__file__).resolve().parents[2]   # repository root
import zipfile, pickle, collections, numpy as np
from scipy.special import erf

def load_state_dict(path):
    z = zipfile.ZipFile(path)
    root = [n for n in z.namelist() if n.endswith("data.pkl")][0].rsplit("/", 1)[0]
    class Storage:                      # placeholder carrying the storage key
        def __init__(s, key): s.key = key
    def rebuild(storage, offset, size, stride, *a):
        buf = np.frombuffer(z.read(f"{root}/data/{storage.key}"), dtype="<f4")
        n = int(np.prod(size)) if size else 1
        arr = np.lib.stride_tricks.as_strided(buf[offset:], shape=size, strides=[s * 4 for s in stride]) if size else buf[offset:offset+1]
        return np.array(arr, dtype=np.float32).reshape(size)
    class U(pickle.Unpickler):
        def find_class(s, mod, name):
            if name.startswith("_rebuild_tensor"): return rebuild
            if mod == "collections" and name == "OrderedDict": return collections.OrderedDict
            if mod.startswith("torch"): return lambda *a, **k: None
            return super().find_class(mod, name)
        def persistent_load(s, pid): return Storage(pid[2])
    sd = U(z.open(f"{root}/data.pkl")).load()
    return {k[8:]: v for k, v in sd.items() if k.startswith("encoder.")}

class PrithviNP:
    def __init__(self, path, heads=3):
        w = self.w = load_state_dict(path); self.h = heads
        self.D = w["cls_token"].shape[-1]
        self.depth = 1 + max(int(k.split(".")[1]) for k in w if k.startswith("blocks."))
        pw = w["patch_embed.proj.weight"]                     # D, C, 1, 16, 16
        self.Wp = pw.reshape(self.D, -1).T                    # (C*16*16, D), order C, kh, kw
        self.bp = w["patch_embed.proj.bias"]
        self.pos = w["pos_embed"][0, :197]                     # CLS + frame-0 block

    @staticmethod
    def ln(x, g, b, eps=1e-5):
        m = x.mean(-1, keepdims=True); v = ((x - m) ** 2).mean(-1, keepdims=True)
        return (x - m) / np.sqrt(v + eps) * g + b

    def forward(self, img):                                   # img: 6, 224, 224 (standardized)
        C = img.shape[0]
        p = img.reshape(C, 14, 16, 14, 16).transpose(1, 3, 0, 2, 4).reshape(196, C * 256)
        x = p @ self.Wp + self.bp + self.pos[1:]
        x = np.vstack([self.w["cls_token"][0] + self.pos[:1], x])   # 197, D
        attn_all = []
        H, D = self.h, self.D; hd = D // H
        for i in range(self.depth):
            g = lambda n: self.w[f"blocks.{i}.{n}"]
            y = self.ln(x, g("norm1.weight"), g("norm1.bias"))
            qkv = (y @ g("attn.qkv.weight").T + g("attn.qkv.bias")).reshape(197, 3, H, hd).transpose(1, 2, 0, 3)
            q, k, v = qkv[0], qkv[1], qkv[2]                    # H, N, hd
            a = q @ k.transpose(0, 2, 1) * hd ** -0.5
            a = np.exp(a - a.max(-1, keepdims=True)); a /= a.sum(-1, keepdims=True)
            attn_all.append(a)
            o = (a @ v).transpose(1, 0, 2).reshape(197, D)
            x = x + o @ g("attn.proj.weight").T + g("attn.proj.bias")
            y = self.ln(x, g("norm2.weight"), g("norm2.bias"))
            y = y @ g("mlp.fc1.weight").T + g("mlp.fc1.bias")
            y = 0.5 * y * (1 + erf(y / np.sqrt(2)))
            x = x + y @ g("mlp.fc2.weight").T + g("mlp.fc2.bias")
        x = self.ln(x, self.w["norm.weight"], self.w["norm.bias"])
        A = np.stack(attn_all)                                # L, H, 197, 197
        return x[0], A.mean((0, 1)), A[-1]

MEAN = np.array([1087., 1342., 1433., 2734., 1958., 1363.], np.float32)   # terratorch PRITHVI_V2_MEAN
STD  = np.array([2248., 2179., 2178., 1850., 1242., 1049.], np.float32)   # terratorch PRITHVI_V2_STD
