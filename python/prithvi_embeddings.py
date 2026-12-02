"""
LACI — Step 4 (the only Python step): Prithvi-EO-2.0-tiny-TL inference.

Python is used here only because the foundation model runs on PyTorch. Everything
else in the pipeline is R. Outputs are plain files that R reads directly:

  data/derived/prithvi/embeddings.csv        window_id + 192 class-token features
  data/derived/prithvi/attn/<id>_mean.f32    float32, 197 x 197 (row-major): attention
                                             averaged over all 12 blocks and all heads
  data/derived/prithvi/attn/<id>_last.f32    float32, H x 197 x 197: last block, per head
  data/derived/prithvi/run_info.json         configuration actually used

Checkpoint facts (verified by reading the released state dict):
  encoder.patch_embed.proj.weight  (192, 6, 1, 16, 16)  -> Conv3d, tubelet 1 x 16 x 16
  encoder.pos_embed                (1, 785, 192)        -> 1 CLS + 4 frames x 14 x 14
  encoder.blocks.0..11             timm-style ViT blocks, dim 192
  encoder.temporal_embed_enc / location_embed_enc       (TL variant; not used here)
The composite enters as ONE frame (T = 1): the first 1 + 196 positional embeddings
(CLS + frame 0) are used. Encoder weights are loaded with strict=True.

Usage:
  python python/prithvi_embeddings.py --root .            (from the repository root)
"""
import argparse, json, re, sys
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn as nn
from timm.models.vision_transformer import Block


# --------------------------------------------------------------------------- model
class _Scale(nn.Module):
    """Placeholder holding the 'scale' parameter of the TL temporal/location
    encoders so that the encoder state dict loads strictly (not used at T = 1)."""
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(1))


class _PatchEmbed3D(nn.Module):
    def __init__(self, in_chans, embed_dim, patch=16, tubelet=1):
        super().__init__()
        self.proj = nn.Conv3d(in_chans, embed_dim, kernel_size=(tubelet, patch, patch),
                              stride=(tubelet, patch, patch), bias=True)

    def forward(self, x):                       # x: B, C, T, H, W
        x = self.proj(x)                        # B, D, T, h, w
        return x.flatten(2).transpose(1, 2)     # B, T*h*w, D  (time-major order)


class PrithviEncoder(nn.Module):
    def __init__(self, in_chans=6, embed_dim=192, depth=12, num_heads=3, mlp_ratio=4.0,
                 n_pos=785):
        super().__init__()
        self.patch_embed = _PatchEmbed3D(in_chans, embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n_pos, embed_dim), requires_grad=False)
        self.temporal_embed_enc = _Scale()
        self.location_embed_enc = _Scale()
        norm = nn.LayerNorm            # default eps = 1e-5, as in the official PrithviViT
        self.blocks = nn.ModuleList([Block(embed_dim, num_heads, mlp_ratio, qkv_bias=True,
                                           norm_layer=norm) for _ in range(depth)])
        self.norm = norm(embed_dim)

    def forward(self, x):                       # x: B, C, 1, 224, 224
        t = self.patch_embed(x)                 # B, 196, D
        n = t.shape[1]
        t = t + self.pos_embed[:, 1:1 + n, :]   # frame-0 block of the stored embedding
        cls = (self.cls_token + self.pos_embed[:, :1, :]).expand(t.shape[0], -1, -1)
        t = torch.cat([cls, t], dim=1)
        for blk in self.blocks:
            t = blk(t)
        return self.norm(t)


def load_encoder(ckpt_path, num_heads):
    sd = torch.load(ckpt_path, map_location="cpu")
    sd = sd.get("state_dict", sd.get("model", sd)) if isinstance(sd, dict) else sd
    enc = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}
    if not enc:
        sys.exit("No 'encoder.*' keys in checkpoint: refusing to run with random weights.")
    D = enc["cls_token"].shape[-1]
    depth = 1 + max(int(m.group(1)) for k in enc for m in [re.match(r"blocks\.(\d+)\.", k)] if m)
    model = PrithviEncoder(in_chans=enc["patch_embed.proj.weight"].shape[1], embed_dim=D,
                           depth=depth, num_heads=num_heads, n_pos=enc["pos_embed"].shape[1])
    model.load_state_dict(enc, strict=True)     # fails loudly on any mismatch
    return model.eval(), D, depth


# ------------------------------------------------------------ attention capture
_STORE = []
def _hook(module, inputs, output):
    x = inputs[0]
    B, N, C = x.shape
    qkv = module.qkv(x).reshape(B, N, 3, module.num_heads, C // module.num_heads).permute(2, 0, 3, 1, 4)
    q, k = qkv[0], qkv[1]
    q = getattr(module, "q_norm", nn.Identity())(q)      # identity in Prithvi blocks
    k = getattr(module, "k_norm", nn.Identity())(k)
    a = (q @ k.transpose(-2, -1)) * module.scale
    _STORE.append(a.softmax(dim=-1).detach().cpu())


# ------------------------------------------------------------ normalization stats
def band_stats(cfg_path):
    cfg = json.loads(Path(cfg_path).read_text())
    def find(d, key):
        if isinstance(d, dict):
            if key in d and isinstance(d[key], list) and len(d[key]) == 6:
                return d[key]
            for v in d.values():
                r = find(v, key)
                if r is not None:
                    return r
        return None
    mean, std = find(cfg, "mean"), find(cfg, "std")
    def scalar(d, key):
        if isinstance(d, dict):
            if key in d and isinstance(d[key], int):
                return d[key]
            for v in d.values():
                r = scalar(v, key)
                if r is not None:
                    return r
        return None
    heads = scalar(cfg, "num_heads")
    if mean is None or std is None:
        sys.exit(f"Band mean/std not found in {cfg_path}: refusing to guess normalization.")
    return np.array(mean, "float32"), np.array(std, "float32"), heads


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--checkpoint", default="data/prithvi/Prithvi_EO_V2_tiny_TL.pt")
    ap.add_argument("--config", default="data/prithvi/config.json")
    ap.add_argument("--hf-repo", default="ibm-nasa-geospatial/Prithvi-EO-2.0-tiny-TL")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    root = Path(a.root).resolve()
    ckpt, cfgp = root / a.checkpoint, root / a.config
    if not ckpt.exists() or not cfgp.exists():
        from huggingface_hub import hf_hub_download
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        if not cfgp.exists():
            cfgp = Path(hf_hub_download(a.hf_repo, "config.json", local_dir=ckpt.parent))
        if not ckpt.exists():
            ckpt = Path(hf_hub_download(a.hf_repo, ckpt.name, local_dir=ckpt.parent))

    torch.set_num_threads(a.threads); torch.manual_seed(2024)
    mean, std, heads = band_stats(cfgp)
    model, D, depth = load_encoder(ckpt, num_heads=int(heads or 3))
    for blk in model.blocks:
        blk.attn.register_forward_hook(_hook)

    meta = pd.read_csv(root / "data/derived/windows_meta.csv")
    meta = meta[meta["retained"]]
    out = root / "data/derived/prithvi"; (out / "attn").mkdir(parents=True, exist_ok=True)
    rows = []
    with torch.no_grad():
        for i, wid in enumerate(meta["window_id"]):
            with rasterio.open(root / "data/derived/patches/S2" / f"{wid}.tif") as src:
                x = src.read().astype("float32")            # 6, 224, 224 (B2 B3 B4 B8 B11 B12)
            if mean.max() > 10 and np.nanmax(x) < 2:        # checkpoint stats in HLS DN (x 1e4)
                x = x * 10000.0
            x = (x - mean[:, None, None]) / std[:, None, None]
            t = torch.from_numpy(x)[None, :, None]           # 1, 6, 1, 224, 224
            _STORE.clear()
            tok = model(t)
            att = torch.stack(_STORE, 0)[:, 0]               # L, H, 197, 197
            att.mean(dim=(0, 1)).numpy().astype("<f4").tofile(out / "attn" / f"{wid}_mean.f32")
            att[-1].numpy().astype("<f4").tofile(out / "attn" / f"{wid}_last.f32")
            rows.append([wid] + tok[0, 0].numpy().tolist())
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(meta)}", flush=True)
    cols = ["window_id"] + [f"e{j + 1:03d}" for j in range(D)]
    pd.DataFrame(rows, columns=cols).to_csv(out / "embeddings.csv", index=False)
    info = dict(checkpoint=str(ckpt.name), embed_dim=D, depth=depth, heads=int(heads or 3),
                tokens=197, frames=1, band_mean=mean.tolist(), band_std=std.tolist(),
                n_windows=len(rows), torch=torch.__version__)
    (out / "run_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
