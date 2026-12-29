# -*- coding: utf-8 -*-
"""gpu_fast_render.py -- GPU fast pipeline (stamp bank + scatter blend + GPU finish).

Usage (needs CUDA torch, plus numpy/scipy/pillow):
  python gpu_fast_render.py bank          # build stamp bank once -> work/bank_v2.npz
  python gpu_fast_render.py 140 3000      # alpha (float16 npy) for those Bad Apple frames

Work dir (override with env WALLCARVE_WORK): work/
  vframes3/f%04d.png   Bad Apple frames (480x360, extracted from bad_apple_video.mp4)
Constants to adapt to your footage: RECT, PITCH, SEED (below) and mask_fixed()
(frame -> mask mapping; the BF1 video wall is squared-on -> angle 0, 480x360 -> 740x555 @ (430,95)).
"""
import sys, os, json, math, random, time
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
WS = HERE
sys.path.insert(0, HERE)
sys.path.insert(0, WS)
import _brush as mb            # noqa: E402
import wall_art as wa          # noqa: E402
import bad_apple_wall as B     # noqa: E402

DEV = "cuda"
TS = 200
W = os.environ.get("WALLCARVE_WORK") or os.environ.get("BA_WORK") or os.path.join(HERE, "..", "work")
FRAMES = os.path.join(W, "vframes3")
BANK = os.path.join(W, "bank_v2.npz")

def _load_cfg():
    p = os.path.join(W, "config.json")
    if os.path.exists(p):
        try:
            return json.load(open(p))
        except Exception:
            return {}
    return {}


CFG = _load_cfg()   # written by calibrate.py --write (optional)
RECT = tuple(CFG.get("rect", (250, 95, 1350, 650)))    # drawing area (x0,y0,x1,y1), 1920x1080
ANGLE = float(CFG.get("angle_slope_deg", 0.0))         # wall trim slope (deg); PIL rotate(-ANGLE)
PITCH = 13.5
SEED = 77


def _p():
    p = dict(B.P)
    p.update(seed=SEED, pitch=PITCH, **B.SPECKS)
    return p


def collect(pts, p, seed):
    """replay the exact rng draws of stamp_stable + _brush.variant"""
    items = []
    for (px, py) in pts:
        ix, iy = int(round(px)), int(round(py))
        h = (seed * 1000003) ^ (ix * 73856093) ^ (iy * 19349663)
        rp = random.Random(h & 0x7fffffff)
        sc = p["mark_scale"] * rp.uniform(*p["scale_var"])
        if rp.random() < p.get("cluster_prob", 0.0):
            sc *= rp.uniform(1.2, p.get("cluster_max", 1.35))
        flip = rp.random() < 0.5
        lobe = None
        if rp.random() < p.get("lobe_prob", 0.8):
            amp = rp.uniform(0.06, 0.22)
            env = []
            for k in (2, 3, 4, 5):
                w = rp.uniform(0.3, 1.0)
                ph = rp.uniform(0, 2 * math.pi)
                env.append((k, w, ph))
            lobe = (amp, env)
        el = None
        if rp.random() < p.get("elastic_prob", 0.6):
            amp = rp.uniform(1.5, 4.0); sig = rp.uniform(4, 7)
            nseed = rp.randrange(1 << 30)
            el = (amp, sig, nseed)
        ang = rp.uniform(0, 360)
        br = rp.uniform(*p.get("bright_var", (0.9, 1.1)))
        jx = rp.gauss(0, p["jitter"]); jy = rp.gauss(0, p["jitter"])
        items.append((px, py, sc, flip, lobe, el, ang, br, jx, jy))
    return items


def gauss_kernel(sigma, truncate=4.0):
    rad = int(truncate * sigma + 0.5)
    x = torch.arange(-rad, rad + 1, dtype=torch.float32, device=DEV)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def gauss_filter(t, sigma):
    one = t.dim() == 2
    if one:
        t = t[None, None]
    k = gauss_kernel(sigma); r = (k.numel() - 1) // 2
    x = F.pad(t, (r, r, 0, 0), mode="reflect")
    x = F.conv2d(x, k.view(1, 1, 1, -1))
    x = F.pad(x, (0, 0, r, r), mode="reflect")
    x = F.conv2d(x, k.view(1, 1, -1, 1))
    return x[0, 0] if one else x


def warp_variants(tpl, items):
    """lobe (env) + elastic warp on GPU; returns (B,200,200) float32 numpy"""
    Bn = len(items)
    t = torch.from_numpy(np.asarray(tpl, np.float32)).to(DEV)
    flip = torch.tensor([it[3] for it in items], device=DEV)
    batch = torch.where(flip[:, None, None], t.flip(1)[None], t[None])
    yy, xx = torch.meshgrid(torch.arange(TS, dtype=torch.float32, device=DEV),
                            torch.arange(TS, dtype=torch.float32, device=DEV), indexing="ij")
    cx = cy = (TS - 1) / 2.0
    dx = xx - cx; dy = yy - cy
    r = torch.sqrt(dx * dx + dy * dy); th = torch.atan2(dy, dx)
    amp = [0.0 if it[4] is None else it[4][0] for it in items]
    A = torch.tensor(amp, dtype=torch.float32, device=DEV).view(Bn, 1, 1)
    ENV = torch.zeros((Bn, TS, TS), dtype=torch.float32, device=DEV)
    for i, it in enumerate(items):
        if it[4] is None:
            continue
        e = torch.zeros_like(th)
        for (k, w, ph) in it[4][1]:
            e = e + (w / k) * torch.cos(k * th + ph)
        ENV[i] = e
    rr = r[None] / (1.0 + A * ENV)
    sy = cy + rr * torch.sin(th[None]); sx = cx + rr * torch.cos(th[None])
    grid = torch.stack([2.0 * sx / (TS - 1) - 1.0, 2.0 * sy / (TS - 1) - 1.0], dim=-1)
    w1 = F.grid_sample(batch[:, None], grid, mode="bilinear", padding_mode="zeros", align_corners=True)[:, 0]
    sy2 = yy[None].repeat(Bn, 1, 1).clone(); sx2 = xx[None].repeat(Bn, 1, 1).clone()
    for i, it in enumerate(items):
        if it[5] is None:
            continue
        amp_e, sig, nseed = it[5]
        nr = np.random.default_rng(nseed)
        ny = nr.normal(0, 1, (TS, TS)).astype(np.float32)
        nx = nr.normal(0, 1, (TS, TS)).astype(np.float32)
        gy = gauss_filter(torch.from_numpy(ny).to(DEV), sig)
        gx = gauss_filter(torch.from_numpy(nx).to(DEV), sig)
        sy2[i] = yy + gy * (amp_e / (gy.abs().max() + 1e-6))
        sx2[i] = xx + gx * (amp_e / (gx.abs().max() + 1e-6))
    grid2 = torch.stack([2.0 * sx2 / (TS - 1) - 1.0, 2.0 * sy2 / (TS - 1) - 1.0], dim=-1)
    w2 = F.grid_sample(w1[:, None], grid2, mode="bilinear", padding_mode="zeros", align_corners=True)[:, 0]
    return w2.clamp(0, 1).cpu().numpy()


def build_bank():
    t0 = time.time()
    p = _p()
    cand = B.poisson_points(RECT, PITCH, SEED)
    items = collect(cand, p, SEED)
    wr = warp_variants(mb._load_template(p, None), items)
    stamps = []
    for i, it in enumerate(items):
        px, py, sc, flip, lobe, el, ang, br, jx, jy = it
        im = Image.fromarray((wr[i] * 255).astype(np.uint8), "L")
        nw = max(6, int(round(im.width * sc)))
        im = im.resize((nw, nw), Image.LANCZOS).rotate(ang, resample=Image.BICUBIC, expand=True, fillcolor=0)
        a = np.clip(np.asarray(im).astype(np.float32) / 255.0 * br, 0, 1)
        stamps.append((px, py, int(round(px + jx - a.shape[1] / 2)),
                       int(round(py + jy - a.shape[0] / 2)), a))
    Smax = max(s[4].shape[0] for s in stamps)
    P = np.zeros((len(stamps), Smax, Smax), np.float32)
    for i, s in enumerate(stamps):
        P[i, :s[4].shape[0], :s[4].shape[1]] = s[4]
    np.savez_compressed(BANK, P=P, xs=np.array([s[0] for s in stamps], np.float32),
                        ys=np.array([s[1] for s in stamps], np.float32),
                        x0=np.array([s[2] for s in stamps], np.int32),
                        y0=np.array([s[3] for s in stamps], np.int32),
                        h=np.array([s[4].shape[0] for s in stamps], np.int16),
                        w=np.array([s[4].shape[1] for s in stamps], np.int16))
    print("bank: %d stamps Smax=%d %.1fs" % (len(stamps), Smax, time.time() - t0))


def load_bank():
    z = np.load(BANK)
    return z["P"], z["xs"], z["ys"], z["x0"], z["y0"], z["h"], z["w"]


def splat_gpu(P, x0, y0, h, w, sel):
    Hc, Wc = 1080, 1920
    Smax = P.shape[1]
    Pc = torch.from_numpy(P[sel]).to(DEV)
    x0c = torch.from_numpy(x0[sel].astype(np.int64)).to(DEV)
    y0c = torch.from_numpy(y0[sel].astype(np.int64)).to(DEV)
    hc = torch.from_numpy(h[sel].astype(np.int64)).to(DEV)
    wc = torch.from_numpy(w[sel].astype(np.int64)).to(DEV)
    yy = torch.arange(Smax, device=DEV)
    ys = y0c[:, None, None] + yy[None, :, None]
    xs = x0c[:, None, None] + yy[None, None, :]
    valid = (ys >= 0) & (ys < Hc) & (xs >= 0) & (xs < Wc) & \
            (yy[None, :, None] < hc[:, None, None]) & (yy[None, None, :] < wc[:, None, None]) & (Pc > 0)
    idx = (ys.clamp(0, Hc - 1) * Wc + xs.clamp(0, Wc - 1)).expand_as(Pc)
    src = -torch.log1p(-Pc.clamp(0, 1 - 1e-6)) * valid
    acc = torch.zeros(Hc * Wc, dtype=torch.float32, device=DEV)
    acc.scatter_add_(0, idx.reshape(-1), src.reshape(-1))
    return (1.0 - torch.exp(-acc)).view(Hc, Wc)


_FIN_CACHE = {}


def _fin_fields():
    """the 3 noise fields are identical for every frame (fixed seed) -> build once"""
    if "f" in _FIN_CACHE:
        return _FIN_CACHE["f"]
    p = _p()
    Hh, Ww = 1080, 1920
    f = np.random.default_rng(p["seed"] + 77).normal(0, 1, (Hh, Ww)).astype(np.float32)
    ft = torch.from_numpy(f).to(DEV)
    b = gauss_filter(ft, 0.5) - gauss_filter(ft, 1.6)
    b = b / (b.std() + 1e-6)
    nn = np.random.default_rng(p["seed"]).normal(0, p["noise"], (Hh, Ww)).astype(np.float32)
    nn_t = torch.from_numpy(nn).to(DEV)
    nzr = np.random.default_rng(p["seed"] + 41).normal(0, 1, (Hh, Ww)).astype(np.float32)
    nzt = gauss_filter(torch.from_numpy(nzr).to(DEV), 2.6)
    nzt = torch.clamp(0.72 + 0.55 * nzt / (nzt.std() + 1e-6), 0.25, 1.5)
    _FIN_CACHE["f"] = (b, nn_t, nzt)
    return _FIN_CACHE["f"]


def finish_gpu(a):
    p = _p()
    b, nn_t, nzt = _fin_fields()
    a = torch.clamp(a * (1.0 + p["grain"] * b), 0, 1)
    a = gauss_filter(a, p["blur"])
    h = gauss_filter(a, p["halo_sigma"]) * p["halo_gain"]
    a = 1 - (1 - a) * (1 - torch.clamp(h, 0, 1))
    a = torch.clamp(a * p["amax"], 0, 1) ** p["apow"]
    a = torch.clamp(a + nn_t * a, 0, 1)
    for sig, gain in B.HALO2:
        h2 = gauss_filter(a, sig) * gain * nzt
        a = 1 - (1 - a) * (1 - torch.clamp(h2, 0, 1))
    return a


def mask_fixed(no):
    """Bad Apple frame -> mask on the 1080p canvas with ONE fixed transform for
    every frame: full 480x360 frame fitted into RECT (740x555 at (430,95)),
    angle 0 (the video wall is squared-on; measured trim slope 0.02 deg).
    Do NOT use B.mask_from_crop here: its union branch re-crops/rescales every
    frame by its own ink bbox -> the figure 'breathes'."""
    x0, y0, x1, y1 = RECT
    rw, rh = x1 - x0, y1 - y0
    fr = Image.open(os.path.join(FRAMES, "f%04d.png" % no)).convert("L")
    if abs(ANGLE) > 0.05:
        # slanted wall: rotate the frame to square it up, fit the ink bbox
        fr = fr.rotate(-ANGLE, resample=Image.BILINEAR, expand=True, fillcolor=255)
        arr = np.asarray(fr)
        b = arr < 128
        if not b.any():
            return np.zeros((1080, 1920), bool)
        yy, xx = np.where(b)
        fr = Image.fromarray(arr[yy.min():yy.max() + 1, xx.min():xx.max() + 1])
    cw, ch = fr.size           # straight wall + full frame = union bbox (frame 1 is all black)
    s = min(rw / cw, rh / ch)
    nw, nh = int(round(cw * s)), int(round(ch * s))
    im = fr.resize((nw, nh), Image.BILINEAR)
    canvas = np.full((1080, 1920), 255, np.uint8)
    ox, oy = x0 + (rw - nw) // 2, y0 + (rh - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = np.asarray(im)
    return canvas < 128


def render_alpha(no, bank):
    P, xs, ys, x0, y0, h, w = bank
    p = _p()
    mask = mask_fixed(no)
    ix = np.round(xs).astype(int); iy = np.round(ys).astype(int)
    sel = np.where(mask[iy, ix])[0]
    a_np = splat_gpu(P, x0, y0, h, w, sel).cpu().numpy()
    wa.edge_specks(a_np, mask, list(range(len(sel))), p, random.Random(SEED), SEED)
    a = finish_gpu(torch.from_numpy(a_np).to(DEV))
    return a.cpu().numpy(), len(sel), mask


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "help"
    if mode == "bank":
        build_bank()
    else:
        bank = load_bank()
        for no in [int(x) for x in sys.argv[1:]]:
            t0 = time.time()
            alpha, n, _ = render_alpha(no, bank)
            np.save(os.path.join(W, "alpha_%04d.npy" % no), alpha.astype(np.float16))
            print("frame %d stamps %d %.2fs" % (no, n, time.time() - t0))
