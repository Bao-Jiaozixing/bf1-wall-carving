# -*- coding: utf-8 -*-
"""mark_brush.py -- calibrated hammer-strike mark brush (letter painting).

Final calibrated state (2026-12-27) for the "hammer strikes" wall letters:
  * template = the real strike mark cut out of the close-up screenshot
    (2D quadratic background fit, see extract_mark); fill_center=False keeps the
    natural slightly-lighter pit centre.
  * each stamp gets mirrored / lobe-warped / rotated / rescaled / brightness jitter
  * strokes are a chain of stamps at pitch ~6.4 px with a hole-fill pass
  * real-mottle texture (band-pass of the close-up mark) is tiled 1:1 over the
    stroke, plus fine grain and 260 light pits  -> the crumbly "charred" look
  * multiply blend with k=(0.30,0.31,0.34) keeps the wall texture underneath

Usage:
    from mark_brush import build_B, build_A, BASE_B, BASE_A, extract_mark
    img = build_B(BASE_B, src=r"...\\snow-band-number.jpg", mark_img=r"...\\world-run-iron.jpg")
    img.save(r"...\\snow-band-number-B.png")

Binary assets shipped with the skill (assets/):
    mark_template_200.npy  = extract_mark(200, fill_center=False)
    mark_bp_texture_72.npy = band-pass mottle texture of the mark centre
If both assets exist they are used directly (no screenshot needed).
"""
import math, random, os
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

MARK_IMG = None   # path of the close-up screenshot that contains one strike mark
SRC = None        # default base image

def _cubic(p0, p1, p2, p3, n=260):
    t = np.linspace(0, 1, n)[:, None]
    p0, p1, p2, p3 = map(np.array, (p0, p1, p2, p3))
    return ((1-t)**3)*p0 + 3*((1-t)**2)*t*p1 + 3*(1-t)*t*t*p2 + (t**3)*p3

SEGS = [
    _cubic((9, 5), (2, 52), (2, 120), (7, 172)),
    _cubic((9, 5), (50, 2), (96, 4), (112, 24), 130),
    _cubic((112, 24), (124, 42), (119, 69), (92, 80), 130),
    _cubic((92, 80), (65, 87), (32, 85), (7, 85), 100),
    _cubic((7, 85), (32, 85), (52, 85), (70, 85), 90),
    _cubic((70, 85), (104, 83), (126, 101), (126, 127), 130),
    _cubic((126, 127), (126, 154), (104, 171), (68, 172), 130),
    _cubic((68, 172), (43, 173), (21, 172), (7, 172), 90),
]
DESIGN_W, DESIGN_H = 128, 178

# ---------------- template ----------------
def extract_mark(size=200, fill_center=False, mark_img=None):
    im = Image.open(mark_img or MARK_IMG).convert("L")
    g = np.asarray(im).astype(float)
    CX, CY = 1146.4, 540.3
    R = 150
    x0, y0 = int(round(CX)) - R, int(round(CY)) - R
    S = 2 * R
    crop = g[y0:y0 + S, x0:x0 + S]
    yy, xx = np.mgrid[0:S, 0:S].astype(float)
    xx -= R; yy -= R
    X = np.stack([np.ones(S * S), xx.ravel(), yy.ravel(),
                  (xx ** 2).ravel(), (xx * yy).ravel(), (yy ** 2).ravel()], axis=1)
    v = crop.ravel()
    mask = v > 110
    for _ in range(4):
        coef, *_ = np.linalg.lstsq(X[mask], v[mask], rcond=None)
        fit = X @ coef
        resid = v - fit
        mask = (resid > -12) & (v > 90)
    bg = fit.reshape(S, S)
    al_full = np.clip((bg - crop) / (bg - 30), 0, 1)
    # take the central size x size
    off = R - size // 2
    al = al_full[off:off + size, off:off + size]
    yy2, xx2 = np.mgrid[0:size, 0:size]
    r = np.sqrt((xx2 - size / 2) ** 2 + (yy2 - size / 2) ** 2)
    # noise floor + normalise so ring/core saturates
    al = np.clip((al - 0.07) / 0.93, 0, 1)
    core = al[al > 0.25]
    if core.size:
        al = np.clip(al / np.percentile(core, 88), 0, 1)
    win = np.clip((size / 2 - 4 - r) / 26.0, 0, 1)
    al = al * win
    # drop stray blobs
    m = al > 0.12
    lbl, n = ndi.label(m)
    keep = np.zeros_like(m)
    for i in range(1, n + 1):
        ys, xs = np.where(lbl == i)
        if len(ys) < 40 or np.sqrt((xs - size / 2) ** 2 + (ys - size / 2) ** 2).mean() > 70:
            continue
        keep |= (lbl == i)
    keep = ndi.binary_dilation(keep, iterations=3)
    al = al * keep
    if fill_center:
        nr = np.random.default_rng(3)
        nz = ndi.gaussian_filter(nr.normal(0, 1, al.shape), 1.5)
        nz = 0.05 * nz / (np.abs(nz).max() + 1e-6)
        disc = np.clip((26.0 - r) / 7.0, 0, 1) * 0.97 + np.clip((36.0 - r) / 12.0, 0, 1) * 0.25
        disc = np.clip(disc + nz * (r < 34), 0, 1)
        al = np.maximum(al, disc * keep)
    return al.astype(np.float32)


def elastic_warp(a, rng, amp=4.0, sigma=7.0):
    H, W = a.shape
    nr = np.random.default_rng(rng.randrange(1 << 30))
    dy = ndi.gaussian_filter(nr.normal(0, 1, a.shape), sigma)
    dx = ndi.gaussian_filter(nr.normal(0, 1, a.shape), sigma)
    dy *= amp / (np.abs(dy).max() + 1e-6)
    dx *= amp / (np.abs(dx).max() + 1e-6)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    return ndi.map_coordinates(a, [yy + dy, xx + dx], order=1, mode="constant", cval=0.0)

def angular_warp(a, rng, amp_deg=16.0):
    H, W = a.shape
    cy, cx = (H - 1) / 2, (W - 1) / 2
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dy, dx = yy - cy, xx - cx
    r = np.sqrt(dx * dx + dy * dy)
    th = np.arctan2(dy, dx)
    k1 = rng.choice([1, 2, 3]); ph1 = rng.uniform(0, 2 * math.pi)
    k2 = rng.choice([2, 3, 4]); ph2 = rng.uniform(0, 2 * math.pi)
    dth = (rng.uniform(0.5, 1.0) * np.sin(k1 * th + ph1) +
           rng.uniform(0.2, 0.6) * np.sin(k2 * th + ph2)) * math.radians(amp_deg)
    th2 = th + dth
    return ndi.map_coordinates(a, [cy + r * np.sin(th2), cx + r * np.cos(th2)],
                               order=1, mode="constant", cval=0.0)

def add_spikes(a, rng, n=4):
    """extra procedural embers/spikes so silhouettes differ"""
    H, W = a.shape
    cy, cx = (H - 1) / 2, (W - 1) / 2
    out = a.copy()
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    for _ in range(n):
        ang = rng.uniform(0, 2 * math.pi)
        r0 = rng.uniform(14, 26)
        r1 = r0 + rng.uniform(18, 40)
        w0 = rng.uniform(2.0, 4.5)
        ca, sa = math.cos(ang), math.sin(ang)
        px = (xx - cx) * ca + (yy - cy) * sa
        py = -(xx - cx) * sa + (yy - cy) * ca
        t = (px - r0) / max(1e-6, (r1 - r0))
        inside = (t >= 0) & (t <= 1)
        width = w0 * (1 - np.clip(t, 0, 1)) ** 1.2 + 0.5
        s = np.where(inside, np.clip(1 - np.abs(py) / width, 0, 1), 0.0)
        s = ndi.gaussian_filter(s.astype(np.float32), 0.8) * rng.uniform(0.55, 0.9)
        out = np.maximum(out, s)
    return out

def radial_lobe_warp(a, rng, amp=0.22):
    """per-angle stretch of the radius so the whole blob changes silhouette"""
    H, W = a.shape
    cy, cx = (H - 1) / 2, (W - 1) / 2
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dy, dx = yy - cy, xx - cx
    r = np.hypot(dx, dy)
    th = np.arctan2(dy, dx)
    env = np.zeros_like(th)
    for k in (2, 3, 4, 5):
        env += rng.uniform(0.3, 1.0) / k * np.cos(k * th + rng.uniform(0, 2 * math.pi))
    rr = r / (1.0 + amp * env)
    return ndi.map_coordinates(a, [cy + rr * np.sin(th), cx + rr * np.cos(th)],
                               order=1, mode="constant", cval=0.0)


def resample(poly, step):
    out = [poly[0]]; acc = 0.0; prev = poly[0]
    for p in poly[1:]:
        d = np.linalg.norm(p - prev)
        if d < 1e-9:
            continue
        t = 0.0
        while acc + (1 - t) * d >= step:
            t += (step - acc) / d
            out.append(prev + (p - prev) * t)
            acc = 0.0
        acc += (1 - t) * d
        prev = p
    return np.array(out)

def paste_max(canvas, stamp, cx, cy):
    H, W = canvas.shape
    h, w = stamp.shape
    x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
    xa, ya = max(x0, 0), max(y0, 0)
    xb, yb = min(x0 + w, W), min(y0 + h, H)
    if xb <= xa or yb <= ya:
        return
    sub = stamp[ya - y0:yb - y0, xa - x0:xb - x0]
    region = canvas[ya:yb, xa:xb]
    region[:] = 1 - (1 - region) * (1 - sub)


def band_noise(shape, seed, s1=1.2, s2=4.0):
    nr = np.random.default_rng(seed)
    f = nr.normal(0, 1, shape)
    b = ndi.gaussian_filter(f, s1) - ndi.gaussian_filter(f, s2)
    return b / (b.std() + 1e-6)

def variant(tpl, rng, scale, p):
    """one strike: mirror + lobe warp + elastic warp + rotate + scale + brightness jitter"""
    a = tpl
    if rng.random() < 0.5:
        a = a[:, ::-1]
    if rng.random() < p.get("lobe_prob", 0.8):
        a = radial_lobe_warp(a, rng, amp=rng.uniform(0.06, 0.22))
    if rng.random() < p.get("elastic_prob", 0.6):
        a = elastic_warp(a, rng, amp=rng.uniform(1.5, 4.0), sigma=rng.uniform(4, 7))
    im = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8), "L")
    nw = max(6, int(round(im.width * scale)))
    im = im.resize((nw, nw), Image.LANCZOS)
    im = im.rotate(rng.uniform(0, 360), resample=Image.BICUBIC, expand=True, fillcolor=0)
    a = np.asarray(im).astype(np.float32) / 255.0
    return np.clip(a * rng.uniform(*p.get("bright_var", (0.9, 1.1))), 0, 1)

# ---------------- calibrated parameters ----------------
BASE_B = dict(seed=77, pitch=6.4, mark_scale=0.115, scale_var=(0.9, 1.25), jitter=1.0, blur=1.0, noise=0.12,
              k=(0.30, 0.31, 0.34), amax=0.92, apow=1.15, bright_var=(0.8, 1.15), cluster_prob=0.25,
              cluster_max=1.35, taper=0.18, taper_span=0.12, specks=600, speck_rad=14,
              speck_r=(0.4, 1.15), speck_a=(0.04, 0.18), halo_gain=0.38, halo_sigma=3.6,
              pressure=0.26, pressure_sigma=6, p_lo=0.7, p_hi=1.3, p_pow=1.1,
              fill=True, fill_thresh=0.6, fill_scale=0.95, grain=0.2, mottle=0.0, real_mottle=0.55,
              pits=260, pit_r=(0.9, 2.6), pit_depth=(0.3, 0.65),
              x_stretch=1.12, angle=9.0, center=(935, 430), scale=1.0)

BASE_A = dict(BASE_B)   # same brush; A additionally uses its own geometry (see GEO_A)
BASE_A.update(angle=0.0, center=None, scale=1.0, x_stretch=1.0, gap=(0.70, 0.82), gap_drop=0.9)

# real A geometry measured on the screenshot (row scans of alpha>0.4)
GEO_A = dict(apex=(959.0, 447.0), lfoot=(851.0, 595.0), rfoot=(1027.0, 611.0),
             bar=(884.0, 532.5, 1002.0, 531.0))

def _cubic_pts(p0, p1, p2, p3, n=160):
    t = np.linspace(0, 1, n)[:, None]
    p0, p1, p2, p3 = map(np.array, (p0, p1, p2, p3))
    return ((1-t)**3)*p0 + 3*((1-t)**2)*t*p1 + 3*(1-t)*t*t*p2 + (t**3)*p3

def segs_from_geo(g=GEO_A):
    A = np.array(g["apex"]); L = np.array(g["lfoot"]); R = np.array(g["rfoot"])
    bl = np.array([g["bar"][0], g["bar"][1]]); br = np.array([g["bar"][2], g["bar"][3]])
    def bow(p, q, k=0.02):
        d = q - p
        nrm = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)
        return p + d * 0.33 + nrm * k * np.linalg.norm(d), p + d * 0.66 + nrm * k * np.linalg.norm(d)
    c1, c2 = bow(A, L, 0.015); c3, c4 = bow(A, R, -0.01); c5, c6 = bow(bl, br, 0.004)
    return [_cubic_pts(A, c1, c2, L), _cubic_pts(A + [1, 1], c3, c4, R), _cubic_pts(bl, c5, c6, br)]

def _tiled_texture(H, W, seed, T):
    nr = np.random.default_rng(seed + 31)
    tile = T.shape[0]; jit = 20
    M = np.zeros((H, W), dtype=np.float32)
    for yy0 in range(-jit, H, tile - jit):
        for xx0 in range(-jit, W, tile - jit):
            t = T
            if nr.random() < 0.5: t = t[::-1]
            if nr.random() < 0.5: t = t[:, ::-1]
            t = np.rot90(t, int(nr.integers(0, 4)))
            y0 = yy0 + int(nr.integers(0, jit)); x0 = xx0 + int(nr.integers(0, jit))
            y1 = min(H, y0 + t.shape[0]); x1 = min(W, x0 + t.shape[1])
            ya, xa = max(0, y0), max(0, x0)
            if y1 <= ya or x1 <= xa: continue
            M[ya:y1, xa:x1] = t[ya - y0:y1 - y0, xa - x0:x1 - x0]
    return M

def _finish(alpha, p):
    """grain -> real mottle -> pits -> blur -> halo -> gamma -> noise"""
    H, W = alpha.shape
    if p.get("grain", 0) > 0:
        alpha = np.clip(alpha * (1.0 + p["grain"] * band_noise((H, W), p["seed"] + 77, 0.5, 1.6)), 0, 1)
    if p.get("real_mottle", 0) > 0:
        T = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "mark_bp_texture_72.npy"))
        alpha = np.clip(alpha * np.clip(1.0 + p["real_mottle"] * _tiled_texture(H, W, p["seed"], T), 0.2, 1.35), 0, 1)
    if p.get("pits", 0) > 0:
        nr = np.random.default_rng(p["seed"] + 99)
        holes = np.zeros_like(alpha)
        ys = nr.integers(0, H, p["pits"]); xs = nr.integers(0, W, p["pits"])
        for y, x in zip(ys, xs):
            if alpha[y, x] > 0.5:
                r = nr.uniform(*p.get("pit_r", (0.8, 2.2))); a = nr.uniform(*p.get("pit_depth", (0.35, 0.8)))
                yy, xx = np.mgrid[max(0, y-4):y+5, max(0, x-4):x+5]
                d = np.hypot(xx - x, yy - y)
                holes[yy, xx] = np.maximum(holes[yy, xx], np.clip((r + 0.7 - d) / 1.4, 0, 1) * a)
        alpha = alpha * (1 - holes)
    alpha = ndi.gaussian_filter(alpha, p["blur"])
    if p.get("halo_gain", 0) > 0:
        halo = ndi.gaussian_filter(alpha, p.get("halo_sigma", 3.6)) * p["halo_gain"]
        alpha = 1 - (1 - alpha) * (1 - np.clip(halo, 0, 1))
    alpha = np.clip(alpha * p.get("amax", 1.0), 0, 1) ** p.get("apow", 1.0)
    if p.get("noise", 0) > 0:
        n = np.random.default_rng(p["seed"]).normal(0, p["noise"], alpha.shape).astype(np.float32)
        alpha = np.clip(alpha + n * alpha, 0, 1)
    return alpha

def _stamp_path(alpha, segs, tf, p, rng, tpl, skip_gap=None):
    pitch = p["pitch"]; placed = []
    for si, s in enumerate(segs):
        pts = resample(s, pitch)
        pts = np.vstack([s[0][None, :], pts, s[-1][None, :]])
        n = len(pts)
        for i, pt in enumerate(pts):
            x0, y0 = tf(pt)
            if any((x0 - q[0]) ** 2 + (y0 - q[1]) ** 2 < (pitch * 0.40) ** 2 for q in placed): continue
            t = i / max(1, n - 1); edge = min(t, 1 - t)
            if skip_gap is not None and skip_gap(si, t) and rng.random() < p.get("gap_drop", 0.9): continue
            placed.append((x0, y0))
            x = x0 + rng.gauss(0, p["jitter"]); y = y0 + rng.gauss(0, p["jitter"])
            sc = p["mark_scale"] * rng.uniform(*p["scale_var"])
            f = min(1.0, 0.35 + edge / max(1e-6, p.get("taper_span", 0.12)) * (1 - 0.35))
            sc *= 1 - p.get("taper", 0.0) * (1 - f)
            if rng.random() < p.get("cluster_prob", 0.0):
                sc *= rng.uniform(1.2, p.get("cluster_max", 1.35))
            paste_max(alpha, variant(tpl, rng, sc, p), x, y)
    # hole-fill pass: no gaps along the centre line
    if p.get("fill", True):
        for si, s in enumerate(segs):
            fpts = resample(s, 3.0)
            fn = max(1, len(fpts) - 1)
            for fi, pt in enumerate(fpts):
                if skip_gap is not None and skip_gap(si, fi / fn): continue
                x0, y0 = tf(pt); xi, yi = int(round(x0)), int(round(y0))
                win = alpha[max(0, yi-4):yi+5, max(0, xi-4):xi+5]
                if win.size and win.max() < p.get("fill_thresh", 0.6):
                    paste_max(alpha, variant(tpl, rng, p["mark_scale"] * p.get("fill_scale", 0.95), p),
                              x0 + rng.gauss(0, 0.6), y0 + rng.gauss(0, 0.6))
    return alpha

def _compose(src_rgb, alpha_frame, p):
    arr = np.asarray(src_rgb).astype(np.float32)
    out = arr.copy()
    for c, kc in enumerate(p["k"]):
        out[..., c] = arr[..., c] * (1 - alpha_frame * (1 - kc))
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))

def _load_template(p, mark_img=None):
    assets = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "mark_template_200.npy")
    if os.path.exists(assets) and mark_img is None:
        return np.load(assets)
    return extract_mark(200, fill_center=False, mark_img=mark_img)

def build_B(p=None, src=None, mark_img=None, char_path=None, design=None):
    """Draw the letter B (or any glyph via resample of pb6.SEGS) on the wall."""
    p = dict(BASE_B if p is None else p)
    src = src or SRC
    rng = random.Random(p["seed"])
    tpl = _load_template(p, mark_img)
    PAD = 120
    W0, H0 = DESIGN_W + 2 * PAD, DESIGN_H + 2 * PAD
    alpha = np.zeros((H0, W0), dtype=np.float32)
    sx = p.get("x_stretch", 1.12)
    def tf(pt):
        return ((pt[0] - DESIGN_W / 2) * sx + DESIGN_W / 2 + PAD, pt[1] + PAD)
    segs = char_path if char_path is not None else SEGS
    alpha = _stamp_path(alpha, segs, tf, p, rng, tpl)
    # specks
    if p.get("specks", 0):
        nr = np.random.default_rng(p["seed"] + 5)
        for _ in range(p["specks"]):
            s = segs[rng.randrange(len(segs))]
            pt = tf(s[rng.randrange(len(s))]) + nr.normal(0, p.get("speck_rad", 12), 2)
            r = rng.uniform(*p.get("speck_r", (0.45, 1.25))); a = rng.uniform(*p.get("speck_a", (0.05, 0.22)))
            yy, xx = np.mgrid[max(0, int(pt[1]-3)):min(H0, int(pt[1]+4)), max(0, int(pt[0]-3)):min(W0, int(pt[0]+4))]
            if yy.size == 0: continue
            d = np.hypot(xx - pt[0], yy - pt[1])
            al = (np.clip((r + 0.7 - d) / 1.4, 0, 1) * a).astype(np.float32)
            reg = alpha[yy, xx]; np.maximum(reg, al, out=reg)
    if p.get("pressure", 0) > 0:
        pr = ndi.gaussian_filter(np.random.default_rng(p["seed"] + 9).normal(1.0, p["pressure"], (H0, W0)),
                                 p.get("pressure_sigma", 6))
        pr = pr / pr.mean()
        alpha = alpha * np.clip(pr, p.get("p_lo", 0.7), p.get("p_hi", 1.3)) ** p.get("p_pow", 1.1)
    alpha = _finish(alpha, p)
    m = Image.fromarray((np.clip(alpha, 0, 1) * 255).astype(np.uint8), "L")
    m = m.rotate(-p["angle"], resample=Image.BICUBIC, expand=True, fillcolor=0)
    canvas = Image.new("L", Image.open(src).size, 0)
    canvas.paste(m, (int(round(p["center"][0] - m.width / 2)), int(round(p["center"][1] - m.height / 2))))
    return _compose(Image.open(src).convert("RGB"), np.asarray(canvas).astype(np.float32) / 255.0, p)

def build_A(p=None, src=None, mark_img=None):
    """Calibrated A test: geometry taken straight from the real screenshot (no rotation)."""
    p = dict(BASE_A if p is None else p)
    src = src or SRC
    rng = random.Random(p["seed"])
    tpl = _load_template(p, mark_img)
    img = Image.open(src).convert("RGB")
    H, W = img.size[1], img.size[0]
    alpha = np.zeros((H, W), dtype=np.float32)
    segs = segs_from_geo(GEO_A)
    gap = p.get("gap")
    def tf(pt): return (pt[0], pt[1])
    def skip_gap(si, t):
        return gap is not None and si == 0 and t is not None and gap[0] <= t <= gap[1]
    alpha = _stamp_path(alpha, segs, tf, p, rng, tpl, skip_gap=skip_gap)
    # specks + pressure (same as B)
    if p.get("specks", 0):
        nr = np.random.default_rng(p["seed"] + 5)
        for _ in range(p["specks"]):
            s = segs[rng.randrange(3)]
            pt = s[rng.randrange(len(s))] + nr.normal(0, p.get("speck_rad", 12), 2)
            r = rng.uniform(*p.get("speck_r", (0.45, 1.25))); a = rng.uniform(*p.get("speck_a", (0.05, 0.22)))
            yy, xx = np.mgrid[max(0, int(pt[1]-3)):min(H, int(pt[1]+4)), max(0, int(pt[0]-3)):min(W, int(pt[0]+4))]
            if yy.size == 0: continue
            d = np.hypot(xx - pt[0], yy - pt[1])
            al = (np.clip((r + 0.7 - d) / 1.4, 0, 1) * a).astype(np.float32)
            reg = alpha[yy, xx]; np.maximum(reg, al, out=reg)
    if p.get("pressure", 0) > 0:
        pr = ndi.gaussian_filter(np.random.default_rng(p["seed"] + 9).normal(1.0, p["pressure"], (H, W)),
                                 p.get("pressure_sigma", 6))
        pr = pr / pr.mean()
        alpha = alpha * np.clip(pr, p.get("p_lo", 0.7), p.get("p_hi", 1.3)) ** p.get("p_pow", 1.1)
    alpha = _finish(alpha, p)
    return _compose(img, alpha, p)

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--glyph", default="B", choices=["A", "B"])
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--mark", default=None, help="close-up screenshot with one strike mark (optional)")
    a = ap.parse_args()
    if a.glyph == "B":
        p = dict(BASE_B); 
        if a.seed: p["seed"] = a.seed
        img = build_B(p, src=a.src, mark_img=a.mark)
    else:
        p = dict(BASE_A)
        if a.seed: p["seed"] = a.seed
        img = build_A(p, src=a.src, mark_img=a.mark)
    img.save(a.out)
    print("saved", a.out)