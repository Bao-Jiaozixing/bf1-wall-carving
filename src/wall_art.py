
# -*- coding: utf-8 -*-
"""wall_art.py -- write letters / Chinese text / simple sketches on the wall
of the base screenshot with the calibrated hammer-strike brush.

Examples (run with the system python that has PIL/numpy/scipy):
  python wall_art.py --glyph B            --out B.png
  python wall_art.py --text  "原神牛逼"     --out genshin.png
  python wall_art.py --text  "KSKBL"       --out kskbl.png
  python wall_art.py --shape flower        --out flower.png
  python wall_art.py --text "HELLO" --font segoeprb --cell 205 --gap 20 --seed 77

Outputs PNG + JPG, protects the HUD crosshair pixels automatically.
"""
import argparse, math, os, random, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _brush as mb

ASSETS = os.path.join(HERE, "..", "assets")
BASE = os.path.join(ASSETS, "base-wall.jpg")

# ---------------- style presets ----------------
STYLE_DENT = dict(   # clean per-dent look used for the wall text (accepted look)
    seed=77, pitch=9.0, mark_scale=0.145, scale_var=(0.9, 1.25), jitter=0.9,
    blur=1.0, noise=0.08, k=(0.30, 0.31, 0.34), amax=0.92, apow=1.35,
    bright_var=(0.8, 1.15), cluster_prob=0.25, cluster_max=1.35,
    taper=0.18, taper_span=0.12, specks=140, speck_rad=14, speck_r=(0.4, 1.15), speck_a=(0.04, 0.18),
    halo_gain=0.42, halo_sigma=3.4, pressure=0.18, pressure_sigma=6, p_lo=0.82, p_hi=1.2, p_pow=1.1,
    fill=True, fill_thresh=0.6, fill_scale=0.95, grain=0.08, real_mottle=0.0, pits=0,
)
STYLE_MOTTLE = dict(  # heavier hammer-debris texture (the letter-B look)
    seed=77, pitch=6.4, mark_scale=0.115, scale_var=(0.9, 1.25), jitter=1.0,
    blur=1.0, noise=0.12, k=(0.30, 0.31, 0.34), amax=0.92, apow=1.15,
    bright_var=(0.8, 1.15), cluster_prob=0.25, cluster_max=1.35,
    taper=0.18, taper_span=0.12, specks=600, speck_rad=14, speck_r=(0.4, 1.15), speck_a=(0.04, 0.18),
    halo_gain=0.38, halo_sigma=3.6, pressure=0.26, pressure_sigma=6, p_lo=0.7, p_hi=1.3, p_pow=1.1,
    fill=True, fill_thresh=0.6, fill_scale=0.95, grain=0.2, real_mottle=0.55, pits=260,
    pit_r=(0.9, 2.6), pit_depth=(0.3, 0.65),
)

# ---------------- geometry helpers ----------------
def ellipse(cx, cy, rx, ry, ang=0.0, t0=0.0, t1=2 * math.pi, n=300):
    t = np.linspace(t0, t1, n)
    x = rx * np.cos(t); y = ry * np.sin(t)
    ca, sa = math.cos(ang), math.sin(ang)
    return np.stack([cx + x * ca - y * sa, cy + x * sa + y * ca], 1)

def bezier(p0, p1, p2, n=140):
    p0, p1, p2 = map(np.array, (p0, p1, p2))
    t = np.linspace(0, 1, n)[:, None]
    return ((1 - t) ** 2) * p0 + 2 * (1 - t) * t * p1 + (t ** 2) * p2

def leaf_path(base, tip, width, n=160):
    b, tp = np.array(base, float), np.array(tip, float)
    d = tp - b; L = np.linalg.norm(d)
    nrm = np.array([-d[1], d[0]]) / (L + 1e-9)
    a1 = bezier(b, b + d * 0.25 + nrm * width * 1.6, tp, n)
    a2 = bezier(tp, b + d * 0.75 - nrm * width * 1.6, b, n)
    return np.vstack([a1, a2])

def resample_poly(poly, step):
    poly = np.asarray(poly, float)
    seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    if s[-1] < 1e-6:
        return poly[:1]
    ss = np.arange(0, s[-1], step)
    return np.stack([np.interp(ss, s, poly[:, 0]), np.interp(ss, s, poly[:, 1])], 1)

# ---------------- text -> skeleton points ----------------
def zhang_suen(img):
    img = img.astype(np.uint8).copy()
    changed = True; it = 0
    while changed and it < 200:
        changed = False; it += 1
        for step in (0, 1):
            p = np.pad(img, 1, mode="constant")
            P2 = p[0:-2, 1:-1]; P3 = p[0:-2, 2:]; P4 = p[1:-1, 2:]; P5 = p[2:, 2:]
            P6 = p[2:, 1:-1]; P7 = p[2:, 0:-2]; P8 = p[1:-1, 0:-2]; P9 = p[0:-2, 0:-2]
            B = P2.astype(int) + P3 + P4 + P5 + P6 + P7 + P8 + P9
            seq = [P2, P3, P4, P5, P6, P7, P8, P9, P2]
            A = np.zeros_like(B)
            for i in range(8):
                A += ((seq[i] == 0) & (seq[i + 1] == 1)).astype(int)
            if step == 0:
                c1 = (P2 * P4 * P6) == 0; c2 = (P4 * P6 * P8) == 0
            else:
                c1 = (P2 * P4 * P8) == 0; c2 = (P2 * P6 * P8) == 0
            cond = (img == 1) & (B >= 2) & (B <= 6) & (A == 1) & c1 & c2
            if cond.any():
                img[cond] = 0; changed = True
    return img.astype(bool)

def pick_points(mask_pts, pitch, rng, dt=None, min_dt=1.0):
    ys, xs = np.where(mask_pts)
    if dt is not None:
        keep = dt[ys, xs] >= min_dt
        ys, xs = ys[keep], xs[keep]
    order = list(range(len(ys))); rng.shuffle(order)
    buckets = {}; pts = []
    for i in order:
        y, x = int(ys[i]), int(xs[i])
        cx, cy = int(x // pitch), int(y // pitch)
        ok = True
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for (qx, qy) in buckets.get((cx + dx, cy + dy), ()):
                    if (qx - x) ** 2 + (qy - y) ** 2 < pitch * pitch:
                        ok = False; break
                if not ok: break
            if not ok: break
        if ok:
            pts.append((x, y)); buckets.setdefault((cx, cy), []).append((x, y))
    return pts

def skeleton_points(mask, pitch, rng, side_off=4.8, side_prob=0.8):
    """skeleton samples + optional offset copies (thick 'double row' strokes)"""
    skel = zhang_suen(mask)
    dt = ndi.distance_transform_edt(mask)
    base = pick_points(skel, pitch, rng, dt=dt, min_dt=1.2)
    ys, xs = np.where(skel)
    pts_set = set(zip(ys.tolist(), xs.tolist()))
    pts = list(base)
    if side_prob > 0:
        for (x, y) in base:
            if rng.random() < side_prob:
                loc = [(yy, xx) for (yy, xx) in pts_set if abs(yy - y) <= 7 and abs(xx - x) <= 7]
                if len(loc) >= 3:
                    arr = np.array(loc, float)
                    w, v = np.linalg.eigh(np.cov(arr.T))
                    tdir = v[:, np.argmax(w)]
                    nrm = np.array([-tdir[1], tdir[0]])
                    pts.append((x + nrm[0] * side_off * rng.choice([-1, 1]),
                                y + nrm[1] * side_off * rng.choice([-1, 1])))
    return pts

def render_chars_normalized(text, font_path, cell=205, width_max=235, gap=16, pad=40):
    font = ImageFont.truetype(font_path, int(cell * 2))
    tiles = []
    for ch in text:
        if ch == " ":
            tiles.append(None); continue
        tmp = Image.new("L", (cell * 3, cell * 3), 0)
        ImageDraw.Draw(tmp).text((cell // 2, cell // 3), ch, font=font, fill=255)
        a = np.asarray(tmp) > 127
        ys, xs = np.where(a)
        if len(ys) == 0:
            continue
        crop = tmp.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
        w, h = crop.size
        sc = min(cell / h, width_max / max(w, 1))
        tiles.append(crop.resize((max(1, int(round(w * sc))), max(1, int(round(h * sc)))), Image.LANCZOS))
    W = sum((t.width if t is not None else cell // 2) for t in tiles) + gap * (len(tiles) - 1) + 2 * pad
    H = cell + 2 * pad
    canvas = Image.new("L", (W, H), 0)
    x = pad
    for t in tiles:
        if t is None:
            x += cell // 2 + gap; continue
        canvas.paste(t, (x, pad + (cell - t.height) // 2)); x += t.width + gap
    return np.asarray(canvas) > 127

def auto_font(text):
    cjk = any(ord(c) > 0x2E80 for c in text)
    if cjk:
        return os.path.join(r"C:\Windows\Fonts", "STXINGKA.TTF")   # 行楷 (handwriting)
    return os.path.join(r"C:\Windows\Fonts", "segoeprb.ttf")       # Segoe Print Bold

# ---------------- stamping ----------------
def stamp_points(alpha, pts, p, rng, tpl, extra_scale=1.0):
    H, W = alpha.shape
    for (x, y) in pts:
        sc = p["mark_scale"] * extra_scale * rng.uniform(*p["scale_var"])
        mb.paste_max(alpha, mb.variant(tpl, rng, sc, p), x + rng.gauss(0, p["jitter"]), y + rng.gauss(0, p["jitter"]))

def edge_specks(alpha, mask, pts, p, rng, seed, div=3):
    H, W = alpha.shape
    edge = mask & ~ndi.binary_erosion(mask, iterations=2)
    ys, xs = np.where(edge)
    if len(ys) == 0 or len(pts) == 0:
        return
    nr = np.random.default_rng(seed + 5)
    for _ in range(max(1, len(pts) // div)):
        i = nr.integers(0, len(ys))
        pt = np.array([xs[i], ys[i]], float) + nr.normal(0, 5, 2)
        r = rng.uniform(*p["speck_r"]); a = rng.uniform(*p["speck_a"])
        yy, xx = np.mgrid[max(0, int(pt[1] - 3)):min(H, int(pt[1] + 4)),
                          max(0, int(pt[0] - 3)):min(W, int(pt[0] + 4))]
        if yy.size == 0: continue
        d = np.hypot(xx - pt[0], yy - pt[1])
        al = (np.clip((r + 0.7 - d) / 1.4, 0, 1) * a).astype(np.float32)
        reg = alpha[yy, xx]; np.maximum(reg, al, out=reg)

def finish_and_place(src_path, alpha_small, p, center, angle=0.0):
    alpha = mb._finish(alpha_small, p)
    m_img = Image.fromarray((np.clip(alpha, 0, 1) * 255).astype(np.uint8), "L")
    if angle:
        m_img = m_img.rotate(-angle, resample=Image.BICUBIC, expand=True, fillcolor=0)
    src = Image.open(src_path).convert("RGB")
    canvas = Image.new("L", src.size, 0)
    canvas.paste(m_img, (int(round(center[0] - m_img.width / 2)), int(round(center[1] - m_img.height / 2))))
    a = np.asarray(canvas).astype(np.float32) / 255.0
    out = mb._compose(src, a, p)
    # protect the HUD crosshair (white bone marker near 955, 540)
    arr = np.asarray(out).copy(); base = np.asarray(src).astype(int)
    g = np.asarray(src.convert("L")).astype(int)
    box = np.zeros(g.shape, bool); box[520:562, 928:992] = True
    prot = box & (g > 185)
    prot = ndi.binary_dilation(prot, iterations=2) & box
    arr[prot] = base[prot]
    return Image.fromarray(arr)

# ---------------- modes ----------------
def mode_text(text, p, rng, tpl, font=None, cell=205, gap=16, side_off=4.8, side_prob=0.8, center=(935, 392), pitch=None, weight=1.0):
    font = font or auto_font(text)
    mask = render_chars_normalized(text, font, cell=cell, gap=gap)
    if pitch is not None:
        p["pitch"] = pitch
    pts = skeleton_points(mask, p["pitch"], rng, side_off=side_off, side_prob=side_prob)
    H, W = mask.shape
    alpha = np.zeros((H, W), dtype=np.float32)
    stamp_points(alpha, pts, p, rng, tpl, extra_scale=weight)
    edge_specks(alpha, mask, pts, p, rng, p["seed"])
    if p.get("pressure", 0) > 0:
        pr = ndi.gaussian_filter(np.random.default_rng(p["seed"] + 9).normal(1.0, p["pressure"], alpha.shape), p.get("pressure_sigma", 6))
        alpha = alpha * np.clip(pr / pr.mean(), p.get("p_lo", 0.7), p.get("p_hi", 1.3)) ** p.get("p_pow", 1.1)
    return finish_and_place(BASE, alpha, p, center)

def mode_glyph(g, p, rng, tpl, center=(935, 430), angle=9.0, x_stretch=1.12, scale=1.0):
    paths = mb.SEGS if g == "B" else mb.segs_from_geo()
    PAD = 120
    W0, H0 = 128 + 2 * PAD, 178 + 2 * PAD
    alpha = np.zeros((H0, W0), dtype=np.float32)
    def tf(pt):
        return ((pt[0] - 64) * x_stretch + 64 + PAD, pt[1] + PAD)
    pitch = p["pitch"]
    placed = []
    for s in paths:
        pts = mb.resample(s, pitch)
        pts = np.vstack([s[0][None, :], pts, s[-1][None, :]])
        for pt in pts:
            x0, y0 = tf(pt)
            if any((x0 - q[0]) ** 2 + (y0 - q[1]) ** 2 < (pitch * 0.40) ** 2 for q in placed):
                continue
            placed.append((x0, y0))
            sc = p["mark_scale"] * rng.uniform(*p["scale_var"])
            mb.paste_max(alpha, mb.variant(tpl, rng, sc, p), x0 + rng.gauss(0, p["jitter"]), y0 + rng.gauss(0, p["jitter"]))
    # hole-fill pass
    for s in paths:
        for pt in mb.resample(s, 3.0):
            x0, y0 = tf(pt); xi, yi = int(round(x0)), int(round(y0))
            win = alpha[max(0, yi - 4):yi + 5, max(0, xi - 4):xi + 5]
            if win.size and win.max() < p.get("fill_thresh", 0.6):
                mb.paste_max(alpha, mb.variant(tpl, rng, p["mark_scale"] * 0.95, p),
                             x0 + rng.gauss(0, 0.6), y0 + rng.gauss(0, 0.6))
    if p.get("pressure", 0) > 0:
        pr = ndi.gaussian_filter(np.random.default_rng(p["seed"] + 9).normal(1.0, p["pressure"], alpha.shape), p.get("pressure_sigma", 6))
        alpha = alpha * np.clip(pr / pr.mean(), p.get("p_lo", 0.7), p.get("p_hi", 1.3)) ** p.get("p_pow", 1.1)
    if scale != 1.0:
        alpha = np.asarray(Image.fromarray((alpha * 255).astype(np.uint8), "L").resize(
            (int(W0 * scale), int(H0 * scale)), Image.LANCZOS)).astype(np.float32) / 255.0
    return finish_and_place(BASE, alpha, p, center, angle=angle)

def mode_shape(name, p, rng, tpl, center=(915, 345), s=0.9):
    alpha = np.zeros((1080, 1920), dtype=np.float32)
    if name == "flower":
        cx, cy = center
        rc = 22 * s; pry = 38 * s; prx = 22 * s; pd = (22 + 3 + 38) * s
        paths = [(ellipse(cx, cy, rc, rc), p["pitch"])]
        for i in range(5):
            ang = -math.pi / 2 + i * 2 * math.pi / 5
            paths.append((ellipse(cx + pd * math.cos(ang), cy + pd * math.sin(ang), prx, pry,
                                  ang=ang + math.pi / 2), p["pitch"]))
        sy0 = cy + rc + 4; stem_len = 150 * s
        paths.append((bezier((cx, sy0), (cx - 5 * s, sy0 + stem_len * 0.5), (cx + 4 * s, sy0 + stem_len)), 6.6))
        paths.append((leaf_path((cx + 1, sy0 + stem_len * 0.62), (cx + 58 * s, sy0 + stem_len * 0.50), 16 * s), 6.6))
        paths.append((leaf_path((cx - 1, sy0 + stem_len * 0.82), (cx - 52 * s, sy0 + stem_len * 0.71), 15 * s), 6.6))
        yb = sy0 + stem_len
        paths.append((bezier((cx - 34 * s, yb + 5), (cx, yb + 1), (cx + 32 * s, yb + 6)), 6.6))
        for bx, dx, dy in [(-19, -9, -12), (-9, -2, -7), (4, 8, -11), (14, 16, -8)]:
            paths.append((np.array([[cx + bx * s, yb + 3], [cx + (bx + dx) * s, yb + (dy + 3) * s]], float), 6.6))
        placed = []; pts = []
        for poly, step in paths:
            for (x, y) in resample_poly(poly, step).tolist():
                if any((x - qx) ** 2 + (y - qy) ** 2 < (step * 0.45) ** 2 for qx, qy in placed):
                    continue
                placed.append((x, y)); pts.append((x, y))
        for a in (-math.pi / 2, math.pi / 6, math.pi * 5 / 6):
            pts.append((cx + 7 * s * math.cos(a), cy + 7 * s * math.sin(a)))
        stamp_points(alpha, pts, p, rng, tpl)
        return finish_and_place(BASE, alpha, p, (0, 0)) if False else _place_full_frame(alpha, p, tpl, rng)
    raise SystemExit("unknown shape: " + name)

def _place_full_frame(alpha, p, tpl, rng):
    a = mb._finish(alpha, p)
    src = Image.open(BASE).convert("RGB")
    out = mb._compose(src, a, p)
    arr = np.asarray(out).copy(); base = np.asarray(src).astype(int)
    g = np.asarray(src.convert("L")).astype(int)
    box = np.zeros(g.shape, bool); box[520:562, 928:992] = True
    prot = ndi.binary_dilation(box & (g > 185), iterations=2) & box
    arr[prot] = base[prot]
    return Image.fromarray(arr)

# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser(description="hammer-strike wall art on the base screenshot")
    ap.add_argument("--text"); ap.add_argument("--glyph", choices=["A", "B"]); ap.add_argument("--shape", choices=["flower"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--style", choices=["dent", "mottle"], default="dent")
    ap.add_argument("--font"); ap.add_argument("--cell", type=int, default=205); ap.add_argument("--gap", type=int, default=16)
    ap.add_argument("--center", nargs=2, type=int); ap.add_argument("--pitch", type=float)
    ap.add_argument("--seed", type=int, default=77)
    ap.add_argument("--side_prob", type=float, default=0.8); ap.add_argument("--side_off", type=float, default=4.8)
    ap.add_argument("--scale", type=float, default=0.9)
    a = ap.parse_args()
    p = dict(STYLE_MOTTLE if (a.style == "mottle" or a.glyph) else STYLE_DENT)
    p["seed"] = a.seed
    rng = random.Random(a.seed)
    tpl = mb._load_template(p, None)
    if a.text:
        img = mode_text(a.text, p, rng, tpl, font=a.font, cell=a.cell, gap=a.gap,
                        side_off=a.side_off, side_prob=a.side_prob,
                        center=tuple(a.center) if a.center else (935, 392), pitch=a.pitch)
    elif a.glyph:
        img = mode_glyph(a.glyph, p, rng, tpl, center=tuple(a.center) if a.center else (935, 430))
    elif a.shape:
        img = mode_shape(a.shape, p, rng, tpl, center=tuple(a.center) if a.center else (915, 345), s=a.scale)
    else:
        raise SystemExit("give --text / --glyph / --shape")
    img.save(a.out)
    if a.out.lower().endswith(".png"):
        img.save(os.path.splitext(a.out)[0] + ".jpg", quality=95, subsampling=0)
    print("saved", a.out)

if __name__ == "__main__":
    main()