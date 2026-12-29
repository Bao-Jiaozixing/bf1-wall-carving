# -*- coding: utf-8 -*-
"""bad_apple_wall.py -- hammer-strike (锤凿) Bad Apple frames on the BF1 wall.

Standalone, deterministic (no LLM): frame PNG(s) -> wall carving PNG(s) [+ mp4].
Every mark is the real in-game strike stamp (mark_template_200.npy)
(mark_template_200 / STYLE_DENT: mark_scale 0.145, pitch 9) laid out along
distance-field rings of the silhouette (no mask clipping, no hole fill), then
two soft dust halos spread past the edges.  The HUD crosshair (white wrench /
bone marker, centre of the screenshot) is always restored on top.

Usage:
  python bad_apple_wall.py --frames 4950 --out wall_4950.png
  python bad_apple_wall.py --frames 140-169 --out-dir anim --video anim.mp4
  python bad_apple_wall.py --frames 140-169 --out-dir anim --angle -9.6 --seed 77
"""
import argparse, json, math, os, random, subprocess, sys, time
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "..", "assets")
WS = HERE
sys.path.insert(0, WS)
import _brush as mb          # noqa: E402
import wall_art as wa        # noqa: E402

BASE = os.path.join(ASSETS, "base-wall.jpg")
FRAMES_URL = "https://ghproxy.net/https://raw.githubusercontent.com/wttdotm/bad_apple_resources/main/frames"
ANGLE = -9.6                     # PIL: negative = clockwise (wall trim descends right ~9.6 deg)
RECT = (708, 290, 1212, 614)     # 504x324, fits the 10s union pose range (top clear 15px, bottom 26px)
CROSS_BOX = (928, 520, 992, 562) # HUD crosshair region (x0,y0,x1,y1) to protect
HALO2 = [(8.0, 0.50), (20.0, 0.30)]
SPECKS = dict(specks=420, speck_rad=26, speck_a=(0.02, 0.11), speck_r=(0.35, 1.5))
ROW_GAP = 8.4
P = dict(wa.STYLE_DENT)
P.update(pitch=13.5)


def ensure_frame(n, cache_dir):
    path = os.path.join(cache_dir, "f%04d.png" % n)
    if os.path.exists(path) and os.path.getsize(path) > 200:
        return path
    os.makedirs(cache_dir, exist_ok=True)
    url = "%s/%04d.png" % (FRAMES_URL, n)
    subprocess.run(["curl", "-sL", "-m", "60", "-o", path, url], check=True)
    if not os.path.exists(path) or os.path.getsize(path) < 200:
        raise RuntimeError("download failed: " + url)
    return path


def load_rotated(path, white, angle, thr=128):
    """rotated ink image (L, ink=dark) or None if frame has no ink."""
    fr = Image.open(path).convert("L")
    if white:
        fr = Image.fromarray(255 - np.asarray(fr))
    if angle:
        fr = fr.rotate(angle, resample=Image.BILINEAR, expand=True, fillcolor=255)
    arr = np.asarray(fr)
    if not (arr < thr).any():
        return None
    return arr


def build_masks(paths, white, angle, rect, union=True, thr=128):
    """Return list of masks on the 1920x1080 canvas.  With union=True every
    frame shares one placement (calculated from the union ink bbox) so an
    animation does not jitter/rescale."""
    rots = [load_rotated(p, white, angle, thr) for p in paths]
    x0, y0, x1, y1 = rect
    W, H = x1 - x0, y1 - y0
    if union:
        ys0 = ys1 = xs0 = xs1 = None
        for arr in rots:
            if arr is None:
                continue
            yy, xx = np.where(arr < thr)
            ys0 = yy.min() if ys0 is None else min(ys0, yy.min())
            ys1 = yy.max() if ys1 is None else max(ys1, yy.max())
            xs0 = xx.min() if xs0 is None else min(xs0, xx.min())
            xs1 = xx.max() if xs1 is None else max(xs1, xx.max())
        if ys0 is None:
            return [np.zeros((1080, 1920), bool) for _ in rots]
        crop = (xs0, ys0, xs1 + 1, ys1 + 1)
    masks = []
    for arr in rots:
        if arr is None:
            masks.append(np.zeros((1080, 1920), bool))
            continue
        if union:
            a = arr[crop[1]:crop[3], crop[0]:crop[2]]
            b = (a < thr)
            yy, xx = np.where(b)
            a = a[yy.min():yy.max() + 1, xx.min():xx.max() + 1]
        else:
            b = (arr < thr)
            yy, xx = np.where(b)
            a = arr[yy.min():yy.max() + 1, xx.min():xx.max() + 1]
        s = min(W / a.shape[1], H / a.shape[0])
        nw, nh = max(1, int(round(a.shape[1] * s))), max(1, int(round(a.shape[0] * s)))
        img = Image.fromarray(a).resize((nw, nh), Image.BILINEAR)
        canvas = np.full((1080, 1920), 255, np.uint8)
        ox, oy = x0 + (W - nw) // 2, y0 + (H - nh) // 2
        canvas[oy:oy + nh, ox:ox + nw] = np.asarray(img)
        masks.append(canvas < thr)
    return masks


def union_crop(paths, white, angle, thr=128):
    ys0 = ys1 = xs0 = xs1 = None
    for p in paths:
        arr = load_rotated(p, white, angle, thr)
        if arr is None:
            continue
        yy, xx = np.where(arr < thr)
        ys0 = yy.min() if ys0 is None else min(ys0, yy.min())
        ys1 = yy.max() if ys1 is None else max(ys1, yy.max())
        xs0 = xx.min() if xs0 is None else min(xs0, xx.min())
        xs1 = xx.max() if xs1 is None else max(xs1, xx.max())
    if ys0 is None:
        return None
    return (int(xs0), int(ys0), int(xs1) + 1, int(ys1) + 1)


def mask_from_crop(path, crop, white, angle, rect=None, thr=128):
    """frame -> mask on 1080p canvas using the shared union crop (no jitter)"""
    x0, y0, x1, y1 = rect or RECT
    W, H = x1 - x0, y1 - y0
    arr = load_rotated(path, white, angle, thr)
    if arr is None or crop is None:
        return np.zeros((1080, 1920), bool)
    a = arr[crop[1]:crop[3], crop[0]:crop[2]]
    b = a < thr
    if not b.any():
        return np.zeros((1080, 1920), bool)
    yy, xx = np.where(b)
    a = a[yy.min():yy.max() + 1, xx.min():xx.max() + 1]
    s = min(W / a.shape[1], H / a.shape[0])
    nw, nh = max(1, int(round(a.shape[1] * s))), max(1, int(round(a.shape[0] * s)))
    img = Image.fromarray(a).resize((nw, nh), Image.BILINEAR)
    canvas = np.full((1080, 1920), 255, np.uint8)
    ox, oy = x0 + (W - nw) // 2, y0 + (H - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = np.asarray(img)
    return canvas < thr


def _worker(job):
    idx, path, crop, white, angle, seed, pitch, out = job
    mask = mask_from_crop(path, crop, white, angle)
    img, n = render(mask, seed, pitch, mb._load_template(P, None))
    img.save(out)
    return idx, n


def ring_points(mask, pitch, rng, row_gap=ROW_GAP):
    """one row of hammer strikes every ~row_gap px inward (dt iso-contours)"""
    dt = ndi.distance_transform_edt(mask)
    mx = float(dt.max())
    pts = []
    L = 4.6
    while L - 2.0 < mx:
        ring = mask & (dt >= L - 2.0) & (dt < L + 2.0)
        if ring.any():
            pts += wa.pick_points(ring, pitch, rng, dt=None)
        L += row_gap
    return pts, dt


def poisson_points(rect, pitch, seed, k=30):
    """blue-noise (Poisson-disc) candidate strikes over the whole drawing rect.
    Same candidate set for every frame -> organic, irregular spacing (no visible
    hex rows) while the texture stays stable across an animation."""
    x0, y0, x1, y1 = rect
    rng = random.Random(seed * 7919 + 13)
    cell = pitch / math.sqrt(2)
    gw, gh = int((x1 - x0) / cell) + 1, int((y1 - y0) / cell) + 1
    grid = [[None] * gw for _ in range(gh)]
    pts, active = [], []

    def add(x, y):
        pts.append((x, y))
        active.append((x, y))
        grid[min(gh - 1, int((y - y0) / cell))][min(gw - 1, int((x - x0) / cell))] = (x, y)

    add(rng.uniform(x0, x1), rng.uniform(y0, y1))
    r2 = pitch * pitch
    while active:
        i = rng.randrange(len(active))
        x, y = active[i]
        found = False
        for _ in range(k):
            ang = rng.uniform(0, 2 * math.pi)
            rad = rng.uniform(pitch, 2 * pitch)
            nx, ny = x + rad * math.cos(ang), y + rad * math.sin(ang)
            if not (x0 <= nx < x1 and y0 <= ny < y1):
                continue
            gx, gy = int((nx - x0) / cell), int((ny - y0) / cell)
            ok = True
            for yy in range(max(0, gy - 2), min(gh, gy + 3)):
                for xx in range(max(0, gx - 2), min(gw, gx + 3)):
                    q = grid[yy][xx]
                    if q is not None and (q[0] - nx) ** 2 + (q[1] - ny) ** 2 < r2:
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                add(nx, ny)
                found = True
                break
        if not found:
            active.pop(i)
    return pts


def stamp_stable(alpha, pts, p, tpl, seed):
    """each strike's variant/rotation/brightness is keyed to its wall position,
    so the same dent looks the same in every frame (no shimmer)."""
    for (px, py) in pts:
        ix, iy = int(round(px)), int(round(py))
        h = (seed * 1000003) ^ (ix * 73856093) ^ (iy * 19349663)
        rp = random.Random(h & 0x7fffffff)
        sc = p["mark_scale"] * rp.uniform(*p["scale_var"])
        if rp.random() < p.get("cluster_prob", 0.0):
            sc *= rp.uniform(1.2, p.get("cluster_max", 1.35))
        mb.paste_max(alpha, mb.variant(tpl, rp, sc, p),
                     px + rp.gauss(0, p["jitter"]), py + rp.gauss(0, p["jitter"]))


def render(mask, seed=77, pitch=9.0, tpl=None):
    p = dict(P)
    p.update(seed=seed, pitch=pitch, **SPECKS)
    rng = random.Random(seed)
    tpl = tpl if tpl is not None else mb._load_template(p, None)
    src = Image.open(BASE).convert("RGB")
    if not mask.any():
        arr = np.asarray(src).copy()
        return Image.fromarray(arr), 0
    cand = poisson_points(RECT, p["pitch"], seed)
    pts = [(x, y) for (x, y) in cand if mask[int(round(y)), int(round(x))]]
    alpha = np.zeros((1080, 1920), np.float32)
    stamp_stable(alpha, pts, p, tpl, seed)
    wa.edge_specks(alpha, mask, pts, p, rng, p["seed"])
    alpha = mb._finish(alpha, p)
    # dust / soot halos spreading past the edges (non-uniform, two scales)
    nz = ndi.gaussian_filter(np.random.default_rng(seed + 41).normal(0, 1, alpha.shape), 2.6)
    nz = np.clip(0.72 + 0.55 * nz / (nz.std() + 1e-6), 0.25, 1.5)
    for sig, gain in HALO2:
        h2 = ndi.gaussian_filter(alpha, sig) * gain * nz
        alpha = 1 - (1 - alpha) * (1 - np.clip(h2, 0, 1))
    out = mb._compose(src, alpha, p)
    arr = np.asarray(out).copy()
    # HUD crosshair stays on top: restore its exact original pixels
    bx0, by0, bx1, by1 = CROSS_BOX
    g = np.asarray(src.convert("L")).astype(int)
    boxm = np.zeros(g.shape, bool)
    boxm[by0:by1, bx0:bx1] = True
    prot = ndi.binary_dilation(boxm & (g > 185), iterations=2) & boxm
    arr[prot] = np.asarray(src)[prot]
    return Image.fromarray(arr), len(pts)


def parse_frames(spec):
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True, help="e.g. 4950 or 140-169 or 1,5,9")
    ap.add_argument("--frame-dir", default=os.path.join(HERE, "..", "work", "frames"),
                    help="local frame cache dir (downloads missing frames here)")
    ap.add_argument("--out", default=None, help="single image output path")
    ap.add_argument("--out-dir", default=None, help="dir for frame_NNNNN.png (animation)")
    ap.add_argument("--video", default=None, help="optional mp4 path (needs ffmpeg)")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--skip-existing", type=int, default=0)
    ap.add_argument("--seed", type=int, default=77)
    ap.add_argument("--pitch", type=float, default=13.5)
    ap.add_argument("--angle", type=float, default=ANGLE)
    ap.add_argument("--white", type=int, default=None, help="1=ink is bright shape, 0=dark (default auto)")
    a = ap.parse_args()

    nums = parse_frames(a.frames)
    paths = [ensure_frame(n, a.frame_dir) for n in nums]
    # rule from the user: dark pixels are the carved part, white is blank wall
    # (black-background scenes are carved as a full block with the bright shape
    #  left as bare wall).
    white = bool(a.white) if a.white is not None else False
    rect = tuple(a.rect) if hasattr(a, "rect") else RECT
    t0 = time.time()
    if a.out or len(nums) == 1 and not a.out_dir:
        masks = build_masks(paths, white, a.angle, RECT, union=True)
        tpl = mb._load_template(P, None)
        out = a.out or "wall_%04d.png" % nums[0]
        img, n = render(masks[0], a.seed, a.pitch, tpl)
        img.save(out)
        print("saved", out, "stamps", n, "%.1fs" % (time.time() - t0))
        return
    os.makedirs(a.out_dir, exist_ok=True)
    crop = union_crop(paths, white, a.angle)
    jobs = [(i, paths[i], crop, white, a.angle, a.seed, a.pitch,
             os.path.join(a.out_dir, "frame_%05d.png" % n)) for i, n in enumerate(nums)]
    if getattr(a, "skip_existing", 0):
        jobs = [j for j in jobs if not (os.path.exists(j[7]) and os.path.getsize(j[7]) > 500000)]
        print("skip-existing: %d frames left to render" % len(jobs))
        sys.stdout.flush()
    if a.workers > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        done = 0
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            futs = [ex.submit(_worker, j) for j in jobs]
            for fu in as_completed(futs):
                fu.result()
                done += 1
                if done % 20 == 0 or done == len(jobs):
                    print("rendered %d/%d  %.1fs" % (done, len(jobs), time.time() - t0))
                    sys.stdout.flush()
    else:
        for j in jobs:
            idx, k = _worker(j)
            print("frame %d  stamps %d  %.1fs" % (nums[idx], k, time.time() - t0))
            sys.stdout.flush()
    if a.video:
        pat = os.path.join(a.out_dir, "frame_%05d.png").replace("\\", "/")
        start = "%d" % nums[0]
        subprocess.run(["ffmpeg", "-y", "-framerate", str(a.fps), "-start_number", start,
                        "-i", pat, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16",
                        "-preset", "medium", a.video], check=True)
        print("saved", a.video)


if __name__ == "__main__":
    main()
