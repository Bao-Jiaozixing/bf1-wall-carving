#!/usr/bin/env python
"""calibrate.py -- measure wall geometry for a new screenshot / recording and
write work/config.json (consumed by gpu_fast_render.py and video_pipe.py).

  python calibrate.py --video rec.mp4 --write      # 1) temporal-median bg, 2) config
  python calibrate.py --image screenshot.png --write
  python calibrate.py --image bg.png               # print only

What it measures on a clean background (temporal median for videos):
  * trim line / baseboard edge slope (robust line fit) -> rotation angle
  * wall band  -> suggested drawing RECT (x 13%..70% of the width)
  * bright crosshair pixels near the screen centre -> CROSS_BOX + threshold
  * wall patch for phase-correlation shake detection
Assumes the camera is squared-on (|slope| <= 2 deg); for slanted walls it prints
the numbers but tells you to set RECT / angle manually.
"""
import argparse
import json
import os
import sys

import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.environ.get("WALLCARVE_WORK") or os.path.join(HERE, "..", "work")


def make_bg(video, out_path, n=40):
    """temporal median of n evenly spaced grayscale frames = clean wall"""
    cap = cv2.VideoCapture(video)
    N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idx = set(np.linspace(0, N - 1, n).astype(int).tolist())
    buf, i = [], 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if i in idx:
            buf.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
        i += 1
    cap.release()
    bg = np.median(np.stack(buf), axis=0).astype(np.uint8)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, bg)
    return bg


def robust_fit(xs, ys, iters=5):
    xs = np.asarray(xs, float)
    ys = np.asarray(ys, float)
    keep = np.ones(len(xs), bool)
    for _ in range(iters):
        k, b = np.polyfit(xs[keep], ys[keep], 1)
        r = np.abs(ys - (k * xs + b))
        s = max(2.0, np.median(r[keep]) * 3)
        nk = r < s
        if nk.sum() < 10:
            break
        keep = nk
    k, b = np.polyfit(xs[keep], ys[keep], 1)
    return float(k), float(b), int(keep.sum()), len(xs)


def measure(bg):
    """bg: HxW uint8/float grayscale.  Returns dict of measured geometry."""
    g = bg.astype(np.float32)
    g = cv2.GaussianBlur(g, (5, 5), 0)
    H, W = g.shape
    xs = np.arange(int(0.12 * W), int(0.70 * W), 8)

    # --- trim line: darkest row per column in the upper part -----------------
    t0, t1 = int(0.02 * H), int(0.45 * H)
    top = [t0 + int(np.argmin(g[t0:t1, x - 4:x + 5].mean(1))) for x in xs]
    kt, bt, nk_t, ns = robust_fit(xs, top)
    ang = float(np.degrees(np.arctan(kt)))
    trim_c = kt * W / 2 + bt

    # --- baseboard: first row below the wall where luminance drops to
    #     62% of the local wall brightness ------------------------------------
    bot = []
    for x in xs:
        ty = kt * x + bt
        r0, r1 = int(ty + 25), int(ty + 0.30 * H)
        ref = np.median(g[r0:r1, x - 4:x + 5].mean(1))
        col = g[r1:int(0.96 * H), x - 4:x + 5].mean(1)
        below = np.where(col < 0.62 * ref)[0]
        bot.append(r1 + int(below[0]) if len(below) else np.nan)
    bot = np.asarray(bot, float)
    ok = ~np.isnan(bot)
    kb, bb, nk_b, ns2 = robust_fit(xs[ok], bot[ok])
    base_c = kb * W / 2 + bb

    out = dict(width=W, height=H, trim_slope_deg=ang, trim_y_center=trim_c,
               base_slope_deg=float(np.degrees(np.arctan(kb))), base_y_center=base_c,
               trim_fit=(kt, bt), base_fit=(kb, bb),
               trim_inliers=[nk_t, ns], base_inliers=[nk_b, int(ok.sum())])

    # --- suggested RECT ---------------------------------------------------------
    x0, x1 = int(0.13 * W), int(0.70 * W)
    y0, y1 = int(trim_c + 38), int(base_c - 45)
    out["rect"] = [x0, y0, x1, y1]

    # --- crosshair: bright pixels in a small box around the screen centre ------
    cx, cy = W // 2, H // 2
    bw, bh = 60, 40
    box = g[cy - bh:cy + bh, cx - bw:cx + bw]
    thr = float(max(215.0, np.percentile(box, 99.5)))
    ys, xs2 = np.where(box > thr)
    if len(ys) > 0:
        out["cross_box"] = [int(cx - bw + xs2.min()) - 3, int(cy - bh + ys.min()) - 3,
                            int(cx - bw + xs2.max()) + 4, int(cy - bh + ys.max()) + 4]
        out["cross_thr"] = int(round(min(thr, 230)))
        out["cross_px"] = int(len(ys))
    else:
        out["cross_box"] = [cx - 20, cy - 15, cx + 20, cy + 15]
        out["cross_thr"] = 225
        out["cross_px"] = 0

    # --- wall patch for phase correlation (inside the rect, away from HUD) -----
    ph = (y1 - y0)
    out["patch"] = [y0 + int(0.05 * ph), y1 - int(0.05 * ph), x0 + 10, x1 - 10]
    out["wall_median"] = float(np.median(g[out["patch"][0]:out["patch"][1], out["patch"][2]:out["patch"][3]]))
    # --- shake search patch (avoid the hand / hammer on the right) --------------
    out["shift_patch"] = [y0 + int(0.10 * ph), y1 - int(0.10 * ph),
                          int(0.14 * W), int(0.64 * W)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", help="recording: builds temporal-median background first")
    ap.add_argument("--image", help="clean wall background image (png/jpg)")
    ap.add_argument("--write", action="store_true", help="write work/config.json")
    a = ap.parse_args()
    if not a.video and not a.image:
        ap.error("give --video or --image")

    bg = None
    if a.video:
        out_bg = os.path.join(WORK, "vsample", "bg_median.png")
        bg = make_bg(a.video, out_bg)
        print("background written:", out_bg)
    if a.image:
        bg = cv2.imread(a.image, 0)
    if bg is None:
        raise SystemExit("cannot read image")

    m = measure(bg)
    print("trim line : slope %.3f -> %+.2f deg, y@center %.1f (inliers %d/%d)" % (
        m["trim_fit"][0], m["trim_slope_deg"], m["trim_y_center"], *m["trim_inliers"]))
    print("baseboard : slope %.3f -> %+.2f deg, y@center %.1f (inliers %d/%d)" % (
        m["base_fit"][0], m["base_slope_deg"], m["base_y_center"], *m["base_inliers"]))
    print("suggested RECT  :", m["rect"], "(w=%d h=%d)" % (m["rect"][2] - m["rect"][0], m["rect"][3] - m["rect"][1]))
    print("crosshair       : box", m["cross_box"], "thr", m["cross_thr"], "px", m["cross_px"])
    print("shift patch     :", m["shift_patch"])
    print("wall brightness : median %.1f" % m["wall_median"])
    if abs(m["trim_slope_deg"]) > 2.0:
        print("WARNING: wall trim slope %.2f deg > 2 deg - camera not squared-on; "
              "pass angle manually or re-record facing the wall." % m["trim_slope_deg"])

    if a.write:
        cfg = {
            "angle_slope_deg": round(m["trim_slope_deg"], 2),
            "rect": m["rect"],
            "cross_box": m["cross_box"],
            "cross_thr": m["cross_thr"],
            "shift_patch": m["shift_patch"],
            "wall_median": round(m["wall_median"], 1),
            "width": m["width"], "height": m["height"],
        }
        os.makedirs(WORK, exist_ok=True)
        p = os.path.join(WORK, "config.json")
        json.dump(cfg, open(p, "w"), indent=1)
        print("config written:", p)


if __name__ == "__main__":
    main()
