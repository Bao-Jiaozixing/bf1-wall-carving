# -*- coding: utf-8 -*-
"""video_pipe.py -- composite the carvings onto a gameplay recording (per-frame).

Usage (CUDA torch venv; ffmpeg on PATH):
  python video_pipe.py --video wall_recording.mp4 --t0 195 --ba 4950 --n 150 --out sample.mp4 --audio bad_apple_audio.mp3

Per video frame:
  read frame -> phase-correlate shift vs temporal-median background (artillery shake)
  -> if |shift|>0.35px shift the alpha layer (and bg for the fg diff) by (+dx,+dy)
  -> fg = |gray-bg|>25, dilate 3px, cleared in RECT+-110px (shake residual used to
     punch holes in the carving), components <500px dropped
  -> out = frame*(1 - alpha*(1-k)) on GPU (BGR k) -> restore fg (hand/hammer/HUD)
     and the screen-space crosshair (box CROSS_BOX, g>225, dilate 1)
  -> raw BGR frames piped to ffmpeg (libx264 crf 16).

Needs in WALLCARVE_WORK (default ../work): bank_v2.npz (from gpu_fast_render.py bank),
vframes3/f%04d.png, vsample/bg_median.png (auto-built on first run).
Adapt RECT / CROSS_BOX / PATCH / shift threshold to your footage.
Full 3:39 film: 4 segments in parallel (t0/ba/n each), concat -c copy, mux audio.
"""
import argparse, os, shutil, subprocess, sys, time
import numpy as np
import cv2
import scipy.ndimage as ndi
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gpu_fast_render as G   # noqa: E402  (REST, load_bank, render_alpha, B)

B = G.B
W = G.W
CFG = getattr(G, "CFG", {})           # work/config.json from calibrate.py --write (optional)
CROSS_BOX = tuple(CFG.get("cross_box", (940, 525, 980, 555)))   # screen-space crosshair box
CROSS_THR = int(CFG.get("cross_thr", 225))                      # bright-pixel threshold
PATCH = tuple(CFG.get("shift_patch", (150, 640, 260, 1340)))    # patch for phase correlation
BG_NAME = os.path.join(W, "vsample", "bg_median.png")
FFMPEG = shutil.which("ffmpeg") or "ffmpeg"


def make_bg(video, out_path, n=40):
    """temporal median of n evenly spaced grayscale frames = clean wall (no hand/hammer)"""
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--t0", type=float, default=0.0, help="video start time (s)")
    ap.add_argument("--ba", type=int, default=4950, help="first Bad Apple frame (1..6572)")
    ap.add_argument("--n", type=int, default=150, help="number of Bad Apple frames (30 fps)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--audio", default=None, help="Bad Apple soundtrack mp3 (optional)")
    ap.add_argument("--audio-start", type=float, default=None, help="default ba/30")
    ap.add_argument("--crf", type=int, default=16)
    ap.add_argument("--preset", default="medium")
    a = ap.parse_args()

    bank = G.load_bank()
    k = dict(B.P)["k"]
    if not os.path.exists(BG_NAME):
        bg = make_bg(a.video, BG_NAME).astype(np.float32)
    else:
        bg = cv2.imread(BG_NAME, 0).astype(np.float32)
    y0, y1, x0, x1 = PATCH
    hw = cv2.createHanningWindow((x1 - x0, y1 - y0), cv2.CV_32F)

    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    start = int(round(a.t0 * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)

    nf = a.n * 2 if abs(fps - 60) < 1 else a.n
    cmd = [FFMPEG, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", "1920x1080", "-r", str(int(round(fps))), "-i", "-",
           "-c:v", "libx264", "-preset", a.preset, "-crf", str(a.crf),
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    t_start = time.time()
    alpha_cur, ba_cur = None, -1
    t_alpha = t_frame = 0.0
    n_shifted = 0
    for i in range(nf):
        ok, fr = cap.read()
        if not ok:
            print("video ended at frame", i)
            break
        tA = time.time()
        bi = a.ba + i // 2
        if bi != ba_cur:
            alpha_cur, _, _ = G.render_alpha(bi, bank)
            ba_cur = bi
        tB = time.time()
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        (dx, dy), resp = cv2.phaseCorrelate(bg[y0:y1, x0:x1], g[y0:y1, x0:x1], hw)
        if abs(dx) > 0.35 or abs(dy) > 0.35:
            n_shifted += 1
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            alpha = cv2.warpAffine(alpha_cur, M, (1920, 1080), flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            bgs = cv2.warpAffine(bg, M, (1920, 1080), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REPLICATE)
        else:
            alpha, bgs = alpha_cur, bg
        fg = ndi.binary_dilation(np.abs(g - bgs) > 25, iterations=3)
        # Never protect fg inside the drawing area + 110px: on shake frames the
        # wall texture trips the >25 threshold after warp and punches bright holes.
        rx0, ry0, rx1, ry1 = G.RECT
        fg[max(0, ry0 - 110):ry1 + 110, max(0, rx0 - 110):rx1 + 110] = False
        lab, nlab = ndi.label(fg)
        if nlab:
            sizes = ndi.sum(fg, lab, range(1, nlab + 1))
            keep = np.zeros(nlab + 1, bool)
            keep[1:] = sizes >= 500
            fg = keep[lab]
        # GPU compose: out = frame * (1 - alpha*(1-k)), k in BGR order
        at = torch.from_numpy(np.ascontiguousarray(alpha)).to(G.DEV)
        frt = torch.from_numpy(fr).to(G.DEV)
        kvec = torch.tensor((k[2], k[1], k[0]), dtype=torch.float32, device=G.DEV)
        out = (frt.float() * (1.0 - at[..., None] * (1.0 - kvec))).clamp_(0, 255).to(torch.uint8).cpu().numpy()
        out[fg] = fr[fg]
        cx0, cy0, cx1, cy1 = CROSS_BOX
        box = np.zeros(g.shape, bool)
        box[cy0:cy1, cx0:cx1] = True
        cross = ndi.binary_dilation(box & (g > CROSS_THR), iterations=1)
        out[cross] = fr[cross]
        proc.stdin.write(out.tobytes())
        t_frame += time.time() - tB
        t_alpha += tB - tA
        if (i + 1) % 60 == 0:
            print("frame %d/%d  %.1fs" % (i + 1, nf, time.time() - t_start))
            sys.stdout.flush()
    proc.stdin.close()
    proc.wait()
    cap.release()
    print("done %d frames in %.1fs (alpha %.1fs, frame %.1fs, shifted frames %d)"
          % (nf, time.time() - t_start, t_alpha, t_frame, n_shifted))

    if a.audio:
        astart = a.audio_start if a.audio_start is not None else a.ba / 30.0
        dur = a.n / 30.0
        out2 = os.path.splitext(a.out)[0] + "_audio.mp4"
        subprocess.run([FFMPEG, "-y", "-v", "error", "-i", a.out,
                        "-ss", "%.3f" % astart, "-t", "%.3f" % dur, "-i", a.audio,
                        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
                        "-c:a", "aac", "-b:a", "192k", "-shortest", out2], check=True)
        print("audio muxed ->", out2)


if __name__ == "__main__":
    main()
