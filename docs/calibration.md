# Calibration checklist (new wall / new recording)

Everything here is measured on a clean background image: either a screenshot
without HUD or, for recordings, the temporal median of ~40 frames
(`video_pipe.make_bg` / `calibrate.py --video`).

| What | How | BF1 example |
|---|---|---|
| Stamp template | cut the single-strike close-up: fit a 2D quadratic to the background and subtract it -> 200x200 alpha npy | `assets/mark_template_200.npy` |
| Wall rotation | per-column argmin (trim line) / argmax|grad| (baseboard), `polyfit(y~x)`, angle = atan(slope) | old screenshot 9.6 deg -> PIL `-9.6`; video wall 0.02 deg -> `0` |
| Drawing RECT | between trim line (+~15 px) and baseboard (-~40 px); keep clear of minimap / hand / hammer / holding item | `(250, 95, 1350, 650)` = 1100x555 |
| Crosshair / HUD | bright screen-space pixels near the centre; box + threshold tuned to the wall brightness | box `(940,525)-(980,555)`, `g>225`, dilate 1 px |
| Recording brightness | median gray stats of the background (crosshair threshold, `k` factors) | 159.6-160.6, wall ~185-200 |
| Source->wall mapping | ONE fixed transform for the whole film (full-frame / union bbox): scale + centre, never per-frame ink bbox | 480x360 -> 740x555 at (430, 95) |
| Polarity | dark pixels = carved, white = bare wall; never auto-flip per frame | black-bg frames -> whole block carved, light shape left bare |
| Shake check | phase-correlate a wall patch against the background over time; if occasionally >0.3 px you need the shift compensation | 8/1377 samples >1 px, max 4.2 px vertical |

Run `python src/calibrate.py --video rec.mp4` to print slopes, grey stats and
the crosshair box automatically, then edit the constants at the top of
`src/gpu_fast_render.py` (RECT, PITCH, SEED, `mask_fixed`) and
`src/video_pipe.py` (CROSS_BOX, PATCH, shift threshold).
