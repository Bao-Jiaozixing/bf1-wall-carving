# Pitfalls (learned the hard way)

| Symptom | Cause | Fix |
|---|---|---|
| White diamond holes inside the carving on shake frames | phase-correlation compensation leaves sub-pixel residual; wall cracks then exceed `abs(gray-bg)>25` and get restored as "foreground" | foreground protection only OUTSIDE RECT+-110 px, and drop connected components < 500 px |
| Figure "breathes" / rescales frame to frame | the union-crop branch re-crops and rescales every frame by its own ink bbox | one fixed mapping for all frames (`mask_fixed`): fit the full 480x360 frame into RECT |
| Artwork is tilted | reused the trim angle of a different screenshot | always re-fit the trim slope for the current wall |
| Crosshair covered / whole wall treated as crosshair | brightness threshold copied from a darker wall | small box around screen centre + higher threshold (`g>225`) |
| GPU vs CPU diff of 1-2/255 | float rounding | acceptable; parity is checked against the formula, not against the mp4 |
| Re-encoded mp4 differs from the reference (mean 0.39/255) | a +-1/255 input difference changes x264 decisions | not a regression; for bit-exact output keep inputs bit-identical |
| ffmpeg 9 rejects `-vsync` | renamed option | `-fps_mode passthrough` |
| Downloads slow / broken | mirrors rate-limit (429), resumed files get corrupted | fetch the single archive from a fast mirror, verify hash, extract locally |
| "Is there a voice / video playing in the recording?" | - | 16 kHz mono + faster-whisper (VAD) returns 0 segments; loudness peaks coincide with shake timestamps (= artillery); inspect a spectrogram |

Other notes
- Noise fields in `finish_gpu` must be generated with `numpy.random.default_rng`
  (fixed seeds) and cached once - do not use torch RNG.
- Stamp variants are keyed by position hash, so the texture is anchored to the
  wall and does not flicker between frames; only the silhouette edge changes.
- Screen blend `1-(1-a)(1-b)` equals `1-exp(-sum(-log(1-a)))`: use `scatter_add_`
  to stamp a thousand marks in one GPU pass (clamp a to 1-1e-6 first).
- `phaseCorrelate(bg_patch, frame_patch)` returns the shift s such that
  `warp(bg, +s)` matches the frame; shift the alpha layer by the same s.
