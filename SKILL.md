---
name: bf1-wall-carving
description: Use when 输入一张战地1白墙截图或墙前静止视频，用真实锤痕在墙上凿出剪影/动画。
---

# bf1-wall-carving（agent skill 版）

输入 = 一张《战地 1》白墙截图（或对着墙录的静止视频）＋ 一个 480×360 黑白剪影帧序列（默认 Bad Apple）。
输出 = 剪影被「游戏内真实锤击痕」一颗颗凿到墙面上的成品图或视频。

## 何时用
- 「用战地一扳手/锤痕在墙上画 / 把 Bad Apple 凿到墙上 / 在这张白墙截图里画…」
- 给的是白墙截图或墙前静止录像 + 任意黑白剪影（单帧、片段或全片）

## 流程（仓库在 src/）
1. 准备帧：`bad_apple_video.mp4`（wttdotm/bad_apple_resources，7.3 MB）→
   `ffmpeg -i bad_apple_video.mp4 -fps_mode passthrough -start_number 1 work/vframes3/f%04d.png`
2. 校准（截图或录像）：
   `python src/calibrate.py --video rec.mp4 --write`（或 `--image shot.png --write`）
   → `work/config.json`：墙面角度（压条斜率）、RECT、准星框/阈值、抖动 patch。
   注意：仅当镜头正对墙（|angle|≤2°）自动校准有效。
3. 印章库（一次）：`python src/gpu_fast_render.py bank`
4. 出帧：`python src/gpu_fast_render.py 4950`（GPU，0.10 s/帧）；CPU 单帧：`python src/bad_apple_wall.py --frames 4950 --out out.png`
5. 贴到录像：`python src/video_pipe.py --video rec.mp4 --t0 195 --ba 4950 --n 150 --out sample.mp4 --audio bad_apple_audio.mp3`
6. 验收：见 `docs/calibration.md`、`docs/pitfalls.md`；抽帧拼图自查（端正、无洞、准星/HUD/手锤正常）

## 硬规则
- 印章只能用真实锤痕模板（`assets/mark_template_200.npy`）；不放大缩小、不合成、不叠噪点
- 不要求剪影黑实：不 mask 裁切、不补洞、不压暗成黑块
- 泊松分布（pitch 13.5），不用六角格/环排；边缘要有浅色扩散晕
- 全片固定映射（禁止逐帧按 ink bbox 重缩放）；墙坐标锚定（位置哈希）
- 准星/HUD 永远最上层（原像素回填）
- 前景遮罩只在 RECT±110px 之外生效 + 连通域 ≥500px（防抖动帧白洞）
- 每改一轮先出 1 帧或 5 秒样片确认，再批量

## 关键参数
`STYLE_DENT`（mark_scale 0.145 ≈20px, blur 1.0, amax 0.92, apow 1.35, halo 3.4/0.42）·
`HALO2=[(8,.50),(20,.30)]` × 2.6σ 噪声 · `k=(0.30,0.31,0.34)` · `out = frame·(1−α·(1−k))` ·
相位相关补偿（warp α 用同一 (dx,dy)）· ffmpeg `libx264 -crf 16` raw 管道 · 4 段并行 + concat。
