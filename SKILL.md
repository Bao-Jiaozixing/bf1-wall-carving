---
name: bf1-wall-carving
description: Use when 输入一张战地1白墙截图或墙前静止视频，用真实锤痕在墙上渲染剪影或动画。
---

# bf1-wall-carving

输入为一张《战地 1》白墙截图，或一段镜头正对墙面的静止录像，以及一个 480×360 黑白剪影帧序列，默认使用 Bad Apple。输出为剪影由游戏内真实锤击痕构成的静态图或视频。

## 适用场景

- 用战地 1 的锤击痕在墙上作画。
- 把 Bad Apple 渲染到墙面截图上。
- 输入为白墙截图或墙前静止录像。

## 流程

脚本位于 `src/`。

1. 准备源帧。下载 `bad_apple_video.mp4`，来源 wttdotm/bad_apple_resources，大小 7.3 MB。抽帧命令：
   `ffmpeg -i bad_apple_video.mp4 -fps_mode passthrough -start_number 1 work/vframes3/f%04d.png`
2. 校准。执行 `python src/calibrate.py --video rec.mp4 --write`，截图使用 `--image shot.png --write`。脚本写出 `work/config.json`，包含墙面角度、RECT、准星框与阈值、抖动检测 patch。自动校准要求压条线斜率绝对值不超过 2 度。
3. 构建印章库，执行一次：`python src/gpu_fast_render.py bank`。
4. 渲染 alpha：`python src/gpu_fast_render.py 4950`，GPU 路径每帧 0.10 秒。CPU 单帧：`python src/bad_apple_wall.py --frames 4950 --out out.png`。
5. 视频合成：`python src/video_pipe.py --video rec.mp4 --t0 195 --ba 4950 --n 150 --out sample.mp4 --audio bad_apple_audio.mp3`。
6. 验收按 `docs/calibration.md` 与 `docs/pitfalls.md` 执行，并抽取帧拼图检查图案方向、空洞、准星与 HUD 完整性。

## 约束

- 印章只使用真实锤痕模板 `assets/mark_template_200.npy`，不缩放，不合成，不叠加全局噪点。
- 不要求剪影实心。不做蒙版裁切，不补洞，不压暗成黑块。
- 落点使用泊松分布，pitch 取 13.5，不使用六角晶格或环状排布。边缘保留浅色扩散晕。
- 全片使用固定映射，不按单帧 ink bbox 重新缩放。纹理锚定墙坐标，由位置哈希决定变体。
- 准星与 HUD 保持在最上层，使用原像素回填。
- 前景保护在 RECT 外扩 110 像素之外生效，连通域不小于 500 像素。
- 参数调整后先输出单帧或 5 秒样片，确认后再批量渲染。

## 参数

- 印章样式 `STYLE_DENT`：mark_scale 0.145，约 20 像素；blur 1.0，amax 0.92，apow 1.35，halo 3.4/0.42。
- 扩散晕 `HALO2 = [(8.0, 0.50), (20.0, 0.30)]`，乘 2.6 倍标准差噪声。
- 合成系数 `k = (0.30, 0.31, 0.34)`，公式 `out = frame * (1 - alpha * (1 - k))`。
- 抖动补偿：相位相关位移同时用于 alpha 层平移与背景差分。
- 编码：ffmpeg `libx264 -crf 16`，原始帧通过管道写入。全片采用 4 段并行渲染后 `concat -c copy` 合并。
