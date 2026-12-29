# bf1-wall-carving

把黑白剪影动画（Bad Apple!! 逐帧 480×360）用《战地 1》墙面上**真实锤击痕**一颗一颗「凿」到走廊白墙上。
从游戏截图（静态图）到对着墙录的 1080p60 游戏录像（全片视频）都支持。

Carve any black/white silhouette animation onto a wall in *Battlefield 1* screenshots or
wall-facing gameplay recordings, using the game's real hammer-strike marks as stamps.

![demo](assets/demo-sheet.jpg)

> 演示素材中左下角的玩家 ID / 小地图已打码（马赛克）。

5 秒样片（含炮击抖动帧）：[`assets/demo-5s.gif`](assets/demo-5s.gif)

## 原理（一句话）

每一颗凿痕都是截图里抠出的真实痕迹（200×200 alpha 模板），**不放大不缩小、不新造痕迹**；
它们按泊松蓝噪声落在墙坐标上（位置哈希决定每颗的镜像/旋转/缩放/亮度 → 帧间纹理不闪），
剪影只是一张「哪些候选点被凿」的掩码 —— 形从一颗颗真痕迹里长出来。
之后叠尘点、grain/blur/halo 收尾，再乘两层带噪声的低频扩散晕，最后 `out = frame·(1 − α·(1−k))` 乘性合成。

- **静态单帧**：`src/bad_apple_wall.py`（CPU，numpy/PIL/scipy）
- **GPU 快速版**：`src/gpu_fast_render.py`（印章库一次建好常驻显存 → 每帧 GPU `scatter_add_` 屏幕叠加 + GPU 收尾；实测 0.10 s/帧）
- **视频**：`src/video_pipe.py`（逐帧：相位相关测炮击抖动 → 平移 α 层补偿 → 前景保护（手/锤）→ 准星原像素回填 → GPU 合成 → raw 直通 ffmpeg）

## 仓库结构

```
src/
  _brush.py            印章内核：模板加载 / variant() 随机变体 / paste_max / _finish / _compose
  wall_art.py          STYLE_DENT 参数 + edge_specks 尘点（+ 原文字/字母模式）
  bad_apple_wall.py    单帧 / 片段 CPU 渲染（旧 9.6° 截图底图）
  gpu_fast_render.py   GPU 版：建印章库、出 alpha（mask_fixed / splat_gpu / finish_gpu）
  video_pipe.py        视频接入（抖动补偿 / 前景遮罩 / 准星 / ffmpeg 管道）
  calibrate.py         换素材时自动量压条斜率、墙亮度、准星框
  fetch_frames.py      逐帧下载器（多镜像回退）
assets/
  mark_template_200.npy   单枚真实锤击痕 alpha 模板（200×200）
  mark_bp_texture_72.npy  mottle 纹理
  base-wall.jpg           静态底图（持锤对白墙 1920×1080）
  demo-5s.gif / demo-sheet.jpg   效果演示
docs/
  calibration.md       换墙/换录像时的预校准清单
  pitfalls.md          踩过的坑与修法
```

## 快速开始

```bash
pip install numpy scipy pillow opencv-python
# GPU 路径（可选）：pip install torch --index-url https://download.pytorch.org/whl/cu124
# 视频编码需要 ffmpeg 在 PATH 上

# 1) Bad Apple 帧（480×360，6572 帧）：下载 bad_apple_video.mp4 后本地抽帧
#    https://github.com/wttdotm/bad_apple_resources  (bad_apple_video.mp4 7.3 MB)
mkdir -p work/vframes3
ffmpeg -i bad_apple_video.mp4 -fps_mode passthrough -start_number 1 work/vframes3/f%04d.png

# 2) 静态单帧（CPU，底图 assets/base-wall.jpg）
python src/bad_apple_wall.py --frames 4950 --frame-dir work/vframes3 --out out_4950.png

# 3) GPU 流程
python src/gpu_fast_render.py bank            # 建印章库 → work/bank_v2.npz（约 12 s）
python src/gpu_fast_render.py 4950            # 输出 alpha_4950.npy

# 4) 叠到墙面对录的视频（5 秒样片，含炮击抖动）
python src/video_pipe.py --video wall.mp4 --t0 195 --ba 4950 --n 150 --out sample.mp4 \
       --audio bad_apple_audio.mp3

# 5) 自动校准（换素材：一张白墙截图 或 一段墙前静止视频）
python src/calibrate.py --video wall.mp4 --write     # 或 --image shot.png --write
#    → work/config.json：角度、可画区 RECT、准星框+阈值、抖动检测 patch
#    gpu_fast_render.py / video_pipe.py 会自动读取（无 config 时用 BF1 默认值）
```

说明：自动校准假设**镜头正对墙**（压条斜率 |angle| ≤ 2°；正对录一段静止视频或截一张图即可）。
斜拍截图请用 `bad_apple_wall.py` 并手动设 `ANGLE` / `RECT`（该脚本自带旧 9.6° 演示常量）。

## 主要参数（都有来由，见 docs/）

| 参数 | 值 | 说明 |
|---|---|---|
| `pitch` | 13.5 | 泊松候选点间距（px）。更小=太密（9/12 被否） |
| 印章 | `STYLE_DENT` | mark_scale 0.145（≈20px），scale_var 0.9–1.25，blur 1.0，amax 0.92，apow 1.35，halo 3.4/0.42 |
| 扩散晕 | `HALO2=[(8,.50),(20,.30)]` | × 2.6σ 低频噪声 `clip(0.72+0.55nz, .25, 1.5)` |
| 尘点 | `specks=420, rad=26, a=(.02,.11), r=(.35,1.5)` | `wa.edge_specks` |
| 合成 | `k=(0.30, 0.31, 0.34)` | `out = frame·(1 − α·(1−k))` |
| 画幅 | RECT (250,95)–(1350,650) | 新录屏（正对墙，0°）：480×360 → 740×555 @ (430,95) |
| 旧静态底图 | RECT (708,290)–(1212,614)，angle −9.6° | 压条右低 9.6° |
| 准星 | box (940,525)–(980,555)，g>225，膨胀 1px | 屏幕空间，原像素回填 |

## 视频抖动处理（关键）

- 逐帧相位相关 `phaseCorrelate(bg_patch, frame_patch)` → 位移 (dx,dy)；`warp(α, +s)` 让图案贴住墙。
- 前景保护（手/锤/持握物）= `abs(gray − bg_shifted) > 25` 膨胀 3px **但 RECT 外扩 110px 内一律清零** + 连通域 <500px 丢弃。
  （否则炮击抖动那几帧的亚像素残差会把墙上裂纹判成前景 → 图案里出白洞。）
- 60fps 录屏 = 30fps 源帧 ×2；GPU 合成 → raw BGR 直通 ffmpeg（`libx264 -crf 16`）。
- 全片 3:39：4 段并行（段 k：`--t0 60+k*1643/30 --ba 1+k*1643 --n 1643`）→ `concat -c copy` → 混 `bad_apple_audio.mp3`。

## 性能实测（RTX 30 系显卡 / Ampere 级）

| 阶段 | 耗时 |
|---|---|
| 印章库（2145 个候选，S=68） | 12.5 s（一次） |
| alpha（GPU，单进程） | 0.10 s/帧 |
| 视频帧（GPU 合成，单进程） | 0.17 s/帧 |
| 全片 3:39（6572 α + 13144 帧，4 段并行） | **34 分钟** |
| 同样画幅 CPU 版（14 进程） | 约 5 小时 |

## 验收（量化）

- GPU vs CPU alpha 逐像素最大差 ≤ 2/255（>2 为 0）
- 逐帧洞检查（`gS − gO·(1−α·(1−k̄)) > 40 且 α>0.25`，排除准星）= 0 像素
- 准星与原帧差仅编码噪声（≤15/255）
- `ffprobe`：帧数 = 源帧数×2（60fps），时长与音频一致

## 版权与声明

- 代码与文档：**CC BY-SA 4.0**（见 `LICENSE`）。
- 《Bad Apple!!》影绘及其音频版权归原作者/上海爱丽丝幻乐团等权利人所有；
  `assets/mark_template_200.npy`、`base-wall.jpg`、演示 GIF/截图 来自《战地 1》
  （EA/DICE）画面截图，仅作非商业的粉丝示例/技术演示使用。
- 本仓库**不包含**游戏录像、Bad Apple 原始帧或音频；请自备素材。
