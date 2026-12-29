# bf1-wall-carving

把 Bad Apple 的黑白剪影帧渲染成《战地 1》墙面上的锤击痕图案。输入为一张白墙截图，或一段镜头正对墙面的静止录像；输出为静态图或 60fps 视频。

演示素材中左下角玩家 ID 与小地图已打码。

![demo](assets/demo-sheet.jpg)

5 秒样片含炮击抖动帧：`assets/demo-5s.gif`

## 依赖

```
pip install -r requirements.txt
```

GPU 路径另需 CUDA 版 PyTorch：

```
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

视频合成需要 ffmpeg 位于 PATH。

## 快速开始

### 1. 准备 Bad Apple 帧

下载 `bad_apple_video.mp4`，来源为 wttdotm/bad_apple_resources，480×360，6572 帧。抽帧命令：

```
ffmpeg -i bad_apple_video.mp4 -fps_mode passthrough -start_number 1 work/vframes3/f%04d.png
```

### 2. 校准输入画面

```
python src/calibrate.py --video wall.mp4 --write
```

或对截图：

```
python src/calibrate.py --image shot.png --write
```

脚本测量压条线斜率、踢脚线位置、屏幕中心亮像素，写出 `work/config.json`。`gpu_fast_render.py` 与 `video_pipe.py` 读取该文件；文件缺失时使用 BF1 默认常量。自动校准适用于镜头正对墙面的情况，压条线斜率绝对值不超过 2 度。斜拍截图使用 `bad_apple_wall.py`，手动设置 `ANGLE` 与 `RECT`。

### 3. 单帧渲染

CPU：

```
python src/bad_apple_wall.py --frames 4950 --frame-dir work/vframes3 --out out_4950.png
```

GPU：

```
python src/gpu_fast_render.py bank
python src/gpu_fast_render.py 4950
```

### 4. 视频合成

```
python src/video_pipe.py --video wall.mp4 --t0 195 --ba 4950 --n 150 --out sample.mp4 --audio bad_apple_audio.mp3
```

`--t0` 为录像起始秒，`--ba` 为首帧 Bad Apple 帧号，`--n` 为使用的 Bad Apple 帧数。

全片 3:39 的合成方式：分为 4 段并行渲染，段号 k 取 0 至 3，参数为 `--t0 60+k*1643/30 --ba 1+k*1643 --n 1643`，输出段文件后以 `concat -c copy` 合并，再混入 `bad_apple_audio.mp3`。

## 处理流程

1. 印章来自截图抠出的真实锤击痕模板 `assets/mark_template_200.npy`，尺寸不缩放。每枚印章按位置哈希生成镜像、旋转、缩放、亮度上的小幅变体，同一墙面坐标上的印章在不同帧中保持不变。
2. 候选落点由泊松蓝噪声在绘制区内一次生成，全片共用。每帧取落在剪影蒙版内的候选点。
3. GPU 路径对选中印章执行 `scatter_add_` 屏幕叠加。屏幕叠加与逐枚相乘等价，形式为 1-exp(-Σ -log(1-a))。
4. 收尾包含 grain、blur、halo、noise 与两层噪声调制的低频扩散晕。噪声场固定随机种子，首次调用生成后缓存。
5. 合成公式为 `out = frame * (1 - alpha * (1 - k))`，`k` 取 0.30、0.31、0.34。
6. 视频路径逐帧计算相对时间中值背景的相位相关位移，用于炮击抖动补偿；先用前景差分保护手部与工具，再回填屏幕空间准星的原像素。

## 参数

| 参数 | 值 | 说明 |
| --- | --- | --- |
| `pitch` | 13.5 | 泊松候选点间距，单位像素。取值 9 或 12 时图案过密，不采用 |
| 印章样式 | `STYLE_DENT` | mark_scale 0.145，scale_var 0.9 至 1.25，blur 1.0，amax 0.92，apow 1.35，halo_sigma 3.4，halo_gain 0.42 |
| 扩散晕 | `HALO2 = [(8.0, 0.50), (20.0, 0.30)]` | 乘 2.6 倍标准差噪声，限幅 0.25 至 1.5 |
| 尘点 | specks 420，半径 26 | alpha 0.02 至 0.11，尺寸 0.35 至 1.5 |
| 合成系数 | k = 0.30, 0.31, 0.34 | 通道顺序 R、G、B |
| 视频画幅 | RECT (250, 95) 至 (1350, 650) | 对应正对墙面的 1080p 录像，源帧 480×360 映射到 740×555，位置 (430, 95) |
| 静态底图 | RECT (708, 290) 至 (1212, 614)，角度 -9.6 度 | 对应 `assets/base-wall.jpg`，压条线右低 9.6 度 |
| 准星保护 | 框 (940, 525) 至 (980, 555)，灰度大于 225 | 膨胀 1 像素，回填原像素 |

## 抖动处理

录像中的炮击会造成 1 至 4 像素的整体位移。处理方式如下：

1. 每帧与时间中值背景做相位相关，得到位移 dx、dy。位移超过 0.35 像素时，将 alpha 层按相同位移平移，背景同时平移用于前景差分。
2. 前景差分取 `abs(gray - bg) > 25` 并膨胀 3 像素。绘制区外扩 110 像素范围内清空前景标记，连通域小于 500 像素的块丢弃。该规则用于避免抖动帧中墙面纹理被误判为前景，导致图案内部出现未压暗的亮像素。
3. 60fps 视频中每帧 Bad Apple 图像使用两次。合成结果以 BGR 原始帧写入 ffmpeg，编码参数 `libx264 -crf 16`。

## 性能

测试环境为 RTX 30 系显卡。

| 阶段 | 耗时 |
| --- | --- |
| 印章库构建，2145 个候选 | 12.5 秒，一次 |
| alpha 生成，GPU，单进程 | 0.10 秒每帧 |
| 视频帧合成，GPU，单进程 | 0.17 秒每帧 |
| 全片 3:39，6572 帧 alpha 加 13144 帧视频，4 段并行 | 34 分钟 |
| 同画幅 CPU 14 进程 | 约 5 小时 |

## 验收

- GPU 与 CPU 的 alpha 逐像素最大差不超过 2/255，差值大于 2 的像素数为 0。
- 逐帧空洞检查：按 `gS - gO*(1 - a*(1-k̄)) > 40` 且 `a > 0.25` 统计，排除准星框后像素数为 0。
- 准星区域与源帧的差仅为编码噪声，最大不超过 15/255。
- ffprobe 检查：60fps 输出帧数为源帧数两倍，时长与音频一致。
- 抽帧拼图检查：图案与墙面水平线平行，无空洞，HUD 与手部完整。

## 许可与版权

- 代码与文档采用 CC BY-SA 4.0，见 `LICENSE`。
- Bad Apple 影绘与音频版权归原作者及上海爱丽丝幻乐团等权利人所有。
- `assets/mark_template_200.npy`、`assets/base-wall.jpg` 与演示 GIF 来自《战地 1》画面截图，版权归 EA DICE 所有，仅用于非商业演示。
- 仓库不包含游戏录像、Bad Apple 原始帧与音频。
