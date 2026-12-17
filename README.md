# RALLY AI · 网球训练复盘

上传一段单打录像，沿着时间轴逐拍回看。点一下落点图里的球，就能回到那次击球，查看双方站位、球拍位置和球的飞行轨迹。选中的片段可以导出为 MP4，方便和教练一起复盘。

**[下载体验录像 · 硬地单打六段集锦（01:02，约 10 MB）](https://raw.githubusercontent.com/3025895987-hash/RALLY-AI/main/examples/hardcourt-singles.mp4)**

克隆仓库后可直接选择 [examples/hardcourt-singles.mp4](examples/hardcourt-singles.mp4)。

## 先试一段对拉

1. 按下方步骤启动服务，打开 [RALLY AI](http://127.0.0.1:8765)。点「上传录像」，选择上面的 MP4，确认预览后点「开始分析」。
2. 分析完成后选「球员 1 · 近端」，点「查看我的报告」。在「分段回看」里选「第 2 段」，查看这一段的击球和落点。
3. 点「逐拍回看」，打开「球拍」和「轨迹」。点逐拍记录中的时间可跳转到触球或落地的画面。需要调整时，点「修正」修改归属、拍型或落点，也可以恢复原判。
4. 进入「图解」切换近端和远端，或在「一键集锦」里选择想保留的片段。

这段录像长 61.56 秒，含 1,539 帧，由不同比赛的六个片段剪辑而成。选择「全部」时，统计按画面近端和远端汇总。一次完整运行得到 48 次击球、43 个落地标记，其中 42 个关联到了前一拍。点开第 2 段可以看到 13 拍对拉。这段样片也用于调整识别参数，适合上手体验。[查看片段来源](examples/README.md)

## 在 Windows 启动

准备 Python 3.13（含 `py` 启动器）、Node.js 22.19 或以上版本、npm、curl 和带 `ffprobe`、`libx264` 的 FFmpeg。确认这些命令可以从终端运行。

双击 **[启动网球分析.cmd](启动网球分析.cmd)**。首次启动会创建虚拟环境、安装依赖、下载并校验约 574 MB 原始模型文件，再构建网页。请保持终端打开。使用支持 CUDA 的 PyTorch 可加快推理。仅用 CPU 处理整段录像会耗时更长。

手机和电脑连接同一可信 Wi-Fi 后，可用首页「手机扫码」打开上传页面。录像和报告存放在运行服务的电脑上。用原浏览器和相同地址打开「我的训练」查看历史记录。只在本机使用时可运行 `.\启动网球分析.cmd -ListenAddress 127.0.0.1`。

<details>
<summary>命令行安装与启动</summary>

在仓库根目录执行以下命令。若已在虚拟环境中安装适配显卡的 PyTorch，可以跳过安装 torch 的步骤。

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install torch
.\.venv\Scripts\python.exe models/setup_models.py
npm ci
npm run build
.\启动网球分析.cmd
```

也可以通过环境变量 `RALLY_GPU_PYTHON` 指定已有的 PyTorch 解释器路径。球拍检测默认使用同一解释器，需要 NumPy 与 OpenCV，可通过 `RACKET_PYTHON` 单独指定。

已有模型原件时，将 `tracknet_model.pt` 和 `yolov8n.onnx` 放入 `models/`，将 `epoch_300.pth` 和 `best_PCK_epoch_90.pth` 放入 `models/racketpose/`。用装有 PyTorch 和 NumPy 的解释器运行 `python models/setup_models.py --offline`，再运行 `python models/setup_models.py --check` 核对文件。

</details>

## 识别与统计

- **定位击球**　[TrackNet](https://huggingface.co/aadeshroy05/tennis-tracknet-weights) 跟踪网球，[YOLOv8n](https://huggingface.co/unileon-robotics/YOLO8-ONNX) 检测球员，[RacketPose](https://huggingface.co/linfeng302/RacketVision-Models) 定位球拍五个关键点。程序按镜头分段，综合拍面与球的距离、球路变化和球员位置判断触球时刻。
- **落点与球速**　结合球场线和球路变化推算落地位置。球速为触球到首次落地的水平平均速度估算。回放标注推算事件和人工修正，判定依据不足的球保留为待定。正反手按右手持拍估计。
- **训练反馈**　按有效击球的成功比例与落点分布给出练习建议。跑动距离来自球员在球场平面上的位移，热量由体重和运动时长估算。
- **使用自己的录像**　建议从底线后方固定拍摄，保持双方脚部、球场四角和球网清晰可见。默认支持最长 5 分钟、最多 18,000 帧、最大 1 GB 的单段录像。出现校准提示时按远左、远右、近右、近左依次对齐单打场地四角。

## 代码与验证

[上传与任务队列](backend/store.py) · [识别入口](backend/mix_upload.py) · [击球与落点关联](backend/contact_review.py) · [发球与回击判断](benchmark/mix_profile.py) · [球速估计](src/flight.ts) · [报告与回放](src/Report.tsx)

相同浏览器会话重新上传同一段录像时，服务会校验文件、模型、算法和标定参数，复用仍然有效的计算结果。新任务独立保存选人和修正记录。设置 `RALLY_ANALYSIS_CACHE=0` 后重启可关闭跨任务复用。

```powershell
npm test
.\.venv\Scripts\python.exe -m pytest -q backend
```

安装权重后，设置 `$env:RALLY_TEST_INFERENCE='1'` 再运行上面的 Python 测试，可同时执行完整样片和黑屏录像推理。在页面已构建、服务运行时，还可以执行以下浏览器测试。

```powershell
npx playwright install chromium
npm run test:progress
npm run e2e
```
