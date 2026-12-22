# Hillsmodel 1.3

[English](README.en.md) · [安装与打包](docs/installation.md) · [模型准备](ckpts/README.md) · [性能测试](docs/performance.md) · [更新记录](docs/changelog.md)

基于 [ASLP-lab/MeanVC2](https://github.com/ASLP-lab/MeanVC2) 的本地语音转换工具。以实时响应和声音连续性为先。主界面是 Windows 原生小窗口，另提供仅监听本机的网页界面。本仓库是独立衍生项目，不是上游官方发行版。

## 1.3 小窗口 Lite

程序与模型分离。首次启动选择「模型管理」→「导入旧版目录」，指向含 `ckpts/` 和 `preprocess/` 的安装根目录即可复用旧权重。也可从上游下载公开模型后手动补齐音色权重。Lite 不含 FFmpeg，建议使用 WAV。详见[模型管理](ckpts/README.md)。

## 开始使用

Windows 10/11 x64，Python 3.11（含 Tkinter），建议有线耳机。以下命令在仓库根目录的 PowerShell 执行：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-runtime.txt
.\.venv\Scripts\python.exe initialization.py --task all
```

**下载脚本不能自动取得所有权重。** 按[模型清单](ckpts/README.md)手动补齐 WavLM 微调权重，确认配置文件存在。建议将 `ffmpeg` 和 `ffprobe` 放入 PATH，或设置 `FFMPEG_DIR` 指向二者所在目录。准备完毕后启动小窗口：

```powershell
.\.venv\Scripts\python.exe app_native.py
```

1. 选择本人或获授权的单人录音，建议 10–15 秒、无伴奏。提取后可在本地音色库复用或删除。
2. 文件转换可独立选择 40ms / 120ms 模型和 1–4 步。输出 16 kHz 单声道 WAV。
3. 实时变声建议从 40ms 单步开始，选择麦克风和耳机。设置页可在不开麦的情况下估算推理耗时。模型名不是端到端延迟。

可选网页版：安装 `requirements-app.txt` 后运行 `python app.py`。默认从 `127.0.0.1:7860` 寻找端口。训练与评估使用独立的 `requirements.txt`，不是启动小窗口的前提。

## 数据与授权

`voice_library/` 保存音色向量和索引，`output_app/` 可能保留音频副本和生成结果。删除音色不等于删除原录音或所有缓存。两处都不应上传。仅使用授权音频，禁止欺诈或误导性冒充。

仓库不含模型权重、录音、虚拟环境、FFmpeg 和安装包。代码许可与第三方资源说明见 [LICENSE](LICENSE) 和 [NOTICE](NOTICE)。模型、图标和第三方二进制的再分发权限须单独确认。引用上游请见 [MeanVC2 论文](https://arxiv.org/abs/2606.09050)。
