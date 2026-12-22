# 安装、测试和 Windows 打包

按 [README](../README.md) 安装 Python 3.11 及依赖，按[模型清单](../ckpts/README.md)准备资源。下列命令在仓库根目录、已激活的虚拟环境中运行。Tkinter 需要 Python 安装程序的 Tcl/Tk 组件。非 WAV 输入建议同时安装 FFmpeg 和 ffprobe。

- 桌面：`python app_native.py`。文件转换和实时变声共用管线，请勿同时运行。
- 网页：`python -m pip install -r requirements-app.txt`，再 `python app.py`。关闭服务请在终端按 Ctrl+C。
- 命令行：`python runtime/run_rt.py --mode file --model 120ms --target-spk reference.wav --input input.wav --output converted.wav`。参考文件由使用者提供。
- CUDA：在独立环境中先从 PyTorch 官方匹配的索引安装同版本 torch 和 torchaudio。CPU 包不含 CUDA。硬件推荐是初始规则，请用实际测速验证。
- 训练：在单独环境安装 `requirements.txt`，参照 [上游训练说明](https://github.com/ASLP-lab/MeanVC2#-training) 及 `scripts/`。示例清单仅占位，需自行准备授权数据和验证集。建议 Linux，训练工具不是桌面打包依赖。

## 自测

```powershell
python -I tests/regression.py
python -I tests/regression.py --ui --reference reference.wav
python -I tests/benchmark.py --input input.wav --reference reference.wav
```

第一项无需权重；`--ui` 要求图形桌面及网页依赖；`--reference` 需完整权重和本人或获授权的干净人声。测速输入为至少 10 秒的 16 kHz 单声道 WAV，仅测计算，不打开麦克风。完整回归测试使用临时音色库，不修改现有音色。

## 打包

Windows x64、Git Bash、uv、Python 3.11、FFmpeg、Inno Setup 7（含简体中文语言文件）。使用干净的 CPU 版 `.venv`。以下在 Git Bash 中运行：

```bash
bash packaging/install_deps.sh
bash packaging/build_native.sh --check
bash packaging/build_native.sh
ISCC.exe packaging/hillsmodel_native.iss
```

Web 版改用 `build_web.sh`、`hillsmodel_web.iss`。也可用 `python -I packaging/build.py native`。`PYTHON` 可指定构建解释器，`FFMPEG_DIR` 指定同时含两个 exe 的目录；不指定时查 PATH。`--check` 仅检查资源存在且非空。构建生成 `build/` 和 `dist/`，Inno 输出到 `installer/`。若已有同名产物，先移到其他目录备份，避免丢失用户数据。请勿在打包目录内运行并留下测试数据后再制作安装包。

**发行前**确认模型、依赖、图标和 FFmpeg 的分发授权与附带声明，使用可信发布渠道并测试干净安装。构建脚本默认复制七个权重和 FFmpeg，构建成功不代表取得分发许可。不将大文件提交 Git；发布前核对平台单附件大小限制。

## Lite 小窗口版（不含模型及 FFmpeg）

在同样的构建环境运行以下命令，Lite 构建无需预装模型和 FFmpeg：

```bash
bash packaging/build_native.sh --lite --check
bash packaging/build_native.sh --lite
ISCC.exe packaging/hillsmodel_lite.iss
python -I tests/test_model_manager.py
```

目录为 `dist-lite/HillsmodelNative`，安装包为 `installer/HillsmodelSetup-1.3-Lite.exe`。首次启动请使用[模型管理](../ckpts/README.md)。Lite 与完整版使用相同 AppId，升级前请备份音色库和自定义权重。不要直接把同一目录下的构建测试数据加入发布包。
