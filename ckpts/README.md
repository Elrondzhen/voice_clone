# 模型文件 / Model files

## 小窗口及命令行

- 旧版迁移：点击「模型管理 → 导入旧版目录」，选择安装根目录，不是 `ckpts/` 子目录。仅复制清单中的模型，不复制用户音色库、录音和程序文件。
- 离线导入：ZIP 根目录直接放 `ckpts/` 和 `preprocess/`，或逐个导入同名权重。无需把录音放入 ZIP。
- 新用户：点击「下载 / 继续下载公开模型」，从 [ASLP-lab/MeanVC2](https://huggingface.co/ASLP-lab/MeanVC2) 获取五项。中断后再次点击可尝试续传；服务器不支持时重新下载。WavLM 结构配置由随附 JSON 本地生成，无需额外下载基座模型。
- **手动下载 / Manual download:** [WavLM + ECAPA 微调权重（上游 Google Drive）](https://drive.google.com/file/d/1-aE1NfzpRCLxA4GUxX9ITI3F9LlbtEGP/view)，以 `wavlm_large_finetune.pth` 导入，或放到下列路径。请遵守来源许可。
- 启动只检查文件大小。导入、下载及手动校验以 1.2 实测文件的 SHA256 为准，不是上游签名。不同版本或自定义权重可能被拒绝；请先备份，验证成功后才会替换同名文件。导入后重启以刷新模型选择。

```powershell
python initialization.py --task all
python initialization.py --import-from <old-installation-or-zip>
python initialization.py --verify
```

以上为独立命令，替换尖括号中的路径。校验未通过（包括尚未下载微调权重）时退出码为 1。只使用可信来源提供的模型，不要将陌生权重直接放入运行目录。

完整应用和打包需要以下七个文件（路径相对仓库根目录）：

```text
ckpts/pretrained_models/meanvc2_40ms_40ms.safetensors
ckpts/pretrained_models/meanvc2_120ms_40ms.safetensors
ckpts/vocos/vocos.pt
preprocess/ckpts/fastu2pp_80ms.pt
preprocess/ckpts/fastu2pp_160ms.pt
preprocess/ckpts/wavlm_large_cfg.pt
preprocess/ckpts/wavlm_large_finetune.pth
```

40ms 搭配 80ms ASR，120ms 搭配 160ms ASR。模型配置 JSON 在 `src/config/`，必须保留。权重不可随意混用；自行核对各来源的许可和校验值，不要上传私人录音或模型缓存。
