# 模型文件 / Model files

从仓库根目录运行 `python initialization.py --task all`。脚本从 [ASLP-lab/MeanVC2](https://huggingface.co/ASLP-lab/MeanVC2) 获取主模型、ASR 和 Vocos，并尝试下载 [Microsoft WavLM Large](https://github.com/microsoft/unilm/tree/master/wavlm) 提取配置。网络或上游链接可能变化，请逐项核对，脚本结束不等于所有权重齐全。

**手动下载 / Manual download:** [WavLM + ECAPA 微调权重（上游提供的 Google Drive 链接）](https://drive.google.com/file/d/1-aE1NfzpRCLxA4GUxX9ITI3F9LlbtEGP/view)，保存为 `preprocess/ckpts/wavlm_large_finetune.pth`。仅使用可信来源。若配置未生成，将官方 `WavLM-Large.pt` 保存为 `preprocess/ckpts/wavlm_large.pt`，再运行 `python initialization.py --task preprocess`。若已有匹配的配置与微调权重，应用推理不需要基座文件。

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
