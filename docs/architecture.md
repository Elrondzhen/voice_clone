# 架构 / Architecture

- `app_native.py`：Tkinter 桌面版；`app.py`：共享业务后端和按需导入 Gradio 的本地网页界面。`runtime/run_rt.py` 提供推理和命令行入口。
- 参考音频先解码、混为单声道并重采样至 16 kHz。能量阈值只估计有效声音，并不识别多人或背景音乐。WavLM Large + ECAPA-TDNN 生成 256 维音色向量，可选同一人多片段融合。`voice_library/` 为本地私有数据。
- Fast-U2++ 提取内容特征，GTM/TVT 检索目标音色条件，DiT 生成 Mel，Vocos 解码。设备周期 40ms；模型的 40ms/120ms 名称指生成分块，不是整体延迟。应用中采集、播放和推理分工，队列有界，过载可能丢块。
- 文件模式独立选择模型和步数；按整段时间网格插值并按窗口解码，输出长度按 16 kHz 输入裁剪。实时模式在持续高负载下可降低步数。原生界面不需要 Web 服务。
- `src/`、`scripts/`、`preprocess/` 保留上游研究、训练和离线推理入口。冻结运行时模型配置来自包内 `src/config`，权重位于可执行文件旁边。
