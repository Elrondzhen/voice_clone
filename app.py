#!/usr/bin/env python3
"""
MeanVC2 实时变声器 v1.2（Gradio 简易界面）

功能：
  1. 启动时检测硬件（GPU/显存/内存/CPU），自动推荐并应用最优模型/设备/步数配置
  2. 克隆音色：上传任意格式音频（自动转 16k wav）或直接在页面里录音
  3. 音色库：历史克隆音色持久保存，可复用、可删除
  4. 文件转换：输入任意格式音频 → 输出变声后的 wav
  5. 实时变声：输入/输出设备自动识别（默认跟随 Windows 右下角系统设置）

运行：
  python app.py
"""

from __future__ import annotations

import ctypes
from collections import deque
from functools import wraps
import os
import re
import sys
import threading
import time
import uuid

import numpy as np
import torch

# GBK 控制台打印 emoji（✅/❌）会抛 UnicodeEncodeError，降级为替换字符
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")

if getattr(sys, "frozen", False):
    # PyInstaller exe：权重/资源放在 exe 旁边目录
    ROOT = os.path.dirname(sys.executable)
else:
    ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "runtime"))


# ---------------------------------------------------------------------------
# ffprobe/ffmpeg：Gradio 处理非 WAV 上传需要系统 ffprobe。
# 若 PATH 中找不到，则把本地 ffmpeg 构建挂载进当前进程（FFMPEG_DIR 可覆盖）。
# ---------------------------------------------------------------------------
def _ensure_ffmpeg_on_path():
    import shutil
    candidates = [os.environ.get('FFMPEG_DIR'), os.path.join(ROOT, 'ffmpeg')]
    for d in candidates:
        if d and all(shutil.which(tool, path=d) for tool in ('ffmpeg', 'ffprobe')):
            os.environ['PATH'] = os.path.abspath(d) + os.pathsep + os.environ.get('PATH', '')
            return
    if shutil.which('ffprobe') and shutil.which('ffmpeg'):
        return
    print("[App] WARNING: 未找到 ffprobe，非 WAV 音频上传会失败。"
          "请安装 ffmpeg 并加入 PATH，或设置 FFMPEG_DIR 环境变量指向其 bin 目录。")


_ensure_ffmpeg_on_path()

from runtime.run_rt import VCRunner, MODEL_PATHS  # noqa: E402

# ---------------------------------------------------------------------------
# 权重文件
# ---------------------------------------------------------------------------
VC_MODEL_FILES = {
    "120ms": "ckpts/pretrained_models/meanvc2_120ms_40ms.safetensors",  # 质量优先
    "40ms": "ckpts/pretrained_models/meanvc2_40ms_40ms.safetensors",    # 低延迟
}

# ---------------------------------------------------------------------------
# 硬件检测 + 配置推荐
# ---------------------------------------------------------------------------
def _get_ram_gb() -> float | None:
    try:
        import psutil
        return psutil.virtual_memory().total / (1 << 30)
    except Exception:
        pass
    try:  # Windows fallback
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        return st.ullTotalPhys / (1 << 30)
    except Exception:
        return None


def detect_hardware() -> dict:
    hw = {"cpu": os.cpu_count() or 4, "ram": _get_ram_gb(),
          "cuda": torch.cuda.is_available(), "gpu": None, "vram": 0.0}
    if hw["cuda"]:
        prop = torch.cuda.get_device_properties(0)
        hw["gpu"] = prop.name
        hw["vram"] = prop.total_memory / (1 << 30)
    return hw


def recommend_config(hw: dict | None = None) -> dict:
    """按硬件推荐 模型 / 运行设备 / 克隆设备 / 实时 ODE 步数。"""
    hw = hw or detect_hardware()
    has_40 = os.path.exists(os.path.join(ROOT, VC_MODEL_FILES["40ms"]))
    has_120 = os.path.exists(os.path.join(ROOT, VC_MODEL_FILES["120ms"]))
    if hw["cuda"] and hw["vram"] >= 4:
        rec = {"device": "cuda", "spk_device": "cuda", "model": "40ms", "steps": 2,
               "reason": f"{hw['gpu']}（{hw['vram']:.0f}GB 显存）充足，GPU 加速全管线"}
    elif hw["cuda"]:
        rec = {"device": "cpu", "spk_device": "cuda", "model": "40ms", "steps": 1,
               "reason": f"{hw['gpu']} 显存仅 {hw['vram']:.1f}GB：克隆音色用 GPU、实时管线用 CPU 更稳"}
    elif hw["cpu"] >= 6:
        rec = {"device": "cpu", "spk_device": "cpu", "model": "40ms", "steps": 1,
               "reason": f"{hw['cpu']} 核 CPU 足够 40ms 单步实时（实测 RTF≈0.64）"}
    else:
        rec = {"device": "cpu", "spk_device": "cpu", "model": "120ms", "steps": 2,
               "reason": f"CPU 仅 {hw['cpu']} 核，120ms 大块预算更稳（延迟较高）"}
    # 权重缺失时退回另一个模型
    if rec["model"] == "40ms" and not has_40 and has_120:
        rec["model"], rec["steps"] = "120ms", 2
        rec["reason"] += "；40ms 权重缺失，退回 120ms"
    elif rec["model"] == "120ms" and not has_120 and has_40:
        rec["model"], rec["steps"] = "40ms", 1
        rec["reason"] += "；120ms 权重缺失，退回 40ms"
    return rec


_REC = recommend_config()

# ---------------------------------------------------------------------------
# 全局状态（懒加载，全应用共享一份模型；默认值来自硬件推荐）
# ---------------------------------------------------------------------------
LOCK = threading.Lock()
# 保护 runner 的流式缓存：文件转换与实时变声不能同时操作同一个 runner
PIPELINE_LOCK = threading.Lock()


def exclusive(busy):
    # Gradio events and Tk workers may overlap. Never mutate a live runner.
    def decorate(fn):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            if not PIPELINE_LOCK.acquire(False):
                return busy
            try:
                return fn(*args, **kwargs)
            finally:
                PIPELINE_LOCK.release()
        return wrapped
    return decorate


BUSY_MSG = '请先停止实时变声或等待当前任务完成。'

STATE = {
    "spk_model": None,     # WavLM + ECAPA-TDNN
    "spk_emb": None,       # 当前克隆的音色嵌入 torch.Tensor [1, 256]
    "spk_name": None,
    "spk_id": None,        # 当前音色在音色库中的 id（临时克隆为 None）
    "runner": None,        # VCRunner（含 ASR + VC + Vocoder）
    "device": _REC["device"],        # 实时/文件转换管线设备
    "spk_device": _REC["spk_device"],  # 克隆音色（WavLM）设备
    "model": _REC["model"],
    "rt": None,            # RealtimeStreamer 线程
    "rt_steps": _REC["steps"],  # 实时变声 ODE 步数（1=最低延迟，2=更高质量）
}
TEMP_DIR = os.path.join(ROOT, "output_app")
os.makedirs(TEMP_DIR, exist_ok=True)

# 需要检查的权重文件
WEIGHT_FILES = {
    "VC 模型 120ms（质量优先）": VC_MODEL_FILES["120ms"],
    "VC 模型 40ms（低延迟）": VC_MODEL_FILES["40ms"],
    "声码器 Vocos": "ckpts/vocos/vocos.pt",
    "ASR 编码器 160ms": "preprocess/ckpts/fastu2pp_160ms.pt",
    "ASR 编码器 80ms": "preprocess/ckpts/fastu2pp_80ms.pt",
    "音色编码器 WavLM finetune（克隆音色必需）": "preprocess/ckpts/wavlm_large_finetune.pth",
    "WavLM 配置（约10KB）": "preprocess/ckpts/wavlm_large_cfg.pt",
}
WAVLM_FINETUNE_URL = "https://drive.google.com/file/d/1-aE1NfzpRCLxA4GUxX9ITI3F9LlbtEGP/view"


# ---------------------------------------------------------------------------
# 硬件/权重状态报告（控制台用）
# ---------------------------------------------------------------------------
def detect_and_recommend() -> str:
    lines = ["## 🖥️ 硬件与权重状态"]

    cpu_n = os.cpu_count() or "?"
    ram = _get_ram_gb()
    lines.append(f"- CPU 核心数：**{cpu_n}**")
    if ram:
        lines.append(f"- 内存：**{ram:.1f} GB**")

    if torch.cuda.is_available():
        prop = torch.cuda.get_device_properties(0)
        vram = prop.total_memory / (1 << 30)
        lines.append(f"- GPU：**{prop.name}**（显存 {vram:.1f} GB）")
        device_tip = "将使用 CUDA 加速"
    else:
        lines.append("- GPU：**未检测到可用 CUDA**")
        device_tip = "将使用 CPU 运行（模型仅 18M 参数，单核 RTF≈0.63，可用但延迟偏高）"
    lines.append(f"- 运行设备：**{STATE['device']}**（{device_tip}）")

    lines.append("")
    lines.append("### 权重文件")
    missing = []
    for name, rel in WEIGHT_FILES.items():
        ok = os.path.exists(os.path.join(ROOT, rel))
        lines.append(f"- {'✅' if ok else '❌'} {name}")
        if not ok:
            missing.append((name, rel))

    lines.append("")
    lines.append("### 建议")
    has_40 = os.path.exists(os.path.join(ROOT, VC_MODEL_FILES["40ms"]))
    has_120 = os.path.exists(os.path.join(ROOT, VC_MODEL_FILES["120ms"]))
    has_spk = os.path.exists(os.path.join(ROOT, WEIGHT_FILES["音色编码器 WavLM finetune（克隆音色必需）"]))
    if has_40 and STATE["model"] == "40ms":
        lines.append("- 当前使用 **40ms 低延迟模型**（实时变声推荐，首包延迟约 150~250ms）。")
    elif has_40:
        lines.append("- 已有 40ms 模型，可在「⚙️ 设置」中切换以显著降低实时延迟。")
    elif has_120:
        lines.append("- 已有 120ms 模型（实时延迟较高，约 500ms+）；"
                     "如需低延迟请运行 `python initialization.py --task train_40ms` 下载 40ms 模型。")
    if STATE["device"] == "cpu":
        lines.append("- 无 GPU：CPU 运行延迟会明显偏高，建议有条件时使用独显。")
    if not has_spk:
        lines.append(f"- ⚠️ 缺少音色编码器，无法克隆音色。请手动从 [Google Drive]({WAVLM_FINETUNE_URL}) "
                     "下载 `wavlm_large_finetune.pth`，放到 `preprocess/ckpts/` 下；"
                     "然后运行 `python initialization.py --task preprocess` 自动补齐 wavlm_large_cfg.pt。")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 音频格式自动转换（任意格式 → 16k 单声道 wav）
# ---------------------------------------------------------------------------
def ensure_wav16k(path: str, tag: str = "conv") -> str:
    """soundfile 先读，读不了的格式用 ffmpeg 解码。输出 16k 单声道 wav。
    重采样用 torchaudio：librosa 依赖的 soxr 未签名 DLL 会被 Smart App Control 拦截。"""
    import soundfile as sf
    import torchaudio

    wav, sr = None, None
    try:
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        wav = data.mean(axis=1)
    except Exception:
        pass
    if wav is None:
        import shutil
        import subprocess
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError("无法解码该音频格式：soundfile 读取失败且未找到 ffmpeg。")
        tmp = os.path.join(TEMP_DIR, f"dec_{uuid.uuid4().hex[:8]}.wav")
        subprocess.run(
            [ffmpeg, "-y", "-i", path, "-ac", "1", "-ar", "16000", tmp],
            check=True, capture_output=True,
        )
        wav, sr = sf.read(tmp, dtype="float32")
        os.remove(tmp)
    wav = np.asarray(wav, dtype=np.float32)
    if sr != 16000:
        wav = torchaudio.functional.resample(
            torch.from_numpy(wav), orig_freq=sr, new_freq=16000).numpy()
    out = os.path.join(TEMP_DIR, f"{tag}_{uuid.uuid4().hex[:8]}.wav")
    sf.write(out, wav, 16000)
    return out


# ---------------------------------------------------------------------------
# 模型懒加载
# ---------------------------------------------------------------------------
def get_spk_model():
    with LOCK:
        if STATE["spk_model"] is None:
            from runtime.src.speaker import init_speaker_model
            ckpt = os.path.join(ROOT, "preprocess/ckpts/wavlm_large_finetune.pth")
            cfg = os.path.join(ROOT, "preprocess/ckpts/wavlm_large_cfg.pt")
            if not os.path.exists(ckpt) or not os.path.exists(cfg):
                raise RuntimeError(
                    "缺少音色编码器权重：请从 Google Drive 下载 wavlm_large_finetune.pth 放到 "
                    "preprocess/ckpts/，再运行 python initialization.py --task preprocess 生成配置。"
                )
            print("[App] 加载音色编码器（首次较慢）...")
            STATE["spk_model"] = init_speaker_model(ckpt, device=STATE["spk_device"], wavlm_config=cfg)
        return STATE["spk_model"]


def get_runner(model=None) -> VCRunner:
    with LOCK:
        model = model or STATE['model']
        if STATE['runner'] is None or STATE['runner'].model_name != model:
            if STATE['spk_emb'] is None:
                raise ValueError('请先选择音色')
            STATE['runner'] = None
            STATE['runner'] = VCRunner(device=STATE['device'], model=model, spk_emb=STATE['spk_emb'])
        return STATE['runner']


@torch.no_grad()
def _apply_speaker(runner: VCRunner, emb: torch.Tensor):
    emb = emb.to(STATE["device"]).float()
    if emb.dim() == 1:
        emb = emb.unsqueeze(0)
    runner.vc_spk_emb = emb
    runner.vc_gtm_kv = runner.vc.gtm(emb)


def switch_model(model_name: str) -> str:
    """切换 120ms / 40ms（若权重存在），并重建 runner。"""
    rt = STATE.get("rt")
    if rt is not None and rt.is_alive():
        return "⚠️ 实时变声正在运行，请先停止后再切换模型。"
    rel = VC_MODEL_FILES[model_name]
    if not os.path.exists(os.path.join(ROOT, rel)):
        return f"❌ 本地没有 {model_name} 模型权重，请先运行 initialization.py 下载。"
    with LOCK:
        STATE["model"] = model_name
        STATE["runner"] = None  # 下次使用时重建
    return f"✅ 已切换到 {model_name} 模型，将在下次使用时加载。"


# ---------------------------------------------------------------------------
# 业务：克隆音色
# ---------------------------------------------------------------------------
def reference_segments(wav, blend):
    # Energy activity estimate, not a speech classifier. Keep interior pauses.
    if len(wav) < 48000 or not np.isfinite(wav).all():
        raise ValueError('请提供至少 3 秒有效录音')
    rms = np.sqrt(np.mean(wav[:len(wav)//320*320].reshape(-1,320)**2, axis=1))
    active = rms > max(0.001, np.percentile(rms, 95) * 0.045)
    seconds = active.sum() * 0.02
    if seconds < 2:
        raise ValueError('有效声音不足 2 秒，请靠近麦克风或更换录音')
    idx = np.flatnonzero(active)
    lo, hi = max(0, idx[0]-8), min(len(active), idx[-1]+9)
    clip = np.mean(np.abs(wav) >= 0.9999)
    note = f'有效声音约 {seconds:.1f}s，满幅 {clip:.2%}'
    if clip > 0.001:
        note += '，疑似削波，建议降低录音增益'
    elif seconds < 8:
        note += '，建议补充干净人声'
    # Cap each WavLM call even for recordings several minutes long.
    width = 300 if blend and hi-lo >= 500 else 750
    count = max(1, int(np.ceil((hi-lo)/width)))
    candidates = []
    edges = np.linspace(lo, hi, count+1, dtype=int)
    for a, b in zip(edges, edges[1:]):
        part = wav[320*a:320*b]
        score = active[a:b].mean() / (1 + 100*np.mean(np.abs(part)>=0.9999))
        if active[a:b].sum() >= 50:
            candidates.append((float(score), part))
    if not candidates:
        raise ValueError('录音过于稀疏，请选择一段连续人声')
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[:4 if blend else 1], note


def fuse_embeddings(embeddings, weights):
    if len(embeddings) == 1:
        return embeddings[0]
    x = torch.cat(embeddings).float()
    unit = torch.nn.functional.normalize(x,dim=1)
    similarity = unit @ unit.T
    centre = similarity.mean(1).argmax()
    w = torch.tensor(weights) * similarity[centre].clamp_min(0).square()
    w[similarity[centre] < 0.5] = 0
    w = w / w.sum().clamp_min(1e-8)
    fused = (x * w[:,None]).sum(0,keepdim=True)
    return torch.nn.functional.normalize(fused,dim=1) * (x.norm(dim=1)*w).sum()


@exclusive((BUSY_MSG, None))
def clone_voice(ref_audio: str, voice_name: str = "", blend=False):
    """返回 (状态消息, 音色id或None)。纯后端，不依赖 gradio。"""
    if not ref_audio:
        return "❌ 请先上传音频或录音。", None
    try:
        wav_path = ensure_wav16k(ref_audio, tag="ref")
        import soundfile as sf
        try:
            wav, _ = sf.read(wav_path, dtype='float32')
        finally:
            os.remove(wav_path)
        segments, note = reference_segments(wav, blend)
        from runtime.src.speaker import extract_embedding
        model = get_spk_model()
        t0 = time.time()
        vectors = [extract_embedding(model, part, device=STATE['spk_device']).cpu()
                   for _, part in segments]
        emb = fuse_embeddings(vectors, [score for score, _ in segments])
        if not torch.isfinite(emb).all() or emb.norm() == 0:
            raise ValueError('提取结果异常，请更换录音')
        name = (voice_name or "").strip() or os.path.splitext(os.path.basename(ref_audio))[0]
        vid = save_voice_to_lib(name, emb)
        with LOCK:
            STATE["spk_emb"] = emb
            STATE["spk_name"] = name
            STATE["spk_id"] = vid
            if STATE["runner"] is not None:
                _apply_speaker(STATE["runner"], emb.to(STATE["device"]))
        return (f"✅ 音色「{name}」提取成功（耗时 {time.time() - t0:.1f}s，{note}，取样 {len(segments)} 段），"
                "已存入音色库，可随时复用。"), vid
    except Exception as e:
        return f"❌ 提取失败：{e}", None


# ---------------------------------------------------------------------------
# 音色库：历史克隆音色持久化（voice_library/<id>.npy + index.json）
# ---------------------------------------------------------------------------
VOICE_LIB_DIR = os.path.join(ROOT, "voice_library")
VOICE_INDEX_PATH = os.path.join(VOICE_LIB_DIR, "index.json")


def _load_voice_index() -> list:
    try:
        import json
        with open(VOICE_INDEX_PATH, "r", encoding="utf-8") as f:
            return json.load(f).get("voices", [])
    except Exception:
        return []


def _save_voice_index(voices: list):
    import json
    os.makedirs(VOICE_LIB_DIR, exist_ok=True)
    with open(VOICE_INDEX_PATH, "w", encoding="utf-8") as f:
        json.dump({"voices": voices}, f, ensure_ascii=False, indent=2)


def save_voice_to_lib(name: str, emb: torch.Tensor) -> str:
    """保存音色嵌入到音色库，返回 id。"""
    vid = uuid.uuid4().hex[:8]
    with LOCK:
        os.makedirs(VOICE_LIB_DIR, exist_ok=True)
        np.save(os.path.join(VOICE_LIB_DIR, f"{vid}.npy"),
                emb.squeeze(0).numpy().astype(np.float32))
        voices = _load_voice_index()
        voices.append({"id": vid, "name": name,
                       "created": time.strftime("%Y-%m-%d %H:%M")})
        _save_voice_index(voices)
    return vid


def history_choices() -> list:
    return [(f"{v['name']}（{v['created']}）", v["id"])
            for v in reversed(_load_voice_index())]


def refresh_history():
    import gradio as gr
    return gr.Dropdown(choices=history_choices(), value=None)


@exclusive(BUSY_MSG)
def use_voice(voice_id: str):
    if not voice_id:
        return "❌ 请先在下拉框选择一个历史音色。"
    voices = _load_voice_index()
    v = next((x for x in voices if x["id"] == voice_id), None)
    if v is None:
        return "❌ 该音色不存在（可能已被删除）。"
    try:
        emb = torch.from_numpy(np.load(os.path.join(VOICE_LIB_DIR, f"{voice_id}.npy")))
        if emb.dim() == 1:
            emb = emb.unsqueeze(0)
        with LOCK:
            STATE["spk_emb"] = emb
            STATE["spk_name"] = v["name"]
            STATE["spk_id"] = voice_id
            if STATE["runner"] is not None:
                _apply_speaker(STATE["runner"], emb.to(STATE["device"]))
        return f"✅ 已切换到音色「{v['name']}」，可直接进行文件转换或实时变声。"
    except Exception as e:
        return f"❌ 加载音色失败：{e}"


def delete_voice(voice_id: str):
    """返回 (状态消息, 被删id或None)。纯后端，不依赖 gradio。"""
    if not voice_id:
        return "❌ 请先在下拉框选择要删除的音色。", None
    with LOCK:
        voices = _load_voice_index()
        v = next((x for x in voices if x["id"] == voice_id), None)
        if v is None:
            return "❌ 该音色不存在。", None
        try:
            os.remove(os.path.join(VOICE_LIB_DIR, f"{voice_id}.npy"))
        except FileNotFoundError:
            pass
        _save_voice_index([x for x in voices if x["id"] != voice_id])
        note = ""
        if STATE.get("spk_id") == voice_id:
            STATE["spk_id"] = None
            note = "（当前正在使用的音色不受影响，但已从库中删除，下次需重新克隆）"
    return f"🗑 已删除音色「{v['name']}」{note}。", voice_id


# ---------------------------------------------------------------------------
# 业务：文件转换
# ---------------------------------------------------------------------------
FILE_DEFAULT = '40ms' if (os.path.isfile(MODEL_PATHS['40ms']['ckpt']) and not os.path.isfile(MODEL_PATHS['120ms']['ckpt'])) else '120ms'


@exclusive((None, BUSY_MSG))
def convert_file(src_audio: str, file_model=FILE_DEFAULT, file_steps='2'):
    if not src_audio:
        return None, "❌ 请先上传待转换的音频。"
    if STATE["spk_emb"] is None:
        return None, "❌ 请先在「① 克隆音色」中提供参考音频。"
    rt = STATE.get("rt")
    if rt is not None and rt.is_alive():
        return None, "⚠️ 实时变声正在运行，请先停止后再进行文件转换（两者共用流式缓存）。"
    try:
        wav_path = ensure_wav16k(src_audio, tag="src")
        try:
            runner = get_runner(file_model)
            out_path = os.path.join(TEMP_DIR, f'vc_{uuid.uuid4().hex[:8]}.wav')
            runner.process_file(wav_path, out_path, steps=int(file_steps))
        finally:
            os.remove(wav_path)
        return out_path, f'✅ 转换完成（离线 {file_model} / {file_steps} 步）。'
    except Exception as e:
        return None, f"❌ 转换失败：{e}"


# ---------------------------------------------------------------------------
# 业务：实时变声
# ---------------------------------------------------------------------------
def get_device_choices():
    import gradio as gr
    import sounddevice as sd
    devs = sd.query_devices()
    d_in, d_out = sd.default.device

    def fmt(i, d):
        return f"{d['name']}  (#{i})"

    inputs = [(fmt(i, d), str(i)) for i, d in enumerate(devs) if d["max_input_channels"] > 0]
    outputs = [(fmt(i, d), str(i)) for i, d in enumerate(devs) if d["max_output_channels"] > 0]
    in_default = str(d_in) if 0 <= d_in < len(devs) else None
    out_default = str(d_out) if 0 <= d_out < len(devs) else None
    return (gr.Dropdown(choices=inputs, value=in_default),
            gr.Dropdown(choices=outputs, value=out_default),
            f"已自动识别 {len(inputs)} 个输入设备 / {len(outputs)} 个输出设备，默认跟随系统设置。")


class RealtimeStreamer(threading.Thread):
    def __init__(self, runner: VCRunner, in_dev: int | None, out_dev: int | None):
        super().__init__(daemon=True)
        self.runner = runner
        self.in_dev = in_dev
        self.out_dev = out_dev
        self.stop_event = threading.Event()
        self.error: str | None = None
        # 延迟统计
        self.blocks = 0
        self.overruns = 0
        self.reduced = False
        self.timings = deque(maxlen=250)
        self.drops = self.starved = self.xruns = 0

    def stats_line(self) -> str:
        if self.blocks == 0:
            return "启动中…"
        times = self.timings.copy()
        p95 = np.percentile(list(times),95) if times else 0
        return (f'运行中 | {self.runner.model_name} | P95 {p95:.0f}ms / 预算 {self.runner.CHUNK/16:.0f}ms'
                f' | 超时 {self.overruns}/{self.blocks} | 丢块 {self.drops} | 欠载 {self.starved} | 设备异常 {self.xruns}'
                + (' | 负载高，已切至单步' if self.reduced else ''))

    def run(self):
        runner = self.runner
        block_ms = runner.CHUNK / 16.0
        # Single producer/consumer deques: bound latency, drop stale audio on overload.
        io_size = 640  # 40 ms device periods; ASR still advances at 80/160 ms.
        periods = runner.CHUNK // io_size
        inputs, outputs = deque(maxlen=4*periods), deque(maxlen=4*periods)
        # Allow two ticks for compute; 120ms produces irregular 1/2-chunk bursts.
        play_at = 2 * periods + 4
        seq = 0
        ready = threading.Event()
        playing = False

        def callback(indata, outdata, frames, time_info, status):
            nonlocal playing, seq
            outdata.fill(0)
            if status:
                self.xruns += 1
            if frames != io_size:
                self.error = '设备返回了非预期音频块长度'
                self.stop_event.set()
                return
            if len(inputs) == inputs.maxlen:
                self.drops += 1
            inputs.append((seq, indata[:,0].copy()))
            seq += 1
            ready.set()
            if seq >= play_at and outputs:
                playing = True
                outdata[:,0] = outputs.popleft()
            elif playing:
                self.starved += 1

        try:
            import sounddevice as sd
            runner.ode_steps = STATE.get("rt_steps", 1)
            runner._init_cache()
            warm = np.zeros(runner.CHUNK, dtype=np.float32)
            for _ in range(8):
                runner.process_chunk(warm)
            runner._init_cache()
            with sd.Stream(
                samplerate=16000, blocksize=io_size,
                device=(self.in_dev, self.out_dev),
                channels=1, callback=callback, dtype="float32",
                latency="low",
            ) as sd_stream:
                pending = np.empty(0, dtype=np.float32)
                incoming = []
                expected = 0
                # First ASR window requires 45 ms of extra context. Start at
                # the nearest device tick, not at the next full model block.
                initial = periods + 2
                needed = initial
                slow = 0
                while not self.stop_event.is_set():
                    if not inputs:
                        ready.wait(0.05)
                        ready.clear()
                        if not sd_stream.active:
                            raise RuntimeError('音频设备已断开')
                        continue
                    index, samples = inputs.popleft()
                    if index != expected:
                        runner._init_cache()
                        incoming.clear()
                        pending = np.empty(0, dtype=np.float32)
                        needed = initial
                    expected = index + 1
                    incoming.append(samples)
                    if len(incoming) < needed:
                        continue
                    t0 = time.perf_counter()
                    audio = runner.process_chunk(np.concatenate(incoming))
                    needed = periods
                    incoming.clear()
                    if audio is not None:
                        pending = np.concatenate((pending, audio))
                        while len(pending) >= io_size:
                            if len(outputs) == outputs.maxlen:
                                self.drops += 1
                            outputs.append(pending[:io_size])
                            pending = pending[io_size:]
                    ms = (time.perf_counter()-t0)*1000
                    self.blocks += 1
                    self.timings.append(ms)
                    self.overruns += int(ms > block_ms)
                    slow = slow + 1 if ms >= block_ms * 0.9 else 0
                    if runner.ode_steps > 1 and slow >= 3:
                        runner.ode_steps = 1
                        self.reduced = True
        except Exception as e:
            self.error = str(e)
        finally:
            runner.ode_steps = 2
            PIPELINE_LOCK.release()


@exclusive(BUSY_MSG)
def benchmark_realtime():
    """Local compute test; no microphone access or permanent settings changes."""
    lines, passing = [], []
    sample = np.random.default_rng(42).normal(0, 0.02, 2560).astype('float32')
    with LOCK:
        STATE['runner'] = None
    emb = STATE['spk_emb']
    if emb is None:
        emb = torch.ones(1, 256)
    for device in (['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu']):
        for model in ('40ms', '120ms'):
            try:
                runner = VCRunner(device=device, model=model, spk_emb=emb)
                runner.ode_steps = 1
                samples = sample[:runner.CHUNK]
                times = []
                for i in range(46):
                    t0 = time.perf_counter()
                    runner.process_chunk(samples)
                    if i >= 6:
                        times.append((time.perf_counter() - t0) * 1000)
                budget = runner.CHUNK / 16
                p95 = np.percentile(times, 95)
                lines.append(f'{device} {model}：P95 {p95:.1f} / {budget:.0f} ms，超时 {sum(t>budget for t in times)}/40')
                if p95 <= budget * 0.8 and max(times) < budget:
                    passing.append((runner.CHUNK, p95, device, model))
            except Exception as exc:
                lines.append(f'{device} {model}：{exc}')
            finally:
                runner = None
    if passing:
        _, _, device, model = min(passing)
        lines.append(f'实测建议：{device} / {model} / 1 步（仅测计算，不含设备延迟）')
    else:
        lines.append('未测到有足够余量的配置，请降低系统负载后重试。')
    return '\n'.join(lines)


def start_realtime(in_dev, out_dev):
    if not PIPELINE_LOCK.acquire(False):
        return BUSY_MSG
    try:
        msg = _start_locked(in_dev, out_dev)
    except Exception:
        PIPELINE_LOCK.release()
        raise
    if not msg.startswith('✅'):
        PIPELINE_LOCK.release()
    return msg


def _start_locked(in_dev, out_dev):
    if STATE["spk_emb"] is None:
        return "❌ 请先在「① 克隆音色」中提供参考音频。"
    if STATE["rt"] is not None and STATE["rt"].is_alive():
        return "⚠️ 实时变声已在运行中。"
    try:
        runner = get_runner()
    except Exception as e:
        return f"❌ 模型加载失败：{e}"

    # 蓝牙设备会额外增加 200ms+ 延迟，提前提示
    tips = []
    try:
        import sounddevice as sd
        for idx in (in_dev, out_dev):
            if idx is not None and str(idx).isdigit():
                name = sd.query_devices()[int(idx)]["name"]
                if any(k in name.lower() for k in ("bluetooth", "蓝牙", "hands-free", "handsfree")):
                    tips.append(f"⚠️ 检测到蓝牙设备「{name}」，蓝牙链路本身有 200ms+ 延迟，建议换有线耳机。")
    except Exception:
        pass

    in_i = int(in_dev) if in_dev is not None and str(in_dev).isdigit() else None
    out_i = int(out_dev) if out_dev is not None and str(out_dev).isdigit() else None
    STATE["rt"] = RealtimeStreamer(runner, in_i, out_i)
    STATE["rt"].start()
    chunk_ms = runner.CHUNK / 16
    return (f"✅ 实时变声启动中（{STATE['model']} 模型，40ms 设备周期，{chunk_ms:.0f}ms 分块，低延迟模式）。"
            + (" ".join(tips) + " " if tips else "")
            + "对着麦克风说话即可在输出设备听到变声后的声音。点击「停止」结束。")


@exclusive(BUSY_MSG)
def apply_settings(model_name: str, steps: str, device: str) -> str:
    """同时应用模型、实时 ODE 步数与运行设备设置。"""
    rt = STATE.get("rt")
    if rt is not None and rt.is_alive():
        return "⚠️ 实时变声正在运行，请先停止后再修改设置。"
    if device == 'cuda' and not torch.cuda.is_available():
        return '❌ 当前版本或设备不支持 CUDA。'
    if model_name not in MODEL_PATHS or str(steps) not in ('1','2') or device not in ('cpu','cuda'):
        return '❌ 参数无效。'
    msg = switch_model(model_name)
    if not msg.startswith('✅'):
        return msg
    with LOCK:
        STATE["rt_steps"] = int(steps) if str(steps).isdigit() else 1
        if device in ("cpu", "cuda") and device != STATE["device"]:
            if device == "cuda" and not torch.cuda.is_available():
                return msg + " ❌ 未检测到可用 CUDA，无法切换到 GPU。"
            STATE["device"] = device
            STATE["spk_device"] = device
            STATE["runner"] = None      # 下次使用时按新设备重建
            STATE["spk_model"] = None
            msg += f" 运行设备已切换为 {device}（模型将重新加载）。"
    warn = ""
    if model_name == "40ms" and STATE["rt_steps"] >= 2 and STATE["device"] == "cpu":
        warn = " ⚠️ CPU + 40ms 模型 + 2 步的处理耗时接近实时预算，实时变声可能出现卡顿。"
    return msg + f" 实时 ODE 步数 = {STATE['rt_steps']}。" + warn


@exclusive((BUSY_MSG, None))
def apply_recommendation():
    """一键应用硬件推荐配置。返回 (状态消息, 推荐dict或None)。纯后端。"""
    rt = STATE.get("rt")
    if rt is not None and rt.is_alive():
        return "⚠️ 实时变声正在运行，请先停止后再应用推荐配置。", None
    rec = recommend_config()
    with LOCK:
        STATE["model"] = rec["model"]
        STATE["device"] = rec["device"]
        STATE["spk_device"] = rec["spk_device"]
        STATE["rt_steps"] = rec["steps"]
        STATE["runner"] = None
        STATE["spk_model"] = None
    msg = (f"✅ 已应用推荐配置：{rec['model']} 模型 / 管线 {rec['device']} / "
           f"克隆 {rec['spk_device']} / 实时 {rec['steps']} 步。{rec['reason']}")
    return msg, rec


# ---------------------------------------------------------------------------
# Web 层包装：把纯后端返回值适配成 gradio 组件更新
# ---------------------------------------------------------------------------
def clone_voice_ui(ref_audio, voice_name="", blend=False):
    import gradio as gr
    msg, _vid = clone_voice(ref_audio, voice_name, blend)
    return msg, refresh_history()


def delete_voice_ui(voice_id):
    msg, _vid = delete_voice(voice_id)
    return msg, refresh_history()


def apply_recommendation_ui():
    import gradio as gr
    msg, rec = apply_recommendation()
    if rec is None:
        return msg, gr.Dropdown(), gr.Dropdown(), gr.Dropdown()
    return (msg,
            gr.Dropdown(choices=["120ms", "40ms"], value=rec["model"]),
            gr.Dropdown(choices=["1", "2"], value=str(rec["steps"])),
            gr.Dropdown(choices=["cpu", "cuda"], value=rec["device"]))


def rt_status_poll() -> str:
    """定时刷新运行状态与延迟统计。"""
    rt = STATE.get("rt")
    if rt is not None and rt.error:
        return f"实时变声异常：{rt.error}"
    if rt is None or not rt.is_alive():
        return "已停止。"
    return rt.stats_line()


def stop_realtime():
    rt = STATE.get("rt")
    if rt is None or not rt.is_alive():
        return "⚠️ 当前没有正在运行的实时变声。"
    rt.stop_event.set()
    rt.join(timeout=10)
    if rt.is_alive():
        return "正在停止，请稍候。"
    err = rt.error
    stats = rt.stats_line() if rt.blocks else ""
    STATE["rt"] = None
    if err:
        return f"⏹ 已停止（运行中出现错误：{err}）"
    return f"⏹ 已停止。{stats}"


# ---------------------------------------------------------------------------
# 界面（gradio 惰性导入：原生 Tkinter 版 app_native.py 复用后端时不需要 gradio）
# ---------------------------------------------------------------------------
def build_ui():
    import gradio as gr
    with gr.Blocks(title="Hillsmodel") as demo:
        with gr.Tab("① 克隆音色"):
            gr.Markdown(
                "上传任意格式的音频（mp3/wav/flac/m4a…会自动转成 wav），或直接录音。\n\n"
                "⚠️ **音质关键**：参考音频必须是 **10 秒以上、无背景音乐、无混响的干净人声**。"
                "带伴奏的歌曲会污染音色特征，导致转换结果失真。"
            )
            ref_audio = gr.Audio(label="参考音频", sources=["upload", "microphone"],
                                 type="filepath", format="wav")
            name_tb = gr.Textbox(label="音色名称（可选，默认用文件名）", placeholder="例如：主播音色A")
            blend = gr.Checkbox(label="多片段融合（同一人，建议 10 秒以上）", value=False)
            btn_clone = gr.Button("提取音色", variant="primary")
            clone_status = gr.Textbox(label="状态", interactive=False)
            gr.Markdown("---\n**音色库**：克隆过的音色自动保存，可随时复用或删除。")
            history_dd = gr.Dropdown(label="历史音色", choices=history_choices(), interactive=True)
            with gr.Row():
                btn_use_voice = gr.Button("✅ 使用此音色")
                btn_del_voice = gr.Button("🗑 删除此音色")
            lib_status = gr.Textbox(label="音色库状态", interactive=False)

        with gr.Tab("② 文件转换"):
            gr.Markdown("上传任意格式音频，用已克隆的音色进行转换。")
            src_audio = gr.Audio(label="待转换音频", sources=["upload", "microphone"],
                                 type="filepath", format="wav")
            with gr.Row():
                file_model = gr.Dropdown(['120ms','40ms'], value=FILE_DEFAULT, label='离线模型')
                file_steps = gr.Dropdown(['1','2','3','4'], value='2', label='离线推理步数')
            btn_conv = gr.Button("开始转换", variant="primary")
            out_audio = gr.Audio(label="转换结果", type="filepath")
            conv_status = gr.Textbox(label="状态", interactive=False)

        with gr.Tab("③ 实时变声"):
            gr.Markdown(
                "**设备自动识别**：默认跟随 Windows 右下角声音设置。\n\n"
                "💡 想让其它软件（如腾讯会议/游戏）用上变声后的声音：安装 [VB-CABLE](https://vb-audio.com/Cable/)，"
                "输出设备选 **CABLE Input**，再把对方软件的麦克风设为 **CABLE Output**。\n\n"
                "ℹ️ 音质说明：模型输出为 16kHz；**40ms 模型 = 低延迟优先**（音质一般），"
                "**120ms 模型 = 音质优先**（延迟约 500ms）。在「⚙️ 设置」中切换。"
            )
            with gr.Row():
                in_dd = gr.Dropdown(label="输入设备（麦克风）", interactive=True)
                out_dd = gr.Dropdown(label="输出设备（耳机/音箱 或 CABLE Input）", interactive=True)
            with gr.Row():
                btn_refresh = gr.Button("🔄 重新识别设备")
                btn_start = gr.Button("▶ 启动实时变声", variant="primary")
                btn_stop = gr.Button("⏹ 停止")
            rt_status = gr.Textbox(label="状态", interactive=False)

        with gr.Tab("⚙️ 设置"):
            hw = detect_hardware()
            rec = recommend_config(hw)
            gpu_txt = f"{hw['gpu']}（{hw['vram']:.1f}GB 显存）" if hw["cuda"] else "无可用 CUDA GPU"
            ram_txt = f"{hw['ram']:.1f}GB 内存" if hw["ram"] else "内存未知"
            gr.Markdown(
                f"💡 **本机硬件**：{hw['cpu']} 核 CPU / {ram_txt} / {gpu_txt}\n\n"
                f"**推荐配置**：{rec['model']} 模型 · 管线 {rec['device']} · 克隆 {rec['spk_device']}"
                f" · 实时 {rec['steps']} 步 —— {rec['reason']}"
            )
            btn_rec = gr.Button("⚡ 一键应用推荐配置")
            btn_bench = gr.Button('本机实时测速（单步，不开麦）')
            bench_result = gr.Textbox(label='测速建议（不更改设置）', interactive=False)
            btn_bench.click(benchmark_realtime, outputs=bench_result)
            gr.Markdown(
                "也可手动调整：120ms 质量优先 / 40ms 低延迟（需已下载对应权重）。\n\n"
                "实时 ODE 步数：1 步延迟最低；2 步音质更好但耗时翻倍。"
            )
            model_dd = gr.Dropdown(label="实时模型", choices=["120ms", "40ms"], value=STATE["model"])
            steps_dd = gr.Dropdown(label="实时 ODE 步数", choices=["1", "2"],
                                   value=str(STATE["rt_steps"]))
            device_dd = gr.Dropdown(label="运行设备", choices=["cpu", "cuda"], value=STATE["device"])
            btn_switch = gr.Button("应用")
            switch_status = gr.Textbox(label="状态", interactive=False)

        # 事件绑定
        demo.load(get_device_choices, outputs=[in_dd, out_dd, rt_status])
        btn_refresh.click(get_device_choices, outputs=[in_dd, out_dd, rt_status])
        btn_clone.click(clone_voice_ui, inputs=[ref_audio, name_tb, blend],
                        outputs=[clone_status, history_dd])
        btn_use_voice.click(use_voice, inputs=history_dd, outputs=lib_status)
        btn_del_voice.click(delete_voice_ui, inputs=history_dd, outputs=[lib_status, history_dd])
        btn_conv.click(convert_file, inputs=[src_audio, file_model, file_steps], outputs=[out_audio, conv_status])
        btn_start.click(start_realtime, inputs=[in_dd, out_dd], outputs=rt_status)
        btn_stop.click(stop_realtime, outputs=rt_status)
        btn_switch.click(apply_settings, inputs=[model_dd, steps_dd, device_dd],
                         outputs=switch_status)
        btn_rec.click(apply_recommendation_ui,
                      outputs=[switch_status, model_dd, steps_dd, device_dd])
        # 运行期间每 2s 刷新延迟统计
        timer = gr.Timer(2)
        timer.tick(rt_status_poll, outputs=rt_status)
    return demo


def _pick_port(start=7860, tries=10):
    """端口被占用时自动顺延，避免多开/残留进程导致启动即退。"""
    import socket
    for p in range(start, start + tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    return start


if __name__ == "__main__":
    # 硬件/权重状态只打印到控制台，不占用前端页面
    print(detect_and_recommend())
    print(f"[App] 硬件推荐配置：{_REC['model']} / 管线 {_REC['device']} / "
          f"克隆 {_REC['spk_device']} / {_REC['steps']} 步 —— {_REC['reason']}")
    demo = build_ui()
    # 同一时刻只处理一个请求，避免多个文件转换并发踩同一个 runner 的缓存
    demo.queue(default_concurrency_limit=1)
    port = _pick_port()
    if port != 7860:
        print(f"[App] 7860 端口被占用，改用 {port}")
    demo.launch(
        server_name="127.0.0.1",
        server_port=port,
        inbrowser=True,
        favicon_path=os.path.join(ROOT, "assets", "hillsmodel.png"),
    )
