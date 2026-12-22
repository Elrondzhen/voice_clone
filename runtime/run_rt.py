#!/usr/bin/env python3
# Modified for Hillsmodel 1.2; see NOTICE and docs/changelog.md.
"""
MeanVC Real-Time Streaming Voice Conversion — terminal inference.

Streaming pipeline:
  Microphone → ASR (FastU2++ JIT) → BN features → DiT (GTM+TVT) → Vocos → Speaker

Supports two model configurations:
  --model 120ms  (chunk_size=12, block_size=4)  → 120ms+40ms
  --model 40ms   (chunk_size=4,  block_size=4)  → 40ms+40ms

Usage:
  # File mode
  python run_rt.py --mode file --input in.wav --output out.wav --model 120ms [--device cuda]

  # Realtime mode
  python run_rt.py --mode realtime --model 40ms [--device cuda]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio.compliance.kaldi as kaldi

# 冻结模式下 __file__ 可能不可靠，直接用 _MEIPASS 定位 runtime/
_HERE = (Path(sys._MEIPASS) / "runtime") if getattr(sys, "frozen", False) \
    else Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE / "src"))
# 父目录也要入 path：`src` 包位于 runtime/src，需要 runtime/ 在 sys.path 上
# （源码模式由 app.py 提供；PyInstaller 冻结模式靠这一行）
sys.path.insert(0, str(_HERE))

from src.dit import DiT
from src.speaker import init_speaker_model, extract_embedding

# ---------------------------------------------------------------------------
# Model paths — relative to meanvc2 root
# ---------------------------------------------------------------------------
_ROOT = (os.path.dirname(sys.executable) if getattr(sys, "frozen", False)
         else os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# 模型配置 json：冻结模式从包内 _MEIPASS 取（add-data 收集），源码模式从项目 src/config 取
_CONFIG_ROOT = (os.path.join(sys._MEIPASS, "src", "config") if getattr(sys, "frozen", False)
                else os.path.join(_ROOT, "src", "config"))
VOCODER_PATH = os.path.join(_ROOT, "ckpts/vocos/vocos.pt")
SPEAKER_MODEL_PATH = os.path.join(_ROOT, "preprocess/ckpts/wavlm_large_finetune.pth")
WAVLM_CONFIG_PATH = os.path.join(_ROOT, "preprocess/ckpts/wavlm_large_cfg.pt")

# Per-model paths + ASR parameters
#   80ms ASR (40+40 VC):  fastu2pp_80ms.pt,  BN_WINDOW=11, BN_STRIDE=8
#   160ms ASR (120+40 VC): fastu2pp_160ms.pt, BN_WINDOW=19, BN_STRIDE=16
MODEL_PATHS = {
    "120ms": {
        "ckpt": os.path.join(_ROOT, "ckpts/pretrained_models/meanvc2_120ms_40ms.safetensors"),
        "config": os.path.join(_CONFIG_ROOT, "config_120ms_40ms.json"),
        "asr_ckpt": os.path.join(_ROOT, "preprocess/ckpts/fastu2pp_160ms.pt"),
        "bn_window": 19,
        "bn_stride": 16,
        "required_cache_size": 8,
        "asr_offset_init": 8,
        "asr_offset_step": 4,
    },
    "40ms": {
        "ckpt": os.path.join(_ROOT, "ckpts/pretrained_models/meanvc2_40ms_40ms.safetensors"),
        "config": os.path.join(_CONFIG_ROOT, "config_40ms_40ms.json"),
        "asr_ckpt": os.path.join(_ROOT, "preprocess/ckpts/fastu2pp_80ms.pt"),
        "bn_window": 11,
        "bn_stride": 8,
        "required_cache_size": 4,
        "asr_offset_init": 4,
        "asr_offset_step": 2,
    },
}

# Hillsmodel: no reference recordings are distributed with the source.


# ---------------------------------------------------------------------------
# VC Runner
# ---------------------------------------------------------------------------

PEAK_LIMIT = 10 ** (-1 / 20)  # -1 dBFS sample peak


class VCRunner:
    """Streaming voice conversion runner."""

    def __init__(self, target_wav: str | None = None, device: str = "cpu", model: str = "120ms",
                 spk_emb: torch.Tensor | None = None):
        self.device = device
        # ASR 在 CPU 上运行，放开线程数以压低每块耗时（原为 1）
        torch.set_num_threads(max(4, (os.cpu_count() or 4) // 2))
        torch.backends.cudnn.enabled = False  # disable cuDNN for GPU Conv2d consistency with training data
      
        paths = MODEL_PATHS[model]
        vc_ckpt = paths["ckpt"]
        vc_config = paths["config"]
        self._asr_ckpt = paths["asr_ckpt"]
        self._bn_window = paths["bn_window"]
        self._bn_stride = paths["bn_stride"]
        self._required_cache_size = paths["required_cache_size"]
        self._asr_offset_init = paths["asr_offset_init"]
        self._asr_offset_step = paths["asr_offset_step"]

        # --- ASR (JIT Fast-U2++) ---
        # 注: 该 JIT 模型在 GPU 上有设备不匹配问题，保持在 CPU 运行，
        # 用多线程加速（见 set_num_threads）
        print("[Init] Loading ASR encoder (JIT)...")
        self.asr = torch.jit.load(self._asr_ckpt)
        self.asr.eval()

        # --- VC ---
        print("[Init] Loading VC model...")
        self.vc = _load_vc_model(vc_config, vc_ckpt, device)

        # --- Vocoder ---
        print("[Init] Loading vocoder...")
        self.vocoder = torch.jit.load(VOCODER_PATH)
        if device == "cuda":
            self.vocoder = self.vocoder.to(device)

        self.model_name = model
        self._schedule = {}
        self.vocoder.eval()
        if spk_emb is not None:
            print("[Init] Using pre-extracted speaker embedding")
            if isinstance(spk_emb, np.ndarray):
                spk_emb = torch.from_numpy(spk_emb)
            self.vc_spk_emb = spk_emb.to(device).float()
            if self.vc_spk_emb.dim() == 1:
                self.vc_spk_emb = self.vc_spk_emb.unsqueeze(0)
        else:
            print(f"[Init] Extracting target speaker embedding from: {target_wav}")
            encoder = init_speaker_model(SPEAKER_MODEL_PATH, device, wavlm_config=WAVLM_CONFIG_PATH)
            self.vc_spk_emb = extract_embedding(encoder, target_wav, device=device)
        print(f"[Init] Speaker embedding shape: {self.vc_spk_emb.shape}")

        # Precompute GTM KV — speaker is fixed for the entire session
        with torch.no_grad():
            self.vc_gtm_kv = self.vc.gtm(self.vc_spk_emb)
      
        # --- Streaming parameters ---
        self.chunk_size = 12 if model == "120ms" else 4
        self.block_size = 4
        # 120ms 模型: 160ms 音频块; 40ms 模型: 80ms 音频块
        # (80ms 块保证 BN 速率与 VC 消耗速率配平: 1 BN/块 = 8 cond 帧 = 2 步 × 4 帧)
        self.CHUNK = 2560 if model == "120ms" else 1280
        self.ode_steps = 2  # 文件转换用 2 步；实时流运行期间切为 1 步

        # --- Vocoder overlap-add ---
        self.vocoder_overlap = 2
        self.upsample_factor = 160
        self.vocoder_wav_overlap = self.upsample_factor  # 160
        self.vocoder_wav_pad = (self.vocoder_overlap - 1) * self.upsample_factor - self.vocoder_wav_overlap
        self.up_linspace = 0.5 - 0.5 * torch.cos(torch.linspace(0, torch.pi, self.vocoder_wav_overlap))
        self.down_linspace = 1 - self.up_linspace

        self._init_cache()

    def _init_cache(self):
        # Keep only the samples that no frame has covered yet, so that the frame
        # grid of the streaming path lands on the same sample offsets as a
        # whole-utterance kaldi.fbank call.  With frame_length=400 / frame_shift=160
        # and a 2560-sample chunk the steady-state remainder is 320 samples.
        # Starting from an empty cache (instead of a constant-valued pad) keeps the
        # very first frame at sample 0, which is where the offline path starts too.
        self.output_gain = 1.0
        self.samples_cache = np.zeros(0, dtype=np.float32)
        self.frame_cache = None
        self.encoder_output_cache = None
        self.asr_offset = self._asr_offset_init
        self.asr_att_cache = torch.zeros(6, 4, self._required_cache_size, 128)
        self.asr_cnn_cache = torch.zeros(6, 1, 256, 8)

        self.vc_kv_cache = None
        self.vc_offset = 0
        self.noise_cache = None

        self.vocoder_cache = None
        self.last_wav = None

        self.bn_buffer = None
        self._min_bn_len = self.chunk_size + self.block_size  # 16 or 8

    # ------------------------------------------------------------------
    # ASR encoding (JIT Fast-U2++, adapted from original WeNet version)
    # ------------------------------------------------------------------

    def _encode_chunk(self, samples: np.ndarray, *, raw=False) -> torch.Tensor | None:
        with torch.no_grad():
            padded = (np.concatenate((self.samples_cache, samples))
                      if self.samples_cache.size else samples)

            # The tail of a chunk can be shorter than one frame; hold it back
            # until enough samples have arrived.
            if len(padded) < 400:
                self.samples_cache = padded
                return None

            # Extract fbanks (same parameters as preprocess/extract_bn_160ms.py)
            wav_scaled = padded * (1 << 15)
            wav_t = torch.from_numpy(wav_scaled).unsqueeze(0)
            fbanks = kaldi.fbank(wav_t, frame_length=25, frame_shift=10,
                                 snip_edges=True, num_mel_bins=80,
                                 energy_floor=0.0, dither=0.0,
                                 sample_frequency=16000)

            # Carry over only the samples beyond the last frame that was emitted.
            # frame k starts at sample 160*k, so everything from 160*n_frames on
            # is still unseen and belongs to the next call.
            self.samples_cache = padded[160 * fbanks.shape[0]:]

            # Carry over the frames the sliding window could not consume yet.
            # (Re-deriving them from the sample overlap, as the previous version
            # did, fed the same absolute frame to the ASR encoder twice.)
            if self.frame_cache is not None:
                fbanks = torch.cat([self.frame_cache, fbanks], dim=0)

            # Reset ASR offset periodically — preserve cache-relative position
            if self.asr_offset >= 4000:
                cache_t = self.asr_att_cache.size(2) if self.asr_att_cache.dim() > 0 else 0
                self.asr_offset = max(cache_t, self.asr_offset - 4000)

            # JIT ASR: sliding window of fbank frames → BN frames per call
            bns = []
            i = 0
            while i + self._bn_window <= fbanks.shape[0]:
                fb = fbanks[i:i+self._bn_window].unsqueeze(0)
                out, self.asr_att_cache, self.asr_cnn_cache = self.asr(
                    fb,
                    torch.tensor(self.asr_offset, dtype=torch.int64),
                    torch.tensor(self._required_cache_size, dtype=torch.int64),
                    self.asr_att_cache, self.asr_cnn_cache,
                )
                bns.append(out.squeeze(0).detach())
                self.asr_offset += self._asr_offset_step
                i += self._bn_stride
            self.frame_cache = fbanks[i:]

            if not bns:
                return None

            # Build BN output (same as original WeNet output format)
            bn = torch.cat(bns, dim=0)  # [N, 256]
            bn = bn.unsqueeze(0)        # [1, N, 256]

            if raw:
                return bn
            if self.encoder_output_cache is not None:
                bn = torch.cat([self.encoder_output_cache, bn], dim=1)
            self.encoder_output_cache = bn[:, -1:, :]

            # Upsample this call's BN frames onto the VC cond frame grid.
            # Each audio chunk (self.CHUNK samples) maps to exactly
            # CHUNK/160 cond frames (10ms per frame), matching the input
            # audio rate: 16 frames for the 120ms model, 8 for the 40ms one.
            # Then drop the first frame (same convention as the original).
            vc_chunk = len(bns) * self._bn_stride
            bn_up = bn.transpose(1, 2)
            bn_up = F.interpolate(bn_up, size=vc_chunk + 1,
                                  mode='linear', align_corners=True)
            bn_up = bn_up.transpose(1, 2)
            bn_up = bn_up[:, 1:, :]  # [1, vc_chunk, 256]
        return bn_up

    # ------------------------------------------------------------------
    # VC step (N-step flow-matching ODE)
    # ------------------------------------------------------------------

    def _vc_step(self, cond: torch.Tensor, *, steps=None, generator=None) -> torch.Tensor:
        N = steps or self.ode_steps
        dt = 1.0 / N

        with torch.no_grad():
            x = torch.randn(1, cond.shape[1], 80, device=cond.device, dtype=cond.dtype, generator=generator)

            if self.noise_cache is not None:
                x[:, :self.block_size, :] = self.noise_cache
            self.noise_cache = x[:, -self.block_size:, :].clone()

            # Keys are cached before RoPE. Rebase both Q and K on the same
            # bounded relative grid; never discard history at the 40 s mark.
            offset = min(self.vc_offset, 3 * self.chunk_size)
            if self.vc_kv_cache is None or len(self.vc_kv_cache) != N:
                self.vc_kv_cache = [None] * N
            if N not in self._schedule:
                schedule = []
                for i in range(N):
                    t_tensor = torch.full((1,), 1.0 - i * dt, device=cond.device)
                    r_tensor = torch.full((1,), max(0.0, 1.0 - i * dt - dt), device=cond.device)
                    schedule.append((t_tensor, r_tensor, self.vc.prepare_times(t_tensor, r_tensor)))
                self._schedule[N] = schedule
            for i, (t_tensor, r_tensor, prepared) in enumerate(self._schedule[N]):
                u, tmp_kv_cache = self.vc(
                    x, t_tensor, r_tensor,
                    cache=None, cond=cond, spks=self.vc_spk_emb,
                    offset=offset, is_inference=True,
                    kv_cache=self.vc_kv_cache[i], gtm_kv=self.vc_gtm_kv, prepared=prepared,
                )
                x = x - dt * u

                # Do not mix KV states from different noise levels.
                self.vc_kv_cache[i] = tmp_kv_cache

            self.vc_offset += self.chunk_size

            mel = x[:, :self.chunk_size, :].transpose(1, 2)  # [1, 80, chunk_size]
        return mel

    # ------------------------------------------------------------------
    # Vocoder
    # ------------------------------------------------------------------

    def _decode_mel(self, mel: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            if self.vocoder_cache is not None:
                mel = torch.cat([self.vocoder_cache, mel], dim=-1)
            self.vocoder_cache = mel[:, :, -self.vocoder_overlap:]

            mel = (mel + 1) / 2
            if self.device == "cuda":
                mel = mel.to(self.device)
            wav = self.vocoder.decode(mel).squeeze().detach().cpu().numpy()

            if self.last_wav is not None:
                wav = wav[self.vocoder_wav_pad:]
                front = wav[:self.vocoder_wav_overlap]
                smooth_front = (
                    self.last_wav * self.down_linspace.numpy()
                    + front * self.up_linspace.numpy())
                new_wav = np.concatenate([
                    smooth_front,
                    wav[self.vocoder_wav_overlap:-self.vocoder_wav_overlap],
                ])
            else:
                new_wav = wav[:-self.vocoder_wav_overlap]

            self.last_wav = wav[-self.vocoder_wav_overlap:]
        return new_wav

    # ------------------------------------------------------------------
    # Main inference
    # ------------------------------------------------------------------

    @torch.inference_mode()
    def process_chunk(self, samples: np.ndarray) -> np.ndarray | None:
        bn_new = self._encode_chunk(samples)
        if bn_new is None:
            return None
        if self.device == "cuda":
            bn_new = bn_new.to(self.device)

        if self.bn_buffer is None:
            self.bn_buffer = bn_new
        else:
            self.bn_buffer = torch.cat([self.bn_buffer, bn_new], dim=1)

        if self.bn_buffer.shape[1] < self._min_bn_len:
            return None

        wav_parts = []
        max_steps = 8
        for _ in range(max_steps):
            if self.bn_buffer.shape[1] < self._min_bn_len:
                break
            cond = self.bn_buffer[:, :self._min_bn_len, :]
            self.bn_buffer = self.bn_buffer[:, self.chunk_size:, :]

            wav_parts.append(self._decode_mel(self._vc_step(cond)))

        if not wav_parts:
            return None
        audio = np.concatenate(wav_parts)
        # Fast attack, slow release across chunks, with no gain above unity.
        target = min(1.0, PEAK_LIMIT / max(float(np.abs(audio).max()), 1e-8))
        end_gain = min(target, self.output_gain + len(audio) / 16000 * 0.4)
        audio *= np.linspace(min(target, self.output_gain), end_gain, len(audio), dtype=np.float32)
        self.output_gain = end_gain
        return audio

    # ------------------------------------------------------------------
    # File mode
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _offline_mels(self, wav, steps, seed):
        self._init_cache()
        # A final ASR window needs 3 extra fbank starts plus 25-10 ms.
        # Pad only the missing right context, then trim on the input grid.
        hop = self.upsample_factor
        n = (len(wav) + hop - 1) // hop
        blocks = (len(wav) + self.CHUNK - 1) // self.CHUNK
        extra = (self._bn_window - self._bn_stride) * hop + 400 - hop
        padded = np.pad(wav, (0, blocks * self.CHUNK + extra - len(wav)))
        features = []
        for pos in range(0, len(padded), 32 * self.CHUNK):
            bn = self._encode_chunk(padded[pos:pos + 32 * self.CHUNK], raw=True)
            if bn is not None:
                features.append(bn)
        bn = torch.cat(features, dim=1).transpose(1, 2)
        if bn.size(-1) * 4 != blocks * self._bn_stride:
            raise RuntimeError('ASR 特征帧数与音频长度不匹配')
        # Match training's whole-utterance 4x interpolation.
        cond = F.interpolate(bn, scale_factor=4, mode='linear', align_corners=True)
        pad = (-n) % self.chunk_size + self.block_size
        cond = F.pad(cond[:, :, :n], (0, pad), mode='replicate').transpose(1, 2).to(self.device)
        rng = torch.Generator(device=self.device).manual_seed(seed)
        mels = [self._vc_step(cond[:, i:i+self._min_bn_len], steps=steps, generator=rng)
                for i in range(0, n, self.chunk_size)]
        return torch.cat(mels, dim=-1)[:, :, :n]

    def _offline_decode(self, mel, window=3000, context=64):
        # Keep only each window's centre. An extra right frame covers the
        # last hop of the centre-aligned Vocos iSTFT.
        frames = mel.size(-1)
        mel = F.pad((mel + 1) * 0.5, (0, 1), mode='replicate')
        parts = []
        for i in range(0, frames, window):
            start, end = max(0, i-context), min(i+window, frames)
            audio = self.vocoder.decode(mel[:, :, start:end+context+1].contiguous()).flatten()
            parts.append(audio[(i-start)*160:(end-start)*160].cpu().numpy())
        return np.concatenate(parts)

    @torch.no_grad()
    def process_file(self, input_path: str, output_path: str, seed: int = 42, steps=2):
        import soundfile as sf
        import torchaudio
        if steps not in (1, 2, 3, 4):
            raise ValueError('文件推理步数须为 1–4')
        wav, sr = sf.read(input_path, dtype='float32', always_2d=True)
        wav = wav.mean(axis=1)
        if not len(wav) or not np.isfinite(wav).all():
            raise ValueError('输入音频为空或包含无效样本')
        if sr != 16000:
            wav = torchaudio.functional.resample(torch.from_numpy(wav), sr, 16000).numpy()
        try:
            mel = self._offline_mels(wav, steps, seed)
            audio = self._offline_decode(mel)[:len(wav)]
            if len(audio) != len(wav) or not np.isfinite(audio).all():
                raise RuntimeError('声码器输出长度或数值异常')
            peak = float(np.abs(audio).max())
            if peak > PEAK_LIMIT:
                audio *= PEAK_LIMIT / peak
            sf.write(output_path, audio, 16000)
        finally:
            self._init_cache()


# ---------------------------------------------------------------------------
# Model loader
# ---------------------------------------------------------------------------

def _load_vc_model(config_path: str, ckpt_path: str, device: str = "cpu") -> DiT:
    with open(config_path) as f:
        model_config = json.load(f)
    model = DiT(**model_config["model"])
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[VC] Total parameters: {total_params:,}")
    model = model.to(device)

    if ckpt_path.endswith(".safetensors"):
        from safetensors.torch import load_file
        weights = load_file(ckpt_path)
        result = model.load_state_dict(weights, strict=False)
    else:
        checkpoint = torch.load(ckpt_path, weights_only=True, map_location=device)
        if "ema_model_state_dict" in checkpoint:
            weights = {k.replace("ema_model.", ""): v
                       for k, v in checkpoint["ema_model_state_dict"].items()
                       if k.replace("ema_model.", "") not in ("initted", "step")}
        elif "model_state_dict" in checkpoint:
            weights = checkpoint["model_state_dict"]
        else:
            weights = checkpoint
        result = model.load_state_dict(weights, strict=False)

    if result.missing_keys:
        print(f"[VC] WARNING: missing keys in checkpoint: {result.missing_keys}")
    if result.unexpected_keys:
        print(f"[VC] WARNING: unexpected keys in checkpoint: {result.unexpected_keys}")

    model.float().eval()
    return model


# ---------------------------------------------------------------------------
# Realtime mode
# ---------------------------------------------------------------------------

def run_realtime(vc: VCRunner, in_device: int | None = None, out_device: int | None = None):
    try:
        import sounddevice as sd
    except ImportError:
        print("ERROR: Install sounddevice (`pip install sounddevice`)")
        sys.exit(1)

    vc._init_cache()
    chunk_count = 0
    last_print_chunk = -1
    out_buffer = np.array([], dtype=np.float32)

    def audio_callback(indata, outdata, frames, time_info, status):
        nonlocal chunk_count, last_print_chunk, out_buffer
        if status:
            print(f"[Audio] Status: {status}")

        t0 = time.perf_counter()
        samples = indata[:, 0].astype(np.float32)
        out = vc.process_chunk(samples)
        t1 = time.perf_counter()

        if out is not None:
            out_buffer = np.concatenate([out_buffer, out])

        n_needed = len(outdata)
        if len(out_buffer) >= n_needed:
            outdata[:, 0] = out_buffer[:n_needed]
            out_buffer = out_buffer[n_needed:]
        else:
            n_avail = len(out_buffer)
            outdata[:n_avail, 0] = out_buffer
            outdata[n_avail:, 0] = 0.0
            out_buffer = np.array([], dtype=np.float32)

        chunk_count += 1
        proc_ms = (t1 - t0) * 1000
        chunk_ms = len(samples) / 16
        buf_ms = len(out_buffer) / 16
        if chunk_count - last_print_chunk >= 10 or proc_ms > chunk_ms:
            flag = "⚠ OVERRUN" if proc_ms > chunk_ms else "OK"
            print(f"[{chunk_count}] {proc_ms:.1f}ms / {chunk_ms:.0f}ms {flag}  buf={buf_ms:.0f}ms")
            last_print_chunk = chunk_count

    print("\n[Stream] Using sounddevice for real-time I/O")
    sample_rate = 16000
    blocksize = vc.CHUNK

    print("[Stream] Warming up...")
    warmup = np.zeros(blocksize, dtype=np.float32)
    for _ in range(3):
        vc.process_chunk(warmup)
    vc._init_cache()
    print("[Stream] Starting... (Ctrl+C to stop)")

    try:
        with sd.Stream(
            samplerate=sample_rate, blocksize=blocksize,
            device=(in_device, out_device),
            channels=1, callback=audio_callback, dtype='float32',
        ):
            print("[Stream] Running. Press Ctrl+C to stop.")
            while True:
                sd.sleep(1000)
    except KeyboardInterrupt:
        print("\n[Stream] Stopped by user.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="MeanVC Real-Time Voice Conversion")
    parser.add_argument("--target-spk", type=str, required=True, help='Path to an authorized reference recording')
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--model", type=str, default="120ms", choices=["120ms", "40ms"])
    parser.add_argument("--mode", type=str, default="realtime", choices=["realtime", "file"])
    parser.add_argument("--input", type=str, default=None, help="Input WAV (file mode)")
    parser.add_argument("--output", type=str, default="output_vc.wav", help="Output WAV (file mode)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (file mode)")
    args = parser.parse_args()

    print("=" * 50)
    print("MeanVC Real-Time Streaming Voice Conversion")
    print("=" * 50)
    print(f"  Device:     {args.device}")
    print(f"  Model:      {args.model} ({MODEL_PATHS[args.model]['config']})")
    print(f"  Target spk: {args.target_spk}")
    print(f"  Mode:       {args.mode}")
    print("=" * 50)

    vc = VCRunner(target_wav=args.target_spk, device=args.device, model=args.model)

    if args.mode == "realtime":
        run_realtime(vc)
    elif args.mode == "file":
        if not args.input:
            print("ERROR: --input required for file mode")
            sys.exit(1)
        vc.process_file(args.input, args.output, seed=args.seed)


if __name__ == "__main__":
    main()
