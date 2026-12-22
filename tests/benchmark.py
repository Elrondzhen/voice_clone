"""Compute-only streaming benchmark. Does not open a recording device."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.run_rt import VCRunner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path, help='16 kHz mono WAV')
    parser.add_argument('--reference', required=True, type=Path)
    parser.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    args = parser.parse_args()
    samples, rate = sf.read(args.input, dtype='float32')
    if rate != 16000 or samples.ndim != 1 or len(samples) < 160000:
        parser.error('Use at least 10 seconds of mono 16 kHz speech')
    emb = None
    for model in ('40ms', '120ms'):
        runner = VCRunner(model=model, device=args.device, target_wav=str(args.reference.resolve()), spk_emb=emb)
        emb = runner.vc_spk_emb.cpu()
        runner.ode_steps = 1
        n = runner.CHUNK
        for _ in range(12):
            runner.process_chunk(samples[:n])
        runner._init_cache()
        torch.manual_seed(42)
        durations = []
        for offset in range(0, len(samples)-n+1, n):
            start = time.perf_counter()
            runner.process_chunk(samples[offset:offset+n])
            if offset >= 6*n:
                durations.append((time.perf_counter()-start)*1000)
        ms = np.asarray(durations)
        print(model, 'blocks', len(ms), 'mean_ms', ms.mean(), 'p95_ms', np.percentile(ms, 95),
              'p99_ms', np.percentile(ms, 99), 'overruns', int((ms > n/16).sum()))
        del runner


if __name__ == '__main__':
    main()
