"""Offline regression checks. Supply --reference for real model inference."""
import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, help='Authorized clean speech, 10–15 s')
    parser.add_argument('--ui', action='store_true', help='Requires desktop and web dependencies')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        app.TEMP_DIR = app.VOICE_LIB_DIR = temp
        app.VOICE_INDEX_PATH = str(Path(temp) / 'index.json')
        app.STATE.update(device='cpu', spk_device='cpu')
        if args.ui:
            import tkinter as tk
            import app_native
            window = tk.Tk()
            window.withdraw()
            app_native.NativeUI(window)
            window.destroy()
            app.build_ui().close()
            print('Desktop and web UI built')
        try:
            app.reference_segments(np.zeros(80000, dtype='float32'), True)
        except ValueError:
            pass
        else:
            raise AssertionError('Silent input accepted')
        vid = app.save_voice_to_lib('sample', torch.ones(1, 256))
        assert app.history_choices()[0][1] == vid
        assert app.use_voice(vid).startswith('✅')
        with app.PIPELINE_LOCK:
            assert app.use_voice(vid) == app.BUSY_MSG
        assert app.delete_voice(vid)[1] == vid and not app.history_choices()
        if args.reference:
            msg, vid = app.clone_voice(str(args.reference.resolve()), 'test', True)
            assert vid, msg
            assert app.use_voice(vid).startswith('✅')
            sample = Path(temp) / 'input.wav'
            data, sr = sf.read(app.ensure_wav16k(str(args.reference.resolve())))
            for model, frames in [('40ms', 500), ('120ms', 64001), ('40ms', 64001)]:
                sf.write(sample, data[:frames], sr)
                result, msg = app.convert_file(str(sample), model, '2')
                assert result, msg
                audio, rate = sf.read(result)
                assert rate == 16000 and len(audio) == frames
                assert np.isfinite(audio).all() and np.abs(audio).max() < 0.892
                if frames > 16000:
                    assert np.std(audio) > 1e-5
                print(model, rate, len(audio), 'peak', np.abs(audio).max())
            assert app.delete_voice(vid)[1] == vid
        print('Regression checks passed')


if __name__ == '__main__':
    main()
