"""Build a fresh Windows distribution. No user recordings or library included."""
import argparse
from pathlib import Path
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = [
    'ckpts/pretrained_models/meanvc2_40ms_40ms.safetensors',
    'ckpts/pretrained_models/meanvc2_120ms_40ms.safetensors',
    'ckpts/vocos/vocos.pt',
    'preprocess/ckpts/fastu2pp_80ms.pt',
    'preprocess/ckpts/fastu2pp_160ms.pt',
    'preprocess/ckpts/wavlm_large_cfg.pt',
    'preprocess/ckpts/wavlm_large_finetune.pth',
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', choices=['native', 'web'])
    parser.add_argument('--lite', action='store_true', help='Native build without model weights or FFmpeg')
    parser.add_argument('--check', action='store_true', help='Check resources only')
    args = parser.parse_args()
    web = args.target == 'web'
    name = 'Hillsmodel' if web else 'HillsmodelNative'
    if web and args.lite:
        parser.error('--lite is only supported for native')
    dist = 'dist-lite' if args.lite else 'dist'
    dest = ROOT / dist / name
    work = ROOT / 'build' / ('lite' if args.lite else args.target)
    weights = [] if args.lite else WEIGHTS
    resources = {rel: ROOT / rel for rel in weights + ['assets/hillsmodel.ico', 'assets/hillsmodel.png', 'LICENSE', 'NOTICE']}
    for tool in (() if args.lite else ('ffmpeg.exe', 'ffprobe.exe')):
        src = shutil.which(tool, path=os.getenv('FFMPEG_DIR') or None)
        if not src:
            parser.error(f'{tool} not found. Set FFMPEG_DIR to the bin directory.')
        resources['ffmpeg/' + tool] = Path(src)
    missing = [key for key, path in resources.items() if not path.is_file() or not path.stat().st_size]
    if missing:
        parser.error('Missing or empty: ' + ', '.join(missing))
    if args.check:
        print('Resources OK:', name)
        return
    if dest.exists():
        parser.error(f'Move {dest} out of dist before rebuilding to preserve any local files.')
    work.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, '-I', '-m', 'PyInstaller', '--onedir', '--name', name,
           '--console' if web else '--windowed', '--icon', str(ROOT / 'assets/hillsmodel.ico'),
           '--distpath', dist, '--workpath', str(work), '--specpath', str(work),
           '--runtime-hook', str(ROOT / 'packaging/rthook_jit_source.py'), '--collect-data', 's3prl']
    for rel in ('runtime/src', 'src/config'):
        for file in (ROOT / rel).glob('*.py' if rel == 'runtime/src' else '*.json'):
            cmd.extend(['--add-data', f'{file}{os.pathsep}{rel}'])
    packages = ['_soundfile_data', '_sounddevice_data', 'torch', 'torchaudio', 'x_transformers', 'einops']
    if web:
        packages.extend(['gradio', 'gradio_client', 'safehttpx', 'groovy'])
    for package in packages:
        cmd.extend(['--collect-all', package])
    for module in ['s3prl.upstream.wavlm.expert', 's3prl.upstream.wavlm.WavLM', 'safetensors.torch']:
        cmd.extend(['--hidden-import', module])
    excluded = ['librosa', 'numba', 'llvmlite', 'soxr', 'matplotlib', 'funasr', 'wandb', 'fairseq']
    for module in excluded + (['tkinter'] if web else ['gradio', 'gradio_client']):
        cmd.extend(['--exclude-module', module])
    subprocess.run(cmd + ['app.py' if web else 'app_native.py'], cwd=ROOT, check=True)
    for rel, src in resources.items():
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)
    print('Built:', dest)


if __name__ == '__main__':
    main()
