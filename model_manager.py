"""Pinned model transfers for Hillsmodel. Never deserialize imported weights here."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from urllib.request import Request, urlopen
from zipfile import ZipFile

ROOT = Path(sys.executable if getattr(sys, 'frozen', False) else __file__).resolve().parent
CONFIG = Path(getattr(sys, '_MEIPASS', ROOT)) / 'src/config/wavlm_large.json'
HF = 'https://huggingface.co/ASLP-lab/MeanVC2/resolve/main/'
DRIVE = 'https://drive.google.com/file/d/1-aE1NfzpRCLxA4GUxX9ITI3F9LlbtEGP/view'
CFG = 'preprocess/ckpts/wavlm_large_cfg.pt'
SPEAKER = 'preprocess/ckpts/wavlm_large_finetune.pth'
# SHA-256 fingerprints of the files tested with Hillsmodel 1.2, not upstream signatures.
FILES = {
    'ckpts/pretrained_models/meanvc2_40ms_40ms.safetensors': (70839448, '01caafec9a3991a5514df9412952d24ae3370406358a01e20e03df41f2f5d515'),
    'ckpts/pretrained_models/meanvc2_120ms_40ms.safetensors': (70839448, '04ea21a4fb55400469e6004ae842c3e7f059f759e92946fb95123418cad5d818'),
    'ckpts/vocos/vocos.pt': (33223674, 'df1f2ba9f7ac35c96832579421ee1ed913a68c3a1d2f8a6536739f902f194a93'),
    'preprocess/ckpts/fastu2pp_80ms.pt': (246292087, '4338739bd13e0f7718276373e9547ce1f9aa02ec0867452860df9e837f90e4d2'),
    'preprocess/ckpts/fastu2pp_160ms.pt': (246275643, '9a372c1b7178f564a15da1cd36901d7d0c9081a2fabf53cb6cc0d971deca4928'),
    CFG: (1920, 'ae048d63e63566d36c34d8b669df640f0b2617d1e0d9e6573b651eddf2db2423'),
    SPEAKER: (1301926579, '51f07e3b94d9e0262a6a675ef5a087be3dd09e8c62e9d886827f44f82fe7f94b'),
}
CHUNK = 1024 * 1024


def status(root=ROOT, verify=False):
    result = {}
    for rel, (size, digest) in FILES.items():
        path = root / rel
        if not path.is_file():
            state = '缺失'
        elif path.stat().st_size != size:
            state = '大小异常'
        elif verify:
            with path.open('rb') as f:
                state = '通过' if hashlib.file_digest(f, 'sha256').hexdigest() == digest else '校验失败'
        else:
            state = '已找到'
        result[rel] = state
    return result


def report(root=ROOT, verify=False):
    return '\n'.join(f'{v}  {Path(k).name}' for k, v in status(root, verify).items())


def transfer(stream, part, rel, offset, progress):
    size = FILES[rel][0]
    with part.open('ab' if offset else 'wb') as output:
        while data := stream.read(CHUNK):
            offset += len(data)
            if offset > size:
                raise ValueError(f'{rel} 超出预期大小')
            output.write(data)
            progress(f'{Path(rel).name}  {offset / size:.0%}')
    if offset != size:
        raise IOError(f'{rel} 数据不完整，请重试')


def download(rel, part, progress):
    size = FILES[rel][0]
    offset = part.stat().st_size if part.exists() else 0
    if offset == size:
        return
    headers = {'Accept-Encoding': 'identity'}
    if 0 < offset < size:
        headers['Range'] = f'bytes={offset}-'
    with urlopen(Request(HF + Path(rel).name, headers=headers), timeout=30) as response:
        if response.status == 200:
            offset = 0
        elif response.status != 206 or response.headers.get('Content-Range') != f'bytes {offset}-{size-1}/{size}':
            raise IOError('服务器返回的续传范围不匹配')
        transfer(response, part, rel, offset, progress)


def install(source=None, root=ROOT, progress=print, selected=None):
    """Download missing HF files, or import a folder, ZIP or individual file."""
    source = Path(source) if source else None
    progress('正在校验已有模型…')
    states = status(root, verify=True)
    imported = 0
    archive = ZipFile(source) if source and source.suffix.lower() == '.zip' and source.is_file() else None
    try:
        for rel, (size, digest) in FILES.items():
            if states[rel] == '通过' or (selected is not None and rel not in selected):
                continue
            dest = root / rel
            if not dest.resolve().is_relative_to(root.resolve()):
                raise ValueError('模型目录指向安装目录以外的位置')
            if source and rel != CFG:
                if archive:
                    if rel not in archive.namelist():
                        continue
                    if archive.getinfo(rel).file_size != size:
                        raise ValueError(f'{rel} 文件大小不匹配')
                else:
                    file = source / rel if source.is_dir() else source
                    if not file.is_file() or file.name != dest.name:
                        continue
            elif rel == SPEAKER:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            online = not source and rel != CFG
            part = dest.with_suffix(dest.suffix + '.part')
            if part.is_symlink():
                raise ValueError('不允许使用符号链接作为临时文件')
            if not online:
                with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as temp:
                    part = Path(temp.name)
            try:
                if rel == CFG:
                    import torch
                    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
                        cfg = Path(tmp) / dest.name
                        params = json.loads(CONFIG.read_text('utf8'))
                        # Match the original serialization: the two 'static' values
                        # reference the same string in the checkpoint's pickle memo.
                        params = {k: sys.intern(v) if isinstance(v, str) else v for k, v in params.items()}
                        torch.save(params, cfg)
                        cfg.replace(part)
                elif online:
                    download(rel, part, progress)
                else:
                    with (archive.open(rel) if archive else file.open('rb')) as reader:
                        transfer(reader, part, rel, 0, progress)
                with part.open('rb') as f:
                    if hashlib.file_digest(f, 'sha256').hexdigest() != digest:
                        raise ValueError(f'{rel} SHA256 不匹配，未安装')
                part.replace(dest)
                imported += 1
                states[rel] = '通过'
            except ValueError:
                part.unlink(missing_ok=True)
                raise
            finally:
                if not online:
                    part.unlink(missing_ok=True)
    finally:
        if archive:
            archive.close()
    missing = [Path(k).name for k, v in states.items()
               if v != '通过' and (selected is None or k in selected)]
    return f'已安装 {imported} 项。' + ('仍需补齐：' + '、'.join(missing) if missing else '全部校验通过。')
