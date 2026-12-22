"""Hillsmodel 1.3: prepare or verify pinned models locally (modified from MeanVC2)."""
import argparse
from pathlib import Path

from model_manager import CFG, DRIVE, FILES, SPEAKER, install, report, status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', default='all', choices=['all', 'preprocess', 'train_40ms', 'train_120ms'])
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument('--import-from', type=Path, help='Existing installation, weights ZIP or single model')
    actions.add_argument('--verify', action='store_true', help='Verify only, without network access')
    args = parser.parse_args()
    selected = {CFG, SPEAKER} | {k for k in FILES if 'fastu2pp' in k}
    if args.task != 'preprocess':
        selected.update(k for k in FILES if 'vocos' in k or args.task == 'all' or
                        'meanvc2_' + args.task.removeprefix('train_') + '_' in k)
    if not args.verify:
        if args.import_from and not args.import_from.exists():
            parser.error('Import path does not exist')
        print(install(args.import_from, selected=selected))
    results = status(verify=True)
    for rel in sorted(selected):
        print(results[rel], rel)
    if results[SPEAKER] != '通过':
        print('Manual download:', DRIVE)
    if any(results[k] != '通过' for k in selected):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
