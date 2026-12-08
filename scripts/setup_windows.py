"""Opt-in Windows CPU setup. Invoked from PowerShell with py -3.11 -m ..."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / 'configs/asal_novelty_pilot/requirements.lock.txt'
MODEL = 'openai/clip-vit-base-patch32'
REVISION = '3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268'
WEIGHT_SHA = '2a2994d89bebd77abba5a554789dd9152a7e25467b79d88f6bd237d2dec5051c'
ASSETS = ['flax_model.msgpack', 'config.json', 'preprocessor_config.json',
          'tokenizer_config.json', 'vocab.json', 'merges.txt']


def install_commands(python):
    """Keep the scientific lock unchanged; local legacy extras are not resolved."""
    return [
        [str(python), '-m', 'pip', 'install', 'torch==2.7.1+cpu',
         '--index-url', 'https://download.pytorch.org/whl/cpu'],
        [str(python), '-m', 'pip', 'install', '--only-binary=:all:', '-r', str(LOCK)],
        [str(python), '-m', 'pip', 'install', '--no-deps',
         str(ROOT/'external/coralai/coralai/dependencies/PyTorch-NEAT'), str(ROOT/'external/coralai')],
    ]


def download_clip(cache):
    # Explicit opt-in only. Uses the exact loader revision and weight identity.
    from huggingface_hub import snapshot_download
    path = Path(snapshot_download(MODEL, revision=REVISION, cache_dir=str(cache), allow_patterns=ASSETS))
    for name in ASSETS:
        if not (path/name).is_file():raise ValueError(f'CLIP asset missing: {name}')
    if hashlib.sha256((path/'flax_model.msgpack').read_bytes()).hexdigest() != WEIGHT_SHA:
        raise ValueError('CLIP weight fingerprint mismatch')
    return path


def setup(destination, *, download=False):
    if os.name != 'nt' or platform.python_implementation() != 'CPython' or sys.version_info[:2] != (3, 11) or sys.maxsize <= 2**32:
        raise ValueError('Use x64 CPython 3.11 on Windows 11: py -3.11 -m scripts.setup_windows')
    import tkinter  # Official Python installer must include Tcl/Tk.
    destination = Path(destination).expanduser().resolve()
    if destination.exists():raise ValueError(f'Environment already exists: {destination}. Choose a fresh --venv path; nothing was overwritten.')
    venv.EnvBuilder(with_pip=True).create(destination)
    python = destination/'Scripts/python.exe'
    try:
        for command in install_commands(python):subprocess.run(command, cwd=ROOT, check=True)
        subprocess.run([str(python), '-c',
            "import tkinter, numpy, PIL, torch, taichi, neat, pytorch_neat, coralai, jax, flax, evosax, transformers; "
            "assert torch.__version__ == '2.7.1+cpu' and torch.version.cuda is None; print('CPU dependencies imported; no simulation or model loaded')"], cwd=ROOT, check=True)
        if download:
            subprocess.run([str(python), '-m', 'scripts.setup_windows', '--download-only'], cwd=ROOT, check=True)
        marker = {'python': str(python), 'torch': '2.7.1+cpu',
                  'requirements_sha256': hashlib.sha256(LOCK.read_bytes()).hexdigest(),
                  'clip_download_requested': download, 'platform': platform.platform()}
        (destination/'.coralai_setup_complete.json').write_text(json.dumps(marker, indent=2), encoding='utf-8')
    except Exception as error:
        raise RuntimeError(f'Setup incomplete. Retained partial environment at {destination}. '
            'Read the pip error above; no pins were relaxed. Use a fresh --venv path after resolving the error.') from error
    print(f'Setup complete: {destination}')
    print('Launch launch_coralai.cmd. For a custom environment set CORALAI_PYTHON to its Scripts\\python.exe.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--venv', type=Path, default=ROOT/'.venv-novelty')
    parser.add_argument('--download-clip', action='store_true', help='Explicitly download pinned CLIP assets after setup')
    parser.add_argument('--download-only', action='store_true', help='Download pinned CLIP into .cache/atlas-hf/hub using the current environment')
    args = parser.parse_args(argv)
    if args.download_only:
        print(download_clip(ROOT/'.cache/atlas-hf/hub'))
    else:setup(args.venv, download=args.download_clip)


if __name__ == '__main__':
    try:main()
    except (ValueError, RuntimeError, OSError) as error:raise SystemExit(str(error))
