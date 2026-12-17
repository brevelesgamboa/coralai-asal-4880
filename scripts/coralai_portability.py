"""Small host helpers shared by the CPU workbench and CLI adapters."""
import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def git_provenance(root=ROOT, *, patch_path=None):
    """Identify this checkout only; source hashes remain authoritative in archives.

    Requiring metadata at the supplied project root prevents a source copy inside
    another checkout from acquiring that ancestor's revision. Never create Git
    metadata or substitute a release revision for an unavailable commit.
    """
    root = Path(root).resolve()
    missing = dict(kind='unversioned', head=None, branch=None,
                   tracked_diff_sha256=None, working_tree_patch_available=False)
    if not (root / '.git').exists():
        return dict(missing, reason='No .git metadata at the project root')
    environment = {k:v for k,v in os.environ.items() if not k.startswith('GIT_')}
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=root, env=environment,
                                       stderr=subprocess.PIPE, timeout=10)
    try:
        if Path(os.fsdecode(git('rev-parse', '--show-toplevel')).strip()).resolve() != root:
            return dict(missing, reason='Git top level differs from the project root')
        head = git('rev-parse', '--verify', 'HEAD').decode('ascii').strip()
        branch = git('branch', '--show-current').decode('utf-8').strip()
        difference = git('diff', '--binary', 'HEAD')
    except (OSError, subprocess.SubprocessError, UnicodeError) as error:
        return dict(missing, reason=f'Git metadata unavailable ({type(error).__name__})')
    if patch_path is not None:
        Path(patch_path).write_bytes(difference)
    return dict(kind='git', head=head, branch=branch,
                tracked_diff_sha256=hashlib.sha256(difference).hexdigest(),
                working_tree_patch_available=patch_path is not None,
                tracked_files_dirty=bool(difference))


def resolve_interpreter(override=None):
    """Use the running environment unless an executable was explicitly selected."""
    value = override if override is not None else os.environ.get('CORALAI_PYTHON', sys.executable)
    if not str(value).strip():raise ValueError('Python executable is empty')
    return os.path.expanduser(os.fspath(value))


def peak_rss_mib():
    """Optional telemetry, never a numerical execution setting."""
    try:
        import resource
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return value / (1024**2 if sys.platform == 'darwin' else 1024)
    except (ImportError, AttributeError, OSError):
        return None


def image_font(size=18):
    from PIL import ImageFont
    return ImageFont.load_default(size=size)


def repository_relative(path, root=ROOT):
    try:return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:return None


def recorded_candidates(recorded, *, relative=None, root=ROOT, data_root=None):
    """Find copied data without requiring its original absolute checkout path.

    Explicit data roots mirror repository-relative locations (.cache/... etc.).
    Historical absolute paths are rebased only at named repository anchors.
    Callers verify recorded content identities before using a returned location.
    """
    roots = [Path(data_root or os.environ['CORALAI_DATA_ROOT']).expanduser().resolve()] if (data_root or os.environ.get('CORALAI_DATA_ROOT')) else []
    roots.append(Path(root).resolve())
    portable = [str(relative)] if relative is not None else []
    value = str(recorded)
    parts = PureWindowsPath(value).parts if '\\' in value or PureWindowsPath(value).drive else PurePosixPath(value).parts
    if not PurePosixPath(value).is_absolute() and not PureWindowsPath(value).is_absolute():portable.append(value)
    for anchor in ('.cache', 'results', 'data'):
        if anchor in parts:portable.append(PurePosixPath(*parts[parts.index(anchor):]).as_posix())
    candidates = []
    for folder in roots:
        for text in portable:
            p = PurePosixPath(text)
            if p.is_absolute() or '\\' in text or ':' in text or '..' in p.parts:continue
            candidate = (folder / p).resolve()
            if candidate.is_relative_to(folder):candidates.append(candidate)
    if Path(value).is_absolute():candidates.append(Path(value).resolve())
    return list(dict.fromkeys(candidates))


def resolve_recorded(recorded, *, relative=None, root=ROOT, data_root=None, hashes=None):
    candidates = recorded_candidates(recorded, relative=relative, root=root, data_root=data_root)
    for path in candidates:
        if not path.exists():continue
        if hashes is not None:
            for name, expected in hashes.items():
                member = PurePosixPath(name)
                if member.is_absolute() or '..' in member.parts or '\\' in name or ':' in name:
                    raise ValueError('Unsafe recorded manifest path')
                asset = (path / member).resolve()
                if not asset.is_relative_to(path):raise ValueError('Unsafe relocated recorded asset')
                if not asset.is_file():raise FileNotFoundError(f'Recorded raw asset unavailable: {name}')
                if hashlib.sha256(asset.read_bytes()).hexdigest() != expected:
                    raise ValueError(f'Relocated recorded asset hash mismatch: {name}')
        return path
    return candidates[0] if candidates else Path(root)/'.cache/unavailable_recorded_data'


def write_reproduction(output, argv, environment, *, root=ROOT):
    """Record argv, not host-specific shell quoting or an absolute interpreter."""
    def portable(value):
        if value is None:return None
        relative = repository_relative(value, root) if Path(value).is_absolute() else None
        return '{repo}/'+relative if relative is not None else value
    args = [portable(value) for value in argv]
    args[args.index('--save_dir')+1] = '{output}'
    record = {'argv': args, 'environment': {k: portable(v) for k,v in environment.items() if v is not None}}
    (Path(output)/'reproduction.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    (Path(output)/'reproduce.py').write_text('''"""Re-execute restored sources in a fresh directory, with the current environment."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--repo', required=True, type=Path)
parser.add_argument('--output', required=True, type=Path)
args = parser.parse_args()
root, output = args.repo.resolve(), args.output.resolve()
if output.exists():raise SystemExit('Choose a fresh output directory')
sys.path.insert(0, str(root))
from scripts.coralai_portability import resolve_interpreter
record = json.loads(Path(__file__).with_name('reproduction.json').read_text(encoding='utf-8'))
def expand(value):
    if value == '{output}':return str(output)
    if value.startswith('{repo}/'):return str(root/value[len('{repo}/'):])
    return value
env = os.environ.copy()
env.update({k:expand(v) for k,v in record['environment'].items()})
raise SystemExit(subprocess.call([resolve_interpreter(), *map(expand, record['argv'])], cwd=root, env=env))
''', encoding='utf-8')
