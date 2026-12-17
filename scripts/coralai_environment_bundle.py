"""Portable containers for the existing original-Coralai food specification.

The ZIP is a transport envelope, not an environment schema or registry.
Import validates in temporary storage before creating a fresh library item.
"""
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
import json
import shutil
import stat
import tempfile
import uuid
import zipfile
from PIL import Image, ImageChops

from scripts.coralai_food_designs import USER_DESIGNS, pending_design
from scripts.coralai_workbench import ROOT, atomic_json, configuration, digest, read_json
from scripts.coralai_portability import git_provenance
from external.coralai.experiments.coral_dev.food_design import (
    CONTRACT, environment_identity, load_design, preview)

FORMAT = 'original_coralai_environment_bundle'
VERSION = 1
PHYSICS = 'coral_dev_perimeter8_v1'
ASSETS = {'environment.json', 'mask.png', 'reserves.npy'}
REQUIRED = ASSETS | {'config.json', 'preview.png'}
MAX_BYTES = 16 * 1024 * 1024


def snapshot_environment(config, directory):
    """Copy validated input bytes, preserving the original specification hash."""
    result = deepcopy(config)
    identity = environment_identity(result)
    if identity is None:
        return result
    reference = result['env_options']['food_design']
    if not isinstance(reference, dict):
        reference = {'spec_file': str(Path(reference).resolve()), 'sha256': digest(reference)}
    source = Path(reference['spec_file']).resolve().parent
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    for name in sorted(ASSETS):
        shutil.copyfile(source / name, directory / name)
    result['env_options']['food_design'] = {'spec_file': str(directory / 'environment.json'),
                                           'sha256': reference['sha256']}
    # Recheck the copied files so mutation during a copy cannot alter job inputs.
    if environment_identity(result) != identity:
        raise ValueError('Environment changed during snapshot')
    atomic_json(directory / 'identity.json', dict(identity, specification_sha256=reference['sha256']))
    return result


def export_bundle(reference, config, destination):
    """Write a fresh export folder with one shareable ZIP and a saved preview."""
    design = load_design(reference)
    config = configuration(pending_design(config, reference))
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(prefix='coralai-environment-') as temporary:
        root = Path(temporary)
        # Preserve exact library bytes; no compiler or rasterizer alternatives.
        frozen = snapshot_environment(config, root / 'environment')
        folder = root / 'environment'
        (folder / 'identity.json').unlink()  # Manifest below records the same identity.
        portable = deepcopy(frozen)
        portable['env_options']['food_design']['spec_file'] = 'environment.json'
        atomic_json(folder / 'config.json', portable)
        preview(design).save(folder / 'preview.png')
        git = git_provenance(ROOT)
        manifest = dict(format=FORMAT, version=VERSION,
            backend='original_coralai', environment_contract=CONTRACT, physics_contract=PHYSICS,
            environment_identity=environment_identity(config),
            files={name: digest(folder / name) for name in sorted(REQUIRED)},
            compatibility={'backend': 'cpu', 'device': 'cpu', 'indexing': 'xy',
                'grid': list(design.capacity.shape), 'finite_reserves': True,
                'movement': 'remaining reserves translate along y with wrapping and optional reversal',
                'jax': 'unsupported', 'reexecution': 'new trajectory; shared settings do not imply exact replay'},
            provenance={'created_utc': datetime.now(timezone.utc).isoformat(),
                'source_revision': git['head'], 'git': git,
                'exporter_sha256': digest(Path(__file__)),
                'source_sha256': {'scripts/coralai_portability.py': digest(ROOT/'scripts/coralai_portability.py')},
                'source_specification_sha256': reference['sha256'],
                'operation': 'saved environment inputs only; no simulation or inference'})
        atomic_json(folder / 'bundle.json', manifest)
        archive = destination / 'environment.coralai-env.zip'
        with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as output:
            for path in sorted(folder.iterdir()):
                output.write(path, path.name)
        shutil.copyfile(folder / 'preview.png', destination / 'preview.png')
        atomic_json(destination / 'manifest.json', {'format': FORMAT, 'version': VERSION,
            'files': {p.name: digest(p) for p in (archive, destination / 'preview.png')},
            'share': archive.name, 'environment_identity': manifest['environment_identity']})
    return destination


def save_selected_config(config, path):
    """Selections own their design assets; repeated updates only change settings."""
    path = Path(path)
    directory = path.parent / 'selected_environment'
    identity = environment_identity(config)
    if identity is None:
        atomic_json(path, config)
        return
    if not directory.exists():
        config = snapshot_environment(config, directory)
    else:
        config = deepcopy(config)
        config['env_options']['food_design'] = {'spec_file': str((directory / 'environment.json').resolve()),
                                               'sha256': digest(directory / 'environment.json')}
        if environment_identity(config) != identity:
            raise ValueError('Selected environment changed outside declared parameters')
    atomic_json(path, config)
    atomic_json(path.with_name('selected_environment.json'), dict(identity,
        specification_sha256=config['env_options']['food_design']['sha256']))


def _extract(archive, destination):
    """No extractall: reject traversal, links, duplicates and oversized archives."""
    try:
        if Path(archive).stat().st_size > MAX_BYTES:
            raise ValueError('Environment bundle exceeds supported size')
        with zipfile.ZipFile(archive) as source:
            entries = source.infolist()
            if len(entries) > 32 or sum(item.file_size for item in entries) > MAX_BYTES:
                raise ValueError('Environment bundle exceeds supported size')
            names = set()
            for item in entries:
                name = item.filename
                parts = PurePosixPath(name)
                mode = item.external_attr >> 16
                if (not name or name in names or '\\' in name or ':' in name or parts.is_absolute()
                        or parts.as_posix() != name.rstrip('/')
                        or any(p in {'..', '.'} for p in name.split('/'))
                        or stat.S_ISLNK(mode) or (stat.S_IFMT(mode) not in (0, stat.S_IFREG, stat.S_IFDIR))):
                    raise ValueError('Unsafe or duplicate contained path')
                names.add(name)
                # Only this envelope's named assets are operational. Optional
                # recorded results are deliberately not needed or extracted.
                if name not in REQUIRED | {'bundle.json'}:
                    continue
                if item.is_dir():
                    raise ValueError('Required asset is a directory')
                content = source.read(item)
                if len(content) != item.file_size:
                    raise ValueError('Incomplete bundle asset')
                (destination / name).write_bytes(content)
    except (OSError, zipfile.BadZipFile, RuntimeError) as error:
        raise ValueError(f'Cannot open environment bundle: {error}') from error


def import_bundle(archive, library=None):
    """Return a fresh library reference and a fully bound runnable configuration."""
    with tempfile.TemporaryDirectory(prefix='coralai-import-') as temporary:
        root = Path(temporary)
        _extract(archive, root)
        try:
            manifest = read_json(root / 'bundle.json')
            if (manifest['format'] != FORMAT or type(manifest['version']) is not int
                    or manifest['version'] != VERSION or manifest['backend'] != 'original_coralai'
                    or manifest['environment_contract'] != CONTRACT or manifest['physics_contract'] != PHYSICS):
                raise ValueError('Unsupported bundle version, backend or physics contract')
            if not isinstance(manifest['provenance'], dict) or not isinstance(manifest['compatibility'], dict):
                raise ValueError('Bundle provenance and compatibility must be objects')
            files = manifest['files']
            if not isinstance(files, dict) or not REQUIRED <= set(files):
                raise ValueError('Missing required environment assets')
            for name in files:
                path = PurePosixPath(name)
                if (path.is_absolute() or path.as_posix() != name or '\\' in name or ':' in name
                        or any(p in {'..','.'} for p in path.parts)):
                    raise ValueError('Unsafe manifest asset path')
            for name in REQUIRED:
                if digest(root / name) != files[name]:
                    raise ValueError(f'Bundle asset hash mismatch: {name}')
            reference = {'spec_file': str(root / 'environment.json'), 'sha256': files['environment.json']}
            design = load_design(reference)
            portable = read_json(root / 'config.json')
            json.dumps(portable, allow_nan=False)
            if portable['env_options']['food_design'] != {'spec_file': 'environment.json', 'sha256': reference['sha256']}:
                raise ValueError('Configuration must reference the contained specification')
            portable['env_options']['food_design'] = reference
            config = configuration(portable)
            if environment_identity(config) != manifest['environment_identity']:
                raise ValueError('Bundle configuration/environment identity mismatch')
            compatibility = manifest['compatibility']
            if any(compatibility.get(k) != v for k, v in dict(backend='cpu', device='cpu', indexing='xy',
                    grid=list(design.capacity.shape), finite_reserves=True, jax='unsupported').items()):
                raise ValueError('Unsupported bundle compatibility information')
            with Image.open(root / 'preview.png') as image:
                image.verify()
            with Image.open(root / 'preview.png') as image:
                if (image.mode != 'RGB' or image.size != tuple(design.capacity.shape)
                        or ImageChops.difference(image, preview(design)).getbbox() is not None):
                    raise ValueError('Preview differs from the compiled environment')
        except (OSError, KeyError, TypeError, Image.DecompressionBombError, json.JSONDecodeError) as error:
            raise ValueError(f'Incomplete or invalid environment bundle: {error}') from error
        # Copy the verified bytes into the existing library, never replace a name.
        directory = Path(library or USER_DESIGNS).resolve() / uuid.uuid4().hex
        copied = snapshot_environment(config, directory)
        atomic_json(directory / 'config.json', copied)
        atomic_json(directory / 'import.json', {'bundle_sha256': digest(archive),
            'source_provenance': manifest['provenance'], 'operation': 'imported immutable copy'})
        return copied['env_options']['food_design'], copied
