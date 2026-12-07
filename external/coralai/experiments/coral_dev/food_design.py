"""Versioned original-Coralai finite reserves, shared by Tk and TrailEnvironment.

Arrays use native [x,y] indexing. PNG pixels use [row=y,column=x]. No RNG is
used here. A design changes food reserves, never controller initialization.
"""
from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

FORMAT = 'original_coralai_food'
VERSION = 1
CONTRACT = 'trail_finite_mask_float32_xy_v1'
SETTINGS = dict(spawn='spread', inject_rate=0.02, shift_interval=0, shift_cells=1,
                reverse_after_update=0, release_schedule=None)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def dimensions(grid):
    if (not isinstance(grid, (list, tuple)) or len(grid) != 2
            or any(type(n) is not int or not 32 <= n <= 512 for n in grid)):
        raise ValueError('Grid width and height must be integers from 32 to 512')
    if grid[0] != grid[1]:
        raise ValueError('The current original-Coralai runner requires a square grid')
    return tuple(grid)


def trail_settings(value):
    if not isinstance(value, dict) or set(value) != set(SETTINGS):
        raise ValueError('Design must record all supported trail settings')
    if value['spawn'] not in {'spread', 'corner'}:
        raise ValueError('Unsupported founder placement')
    rate = value['inject_rate']
    if type(rate) not in (float, int) or not math.isfinite(rate) or not 0 < rate <= float(np.finfo(np.float32).max):
        raise ValueError('Release rate must be finite, positive and fit float32')
    for key in ('shift_interval', 'shift_cells', 'reverse_after_update'):
        if type(value[key]) is not int or not 0 <= value[key] < 2**31:
            raise ValueError(f'{key} must be an integer from 0 to 2147483647')
    schedule = value['release_schedule']
    if schedule is not None:
        if not isinstance(schedule, dict) or set(schedule) != {'cycle_updates', 'feeding_updates', 'rate_multiplier'}:
            raise ValueError('Invalid release schedule')
        cycle, feeding, multiplier = (schedule[k] for k in ('cycle_updates', 'feeding_updates', 'rate_multiplier'))
        if (type(cycle) is not int or type(feeding) is not int or not 0 < feeding <= cycle
                or type(multiplier) not in (int, float) or not math.isfinite(multiplier)
                or multiplier <= 0 or not math.isfinite(rate * multiplier)
                or rate * multiplier > float(np.finfo(np.float32).max)):
            raise ValueError('Invalid release schedule values')
    return deepcopy(value)


@dataclass
class Design:
    name: str
    capacity: np.ndarray
    settings: dict = field(default_factory=lambda: deepcopy(SETTINGS))
    provenance: dict = field(default_factory=dict)

    def copy(self):
        return Design(self.name, self.capacity.copy(), deepcopy(self.settings), deepcopy(self.provenance))


def compile_design(design):
    """The only mask/reserve compiler used for preview, storage and execution."""
    if not isinstance(design.name, str) or not design.name.strip() or len(design.name) > 120:
        raise ValueError('Give the design a name of 1 to 120 characters')
    a = np.asarray(design.capacity)
    dimensions(list(a.shape))
    if a.dtype != np.dtype('float32') or not np.isfinite(a).all() or (a < 0).any():
        raise ValueError('Reserves must be finite nonnegative float32 values')
    trail_settings(design.settings)
    a = np.ascontiguousarray(a, dtype='<f4').copy()
    mask = a > 0
    selected = a[mask]
    return dict(capacity=a, mask=mask, covered_cells=int(mask.sum()),
                initial_reserve_total=float(a.sum(dtype=np.float64)),
                reserve_range=([float(selected.min()), float(selected.max())] if selected.size else None),
                mask_sha256=sha(mask.astype(np.uint8).tobytes()), capacity_sha256=sha(a.tobytes()),
                contract=CONTRACT)


def preview(design):
    compiled = compile_design(design)
    rgb = np.empty((*compiled['mask'].T.shape, 3), dtype=np.uint8)
    rgb[:] = (22, 31, 44)
    rgb[compiled['mask'].T] = (64, 196, 108)
    return Image.fromarray(rgb)


def save_design(design, directory):
    """Always create a new bundle. Existing designs and recorded artifacts are immutable."""
    c = compile_design(design)
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    mask_path, reserve_path = directory / 'mask.png', directory / 'reserves.npy'
    Image.fromarray(c['mask'].T.astype(np.uint8) * 255).save(mask_path)
    np.save(reserve_path, c['capacity'], allow_pickle=False)
    spec = dict(format=FORMAT, version=VERSION, backend='original_coralai', contract=CONTRACT,
                name=design.name, grid=list(c['capacity'].shape), indexing='xy',
                mask=dict(file='mask.png', sha256=sha(mask_path.read_bytes()), content_sha256=c['mask_sha256']),
                reserves=dict(file='reserves.npy', sha256=sha(reserve_path.read_bytes()),
                              content_sha256=c['capacity_sha256'], dtype='float32'),
                trail_settings=trail_settings(design.settings), provenance=deepcopy(design.provenance))
    path = directory / 'environment.json'
    path.write_text(json.dumps(spec, indent=2, allow_nan=False) + '\n')
    return dict(spec_file=str(path), sha256=sha(path.read_bytes()))


def load_design(reference):
    try:
        if isinstance(reference, (str, Path)):
            path = Path(reference).resolve()
        else:
            if not isinstance(reference, dict) or set(reference) != {'spec_file', 'sha256'}:
                raise ValueError('Food design reference requires spec_file and sha256')
            path = Path(reference['spec_file'])
            if not path.is_absolute() or sha(path.read_bytes()) != reference['sha256']:
                raise ValueError('Food design reference path or hash mismatch')
        spec = json.loads(path.read_text())
        expected = {'format', 'version', 'backend', 'contract', 'name', 'grid', 'indexing',
                    'mask', 'reserves', 'trail_settings', 'provenance'}
        if (not isinstance(spec, dict) or set(spec) != expected or spec['format'] != FORMAT
                or type(spec['version']) is not int or spec['version'] != VERSION
                or spec['backend'] != 'original_coralai' or spec['contract'] != CONTRACT or spec['indexing'] != 'xy'):
            raise ValueError('Unsupported original-Coralai environment format or version')
        grid = dimensions(spec['grid'])
        for key, filename in [('mask', 'mask.png'), ('reserves', 'reserves.npy')]:
            asset = spec[key]
            keys = {'file', 'sha256', 'content_sha256'} | ({'dtype'} if key == 'reserves' else set())
            if not isinstance(asset, dict) or set(asset) != keys or asset['file'] != filename:
                raise ValueError('Invalid design asset reference')
            if sha((path.parent / filename).read_bytes()) != asset['sha256']:
                raise ValueError(f'{key} asset hash mismatch')
        with Image.open(path.parent / 'mask.png') as image:
            if image.mode != 'L' or image.size != grid:
                raise ValueError('Mask must be a matching lossless grayscale PNG')
            pixels = np.asarray(image).T.copy()
        if not np.isin(pixels, [0, 255]).all() or spec['reserves']['dtype'] != 'float32':
            raise ValueError('Mask must be binary and reserves float32')
        reserve_path = path.parent / 'reserves.npy'
        # Bound allocation from an imported NPY header before numpy loads it.
        with reserve_path.open('rb') as stream:
            version = np.lib.format.read_magic(stream)
            if version not in ((1, 0), (2, 0)):
                raise ValueError('Unsupported reserve storage version')
            reader = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                      else np.lib.format.read_array_header_2_0)
            shape, _, dtype = reader(stream)
            if shape != grid or dtype != np.dtype('float32'):
                raise ValueError('Reserve header dimensions or dtype do not match the design')
            if reserve_path.stat().st_size != stream.tell() + int(np.prod(grid)) * 4:
                raise ValueError('Reserve file size does not match its dimensions')
        a = np.load(reserve_path, allow_pickle=False)
        if a.shape != grid:
            raise ValueError('Reserve dimensions do not match the design')
        design = Design(spec['name'], a, spec['trail_settings'], spec['provenance'])
        if not isinstance(design.provenance, dict):
            raise ValueError('Design provenance must be an object')
        c = compile_design(design)
        if (not np.array_equal(c['mask'], pixels > 0) or c['mask_sha256'] != spec['mask']['content_sha256']
                or c['capacity_sha256'] != spec['reserves']['content_sha256']):
            raise ValueError('Mask and reserve content or identity mismatch')
        return design
    except (OSError, TypeError, KeyError, json.JSONDecodeError) as error:
        raise ValueError(f'Cannot load food design: {error}') from error


def validate_config(config):
    ref = (config.get('env_options') or {}).get('food_design')
    if ref is None:
        return
    design = load_design(ref)
    if config.get('env') != 'trail' or config.get('backend') != 'cpu' or config.get('device') != 'cpu':
        raise ValueError('Food designs require original-Coralai trail on CPU')
    if config.get('env_param') is not None or config.get('resume_from'):
        raise ValueError('Food designs require a fresh run without env_param')
    if list(design.capacity.shape) != [config['shape'], config['shape']]:
        raise ValueError('Run grid must match the food design; resizing would change its environment')
    allowed = set(SETTINGS) | {'food_design'}
    if set(config['env_options']) - allowed:
        raise ValueError('Food designs cannot be combined with other geometry or capacity options')
    trail_settings(design.settings | {k: v for k, v in config['env_options'].items() if k != 'food_design'})


def environment_identity(config):
    """Validated content and effective behavior, independent of asset location."""
    if not (config.get('env_options') or {}).get('food_design'):
        return None
    validate_config(config)
    design = load_design(config['env_options']['food_design'])
    compiled = compile_design(design)
    settings = design.settings | {k: v for k, v in config['env_options'].items() if k != 'food_design'}
    return dict(backend='original_coralai', contract=CONTRACT, grid=list(design.capacity.shape),
                mask_sha256=compiled['mask_sha256'], capacity_sha256=compiled['capacity_sha256'],
                covered_cells=compiled['covered_cells'], initial_reserve_total=compiled['initial_reserve_total'],
                trail_settings=trail_settings(settings))


def distribute_budget(mask, budget):
    """Whole-unit lock, with adjacent float32 reserves and an exact float64 sum."""
    if type(budget) is not int or not 0 <= budget <= 2**40:
        raise ValueError('Locked initial budget must be a whole number from 0 to 1099511627776')
    n = int(mask.sum())
    if not n:
        if budget:
            raise ValueError('An empty mask cannot hold a positive locked budget; unlock or paint food first')
        return np.zeros(mask.shape, dtype=np.float32)
    if not budget:
        raise ValueError('A nonempty mask needs a positive initial reserve budget')
    lower = np.float32(budget / n)
    if float(lower) * n > budget:
        lower = np.nextafter(lower, np.float32(0))
    upper = np.nextafter(lower, np.float32(np.inf))
    extra = (budget - float(lower) * n) / (float(upper) - float(lower))
    if not extra.is_integer() or not 0 <= extra <= n:
        raise ValueError('This budget cannot be represented without reserve loss')
    values = np.full(n, lower, dtype=np.float32)
    values[:int(extra)] = upper
    a = np.zeros(mask.shape, dtype=np.float32)
    a[mask] = values
    if float(a.sum(dtype=np.float64)) != budget:
        raise ValueError('Compiled reserves do not exactly equal the locked budget')
    return a
