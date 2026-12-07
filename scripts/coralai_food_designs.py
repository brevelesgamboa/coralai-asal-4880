"""Food editor model and native-generator adapters, with no simulator execution."""
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
import sys
import uuid
import hashlib

import numpy as np
from external.coralai.experiments.coral_dev.food_design import (
    Design, SETTINGS, compile_design, dimensions, distribute_budget, load_design, save_design)

ROOT = Path(__file__).resolve().parents[1]
USER_DESIGNS = ROOT / 'data/user_designs/original_coralai'


def library_items(storage=None):
    """Read names from the existing library; IDs and storage remain unchanged."""
    import json
    rows = []
    for path in Path(storage or USER_DESIGNS).glob('*/environment.json'):
        try:
            value = json.loads(path.read_text())
            if not isinstance(value.get('name'),str) or not value['name'].strip() or not isinstance(value.get('trail_settings'),dict):
                raise ValueError('Invalid library metadata')
            dimensions(value['grid'])
            rows.append({'name': value['name'], 'path': path,
                         'grid': value['grid'], 'settings': value['trail_settings'],
                         'reference': {'spec_file': str(path.resolve()),
                                       'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}})
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            rows.append({'name': 'Unreadable environment (see Details)', 'path': path, 'reference': None})
    return sorted(rows, key=lambda row: (row['name'].casefold(), str(row['path'])))


GEOMETRY_FIELDS = {'ring': ('area','radius'), 'two_patches': ('area',),
                   'spiral': ('area','radius','inner','turns')}


def geometry_area(text, size):
    count = int(text)
    maximum = (size-2)**2  # Native shapes must leave the grid edge empty.
    if not 1 <= count <= maximum:
        raise ValueError(f'Covered cells must be 1..{maximum} for this {size} x {size} grid; topology checks also apply')
    return count


def geometry_error(error, kind, shape, count, radius, inner, turns):
    detail = f'{kind}: {shape[0]} x {shape[1]} grid, {count} covered cells'
    if kind == 'spiral':
        detail += f', inner radius {inner:g}, outer radius {radius:g} cells, {turns:g} turns'
        if turns > 0:
            detail += f', coil pitch {(radius-inner)/turns:g} cells'
    elif kind == 'ring':
        detail += f', radius {radius:g} cells'
    return f'{error}. {detail}. Adjust area or shape dimensions; the last valid preview is retained.'


def experiment_imports():
    # Same original backend used by the workbench worker. No JAX dispatch.
    coral = str(ROOT / 'external/coralai')
    if coral not in sys.path:
        sys.path.insert(0, coral)
    directory = str(ROOT / 'external/coralai/experiments/coral_dev')
    if directory not in sys.path:
        sys.path.insert(0, directory)


def from_config(config, provenance=None):
    """Copy the exact initial reserves, including historical gradients, without seeding."""
    if config['env'] != 'trail':
        raise ValueError('Only original-Coralai trail resources can be copied')
    experiment_imports()
    from environments import make_env
    import torch
    env = make_env('trail', config.get('env_param'), config.get('env_options'))
    if env.food_design is not None:
        design = env.food_design.copy()
    else:
        trail, progress = env._build_trail(config['shape'], config['shape'], torch.device('cpu'))
        if env.resource_layout is not None:
            from resource_geometry import rearrange_ribbon
            trail, progress, _ = rearrange_ribbon(trail, progress, env.resource_layout)
        capacity = trail * env.max_capacity * (1.0 + env.goal_boost * progress)
        design = Design('Environment copy', capacity.numpy().copy())
    design.name = 'Copy of ' + design.name[:112]
    design.settings = {k: deepcopy(getattr(env, k)) for k in SETTINGS}
    applied_shape = deepcopy(design.provenance.get('applied_food_shape'))
    design.provenance = {'operation': 'editable copy of initial environment', 'source_config': deepcopy(config),
                         'source_provenance': deepcopy(provenance or {})}
    if applied_shape is not None: design.provenance['applied_food_shape'] = applied_shape
    compile_design(design)
    return design


def generator_spec(kind, shape, radius, inner_radius, turns):
    """The same native coordinates for generation and interactive constraints."""
    w, h = shape
    center = [w / 2, h / 2]
    if kind == 'ring':
        spec = dict(kind=kind, center=center, radius=radius)
    elif kind == 'two_patches':
        spec = dict(kind=kind, centers=[[w*.3, h*.5], [w*.7, h*.5]])
    elif kind == 'spiral':
        spec = dict(kind=kind, center=center, inner_radius=inner_radius, outer_radius=radius, turns=turns)
    else:
        raise ValueError('Unsupported native generator')
    return spec


def generated_mask(kind, shape, count, radius, inner_radius, turns):
    """Reuse matched-area native ring, two-patch and spiral rasterizers unchanged."""
    dimensions(list(shape))
    if type(count) is not int or not 1 <= count <= np.prod(shape):
        raise ValueError('Generator area must be a positive cell count within the grid')
    experiment_imports()
    import torch
    from resource_geometry import rearrange_ribbon
    spec = generator_spec(kind, shape, radius, inner_radius, turns)
    reference = torch.zeros(shape, dtype=torch.float32)
    reference.view(-1)[:count] = 1
    mask, _, _ = rearrange_ribbon(reference, torch.zeros_like(reference), spec)
    return mask.numpy().astype(bool)


def reserve_value(text):
    value = float(text)
    if not np.isfinite(value) or not 0 < value <= float(np.finfo(np.float32).max):
        raise ValueError('Reserve must be positive, finite and fit float32')
    result = np.float32(value)
    if not np.isfinite(result) or result <= 0:
        raise ValueError('Reserve cannot underflow or overflow float32')
    return float(result)


class EditorModel:
    def __init__(self, design=None, limit=20):
        self.design = design.copy() if design else Design('Untitled food', np.zeros((48, 48), dtype=np.float32))
        self.history, self.limit = [], limit
        self.brush_reserve = 20.
        self.locked_budget = None

    def remember(self):
        self.history.append(self.design.capacity.copy())
        self.history = self.history[-self.limit:]

    def change(self, mask, remember=True):
        mask = np.asarray(mask, dtype=bool)
        dimensions(list(mask.shape))
        if self.locked_budget is not None:
            candidate = distribute_budget(mask, self.locked_budget)
        else:
            candidate = np.zeros(mask.shape, dtype=np.float32)
            if mask.shape == self.design.capacity.shape:
                candidate[mask] = self.design.capacity[mask]
            candidate[mask & (candidate == 0)] = reserve_value(str(self.brush_reserve))
        compile_design(Design(self.design.name, candidate, self.design.settings))
        if remember:
            self.remember()
        self.design.capacity = candidate

    def set_reserve(self, value):
        if self.locked_budget is not None:
            raise ValueError('Unlock the initial budget before setting a uniform reserve')
        value = reserve_value(str(value))
        self.remember()
        self.brush_reserve = value
        self.design.capacity[self.design.capacity > 0] = value

    def undo(self):
        if not self.history:
            return
        candidate = self.history[-1]
        # The lock remains a promise, including across undo.
        if self.locked_budget is not None:
            candidate = distribute_budget(candidate > 0, self.locked_budget)
        self.history.pop()
        self.design.capacity = candidate.copy()

    def save(self, storage=None):
        return save_design(self.design, Path(storage or USER_DESIGNS) / uuid.uuid4().hex)


def pending_design(config, reference):
    design = load_design(reference)
    result = deepcopy(config)
    result.update(shape=design.capacity.shape[0], env='trail', env_param=None, backend='cpu', device='cpu', resume_from=None)
    result['env_options'] = deepcopy(design.settings) | {'food_design': deepcopy(reference)}
    return result


@dataclass(frozen=True)
class Viewport:
    width: int
    height: int
    scale: float
    left: float = 0.
    top: float = 0.

    def cell(self, x, y):
        # x/y are canvas.canvasx/canvasy coordinates, never raw window pixels.
        px, py = (x - self.left) / self.scale, (y - self.top) / self.scale
        if not (0 <= px < self.width and 0 <= py < self.height):
            return None
        return int(px), int(py)


def stroke_cells(start, end):
    """Integer Bresenham line, so fast pointer movement does not leave holes."""
    x, y = start
    tx, ty = end
    dx, dy = abs(tx-x), -abs(ty-y)
    sx, sy = (1 if x < tx else -1), (1 if y < ty else -1)
    err = dx + dy
    while True:
        yield x, y
        if (x, y) == (tx, ty):
            break
        e = 2 * err
        if e >= dy:
            err += dy; x += sx
        if e <= dx:
            err += dx; y += sy
