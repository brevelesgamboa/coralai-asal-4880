"""Frame-local inspection and bounded viewport geometry. No simulator imports."""
from dataclasses import dataclass, field
from copy import deepcopy
import math
import numpy as np
from PIL import Image
from scripts.coralai_rendering import (state_array, CONTENT_HSV_RGB, COLONY_HSV_RGB,
    OCCUPANCY, ROTATION_RGB, GENOME_RGB, content_swatch)

FOOD_PREVIEW = 'food_design_mask_v1'


def load_live_payload(path, execution_id=None):
    import hashlib
    import io
    import torch
    blob = path.read_bytes()
    payload = torch.load(io.BytesIO(blob), map_location='cpu', weights_only=True)
    if execution_id is not None and payload.get('execution_id') != execution_id:
        raise ValueError('Frame execution identity differs from the selected simulation')
    payload['_source_sha256'] = hashlib.sha256(blob).hexdigest()
    payload['_inspection'] = FrameData.payload(payload)
    return payload


def legend(renderer, recorded_legend=None):
    return {
        CONTENT_HSV_RGB: 'Controller contents set hue. Infrastructure sets brightness; energy adds pale glow. Empty cells use dark energy/infrastructure tint. Gray occupied cells: content mapping unavailable. No food overlay.',
        COLONY_HSV_RGB: 'Recorded display: local controller ID sets hue. Infrastructure sets brightness; energy adds glow. Empty cells use energy/infrastructure tint. ID cleanup can change hues. No food overlay.',
        OCCUPANCY: 'White: occupied (controller ID >= 0). Black: empty. Energy, infrastructure and food are not shown.',
        ROTATION_RGB: 'R: energy. G: infrastructure. B: heading. Channels divide by their full-world maximum each frame, including empty cells. No categorical controller colors or food overlay.',
        GENOME_RGB: 'R: energy. G: infrastructure. B: local controller ID. Each full-world channel uses frame min/max. Colors can shift with extrema or ID cleanup. No categorical palette or food overlay.',
        FOOD_PREVIEW: 'Green: food cells with initial reserves. Dark: zero initial reserve. Resource regions guide supply; they are not walls. Controllers, energy and infrastructure are not shown.',
        'jax_recorded_rgb': 'Recorded JAX display: genome hue, infrastructure brightness, energy glow, green reserve background. Separate simulator. Cell state and palette registry are unavailable.',
    }.get(renderer, recorded_legend or 'Recorded image. Renderer definitions and cell state are unavailable.')


def brief_legend(renderer, fallback=None):
    return {
        CONTENT_HSV_RGB: 'Hue: controller contents\nBrightness: infrastructure\nGlow: energy\nBackground: empty, energy/infra tint\nFood overlay: none\nGray cells: content unavailable',
        COLONY_HSV_RGB: 'Hue: local controller ID\nBrightness: infrastructure\nGlow: energy\nBackground: empty, energy/infra tint\nFood overlay: none',
        OCCUPANCY: 'White: occupied\nBlack: empty\nEnergy / infra / food: hidden',
        ROTATION_RGB: 'Red: energy\nGreen: infrastructure\nBlue: heading\nFrame maximum normalization\nFood overlay: none',
        GENOME_RGB: 'Red: energy\nGreen: infrastructure\nBlue: local controller ID\nFrame min/max normalization\nFood overlay: none',
        FOOD_PREVIEW: 'Green: initial food reserve > 0\nDark: no initial reserve\nResource guides, not walls',
        'jax_recorded_rgb': 'Recorded JAX colors\nHue: genome ID\nBrightness: infrastructure\nGlow: energy\nGreen background: food reserve\nCell readings: unavailable',
    }.get(renderer, fallback or 'Recorded image\nCell state unavailable')


@dataclass
class FrameData:
    """Construct on the artifact worker, once per capture, never on hover."""
    state: object = None
    reserves: object = None
    mapping: dict | None = None
    grid: tuple | None = None
    occupied: int | None = field(init=False, default=None)
    food_total: float | None = field(init=False, default=None)
    groups: list = field(init=False, default_factory=list)

    def __post_init__(self):
        if self.grid is not None:
            if len(self.grid) != 2 or any(not isinstance(n, (int, np.integer)) or n < 1 for n in self.grid):
                raise ValueError('Inspector grid requires positive integer width and height')
            self.grid = tuple(int(n) for n in self.grid)
        if self.state is not None:
            self.state = state_array(self.state)
            a = self.state
            if a.ndim != 4 or a.shape[:2] != (1, 14) or not np.isfinite(a).all():
                raise ValueError('Inspector requires a finite original-Coralai 14-channel state')
            self.grid = tuple(a.shape[2:])
            ids = a[0, 13]
            if not np.equal(ids, np.floor(ids)).all():
                raise ValueError('Inspector controller IDs must be integers')
            keys, counts = np.unique(ids[ids >= 0].astype(np.int64), return_counts=True)
            self.occupied = int(counts.sum())
            self.mapping = {int(k): v for k, v in (self.mapping or {}).items()}
            grouped = {}
            for key, count in zip(keys, counts):
                signature = self.mapping.get(int(key))
                if signature is not None:
                    content_swatch(signature)  # Validate/cache the actual palette entry.
                    group = grouped.setdefault(signature, {'count': 0, 'ids': []})
                    group['count'] += int(count); group['ids'].append(int(key))
            self.groups = sorted((dict(signature=s, **g) for s, g in grouped.items()),
                                 key=lambda g: (-g['count'], g['signature']))[:4]
        if self.reserves is not None:
            self.reserves = state_array(self.reserves)
            if (self.reserves.ndim != 2 or not np.isfinite(self.reserves).all()
                    or (self.reserves < 0).any()):
                raise ValueError('Inspector food reserves must be a finite nonnegative grid')
            if self.grid is not None and tuple(self.reserves.shape) != tuple(self.grid):
                raise ValueError('Inspector food reserves do not match the displayed grid')
            self.grid = tuple(self.reserves.shape)
            self.food_total = float(self.reserves.sum(dtype=np.float64))

    @classmethod
    def payload(cls, payload):
        return cls(payload['state'], payload.get('food_reserves'), payload.get('controller_signatures'))

    def cell(self, xy):
        if xy is None or self.grid is None:return None
        x, y = xy
        if not (0 <= x < self.grid[0] and 0 <= y < self.grid[1]):return None
        result = dict(x=x, y=y, occupied=None, controller_id=None, controller_content=None,
                      energy=None, infrastructure=None, food=None)
        if self.state is not None:
            c = self.state[0, :, x, y]
            identity = int(c[13])
            result.update(occupied=identity >= 0, controller_id=identity,
                          controller_content=self.mapping.get(identity),
                          energy=float(c[0]), infrastructure=float(c[1]))
        if self.reserves is not None:result['food'] = float(self.reserves[x, y])
        return result


@dataclass
class WorldFrame:
    image: Image.Image
    provenance: dict
    renderer: str
    data: FrameData = field(default_factory=FrameData)
    recorded_legend: str | None = None

    @property
    def update(self):return self.provenance.get('completed_updates')

    @property
    def world_key(self):
        p = self.provenance
        return (p.get('execution_id', p.get('recorded_execution_id')),
                p.get('atlas'), p.get('entry_id'), p.get('source'), p.get('environment_preview_id'), self.data.grid)

    def summary(self):
        d = self.data
        grid = f'{d.grid[0]} x {d.grid[1]} cells' if d.grid else 'Grid unavailable'
        occupied = ('Occupancy unavailable' if d.occupied is None else
                    f'Occupied: {d.occupied:,} / {math.prod(d.grid):,} ({d.occupied/math.prod(d.grid):.1%})')
        food = 'Food reserve unavailable' if d.food_total is None else f'Food reserve: {d.food_total:,.6g} native units'
        if self.renderer == FOOD_PREVIEW:food = food.replace('Food reserve:', 'Initial food reserve:')
        return f'Update: {self.update if self.update is not None else "unavailable"}\n{grid}\n{occupied}\n{food}'


def image_only_metadata(atlas, entry):
    """Use recorded dimensions/timing; never derive cell values from pixels."""
    known, grid = {}, None
    if atlas.backend == 'original' and entry.config:
        size = entry.config.get('shape')
        if isinstance(size, int) and size > 0:
            grid = (size, size)
            known['grid_basis'] = 'recorded effective configuration; cell state unavailable'
    elif atlas.kind == 'jax':
        size = atlas.metadata.get('substrate',{}).get('settings',{}).get('grid')
        update = atlas.metadata.get('arguments',{}).get('rollout_steps')
        if isinstance(size, int) and size > 0:grid = (size, size)
        if isinstance(update, int) and update > 0:
            known.update(completed_updates=update,
                timestamp_basis='identified archive final rollout, main_illuminate evaluator time_sampling=final')
    return FrameData(grid=grid), known


@dataclass
class ViewTransform:
    source: tuple = (1, 1)
    viewport: tuple = (1, 1)
    scale: float = 1.
    offset: tuple = (0., 0.)
    fitting: bool = True

    def fit(self):
        self.fitting = True
        self.scale = min(self.viewport[i]/self.source[i] for i in (0, 1))
        self._clamp()

    def actual(self):
        self.fitting = False; self.scale = 1.; self.offset = tuple((self.viewport[i]-self.source[i])/2 for i in (0, 1))
        self._clamp()

    def resize(self, size):
        old = self.viewport
        self.viewport = tuple(max(1, int(v)) for v in size)
        if self.fitting:self.fit()
        else:
            self.offset = tuple(self.offset[i]+(self.viewport[i]-old[i])/2 for i in (0, 1))
            self._clamp()

    def _clamp(self):
        self.offset = tuple((self.viewport[i]-self.source[i]*self.scale)/2
            if self.source[i]*self.scale <= self.viewport[i] else
            min(0., max(self.viewport[i]-self.source[i]*self.scale, self.offset[i])) for i in (0, 1))

    def source_at(self, x, y):
        return ((x-self.offset[0])/self.scale, (y-self.offset[1])/self.scale)

    def cell_at(self, x, y, grid):
        if grid is None:return None
        sx, sy = self.source_at(x, y)
        if not (0 <= x < self.viewport[0] and 0 <= y < self.viewport[1]
                and 0 <= sx < self.source[0] and 0 <= sy < self.source[1]):return None
        # The scoring view is itself a NEAREST rasterization of the grid.
        # Inspect the cell sampled by the displayed source pixel, including
        # uneven pixel widths when grid and scoring resolutions do not divide.
        return (min(grid[0]-1, int((math.floor(sx)+.5)*grid[0]/self.source[0])),
                min(grid[1]-1, int((math.floor(sy)+.5)*grid[1]/self.source[1])))

    def zoom_at(self, x, y, factor):
        point = self.source_at(x, y)
        self.scale = max(1/64, min(512., self.scale*factor)); self.fitting = False
        self.offset = (x-point[0]*self.scale, y-point[1]*self.scale)
        self._clamp()

    def pan(self, dx, dy):
        self.fitting = False
        self.offset = (self.offset[0]+dx, self.offset[1]+dy); self._clamp()

    def bounds(self):
        a = self.source_at(0, 0); b = self.source_at(*self.viewport)
        return (max(0., a[0]), max(0., a[1]), min(float(self.source[0]), b[0]), min(float(self.source[1]), b[1]))

    def grid_box(self, xy, grid):
        return tuple(self.offset[i%2]+math.ceil((xy[i%2]+i//2)*self.source[i%2]/grid[i%2]-.5)*self.scale for i in range(4))


def viewport_image(image, transform):
    """Crop before enlarging; allocation is bounded by source and viewport sizes."""
    left, top, right, bottom = transform.bounds()
    box = (math.floor(left), math.floor(top), math.ceil(right), math.ceil(bottom))
    crop = image.crop(box)
    x, y = transform.source_at(0, 0)
    extent = (x-box[0], y-box[1], x+transform.viewport[0]/transform.scale-box[0],
              y+transform.viewport[1]/transform.scale-box[1])
    return crop.transform(transform.viewport, Image.Transform.EXTENT, extent,
                          resample=Image.Resampling.NEAREST, fillcolor='#101722')


def viewport_export(frame, transform):
    image = viewport_image(frame.image, transform)
    bounds = list(transform.bounds())
    grid = frame.data.grid
    provenance = deepcopy(frame.provenance) | {
        'operation': 'export viewed viewport; existing frame only',
        'source_operation': frame.provenance.get('operation'),
        'completed_updates': frame.update, 'renderer': frame.renderer,
        'display_mode': frame.provenance.get('display_mode', frame.renderer),
        'source_image_dimensions_wh': list(frame.image.size),
        'crop_bounds_source_pixels_ltrb': bounds,
        'crop_bounds_grid_ltrb': ([bounds[i]*grid[i%2]/frame.image.size[i%2] for i in range(4)] if grid else None),
        'bounds_convention': 'continuous pixel edges, left/top inclusive, right/bottom exclusive; x right, y down',
        'grid_bounds_basis': 'continuous grid projection; occupancy pixels sample nearest cell centers',
        'viewport_dimensions_wh': list(transform.viewport), 'scale_source_pixels': transform.scale,
        'offset_canvas_xy': list(transform.offset), 'letterbox_rgb': [16, 23, 34],
        'selection_overlay_exported': False}
    return image, provenance
