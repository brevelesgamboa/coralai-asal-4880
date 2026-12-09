"""Saved-state displays. Keep rotation scoring distinct from genome screenshots.

No simulator or Torch import: these functions can run in either scoring environment.
"""
import numpy as np
from functools import lru_cache
from PIL import Image

ROTATION_RGB = "energy_infrastructure_rotation_max_v1"
GENOME_RGB = "energy_infrastructure_genome_minmax_v1"
COLONY_HSV_RGB = "colony_hsv_display_v1"
CONTENT_HSV_RGB = "colony_content_hsv_display_v2"
OCCUPANCY = "occupancy_binary_nearest_v1"
SCORING_RENDERERS = (OCCUPANCY, GENOME_RGB, ROTATION_RGB)


def render_scoring_state(state, renderer=OCCUPANCY):
    """Explicit original-backend scoring pixels, float32 HWC in [0, 1]."""
    values = state_array(state)
    if values.ndim != 4 or values.shape[:2] != (1, 14) or not np.isfinite(values).all():
        raise ValueError("Expected finite 14-channel coral_dev state")
    if renderer == OCCUPANCY:
        image = Image.fromarray(((values[0, 13] >= 0).T * 255).astype(np.uint8)).convert("RGB")
        image = image.resize((224, 224), Image.Resampling.NEAREST)
    elif renderer == GENOME_RGB:
        image = scoring_image(render_genome_rgb(state))
    elif renderer == ROTATION_RGB:
        image = scoring_image(render_rotation_rgb(state))
    else:
        raise ValueError(f"Unknown scoring renderer: {renderer}")
    return np.asarray(image, dtype=np.float32) / 255.0


def state_array(state):
    return state.detach().cpu().numpy() if hasattr(state, "detach") else np.asarray(state)


def rotation_values(state):
    """Historical scoring values, including its original float32 epsilon."""
    cells = state_array(state)[0]
    return np.stack([cells[k] / (cells[k].max() + np.float32(1e-8))
                     for k in (0, 1, 12)], axis=-1).transpose(1, 0, 2)


def rgb_image(values):
    return Image.fromarray(np.clip(values * 255, 0, 255).astype(np.uint8))


def render_rotation_rgb(state):
    return rgb_image(rotation_values(state))


def render_genome_rgb(state, genome_display=None):
    """Headless screenshot display; optional copied display plane, never an ID edit."""
    cells = state_array(state)[0]
    planes = (cells[0], cells[1], cells[13] if genome_display is None else genome_display)
    values = [(p - p.min()) / (p.max() - p.min()) if p.max() > p.min()
              else np.zeros_like(p) for p in planes]
    return rgb_image(np.stack(values, axis=-1).transpose(1, 0, 2))


def render_colony_hsv_rgb(state):
    """Display-only high-contrast HSV view for 14-channel original states (never for scoring)."""
    return _colony_hsv(state)


@lru_cache(maxsize=4096)
def content_hue(signature):
    if not isinstance(signature, str) or len(signature) != 64:
        raise ValueError('Expected a canonical SHA256 controller-content signature')
    return int(signature[:16], 16) / 2**64


@lru_cache(maxsize=4096)
def content_swatch(signature):
    """Actual renderer output at zero energy/infrastructure, for legend swatches."""
    state = np.zeros((1, 14, 1, 1), np.float32)
    return tuple(render_content_hsv_rgb(state, {0: signature}).getpixel((0, 0)))


def render_content_hsv_rgb(state, mapping=None):
    """Display-only content hues; unmapped occupied controllers appear neutral gray."""
    return _colony_hsv(state, mapping={} if mapping is None else mapping)


def _colony_hsv(state, mapping=None):
    values = state_array(state)
    if values.ndim != 4 or values.shape[:2] != (1, 14):
        raise ValueError("Expected 14-channel coral_dev state")
    cells = values[0]
    energy = np.maximum(np.nan_to_num(cells[0], nan=0.0), 0.0).astype(np.float32)
    infra = np.maximum(np.nan_to_num(cells[1], nan=0.0), 0.0).astype(np.float32)
    genome = cells[13]
    alive = np.isfinite(genome) & (genome >= 0)
    bg_energy = np.tanh(energy * 0.8)[..., None] * np.array([0.04, 0.24, 0.10], dtype=np.float32)
    bg_infra = np.tanh(infra * 0.4)[..., None] * np.array([0.02, 0.10, 0.06], dtype=np.float32)
    bg = np.array([0.031, 0.051, 0.082], dtype=np.float32) + bg_energy + bg_infra
    gid = np.where(alive, np.rint(np.maximum(genome, 0.0)), 0).astype(np.int64)
    hue = (0.55 + gid * 0.6180339887498949) % 1.0
    known = np.ones_like(alive)
    if mapping is not None:
        # Search the compact registry once, without a world-sized temporary per ID.
        keys = np.asarray(sorted(mapping), dtype=np.int64)
        hue = np.zeros_like(genome, dtype=np.float64)
        known = np.zeros_like(alive)
        if keys.size:
            positions = np.searchsorted(keys, gid)
            positions = np.minimum(positions, keys.size - 1)
            known = alive & (keys[positions] == gid)
            hues = np.asarray([content_hue(mapping[int(k)]) for k in keys])
            hue = hues[positions]
    h6 = (hue * 6.0).astype(np.float32)
    sector = np.floor(h6).astype(np.int64) % 6
    frac = h6 - np.floor(h6)
    sat = np.float32(0.82)
    if mapping is not None:
        sat = np.where(known, sat, np.float32(0.0))
    val = np.clip(0.55 + 0.45 * np.tanh(infra), 0.0, 1.0).astype(np.float32)
    p = val * (1.0 - sat)
    q = val * (1.0 - sat * frac)
    t = val * (1.0 - sat * (1.0 - frac))
    masks = [sector == k for k in range(6)]
    r = np.select(masks, [val, q, p, p, t, val])
    g = np.select(masks, [t, val, val, q, p, p])
    b = np.select(masks, [p, p, t, val, val, q])
    fg = np.clip(np.stack([r, g, b], axis=-1) + 0.25 * np.tanh(energy)[..., None], 0.0, 1.0)
    return rgb_image(np.where(alive[..., None], fg, bg).transpose(1, 0, 2))


def scoring_image(image):
    return image.convert("RGB").resize((224, 224), Image.Resampling.LANCZOS)


def renderer_metadata(name, shape):
    """Describe the RGB image before model-specific normalization/tokenization.

    shape is the substrate's (width/x, height/y), not an image array shape.
    """
    if name == OCCUPANCY:
        return {"name": name, "version": 1, "occupancy": "genome channel 13 >= 0",
                "colors": "white occupied, black empty; RGB; no labels or overlays",
                "orientation": "state[batch, channel, x, y] -> image[row=y, column=x, RGB]",
                "source_dimensions_wh": [int(shape[0]), int(shape[1])],
                "model_input_dimensions_wh": [224, 224],
                "resize": "Pillow RGB NEAREST to 224x224",
                "preprocessing": "uint8 binary RGB -> float32 /255; then recorded CLIP normalization",
                "genome_identity_used": False, "resource_channels_used": False}
    if name not in (ROTATION_RGB, GENOME_RGB):
        raise ValueError(f"Unknown RGB renderer: {name}")
    rotation = name == ROTATION_RGB
    return {
        "name": name,
        "channels_rgb": [0, 1, 12 if rotation else 13],
        "channel_names_rgb": ["energy", "infrastructure", "rotation" if rotation else "genome_id"],
        "normalization": "p / (max(p) + float32(1e-8))" if rotation else
                         "(p - min(p)) / (max(p) - min(p)); constant plane -> zero",
        "normalization_scope": "each full spatial channel independently, per frame, including empty cells",
        "quantization": "clip(values * 255, 0, 255).astype(uint8), truncating",
        "orientation": "state[batch, channel, x, y] -> image[row=y, column=x, RGB]",
        "source_dimensions_wh": [int(shape[0]), int(shape[1])],
        "model_input_dimensions_wh": [224, 224],
        "resize": "Pillow RGB LANCZOS, no overlays; before model processor",
    }
