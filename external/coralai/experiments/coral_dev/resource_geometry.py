"""Deterministic opt-in masks for the existing TrailEnvironment reserve rules.

Area and the complete progress/reserve value distribution are transported from
an unchanged ribbon, without normalization or a new supply implementation.
"""
import math

import numpy as np
import torch

SPIRAL_SAMPLES = 1000


def _is_number(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def validate_layout(spec):
    if not isinstance(spec, dict) or spec.get('kind') not in {'ring', 'two_patches', 'spiral'}:
        raise ValueError('resource_layout requires kind ring, two_patches, or spiral')
    kind = spec['kind']
    expected_map = {
        'ring': {'kind', 'center', 'radius'},
        'two_patches': {'kind', 'centers'},
        'spiral': {'kind', 'center', 'inner_radius', 'outer_radius', 'turns'},
    }
    expected = expected_map[kind]
    if set(spec) != expected:
        raise ValueError(f'resource_layout fields must be {sorted(expected)}')
    centers = [spec['center']] if kind in {'ring', 'spiral'} else spec['centers']
    if (not isinstance(centers, list) or len(centers) != (2 if kind == 'two_patches' else 1) or
            any(not isinstance(c, list) or len(c) != 2 or any(not _is_number(v) for v in c) for c in centers)):
        raise ValueError('resource_layout needs finite native x,y centers')
    if kind == 'ring' and (not _is_number(spec['radius']) or spec['radius'] <= 0):
        raise ValueError('ring radius must be finite and positive')
    if kind == 'spiral':
        if (not _is_number(spec['inner_radius']) or spec['inner_radius'] <= 0
                or not _is_number(spec['outer_radius']) or spec['outer_radius'] <= spec['inner_radius']
                or not _is_number(spec['turns']) or spec['turns'] <= 0):
            raise ValueError('spiral requires 0 < inner_radius < outer_radius and turns > 0')


def components(mask):
    """Four-neighbor connected-component sizes, with no toroidal adjacency."""
    remaining=set(map(tuple,np.argwhere(mask)))
    sizes=[]
    while remaining:
        stack=[remaining.pop()];size=0
        while stack:
            x,y=stack.pop();size+=1
            for neighbor in ((x-1,y),(x+1,y),(x,y-1),(x,y+1)):
                if neighbor in remaining:
                    remaining.remove(neighbor);stack.append(neighbor)
        sizes.append(size)
    return sorted(sizes)


def _spiral_field(xs, ys, cx, cy, spec):
    """Area-independent native distances, reusable by interactive validation."""
    r_in, r_out, turns = float(spec['inner_radius']), float(spec['outer_radius']), float(spec['turns'])
    thetas = np.linspace(0.0, 2.0 * np.pi * turns, SPIRAL_SAMPLES)
    radii = r_in + (r_out - r_in) * (thetas / (2.0 * np.pi * turns))
    px = cx + radii * np.cos(thetas)
    py = cy + radii * np.sin(thetas)
    seg_len = np.hypot(np.diff(px), np.diff(py))
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    total = float(cum[-1])
    best_d2 = np.full(xs.shape, np.inf, dtype=np.float64)
    best_s = np.zeros(xs.shape, dtype=np.float64)
    ax_all, ay_all = px[:-1], py[:-1]
    abx_all, aby_all = np.diff(px), np.diff(py)
    l2_all = abx_all ** 2 + aby_all ** 2
    for start in range(0, len(ax_all), 100):
        end = min(start + 100, len(ax_all))
        ax = ax_all[start:end, None, None]
        ay = ay_all[start:end, None, None]
        abx = abx_all[start:end, None, None]
        aby = aby_all[start:end, None, None]
        l2 = l2_all[start:end, None, None]
        t = np.clip(((xs[None] - ax) * abx + (ys[None] - ay) * aby) / l2, 0.0, 1.0)
        d2 = (xs[None] - (ax + t * abx)) ** 2 + (ys[None] - (ay + t * aby)) ** 2
        idx = np.argmin(d2, axis=0)
        chunk_d2 = np.take_along_axis(d2, idx[None], axis=0)[0]
        chunk_t = np.take_along_axis(t, idx[None], axis=0)[0]
        closer = chunk_d2 < best_d2
        best_d2 = np.where(closer, chunk_d2, best_d2)
        chunk_s = (cum[start + idx] + chunk_t * seg_len[start + idx]) / total
        best_s = np.where(closer, chunk_s, best_s)
    ordered_by_dist = np.argsort(best_d2.ravel(), kind='stable')
    return dict(order=ordered_by_dist, distance_squared=best_d2, progress=best_s,
                arc_length=total, pitch=(r_out-r_in)/turns,
                identity=(xs.shape, cx, cy, r_in, r_out, turns))


def _spiral_positions(xs, ys, cx, cy, spec, n, prepared=None):
    """Nearest cells to an Archimedean spiral ordered monotonically from inner to outer."""
    field = prepared if prepared is not None else _spiral_field(xs, ys, cx, cy, spec)
    expected = (xs.shape, cx, cy, float(spec['inner_radius']), float(spec['outer_radius']), float(spec['turns']))
    if field['identity'] != expected:
        raise ValueError('Prepared spiral does not match the requested geometry')
    ordered_by_dist, best_d2, best_s = field['order'], field['distance_squared'], field['progress']
    total, pitch = field['arc_length'], field['pitch']
    positions = ordered_by_dist[:n]
    cutoff_radius = float(np.sqrt(best_d2.ravel()[positions[-1]]))
    if 2.0 * cutoff_radius >= pitch * 0.8:
        raise ValueError(f'Spiral coils too close for implied thickness: {2.0*cutoff_radius:.6g} cells '
                         f'must be below 0.8 x pitch {pitch:.6g} = {pitch*0.8:.6g} cells; '
                         'reduce area or turns, or increase radial spacing')
    positions = positions[np.lexsort((positions, best_s.ravel()[positions]))]
    extra = {
        'arc_length': total,
        'pitch': pitch,
        'implied_cutoff_radius': cutoff_radius,
        'implied_thickness': 2.0 * cutoff_radius,
        'coil_gap': pitch - 2.0 * cutoff_radius,
        'samples': SPIRAL_SAMPLES,
    }
    return positions, extra


def _ring_order(xs, ys, spec):
    cx, cy = spec['center']
    cost = np.abs(np.hypot(xs-cx, ys-cy)-spec['radius'])
    return np.argsort(cost.ravel(), kind='stable')


def _patch_orders(xs, ys, spec):
    return [np.argsort(((xs-cx)**2+(ys-cy)**2).ravel(), kind='stable')
            for cx, cy in spec['centers']]


def rearrange_ribbon(trail, progress, spec, *, prepared_spiral=None):
    validate_layout(spec)
    native=trail.detach().cpu().numpy()>0
    w,h=native.shape;n=int(native.sum())
    if not n:
        raise ValueError('Cannot match an empty reference ribbon')
    xs,ys=np.mgrid[:w,:h]
    kind = spec['kind']
    centers=[spec['center']] if kind in {'ring', 'spiral'} else spec['centers']
    if any(not (0<cx<w-1 and 0<cy<h-1) for cx,cy in centers):
        raise ValueError('Geometry center outside interior bounds')
    extra = {}
    if kind=='ring':
        cx,cy=centers[0]
        positions=_ring_order(xs, ys, spec)[:n]
        px,py=np.unravel_index(positions,(w,h))
        angles=np.mod(np.arctan2(py-cy,px-cx),2*np.pi)
        positions=positions[np.lexsort((positions,angles))]
        order='sorted ribbon progress along angle from +x toward +y (clockwise on screen); flat-index tie break'
    elif kind=='spiral':
        cx,cy=centers[0]
        positions, extra = _spiral_positions(xs, ys, cx, cy, spec, n, prepared_spiral)
        order='sorted ribbon progress along spiral arc length from inner_radius to outer_radius; flat-index tie break'
    else:
        groups=[]
        for count,order in zip((n//2,n-n//2), _patch_orders(xs, ys, spec)):
            positions=order[:count]
            groups.append(np.sort(positions))
        if np.intersect1d(*groups).size:
            raise ValueError('Patch masks overlap')
        # Interleave so both patches receive almost the same full reserve gradient.
        positions=np.array([p for i in range(max(map(len,groups))) for g in groups for p in g[i:i+1]])
        order='sorted ribbon progress interleaved between patches, each in native x,y order'
    mask=np.zeros((w,h),bool);mask.ravel()[positions]=True
    if int(mask.sum())!=n or mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any():
        raise ValueError('Geometry touches/clips world boundary or cannot match reference area')
    count=2 if kind=='two_patches' else 1
    comps = components(mask)
    if len(comps)!=count:
        raise ValueError(f'{kind} must have {count} connected component(s), got {comps}')
    bg_comps = len(components(~mask))
    expected_bg = 2 if kind=='ring' else 1
    if bg_comps != expected_bg:
        raise ValueError(f'{kind} background components mismatch: expected {expected_bg}, got {bg_comps}')
    moved=np.zeros((w,h),dtype=np.float32)
    moved.ravel()[positions]=np.sort(progress.detach().cpu().numpy()[native],kind='stable')
    return torch.from_numpy(mask.astype(np.float32)).to(trail.device), torch.from_numpy(moved).to(progress.device), {
        'spec':spec,'area':n,'component_sizes':comps,'background_components':bg_comps,
        'bounds_xy_inclusive':[[int(a.min()),int(a.max())] for a in np.where(mask)],
        'capacity_assignment':order,'normalization':'none; exact reference progress-value multiset',
        **extra,
    }
