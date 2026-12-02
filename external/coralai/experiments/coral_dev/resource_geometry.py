"""Deterministic opt-in masks for the existing TrailEnvironment reserve rules.

Area and the complete progress/reserve value distribution are transported from
an unchanged ribbon, without normalization or a new supply implementation.
"""
import math

import numpy as np
import torch


def validate_layout(spec):
    if not isinstance(spec, dict) or spec.get('kind') not in {'ring', 'two_patches'}:
        raise ValueError('resource_layout requires kind ring or two_patches')
    expected = {'kind','center','radius'} if spec['kind']=='ring' else {'kind','centers'}
    if set(spec) != expected:
        raise ValueError(f'resource_layout fields must be {sorted(expected)}')
    centers = [spec['center']] if spec['kind']=='ring' else spec['centers']
    if (not isinstance(centers,list) or len(centers)!=(1 if spec['kind']=='ring' else 2) or
            any(not isinstance(c,list) or len(c)!=2 or any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in c) for c in centers)):
        raise ValueError('resource_layout needs finite native x,y centers')
    if spec['kind']=='ring' and (isinstance(spec['radius'],bool) or not isinstance(spec['radius'],(int,float)) or not math.isfinite(spec['radius']) or spec['radius']<=0):
        raise ValueError('ring radius must be finite and positive')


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


def rearrange_ribbon(trail, progress, spec):
    validate_layout(spec)
    native=trail.detach().cpu().numpy()>0
    w,h=native.shape;n=int(native.sum())
    if not n:
        raise ValueError('Cannot match an empty reference ribbon')
    xs,ys=np.mgrid[:w,:h]
    centers=[spec['center']] if spec['kind']=='ring' else spec['centers']
    if any(not (0<cx<w-1 and 0<cy<h-1) for cx,cy in centers):
        raise ValueError('Geometry center outside interior bounds')
    if spec['kind']=='ring':
        cx,cy=centers[0]
        cost=np.abs(np.hypot(xs-cx,ys-cy)-spec['radius'])
        positions=np.argsort(cost.ravel(),kind='stable')[:n]
        px,py=np.unravel_index(positions,(w,h))
        angles=np.mod(np.arctan2(py-cy,px-cx),2*np.pi)
        positions=positions[np.lexsort((positions,angles))]
        order='sorted ribbon progress along angle from +x toward +y (clockwise on screen); flat-index tie break'
    else:
        groups=[]
        for count,(cx,cy) in zip((n//2,n-n//2),centers):
            positions=np.argsort(((xs-cx)**2+(ys-cy)**2).ravel(),kind='stable')[:count]
            groups.append(np.sort(positions))
        if np.intersect1d(*groups).size:
            raise ValueError('Patch masks overlap')
        # Interleave so both patches receive almost the same full reserve gradient.
        positions=np.array([p for i in range(max(map(len,groups))) for g in groups for p in g[i:i+1]])
        order='sorted ribbon progress interleaved between patches, each in native x,y order'
    mask=np.zeros((w,h),bool);mask.ravel()[positions]=True
    if int(mask.sum())!=n or mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any():
        raise ValueError('Geometry touches/clips world boundary or cannot match reference area')
    count=1 if spec['kind']=='ring' else 2
    if len(components(mask))!=count:
        raise ValueError('Ring must be connected; patches must be separated')
    if spec['kind']=='ring' and len(components(~mask))!=2:
        raise ValueError('Ring must enclose one closed hole')
    moved=np.zeros((w,h),dtype=np.float32)
    moved.ravel()[positions]=np.sort(progress.detach().cpu().numpy()[native],kind='stable')
    return torch.from_numpy(mask.astype(np.float32)).to(trail.device), torch.from_numpy(moved).to(progress.device), {
        'spec':spec,'area':n,'component_sizes':components(mask),
        'bounds_xy_inclusive':[[int(a.min()),int(a.max())] for a in np.where(mask)],
        'capacity_assignment':order,'normalization':'none; exact reference progress-value multiset',
    }
