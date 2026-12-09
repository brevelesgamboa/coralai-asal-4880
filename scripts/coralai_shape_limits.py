"""Bounded geometry guidance using the native rasterizer and topology checks.

Area choices are individually validated samples, never a continuous feasibility
claim. Radius/turn intervals are preliminary guides at the current thickness.
"""
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scripts.coralai_food_designs import experiment_imports, generator_spec
from external.coralai.experiments.coral_dev.food_design import dimensions


@dataclass(frozen=True)
class ShapeRequest:
    kind: str
    size: int
    area: int
    radius: float = 14.
    inner: float = 4.
    turns: float = 1.5

    def family(self):
        return (self.kind, self.size, self.radius if self.kind!='two_patches' else 14.,
                self.inner if self.kind=='spiral' else 4., self.turns if self.kind=='spiral' else 1.5)

    def parameters(self):
        result = dict(kind=self.kind, grid=[self.size]*2, area=self.area)
        if self.kind!='two_patches': result['radius'] = self.radius
        if self.kind=='spiral': result.update(inner_radius=self.inner, turns=self.turns)
        return result


@dataclass
class CheckedMask:
    mask: object = None
    geometry: dict = None
    error: str = ''

    @property
    def valid(self): return self.mask is not None


class ShapeFamily:
    def __init__(self, kind, size, radius, inner, turns):
        dimensions([size,size])
        experiment_imports()
        import resource_geometry as native
        self.native, self.kind, self.size = native, kind, size
        self.spec = generator_spec(kind, (size,size), radius, inner, turns)
        native.validate_layout(self.spec)
        xs, ys = np.mgrid[:size,:size]
        self.field = None
        self.bounds = {'grid interior': (size-2)**2}
        edge = (xs==0)|(ys==0)|(xs==size-1)|(ys==size-1)
        if kind=='spiral':
            self.field = native._spiral_field(xs,ys,*self.spec['center'],self.spec)
            order = self.field['order']
            widths = 2*np.sqrt(self.field['distance_squared'].ravel()[order])
            self.bounds['spiral spacing'] = int(np.count_nonzero(widths < self.field['pitch']*.8))
        elif kind=='ring':
            order = native._ring_order(xs,ys,self.spec)
        else:
            first, second = native._patch_orders(xs,ys,self.spec)
            order = np.empty(first.size*2, dtype=first.dtype)
            order[::2], order[1::2] = second, first  # n//2, n-n//2
            seen = np.zeros(size*size,bool)
            for index,position in enumerate(order):
                if seen[position]: break
                seen[position] = True
            self.bounds['patch overlap'] = index
        self.bounds['grid edge'] = int(np.flatnonzero(edge.ravel()[order])[0])
        self.upper = min(self.bounds.values())
        self.checked = OrderedDict()
        self.choice_cache = None

    def check(self, count):
        if count in self.checked:
            self.checked.move_to_end(count)
            return self.checked[count]
        import torch
        try:
            if type(count) is not int or not 1<=count<=self.size**2:
                raise ValueError('Area must be a whole cell count within the grid')
            reference = torch.zeros((self.size,self.size),dtype=torch.float32)
            reference.view(-1)[:count] = 1
            mask, _, metadata = self.native.rearrange_ribbon(reference,torch.zeros_like(reference),self.spec,
                prepared_spiral=self.field)
            array = mask.numpy().astype(bool)
            array.flags.writeable = False
            result = CheckedMask(array,metadata)
        except ValueError as error:
            result = CheckedMask(error=str(error))
        self.checked[count] = result
        while len(self.checked)>64: self.checked.popitem(last=False)
        return result

    def choices(self, cancelled):
        if self.choice_cache is not None: return self.choice_cache
        # A fixed work budget, independent of grid area. These are samples;
        # topology may reject any intervening count or all sampled counts.
        probes = set(map(int,np.linspace(1,max(1,self.upper),17)))
        probes.update((1,2,180,200))
        probes.update(range(max(1,self.upper-15),self.upper+1))
        valid = []
        for count in sorted(probes):
            if cancelled(): return None
            if 1<=count<=self.upper and self.check(count).valid: valid.append(count)
        self.choice_cache = tuple(valid)
        return self.choice_cache

    def details(self, request):
        details = {'parameters':request.parameters(), 'necessary_area_bounds':self.bounds,
            'preliminary_area_upper':self.upper, 'slider_choices':'Individually backend-validated samples; intervening areas can be invalid.'}
        if self.field is not None:
            order = self.field['order']
            width = (float(2*np.sqrt(self.field['distance_squared'].ravel()[order[request.area-1]]))
                     if 1<=request.area<=len(order) else None)
            details.update(pitch=self.field['pitch'], requested_implied_thickness=width,
                           strict_thickness_limit=.8*self.field['pitch'], arc_length=self.field['arc_length'])
        return details


@lru_cache(maxsize=4)
def family(kind,size,radius,inner,turns):
    return ShapeFamily(kind,size,radius,inner,turns)


def analyze(request, cancelled=lambda:False):
    if cancelled(): return None
    profile = family(*request.family())
    if cancelled(): return None
    checked = profile.check(request.area)
    choices = profile.choices(cancelled)
    if choices is None: return None
    if checked.valid: choices = tuple(sorted(set(choices)|{request.area}))
    lower = [count for count in choices if count<=request.area]
    fitted = max(lower) if lower else (min(choices,key=lambda count:abs(count-request.area)) if choices else None)
    details = profile.details(request)
    details['maximum_validated_area'] = max(choices) if choices else None
    details['maximum_is_proven'] = bool(choices and max(choices)>=max(1,profile.upper-15))
    unavailable = profile.field is not None and details['requested_implied_thickness'] is None
    if profile.field is not None and not unavailable:
        width = max(1.,details['requested_implied_thickness'])
        clearance = width/2
        radial_spacing = request.turns*width/.8
        outer_low = request.inner+radial_spacing
        inner_high = request.radius-radial_spacing
        turns_high = .8*(request.radius-request.inner)/width
    else:
        clearance, outer_low, inner_high, turns_high = .5,.1,request.radius-.1,1.
    edge_clearance = request.size/2-2
    guides = dict(radius=(max(.1,outer_low),edge_clearance-clearance),
                  inner=(.1,inner_high),turns=(.05,turns_high))
    if unavailable: guides = {key:(0.,0.) for key in guides}
    # Editing guides are deliberately separate from exact validation. Exact
    # entries outside a guide still reach the authoritative native checker.
    details['parameter_guides'] = guides
    details['guide_basis'] = 'Current implied width (at least one cell), interior clearance and 80% pitch rule; recomputed after edits. Not feasibility intervals.'
    return dict(request=request, checked=checked, choices=choices, fit=fitted,
                upper=profile.upper, guides=guides, details=details)


def concise_error(report):
    request = report['request']
    if report['fit'] is None:
        return 'Requested area is invalid. No checked recovery size was found; adjust geometry or enter another area.'
    if request.area>report['upper']:
        bounds=report['details']['necessary_area_bounds']
        cause=min(bounds,key=bounds.get)
        return f'{request.area} cells exceeds the {cause} limit of {report["upper"]}. Use Fit area to shape.'
    error=report['checked'].error
    if 'coils too close' in error: return 'Spiral coils overlap at this area. Use Fit area to shape.'
    if 'component' in error: return 'This area fails the shape connectivity check. Choose a validated area or Fit area to shape.'
    if 'boundary' in error: return 'Shape reaches the grid edge. Reduce area or radius.'
    return error
