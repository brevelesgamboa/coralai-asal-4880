"""Presentation and draft policies. Scientific loaders and validators stay authoritative."""
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import tkinter as tk
from tkinter import ttk

from scripts.coralai_atlas import demo_spec, LEGACY_GALLERIES
from scripts.coralai_workbench import read_json, STUDY, ORIGINAL_ARCHIVE


@dataclass(frozen=True)
class SearchCapability:
    backend: str
    bounds: dict
    target: bool = False
    grid: bool = False
    note: str = ''
    title: str = ''


SEEDS = dict(optimizer_seed=(0, 2**32-1), simulation_seed=(0, 2**32-1))
# Bounds mirror validate_budget / supervised_plan / temporal_plan. Final plans
# still pass those validators, including coupled budgets and reserved seeds.
SEARCH_CAPABILITIES = {
    'JAX controller atlas': SearchCapability('jax', dict(pop_size=(2,128), n_child=(1,32),
        n_iters=(0,1000), rollout_steps=(1,4096), **SEEDS), grid=True,
        note='JAX prototype. Scoring images: 224 x 224 pixels.', title='JAX world gallery'),
    'Original configuration atlas': SearchCapability('original', dict(pop_size=(2,32),
        n_child=(1,8), n_iters=(0,10), **SEEDS),
        note='Original Coralai: 48 x 48 cells, 200 updates, at most 64 evaluations. Movement: interval 10..60 updates, distance 1..8 cells.', title='Original Coralai world gallery'),
    'Original supervised target search': SearchCapability('original',
        dict(pop_size=(4,16), n_iters=(1,10), **(SEEDS | {'simulation_seed': (0,2**32-2)})), target=True,
        note='Text-guided search inherits simulation grid and duration. Two adjacent development seeds; varies radiate interval and infrastructure decay.', title='Text-guided search'),
    'Original temporal-novelty search': SearchCapability('original',
        dict(pop_size=(4,16), n_iters=(1,10), **SEEDS),
        note='Original Coralai: 200-update capture schedule, one development seed. Movement: interval 10..60 updates, distance 1..8 cells.', title='Temporal-novelty search'),
}


class ModeDrafts:
    """Keep raw entry buffers, including incomplete edits, separately per mode."""
    def __init__(self):
        self.mode = 'JAX controller atlas'
        self.saved = {}

    def switch(self, mode, spec, texts, profile):
        self.saved[self.mode] = deepcopy((spec, texts, profile))
        self.mode = mode
        return deepcopy(self.saved.get(mode, (demo_spec(SEARCH_CAPABILITIES[mode].backend), {}, 'Small development demo')))


class Draft:
    def __init__(self, value): self.accept(value)
    def accept(self, value): self.baseline = deepcopy(value)
    def dirty(self, value): return self.baseline != value


def protect_draft(parent, name, save, ask=None):
    """One explicit Save / Discard / Cancel policy for all draft replacements."""
    if ask is None:
        result = ['cancel']
        previous_grab = parent.grab_current()
        window = tk.Toplevel(parent)
        window.title('Unsaved changes')
        window.transient(parent.winfo_toplevel())
        ttk.Label(window, text=f'Save changes to {name}?', padding=16).pack()
        row = ttk.Frame(window, padding=8); row.pack(fill='x')
        def choose(value): result[0] = value; window.destroy()
        for label, value in [('Save','save'), ('Discard','discard'), ('Cancel','cancel')]:
            ttk.Button(row, text=label, command=lambda v=value: choose(v)).pack(side='left', padx=4)
        window.protocol('WM_DELETE_WINDOW', lambda: choose('cancel'))
        try:
            window.wait_visibility()
            window.grab_set()
            window.focus_set()
            window.wait_window()
        except tk.TclError:
            if window.winfo_exists():raise
        finally:
            if window.winfo_exists():window.destroy()
            if previous_grab is not None and previous_grab.winfo_exists():previous_grab.grab_set()
        decision = result[0]
    else:
        decision = ask()
    if decision == 'save':
        if save() is None: return False
        return True
    return decision == 'discard'


def design_snapshot(design, fields, locked):
    def value(field):
        try: return field.model.parse(field.variable.get())
        except ValueError: return ('draft', field.variable.get())
    values = {key:value(field) for key,field in fields.items()}
    settings = deepcopy(design.settings)
    for field, key in [('interval','shift_interval'), ('cells','shift_cells'),
                       ('reverse','reverse_after_update'), ('rate','inject_rate')]:
        if field in values: settings[key] = values[field]
    return (values.get('name',design.name), hashlib.sha256(design.capacity.tobytes()).hexdigest(),
            json.dumps(settings, sort_keys=True), tuple(values.items()), locked)


def example_name(preset):
    if preset.label == 'Handmade': return 'Handmade  [Selected by text-guided search]'
    if preset.label.startswith('Original smoke archive '): return f'Integration test world {int(preset.label.rsplit(" ",1)[1])}'
    return preset.label.replace('Archive ', 'World ').replace('Food:', 'Food shape:')


def example_group(index):
    if 9 <= index <= 12: return 'Food shapes | Week 14 | 2026-12-02'
    if index >= 13: return 'Developer / integration checks | Week 14 | 2026-12-05'
    return 'Shared three-mode study | Week 14 | 2026-12-05 | Original Coralai'


def world_name(entry):
    options = (entry.config or {}).get('env_options') or {}
    detail = f" | food every {options['shift_interval']} updates, {options.get('shift_cells',1)} cells" if 'shift_interval' in options else ''
    return f'World {entry.row+1}' + (f' (selection {entry.identity})' if entry.config else '') + detail


def gallery_presentation(atlas):
    """Verified date labels stay distinct from execution timestamps and identity."""
    if atlas.directory == STUDY:
        return ('Week 14 | 2026-12-05 | Original Coralai', 'Shared three-mode study', None)
    if atlas.directory == ORIGINAL_ARCHIVE:
        return ('Developer / integration checks', 'Original Coralai illumination | Week 14 | 2026-12-05', None)
    if atlas.kind == 'legacy':
        return ('Saved JAX world galleries | Undated',
                f'Gallery {atlas.directory.name.removeprefix("test")} | JAX | {LEGACY_GALLERIES[atlas.directory.name]} worlds', None)
    plan_path = atlas.directory.parent / 'plan.json'
    if plan_path.is_file():
        plan = read_json(plan_path); spec = plan.get('spec', {})
        settings = json.dumps(spec, sort_keys=True)
        group = (f"{atlas.backend.upper()} | {spec.get('grid','?')} cells | {spec.get('rollout_steps','?')} updates | "
                 f"{spec.get('pop_size','?')} worlds, {spec.get('n_child','?')} children, {spec.get('n_iters','?')} iterations | "
                 f"seeds {spec.get('optimizer_seed','?')}/{spec.get('simulation_seed','?')}")
        # The directory timestamp is written by the GUI job launcher in UTC.
        raw = atlas.directory.parent.name.split('_')[0]
        date = f'{raw[:4]}-{raw[4:6]}-{raw[6:8]} {raw[9:11]}:{raw[11:13]}:{raw[13:15]} UTC' if len(raw)==15 and raw[8]=='T' else 'Date unrecorded'
        status = read_json(atlas.directory/'meta.json').get('status','recorded')
        return ('Workbench world galleries', date+' | '+status, (settings, group))
    label = 'JAX validation | 2026-11-27 | week unrecorded' if atlas.directory.name=='seed0_eval42_20261127' else f'{atlas.backend.upper()} validation | date and week unrecorded'
    return ('Developer / integration checks', label, None)


def simulation_name(run):
    options = run.get('config', {}).get('env_options') or {}
    shape = (options.get('resource_layout') or {}).get('kind', 'food ribbon')
    if options.get('food_design'):
        try:
            shape = read_json(Path(options['food_design']['spec_file']))['name']
        except (OSError, ValueError, KeyError): shape = 'Custom food'
    return f"{shape} | seed {run['seed']} | {run['shape']} x {run['shape']} | {run['status']} ({run['completed_updates']}/{run['steps']})"
