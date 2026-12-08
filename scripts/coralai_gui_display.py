"""Derived display artifacts from identified saved states, never from scoring PNGs."""
from pathlib import Path
import uuid
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scripts.coralai_workbench import ROOT, RAW, read_json, digest, atomic_json
from scripts.coralai_portability import image_font, resolve_recorded
from scripts.coralai_rendering import (render_genome_rgb, render_colony_hsv_rgb, render_scoring_state,
    render_content_hsv_rgb, rgb_image, GENOME_RGB, COLONY_HSV_RGB, CONTENT_HSV_RGB)

DISPLAY_LEGEND = 'R energy, G infrastructure, B local controller ID; per-channel min/max normalization.'
HSV_DISPLAY_LEGEND = ('Colony colors: controller-ID hue, infrastructure brightness, energy glow. '
                      'Background tint uses cell energy and infrastructure.')
CONTENT_DISPLAY_LEGEND = ('Controller-content hue; infrastructure brightness; energy glow. '
                          'Gray occupied cells: content mapping unavailable. No food overlay.')


def saved_run(atlas, entry):
    if atlas.backend != 'original':
        raise ValueError('Original saved-state display requires the original backend')
    if atlas.kind == 'study':
        identity = entry.provenance['recorded_execution_id']
        run = ROOT / f'.cache/shared_three_mode_study_20261205/evaluations/candidates/{identity:06d}/run'
        folder = atlas.directory / f'evaluations/candidates/{identity:06d}'
    else:
        raw = resolve_recorded(atlas.metadata['raw_directory'], relative=atlas.metadata.get('raw_directory_relative'))
        run = raw / f'candidates/{int(entry.identity):06d}/run'
        folder = atlas.directory / f'candidates/{int(entry.identity):06d}'
    raw_manifest = folder/'raw_manifest.json'
    manifest = read_json(atlas.directory/'manifest.json')
    if digest(raw_manifest) != manifest[raw_manifest.relative_to(atlas.directory).as_posix()]:
        raise ValueError('Recorded raw manifest hash mismatch')
    recorded = read_json(raw_manifest)
    identities = {p:h for p,h in recorded['sha256'].items() if p in {'meta.json', 'config.json'}}
    run = resolve_recorded(recorded.get('run', run), relative=recorded.get('run_relative_to_repository'), hashes=identities)
    if not run.is_dir():
        raise ValueError('Matching raw state is unavailable; use the recorded scoring view')
    update = read_json(run/'meta.json')['completed_steps']
    checkpoint = f'checkpoint_{update:07d}/'
    used = {p:h for p,h in recorded['sha256'].items() if p.startswith(checkpoint) or
            p in {f'frame_states/resource_{update:07d}.pt', f'frame_states/resource_{update:07d}.npz'}}
    resolve_recorded(run, hashes=used)
    return run


def derived_display(atlas, entry, mode='minmax', include_data=False):
    import torch
    import pickle
    if mode not in {'minmax', 'hsv', 'content'}:
        raise ValueError(f'Unknown derived display mode: {mode}')
    run = saved_run(atlas, entry)
    meta = read_json(run / 'meta.json')
    update = meta['completed_steps']
    checkpoint = run / f'checkpoint_{update:07d}'
    state_path = checkpoint / 'substrate.pt'
    state = torch.load(state_path, map_location='cpu', weights_only=True)
    if isinstance(state, dict):
        state = state['mem']
    if meta['physics_contract'] != entry.provenance['recorded_physics']:
        raise ValueError('Raw state physics differs from selected recorded entry')
    checkpoint_meta=read_json(checkpoint/'meta.json')
    if (checkpoint_meta['step'] != update or
            checkpoint_meta['git_hash'] != entry.provenance['recorded_source_revision']):
        raise ValueError('Raw checkpoint source or timestamp differs from recorded entry')
    if entry.provenance.get('recorded_seed', entry.config['seed']) != meta['seed']:
        raise ValueError('Raw execution seed differs from selected recorded entry')
    # The selected preview is the final scoring image. Require an exact match,
    # independently of filenames, before calling this a matching saved state.
    if not np.array_equal(np.asarray(rgb_image(render_scoring_state(state))), np.asarray(entry.image())):
        raise ValueError('Raw final state does not match this recorded scoring image')
    mapping = checkpoint / 'population.pkl'
    proof = 'unavailable'
    signatures = None
    if mapping.exists():
        # Only repository-owned checkpoint paths are accepted here. This is the
        # same native population format used by the saved-measurement reader.
        with mapping.open('rb') as stream:
            population = pickle.load(stream)
        n = len(population['weights'])
        ids = state[0, 13].numpy()
        if (population['timestep'] != update or population['genome_keys'] != list(range(n))
                or population['genome_id_semantics'] != 'local_index'
                or np.any(ids[ids >= 0] >= n)):
            raise ValueError('Checkpoint controller registry does not match the saved state')
        proof = {'controller_count': n, 'path': str(mapping), 'sha256': digest(mapping),
                 'meaning': 'local controller IDs; colors do not establish content diversity'}
        if mode == 'content' or include_data:
            from scripts.coralai_secondary import registry
            from external.coralai.coralai.controller_identity import display_architecture
            signatures = registry(population, display_architecture())
    renderer_id = CONTENT_HSV_RGB if mode == 'content' else COLONY_HSV_RGB if mode == 'hsv' else GENOME_RGB
    legend_text = CONTENT_DISPLAY_LEGEND if mode == 'content' else HSV_DISPLAY_LEGEND if mode == 'hsv' else DISPLAY_LEGEND
    rendered = (render_content_hsv_rgb(state, signatures) if mode == 'content' else
                render_colony_hsv_rgb(state) if mode == 'hsv' else render_genome_rgb(state))
    provenance = {
        'operation': 'derived display from saved state; no simulation or inference',
        'backend': 'original', 'atlas': str(atlas.directory), 'entry_id': entry.identity,
        'recorded_execution_id': entry.provenance.get('recorded_execution_id'),
        'source_state': str(state_path), 'source_state_sha256': digest(state_path),
        'recorded_physics': meta['physics_contract'], 'recorded_source_revision': checkpoint_meta['git_hash'],
        'recorded_simulator_provenance': meta['simulator_provenance'],
        'completed_updates': update, 'world_dimensions_wh': list(state.shape[2:]),
        'renderer': renderer_id, 'controller_mapping': proof, 'legend': legend_text}
    if not include_data:return rendered, provenance
    from scripts.coralai_world_view import FrameData
    reserves = None
    resource = run / f'frame_states/resource_{update:07d}.pt'
    if resource.is_file():
        resource_state = torch.load(resource, map_location='cpu', weights_only=True)
    else:
        resource = resource.with_suffix('.npz')
        resource_state = None
        if resource.is_file():
            with np.load(resource, allow_pickle=False) as saved:
                resource_state = {k: saved[k].copy() for k in ('completed_update','capacity')}
    if resource_state is not None:
        if resource_state['completed_update'] != update:
            raise ValueError('Saved food reserve timestamp differs from displayed state')
        reserves = resource_state['capacity']
        provenance['source_food_reserves'] = str(resource)
        provenance['source_food_reserves_sha256'] = digest(resource)
    return rendered, provenance, FrameData(state, reserves, signatures)


def export_display(image, provenance, storage=RAW, path=None):
    storage = Path(storage); storage.mkdir(parents=True, exist_ok=True)
    path = Path(path) if path is not None else storage / f'derived_{uuid.uuid4().hex}.png'
    if path.exists() or path.with_suffix('.json').exists():raise ValueError('Export destination already exists')
    path.parent.mkdir(parents=True,exist_ok=True)
    image.save(path)
    atomic_json(path.with_suffix('.json'), provenance | {'sha256': digest(path), 'export_dimensions_wh': list(image.size)})
    return path


def export_contact_sheet(atlas, storage=RAW, tile=384, columns=8, derived=False, display_mode='minmax', destination=None):
    """Export saved or derived contact sheet + individual PNGs with full provenance."""
    atlas.load()
    storage = Path(storage); storage.mkdir(parents=True, exist_ok=True)
    destination = Path(destination) if destination is not None else storage / f'gallery_{uuid.uuid4().hex}'
    destination.mkdir()
    actual_cols = min(columns, max(1, len(atlas.entries)))
    rows = max(1, (len(atlas.entries) + actual_cols - 1) // actual_cols)
    page = Image.new('RGB', (actual_cols * tile, rows * (tile + 32) + 72), '#101722')
    draw = ImageDraw.Draw(page)
    font = image_font(18)
    derived_mode = bool(derived and atlas.backend == 'original')
    mode_label = (f'derived saved-state {display_mode} color (non-scoring)'
                  if derived_mode else 'saved pixels')
    active_legend = (CONTENT_DISPLAY_LEGEND if display_mode == 'content' else HSV_DISPLAY_LEGEND if display_mode == 'hsv' else DISPLAY_LEGEND) if derived_mode else atlas.legend
    draw.text((12, 8), f'{atlas.label} | {atlas.backend} | {mode_label}', font=font, fill='white')
    draw.text((12, 34), 'Export size enlarges pixels; it adds no simulated detail.', font=font, fill='white')
    records = []
    for index, entry in enumerate(atlas.entries):
        entry_prov = dict(entry.provenance)
        prefix = 'derived_' if derived_mode else ''
        if derived_mode:
            try:
                image, dprov = derived_display(atlas, entry, mode=display_mode)
                entry_prov = {'recorded': entry.provenance, 'derived': dprov}
            except (ValueError, FileNotFoundError) as error:
                image = entry.image()
                entry_prov = {'recorded': entry.provenance, 'derived_unavailable': str(error)}
        else:
            image = entry.image()
        name = f'{prefix}row_{entry.row:04d}_id_{str(entry.identity).replace(":", "_")}.png'
        image.save(destination / name)
        factor = min(tile/image.width, tile/image.height)
        thumb = image.resize((max(1,round(image.width*factor)),max(1,round(image.height*factor))),Image.Resampling.NEAREST)
        x, y = (index % actual_cols) * tile, 72 + (index // actual_cols) * (tile + 32)
        page.paste(thumb, (x + (tile - thumb.width) // 2, y + (tile - thumb.height) // 2))
        draw.text((x + 8, y + tile + 4), str(entry.identity), font=font, fill='white')
        records.append({'entry_id': entry.identity, 'archive_row': entry.row, 'path': name,
                        'sha256': digest(destination / name), 'provenance': entry_prov})
    page.save(destination / 'contact_sheet.png')
    atomic_json(destination / 'export.json', {
        'operation': 'derived saved-state contact sheet; no simulation or inference' if derived_mode
                     else 'saved image export; no simulation or inference',
        'source': str(atlas.directory), 'backend': atlas.backend, 'attribution': atlas.attribution,
        'renderer': active_legend,
        'contact_sheet_dimensions': list(page.size),
        'contact_sheet_sha256': digest(destination / 'contact_sheet.png'), 'entries': records})
    return destination
