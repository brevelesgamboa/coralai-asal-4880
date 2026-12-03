"""Pair archived temporal embeddings with their own hash-bound captures; never simulate.

Lower ASAL loss means more image novelty. Snapshot XOR and endpoint genome
switches miss transient events; they must never be labeled event churn.
"""

import argparse
from collections import Counter
import copy
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.analysis_stats import average_ranks, spearman_rho  # noqa: E402
from scripts.analyze_novelty_sampling import LOSS_TOLERANCE, oe_loss  # noqa: E402
from scripts.clip_scoring import load_clip_image  # noqa: E402
from scripts.food_movement_records import expected_captures, validate_run_identity  # noqa: E402
from scripts.measure_behavior_change import load_frame, per_update_event_rates, read_cell_events  # noqa: E402
from scripts.temporal_robustness import aggregate_losses, change_summary, validate_seed_plan  # noqa: E402
from external.coralai.coralai.provenance import effective_configuration  # noqa: E402
from substrates.coralai import render_state  # noqa: E402


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text())


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def object_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def write_csv(path, rows):
    with Path(path).open('w', newline='') as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader()
            writer.writerows(rows)


def executions(root):
    """Enumerate every proposal execution (including repeated configs), plus controls."""
    settings, base = read_json(root / 'search_settings.json'), read_json(root / 'base_config.json')
    validate_seed_plan(settings['simulation_seed'], settings['search_seeds'],
                       settings['comparison_seeds'], settings['spread_penalty'])
    with (root / 'candidates.csv').open() as stream:
        candidates = list(csv.DictReader(stream))
    require(len({r['id'] for r in candidates}) == len(candidates), 'Duplicate candidate IDs')
    selection = read_json(root / 'selection.json')
    selected = selection['selected_id']
    require(selection['search_seeds'] == settings['search_seeds'], 'Selection seed plan differs')
    require(selection['spread_penalty'] == settings['spread_penalty'], 'Selection penalty differs')
    require(selected in {'hand', *[r['id'] for r in candidates]}, 'Unknown selected execution')
    sampled = copy.deepcopy(base)
    interval = int(np.gcd.reduce(settings['sampled_updates']))
    sampled.update(screenshot_interval=interval, max_screenshots=base['steps'] // interval + 1)
    specs = []

    def add(group, identity, role, config, seeds, directory):
        for index, seed in enumerate(seeds):
            cfg = copy.deepcopy(config)
            cfg['seed'] = seed
            relative = directory if index == 0 else directory / f'seed_{seed}'
            specs.append({'execution': relative.as_posix(), 'group': group, 'candidate': identity,
                          'role': role, 'seed': seed, 'config': cfg})

    fixed = copy.deepcopy(base)
    fixed['env_options']['shift_interval'] = 0
    add('exploratory_context', 'fixed', 'context', fixed, settings['search_seeds'][:1], Path('fixed'))
    for index, seed in enumerate(settings['search_seeds']):
        cfg = copy.deepcopy(base if index == 0 else sampled)
        cfg['seed'] = seed
        specs.append({'execution': 'hand' if index == 0 else f'hand/seed_{seed}',
                      'group': 'search_selection', 'candidate': 'hand', 'role': 'baseline', 'seed': seed, 'config': cfg})
    for row in candidates:
        cfg = copy.deepcopy(sampled)
        for name in settings['parameters']:
            cfg['env_options'][name] = int(row[name])
        add('search_selection', row['id'], 'selected' if row['id'] == selected else 'proposal',
            cfg, settings['search_seeds'], Path('candidates') / row['id'])
    if selected != 'hand':
        for seed in settings['comparison_seeds']:
            for role, config in (('baseline', sampled), ('selected', read_json(root / 'selected_config.json'))):
                cfg = copy.deepcopy(config)
                cfg['seed'] = seed
                label = 'hand' if role == 'baseline' else 'selected'
                specs.append({'execution': f'heldout/seed_{seed}/{label}', 'group': 'heldout',
                              'candidate': 'hand' if role == 'baseline' else selected,
                              'role': role, 'seed': seed, 'config': cfg})
    return specs, settings, selection


def event_window(events, start, end):
    """Use completed updates (start, end], matching the two captured states.

    This is the existing direct measure: mean of per-update rates, NOT a ratio
    of interval totals. Phase replacements can exceed endpoint genome switches.
    """
    mask = (events['update'] > start) & (events['update'] <= end)
    require(end > start and np.array_equal(events['update'][mask], np.arange(start + 1, end + 1)),
            f'Events do not cover ({start}, {end}]')
    churn, replacement = per_update_event_rates(events)
    return {'event_churn_rate': float(np.mean(churn[mask])),
            'event_replacement_rate': float(np.mean(replacement[mask])),
            'event_gains': int(events['gains'][mask].sum()), 'event_losses': int(events['losses'][mask].sum()),
            'event_replacements': int(events['replacements'][mask].sum())}


def paired_measurements(states, embeddings, updates, events=None):
    """All direct summaries use scored frames only: update zero is excluded.

    Closest-prior rows use the actual earlier frame selected by the ASAL loss,
    not necessarily the adjacent frame. Overlapping intervals are not replicates.
    """
    require(len(states) == len(embeddings) == len(updates) >= 3, 'Frame/embedding alignment differs')
    require(list(updates) == sorted(set(updates)), 'Updates must be strictly increasing')
    genomes = [np.asarray(s)[0, 13] for s in states]
    occupied = [g >= 0 for g in genomes]
    require(all(g.shape == genomes[0].shape for g in genomes), 'Snapshot shapes differ')
    similarities = np.asarray(embeddings, dtype=float) @ np.asarray(embeddings, dtype=float).T
    intervals = []
    for end in range(1, len(updates)):
        for kind, start in (('adjacent', end - 1), ('closest_prior', int(np.argmax(similarities[end, :end])))):
            a, b = occupied[start], occupied[end]
            row = {'kind': kind, 'start_update': updates[start], 'end_update': updates[end],
                   'n_updates': updates[end] - updates[start],
                   'cosine_similarity': float(similarities[end, start]),
                   'asal_row_max': float(max(0, similarities[end, :end].max())),
                   'occupied_before': int(a.sum()), 'occupied_after': int(b.sum()),
                   'occupancy_change': float((a != b).mean()),
                   'endpoint_genome_switch_fraction': float((a & b & (genomes[start] != genomes[end])).mean()),
                   'event_churn_rate': None, 'event_replacement_rate': None,
                   'event_gains': None, 'event_losses': None, 'event_replacements': None}
            if events is not None:
                require(events['before'][updates[start]] == a.sum() and events['after'][updates[end] - 1] == b.sum(),
                        'Events and captured occupancy counts differ')
                row.update(event_window(events, updates[start], updates[end]))
            intervals.append(row)
    direct = change_summary(occupied)
    adjacent = [r for r in intervals if r['kind'] == 'adjacent']
    closest = [r for r in intervals if r['kind'] == 'closest_prior']
    result = {'loss_oe': oe_loss(embeddings),
              'novelty_display': (len(updates) - 1) / len(updates) - oe_loss(embeddings),
              'window_start': updates[0], 'window_end': updates[-1], 'scored_frames': len(updates),
              'snapshot_ongoing_change': direct['ongoing_change'],
              'snapshot_changed_from_first': direct['changed_from_start'],
              'closest_prior_occupancy_change': float(np.mean([r['occupancy_change'] for r in closest])),
              'endpoint_genome_switch_fraction': float(np.mean([r['endpoint_genome_switch_fraction'] for r in adjacent])),
              'event_churn_rate': None, 'event_replacement_rate': None}
    if events is not None:
        rates = event_window(events, updates[0], updates[-1])
        result.update({k: rates[k] for k in ('event_churn_rate', 'event_replacement_rate')})
    return result, intervals


def validate_execution(root, spec, settings, raw_root=None):
    """Binding is via original evaluation bytes + captured-state/image hashes.

    Matching configuration and seed alone NEVER admits another execution.
    raw_root, if given, is an explicit relocation of the original result tree.
    """
    directory = root / spec['execution']
    score = read_json(directory / 'scores.json')
    raw_evaluation = (Path(raw_root) / spec['execution']) if raw_root else Path(score['run']).parent
    run = raw_evaluation / 'run'
    require(raw_root is not None or run == Path(score['run']), 'Unrecognized run path')
    require(sha256(directory / 'embeddings.npy') == sha256(raw_evaluation / 'embeddings.npy'),
            'Embedding bytes differ from the original execution')
    require(read_json(raw_evaluation / 'scores.json') == score, 'Scores differ from the original execution')
    config = read_json(directory / 'effective_config.json')
    require(effective_configuration(config) == effective_configuration(spec['config']), 'Configuration differs from search plan')
    meta = validate_run_identity(run, config)
    manifest = read_json(run / 'reference_compatibility.json')
    contract = manifest['contract']
    require(contract == read_json(raw_evaluation / 'reference_contract.json'), 'Execution contracts differ')
    require(contract['effective_config'] == effective_configuration(config), 'Capture contract configuration differs')
    require(contract['simulator'] == meta['simulator_provenance'], 'Simulator source fingerprint differs')
    require(contract['scoring']['view'] == settings['scoring_view'] == 'occupancy', 'Only occupancy scoring is supported')
    scorer = read_json(root / 'scorer.json')
    require(all(contract['scoring'][key] == scorer[key] for key in ('model', 'revision', 'weights_sha256')),
            'Scorer identity differs')
    for name in ('substrates/coralai.py', 'scripts/clip_scoring.py', 'foundation_models/clip.py', 'asal_metrics.py'):
        require(sha256(ROOT / name) == contract['scoring']['implementation_sha256'][name],
                f'Historical scoring/preprocessing implementation differs: {name}')
    updates = settings['sampled_updates']
    require(contract['sampled_updates'] == updates and not contract['initial_update_scored'], 'Sampling contract differs')
    require(updates == sorted(set(updates)) and updates[-1] == config['steps'], 'Scored updates do not include completion')
    require(config.get('frame_state_format', 'pt') == 'pt', 'Expected historical PT captures')
    captures = expected_captures(config['steps'], config['screenshot_interval'])
    files = sorted((run / 'frame_states').glob('update_*.pt'))
    require([p.name for p in files] == [f'update_{u:07d}.pt' for u in captures], 'Capture schedule differs')
    require(not list((run / 'frame_states').glob('update_*.npz')), 'Mixed snapshot formats could select another state')
    measurements = score['measurements']
    require([m['completed_update'] for m in measurements] == [0, *updates], 'Measurement/embedding order differs')
    embedding = np.load(directory / 'embeddings.npy', allow_pickle=False)
    require(embedding.ndim == 2 and len(embedding) == len(updates) and np.isfinite(embedding).all(), 'Invalid embeddings')
    require(np.allclose(np.linalg.norm(embedding, axis=1), 1, atol=1e-4), 'Embeddings not normalized')
    require(abs(oe_loss(embedding) - score['loss_oe']) <= LOSS_TOLERANCE, 'Stored temporal score differs')
    states, resources = {}, {}
    hashes = {'scores.json': sha256(directory / 'scores.json'), 'embeddings.npy': sha256(directory / 'embeddings.npy'),
              'effective_config.json': sha256(directory / 'effective_config.json'),
              'run/meta.json': sha256(run / 'meta.json'), 'run/config.json': sha256(run / 'config.json'),
              'run/reference_compatibility.json': sha256(run / 'reference_compatibility.json')}
    for update in captures:
        # load_frame validates the PT companion's embedded completed_update.
        state = load_frame(run, update)
        require(state.shape == (1, 14, config['shape'], config['shape']) and np.isfinite(state).all(), 'Invalid saved state')
        if update in [0, *updates]:
            states[update] = state
    for measurement in measurements:
        update = measurement['completed_update']
        state_path = run / f'frame_states/update_{update:07d}.pt'
        resource_path = run / f'frame_states/resource_{update:07d}.pt'
        rgb_path = run / f'screenshots/step_{update:07d}.png'
        image_path = raw_evaluation / f'scoring_images/update_{update:07d}.png'
        for path, key in ((state_path, 'state_sha256'), (rgb_path, 'rgb_sha256'), (image_path, 'scoring_image_sha256')):
            require(sha256(path) == measurement[key], f'Capture not from this scored execution: {path}')
            hashes[str(path.relative_to(raw_evaluation))] = measurement[key]
        for path in (state_path, resource_path, rgb_path):
            relative = str(path.relative_to(run))
            require(sha256(path) == manifest['capture_sha256'][relative], f'Capture manifest differs: {path}')
            hashes[str(path.relative_to(raw_evaluation))] = manifest['capture_sha256'][relative]
        state = states[update]
        require(int((state[0, 13] >= 0).sum()) == measurement['occupied_cells'], 'Measured occupancy differs')
        require(np.array_equal(render_state(torch.from_numpy(state), 'occupancy'), load_clip_image(image_path)),
                'Scored pixels differ from exact snapshot occupancy')
        resources[update] = torch.load(resource_path, weights_only=True, map_location='cpu')['capacity'].numpy()
    event_path = run / 'cell_events.csv'
    events = None
    if event_path.exists():
        require(config.get('log_cell_events') is True, 'Unbound events added to a run without event recording')
        events = read_cell_events(event_path, expected_steps=config['steps'])
        hashes['run/cell_events.csv'] = sha256(event_path)
    fingerprint = {'run': str(run.resolve()), 'config_sha256': object_sha(effective_configuration(config)),
                   'contract_sha256': object_sha(contract), 'artifacts': hashes,
                   'stored_loss_oe': score['loss_oe'], 'loss_abs_error': abs(oe_loss(embedding) - score['loss_oe']),
                   'validated_captures': len(captures)}
    return ([states[u] for u in updates], embedding, events, fingerprint, contract,
            [resources[u] for u in updates])


METRICS = ('snapshot_ongoing_change', 'snapshot_changed_from_first',
           'closest_prior_occupancy_change', 'endpoint_genome_switch_fraction',
           'event_churn_rate', 'event_replacement_rate')


def summarize(rows, settings, selection):
    """Seed-stratified descriptive ranks; never count frames as independent runs."""
    correlations = []
    for seed in settings['search_seeds']:
        proposals = [r for r in rows if r['group'] == 'search_selection' and r['candidate'] != 'hand' and r['seed'] == seed]
        if proposals:
            ranks = average_ranks([r['loss_oe'] for r in proposals])
            for row, rank in zip(proposals, ranks):
                row['loss_rank_within_seed'] = float(rank)
            for metric in METRICS:
                usable = [r for r in proposals if r[metric] is not None]
                correlations.append({'seed': seed, 'metric': metric, 'executions': len(usable),
                    'rho_novelty_vs_direct': spearman_rho([r['novelty_display'] for r in usable], [r[metric] for r in usable])})
    world_rows = []
    for candidate in dict.fromkeys(r['candidate'] for r in rows if r['group'] == 'search_selection'):
        group = [r for r in rows if r['group'] == 'search_selection' and r['candidate'] == candidate]
        if sorted(r['seed'] for r in group) != sorted(settings['search_seeds']):
            continue  # Partial panels remain in executions.csv and coverage, never imputed.
        loss = aggregate_losses([r['loss_oe'] for r in group], settings['spread_penalty'])
        world_rows.append({'candidate': candidate, **{k: loss[k] for k in ('mean_loss', 'loss_std', 'selection_loss')},
                           **{m: float(np.mean([r[m] for r in group])) if all(r[m] is not None for r in group) else None for m in METRICS}})
    if world_rows:
        for row, rank in zip(world_rows, average_ranks([r['selection_loss'] for r in world_rows])):
            row['selection_loss_rank'] = float(rank)
        for metric in METRICS:
            usable = [r for r in world_rows if r[metric] is not None]
            if usable:
                for row, rank in zip(usable, average_ranks([-r[metric] for r in usable])):
                    row[f'{metric}_rank'] = float(rank)
    pairs = []
    for group in ('search_selection', 'heldout'):
        for seed in settings['search_seeds'] if group == 'search_selection' else settings['comparison_seeds']:
            hand = next((r for r in rows if r['group'] == group and r['seed'] == seed and r['candidate'] == 'hand'), None)
            chosen = next((r for r in rows if r['group'] == group and r['seed'] == seed and r['candidate'] == selection['selected_id']), None)
            if hand is None or chosen is None:
                continue
            pairs.append({'group': group, 'seed': seed, 'hand_execution': hand['execution'], 'selected_execution': chosen['execution'],
                          'loss_improvement_hand_minus_selected': hand['loss_oe'] - chosen['loss_oe'],
                          **{f'{m}_selected_minus_hand': chosen[m] - hand[m] if chosen[m] is not None and hand[m] is not None else None for m in METRICS}})
    return correlations, world_rows, pairs


def control_sequences(states, resources):
    """Synthetic interventions on saved data; no simulation and no wrapped occupancy."""
    anchor = np.asarray(states[0])
    count, width, height = len(states), *anchor.shape[2:]
    static = [anchor.copy() for _ in states]
    food = []
    for state in states:
        changed = anchor.copy()
        changed[:, 0] = state[:, 0]  # food/energy display varies; occupancy and infrastructure frozen
        food.append(changed)
    # Padding preserves the ENTIRE original pattern, including boundary cells.
    # 112 -> 224 is integer nearest-neighbor scaling, preventing pixel-count aliasing.
    canvas = next((size for size in (56, 112, 224) if size >= max(width, height) + 2 * count), None)
    require(canvas is not None, 'Saved pattern too large for bounded translation control')
    x, y = (canvas - width) // 2, (canvas - height) // 2
    translated = []
    for offset in range(count):
        state = np.zeros((1, 14, canvas, canvas), dtype=anchor.dtype)
        state[:, 13] = -1
        state[:, :, x + offset:x + offset + width, y:y + height] = anchor
        require(int((state[0, 13] >= 0).sum()) == int((anchor[0, 13] >= 0).sum()), 'Translation clipped occupancy')
        translated.append(state)
    return {'identical': static, 'food_display_only': food,
            'padded_identical': [translated[0].copy() for _ in states], 'rigid_translation': translated}, {
                'description': 'Synthetic controls anchored to first scored hand/search-primary frame. Food/energy channel varies with frozen occupancy; companion reserve fields are fingerprinted separately because the binary renderer has no reserve input. Translation pads the whole saved pattern, then uses slice placement; no roll, clipping or wraparound.',
                'canvas': canvas, 'translation_offsets_xy': [[i, 0] for i in range(count)],
                'food_capacity_sha256': [hashlib.sha256(np.asarray(r).tobytes()).hexdigest() for r in resources],
                'food_energy_sha256': [hashlib.sha256(np.asarray(s)[:, 0].tobytes()).hexdigest() for s in food],
                'limitation': 'Food display tests direct leakage only; it does not rule out food movement causing real occupancy changes. Translation sensitivity is descriptive, not automatically an objective defect.'}


def controls(states, resources, anchor_embeddings, settings, scorer_record, output, score_controls=False):
    sequences, description = control_sequences(states, resources)
    images = {name: [render_state(torch.from_numpy(s), 'occupancy') for s in seq] for name, seq in sequences.items()}
    require(all(np.array_equal(a, b) for a, b in zip(images['identical'], images['food_display_only'])), 'Food leaked into occupancy rendering')
    scorer = None
    if score_controls:
        from huggingface_hub import snapshot_download
        from scripts.clip_scoring import ClipScorer
        model = Path(snapshot_download(scorer_record['model'], revision=scorer_record['revision'], local_files_only=True))
        require(sha256(model / 'flax_model.msgpack') == scorer_record['weights_sha256'], 'Cached model weights differ')
        scorer = ClipScorer('cpu', model_path=model)
    scores, arrays = [], {}
    cache = {}
    for name, frames in images.items():
        embedding = []
        for frame in frames:
            digest = hashlib.sha256(frame.tobytes()).hexdigest()
            if scorer is not None and digest not in cache:
                cache[digest] = np.asarray(scorer.image_embeddings([frame]))[0]
            if scorer is not None:
                embedding.append(cache[digest])
        row = {'control': name, 'synthetic': True, 'frames': len(frames),
               'unique_scoring_images': len({hashlib.sha256(f.tobytes()).hexdigest() for f in frames}),
               'occupied_cells': int((sequences[name][0][0, 13] >= 0).sum()),
               'loss_oe': None, 'novelty_display': None,
               **change_summary([s[0, 13] >= 0 for s in sequences[name]])}
        row.pop('per_step_change')
        row.pop('late_change')  # All comparisons use the full scored window.
        if embedding:
            z = np.stack(embedding)
            row.update(loss_oe=oe_loss(z), novelty_display=(len(z) - 1) / len(z) - oe_loss(z))
            arrays[f'{name}_embeddings'] = z
            if name == 'identical':
                error = float(np.max(np.abs(z[0] - anchor_embeddings[0])))
                require(error <= LOSS_TOLERANCE, 'Cached CLIP does not reproduce the saved anchor embedding')
                description['anchor_max_abs_embedding_error'] = error
        arrays[f'{name}_occupancy'] = np.stack([s[0, 13] >= 0 for s in sequences[name]])
        scores.append(row)
    np.savez_compressed(output / 'controls.npz', **arrays)
    write_csv(output / 'controls.csv', scores)
    description.update(model=scorer_record, model_inference=score_controls,
                       preprocessing='Unchanged substrates.coralai.render_state(view=occupancy): genome>=0, transpose, RGB nearest224, float32/255, then unchanged ClipScorer CLIP normalization.',
                       unique_images_embedded=len(cache))
    write_json(output / 'controls.json', description)
    return scores, images


def figures(rows, correlations, pairs, images, control_rows, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), constrained_layout=True)
    for seed in sorted({r['seed'] for r in rows if r['group'] == 'search_selection'}):
        values = [r for r in rows if r['group'] == 'search_selection' and r['candidate'] != 'hand' and r['seed'] == seed]
        for axis, metric in zip(axes[:2], ('snapshot_ongoing_change', 'closest_prior_occupancy_change')):
            axis.scatter([r['novelty_display'] for r in values], [r[metric] for r in values], s=13, alpha=.65, label=f'seed {seed}')
            axis.set(xlabel='Image novelty display (higher = lower loss)', ylabel=metric.replace('_', ' '))
    axes[0].legend(fontsize=8)
    heldout = [r for r in pairs if r['group'] == 'heldout']
    axes[2].axhline(0, color='gray', lw=1)
    axes[2].bar([str(r['seed']) for r in heldout], [r['snapshot_ongoing_change_selected_minus_hand'] for r in heldout])
    axes[2].set(xlabel='Held-out simulation seed', ylabel='Selected − hand snapshot ongoing change')
    fig.suptitle('Same executions; frames summarized within runs; search seeds shown separately')
    fig.savefig(output / 'comparison.png', dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(len(images), 3, figsize=(7, 8), constrained_layout=True)
    for axes_row, (name, frames), result in zip(axes, images.items(), control_rows):
        for axis, index in zip(axes_row, (0, len(frames) // 2, len(frames) - 1)):
            axis.imshow(frames[index]); axis.axis('off'); axis.set_title(f'frame {index + 1}', fontsize=8)
        loss = 'not embedded' if result['loss_oe'] is None else f"loss={result['loss_oe']:.6f}"
        axes_row[0].set_title(f'{name}\n{loss}', fontsize=8)
    fig.suptitle('Synthetic saved-data controls (padded translation has its own static baseline)')
    fig.savefig(output / 'controls.png', dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, default=Path('results/week12/issue37_novelty_multiseed'))
    parser.add_argument('--raw-root', type=Path, help='Explicitly relocated original result tree; never a new execution')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--score-controls', action='store_true', help='Use pinned locally cached CLIP for small synthetic controls; no downloads')
    args = parser.parse_args()
    require(not args.output_dir.exists(), f'Output already exists: {args.output_dir}')
    specs, settings, selection = executions(args.results_dir)
    rows, intervals, coverage, fingerprints, contracts = [], [], [], {}, {}
    anchor = None
    for spec in specs:
        identity = {k: spec[k] for k in ('execution', 'group', 'candidate', 'role', 'seed')}
        try:
            states, embeddings, events, fingerprint, contract, resources = validate_execution(args.results_dir, spec, settings, args.raw_root)
            result, parts = paired_measurements(states, embeddings, settings['sampled_updates'], events)
            rows.append({**identity, **result})
            intervals.extend({**identity, **part} for part in parts)
            fingerprints[spec['execution']] = fingerprint
            contracts[fingerprint['contract_sha256']] = contract
            coverage.append({**identity, 'status': 'eligible_snapshots', 'event_records': events is not None,
                             'detail': '' if events is not None else 'cell_events.csv absent: transient churn and phase replacements unavailable'})
            if spec['execution'] == 'hand':
                anchor = (states, resources, embeddings)
        except (OSError, ValueError, KeyError, TypeError) as error:
            coverage.append({**identity, 'status': 'excluded', 'event_records': False, 'detail': str(error)})
    for row in rows:
        row['loss_rank_within_seed'] = None
    correlations, rankings, pairs = summarize(rows, settings, selection)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for filename, values in (('executions.csv', rows), ('intervals.csv', intervals), ('coverage.csv', coverage),
                             ('rankings.csv', rankings), ('seed_correlations.csv', correlations), ('baseline_selected.csv', pairs)):
        write_csv(args.output_dir / filename, values)
    control_rows, images = ([], {})
    if anchor is not None:
        control_rows, images = controls(*anchor, settings, read_json(args.results_dir / 'scorer.json'), args.output_dir, args.score_controls)
        figures(rows, correlations, pairs, images, control_rows, args.output_dir)
    source_files = ('scripts/compare_temporal_direct.py', 'scripts/analysis_stats.py', 'scripts/food_movement_records.py',
                    'scripts/measure_behavior_change.py', 'scripts/analyze_novelty_sampling.py', 'scripts/temporal_robustness.py',
                    'substrates/coralai.py', 'scripts/clip_scoring.py', 'foundation_models/clip.py', 'asal_metrics.py')
    provenance = read_json(args.results_dir / 'execution.json')
    write_json(args.output_dir / 'fingerprints.json', {'historical_execution': provenance,
        'analysis_source_sha256': {name: sha256(ROOT / name) for name in source_files},
        'search_inputs_sha256': {name: sha256(args.results_dir / name) for name in
            ('execution.json', 'base_config.json', 'search_settings.json', 'selection.json', 'candidates.csv', 'selected_config.json', 'scorer.json')},
        'executions': fingerprints, 'contracts': contracts, 'command_argv': sys.argv})
    summary = {'expected_executions': len(specs), 'eligible_executions': len(rows),
        'coverage_by_group': dict(Counter(r['group'] for r in rows)), 'with_event_records': sum(r['event_records'] for r in coverage),
        'validation': {'max_abs_loss_reproduction_error': max((f['loss_abs_error'] for f in fingerprints.values()), default=None),
                       'capture_timestamps_checked': sum(f['validated_captures'] for f in fingerprints.values()),
                       'scored_frame_pairs': len(rows) * len(settings['sampled_updates']),
                       'excluded_executions': len(specs) - len(rows)},
        'scored_updates': settings['sampled_updates'], 'analysis_window': [settings['sampled_updates'][0], settings['sampled_updates'][-1]],
        'selected_id': selection['selected_id'], 'controls_scored': args.score_controls and anchor is not None,
        'direction': 'Lower ASAL loss = greater image novelty; novelty_display=(T-1)/T-loss. Direct change has no usefulness direction.',
        'definitions': 'Snapshot ongoing/first-to-final change reuse change_summary on scored frames only. No late-only summary is compared with a full-window image loss. Endpoint genome switches require occupancy at both ends and differ from phase replacement events. Closest-prior intervals follow the actual ASAL match; masked negative cosines are floored at zero. Events average per-update rates over (start,end].',
        'statistics': 'Descriptive Spearman ranks within each search seed over ALL proposals; repeated configurations are retained as separate executions. Frames and overlapping intervals are not replicates. Rankings aggregate balanced candidates equally over search seeds; selection_loss retains mean+penalty*sampleSD. No pooled-frame p-values or independence claims.',
        'mean_seed_rho': {m: float(np.mean([r['rho_novelty_vs_direct'] for r in correlations if r['metric'] == m and r['rho_novelty_vs_direct'] is not None]))
                          if any(r['metric'] == m and r['rho_novelty_vs_direct'] is not None for r in correlations) else None for m in METRICS},
        'balanced_selection_statistic_rho': {m: spearman_rho(
            [-r['selection_loss'] for r in rankings if r['candidate'] != 'hand' and r[m] is not None],
            [r[m] for r in rankings if r['candidate'] != 'hand' and r[m] is not None]) for m in METRICS},
        'baseline_selected_mean_differences': {group: {k: float(np.mean([r[k] for r in pairs if r['group'] == group]))
            if all(r[k] is not None for r in pairs if r['group'] == group) else None for k in pairs[0] if k.endswith('_hand') or k == 'loss_improvement_hand_minus_selected'}
            for group in dict.fromkeys(r['group'] for r in pairs)} if pairs else {},
        'limitations': ['No transient event rates can be recovered from sparse captures. Missing event files are not zero rates.',
                       'First-to-final XOR measures endpoint displacement, not continuous persistence or behavioral usefulness.',
                       'Three shared search seeds and adaptive/repeated candidates limit generalization. Held-out results are kept separate.',
                       'Food display invariance excludes direct rendering leakage only; real environmental effects remain possible.'],
        'additional_recording': {'necessary_for': 'Transient churn and phase genome replacements aligned to image intervals',
            'minimum': 'Fresh hand and selected executions on the same three held-out seeds, 200 updates each, with log_cell_events=true. Recompute embeddings on those executions; never attach them to old embeddings. Retain config/meta, completed_update, per-update occupied_before/after, net_gains/losses, every phase *_replacements, timestamped frame/resource captures, and state/image/embedding/source/model hashes.',
            'note': 'Existing trail checkpoint restore cannot provide the missing historical events. No replay or simulation was run here.'}}
    write_json(args.output_dir / 'summary.json', summary)
    print(json.dumps({k: summary[k] for k in ('expected_executions', 'eligible_executions', 'coverage_by_group', 'with_event_records', 'mean_seed_rho')}, indent=2))
    print('Saved', args.output_dir)


if __name__ == '__main__':
    main()
