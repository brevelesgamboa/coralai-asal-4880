"""Validate and summarize the six authorized fresh temporal/event recordings.

Read-only with respect to recordings. No simulation, search or model inference.
All compared event rates use completed updates (20, 200], exactly the scored
frame window; intervals are repeated observations within six executions.
"""

import argparse
import copy
import csv
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.compare_temporal_direct import (event_window, load_frame, paired_measurements,  # noqa: E402
    read_json, require, sha256, validate_execution, write_csv, write_json)
from scripts.measure_behavior_change import read_cell_events  # noqa: E402
from external.coralai.experiments.coral_dev.cell_events import CellEvents  # noqa: E402

PHASES = CellEvents.phases


def validate_events(path, steps, cells):
    """Require the actual recorded boundary-counter schema, not inferred types."""
    with Path(path).open() as stream:
        reader = csv.DictReader(stream)
        fields, rows = reader.fieldnames, list(reader)
    expected = {'completed_update', 'occupied_before', 'occupied_after', 'net_gains', 'net_losses'} | {
        f'{phase}_{kind}' for phase in PHASES for kind in ('gains', 'losses', 'replacements')}
    require(fields is not None and len(fields) == len(expected) and set(fields) == expected, 'Event schema differs')
    values = [{key: int(value) for key, value in row.items()} for row in rows]
    for row in values:
        require(all(value >= 0 for value in row.values()), 'Negative event counter')
        before, after = row['occupied_before'], row['occupied_after']
        require(max(before, after) <= cells, 'Occupied count exceeds grid')
        require(row['net_gains'] <= cells - before and row['net_losses'] <= before, 'Impossible net event count')
        require(sum(row[f'{p}_gains'] - row[f'{p}_losses'] for p in PHASES) == after - before,
                'Phase occupancy balance differs')
    events = read_cell_events(path, expected_steps=steps)
    return events, values


def window_totals(records, start, end):
    rows = [r for r in records if start < r['completed_update'] <= end]
    require([r['completed_update'] for r in rows] == list(range(start + 1, end + 1)), 'Event window incomplete')
    return {f'{p}_{kind}': sum(r[f'{p}_{kind}'] for r in rows) for p in PHASES
            for kind in ('gains', 'losses', 'replacements')}


def gain_loss_rates(events, start, end):
    mask = (events['update'] > start) & (events['update'] <= end)
    require(np.array_equal(events['update'][mask], np.arange(start + 1, end + 1)), 'Event rate window incomplete')
    before = np.maximum(events['before'][mask], 1)
    return {'event_gain_rate': float(np.mean(events['gains'][mask] / before)),
            'event_loss_rate': float(np.mean(events['losses'][mask] / before))}


def pair_results(rows, seeds):
    """One paired difference per simulation seed. No frame-level p-values."""
    pairs = []
    metrics = ('event_churn_rate', 'event_gain_rate', 'event_loss_rate', 'event_replacement_rate',
               'event_gains', 'event_losses', 'event_replacements',
               'snapshot_ongoing_change', 'snapshot_changed_from_first', 'closest_prior_occupancy_change')
    for seed in seeds:
        pair = {role: [r for r in rows if r['seed'] == seed and r['role'] == role] for role in ('hand', 'selected')}
        require(all(len(value) == 1 for value in pair.values()), f'Need exactly one complete pair for seed {seed}')
        hand, selected = pair['hand'][0], pair['selected'][0]
        require((hand['window_start'], hand['window_end']) == (selected['window_start'], selected['window_end']),
                'Paired windows differ')
        result = {'seed': seed, 'hand_loss_oe': hand['loss_oe'], 'selected_loss_oe': selected['loss_oe'],
                  'image_novelty_gain': hand['loss_oe'] - selected['loss_oe']}
        for metric in metrics:
            result.update({f'hand_{metric}': hand[metric], f'selected_{metric}': selected[metric],
                           f'difference_{metric}': selected[metric] - hand[metric]})
        pairs.append(result)
    return pairs


def check_interval_counts(parts, cells):
    """Net flips across updates bound endpoint XOR; repeated flips can cancel."""
    for part in parts:
        endpoint = int(round(part['occupancy_change'] * cells))
        flips = part['event_gains'] + part['event_losses']
        require(flips >= endpoint, 'Event counts cannot explain captured occupancy change')
        part.update(snapshot_endpoint_flips=endpoint, event_net_flips=flips,
                    net_flips_exceeding_endpoint_difference=flips - endpoint)


def export_execution(raw, spec, target, fingerprint):
    """Keep compact reviewable counters/embeddings and all native genome maps."""
    directory = raw / spec['execution']
    run = directory / 'run'
    target.mkdir(parents=True, exist_ok=False)
    copied = {}
    for source, name in ((directory / 'input_config.json', 'input_config.json'),
                         (directory / 'effective_config.json', 'effective_config.json'),
                         (directory / 'embeddings.npy', 'embeddings.npy'), (directory / 'scores.json', 'scores.json'),
                         (directory / 'reference_contract.json', 'reference_contract.json'),
                         (directory / 'command.json', 'command.json'), (directory / 'simulation.txt', 'simulation.txt'),
                         (run / 'meta.json', 'meta.json'), (run / 'cell_events.csv', 'cell_events.csv'),
                         (run / 'reference_compatibility.json', 'reference_compatibility.json')):
        shutil.copyfile(source, target / name)
        copied[name] = sha256(target / name)
        require(copied[name] == sha256(source), 'Exported artifact differs')
    score = read_json(directory / 'scores.json')
    captures = []
    for index, item in enumerate(score['measurements']):
        update = item['completed_update']
        captures.append({**item, 'embedding_index': index - 1 if index else None,
                         'resource_sha256': sha256(run / f'frame_states/resource_{update:07d}.pt')})
    write_csv(target / 'capture_metadata.csv', captures)
    updates = [r['completed_update'] for r in captures]
    np.savez_compressed(target / 'genome_frames.npz', completed_updates=np.asarray(updates),
                        genomes=np.stack([load_frame(run, u)[0, 13] for u in updates]))
    for name in ('capture_metadata.csv', 'genome_frames.npz'):
        copied[name] = sha256(target / name)
    return {'raw_execution_fingerprint': fingerprint, 'compact_artifact_sha256': copied}


def figures(rows, intervals, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    seeds = sorted({r['seed'] for r in rows})
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.5), constrained_layout=True)
    for axis, metric, label in zip(axes, ('novelty_display', 'event_churn_rate', 'event_replacement_rate', 'snapshot_changed_from_first'),
                                   ('Image novelty (higher = lower loss)', 'Per-update occupancy turnover',
                                    'Phase genome replacement rate', 'First-to-final occupancy XOR')):
        for index, seed in enumerate(seeds):
            values = {r['role']: r[metric] for r in rows if r['seed'] == seed}
            axis.plot([index - .12, index + .12], [values['hand'], values['selected']], color='gray', lw=1)
            axis.scatter(index - .12, values['hand'], color='tab:blue', label='hand' if index == 0 else None)
            axis.scatter(index + .12, values['selected'], color='tab:orange', label='selected' if index == 0 else None)
        axis.set(xticks=range(len(seeds)), xticklabels=[str(s) for s in seeds], xlabel='Previously evaluated seed', title=label)
        axis.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle('Fresh paired executions; common scored window 20–200; no optimization')
    fig.savefig(output / 'paired_metrics.png', dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(3, 3, figsize=(12, 8), constrained_layout=True)
    for column, seed in enumerate(seeds):
        for role in ('hand', 'selected'):
            parts = [p for p in intervals if p['seed'] == seed and p['role'] == role and p['kind'] == 'adjacent']
            updates = [r['end_update'] for r in parts]
            for axis, metric in zip(axes[:, column], ('asal_row_max', 'event_churn_rate', 'event_replacement_rate')):
                values = [1 - r[metric] if metric == 'asal_row_max' else r[metric] for r in parts]
                axis.plot(updates, values, marker='.', label=role)
                axis.grid(alpha=.2)
            axes[0, column].set_title(f'Seed {seed}')
            axes[-1, column].set_xlabel('Completed update at interval end')
    axes[0, 0].set_ylabel('1 − max cosine to ANY earlier frame')
    axes[1, 0].set_ylabel('Adjacent-interval event churn')
    axes[2, 0].set_ylabel('Adjacent-interval replacement rate')
    axes[0, 0].legend()
    fig.suptitle('Within-run observations; upper row is the temporal objective contribution, not adjacent similarity')
    fig.savefig(output / 'interval_diagnostics.png', dpi=150)
    plt.close(fig)


def analyze(raw, protocol_path, output):
    require(not output.exists(), f'Output already exists: {output}')
    protocol = read_json(protocol_path)
    require(protocol['evaluation_seeds'] == [101, 202, 404] and protocol['horizon_completed_updates'] == 200,
            'This analysis is bounded to the approved six-run protocol')
    settings = protocol['settings']
    require(settings['sampled_updates'] == list(range(20, 201, 20)), 'Scored updates differ')
    for name, digest in protocol['source_sha256'].items():
        require(sha256(ROOT / name) == digest, f'Recording source changed: {name}')
    require(read_json(raw / 'scorer.json')['weights_sha256'] == protocol['scorer']['weights_sha256'], 'Model differs')
    actual = {str(p.parent.parent.relative_to(raw)) for p in raw.glob('seed_*/*/run/meta.json')}
    expected = {f'seed_{seed}/{role}' for seed in protocol['evaluation_seeds'] for role in ('hand', 'selected')}
    require(actual == expected, f'Execution set differs: {actual ^ expected}')
    rows, intervals, phases, fingerprints, specs = [], [], [], {}, []
    for seed in protocol['evaluation_seeds']:
        initial = []
        for role in ('hand', 'selected'):
            execution = f'seed_{seed}/{role}'
            config = copy.deepcopy(protocol['configurations'][role]); config['seed'] = seed
            spec = {'execution': execution, 'config': config, 'seed': seed}
            states, z, events, fp, contract, _ = validate_execution(raw, spec, settings)
            require(contract['simulator'] == protocol['simulator'], 'Fresh run simulator fingerprint differs')
            require(read_json(raw / execution / 'scores.json')['reused'] is False, 'A trajectory was reused')
            require(events is not None, 'Event records missing')
            events, records = validate_events(raw / execution / 'run/cell_events.csv', 200, config['shape'] ** 2)
            result, parts = paired_measurements(states, z, settings['sampled_updates'], events)
            check_interval_counts(parts, config['shape'] ** 2)
            result.update(event_window(events, 20, 200))
            result['adjacent_snapshot_endpoint_flips'] = sum(p['snapshot_endpoint_flips'] for p in parts if p['kind'] == 'adjacent')
            result['net_flips_exceeding_capture_differences'] = result['event_gains'] + result['event_losses'] - result['adjacent_snapshot_endpoint_flips']
            result.update(gain_loss_rates(events, 20, 200))
            whole = event_window(events, 0, 200)
            result.update({f'all_200_updates_{k}': v for k, v in whole.items()})
            rows.append({'execution': execution, 'seed': seed, 'role': role, **result})
            intervals.extend({'execution': execution, 'seed': seed, 'role': role, **p} for p in parts)
            totals = window_totals(records, 20, 200)
            phases.extend({'execution': execution, 'seed': seed, 'role': role, 'phase': p,
                           **{k: totals[f'{p}_{k}'] for k in ('gains', 'losses', 'replacements')}} for p in PHASES)
            fingerprints[execution] = fp
            specs.append(spec)
            initial.append(load_frame(raw / execution / 'run', 0))
        require(np.array_equal(*initial), f'Initial hand/selected states differ for seed {seed}')
    pairs = pair_results(rows, protocol['evaluation_seeds'])
    output.mkdir(parents=True, exist_ok=False)
    exports = {spec['execution']: export_execution(raw, spec, output / 'records' / spec['execution'],
                                                  fingerprints[spec['execution']]) for spec in specs}
    write_csv(output / 'executions.csv', rows); write_csv(output / 'intervals.csv', intervals)
    write_csv(output / 'paired_by_seed.csv', pairs); write_csv(output / 'phase_totals.csv', phases)
    shutil.copyfile(raw / 'scorer.json', output / 'scorer.json')
    write_json(output / 'fingerprints.json', {'protocol_sha256': sha256(protocol_path), 'executions': exports,
        'analysis_source_sha256': {name: sha256(ROOT / name) for name in
            ('scripts/analyze_temporal_event_recording.py', 'scripts/compare_temporal_direct.py', 'scripts/measure_behavior_change.py')}})
    summary = {'executions': len(rows), 'evaluation_seeds': protocol['evaluation_seeds'], 'fresh_previously_evaluated_seeds': True,
        'completed_update_horizon': 200, 'matches_original_evaluation_horizon': True, 'scored_window': [20, 200],
        'validation': {'event_rows': 1200, 'scored_window_event_rows': 1080, 'captures_and_embedded_timestamps': 66,
                       'new_embeddings': 60, 'interval_rows': len(intervals), 'first_pair_gate': 'passed before remaining four runs',
                       'identical_paired_initial_states': True, 'exact_current_simulator_contracts': True,
                       'max_abs_loss_reproduction_error': max(f['loss_abs_error'] for f in fingerprints.values())},
        'direction': 'image_novelty_gain=hand loss minus selected loss; positive = selected has greater image novelty. Direct differences are selected minus hand; positive = more of that diagnostic, not greater usefulness.',
        'mean_paired_differences': {key: float(np.mean([r[key] for r in pairs])) for key in pairs[0]
                                    if key == 'image_novelty_gain' or key.startswith('difference_')},
        'positive_seed_counts': {key: sum(r[key] > 1e-7 for r in pairs) for key in pairs[0]
                                 if key == 'image_novelty_gain' or key.startswith('difference_')},
        'schema': {'phases': list(PHASES), 'net_gains_losses': 'Empty/occupied differences between start and end of each completed update; can miss gains/losses cancelling within that update.',
                   'phase_counters': 'Aggregate transitions between observed phase boundaries; replacements mean occupied at both boundaries with different genome IDs. Not every physical event or mutation, and not unique lineages.',
                   'persistent_change': 'Existing first-to-final scored-frame occupancy XOR and mean adjacent-frame XOR. Neither event counts nor sparse snapshots prove continuous cell-level persistence; counters contain no coordinates or lineage history.'},
        'statistics': 'Three matched-seed pairs; intervals/frames are repeated observations. Closest-prior image comparisons and their possibly overlapping event windows are retained separately from adjacent intervals. No pooled-frame p-values.',
        'provenance_limit': protocol['difference_interpretation'],
        'conclusion': 'Turnover, phase replacement and image novelty measure different aspects of these executions. This diagnostic alone does not justify changing the optimization objective.'}
    write_json(output / 'summary.json', summary)
    figures(rows, intervals, output)
    print('Validated and archived all six executions:', output)
    print('Mean paired differences:', summary['mean_paired_differences'])
    return rows, pairs, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recording-dir', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    analyze(args.recording_dir, args.protocol, args.output_dir)


if __name__ == '__main__':
    main()
