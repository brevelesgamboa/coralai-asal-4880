"""Exact-execution, completed-update, aggregation and saved-data control regressions."""

import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from scripts.compare_temporal_direct import (ROOT, control_sequences, event_window, executions, object_sha,
    paired_measurements, render_state, sha256, summarize, validate_execution, write_json)
from scripts.analyze_novelty_sampling import oe_loss
from scripts.food_movement_records import expected_captures
from external.coralai.coralai.provenance import effective_configuration
from tests.test_measure_behavior_change import write_events
from scripts.measure_behavior_change import churn_metrics, read_cell_events


def cells(*occupied, shape=4):
    state = np.zeros((1, 14, shape, shape), dtype=np.float32)
    state[:, 13] = -1
    for x, y, genome in occupied:
        state[0, 13, x, y] = genome
    return state


class ExactExecutionTests(unittest.TestCase):
    def build(self, root):
        archive = root / 'one'
        original = root / 'original' / 'one'
        run = original / 'run'
        for directory in (archive, run / 'frame_states', run / 'screenshots', original / 'scoring_images'):
            directory.mkdir(parents=True)
        config = {'steps': 6, 'shape': 4, 'seed': 7, 'env': 'trail', 'backend': 'cpu', 'device': 'cpu',
                  'screenshot_interval': 2, 'save_frame_states': True, 'frame_state_format': 'pt',
                  'log_cell_events': False}
        settings = {'sampled_updates': [2, 4, 6], 'scoring_view': 'occupancy'}
        scorer = {'model': 'test', 'revision': 'pinned', 'weights_sha256': 'weights'}
        contract = {'effective_config': effective_configuration(config), 'simulator': {'source_sha256': {'test': 'saved'}},
                    'sampled_updates': settings['sampled_updates'], 'initial_update_scored': False,
                    'scoring': {'view': 'occupancy', **scorer, 'implementation_sha256': {p: sha256(ROOT / p) for p in
                        ('substrates/coralai.py', 'scripts/clip_scoring.py', 'foundation_models/clip.py', 'asal_metrics.py')}}}
        write_json(root / 'scorer.json', scorer)
        write_json(archive / 'effective_config.json', config)
        write_json(run / 'config.json', config)
        write_json(run / 'meta.json', {'effective_config': config, 'completed_steps': 6, 'start_step': 0,
                  'seed': 7, 'shape': [4, 4], 'resumed_from': None, 'simulator_provenance': contract['simulator']})
        write_json(original / 'reference_contract.json', contract)
        hashes, measurements = {}, []
        for update in expected_captures(6, 2):
            state = cells((update // 2, 0, 1))
            image = Image.fromarray(np.rint(render_state(torch.from_numpy(state), 'occupancy') * 255).astype('uint8'))
            state_path = run / f'frame_states/update_{update:07d}.pt'
            resource_path = run / f'frame_states/resource_{update:07d}.pt'
            rgb = run / f'screenshots/step_{update:07d}.png'
            scoring_image = original / f'scoring_images/update_{update:07d}.png'
            torch.save(torch.from_numpy(state), state_path)
            torch.save({'completed_update': update, 'capacity': torch.ones((4, 4))}, resource_path)
            image.save(rgb); image.save(scoring_image)
            for path in (state_path, resource_path, rgb):
                hashes[str(path.relative_to(run))] = sha256(path)
            measurements.append({'completed_update': update, 'occupied_cells': 1, 'state_sha256': sha256(state_path),
                                 'rgb_sha256': sha256(rgb), 'scoring_image_sha256': sha256(scoring_image)})
        z = np.array([[1., 0.], [0., 1.], [1., 0.]])
        for directory in (archive, original):
            np.save(directory / 'embeddings.npy', z)
            write_json(directory / 'scores.json', {'run': str(run), 'measurements': measurements, 'loss_oe': oe_loss(z)})
        write_json(run / 'reference_compatibility.json', {'contract': contract, 'capture_sha256': hashes})
        spec = {'execution': 'one', 'config': config, 'seed': 7}
        return spec, settings, run, archive, original

    def test_original_execution_is_accepted_and_explicit_relocation_is_hash_bound(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec, settings, run, archive, original = self.build(root)
            states, z, events, fingerprint, contract, resources = validate_execution(root, spec, settings)
            self.assertEqual(len(states), 3)
            self.assertIsNone(events)
            self.assertEqual(fingerprint['contract_sha256'], object_sha(contract))
            relocated = root / 'relocated'
            shutil.copytree(original, relocated / 'one')
            validate_execution(root, spec, settings, relocated)

    def test_config_and_seed_match_do_not_admit_other_capture_or_embedding_bytes(self):
        for changed in ('state', 'embeddings', 'scoring_image', 'timestamp', 'completion', 'seed', 'config', 'event'):
            with self.subTest(changed=changed), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                spec, settings, run, archive, original = self.build(root)
                if changed == 'state':
                    torch.save(torch.from_numpy(cells((0, 0, 9))), run / 'frame_states/update_0000002.pt')
                elif changed == 'embeddings':
                    np.save(archive / 'embeddings.npy', np.eye(3))
                elif changed == 'scoring_image':
                    Image.new('RGB', (224, 224)).save(original / 'scoring_images/update_0000002.png')
                elif changed == 'timestamp':
                    torch.save({'completed_update': 3}, run / 'frame_states/resource_0000002.pt')
                elif changed in ('completion', 'seed'):
                    meta = json.loads((run / 'meta.json').read_text())
                    meta['completed_steps' if changed == 'completion' else 'seed'] = 5
                    write_json(run / 'meta.json', meta)
                elif changed == 'config':
                    cfg = dict(spec['config'], seed=99)
                    write_json(archive / 'effective_config.json', cfg)
                else:
                    write_events(run / 'cell_events.csv', [0] * 6, [0] * 6)
                with self.assertRaises(ValueError):
                    validate_execution(root, spec, settings)

    def test_missing_capture_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec, settings, run, archive, original = self.build(root)
            (run / 'frame_states/update_0000004.pt').unlink()
            with self.assertRaisesRegex(ValueError, 'schedule'):
                validate_execution(root, spec, settings)

    def test_npz_cannot_shadow_hash_bound_pt_capture(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec, settings, run, archive, original = self.build(root)
            np.savez(run / 'frame_states/update_0000002.npz', state=cells((0, 0, 9)), completed_update=2)
            with self.assertRaisesRegex(ValueError, 'Mixed snapshot formats'):
                validate_execution(root, spec, settings)

    def test_changed_source_contract_cannot_use_current_preprocessing_silently(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec, settings, run, archive, original = self.build(root)
            manifest = json.loads((run / 'reference_compatibility.json').read_text())
            manifest['contract']['scoring']['implementation_sha256']['substrates/coralai.py'] = 'other renderer'
            write_json(run / 'reference_compatibility.json', manifest)
            write_json(original / 'reference_contract.json', manifest['contract'])
            with self.assertRaisesRegex(ValueError, 'implementation differs'):
                validate_execution(root, spec, settings)


class AlignmentTests(unittest.TestCase):
    def test_scored_window_excludes_zero_and_uses_actual_closest_prior_interval(self):
        states = [cells((0, 0, 1)), cells((1, 0, 1)), cells((0, 0, 2))]
        z = np.array([[1., 0.], [0., 1.], [1., 0.]])
        result, parts = paired_measurements(states, z, [2, 5, 9])
        self.assertEqual((result['window_start'], result['window_end']), (2, 9))
        self.assertAlmostEqual(result['snapshot_ongoing_change'], 2 / 16)
        self.assertEqual(result['snapshot_changed_from_first'], 0)
        closest = [r for r in parts if r['kind'] == 'closest_prior' and r['end_update'] == 9][0]
        self.assertEqual((closest['start_update'], closest['end_update']), (2, 9))
        self.assertEqual(closest['occupancy_change'], 0)
        self.assertEqual(closest['endpoint_genome_switch_fraction'], 1 / 16)
        self.assertIsNone(result['event_churn_rate'])
        self.assertAlmostEqual(result['loss_oe'], 1 / 3)
        self.assertNotIn('snapshot_late_change', result)  # Never compare a late-only metric to full-window loss.

    def test_events_use_open_left_closed_right_and_mean_per_update_rates(self):
        events = {'update': np.arange(1, 7), 'before': np.array([1, 1, 2, 4, 6, 6]),
                  'after': np.array([1, 2, 4, 6, 6, 6]), 'gains': np.array([0, 1, 2, 2, 0, 0]),
                  'losses': np.zeros(6), 'replacements': np.array([100, 1, 0, 4, 0, 0])}
        result = event_window(events, 1, 4)
        self.assertEqual(result['event_gains'], 5)
        self.assertAlmostEqual(result['event_churn_rate'], 5 / 6)
        self.assertAlmostEqual(result['event_replacement_rate'], 2 / 3)
        self.assertNotEqual(result['event_churn_rate'], 5 / events['before'][1:4].sum())
        with self.assertRaises(ValueError):
            event_window(events, 3, 7)

    def test_event_definition_matches_existing_churn_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'events.csv'
            write_events(path, [1] * 8, [1] * 8, replacements=[2] * 8)
            events = read_cell_events(path)
            interval = event_window(events, 4, 8)
            reference = churn_metrics(events)
            self.assertEqual(interval['event_churn_rate'], reference['late_churn_rate'])
            self.assertEqual(interval['event_replacement_rate'], reference['late_replacement_rate'])

    def test_frame_order_and_event_capture_mismatch_are_rejected(self):
        states = [cells((0, 0, 1))] * 3
        with self.assertRaises(ValueError):
            paired_measurements(states, np.eye(3), [2, 2, 6])
        events = {k: np.ones(6) for k in ('before', 'after', 'gains', 'losses', 'replacements')}
        events['before'] *= 2
        events['update'] = np.arange(1, 7)
        with self.assertRaisesRegex(ValueError, 'occupancy counts'):
            paired_measurements(states, np.eye(3), [2, 4, 6], events)


class ControlTests(unittest.TestCase):
    def test_identical_and_food_controls_have_identical_model_pixels(self):
        states = [cells((0, 0, 1), (3, 3, 2)) for _ in range(4)]
        for i, state in enumerate(states):
            state[0, 0] = i
        sequences, description = control_sequences(states, [np.full((4, 4), i) for i in range(4)])
        self.assertEqual(len(set(description['food_energy_sha256'])), 4)
        self.assertEqual(len(set(description['food_capacity_sha256'])), 4)
        baseline = render_state(torch.from_numpy(states[0]), 'occupancy')
        for name in ('identical', 'food_display_only'):
            for state in sequences[name]:
                np.testing.assert_array_equal(render_state(torch.from_numpy(state), 'occupancy'), baseline)

    def test_rigid_translation_preserves_boundary_pattern_count_and_pixel_count(self):
        anchor = cells((0, 0, 1), (3, 3, 2))
        sequences, description = control_sequences([anchor] * 4, [np.zeros((4, 4))] * 4)
        translated = sequences['rigid_translation']
        first = np.argwhere(translated[0][0, 13] >= 0)
        for i, state in enumerate(translated):
            np.testing.assert_array_equal(np.argwhere(state[0, 13] >= 0), first + [i, 0])
            self.assertEqual((state[0, 13] >= 0).sum(), 2)
            image = render_state(torch.from_numpy(state), 'occupancy')
            self.assertEqual(int(image[..., 0].sum()), 2 * (224 // description['canvas']) ** 2)
        self.assertFalse(np.array_equal(translated[0], translated[-1]))


class SummaryTests(unittest.TestCase):
    def test_execution_plan_keeps_duplicate_configurations_and_all_seed_groups(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = {'simulation_seed': 7, 'search_seeds': [7, 13], 'comparison_seeds': [101, 202, 404],
                        'spread_penalty': 1., 'sampled_updates': [2, 4, 6], 'parameters': {'shift_cells': {}}}
            base = {'steps': 6, 'env_options': {'shift_cells': 2, 'shift_interval': 5}}
            write_json(root / 'search_settings.json', settings)
            write_json(root / 'base_config.json', base)
            write_json(root / 'selected_config.json', base)
            write_json(root / 'selection.json', {'selected_id': 'a', 'search_seeds': [7, 13], 'spread_penalty': 1.})
            (root / 'candidates.csv').write_text('id,shift_cells\na,2\nb,2\n')
            specs, _, _ = executions(root)
            self.assertEqual(len(specs), 13)  # context + 2 baselines + 4 proposals + 6 held-out
            self.assertEqual(len({s['execution'] for s in specs}), 13)
            proposals = [s for s in specs if s['group'] == 'search_selection' and s['candidate'] != 'hand']
            self.assertEqual(len(proposals), 4)
            self.assertEqual({s['candidate'] for s in proposals}, {'a', 'b'})

    def test_output_directory_cannot_be_overwritten(self):
        from scripts.compare_temporal_direct import main
        with tempfile.TemporaryDirectory() as tmp, patch('sys.argv', ['compare', '--output-dir', tmp]):
            with self.assertRaisesRegex(ValueError, 'Output already exists'):
                main()

    def test_all_executions_shared_seed_ranks_ties_and_heldout_separation(self):
        from scripts.compare_temporal_direct import METRICS
        rows = []
        for group, seeds in (('search_selection', [7, 13]), ('heldout', [101, 202, 404])):
            for seed in seeds:
                for index, candidate in enumerate(('hand', 'a', 'b') if group == 'search_selection' else ('hand', 'a')):
                    rows.append({'execution': f'{group}/{seed}/{candidate}', 'group': group, 'candidate': candidate,
                                 'seed': seed, 'loss_oe': .9 if candidate == 'hand' else .8,
                                 'novelty_display': 0. if candidate == 'hand' else .1,
                                 **{m: None if m.startswith('event_') else float(index) for m in METRICS}})
        correlations, ranks, pairs = summarize(rows, {'search_seeds': [7, 13], 'comparison_seeds': [101, 202, 404], 'spread_penalty': 1},
                                               {'selected_id': 'a'})
        self.assertEqual(len(pairs), 5)
        self.assertEqual(len(ranks), 3)
        self.assertEqual(next(r for r in ranks if r['candidate'] == 'a')['selection_loss_rank'], 1.5)
        self.assertEqual({r['seed'] for r in correlations}, {7, 13})
        self.assertTrue(all(r['rho_novelty_vs_direct'] is None for r in correlations))  # constants, never perfect agreement
        self.assertTrue(all(r['executions'] == (0 if r['metric'].startswith('event_') else 2) for r in correlations))
        # Losing a seed removes only that candidate from balanced rankings; no imputation.
        rows = [r for r in rows if r['execution'] != 'search_selection/13/b']
        _, ranks, _ = summarize(rows, {'search_seeds': [7, 13], 'comparison_seeds': [101, 202, 404], 'spread_penalty': 1}, {'selected_id': 'a'})
        self.assertEqual(len(ranks), 2)


if __name__ == '__main__':
    unittest.main()
