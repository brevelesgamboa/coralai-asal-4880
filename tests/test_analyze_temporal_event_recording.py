"""Event-schema, scored-window, paired-seed and compact-export checks; no simulation."""

import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.analyze_temporal_event_recording import (
    PHASES, analyze, check_interval_counts, export_execution, gain_loss_rates, pair_results, validate_events, window_totals)
from scripts.compare_temporal_direct import event_window, sha256, write_json
from tests import test_compare_temporal_direct as fixtures


def event_rows(steps=6):
    rows = []
    for update in range(1, steps + 1):
        row = {'completed_update': update, 'occupied_before': 10, 'occupied_after': 10,
               'net_gains': 1, 'net_losses': 1,
               **{f'{p}_{k}': 0 for p in PHASES for k in ('gains', 'losses', 'replacements')}}
        # A gained cell can disappear inside the same update: phase totals and
        # per-update net occupancy changes are deliberately different.
        row.update(colonization_gains=2, resource_death_losses=2, colonization_replacements=3)
        rows.append(row)
    return rows


def write_rows(path, rows):
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


class EventSchemaTests(unittest.TestCase):
    def test_separate_gain_and_loss_rate_fields_sum_to_existing_churn_definition(self):
        events = {'update': np.arange(1, 5), 'before': np.array([10, 20, 40, 80]),
                  'gains': np.array([999, 1, 2, 4]), 'losses': np.array([999, 2, 4, 8]),
                  'replacements': np.zeros(4)}
        result = gain_loss_rates(events, 1, 4)
        self.assertEqual(set(result), {'event_gain_rate', 'event_loss_rate'})
        self.assertAlmostEqual(result['event_gain_rate'], .05)
        self.assertAlmostEqual(result['event_loss_rate'], .1)
        self.assertAlmostEqual(sum(result.values()), event_window(events, 1, 4)['event_churn_rate'])
        with self.assertRaises(ValueError): gain_loss_rates(events, 1, 5)

    def test_real_schema_preserves_net_and_phase_counters_separately(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'events.csv'; write_rows(path, event_rows())
            events, records = validate_events(path, 6, 16)
            self.assertEqual(events['gains'].sum(), 6)
            self.assertEqual(events['replacements'].sum(), 18)
            totals = window_totals(records, 2, 6)
            self.assertEqual(totals['colonization_gains'], 8)
            self.assertEqual(totals['resource_death_losses'], 8)
            self.assertEqual(totals['colonization_replacements'], 12)
            self.assertEqual(sum(totals[p + '_replacements'] for p in PHASES), 12)

    def test_missing_phase_negative_counter_incomplete_updates_and_balance_fail(self):
        for problem in ('missing_column', 'negative', 'phase_balance', 'missing_update', 'impossible_net', 'grid'):
            with self.subTest(problem=problem), tempfile.TemporaryDirectory() as tmp:
                rows = event_rows()
                if problem == 'missing_column':
                    for row in rows: del row['radiation_replacements']
                elif problem == 'negative': rows[1]['cull_replacements'] = -1
                elif problem == 'phase_balance': rows[1]['resource_death_losses'] = 1
                elif problem == 'missing_update': del rows[1]
                elif problem == 'impossible_net': rows[1]['net_gains'] = 7
                else: rows[1]['occupied_before'] = 17
                path = Path(tmp) / 'events.csv'; write_rows(path, rows)
                with self.assertRaises(ValueError): validate_events(path, 6, 16)

    def test_phase_windows_are_open_left_closed_right_and_reject_gaps(self):
        rows = event_rows()
        rows[0]['colonization_replacements'] = 999
        totals = window_totals(rows, 1, 3)
        self.assertEqual(totals['colonization_replacements'], 6)
        with self.assertRaises(ValueError): window_totals(rows[:2] + rows[3:], 1, 5)


class PairTests(unittest.TestCase):
    def test_interval_events_must_explain_endpoint_change_and_can_include_repeated_flips(self):
        parts = [{'occupancy_change': .25, 'event_gains': 4, 'event_losses': 2}]
        check_interval_counts(parts, 16)
        self.assertEqual(parts[0]['snapshot_endpoint_flips'], 4)
        self.assertEqual(parts[0]['net_flips_exceeding_endpoint_difference'], 2)
        with self.assertRaisesRegex(ValueError, 'cannot explain'):
            check_interval_counts([{'occupancy_change': .5, 'event_gains': 4, 'event_losses': 2}], 16)

    def rows(self):
        metrics = ('event_churn_rate', 'event_gain_rate', 'event_loss_rate', 'event_replacement_rate',
                   'event_gains', 'event_losses', 'event_replacements', 'snapshot_ongoing_change',
                   'snapshot_changed_from_first', 'closest_prior_occupancy_change')
        rows = []
        for seed in (404, 101, 202):
            for role, value, loss in (('selected', 1., .8), ('hand', 2., .9)):
                rows.append({'seed': seed, 'role': role, 'loss_oe': loss, 'window_start': 20, 'window_end': 200,
                             **{key: value for key in metrics}})
        return rows

    def test_pairs_by_seed_with_explicit_opposite_difference_directions(self):
        pairs = pair_results(self.rows(), [101, 202, 404])
        self.assertEqual([p['seed'] for p in pairs], [101, 202, 404])
        for pair in pairs:
            self.assertAlmostEqual(pair['image_novelty_gain'], .1)
            self.assertEqual(pair['difference_event_churn_rate'], -1)

    def test_missing_duplicate_pair_and_misaligned_window_are_rejected(self):
        for problem in ('missing', 'duplicate', 'window'):
            with self.subTest(problem=problem):
                rows = self.rows()
                if problem == 'missing': rows.pop()
                elif problem == 'duplicate': rows.append(rows[0].copy())
                else: rows[0]['window_start'] = 0
                with self.assertRaises(ValueError): pair_results(rows, [101, 202, 404])


class ExportTests(unittest.TestCase):
    def test_export_preserves_event_embedding_hashes_and_timestamped_genome_maps(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec, settings, run, archive, original = fixtures.ExactExecutionTests().build(root)
            events = run / 'cell_events.csv'; write_rows(events, event_rows())
            write_json(original / 'input_config.json', spec['config'])
            write_json(original / 'effective_config.json', spec['config'])
            write_json(original / 'command.json', {'argv': ['recording']})
            (original / 'simulation.txt').write_text('fresh synthetic fixture')
            output = root / 'compact'
            fingerprint = {'artifacts': {'run/cell_events.csv': sha256(events)}}
            result = export_execution(root / 'original', spec, output, fingerprint)
            self.assertEqual(sha256(output / 'cell_events.csv'), sha256(events))
            self.assertEqual(sha256(output / 'embeddings.npy'), sha256(original / 'embeddings.npy'))
            self.assertEqual(result['raw_execution_fingerprint'], fingerprint)
            with np.load(output / 'genome_frames.npz', allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved['completed_updates'], [0, 2, 4, 6])
                self.assertEqual(saved['genomes'].shape, (4, 4, 4))
            with (output / 'capture_metadata.csv').open() as stream: metadata = list(csv.DictReader(stream))
            self.assertEqual([r['embedding_index'] for r in metadata], ['', '0', '1', '2'])

    def test_existing_output_is_protected_before_reading_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, 'Output already exists'):
                analyze(Path('/missing-recording'), Path('/missing-protocol'), Path(tmp))


if __name__ == '__main__':
    unittest.main()
