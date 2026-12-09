"""Tests for the issue #47 novelty-score reliability analysis (numpy only)."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts.analyze_novelty_sampling import (best_of_n_by_noise, first_last_similarity, load_runs,
                                              mean_consecutive_similarity, mean_similarity_to_all_earlier,
                                              oe_loss, reliability, spearman, world_effect_p_value)
from scripts.analyze_novelty_sampling import analyze, compare_scores, main
from scripts.analysis_stats import average_ranks, pearson_r
from scripts.temporal_robustness import TIE, aggregate_losses


class ScoreTests(unittest.TestCase):
    def test_oe_loss_matches_the_hand_computed_values_from_the_temporal_tests(self):
        # Third frame repeats the first; adjacent frames differ. Same cases as tests/test_coralai_temporal.py.
        self.assertAlmostEqual(oe_loss(np.array([[1, 0], [0, 1], [1, 0]])), 1 / 3, places=9)
        self.assertAlmostEqual(oe_loss(np.tile([[1, 0]], (4, 1))), 0.75)           # unchanged world: (T-1)/T
        self.assertEqual(oe_loss(np.array([[1, 0], [-1, 0]])), 0.0)                # masked zeros floor negatives
        with self.assertRaises(ValueError):
            oe_loss(np.array([[1, 0]]))

    def test_other_scores_on_tiny_examples(self):
        frames = np.array([[1, 0], [0, 1], [1, 0]], dtype=float)
        self.assertAlmostEqual(first_last_similarity(frames), 1.0)
        self.assertAlmostEqual(mean_consecutive_similarity(frames), 0.0)
        self.assertAlmostEqual(mean_similarity_to_all_earlier(frames), (0.0 + 0.5) / 2)

    def test_spearman(self):
        self.assertAlmostEqual(spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
        self.assertAlmostEqual(spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)

    def test_average_ranks_and_undefined_correlations(self):
        np.testing.assert_array_equal(average_ranks([4, 1, 1, 2]), [4, 1.5, 1.5, 3])
        self.assertAlmostEqual(spearman([1, 1, 2, 3], [1, 2, 2, 3]), 5 / 6)
        for function in (spearman, pearson_r):
            for x, y in (([1, 1, 1], [2, 2, 2]), ([1, 1, 1], [1, 2, 3]),
                         ([], []), ([1], [2]), ([1, 2], [1]), ([1, np.nan], [1, 2])):
                with self.subTest(function=function.__name__, x=x, y=y):
                    self.assertIsNone(function(x, y))

    def test_compatibility_imports_use_the_shared_correlations(self):
        from scripts.score_food_movement_followup_vision import pearson_r as old_pearson, spearman_rho
        self.assertIs(spearman_rho, spearman)
        self.assertIs(old_pearson, pearson_r)

class ReliabilityTests(unittest.TestCase):
    def table(self, world_sd, noise_sd, seed_shift_sd=0.0, worlds=60, seeds=3, rng_seed=1):
        rng = np.random.default_rng(rng_seed)
        return (rng.normal(0, world_sd, (worlds, 1)) + rng.normal(0, seed_shift_sd, (1, seeds))
                + rng.normal(0, noise_sd, (worlds, seeds)))

    def test_clear_world_differences_give_high_reliability(self):
        result = reliability(self.table(world_sd=1.0, noise_sd=0.1))
        self.assertGreater(result["reliability"], 0.9)
        self.assertGreater(result["seed_pair_rank_r"], 0.8)

    def test_pure_noise_gives_low_reliability_and_a_large_p_value(self):
        table = self.table(world_sd=0.0, noise_sd=1.0)
        self.assertLess(reliability(table)["reliability"], 0.3)
        self.assertGreater(world_effect_p_value(table, draws=500), 0.05)

    def test_a_real_world_effect_is_detected_by_the_permutation_test(self):
        self.assertLess(world_effect_p_value(self.table(world_sd=1.0, noise_sd=0.5), draws=500), 0.01)

    def test_a_shift_shared_by_all_worlds_does_not_count_as_noise(self):
        plain = reliability(self.table(world_sd=1.0, noise_sd=0.3, seed_shift_sd=0.0))
        shifted = reliability(self.table(world_sd=1.0, noise_sd=0.3, seed_shift_sd=5.0))
        self.assertAlmostEqual(plain["reliability"], shifted["reliability"], delta=0.1)
        self.assertGreater(shifted["seed_effect_sd"], 1.0)

    def test_rejects_unusable_tables(self):
        for bad in (np.zeros((2, 3)), np.zeros((5, 1)), np.full((5, 3), np.nan)):
            with self.subTest(shape=bad.shape), self.assertRaises(ValueError):
                reliability(bad)

    def test_luck_only_gain_grows_with_more_worlds_to_pick_from(self):
        few = best_of_n_by_noise(1.0, 3, 3, draws=2000)["mean_gap"]
        many = best_of_n_by_noise(1.0, 50, 3, draws=2000)["mean_gap"]
        self.assertGreater(many, few)

    def test_null_uses_separate_reference_and_the_search_aggregation_rule(self):
        noise_sd, proposals, seeds, draws, rng_seed, penalty = 0.4, 3, 3, 20, 11, 1.5
        effects = np.array([-0.3, 0.0, 0.3])
        noise = np.random.default_rng(rng_seed).normal(0, noise_sd, (draws, proposals + 1, seeds)) + effects
        gaps = []
        for draw in noise:
            losses = [aggregate_losses(row, penalty)["selection_loss"] for row in draw]
            best = losses[0]
            for loss in losses[1:]:
                if loss < best - TIE:
                    best = loss
            gaps.append(losses[0] - best)
        actual = best_of_n_by_noise(noise_sd, proposals, seeds, draws, rng_seed,
                                    spread_penalty=penalty, seed_effects=effects)
        self.assertAlmostEqual(actual["mean_gap"], float(np.mean(gaps)))
        self.assertAlmostEqual(actual["p95_gap"], float(np.percentile(gaps, 95)))
        self.assertEqual(actual["reference_evaluations"], 1)
        self.assertEqual(actual["proposal_evaluations"], proposals)
        self.assertTrue(actual["reference_in_selection"])
        # One proposal is still compared to an independent incumbent.
        self.assertGreater(best_of_n_by_noise(1, 1, 3, draws=100)["mean_gap"], 0)

    def test_null_keeps_reference_on_ties_and_applies_the_spread_penalty(self):
        self.assertEqual(best_of_n_by_noise(1, 0, 3, draws=10)["mean_gap"], 0)
        self.assertEqual(best_of_n_by_noise(0, 5, 3, draws=10, spread_penalty=1)["mean_gap"], 0)
        self.assertEqual(best_of_n_by_noise(1e-10, 5, 3, draws=10)["mean_gap"], 0)
        mean_only = best_of_n_by_noise(1, 5, 3, draws=100)
        penalized = best_of_n_by_noise(1, 5, 3, draws=100, spread_penalty=1)
        self.assertNotAlmostEqual(mean_only["mean_gap"], penalized["mean_gap"])
        for kwargs in ({"spread_penalty": -1}, {"seed_effects": [0]}, {"seed_effects": [0, 0, np.nan]}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                best_of_n_by_noise(1, 5, 3, **kwargs)

    def test_constant_scores_have_undefined_rank_agreement(self):
        result = reliability(np.ones((5, 3)))
        self.assertIsNone(result["seed_pair_rank_r"])
        embeddings = np.ones((5, 3, 4, 2))
        summary, _ = compare_scores(embeddings, {"constant": lambda z: 1.0})
        self.assertIsNone(summary["constant"]["rank_r_vs_asal_all_frames"])
        json.dumps(summary, allow_nan=False)

class LoadRunsTests(unittest.TestCase):
    def build(self, root, stored_loss_offset=0.0):
        rng = np.random.default_rng(0)
        (root / "candidates").mkdir()
        (root / "search_settings.json").write_text(json.dumps({"search_seeds": [303, 7], "spread_penalty": 1.0}))
        (root / "selection.json").write_text(json.dumps({"selection_loss_improvement_vs_hand": 0.0,
            "search_seeds": [303, 7], "spread_penalty": 1.0}))
        (root / "candidates.csv").write_text("id,shift_interval,shift_cells\ng00_c00,10,2\ng00_c01,10,2\ng00_c02,20,3\n")
        for name in ("g00_c00", "g00_c01", "g00_c02"):
            for folder in (root / "candidates" / name, root / "candidates" / name / "seed_7"):
                folder.mkdir(parents=True, exist_ok=True)
                z = rng.normal(size=(4, 8))
                z /= np.linalg.norm(z, axis=1, keepdims=True)
                np.save(folder / "embeddings.npy", z)
                (folder / "scores.json").write_text(json.dumps({"loss_oe": oe_loss(z) + stored_loss_offset}))

    def test_duplicate_worlds_are_merged_and_scores_are_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.build(root)
            keys, embeddings, seeds, validation = load_runs(root)
        self.assertEqual(keys, [(10, 2), (20, 3)])
        self.assertEqual(embeddings.shape, (2, 2, 4, 8))
        self.assertEqual(seeds, [303, 7])
        self.assertEqual(validation["runs_checked"], 6)

    def test_refuses_when_the_numpy_score_disagrees_with_the_stored_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.build(root, stored_loss_offset=0.01)
            with self.assertRaises(ValueError):
                load_runs(root)

    def test_analysis_counts_all_proposals_instead_of_unique_configurations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.build(root)
            with patch("scripts.analyze_novelty_sampling.reliability", side_effect=lambda table: {
                    "run_noise_sd": 1.0, "world_means_after_seed_removed": []}):
                result, _, keys = analyze(root)
            self.assertEqual(len(keys), 2)
            self.assertEqual(result["luck_only_best_of_n"]["proposal_evaluations"], 3)
            self.assertEqual(result["luck_only_best_of_n"]["spread_penalty"], 1.0)

    def test_constant_inputs_serialize_as_null_through_the_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.build(root)
            (root / "candidates.csv").write_text("id,shift_interval,shift_cells\ng00_c00,10,2\ng00_c01,15,2\ng00_c02,20,3\n")
            for path in root.rglob("embeddings.npy"):
                z = np.tile([[1.0, 0.0]], (4, 1))
                np.save(path, z)
                (path.parent / "scores.json").write_text(json.dumps({"loss_oe": oe_loss(z)}))
            output = root / "output"
            with patch("sys.argv", ["analyze_novelty_sampling.py", "--results-dir", tmp, "--output-dir", str(output)]), \
                 patch("scripts.analyze_novelty_sampling.save_figure"), patch("builtins.print"):
                main()
            result = json.loads((output / "summary.json").read_text())
            self.assertIsNone(result["asal_all_frames"]["seed_pair_rank_r"])
            self.assertNotIn("NaN", (output / "summary.json").read_text())
            self.assertTrue((output / "scores_compared.csv").is_file())

if __name__ == "__main__":
    unittest.main()
