"""Shared protocol, decoding, seed aggregation and identified invocation cache."""
import argparse
import contextlib
import copy
import io
import pickle
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import torch

from scripts import coralai_protocol as shared
from scripts.coralai_search import (ROOT, LEGACY_SPACE, MOVEMENT_SPACE, decode_configuration,
    parameter_center, read_json, save_json, validate_setup)
from scripts.coralai_search import parameter_values, fixed_settings
from scripts.coralai_temporal import temporal_score, apply_parameters
from scripts.coralai_rendering import OCCUPANCY, renderer_metadata, render_scoring_state
from scripts.temporal_robustness import aggregate_losses

PROTOCOL = ROOT / "configs/shared_three_mode/protocol.json"


class FixtureTemporalEvaluator:
    """Only tests orchestration. No simulator or model execution."""
    def __init__(self, settings, output, *, renderer):
        self.settings, self.renderer = settings, renderer
        self.model_identity = dict(read_json(PROTOCOL)["model"], fixture=True)
        self.scorer = Mock()
        self.scorer.text_embeddings.return_value = np.array([[1., 0.]], np.float32)
        save_json(output / "scorer.json", {"fixture": True, "renderer": renderer})

    def evaluate(self, config, directory, *, run_directory):
        directory.mkdir(parents=True)
        (directory / "scoring_images").mkdir()
        run_directory.mkdir(parents=True)
        (run_directory / "frame_states").mkdir()
        seed = config["seed"]
        initial = torch.zeros(1, 14, 48, 48)
        initial[0, 13] = torch.arange(48 * 48).reshape(48, 48) % 50
        torch.save(initial, run_directory / "initial_state.pt")
        checkpoint = run_directory / "checkpoint_0000000"
        checkpoint.mkdir()
        population = {"genome_keys": list(range(50)), "genomes": dict.fromkeys(range(50), seed),
            "weights": [torch.full((2, 2), float(seed)) for _ in range(50)], "biases": [torch.zeros(2) for _ in range(50)],
            "rng_state": {"torch": torch.Generator().manual_seed(seed).get_state(),
                          "numpy": np.random.RandomState(seed).get_state(), "python": random.Random(seed).getstate()}}
        with (checkpoint / "population.pkl").open("wb") as stream:
            pickle.dump(population, stream)
        interval = config["env_options"]["shift_interval"]
        cells = config["env_options"]["shift_cells"]
        rows = []
        for update in range(0, 201, 20):
            state = initial.clone()
            if update:
                state[0, 13, :interval % 10 + 1] = -1
            torch.save(state, run_directory / "frame_states" / f"update_{update:07d}.pt")
            torch.save({"completed_update": update, "capacity": torch.ones(48, 48)},
                       run_directory / "frame_states" / f"resource_{update:07d}.pt")
            rows.append({"completed_update": update, "occupied_fraction": float((state[0, 13] >= 0).float().mean()),
                "cumulative_requested": update, "cumulative_delivered": update, "cumulative_clipped": 0, "remaining_reserve": 1000 - update})
        pixels = render_scoring_state(state)
        Image.fromarray(np.rint(pixels * 255).astype(np.uint8)).save(directory / "scoring_images/update_0000200.png")
        theta = np.arange(1, 11) * (.01 + (interval + cells) / 1000) + seed / 100
        z = np.stack([np.cos(theta), np.sin(theta)], axis=1).astype(np.float32)
        np.save(directory / "embeddings.npy", z)
        save_json(directory / "effective_config.json", config)
        save_json(run_directory / "meta.json", {"physics_contract": shared.PHYSICS})
        score = dict(temporal_score(z), run=str(run_directory), renderer=renderer_metadata(OCCUPANCY, (48, 48)),
                     measurements=rows, simulation_seconds=0., scoring_seconds=0.)
        save_json(directory / "scores.json", score)
        return score


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / ".cache")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.p = read_json(PROTOCOL)

    def test_protocol_and_budgets_match_authorized_seed_plan(self):
        result = shared.validate_protocol(self.p)
        self.assertEqual(result["unused_confirmation_seeds"], [610001, 610002, 610003])
        self.assertEqual(shared.budget_plan(self.p, "smoke")["maximum_simulator_executions"], 29)
        self.assertEqual(shared.budget_plan(self.p, "study")["candidate_execution_upper_bound"], 288)
        for path, value in ((["seeds", "confirmation"], [101, 202, 404]),
                            (["seeds", "development_evaluation"], [303, 13]),
                            (["renderer"], "legacy"), (["physics_contract"], "legacy"),
                            (["supervised_target", "text"], "a branching colony"),
                            (["base_config", "shape"], 100),
                            (["modes", "illumination", "descriptor"], "temporal pooled")):
            bad = copy.deepcopy(self.p)
            target = bad
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                shared.validate_protocol(bad)

    def test_supervised_movement_decoder_preserves_fixed_physics_and_legacy_path(self):
        settings = shared.supervised_settings(self.p)
        config = self.p["base_config"]
        original = copy.deepcopy(config)
        mapped = decode_configuration(config, [-1, 2], settings)
        self.assertEqual(mapped["env_options"]["shift_interval"], 10)
        self.assertEqual(mapped["env_options"]["shift_cells"], 8)
        self.assertEqual(mapped, apply_parameters(config, [-1, 2], self.p["parameter_space"]["bounds"]))
        mapped["env_options"] = copy.deepcopy(original["env_options"])
        self.assertEqual(mapped, original)
        self.assertEqual(config, original)
        self.assertEqual(parameter_values(decode_configuration(config, [0., 1.], settings), settings), {"shift_interval": 10, "shift_cells": 8})
        self.assertEqual(fixed_settings(config, settings), fixed_settings(decode_configuration(config, [0., 1.], settings), settings))
        changed = copy.deepcopy(config)
        changed["env_options"]["inject_rate"] = .08
        self.assertNotEqual(fixed_settings(config, settings), fixed_settings(changed, settings))
        np.testing.assert_allclose(parameter_center(config, settings), [.3, 3 / 7])
        validate_setup(config, settings)
        legacy = read_json(ROOT / "configs/coralai_supervised.search.json")
        legacy_config = read_json(ROOT / "configs/coralai_supervised.default.json")
        validate_setup(legacy_config, legacy)
        old = decode_configuration(legacy_config, [0., 1.], legacy)
        self.assertEqual((old["radiate_interval"], old["infra_decay"]), (10, .01))
        self.assertNotIn("env_options", old)
        self.assertEqual(decode_configuration(legacy_config, [0., 1.], dict(legacy, parameter_space=LEGACY_SPACE)), old)

    def test_multiseed_descriptor_and_losses_have_independent_expected_values(self):
        np.testing.assert_allclose(shared.aggregate_descriptor([[1, 0], [0, 1]]), [2 ** -.5, 2 ** -.5], atol=1e-7)
        # The argument contains final embeddings only; there is no time axis to pool.
        np.testing.assert_allclose(shared.aggregate_descriptor([[1, 0], [1, 0], [0, 1]]), [2 / np.sqrt(5), 1 / np.sqrt(5)], atol=1e-7)
        with self.assertRaises(ValueError):
            shared.aggregate_descriptor([[1, 0], [-1, 0]])
        summary = aggregate_losses([0, 2], 1.)
        self.assertAlmostEqual(summary["mean_loss"], 1.)
        self.assertAlmostEqual(summary["selection_loss"], 1 + 2 ** .5)

    def service(self):
        output = self.root / "service"
        output.mkdir()
        source = shared.capture_sources(output, PROTOCOL)
        with patch.object(shared, "TemporalEvaluator", FixtureTemporalEvaluator):
            return shared.SharedEvaluations(self.p, output, self.root / "raw", source, shared.budget_plan(self.p, "smoke"))

    def test_invocation_cache_preserves_seed_source_model_and_candidate_identity(self):
        service = self.service()
        with contextlib.redirect_stdout(io.StringIO()):
            first = service.evaluate(self.p["base_config"], 303, "first")
            cached = service.evaluate(self.p["base_config"], 303, "second_mode")
            other = service.evaluate(self.p["base_config"], 7, "other_seed")
        self.assertEqual(first["evaluation_id"], cached["evaluation_id"])
        self.assertNotEqual(first["evaluation_id"], other["evaluation_id"])
        self.assertEqual(service.attempts, 2)
        self.assertEqual(sum(r["cache_hit"] for r in service.requests), 1)
        with self.assertRaisesRegex(ValueError, "authorized"):
            service.evaluate(self.p["base_config"], 610001, "forbidden")
        with self.assertRaisesRegex(ValueError, "authorized"):
            service.evaluate(self.p["base_config"], 13, "not_development")
        original_hash = shared.sha256
        with patch.object(shared, "sha256", side_effect=lambda path: "0" * 64 if Path(path) == ROOT / "scripts/coralai_protocol.py" else original_hash(path)):
            with self.assertRaisesRegex(ValueError, "Recorded source differs"):
                service.evaluate(self.p["base_config"], 303, "stale_cached_request")
        service.evaluator.model_identity = {"changed": True}
        with self.assertRaisesRegex(ValueError, "model/renderer changed"):
            service.evaluate(self.p["base_config"], 303, "changed_model")
        self.assertEqual(service.attempts, 2)
        # Independent text-score oracle for the actual saved embedding sequence.
        z = np.load(service.output / first["artifacts"] / "embeddings.npy")
        self.assertAlmostEqual(first["supervised_loss"], -float(z[:, 0].mean()), places=6)

    def test_common_windows_and_archive_comparison_ignore_objective_scales(self):
        service = self.service()
        with contextlib.redirect_stdout(io.StringIO()):
            record = service.candidate(self.p["base_config"], "fixture", 1)
        self.assertEqual(len(record["effective_settings_by_seed"]), 2)
        expected = (48 - 6) / 48  # interval 25 removes six rows in every post-initial fixture frame.
        self.assertAlmostEqual(record["common_measurements_per_seed"][0]["late_occupied_fraction"], expected)
        self.assertEqual(record["common_measurements_per_seed"][0]["late_occupancy_turnover"], 0.)
        second = copy.deepcopy(record)
        second["candidate_id"] = 2
        second["common_measurements_per_seed"][0]["late_occupied_fraction"] += .2
        selections = {f"{mode}_o0": [record] if mode != "illumination" else [record, second] for mode in shared.MODES}
        result = shared.common_comparison(selections, {"handmade": record}, [0], [303, 7])
        self.assertAlmostEqual(result["overall"]["illumination"]["paired_vs_references"]["handmade"]["late_occupied_fraction"]["mean"], .05)
        self.assertNotIn("selection_loss", str(result))

    def test_all_modes_run_genuine_selection_with_complete_identified_artifacts(self):
        args = argparse.Namespace(protocol=PROTOCOL, action="smoke", output_dir=self.root / "evidence", raw_dir=self.root / "raw")
        with patch.object(shared, "TemporalEvaluator", FixtureTemporalEvaluator), contextlib.redirect_stdout(io.StringIO()):
            result = shared.run_protocol(args)
        self.assertEqual(result["proposals"], 12)
        self.assertLessEqual(result["simulator_executions"], 29)
        self.assertGreater(result["cache_hits"], 0)
        self.assertEqual(result["simulation_seeds_executed"], [7, 303])
        self.assertEqual(result["confirmation_executions"], 0)
        self.assertTrue(shared.verify_evidence(args.output_dir, live_sources=True)["saved_retention_verified"])
        selections = read_json(args.output_dir / "selections.json")
        for mode in shared.MODES:
            self.assertEqual(selections[f"{mode}_o0"]["proposal_count"], 4)
        trace = selections["illumination_o0"]["selection_trace"]
        self.assertEqual(len(trace), 1)
        self.assertEqual(len(trace[0]["pool_ids"]), 4)
        self.assertEqual(len(trace[0]["retained_ids"]), 2)
        contract = read_json(args.output_dir / "evaluation_contract.json")
        for path in (args.output_dir / "candidates").glob("*.json"):
            record = read_json(path)
            self.assertEqual(record["contract_sha256"], shared.canonical_hash(contract))
            self.assertEqual(record["physics_contract"], shared.PHYSICS)
            self.assertEqual(record["renderer"], OCCUPANCY)
            self.assertEqual([c["seed"] for c in record["effective_settings_by_seed"]], [303, 7])
        with self.assertRaisesRegex(ValueError, "fresh"):
            shared.run_protocol(args)
        (args.output_dir / "comparison.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "Changed evidence"):
            shared.verify_evidence(args.output_dir)


if __name__ == "__main__":
    unittest.main()
