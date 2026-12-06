"""Bounded original-backend orchestration with independent saved-pool checks."""
import argparse
import pickle
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import torch

from scripts import coralai_illuminate as illumination
from scripts.coralai_temporal import TemporalEvaluator, reference_contract
from scripts.coralai_rendering import (OCCUPANCY, GENOME_RGB, ROTATION_RGB,
                                      render_scoring_state, renderer_metadata)
from scripts.coralai_search import ROOT, RUNNER, read_json, save_json


class FixtureEvaluator:
    """No simulation or model inference; complete compact orchestration fixture."""
    def __init__(self, settings, output, *, renderer):
        assert renderer == OCCUPANCY
        self.settings, self.model_identity = settings, {"fixture": True}
        save_json(output / "scorer.json", {"renderer": renderer, "model": self.model_identity})

    def evaluate(self, config, directory, *, run_directory):
        directory.mkdir(parents=True)
        run_directory.mkdir(parents=True)
        (directory / "scoring_images").mkdir()
        theta = config["env_options"]["shift_interval"] / 10
        z = np.tile(np.array([np.cos(theta), np.sin(theta)], np.float32), (10, 1))
        np.save(directory / "embeddings.npy", z)
        Image.new("RGB", (224, 224), "white").save(directory / "scoring_images/update_0000200.png")
        save_json(directory / "effective_config.json", config)
        save_json(run_directory / "meta.json", {"physics_contract": illumination.PHYSICS})
        torch.save(torch.zeros(1, 14, 2, 2), run_directory / "initial_state.pt")
        checkpoint = run_directory / "checkpoint_0000000"
        checkpoint.mkdir()
        population = {"genome_keys": list(range(50)), "genomes": dict.fromkeys(range(50), 1),
                      "weights": [torch.ones(2)], "biases": [torch.zeros(1)],
                      "rng_state": {"torch": torch.ones(2), "numpy": np.random.RandomState(303).get_state(),
                                    "python": random.Random(303).getstate()}}
        with (checkpoint / "population.pkl").open("wb") as stream:
            pickle.dump(population, stream)
        score = {"run": str(run_directory), "renderer": renderer_metadata(OCCUPANCY, (48, 48)),
                 "simulation_seconds": 0, "loss_oe": .9, "novelty": 0,
                 "measurements": [{"completed_update": 200, "cumulative_requested": 1,
                                   "remaining_reserve": 9, "cumulative_delivered": 1, "cumulative_clipped": 0}]}
        save_json(directory / "scores.json", score)
        return score


class IlluminationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=ROOT / ".cache")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.config = read_json(ROOT / "configs/dynamic_energy_demo/dynamic.json")
        self.settings = read_json(ROOT / "configs/asal_novelty_pilot/search.json")

    def test_shared_pixels_match_independent_occupancy_oracle_and_relabeling(self):
        state = torch.zeros(1, 14, 3, 5)
        ids = torch.tensor([[-1, 0, 1, -1, 7], [7, 1, -1, 0, -1], [-1, 7, 1, 0, -1]])
        state[0, 13] = ids
        expected = Image.fromarray(np.array([[0, 255, 0], [255, 255, 255], [255, 0, 255],
                                            [0, 255, 255], [255, 0, 0]], np.uint8)).convert("RGB")
        expected = np.asarray(expected.resize((224, 224), Image.Resampling.NEAREST), np.float32) / 255
        pixels = render_scoring_state(state)
        np.testing.assert_array_equal(pixels, expected)
        changed = state.clone()
        changed[0, :13] = torch.arange(13 * 15).reshape(13, 3, 5)
        for old, new in ((0, 99), (1, 0), (7, 42)):
            changed[0, 13][ids == old] = new
        np.testing.assert_array_equal(pixels, render_scoring_state(changed))
        # Any deterministic CLIP scores are identical when their input bytes are identical.
        self.assertEqual(pixels.tobytes(), render_scoring_state(changed).tobytes())
        self.assertFalse(np.array_equal(render_scoring_state(state, GENOME_RGB), render_scoring_state(changed, GENOME_RGB)))
        from substrates.coralai import render_state
        np.testing.assert_array_equal(pixels, render_state(state, "occupancy"))
        self.assertEqual(renderer_metadata(OCCUPANCY, (3, 5))["version"], 1)
        self.assertEqual(len({renderer_metadata(r, (3, 5))["name"] for r in (OCCUPANCY, GENOME_RGB, ROTATION_RGB)}), 3)

    def test_actual_temporal_simulation_dispatch_uses_original_runner_and_separate_raw_path(self):
        evaluator = TemporalEvaluator.__new__(TemporalEvaluator)
        directory, raw = self.root / "compact", self.root / "raw/run"
        with patch("scripts.coralai_temporal.subprocess.run") as execute:
            run, _ = evaluator.simulate(self.config, directory, run_directory=raw)
        argv = execute.call_args.args[0]
        self.assertEqual(Path(argv[1]), RUNNER)
        self.assertEqual(argv[-1], str(raw))
        self.assertEqual(run, raw)
        self.assertEqual(read_json(directory / "input_config.json"), self.config)
        self.assertIn("external/coralai", execute.call_args.kwargs["env"]["PYTHONPATH"])
        self.assertNotIn("coralai_new", " ".join(argv))

    def test_existing_direct_search_cli_bootstraps_without_pythonpath(self):
        environment = dict(os.environ)
        environment.pop("PYTHONPATH", None)
        result = subprocess.run([sys.executable, str(ROOT / "scripts/coralai_search.py"), "--help"],
                                cwd=self.root, env=environment, capture_output=True, text=True, check=True)
        self.assertIn("compare", result.stdout)

    def test_renderer_participates_in_reference_identity(self):
        contract = reference_contract(self.config, self.settings, [20, 200], "a" * 64)
        other = reference_contract(self.config, self.settings, [20, 200], "a" * 64, GENOME_RGB)
        self.assertNotEqual(contract, other)
        self.assertEqual(contract["scoring"]["renderer"]["name"], OCCUPANCY)

    def test_both_original_evaluator_interfaces_record_explicit_renderer_and_cached_model(self):
        from scripts.coralai_search import Evaluator
        scorer = Mock(device="cpu", model_load_seconds=0)
        settings = dict(self.settings, prompt="a biological cell", scoring_renderer=OCCUPANCY)
        for evaluator, module in ((TemporalEvaluator, "scripts.coralai_temporal"), (Evaluator, "scripts.coralai_search")):
            output = self.root / evaluator.__name__
            output.mkdir()
            with patch("huggingface_hub.snapshot_download", return_value=str(self.root)) as snapshot, \
                 patch("scripts.clip_scoring.ClipScorer", return_value=scorer), \
                 patch("scripts.coralai_temporal.ClipScorer", return_value=scorer), \
                 patch("scripts.clip_scoring.model_metadata", return_value={"weights_sha256": "a" * 64}), \
                 patch("scripts.coralai_temporal.model_metadata", return_value={"weights_sha256": "a" * 64}), \
                 patch(module + ".sha256", return_value="a" * 64):
                instance = evaluator(settings, output)
            self.assertTrue(snapshot.call_args.kwargs["local_files_only"])
            self.assertEqual(instance.renderer, OCCUPANCY)
            self.assertEqual(read_json(output / "scorer.json")["renderer"], OCCUPANCY)
        import main_opt
        for objective, module in (("supervised", "scripts.coralai_search"), ("temporal_novelty", "scripts.coralai_temporal"),
                                  ("temporal_novelty_multiseed", "scripts.coralai_temporal_multiseed")):
            args = main_opt.parse_args(["--substrate", "coralai", "--coralai_objective", objective,
                                        "--coralai_renderer", OCCUPANCY])
            with patch(module + ".run_search") as run:
                main_opt.main(args)
            self.assertEqual(run.call_args.args[0].coralai_renderer, OCCUPANCY)

    def test_existing_retention_matches_independent_oracle_including_exact_ties(self):
        for z in (np.ones((6, 2), np.float32) / np.sqrt(2),
                  np.array([[1, 0], [0, 1], [-1, 0], [0, -1], [1, 0], [0, 1]], np.float32)):
            records = [{"candidate_id": i + 10, "descriptor": row} for i, row in enumerate(z)]
            self.assertEqual(illumination.retain(records, 4, 2), illumination.reconstruct(list(range(10, 16)), z, 4, 2))
        self.assertEqual(illumination.retain(records, 4, 2)[0], [12, 13, 14, 15])

    def test_decoded_duplicates_redraw_deterministically(self):
        class DuplicateRng:
            def __init__(self):
                self.calls = 0
            def uniform(self, size):
                self.calls += 1
                return np.array([0., 0.] if self.calls < 3 else [1., 1.])
        seen = {(10, 1)}
        result, _, rejected = illumination.propose(DuplicateRng(), self.config, seen)
        self.assertEqual(illumination.config_key(result), (60, 8))
        self.assertEqual(rejected, 2)
        def sequence():
            rng, seen = np.random.default_rng(0), set()
            return [illumination.propose(rng, self.config, seen) for _ in range(4)]
        self.assertEqual(sequence(), sequence())
        self.assertEqual(len({illumination.config_key(c) for c, _, _ in sequence()}), 4)

    def test_complete_saved_workflow_identity_parentage_exports_and_guards(self):
        args = argparse.Namespace(config=ROOT / "configs/dynamic_energy_demo/dynamic.json",
            search_config=ROOT / "configs/asal_novelty_pilot/search.json", output_dir=self.root / "output",
            raw_dir=self.root / "raw", seed=0, eval_seed=303, seed_role="development_smoke",
            pop_size=4, n_child=2, n_iters=1, k_nbrs=2, sigma=.1)
        with patch.object(illumination, "TemporalEvaluator", FixtureEvaluator):
            illumination.search(args)
            with self.assertRaisesRegex(ValueError, "fresh"):
                illumination.search(args)
        meta = illumination.verify_artifacts(args.output_dir)
        self.assertEqual(meta["candidate_executions"], 6)
        self.assertEqual(meta["simulation_seed"], 303)
        self.assertEqual(meta["optimizer_seed"], 0)
        self.assertEqual(meta["physics_contract"], illumination.PHYSICS)
        self.assertEqual(meta["parameters"], self.settings["parameters"])
        for identity in range(6):
            record = read_json(args.output_dir / "candidates" / f"{identity:06d}/candidate.json")
            self.assertEqual(record["candidate_id"], identity)
            self.assertEqual(record["simulation_seed"], 303)
            self.assertEqual(record["renderer"]["name"], OCCUPANCY)
            self.assertTrue(record["parent_id"] is None if identity < 4 else record["parent_id"] in range(4))
        self.assertTrue(illumination.verify_retention(args.output_dir)["matches"])
        with patch.object(TemporalEvaluator, "simulate", side_effect=AssertionError("Export invoked simulation")):
            entries = illumination.export_saved(args.output_dir, self.root / "export2")
        self.assertEqual(len(entries), 4)
        self.assertTrue(all(e["source_preview_sha256"] == e["export_preview_sha256"] for e in entries))
        identity = entries[0]["candidate_id"]
        with patch.object(illumination, "TemporalEvaluator", FixtureEvaluator):
            illumination.reexecute(args.output_dir, identity, self.root / "reexecution", self.root / "reexecution_raw")
        reexecution = read_json(self.root / "reexecution/verification.json")
        self.assertEqual(reexecution["candidate_id"], identity)
        self.assertTrue(reexecution["initial_controller_parameters_equal"])
        self.assertEqual(reexecution["simulation_executions"], 1)
        original_hash = illumination.sha256
        def changed_source(path):
            return "0" * 64 if Path(path) == ROOT / "scripts/coralai_search.py" else original_hash(path)
        with patch.object(illumination, "sha256", side_effect=changed_source), \
             patch.object(illumination, "TemporalEvaluator") as evaluator:
            with self.assertRaisesRegex(ValueError, "Recorded source differs"):
                illumination.reexecute(args.output_dir, identity, self.root / "rejected", self.root / "rejected_raw")
            evaluator.assert_not_called()
        self.assertFalse((self.root / "rejected").exists())
        with self.assertRaisesRegex(ValueError, "fresh"):
            illumination.export_saved(args.output_dir, self.root / "export2")
        descriptor = args.output_dir / "candidates/000000/descriptor.npy"
        descriptor.unlink()
        with self.assertRaises((OSError, ValueError)):
            illumination.verify_artifacts(args.output_dir)


if __name__ == "__main__":
    unittest.main()
