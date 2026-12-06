"""Independent replicate, accounting and phase-isolation checks without simulations."""
import contextlib
import copy
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from scripts import coralai_replicated as study
from scripts import coralai_protocol as shared
from scripts.coralai_search import ROOT, read_json, save_json
from tests.test_coralai_protocol import FixtureTemporalEvaluator
from coralai.provenance import simulator_fingerprint

PROTOCOL = ROOT / "configs/shared_three_mode/replicated_study.json"


class FixtureEvaluator(FixtureTemporalEvaluator):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        def features(*, train=False):
            pass
        self.scorer.model = SimpleNamespace(clip_model=SimpleNamespace(get_image_features=features))
        self.scorer.parameter_dtypes = ["float32"]
        self.scorer.device = "fixture_cpu"

    def evaluate(self, config, directory, *, run_directory):
        result = super().evaluate(config, directory, run_directory=run_directory)
        save_json(run_directory / "meta.json", {"physics_contract": study.PHYSICS,
            "runtime_settings": {"fixture": True}, "simulator_provenance": self.source["simulator_provenance"]})
        image = directory / "scoring_images/update_0000200.png"
        for update in range(0, 200, 20):
            (directory / "scoring_images" / f"update_{update:07d}.png").write_bytes(image.read_bytes())
        return result


class ReplicateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / ".cache")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.p = read_json(PROTOCOL)

    def service(self, *, resume=False):
        output = self.root / "service"
        if not resume:
            output.mkdir()
            source = shared.capture_sources(output, PROTOCOL)
            save_json(output / "fixture_source.json", source)
        else:
            source = read_json(output / "fixture_source.json")
        with patch.object(study, "TemporalEvaluator", FixtureEvaluator):
            result = study.ReplicatedEvaluations(self.p, output, self.root / "raw", source, study.validate(self.p), resume=resume)
        result.evaluator.source = source
        return result

    def test_exact_design_and_budget(self):
        plan = study.validate(self.p)
        self.assertEqual(plan["candidate_proposals"], 45)
        self.assertEqual(plan["training_execution_upper_bound"], 282)
        self.assertEqual(plan["confirmation_execution_upper_bound"], 54)
        self.assertEqual(plan["maximum_simulator_executions"], 336)
        for key, value in (("execution_replicates", [0]), ("seeds", dict(self.p["seeds"], optimizer=[0, 1]))):
            bad = copy.deepcopy(self.p)
            bad[key] = value
            with self.assertRaises(ValueError):
                study.validate(bad)
        bad = copy.deepcopy(self.p)
        bad["budgets"]["study"]["scalar_population"] = 6
        with self.assertRaises(ValueError):
            study.validate(bad)

    def test_scalar_aggregation_counts_three_seed_means(self):
        # Seed means are 1, 3, 5, sample SD is 2. Flattened replicate SD differs.
        result = study.aggregate_execution_losses([[0, 2], [1, 5], [2, 8]])
        self.assertEqual(result["per_seed_loss"], [1, 3, 5])
        self.assertEqual(result["n_seeds"], 3)
        self.assertEqual(result["mean_loss"], 3)
        self.assertEqual(result["loss_std"], 2)
        self.assertEqual(result["selection_loss"], 5)
        self.assertEqual(result["within_seed_second_minus_first"], [2, 4, 6])
        with self.assertRaises(ValueError):
            study.aggregate_execution_losses([0, 1, 2, 3, 4, 5])

    def test_descriptor_final_frame_replicates_then_equal_seed_mean(self):
        result = study.aggregate_execution_descriptors([[[1, 0], [0, 1]], [[1, 0], [1, 0]], [[1, 0], [1, 0]]])
        np.testing.assert_allclose(result["descriptor"], [5 / np.sqrt(26), 1 / np.sqrt(26)], atol=1e-7)
        np.testing.assert_allclose(result["within_seed_l2_distance"], [np.sqrt(2), 0, 0], atol=1e-7)
        with self.assertRaises(ValueError):
            study.aggregate_execution_descriptors(np.ones((6, 2)))

    def test_cache_separates_replicates_without_changing_seed_and_survives_resume(self):
        service = self.service()
        with contextlib.redirect_stdout(io.StringIO()):
            a = service.evaluate(self.p["base_config"], 303, 0, "first")
            b = service.evaluate(self.p["base_config"], 303, 1, "second")
            cached = service.evaluate(self.p["base_config"], 303, 1, "other_mode")
        self.assertNotEqual(a["execution_id"], b["execution_id"])
        self.assertEqual(b["execution_id"], cached["execution_id"])
        self.assertEqual(a["config"], b["config"])
        self.assertEqual(a["simulation_seed"], 303)
        self.assertNotEqual(a["cache_key"], b["cache_key"])
        self.assertTrue(study.initial_equality({"a": Path(a["raw_run"]), "b": Path(b["raw_run"])})["initial_rng_states_equal"])
        resumed = self.service(resume=True)
        self.assertEqual(resumed.evaluate(self.p["base_config"], 303, 1, "resumed")["execution_id"], b["execution_id"])
        self.assertEqual(resumed.attempts, 2)
        for replicate in (-1, 2, True):
            with self.assertRaises(ValueError):
                resumed.evaluate(self.p["base_config"], 303, replicate, "invalid")

    def test_failures_consume_attempts_and_never_retry_automatically(self):
        service = self.service()
        with patch.object(study, "execute_candidate", side_effect=RuntimeError("fixture failure")):
            with self.assertRaisesRegex(RuntimeError, "fixture failure"):
                service.evaluate(self.p["base_config"], 303, 0, "failed")
        accounting = read_json(service.output / "accounting.json")
        self.assertEqual(accounting["simulator_executions"], 1)
        self.assertEqual(accounting["remaining_execution_budget"], 335)
        self.assertEqual(accounting["execution_attempts"][0]["status"], "failed")
        with self.assertRaisesRegex(ValueError, "no automatic retry"):
            self.service(resume=True)
        service.execution_attempts = [{"phase": "training", "status": "completed"}] * 282
        with patch.object(study, "execute_candidate") as execute:
            with self.assertRaisesRegex(ValueError, "Phase execution budget"):
                service.evaluate(self.p["base_config"], 7, 0, "exhausted")
            execute.assert_not_called()
        service.execution_attempts += [{"phase": "confirmation", "status": "completed"}] * 54
        with self.assertRaisesRegex(ValueError, "Total execution budget"):
            service.evaluate(self.p["base_config"], 7, 0, "exhausted_total")

    def test_confirmation_requires_frozen_selection_and_never_uses_training_seed(self):
        service = self.service()
        with self.assertRaisesRegex(ValueError, "phase"):
            service.evaluate(self.p["base_config"], 610001, 0, "leak")
        save_json(service.output / "selections.json", {"fixture": "frozen"})
        gate = {"selection_sha256": study.sha256(service.output / "selections.json"),
            "training_record_sha256": {}, "allowed_configurations": {"confirm_fixed": self.p["base_config"]}}
        save_json(service.output / "confirmation_gate.json", gate)
        service.begin_confirmation()
        with self.assertRaisesRegex(ValueError, "phase"):
            service.evaluate(self.p["base_config"], 303, 0, "confirm_fixed")
        with self.assertRaisesRegex(ValueError, "frozen"):
            service.evaluate(self.p["base_config"], 610001, 0, "not_selected")
        changed = copy.deepcopy(self.p["base_config"])
        changed["env_options"]["shift_cells"] = 8
        with self.assertRaisesRegex(ValueError, "frozen"):
            service.candidate(changed, "confirm_fixed", 1)
        save_json(service.output / "selections.json", {"fixture": "changed"})
        with self.assertRaisesRegex(ValueError, "Frozen selections changed"):
            service.begin_confirmation()
        self.assertEqual(service.attempts, 0)

    def test_integrity_checkpoint_is_first_two_handmade_executions(self):
        service = self.service()
        with contextlib.redirect_stdout(io.StringIO()):
            entries = [service.evaluate(self.p["references"]["handmade"], 303, r, "reference_handmade") for r in [0, 1]]
            service.integrity_checkpoint(entries)
        self.assertTrue(read_json(service.output / "initial_integrity.json")["passed"])
        self.assertEqual(service.attempts, 2)
        with self.assertRaisesRegex(ValueError, "First two"):
            service.integrity_checkpoint(list(reversed(entries)))

    def test_public_scalar_optimizer_expresses_five_by_three(self):
        # Exercise the installed optimizer and decoder, with no simulator/model.
        service = SimpleNamespace(p=self.p, output=self.root)
        def candidate(config, name, identity, **kwargs):
            return {"candidate_id": identity, "logical_id": name,
                "objectives": {"supervised": {"selection_loss": float(identity + 1)}}}
        service.candidate = Mock(side_effect=candidate)
        handmade = {"candidate_id": "reference_handmade", "logical_id": "reference_handmade",
                    "objectives": {"supervised": {"selection_loss": 0.}}}
        proposals, selected, _ = shared.scalar_search(service, "supervised", 0, study.BUDGET, 0, handmade)
        self.assertEqual(len(proposals), 15)
        self.assertEqual(service.candidate.call_count, 15)
        self.assertEqual(selected, [handmade])

    def test_complete_study_orchestration_and_resume_with_fixture_executions(self):
        # All simulation/model calls are replaced by deterministic file fixtures.
        # This exercises confirmation, independent reconstruction and every export.
        class FullFixture(FixtureEvaluator):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.source = {"simulator_provenance": simulator_fingerprint()}
        args = SimpleNamespace(protocol=PROTOCOL, action="run", output_dir=self.root / "complete",
            raw_dir=self.root / "raw_complete", resume=False)
        with patch.object(study, "TemporalEvaluator", FullFixture), \
             patch.object(study, "require_committed_source"), contextlib.redirect_stdout(io.StringIO()):
            result = study.run_study(args)
            before = read_json(args.output_dir / "accounting.json")
            self.assertTrue(result["verified"])
            self.assertLessEqual(result["executions"], 336)
            self.assertEqual(result["proposals"], 45)
            self.assertTrue(read_json(args.output_dir / "initial_integrity.json")["passed"])
            args.resume = True
            resumed = study.run_study(args)
            self.assertEqual(resumed["executions"], result["executions"])
            self.assertEqual(read_json(args.output_dir / "accounting.json")["execution_attempts"], before["execution_attempts"])


if __name__ == "__main__":
    unittest.main()
