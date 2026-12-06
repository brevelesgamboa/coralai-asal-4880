"""Direction-version boundaries, live resume guards and frozen caller replay."""

import copy
import hashlib
import importlib.util
from importlib.machinery import SourceFileLoader
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import taichi as ti
import torch

ROOT = Path(__file__).resolve().parents[1]
CORALAI = ROOT / "external/coralai"
EXPERIMENT_DIR = CORALAI / "experiments/coral_dev"
sys.path[:0] = [str(CORALAI), str(EXPERIMENT_DIR),
                str(CORALAI / "coralai/dependencies/PyTorch-NEAT")]

from coralai.provenance import simulator_fingerprint, validate_checkpoint_resume
from coralai.replay_utils import load_experiment_from_snapshot
from experiment import CoralDevExperiment


class DirectionProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.run = Path(self.temp.name) / "run"
        self.checkpoint = self.run / "checkpoint_0000001"
        self.checkpoint.mkdir(parents=True)
        self.contract = CoralDevExperiment.physics_contract
        self.metadata = {"physics_contract": self.contract,
                         "simulator_provenance": simulator_fingerprint(),
                         "git_hash": "same-head"}

    def save(self):
        (self.run / "meta.json").write_text(json.dumps(self.metadata))

    def test_matching_contract_and_working_source_are_accepted(self):
        self.save()
        validate_checkpoint_resume(self.checkpoint, self.contract)
        self.assertEqual(self.contract, "coral_dev_perimeter8_v1")
        for name in ("experiment.py", "physics.py"):
            digest = hashlib.sha256((EXPERIMENT_DIR / name).read_bytes()).hexdigest()
            self.assertEqual(self.metadata["simulator_provenance"]["source_sha256"][
                f"experiments/coral_dev/{name}"], digest)

    def test_unmarked_and_different_contracts_fail_even_with_matching_head(self):
        for contract in (None, "legacy-full-neighborhood", "future-contract"):
            with self.subTest(contract=contract):
                self.metadata["physics_contract"] = contract
                self.save()
                with self.assertRaisesRegex(ValueError, "physics contract.*missing or incompatible"):
                    validate_checkpoint_resume(self.checkpoint, self.contract)

    def test_missing_malformed_and_nonobject_metadata_fail_closed(self):
        for content in (None, "{", "[]"):
            with self.subTest(content=content):
                path = self.run / "meta.json"
                if content is not None:
                    path.write_text(content)
                with self.assertRaisesRegex(ValueError, "physics contract"):
                    validate_checkpoint_resume(self.checkpoint, self.contract)

    def test_source_and_runtime_changes_fail_even_with_same_contract_and_head(self):
        original = copy.deepcopy(self.metadata)
        for field in ("source_sha256", "package_versions"):
            with self.subTest(field=field):
                self.metadata = copy.deepcopy(original)
                key = next(iter(self.metadata["simulator_provenance"][field]))
                self.metadata["simulator_provenance"][field][key] = "different"
                self.save()
                with self.assertRaisesRegex(ValueError, "fingerprint differs"):
                    validate_checkpoint_resume(self.checkpoint, self.contract)

    def test_live_entry_points_reject_legacy_resume_before_creating_outputs(self):
        self.metadata.pop("physics_contract")
        self.save()
        output = Path(self.temp.name) / "new-output"
        config = Path(self.temp.name) / "config.json"
        config.write_text(json.dumps({"shape": 9, "steps": 1,
                                      "resume_from": str(self.checkpoint), "output_dir": str(output)}))
        commands = [
            [str(EXPERIMENT_DIR / "headless_coral.py"), "--config", str(config), "--output-dir", str(output)],
            [str(EXPERIMENT_DIR / "run.py"), "--backend", "cpu", "--device", "cpu",
             "--no-gui", "--shape", "9", "--steps", "1", "--resume-from", str(self.checkpoint)],
            [str(EXPERIMENT_DIR / "headless_coral_dev"), "--config", str(config)],
        ]
        before = sorted(p.relative_to(self.run) for p in self.run.rglob("*"))
        for args in commands:
            with self.subTest(entry_point=Path(args[0]).name):
                result = subprocess.run([sys.executable, "-B", *args], cwd=self.temp.name,
                                        text=True, capture_output=True, timeout=60)
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertIn("physics contract is missing or incompatible", result.stderr)
                self.assertFalse(output.exists())
        self.assertEqual(before, sorted(p.relative_to(self.run) for p in self.run.rglob("*")))

    def test_gui_and_compatibility_metadata_writers_without_starting_simulation(self):
        # Exercise real metadata writers, stopping before the first state save.
        # The canonical headless writer has a tiny full integration test.
        for filename in ("run.py", "headless_coral_dev"):
            with self.subTest(entry_point=filename):
                root = Path(self.temp.name) / filename
                source = root / "experiments/coral_dev"
                source.mkdir(parents=True)
                location = source / filename
                location.write_text("# test location only\n")
                config = root / "config.json"
                config.write_text(json.dumps({"shape": 9, "steps": 1,
                                              "output_dir": str(root / "output")}))
                argv = [str(EXPERIMENT_DIR / filename)]
                argv += ["--no-gui"] if filename == "run.py" else ["--config", str(config)]
                loader = SourceFileLoader("direction_run_metadata", str(EXPERIMENT_DIR / filename))
                spec = importlib.util.spec_from_loader(loader.name, loader)
                runner = importlib.util.module_from_spec(spec)
                with patch.object(sys, "argv", argv), patch.object(ti, "init"):
                    spec.loader.exec_module(runner)
                # The GUI runner derives its output root and snapshot from
                # __file__, so point them inside this test's temporary tree.
                runner.__file__ = str(location)
                substrate = SimpleNamespace(ti_indices={None: None}, mem=torch.zeros(1))
                env = Mock(persist=False)
                env.to_dict.return_value = {"name": "flat"}
                with patch.object(runner.exp, "make_substrate", return_value=substrate), \
                        patch.object(runner.exp, "make_evolver", return_value=Mock(timestep=0)), \
                        patch.object(runner.exp, "make_env", return_value=env), \
                        patch.object(torch, "save", side_effect=RuntimeError("stop before simulation")):
                    with self.assertRaisesRegex(RuntimeError, "stop before simulation"):
                        runner.main()
                metadata_paths = list(root.rglob("meta.json"))
                self.assertEqual(len(metadata_paths), 1)
                metadata = json.loads(metadata_paths[0].read_text())
                self.assertEqual(metadata["physics_contract"], self.contract)
                self.assertEqual(metadata["simulator_provenance"], simulator_fingerprint())


class FrozenDirectionReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ti.init(arch=ti.cpu, cpu_max_num_threads=1, debug=True)

    def test_snapshot_replay_preserves_each_recorded_direction_contract(self):
        # Immutable pre-fix revision, copied only into a temporary snapshot.
        revision = "897330dd2fb108ee3d4e92fdffd13262dc7b2750"
        for corrected in (False, True):
            with self.subTest(corrected=corrected), tempfile.TemporaryDirectory() as tmp:
                snapshot = Path(tmp)
                for name in ("experiment.py", "physics.py"):
                    blob = ((EXPERIMENT_DIR / name).read_bytes() if corrected else subprocess.check_output(
                        ["git", "show", f"{revision}:external/coralai/experiments/coral_dev/{name}"], cwd=ROOT))
                    (snapshot / name).write_bytes(blob)
                original_path = sys.path[:]
                try:
                    with patch.dict(sys.modules):
                        sys.modules.pop("physics", None)
                        recorded = load_experiment_from_snapshot(str(snapshot))
                        sub = recorded.make_substrate((9, 9), torch.device("cpu"))
                        kernel = torch.tensor(recorded.kernel)
                        ev = SimpleNamespace(kernel=kernel, dir_kernel=kernel[1:],
                                             dir_order=torch.tensor(recorded.dir_order))
                        cases = (((1, (5, 4), 0), (2, (5, 3), 7)) if corrected else
                                 ((1, None, None), (2, (5, 3), 8)))
                        for action, target, child_heading in cases:
                            sub.mem.zero_()
                            sub.mem[0, 13] = -1
                            sub.mem[0, 13, 4, 4] = 1
                            sub.mem[0, 0:2, 4, 4] = 1
                            sub.mem[0, 4 + action, 4, 4] = 10
                            recorded.run_physics(sub, ev)
                            if target is None:
                                self.assertEqual(int((sub.mem[0, 13] >= 0).sum()), 1)
                            else:
                                self.assertEqual(int(sub.mem[0, 13, *target]), 1)
                                self.assertEqual(int(sub.mem[0, 12, *target]), child_heading)
                        self.assertEqual(getattr(recorded, "physics_contract", None),
                                         "coral_dev_perimeter8_v1" if corrected else None)
                        self.assertEqual(Path(sys.modules["physics"].__file__).resolve(), snapshot / "physics.py")
                finally:
                    sys.path[:] = original_path


if __name__ == "__main__":
    unittest.main()
