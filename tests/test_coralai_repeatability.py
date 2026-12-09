"""Passive observations and independent divergence oracles, no full simulations."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts.coralai_repeatability import array_difference, compare_traces
from scripts.coralai_search import ROOT, read_json
from scripts.coralai_temporal import TemporalEvaluator
from coralai.repeatability import RepeatabilityTrace, array_hash, rng_fingerprints


class RepeatabilityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def observer(self, name):
        directory = self.root / name
        directory.mkdir()
        substrate = SimpleNamespace(mem=torch.zeros(1, 14, 2, 2))
        evolver = SimpleNamespace(genomes=[{"key": 0}], genome_keys=[0], ages=[0],
            combined_weights=[torch.ones(1)], combined_biases=[torch.zeros(1)], _key_to_local_cache=None,
            set_chunk=lambda *args, **kwargs: "original_chunk_result")
        env = SimpleNamespace(resource_state=lambda: {"completed_update": trace.update, "capacity": torch.ones(2, 2),
            "last_injection": torch.zeros(2, 2), "remaining_capacity": 4.})
        with patch("taichi.lang.impl.current_cfg", return_value=SimpleNamespace(arch="cpu", random_seed=0)):
            trace = RepeatabilityTrace(directory / "repeatability", substrate, evolver, env)
        return directory, trace

    def test_observer_preserves_rng_state_tensors_and_calls_original_physics_once(self):
        before = rng_fingerprints()
        directory, trace = self.observer("passive")
        original_state = trace.substrate.mem.clone()
        trace.capture("completed")
        calls = []
        def original(*args, **kwargs):
            calls.append((args, kwargs))
            return "original_result"
        physics = SimpleNamespace(**{name: original for name in ("activate_outputs", "invest_liquidate", "explore_physics",
            "energy_physics", "flow_energy_up", "distribute_energy", "distribute_infra")})
        with patch.dict(sys.modules, physics=physics):
            trace.install_physics_taps()
            trace.update = 1
            self.assertEqual(physics.activate_outputs(trace.substrate), "original_result")
            self.assertEqual(len(calls), 1)
            self.assertEqual(trace.evolver.set_chunk(-1, 1, 0, 5), "original_chunk_result")
        trace.capture("completed")
        trace.finish()
        self.assertEqual(before, rng_fingerprints())
        self.assertTrue(torch.equal(original_state, trace.substrate.mem))
        with np.load(directory / "repeatability/arrays.npz") as arrays:
            np.testing.assert_array_equal(arrays["u0000000_completed_state"], original_state.numpy())
        self.assertEqual(trace.events[0]["arguments"], [-1, 1, 0, 5])

    def test_first_numerical_and_discrete_divergence_have_independent_oracles(self):
        directories = []
        for side in (0, 1):
            directory, trace = self.observer(str(side))
            directories.append(directory)
            trace.capture("completed")
            trace.update = 1
            input_hash = array_hash(trace.substrate.mem.numpy())
            output = torch.ones(2, 2)
            if side:
                output[0, 0] = float(np.nextafter(np.float32(1), np.float32(2)))
            trace.capture("flow_energy_up", extra=output, input_hash=input_hash, output_input_hash=array_hash(np.zeros((2, 2), np.float32)))
            trace.substrate.mem[0, 0] = output
            trace.capture("completed")
            trace.update = 2
            if side:
                trace.substrate.mem[0, 13, 1, 1] = -1
            trace.capture("completed")
            trace.finish()
        compared = compare_traces(*directories, self.root / "comparison.csv")
        self.assertEqual(compared["first_numerical_completed_update"], 1)
        self.assertEqual(compared["first_occupancy_completed_update"], 2)
        self.assertEqual(compared["first_genome_id_completed_update"], 2)
        phase = compared["first_differing_phase"]
        self.assertEqual(phase["phase"], "flow_energy_up")
        self.assertTrue(phase["input_state_bytes_equal"])
        self.assertTrue(phase["output_buffer_initial_bytes_equal"])
        self.assertEqual(phase["output_difference"]["maximum_absolute_difference"], 2 ** -23)
        self.assertEqual(compared["final"]["occupied_mask_disagreement_cells"], 1)
        self.assertTrue(compared["initial_full_state_bytes_equal"])

    def test_public_runner_flag_preserves_config_and_requires_uncached_execution(self):
        evaluator = TemporalEvaluator.__new__(TemporalEvaluator)
        config = read_json(ROOT / "configs/shared_three_mode/protocol.json")["base_config"]
        with patch("scripts.coralai_temporal.subprocess.run") as execute:
            evaluator.simulate(config, self.root / "compact", run_directory=self.root / "raw/run", repeatability_trace=True)
        command = execute.call_args.args[0]
        self.assertIn("--repeatability-trace", command)
        self.assertTrue(command[1].endswith("experiments/coral_dev/headless_coral.py"))
        self.assertEqual(read_json(self.root / "compact/input_config.json"), config)
        with self.assertRaisesRegex(ValueError, "fresh execution"):
            evaluator.evaluate(config, self.root / "not_created", reuse=self.root, repeatability_trace=True)
        self.assertFalse((self.root / "not_created").exists())

    def test_value_and_byte_equality_are_reported_separately(self):
        result = array_difference(np.array([0.], np.float32), np.array([-0.], np.float32))
        self.assertTrue(result["equal_values"])
        self.assertFalse(result["equal_bytes"])
        self.assertEqual(result["maximum_absolute_difference"], 0.)


if __name__ == "__main__":
    unittest.main()
