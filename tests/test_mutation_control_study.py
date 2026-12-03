#!/usr/bin/env python3
"""Unit tests for the bounded mutation-control study and its engine controls."""

import copy
import os
import pickle
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import neat
import numpy as np
import taichi as ti
import torch

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TI_CPU_MAX_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for rel in (
    "external/coralai",
    "external/coralai/experiments/coral_dev",
    "external/coralai/coralai/dependencies/PyTorch-NEAT",
):
    p = str(ROOT / rel)
    if p not in sys.path:
        sys.path.insert(0, p)

import environments
import evolution
from experiment import EXPERIMENT
from scripts import mutation_control_study as mcs


class MutationControlStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ti.init(arch=ti.cpu, cpu_max_num_threads=1)

    def test_weather_seed_isolates_patch_schedule_and_preserves_default(self):
        # Default uses global random module and preserves legacy metadata
        default_a = environments.make_env("patches", 8)
        self.assertIs(default_a._weather_rng, random)
        self.assertNotIn("weather_seed", default_a.to_dict())
        with self.assertRaises(ValueError):
            environments.make_env("flat", None, {"weather_seed": 42})
        with self.assertRaises(ValueError):
            environments.make_env("patches", 8, {"weather_seed": -5})

        sub_a = EXPERIMENT.make_substrate((40, 40), torch.device("cpu"))
        sub_b = EXPERIMENT.make_substrate((40, 40), torch.device("cpu"))
        env_a = environments.make_env("patches", 8, {"weather_seed": 42})
        env_b = environments.make_env("patches", 8, {"weather_seed": 42})
        self.assertEqual(env_a.to_dict()["weather_seed"], 42)
        env_a.seed(sub_a)
        env_b.seed(sub_b)
        self.assertTrue(torch.equal(env_a._capacity, env_b._capacity))

        # Perturb global random wildly in B between steps (simulating mutation RNG draws)
        for step in range(300):
            if step % 17 == 0:
                _ = [random.random() for _ in range(137)]
            env_a.step(sub_a)
            env_b.step(sub_b)
            self.assertTrue(torch.equal(env_a._capacity, env_b._capacity), f"Diverged at step {step}")

    def test_mutation_disabled_blocks_mutate_keeps_crossover_and_reseeding(self):
        cfg = neat.Config(
            neat.DefaultGenome,
            neat.DefaultReproduction,
            neat.DefaultSpeciesSet,
            neat.DefaultStagnation,
            str(ROOT / "external/coralai/experiments/coral_dev/neat.config"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            old_cwd = Path.cwd()
            try:
                os.chdir(tmp)
                random.seed(42)
                np.random.seed(42)
                torch.manual_seed(42)
                sub = EXPERIMENT.make_substrate((24, 24), torch.device("cpu"))
                ev = EXPERIMENT.make_evolver(sub)
                init_pools = mcs.allele_pools(ev.genomes)

                # Occupied spot + mutate branch (random < 0.5) under mutation_enabled=False:
                # preserves genome_key, adds 0 genomes, mutates nothing
                sub.mem[0, 13] = 3
                count_before = len(ev.genomes)
                with (
                    mock.patch("evolution.torch.randint", side_effect=[torch.tensor([12]), torch.tensor([12]), torch.tensor([7])]),
                    mock.patch("evolution.random.random", return_value=0.1),
                ):
                    evolution.apply_radiation_mutation(ev, n_spots=1, mutation_enabled=False)
                self.assertEqual(len(ev.genomes), count_before)
                self.assertEqual(int(sub.mem[0, 13, 12, 12]), 3)
                # Dead perimeter outside spot_live_radius=2 should still have been cleared
                self.assertEqual(int(sub.mem[0, 13, 9, 9]), -1)

                # Occupied spot + crossover branch (random >= 0.5) under mutation_enabled=False:
                # crossover STILL creates a new recombinant ID whose attribute alleles remain strict subset of parents
                with (
                    mock.patch("evolution.torch.randint", side_effect=[torch.tensor([12]), torch.tensor([12]), torch.tensor([7])]),
                    mock.patch("evolution.random.random", return_value=0.9),
                ):
                    evolution.apply_radiation_mutation(ev, n_spots=1, mutation_enabled=False)
                self.assertEqual(len(ev.genomes), count_before + 1)
                self.assertEqual(int(sub.mem[0, 13, 12, 12]), count_before)
                nn, nc = mcs.count_novel_alleles([ev.genomes[count_before]], init_pools)
                self.assertEqual(nn, 0)
                self.assertEqual(nc, 0)

                # Empty spot reseeding (genome_key < 0) remains enabled under mutation_enabled=False
                sub.mem[0, 13] = -1
                with mock.patch("evolution.torch.randint", side_effect=[torch.tensor([10]), torch.tensor([10]), torch.tensor([4])]):
                    evolution.apply_radiation_mutation(ev, n_spots=1, mutation_enabled=False)
                self.assertEqual(int(sub.mem[0, 13, 10, 10]), 4)
            finally:
                os.chdir(old_cwd)

    def test_distinguishes_genome_ids_from_distinct_controllers_and_genotypes(self):
        cfg = neat.Config(
            neat.DefaultGenome,
            neat.DefaultReproduction,
            neat.DefaultSpeciesSet,
            neat.DefaultStagnation,
            str(ROOT / "external/coralai/experiments/coral_dev/neat.config"),
        )
        random.seed(9)
        g0 = neat.DefaultGenome("0")
        g0.configure_new(cfg.genome_config)
        g1 = copy.deepcopy(g0)  # Duplicate genotype & controller under a distinct genome ID
        g2 = neat.DefaultGenome("2")
        g2.configure_new(cfg.genome_config)

        w0 = torch.ones((1, 6, 12), dtype=torch.float32)
        b0 = torch.zeros((1, 6, 1), dtype=torch.float32)
        w2 = torch.full((1, 6, 12), 2.0, dtype=torch.float32)
        b2 = torch.zeros((1, 6, 1), dtype=torch.float32)

        mem = torch.zeros((1, 14, 4, 4), dtype=torch.float32)
        mem[0, 13] = -1
        mem[0, 13, 0, :2] = 0   # 2 cells ID 0
        mem[0, 13, 1, :2] = 1   # 2 cells ID 1 (identical to ID 0)
        mem[0, 13, 2, :4] = 2   # 4 cells ID 2

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "checkpoint_0000000"
            ckpt.mkdir()
            torch.save(mem, ckpt / "substrate.pt")
            with (ckpt / "population.pkl").open("wb") as f:
                pickle.dump(
                    {
                        "genomes": [g0, g1, g2],
                        "genome_keys": [0, 1, 2],
                        "weights": [w0, w0.clone(), w2],
                        "biases": [b0, b0.clone(), b2],
                    },
                    f,
                )
            init_pools = mcs.allele_pools([g0, g2])
            scored = mcs.score_checkpoint_with_controllers(ckpt, init_pools)
            self.assertEqual(scored["alive_cells"], 8)
            self.assertEqual(scored["occupied_genome_ids"], 3)
            self.assertEqual(scored["occupied_distinct_genotypes"], 2)
            self.assertEqual(scored["occupied_distinct_controllers"], 2)
            self.assertGreater(scored["genome_shannon_bits"], scored["controller_shannon_bits"])
            self.assertEqual(scored["novel_live_node_alleles"], 0)
            self.assertEqual(scored["novel_live_conn_alleles"], 0)

    def test_seed42_gate_blocks_later_seeds_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            raw = root / "raw"
            mcs.prepare(out, raw)
            self.assertTrue((out / "protocol.json").is_file())
            self.assertEqual(len(list((out / "configs").glob("*.json"))), 20)
            with self.assertRaises(ValueError):
                mcs.prepare(out, root / "raw2")

            launched = []

            def fake_subproc(cmd, **kwargs):
                launched.append(Path(cmd[cmd.index("--config") + 1]).name)
                return mock.Mock(returncode=0)

            with (
                mock.patch.object(mcs.subprocess, "run", side_effect=fake_subproc),
                mock.patch.object(mcs, "validate_single_run", side_effect=ValueError("synthetic failure on seed 42")),
            ):
                with self.assertRaises(ValueError):
                    mcs.run_all(out)

            self.assertEqual(
                launched,
                ["flat_mut_on_seed42.json", "flat_mut_off_seed42.json", "patches_mut_on_seed42.json", "patches_mut_off_seed42.json"],
            )
            status = mcs.json.loads((out / "execution_status.json").read_text())
            self.assertNotIn("flat_mut_on_seed43", status)

    def test_allele_audit_detects_novel_mutation_in_mut_off(self):
        cfg = neat.Config(
            neat.DefaultGenome,
            neat.DefaultReproduction,
            neat.DefaultSpeciesSet,
            neat.DefaultStagnation,
            str(ROOT / "external/coralai/experiments/coral_dev/neat.config"),
        )
        random.seed(7)
        g0 = neat.DefaultGenome("0")
        g0.configure_new(cfg.genome_config)
        g_mut = copy.deepcopy(g0)
        g_mut.mutate(cfg.genome_config)
        init_pools = mcs.allele_pools([g0])
        nn, nc = mcs.count_novel_alleles([g_mut], init_pools)
        self.assertGreater(nn + nc, 0)

    def test_end_to_end_headless_control_preserves_init_and_weather(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env_vars = os.environ.copy()
            env_vars["PYTHONPATH"] = os.pathsep.join([
                str(ROOT / "external/coralai"),
                str(ROOT / "external/coralai/coralai/dependencies/PyTorch-NEAT"),
            ])
            base_cfg = {
                "steps": 110,
                "shape": 24,
                "backend": "cpu",
                "device": "cpu",
                "seed": 42,
                "save_frame_states": True,
                "frame_state_format": "npz",
                "log_cell_events": True,
                "save_initial_checkpoint": True,
                "infra_decay": 0.0,
                "defense_coeff": 0.0,
                "radiate_interval": 50,
                "cleanup_interval": 100,
                "emergency_pop_cap": 1000,
                "checkpoint_interval": 50,
                "log_interval": 1,
                "screenshot_interval": 10,
                "max_screenshots": 20,
                "resume_from": None,
            }
            runs = {}
            for cond, env_name, mut in (
                ("flat_mut_on", "flat", True),
                ("flat_mut_off", "flat", False),
                ("patches_mut_on", "patches", True),
                ("patches_mut_off", "patches", False),
            ):
                cfg = dict(base_cfg)
                cfg.update({
                    "env": env_name,
                    "env_param": 8 if env_name == "patches" else None,
                    "env_options": {"weather_seed": 42} if env_name == "patches" else {},
                    "log_resource_metrics": env_name == "patches",
                    "mutation_enabled": mut,
                    "output_dir": str(root / cond / "run"),
                })
                cpath = root / f"{cond}.json"
                cpath.write_text(mcs.json.dumps(cfg))
                res = subprocess.run(
                    [sys.executable, "-B", str(ROOT / "external/coralai/experiments/coral_dev/headless_coral.py"), "--config", str(cpath)],
                    cwd=ROOT,
                    env=env_vars,
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
                self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
                runs[cond] = Path(cfg["output_dir"])

            # Identical initialization across all 4 conditions
            eq = mcs.initial_controller_equality(runs)
            self.assertEqual(eq["initial_registered_controllers"], 50)
            ref_init = torch.load(runs["flat_mut_on"] / "initial_state.pt", weights_only=True).numpy()
            for r in runs.values():
                self.assertTrue(np.array_equal(ref_init, torch.load(r / "initial_state.pt", weights_only=True).numpy()))

            # Patches weather & supply match identically across mut_on vs mut_off
            rm_on = (runs["patches_mut_on"] / "resource_metrics.csv").read_text().splitlines()
            rm_off = (runs["patches_mut_off"] / "resource_metrics.csv").read_text().splitlines()
            self.assertEqual(len(rm_on), 112)  # 1 header + 111 updates (0..110)
            for row_a, row_b in zip(rm_on[1:], rm_off[1:]):
                cols_a, cols_b = row_a.split(","), row_b.split(",")
                self.assertEqual(cols_a[0], cols_b[0])      # completed_update
                self.assertEqual(cols_a[4], cols_b[4])      # source_cells
                self.assertEqual(cols_a[5], cols_b[5])      # cumulative_requested
                self.assertEqual(cols_a[8], cols_b[8])      # remaining_capacity

            # Mutation disabled introduces 0 novel alleles across all checkpoints
            with (runs["patches_mut_off"] / "checkpoint_0000000/population.pkl").open("rb") as f:
                init_pools = mcs.allele_pools(pickle.load(f)["genomes"])
            for ck in (50, 100, 110):
                with (runs["patches_mut_off"] / f"checkpoint_{ck:07d}/population.pkl").open("rb") as f:
                    nn, nc = mcs.count_novel_alleles(pickle.load(f)["genomes"], init_pools)
                    self.assertEqual((nn, nc), (0, 0), f"Leaked allele at ckpt {ck}")


if __name__ == "__main__":
    unittest.main()
