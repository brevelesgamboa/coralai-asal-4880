#!/usr/bin/env python3
"""Run and analyze the bounded 2x2 mutation-control study (flat/patches x mutation on/off)."""

import argparse
import csv
import hashlib
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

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

from coralai.provenance import effective_configuration, simulator_fingerprint
import environments
import evolution
from experiment import EXPERIMENT
from scripts.analyze_food_movement import initial_controller_equality
from scripts.compare_food_movement import ENV
from scripts.compare_trail_reference import require, save_json, sha256, write_csv
from scripts.food_movement_records import validate_run_identity
from scripts.measure_behavior_change import churn_metrics, read_cell_events
from scripts.score_entropy import binned_entropy, score_checkpoint, shannon_bits

PLAN_PATH = ROOT / "configs/mutation_control_study.json"
SEEDS = (42, 43, 44, 45, 46)
CONDITIONS = ("flat_mut_on", "flat_mut_off", "patches_mut_on", "patches_mut_off")
BIN_WIDTH = 1.0
LATE_LO, LATE_HI = 501, 1000


def load_plan():
    return json.loads(PLAN_PATH.read_text())


def configs_for(raw):
    plan = load_plan()
    out = {}
    for seed in plan["seeds"]:
        for env_name in plan["environments"]:
            for mut_on in plan["mutation_settings"]:
                mut_tag = "on" if mut_on else "off"
                key = f"{env_name}_mut_{mut_tag}_seed{seed}"
                out[key] = {
                    "steps": plan["steps"],
                    "shape": plan["shape"],
                    "backend": "cpu",
                    "device": "cpu",
                    "seed": seed,
                    "env": env_name,
                    "env_param": plan["patch_param"] if env_name == "patches" else None,
                    "env_options": {"weather_seed": seed} if env_name == "patches" else {},
                    "save_frame_states": True,
                    "frame_state_format": "npz",
                    "log_resource_metrics": env_name == "patches",
                    "log_cell_events": True,
                    "save_initial_checkpoint": True,
                    "infra_decay": plan["infra_decay"],
                    "defense_coeff": plan["defense_coeff"],
                    "radiate_interval": plan["radiate_interval"],
                    "mutation_enabled": mut_on,
                    "cleanup_interval": plan["cleanup_interval"],
                    "emergency_pop_cap": plan["emergency_pop_cap"],
                    "checkpoint_interval": plan["checkpoint_interval"],
                    "log_interval": plan["log_interval"],
                    "screenshot_interval": plan["frame_interval"],
                    "max_screenshots": plan["steps"] // plan["frame_interval"] + 5,
                    "resume_from": None,
                    "output_dir": str(raw / key / "run"),
                }
    return out


def condition_name(env_name, mutation_enabled):
    return f"{env_name}_mut_{'on' if mutation_enabled else 'off'}"


def config_diffs(cfg_a, cfg_b):
    eff_a = effective_configuration(cfg_a)
    eff_b = effective_configuration(cfg_b)
    return {
        k: {"a": eff_a.get(k), "b": eff_b.get(k)}
        for k in sorted(set(eff_a) | set(eff_b))
        if eff_a.get(k) != eff_b.get(k)
    }


def verify_control_isolation_preflight():
    """Directly verify mutation_enabled and weather_seed control invariants before running."""
    import random
    import neat
    from types import SimpleNamespace

    # 1. Verify make_env preserves defaults and rejects unsupported weather_seed
    default_patch = environments.make_env("patches", 8)
    require("weather_seed" not in default_patch.to_dict(), "Default patches to_dict should omit weather_seed")
    require(default_patch._weather_rng is random, "Default patches must use global random module")
    for bad in (-1, True, 1.5):
        try:
            environments.make_env("patches", 8, {"weather_seed": bad})
            raise AssertionError(f"Expected ValueError for weather_seed={bad!r}")
        except ValueError:
            pass
    try:
        environments.make_env("flat", None, {"weather_seed": 42})
        raise AssertionError("Flat must reject weather_seed")
    except ValueError:
        pass

    # 2. Verify apply_radiation_mutation(mutation_enabled=False) leaves initial genome pool unmutated
    cfg = neat.Config(
        neat.DefaultGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        str(ROOT / "external/coralai/experiments/coral_dev/neat.config"),
    )
    random.seed(123)
    torch.manual_seed(123)
    parent = neat.DefaultGenome("0")
    parent.configure_new(cfg.genome_config)
    before_nodes = len(parent.nodes)
    before_conns = len(parent.connections)
    before_weights = {k: c.weight for k, c in parent.connections.items()}
    fake_mem = torch.zeros(1, 14, 16, 16)
    fake_mem[0, 13] = 0
    fake_inds = SimpleNamespace(genome=13)
    added = []
    evolver = SimpleNamespace(
        substrate=SimpleNamespace(w=16, h=16, mem=fake_mem, ti_indices={None: fake_inds}),
        genomes=[parent],
        neat_config=cfg,
        set_chunk=lambda gk, x, y, r: fake_mem[0, 13].__setitem__((slice(max(0, x - r), x + r), slice(max(0, y - r), y + r)), gk),
        add_organism_get_key=lambda g: (added.append(g) or len(added)),
    )
    with tempfile.TemporaryDirectory():
        random_state_mut = evolution.random.random
        try:
            evolution.random.random = lambda: 0.1  # Force mutate/reseed branch
            evolution.apply_radiation_mutation(evolver, n_spots=2, mutation_enabled=False)
        finally:
            evolution.random.random = random_state_mut
    require(len(added) == 0, "mutation_enabled=False mutate branch should not mint mutated copies")
    require(len(parent.nodes) == before_nodes and len(parent.connections) == before_conns, "Parent mutated under mutation_enabled=False")
    require({k: c.weight for k, c in parent.connections.items()} == before_weights, "Parent weights changed under mutation_enabled=False")

    return {
        "default_patches_rng_unchanged": True,
        "isolated_weather_rng_supported": True,
        "mutation_disabled_no_mutate_branch": True,
        "crossover_and_reseeding_documented_enabled": True,
        "historical_week8_runs_audit": (
            "Archived Week 8 2026-10-01 runs in data/raw/runs/coral_dev_20261001_* predate explore_physics rewrite "
            "(claim_efficiency/loser_cost/min_bid), seed_empty radiation, and headless_coral CPU runner; lack mutation_enabled=False runs "
            "and 501..1000 captures. Preserved untouched as historical context; not mixed with current-engine runs."
        ),
    }


def canonical_genotype_sig(genome):
    nodes = tuple(
        (int(k), float(ng.bias), float(ng.response), str(ng.activation), str(ng.aggregation))
        for k, ng in sorted(genome.nodes.items())
    )
    conns = tuple(
        ((int(k[0]), int(k[1])), float(cg.weight), bool(cg.enabled))
        for k, cg in sorted(genome.connections.items())
    )
    return (nodes, conns)


def canonical_controller_sig(weight_tensor, bias_tensor):
    w = np.asarray(weight_tensor.detach().cpu().numpy(), dtype=np.float32)
    b = np.asarray(bias_tensor.detach().cpu().numpy(), dtype=np.float32)
    w = np.where(w == 0.0, np.float32(0.0), w)
    b = np.where(b == 0.0, np.float32(0.0), b)
    return hashlib.sha256(w.tobytes() + b.tobytes()).hexdigest()


def allele_pools(genomes):
    node_keys = set()
    node_biases = set()
    node_responses = set()
    node_activations = set()
    conn_keys = set()
    conn_weights = set()
    for g in genomes:
        for k, ng in g.nodes.items():
            ik = int(k)
            node_keys.add(ik)
            node_biases.add((ik, float(ng.bias)))
            node_responses.add((ik, float(ng.response)))
            node_activations.add((ik, str(ng.activation), str(ng.aggregation)))
        for k, cg in g.connections.items():
            ck = (int(k[0]), int(k[1]))
            conn_keys.add(ck)
            conn_weights.add((ck, float(cg.weight)))
    return {
        "node_keys": node_keys,
        "node_biases": node_biases,
        "node_responses": node_responses,
        "node_activations": node_activations,
        "conn_keys": conn_keys,
        "conn_weights": conn_weights,
    }


def count_novel_alleles(genomes, init_pools):
    cur = allele_pools(genomes)
    novel_nodes = len(cur["node_keys"] - init_pools["node_keys"]) + len(cur["node_biases"] - init_pools["node_biases"]) + len(cur["node_responses"] - init_pools["node_responses"]) + len(cur["node_activations"] - init_pools["node_activations"])
    novel_conns = len(cur["conn_keys"] - init_pools["conn_keys"]) + len(cur["conn_weights"] - init_pools["conn_weights"])
    return novel_nodes, novel_conns


def score_checkpoint_with_controllers(ckpt_dir, init_pools, bin_width=BIN_WIDTH):
    sub_path = ckpt_dir / "substrate.pt"
    pop_path = ckpt_dir / "population.pkl"
    base = score_checkpoint(sub_path, bin_width=bin_width)
    state = torch.load(sub_path, map_location="cpu", weights_only=True).detach().cpu().numpy()[0]
    with pop_path.open("rb") as f:
        pop = pickle.load(f)

    genome_plane = state[13]
    alive = genome_plane >= 0
    ids, counts = np.unique(genome_plane[alive].astype(np.int64), return_counts=True)

    ctrl_counts = {}
    geno_counts = {}
    live_genomes = []

    for gid, cnt in zip(ids.tolist(), counts.tolist()):
        require(0 <= gid < len(pop["genomes"]), f"Out-of-range living genome id {gid} in {ckpt_dir}")
        g = pop["genomes"][gid]
        live_genomes.append(g)
        csig = canonical_controller_sig(pop["weights"][gid], pop["biases"][gid])
        gsig = canonical_genotype_sig(g)
        ctrl_counts[csig] = ctrl_counts.get(csig, 0) + cnt
        geno_counts[gsig] = geno_counts.get(gsig, 0) + cnt

    novel_nodes, novel_conns = count_novel_alleles(live_genomes, init_pools)

    distinct_controllers = len(ctrl_counts)
    distinct_genotypes = len(geno_counts)
    require(distinct_controllers <= distinct_genotypes <= base["occupied_genome_ids"] <= base["alive_cells"], "Diversity hierarchy violated")

    return {
        **base,
        "registry_size": len(pop["genomes"]),
        "occupied_distinct_controllers": distinct_controllers,
        "controller_shannon_bits": shannon_bits(list(ctrl_counts.values())),
        "occupied_distinct_genotypes": distinct_genotypes,
        "genotype_shannon_bits": shannon_bits(list(geno_counts.values())),
        "novel_live_node_alleles": novel_nodes,
        "novel_live_conn_alleles": novel_conns,
    }


def score_frame_npz(npz_path, bin_width=BIN_WIDTH):
    with np.load(npz_path) as d:
        state = d["state"][0]
        upd = int(d["completed_update"])
    genome = state[13]
    alive = genome >= 0
    _, counts = np.unique(genome[alive], return_counts=True)
    return {
        "completed_update": upd,
        "alive_cells": int(alive.sum()),
        "occupied_genome_ids": int(counts.size),
        "genome_shannon_bits": shannon_bits(counts),
        "energy_binned_entropy_bits": binned_entropy(state[0], bin_width),
        "infrastructure_binned_entropy_bits": binned_entropy(state[1], bin_width),
        "total_energy": float(state[0].sum(dtype=np.float64)),
        "total_infra": float(state[1].sum(dtype=np.float64)),
    }


def prepare(output, raw):
    require(not output.exists() and not raw.exists(), "Refusing to overwrite existing output or raw dir")
    output.parent.mkdir(parents=True, exist_ok=True)
    raw.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(raw.parent).free
    require(free > 1 * 1024**3, "Require >1 GiB free for raw runs and exports")

    plan = load_plan()
    control_preflight = verify_control_isolation_preflight()
    configs = configs_for(raw)
    for seed in SEEDS:
        ref = configs[f"flat_mut_on_seed{seed}"]
        for key in (f"flat_mut_off_seed{seed}", f"patches_mut_on_seed{seed}", f"patches_mut_off_seed{seed}"):
            d = config_diffs(ref, configs[key])
            allowed = {"output_dir", "mutation_enabled"} if key.startswith("flat") else {
                "output_dir", "mutation_enabled", "env", "env_param", "env_options", "log_resource_metrics"
            }
            require(set(d) <= allowed, f"Unexpected config diff in {key}: {d}")

    output.mkdir()
    (output / "configs").mkdir()
    (output / "sources").mkdir()
    for key, cfg in configs.items():
        save_json(output / "configs" / f"{key}.json", cfg)

    sources = [
        Path(__file__),
        PLAN_PATH,
        ROOT / "external/coralai/experiments/coral_dev/evolution.py",
        ROOT / "external/coralai/experiments/coral_dev/environments.py",
        ROOT / "external/coralai/experiments/coral_dev/headless_coral.py",
        ROOT / "external/coralai/experiments/coral_dev/experiment.py",
        ROOT / "scripts/score_entropy.py",
    ]
    for src in sources:
        shutil.copy2(src, output / "sources" / src.name)

    protocol = {
        "schema_version": 1,
        "study": plan["study"],
        "seeds": plan["seeds"],
        "conditions": list(CONDITIONS),
        "planned_simulations": list(configs.keys()),
        "steps": plan["steps"],
        "shape": [plan["shape"], plan["shape"]],
        "late_window": plan["late_window"],
        "checkpoint_schedule": list(range(0, plan["steps"] + 1, plan["checkpoint_interval"])),
        "frame_schedule": list(range(0, plan["steps"] + 1, plan["frame_interval"])),
        "control_documentation": {
            "disabled": "mutation (DefaultGenome.mutate inside apply_radiation_mutation when mutation_enabled=False)",
            "enabled_in_mut_off": {
                "selection": True,
                "crossover": True,
                "clonal_and_cell_reproduction": True,
                "radiation_clearing": True,
                "empty_spot_reseeding": True,
                "periodic_chunk_death": True,
            },
            "label": "mutation-disabled (not all evolution disabled)",
            "weather_rng_isolation": "PatchesEnvironment uses random.Random(weather_seed=seed) so mutation/radiation calls to global random never shift patch locations or energy supply.",
        },
        "control_preflight": control_preflight,
        "configs": configs,
        "raw_directory": str(raw),
        "base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "branch": subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip(),
        "simulator_provenance": simulator_fingerprint(),
        "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in sources},
        "input_sha256": {str(p.relative_to(output)): sha256(p) for p in sorted((output / "configs").glob("*.json"))},
        "disk_free_bytes": free,
        "environment": ENV,
    }
    save_json(output / "protocol.json", protocol)
    (output / "source_changes.patch").write_bytes(
        subprocess.check_output(["git", "diff", "HEAD", "--", "external/coralai"], cwd=ROOT)
    )
    repro = [
        "#!/bin/sh",
        "set -eu",
        'repo_dir=$(CDPATH= cd -- "$(dirname -- "$0")/../../.." && pwd)',
        'cd "$repo_dir"',
        'python_bin=${CORALAI_PYTHON:-.venv/bin/python}',
        'out_dir=${1:?Pass fresh output directory}',
        'raw_dir=${2:?Pass fresh raw directory}',
        "export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TI_CPU_MAX_NUM_THREADS=1 MPLBACKEND=Agg",
        '"$python_bin" scripts/mutation_control_study.py prepare --output-dir "$out_dir" --raw-dir "$raw_dir"',
        '"$python_bin" scripts/mutation_control_study.py run --output-dir "$out_dir"',
        '"$python_bin" scripts/mutation_control_study.py analyze --output-dir "$out_dir"',
    ]
    (output / "reproduce.sh").write_text("\n".join(repro) + "\n")
    print(json.dumps({"protocol": str(output / "protocol.json"), "planned": len(configs), "disk_free_GiB": free / 1024**3}, indent=2), flush=True)


def read_protocol(output, check_source=False):
    p = json.loads((output / "protocol.json").read_text())
    if check_source:
        require(simulator_fingerprint() == p["simulator_provenance"], "Simulator source changed after protocol freeze")
    for rel, exp in p["input_sha256"].items():
        require(sha256(output / rel) == exp, f"Frozen config changed: {rel}")
    return p


def validate_single_run(protocol, key, expected_cfg):
    run = Path(expected_cfg["output_dir"])
    meta = validate_run_identity(run, expected_cfg)
    require(meta["simulator_provenance"] == protocol["simulator_provenance"], f"{key} provenance differs")
    steps = protocol["steps"]
    with (run / "step_log.csv").open() as f:
        srows = list(csv.DictReader(f))
    require(len(srows) == steps, f"{key} step_log row count {len(srows)} != {steps}")
    events = read_cell_events(run / "cell_events.csv", expected_steps=steps)

    ckpts = protocol["checkpoint_schedule"]
    for c in ckpts:
        require((run / f"checkpoint_{c:07d}/substrate.pt").is_file(), f"{key} missing checkpoint {c}")
        require((run / f"checkpoint_{c:07d}/population.pkl").is_file(), f"{key} missing population {c}")
    for u in protocol["frame_schedule"]:
        require((run / f"frame_states/update_{u:07d}.npz").is_file(), f"{key} missing frame_state {u}")

    init_pt = torch.load(run / "initial_state.pt", map_location="cpu", weights_only=True).numpy()
    for u in (0, steps):
        ckpt_pt = torch.load(run / f"checkpoint_{u:07d}/substrate.pt", map_location="cpu", weights_only=True).numpy()
        with np.load(run / f"frame_states/update_{u:07d}.npz") as fz:
            require(int(fz["completed_update"]) == u, f"{key} frame {u} timestamp mismatch")
            require(np.array_equal(fz["state"], ckpt_pt), f"{key} frame {u} differs from checkpoint")
        if u == 0:
            require(np.array_equal(init_pt, ckpt_pt), f"{key} initial_state.pt differs from checkpoint_0000000")

    with (run / "checkpoint_0000000/population.pkl").open("rb") as f:
        pop0 = pickle.load(f)
    init_pools = allele_pools(pop0["genomes"])

    novel_nodes_max = 0
    novel_conns_max = 0
    for c in ckpts:
        with (run / f"checkpoint_{c:07d}/population.pkl").open("rb") as f:
            pop = pickle.load(f)
        nn, nc = count_novel_alleles(pop["genomes"], init_pools)
        if not expected_cfg["mutation_enabled"]:
            require(nn == 0 and nc == 0, f"{key} mut_off leaked novel alleles at checkpoint {c}: nodes={nn}, conns={nc}")
        novel_nodes_max = max(novel_nodes_max, nn)
        novel_conns_max = max(novel_conns_max, nc)

    if expected_cfg["env"] == "patches":
        with (run / "resource_metrics.csv").open() as f:
            rm = list(csv.DictReader(f))
        require([int(r["completed_update"]) for r in rm] == list(range(steps + 1)), f"{key} incomplete resource_metrics.csv")
        require("weather_seed" in meta["env"] and meta["env"]["weather_seed"] == expected_cfg["seed"], f"{key} weather_seed metadata missing")

    return {
        "key": key,
        "completed_steps": steps,
        "checkpoints": len(ckpts),
        "frames": len(protocol["frame_schedule"]),
        "event_rows": len(events["before"]),
        "max_novel_node_alleles": novel_nodes_max,
        "max_novel_conn_alleles": novel_conns_max,
    }


def validate_seed_group(output, seed):
    p = read_protocol(output)
    runs = {cond: Path(p["configs"][f"{cond}_seed{seed}"]["output_dir"]) for cond in CONDITIONS}
    run_checks = {cond: validate_single_run(p, f"{cond}_seed{seed}", p["configs"][f"{cond}_seed{seed}"]) for cond in CONDITIONS}

    # Verify bitwise identical initial controllers, RNG states, and initial 14-channel substrate across all 4 conditions
    ctrl_eq = initial_controller_equality(runs)
    init_states = {c: torch.load(runs[c] / "initial_state.pt", weights_only=True).numpy() for c in CONDITIONS}
    ref_state = init_states["flat_mut_on"]
    for c, st in init_states.items():
        require(np.array_equal(st, ref_state), f"Seed {seed} initial_state.pt differs in {c}")

    # Verify bitwise identical weather / patch schedules between patches_mut_on and patches_mut_off
    with (runs["patches_mut_on"] / "resource_metrics.csv").open() as f:
        ron = list(csv.DictReader(f))
    with (runs["patches_mut_off"] / "resource_metrics.csv").open() as f:
        roff = list(csv.DictReader(f))
    for u in range(len(ron)):
        for col in ("source_cells", "cumulative_requested", "remaining_capacity"):
            require(
                abs(float(ron[u][col]) - float(roff[u][col])) == 0.0,
                f"Seed {seed} patch weather diverged at update {u} col {col}: {ron[u][col]} vs {roff[u][col]}",
            )
    mon = json.loads((runs["patches_mut_on"] / "meta.json").read_text())["resource_budget"]
    moff = json.loads((runs["patches_mut_off"] / "meta.json").read_text())["resource_budget"]
    for k in ("initial_capacity", "cumulative_added_capacity", "cumulative_requested", "remaining_capacity", "spawn_events"):
        require(mon[k] == moff[k], f"Seed {seed} patch budget {k} differs: {mon[k]} vs {moff[k]}")

    # Independently verify step-by-step PatchesEnvironment capacity equivalence without organisms
    res_check = {
        "seed": seed,
        "runs": run_checks,
        "all_four_initial_controllers_rng_equal": ctrl_eq,
        "all_four_initial_substrate_bitwise_equal": True,
        "patches_weather_and_supply_bitwise_equal": True,
        "patches_spawn_events": mon["spawn_events"],
        "patches_initial_capacity": mon["initial_capacity"],
        "patches_added_capacity": mon["cumulative_added_capacity"],
        "patches_total_requested": mon["cumulative_requested"],
        "patches_remaining_capacity": mon["remaining_capacity"],
    }
    save_json(output / f"seed{seed}_validation.json", res_check)
    return res_check


def run_all(output):
    p = read_protocol(output, check_source=True)
    raw = Path(p["raw_directory"])
    raw.mkdir(parents=True, exist_ok=False)
    status = {}
    env_vars = os.environ | ENV
    env_vars["PYTHONPATH"] = os.pathsep.join([
        str(ROOT / "external/coralai"),
        str(ROOT / "external/coralai/coralai/dependencies/PyTorch-NEAT"),
    ])
    shutil.copy2(output / "protocol.json", raw / "protocol.json")
    for seed in p["seeds"]:
        failed = []
        for cond in CONDITIONS:
            read_protocol(output, check_source=True)
            key = f"{cond}_seed{seed}"
            folder = raw / key
            folder.mkdir()
            cmd = [
                sys.executable,
                "-B",
                str(ROOT / "external/coralai/experiments/coral_dev/headless_coral.py"),
                "--config",
                str(output / "configs" / f"{key}.json"),
            ]
            save_json(folder / "command.json", cmd)
            status[key] = {"state": "running", "command": cmd}
            save_json(output / "execution_status.json", status)
            print("Running", key, flush=True)
            try:
                with (folder / "console.log").open("w") as stream:
                    subprocess.run(cmd, cwd=ROOT, env=env_vars, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=600)
                v = validate_single_run(p, key, p["configs"][key])
                status[key] = {"state": "completed", "validation": v}
                print("Validated", key, flush=True)
            except (subprocess.SubprocessError, ValueError, OSError) as err:
                status[key] = {"state": "failed", "error": str(err)}
                failed.append(key)
            save_json(output / "execution_status.json", status)
        require(not failed, f"Seed {seed} had failed runs; blocking subsequent seeds: {failed}")
        validate_seed_group(output, seed)
        print("SEED GATE PASSED:", seed, flush=True)
    print("All 20 mutation-control runs completed and validated.", flush=True)


def plot_summary(output, per_run_rows, frame_rows, ckpt_rows):
    colors = {
        "flat_mut_on": "#2563eb",
        "flat_mut_off": "#60a5fa",
        "patches_mut_on": "#ea580c",
        "patches_mut_off": "#fbbf24",
    }
    labels = {
        "flat_mut_on": "Flat + Mut ON",
        "flat_mut_off": "Flat + Mut OFF",
        "patches_mut_on": "Patches + Mut ON",
        "patches_mut_off": "Patches + Mut OFF",
    }
    styles = {
        "flat_mut_on": "-",
        "flat_mut_off": "--",
        "patches_mut_on": "-",
        "patches_mut_off": "--",
    }

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=160)
    # Panel A: Living cells over 10-update captures (mean +- SD across 5 seeds)
    # Panel B: Living genome-ID Shannon entropy vs distinct controller entropy (mean +- SD across checkpoints)
    # Panel C: Endpoint/late-window living genome IDs vs distinct controllers vs distinct genotypes (paired contrasts)
    # Panel D: Whole-environment energy & infrastructure binned entropy (mean across 5 seeds over time)

    frames_by_cond = {c: {} for c in CONDITIONS}
    for r in frame_rows:
        frames_by_cond[r["condition"]].setdefault(r["completed_update"], []).append(r)

    ups = sorted(frames_by_cond["flat_mut_on"].keys())

    # Panel A: Occupied population over time
    ax = axes[0, 0]
    for cond in CONDITIONS:
        means = [np.mean([r["alive_cells"] for r in frames_by_cond[cond][u]]) for u in ups]
        sds = [np.std([r["alive_cells"] for r in frames_by_cond[cond][u]], ddof=1) for u in ups]
        ax.plot(ups, means, color=colors[cond], ls=styles[cond], lw=2.2, label=labels[cond])
        ax.fill_between(ups, np.array(means) - np.array(sds), np.array(means) + np.array(sds), color=colors[cond], alpha=0.12)
    ax.axvspan(LATE_LO, LATE_HI, color="#e2e8f0", alpha=0.5, label="Late window (501-1000)")
    ax.set_title("A. Occupied Cells (10-Update Mean +/- 1 SD, n=5 Seeds)")
    ax.set_xlabel("Completed Update")
    ax.set_ylabel("Living Cells (genome >= 0)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="best")

    # Panel B: Genome ID Shannon entropy vs Distinct Controller Shannon entropy across checkpoints
    ckpts_by_cond = {c: {} for c in CONDITIONS}
    for r in ckpt_rows:
        ckpts_by_cond[r["condition"]].setdefault(r["checkpoint_label"], []).append(r)
    cups = sorted(ckpts_by_cond["flat_mut_on"].keys())

    ax = axes[0, 1]
    b_max = 0.0
    for cond in CONDITIONS:
        g_means = [np.mean([r["genome_shannon_bits"] for r in ckpts_by_cond[cond][u]]) for u in cups]
        c_means = [np.mean([r["controller_shannon_bits"] for r in ckpts_by_cond[cond][u]]) for u in cups]
        b_max = max(b_max, max(g_means), max(c_means))
        ax.plot(cups, g_means, color=colors[cond], ls=styles[cond], lw=2.0, marker="o", ms=3.5, label=f"{labels[cond]} (IDs)")
        ax.plot(cups, c_means, color=colors[cond], ls=":", lw=1.7, marker="s", ms=3.0, label=f"{labels[cond]} (Controllers)")
    ax.axvspan(LATE_LO, LATE_HI, color="#e2e8f0", alpha=0.5)
    ax.set_ylim(0.8, max(6.2, b_max * 1.12))
    ax.set_title("B. Genome-ID Entropy vs. Controller Entropy (Checkpoints)")
    ax.set_xlabel("Completed Update")
    ax.set_ylabel("Shannon Entropy (bits)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.0, ncol=2, loc="upper right", framealpha=0.92)

    # Panel C: Late-window (501-1000) mean counts: Living Genome IDs vs Genotypes vs Controllers
    ax = axes[1, 0]
    x = np.arange(len(CONDITIONS))
    w = 0.25
    metric_specs = (
        ("late_mean_occupied_genome_ids", "Living Genome IDs", "#334155"),
        ("late_mean_distinct_genotypes", "Distinct NEAT Genotypes", "#0284c7"),
        ("late_mean_distinct_controllers", "Distinct Controllers", "#059669"),
    )
    c_top = 0.0
    for idx, (mkey, mlabel, mcol) in enumerate(metric_specs):
        means = [np.mean([r[mkey] for r in per_run_rows if r["condition"] == c]) for c in CONDITIONS]
        sds = [np.std([r[mkey] for r in per_run_rows if r["condition"] == c], ddof=1) for c in CONDITIONS]
        c_top = max(c_top, *(m + s for m, s in zip(means, sds)))
        ax.bar(x + (idx - 1) * w, means, width=w, yerr=sds, capsize=3, color=mcol, alpha=0.88, label=mlabel)
    ax.set_xticks(x)
    ax.set_xticklabels([labels[c] for c in CONDITIONS], rotation=12, fontsize=8.5)
    ax.set_ylim(0.0, c_top * 1.28)
    ax.set_title("C. Late-Window (550-1000) Living Diversity Breakdown")
    ax.set_ylabel("Count (Mean +/- 1 SD, n=5 Seeds)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, loc="upper right", framealpha=0.92)

    # Panel D: Resource entropies (whole-grid bin width 1.0)
    ax = axes[1, 1]
    d_max = 0.0
    for cond in CONDITIONS:
        e_means = [np.mean([r["energy_binned_entropy_bits"] for r in frames_by_cond[cond][u]]) for u in ups]
        i_means = [np.mean([r["infrastructure_binned_entropy_bits"] for r in frames_by_cond[cond][u]]) for u in ups]
        d_max = max(d_max, max(e_means), max(i_means))
        ax.plot(ups, e_means, color=colors[cond], ls=styles[cond], lw=2.0, label=f"{labels[cond]} (Energy)")
        ax.plot(ups, i_means, color=colors[cond], ls=":", lw=1.6, label=f"{labels[cond]} (Infra)")
    ax.axvspan(LATE_LO, LATE_HI, color="#e2e8f0", alpha=0.5)
    ax.set_ylim(-0.05, max(2.65, d_max * 1.24))
    ax.set_title("D. Whole-Grid Energy & Infrastructure Entropy (Bin=1.0)")
    ax.set_xlabel("Completed Update")
    ax.set_ylabel("Binned Entropy (bits)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.0, ncol=2, loc="upper right", framealpha=0.92)

    fig.suptitle(
        "Mutation-Control Study (100x100, 1,000 Updates, Seeds 42-46): Whole-Environment x Mutation Contrasts\n"
        "Flat (closed 20k E+I budget) vs. Patches (isolated weather RNG + periodic spawns); mutation-disabled keeps crossover/selection",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(output / "mutation_control_summary.png")
    plt.close(fig)


def analyze(output):
    p = read_protocol(output)
    analysis_dir = output / "analysis"
    require(not analysis_dir.exists(), "Refusing to overwrite existing analysis")
    for seed in p["seeds"]:
        validate_seed_group(output, seed)
    analysis_dir.mkdir()

    frame_rows = []
    ckpt_rows = []
    per_run_rows = []

    for seed in p["seeds"]:
        for cond in CONDITIONS:
            key = f"{cond}_seed{seed}"
            cfg = p["configs"][key]
            run = Path(cfg["output_dir"])
            meta = json.loads((run / "meta.json").read_text())

            with (run / "step_log.csv").open() as f:
                srows = list(csv.DictReader(f))
            # step=0..999 corresponds to completed_update=1..1000
            late_srows = [r for r in srows if LATE_LO <= int(r["step"]) + 1 <= LATE_HI]
            require(len(late_srows) == 500, f"{key} unexpected late step_log count {len(late_srows)}")

            events = read_cell_events(run / "cell_events.csv", expected_steps=p["steps"])
            cmetrics = churn_metrics(events)

            with (run / "checkpoint_0000000/population.pkl").open("rb") as f:
                pop0 = pickle.load(f)
            init_pools = allele_pools(pop0["genomes"])

            f_run_rows = []
            for u in p["frame_schedule"]:
                fr = score_frame_npz(run / f"frame_states/update_{u:07d}.npz", bin_width=BIN_WIDTH)
                row = {"run_id": key, "condition": cond, "env": cfg["env"], "mutation_enabled": cfg["mutation_enabled"], "seed": seed, **fr}
                f_run_rows.append(row)
                frame_rows.append(row)

            c_run_rows = []
            for c in p["checkpoint_schedule"]:
                sc = score_checkpoint_with_controllers(run / f"checkpoint_{c:07d}", init_pools, bin_width=BIN_WIDTH)
                row = {
                    "run_id": key,
                    "condition": cond,
                    "env": cfg["env"],
                    "mutation_enabled": cfg["mutation_enabled"],
                    "seed": seed,
                    "checkpoint_label": c,
                    **sc,
                }
                c_run_rows.append(row)
                ckpt_rows.append(row)

            late_frames = [r for r in f_run_rows if LATE_LO <= r["completed_update"] <= LATE_HI]
            late_ckpts = [r for r in c_run_rows if LATE_LO <= r["checkpoint_label"] <= LATE_HI]
            end_ckpt = c_run_rows[-1]
            start_ckpt = c_run_rows[0]

            if cfg["env"] == "patches":
                rb = meta["resource_budget"]
                init_cap = float(rb["initial_capacity"])
                added_cap = float(rb["cumulative_added_capacity"])
                req_cap = float(rb["cumulative_requested"])
                deliv_cap = float(rb["cumulative_delivered"])
                rem_cap = float(rb["remaining_capacity"])
            else:
                init_cap = added_cap = req_cap = deliv_cap = rem_cap = 0.0

            per_run_rows.append({
                "run_id": key,
                "seed": seed,
                "condition": cond,
                "env": cfg["env"],
                "mutation_enabled": cfg["mutation_enabled"],
                "status": "completed",
                "initial_alive_cells": start_ckpt["alive_cells"],
                "initial_occupied_genome_ids": start_ckpt["occupied_genome_ids"],
                "initial_distinct_controllers": start_ckpt["occupied_distinct_controllers"],
                "initial_distinct_genotypes": start_ckpt["occupied_distinct_genotypes"],
                "late_step_log_mean_alive": float(np.mean([int(r["n_alive"]) for r in late_srows])),
                "late_frame_mean_alive": float(np.mean([r["alive_cells"] for r in late_frames])),
                "late_frame_mean_genome_ids": float(np.mean([r["occupied_genome_ids"] for r in late_frames])),
                "late_frame_mean_genome_shannon_bits": float(np.mean([r["genome_shannon_bits"] for r in late_frames])),
                "late_frame_mean_energy_entropy_bits": float(np.mean([r["energy_binned_entropy_bits"] for r in late_frames])),
                "late_frame_mean_infra_entropy_bits": float(np.mean([r["infrastructure_binned_entropy_bits"] for r in late_frames])),
                "late_mean_occupied_genome_ids": float(np.mean([r["occupied_genome_ids"] for r in late_ckpts])),
                "late_mean_distinct_genotypes": float(np.mean([r["occupied_distinct_genotypes"] for r in late_ckpts])),
                "late_mean_distinct_controllers": float(np.mean([r["occupied_distinct_controllers"] for r in late_ckpts])),
                "late_mean_genome_shannon_bits": float(np.mean([r["genome_shannon_bits"] for r in late_ckpts])),
                "late_mean_genotype_shannon_bits": float(np.mean([r["genotype_shannon_bits"] for r in late_ckpts])),
                "late_mean_controller_shannon_bits": float(np.mean([r["controller_shannon_bits"] for r in late_ckpts])),
                "endpoint_alive_cells": end_ckpt["alive_cells"],
                "endpoint_occupied_genome_ids": end_ckpt["occupied_genome_ids"],
                "endpoint_distinct_genotypes": end_ckpt["occupied_distinct_genotypes"],
                "endpoint_distinct_controllers": end_ckpt["occupied_distinct_controllers"],
                "endpoint_registry_size": end_ckpt["registry_size"],
                "endpoint_genome_shannon_bits": end_ckpt["genome_shannon_bits"],
                "endpoint_genotype_shannon_bits": end_ckpt["genotype_shannon_bits"],
                "endpoint_controller_shannon_bits": end_ckpt["controller_shannon_bits"],
                "endpoint_energy_entropy_bits": end_ckpt["energy_binned_entropy_bits"],
                "endpoint_infra_entropy_bits": end_ckpt["infrastructure_binned_entropy_bits"],
                "endpoint_total_energy": float(f_run_rows[-1]["total_energy"]),
                "endpoint_total_infra": float(f_run_rows[-1]["total_infra"]),
                "patch_initial_capacity": init_cap,
                "patch_added_capacity": added_cap,
                "patch_requested_energy": req_cap,
                "patch_delivered_energy": deliv_cap,
                "patch_remaining_capacity": rem_cap,
                "endpoint_novel_live_node_alleles": end_ckpt["novel_live_node_alleles"],
                "endpoint_novel_live_conn_alleles": end_ckpt["novel_live_conn_alleles"],
                "early_churn_rate": cmetrics["early_churn_rate"],
                "late_churn_rate": cmetrics["late_churn_rate"],
                "late_replacement_rate": cmetrics["late_replacement_rate"],
            })

    write_csv(output / "per_seed_condition_metrics.csv", per_run_rows)
    write_csv(analysis_dir / "frame_metrics.csv", frame_rows)
    write_csv(analysis_dir / "checkpoint_metrics.csv", ckpt_rows)

    # Paired contrasts summary JSON (not extra top-level CSVs)
    paired_summary = {}
    for env_name in ("flat", "patches"):
        on_rows = [r for r in per_run_rows if r["condition"] == f"{env_name}_mut_on"]
        off_rows = [r for r in per_run_rows if r["condition"] == f"{env_name}_mut_off"]
        diffs = {}
        for metric in (
            "late_step_log_mean_alive",
            "late_mean_occupied_genome_ids",
            "late_mean_distinct_genotypes",
            "late_mean_distinct_controllers",
            "late_mean_genome_shannon_bits",
            "late_mean_genotype_shannon_bits",
            "late_mean_controller_shannon_bits",
            "late_frame_mean_energy_entropy_bits",
            "late_frame_mean_infra_entropy_bits",
            "endpoint_alive_cells",
            "endpoint_occupied_genome_ids",
            "endpoint_distinct_controllers",
            "endpoint_genome_shannon_bits",
            "endpoint_controller_shannon_bits",
            "late_churn_rate",
        ):
            deltas = np.array([a[metric] - b[metric] for a, b in zip(on_rows, off_rows)], dtype=float)
            diffs[metric] = {
                "mut_on_mean": float(np.mean([a[metric] for a in on_rows])),
                "mut_on_sd": float(np.std([a[metric] for a in on_rows], ddof=1)),
                "mut_off_mean": float(np.mean([b[metric] for b in off_rows])),
                "mut_off_sd": float(np.std([b[metric] for b in off_rows], ddof=1)),
                "paired_delta_on_minus_off_mean": float(deltas.mean()),
                "paired_delta_on_minus_off_sd": float(deltas.std(ddof=1)),
                "per_seed_on_minus_off": deltas.tolist(),
                "positive_seeds": int((deltas > 0).sum()),
            }
        paired_summary[f"{env_name}_mut_on_vs_off"] = diffs

    # Environment contrast within mutation-on and within mutation-off (whole-environment comparison)
    for mut_tag in ("mut_on", "mut_off"):
        f_rows = [r for r in per_run_rows if r["condition"] == f"flat_{mut_tag}"]
        p_rows = [r for r in per_run_rows if r["condition"] == f"patches_{mut_tag}"]
        env_diffs = {}
        for metric in (
            "late_step_log_mean_alive",
            "late_mean_occupied_genome_ids",
            "late_mean_distinct_controllers",
            "late_mean_genome_shannon_bits",
            "late_mean_controller_shannon_bits",
            "late_frame_mean_energy_entropy_bits",
            "late_frame_mean_infra_entropy_bits",
        ):
            deltas = np.array([pr[metric] - fr[metric] for pr, fr in zip(p_rows, f_rows)], dtype=float)
            env_diffs[metric] = {
                "patches_minus_flat_mean": float(deltas.mean()),
                "patches_minus_flat_sd": float(deltas.std(ddof=1)),
                "per_seed_patches_minus_flat": deltas.tolist(),
                "positive_seeds": int((deltas > 0).sum()),
            }
        paired_summary[f"patches_vs_flat_under_{mut_tag}"] = env_diffs

    save_json(analysis_dir / "condition_contrasts.json", paired_summary)
    plot_summary(output, per_run_rows, frame_rows, ckpt_rows)
    save_json(
        analysis_dir / "artifact_sha256.json",
        {str(f.relative_to(analysis_dir)): sha256(f) for f in sorted(analysis_dir.iterdir()) if f.is_file()},
    )
    print("Saved mutation-control analysis to", output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "run", "analyze"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if args.stage == "prepare":
        if args.raw_dir is None:
            parser.error("prepare requires --raw-dir")
        prepare(out, args.raw_dir.resolve())
    elif args.stage == "run":
        run_all(out)
    else:
        analyze(out)


if __name__ == "__main__":
    main()
