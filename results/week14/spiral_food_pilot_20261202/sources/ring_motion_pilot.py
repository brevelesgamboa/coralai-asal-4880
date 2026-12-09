"""Bounded ring-motion pilot: static reference, continuing downward shift, and reversal after 500."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT),
    str(ROOT / "external/coralai"),
    str(ROOT / "external/coralai/coralai/dependencies/PyTorch-NEAT"),
    str(ROOT / "external/coralai/experiments/coral_dev"),
]

from coralai.provenance import effective_configuration, simulator_fingerprint  # noqa: E402
from environments import make_env  # noqa: E402
from scripts.analyze_food_movement import initial_equality, rows as numeric_rows  # noqa: E402
from scripts.compare_food_movement import ENV  # noqa: E402
from scripts.compare_trail_reference import (  # noqa: E402
    load_resource,
    load_state,
    require,
    save_json,
    sha256,
    write_csv,
)
from scripts.demo_controller_lookup_fix import read_rows  # noqa: E402
from scripts.dense_food_reversal import (  # noqa: E402
    display_rgb,
    endpoint_metrics,
    load_visual,
    native_crop,
    verify_kernel,
)
from scripts.food_geometry_pilot import substrate  # noqa: E402
from scripts.food_movement_records import validate_run_identity  # noqa: E402
from scripts.measure_behavior_change import (  # noqa: E402
    churn_metrics,
    per_update_event_rates,
    read_cell_events,
)
from scripts.render_food_gui_style import (  # noqa: E402
    EMPTY,
    ORANGE,
    PAGE,
    WHITE,
    font,
    outline_pixels,
    viewer_for_saved_states,
)
from scripts.score_entropy import shannon_bits  # noqa: E402
from scripts.temporal_robustness import change_summary  # noqa: E402

CONDITIONS = ("static", "continuing", "reversing")
MOVING = ("continuing", "reversing")
SEEDS = (42, 43)
COMMON_UPDATES = list(range(0, 1001, 10))
DENSE_UPDATES = list(range(450, 801, 5))
MOVING_UPDATES = sorted(set(COMMON_UPDATES) | set(DENSE_UPDATES))
WORLD = (0, 0, 400, 400)
CLOSEUP = (150, 55, 250, 155)
NEUTRAL = (176, 189, 206)
SUBTEXT = (174, 190, 207)
OVERVIEW_SIZE = (1920, 920)
CLOSEUP_SIZE = (1600, 1016)
LANDMARKS = (0, 120, 130, 500, 620, 630, 750, 800, 1000)


def load_plan():
    plan = json.loads((ROOT / "configs/ring_motion_pilot.json").read_text())
    require(
        plan["seeds"] == list(SEEDS)
        and plan["steps"] == 1000
        and plan["shape"] == 400
        and plan["common_capture_interval"] == 10
        and plan["dense_window"] == [450, 800]
        and plan["dense_capture_interval"] == 5
        and plan["shift_interval"] == 125
        and plan["shift_cells"] == 2
        and plan["reverse_after_update"] == 500
        and plan["resource_layout"] == {"kind": "ring", "center": [199.5, 199.5], "radius": 112.0}
        and plan["closeup_roi_xyxy"] == list(CLOSEUP),
        "Ring motion pilot plan changed unexpectedly",
    )
    return plan


def displacement(condition, update):
    if condition == "static":
        return 0
    moves = update // 125
    if condition == "continuing":
        return 2 * moves
    if condition == "reversing":
        return 2 * (min(moves, 4) - max(moves - 4, 0))
    raise ValueError(f"Unsupported condition: {condition}")


def configs_for(raw):
    plan = load_plan()
    reference = json.loads((ROOT / "configs/food_direction_change/continues.json").read_text())
    result = {}
    for seed in SEEDS:
        for condition in CONDITIONS:
            config = json.loads(json.dumps(reference))
            config.update(seed=seed, screenshot_interval=1000, max_screenshots=2)
            config["env_options"]["resource_layout"] = plan["resource_layout"]
            if condition == "static":
                config["env_options"].update(shift_interval=0, reverse_after_update=0)
            elif condition == "continuing":
                config["env_options"].update(shift_interval=125, reverse_after_update=0)
            else:
                config["env_options"].update(shift_interval=125, reverse_after_update=500)
            key = f"{condition}_seed{seed}"
            result[key] = effective_configuration(config) | {"output_dir": str(raw / key / "run")}
    return result


def check_static_compatibility(static_results_dir, configs, expected_capacity):
    static_dir = Path(static_results_dir)
    protocol_path = static_dir / "protocol.json"
    require(protocol_path.is_file(), f"Missing static protocol: {protocol_path}")
    static_protocol = json.loads(protocol_path.read_text())
    current_fp = simulator_fingerprint()
    reasons = []
    if static_protocol.get("simulator_provenance") != current_fp:
        reasons.append("Static protocol simulator_provenance differs from current simulator")
    reused_runs = {}
    intended_diffs = {}
    run_hashes = {}
    for seed in SEEDS:
        static_key = f"ring_seed{seed}"
        run_dir = Path(static_protocol["raw_directory"]) / static_key / "run"
        if not run_dir.is_dir():
            reasons.append(f"Missing raw static run directory: {run_dir}")
            continue
        expected_static = effective_configuration(configs[f"static_seed{seed}"])
        meta = validate_run_identity(run_dir, expected_static)
        if meta["simulator_provenance"] != current_fp:
            reasons.append(f"{static_key} runtime simulator_provenance differs")
        index = json.loads((run_dir / "visual_states/index.json").read_text())
        if [r["completed_update"] for r in index["captures"]] != COMMON_UPDATES:
            reasons.append(f"{static_key} missing common 10-update captures")
        if index["channels"] != [0, 1, 12]:
            reasons.append(f"{static_key} visual channels differ")
        with (run_dir / "resource_metrics.csv").open() as f:
            res_updates = [int(r["completed_update"]) for r in csv.DictReader(f)]
        if res_updates != list(range(1001)):
            reasons.append(f"{static_key} incomplete resource_metrics.csv")
        read_cell_events(run_dir / "cell_events.csv", expected_steps=1000)
        for required_path in (
            run_dir / "initial_state.pt",
            run_dir / "checkpoint_0000000/population.pkl",
            run_dir / "checkpoint_0001000/substrate.pt",
        ):
            if not required_path.is_file():
                reasons.append(f"{static_key} missing {required_path.name}")
        cap0 = load_visual(run_dir, 0, index)["capacity"]
        if not np.array_equal(cap0, expected_capacity):
            reasons.append(f"{static_key} initial ring capacity does not match protocol")
        reused_runs[str(seed)] = str(run_dir)
        run_hashes[static_key] = {
            "meta_sha256": sha256(run_dir / "meta.json"),
            "config_sha256": sha256(run_dir / "config.json"),
            "initial_state_sha256": sha256(run_dir / "initial_state.pt"),
            "visual_index_sha256": sha256(run_dir / "visual_states/index.json"),
            "resource_metrics_sha256": sha256(run_dir / "resource_metrics.csv"),
            "cell_events_sha256": sha256(run_dir / "cell_events.csv"),
        }
        for m_cond in MOVING:
            m_cfg = effective_configuration(configs[f"{m_cond}_seed{seed}"])
            diffs = {}
            for k in sorted(set(expected_static) | set(m_cfg)):
                if k == "env_options":
                    eo_s, eo_m = expected_static[k], m_cfg[k]
                    eo_diffs = {
                        ek: {"static": eo_s.get(ek), m_cond: eo_m.get(ek)}
                        for ek in sorted(set(eo_s) | set(eo_m))
                        if eo_s.get(ek) != eo_m.get(ek)
                    }
                    if eo_diffs:
                        diffs["env_options"] = eo_diffs
                elif expected_static.get(k) != m_cfg.get(k):
                    diffs[k] = {"static": expected_static.get(k), m_cond: m_cfg.get(k)}
            intended_diffs[f"{m_cond}_vs_static_seed{seed}"] = diffs

    return {
        "compatible": len(reasons) == 0,
        "reasons": reasons,
        "static_protocol_path": str(protocol_path),
        "static_protocol_sha256": sha256(protocol_path),
        "reused_runs": reused_runs,
        "run_hashes": run_hashes,
        "intended_config_differences": intended_diffs,
        "recording_differences": "Reused static references retain 101 common captures (0,10,...,1000); moving runs add 35 dense captures (455,465,...,795) via --visual-recording-spec without fabricating intermediate static frames.",
        "logging_or_source_differences": "None; simulator_provenance (all Coralai and PyTorch-NEAT Python sources, neat.config, package versions, Python version) is identical.",
    }


def verify_ring_motion_geometry(env_options, expected_capacity):
    """Verify TrailEnvironment translation schedule, no boundary wrap, and depletion conservation."""
    results = {}
    for condition in CONDITIONS:
        opts = dict(env_options)
        if condition == "static":
            opts.update(shift_interval=0, reverse_after_update=0)
        elif condition == "continuing":
            opts.update(shift_interval=125, reverse_after_update=0)
        else:
            opts.update(shift_interval=125, reverse_after_update=500)
        env = make_env("trail", 4, opts)
        sub = substrate()
        env.seed(sub)
        require(np.array_equal(env._capacity.numpy(), expected_capacity), "Initial ring capacity mismatch")
        depleted = torch.from_numpy(expected_capacity.copy())
        y_min, y_max = 400, -1
        for u in range(1, 1001):
            env.step(sub)
            depleted.sub_(depleted.clamp(max=0.02)).clamp_(min=0)
            d = displacement(condition, u)
            expected = torch.roll(depleted, d, dims=1)
            require(torch.equal(env._capacity, expected), f"{condition} update {u} reserve mismatch")
            ys = torch.where(env._capacity > 0)[1]
            cur_min, cur_max = int(ys.min()), int(ys.max())
            require(0 < cur_min and cur_max < 399, f"{condition} update {u} clips/wraps boundary: [{cur_min}, {cur_max}]")
            y_min, y_max = min(y_min, cur_min), max(y_max, cur_max)
            if condition == "reversing" and u == 500:
                require(d == 8, "Update 500 must retain downward shift (+8)")
            if condition == "reversing" and u == 625:
                require(d == 6, "First reversed shift must occur at 625 (+6)")
        results[condition] = {
            "final_displacement_y": displacement(condition, 1000),
            "y_bounds_over_1000_updates": [y_min, y_max],
            "wraparound_or_clipping": False,
        }
    return results


def prepare(output, raw, static_dir=None, rerun_static=False):
    require(not output.exists() and not raw.exists(), "Refusing to overwrite protocol or raw recordings")
    output.parent.mkdir(parents=True, exist_ok=True)
    raw.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(raw.parent).free
    require(free > 4 * 1024**3, "Require >4 GiB free for ring motion recordings and exports")

    plan = load_plan()
    static_results_dir = Path(static_dir) if static_dir else (ROOT / plan["static_geometry_results_dir"])
    configs = configs_for(raw)

    static_env = make_env("trail", 4, configs["static_seed42"]["env_options"])
    s = substrate()
    static_env.seed(s)
    cap = static_env.resource_state()["capacity"].numpy().copy()
    mask = cap > 0
    values = np.sort(cap[mask])
    require(int(mask.sum()) == 7374, "Expected 7374 ring cells")
    motion_preflight = verify_ring_motion_geometry(configs["static_seed42"]["env_options"], cap)

    compatibility = check_static_compatibility(static_results_dir, configs, cap)
    if not compatibility["compatible"] and not rerun_static:
        raise ValueError("Static references incompatible and --rerun-static not set: " + "; ".join(compatibility["reasons"]))
    reused_static = compatibility["compatible"] and not rerun_static

    if reused_static:
        for seed in SEEDS:
            configs[f"static_seed{seed}"]["output_dir"] = compatibility["reused_runs"][str(seed)]

    planned_conditions = MOVING if reused_static else CONDITIONS
    planned_keys = [f"{c}_seed{seed}" for seed in SEEDS for c in planned_conditions]

    output.mkdir()
    (output / "configs").mkdir()
    (output / "sources").mkdir()
    np.savez_compressed(output / "initial_reserves.npz", ring=cap)
    for key in planned_keys:
        save_json(output / "configs" / f"{key}.json", configs[key])
    save_json(
        output / "visual_spec.json",
        {
            "updates": MOVING_UPDATES,
            "common_updates": COMMON_UPDATES,
            "dense_updates": DENSE_UPDATES,
            "common_interval": 10,
            "dense_interval": 5,
            "dense_window": [450, 800],
            "phase": "after all completed-update operations",
        },
    )
    save_json(output / "static_compatibility.json", compatibility)
    sources = [
        Path(__file__),
        ROOT / "configs/ring_motion_pilot.json",
        ROOT / "scripts/food_geometry_pilot.py",
        ROOT / "scripts/dense_food_reversal.py",
        ROOT / "scripts/analyze_food_movement.py",
        ROOT / "external/coralai/experiments/coral_dev/resource_geometry.py",
        ROOT / "external/coralai/experiments/coral_dev/environments.py",
    ]
    for p in sources:
        shutil.copy2(p, output / "sources" / p.name)

    protocol = {
        "schema_version": 1,
        "seeds": list(SEEDS),
        "conditions": list(CONDITIONS),
        "reused_static": reused_static,
        "static_runs": compatibility["reused_runs"] if reused_static else {},
        "planned_simulations": planned_keys,
        "steps": 1000,
        "shape": [400, 400],
        "common_captures": COMMON_UPDATES,
        "dense_captures": DENSE_UPDATES,
        "moving_captures": MOVING_UPDATES,
        "closeup_roi_xyxy": list(CLOSEUP),
        "configs": configs,
        "motion_preflight": motion_preflight,
        "budget": {
            "mask_area": int(mask.sum()),
            "total_capacity": float(cap.sum(dtype=np.float64)),
            "per_cell_min": float(values.min()),
            "per_cell_max": float(values.max()),
            "per_cell_mean": float(values.mean(dtype=np.float64)),
            "capacity_multiset_sha256": hashlib.sha256(values.tobytes()).hexdigest(),
            "environment": static_env.to_dict(),
        },
        "raw_directory": str(raw),
        "checkpoint_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "branch": subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip(),
        "simulator_provenance": simulator_fingerprint(),
        "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in sources},
        "input_sha256": {
            str(p.relative_to(output)): sha256(p)
            for p in [
                *sorted((output / "configs").glob("*.json")),
                output / "visual_spec.json",
                output / "initial_reserves.npz",
                output / "static_compatibility.json",
            ]
        },
        "disk_free_bytes": free,
        "disk_budget_bytes": 4 * 1024**3,
        "environment": ENV,
        "notes": "Exploratory ring motion pilot comparing static, continuing (+2y/125u), and reversing (reverse_after_update=500, first upward shift at 625) across seeds 42 and 43.",
    }
    save_json(output / "protocol.json", protocol)
    (output / "source_changes.patch").write_bytes(
        subprocess.check_output(["git", "diff", "HEAD", "--", "external/coralai"], cwd=ROOT)
    )
    repro_lines = [
        "#!/bin/sh",
        "set -eu",
        'repo_dir=$(CDPATH= cd -- "$(dirname -- "$0")/../../.." && pwd)',
        'cd "$repo_dir"',
        'python_bin=${CORALAI_PYTHON:-.venv/bin/python}',
        'protocol_dir=${1:?Pass a fresh protocol/output directory}',
        'raw_dir=${2:?Pass a fresh raw-recording directory}',
        "export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TI_CPU_MAX_NUM_THREADS=1 MPLBACKEND=Agg",
        '"$python_bin" scripts/ring_motion_pilot.py prepare --output-dir "$protocol_dir" --raw-dir "$raw_dir"',
        '"$python_bin" scripts/ring_motion_pilot.py run --output-dir "$protocol_dir"',
        '"$python_bin" scripts/ring_motion_pilot.py analyze --output-dir "$protocol_dir"',
    ]
    (output / "reproduce.sh").write_text("\n".join(repro_lines) + "\n")
    print(
        json.dumps(
            {
                "protocol": str(output / "protocol.json"),
                "reused_static": reused_static,
                "planned_simulations": planned_keys,
                "motion_preflight": motion_preflight,
                "disk_free_GiB": free / 1024**3,
            },
            indent=2,
        ),
        flush=True,
    )


def read_protocol(output, check_source=False):
    p = json.loads((output / "protocol.json").read_text())
    for f, h in p["input_sha256"].items():
        require(sha256(output / f) == h, "Frozen protocol input changed: " + f)
    if check_source:
        require(simulator_fingerprint() == p["simulator_provenance"], "Simulator source differs from frozen protocol")
        for f, h in p["source_sha256"].items():
            require(sha256(ROOT / f) == h, "Frozen source changed: " + f)
    return p


def run_dir_for(protocol, condition, seed):
    if condition == "static" and protocol["reused_static"]:
        return Path(protocol["static_runs"][str(seed)])
    return Path(protocol["raw_directory"]) / f"{condition}_seed{seed}" / "run"


def validate_run(output, condition, seed):
    p = read_protocol(output)
    run = run_dir_for(p, condition, seed)
    c = p["configs"][f"{condition}_seed{seed}"]
    expected_updates = COMMON_UPDATES if (condition == "static" and p["reused_static"]) else MOVING_UPDATES
    meta = validate_run_identity(run, c)
    require(meta["simulator_provenance"] == p["simulator_provenance"], f"{condition}_seed{seed} simulator fingerprint differs")
    index = json.loads((run / "visual_states/index.json").read_text())
    require([r["completed_update"] for r in index["captures"]] == expected_updates, f"{condition}_seed{seed} capture schedule incomplete")
    require(index["channels"] == [0, 1, 12] and index["effective_config"] == json.loads((run / "config.json").read_text()), "Visual identity differs")
    require(
        index["config_sha256"] == hashlib.sha256(json.dumps(index["effective_config"], sort_keys=True).encode()).hexdigest(),
        "Config hash differs",
    )
    with (run / "resource_metrics.csv").open() as f:
        resources = list(csv.DictReader(f))
    require([int(r["completed_update"]) for r in resources] == list(range(1001)), "Resource log incomplete")
    events = read_cell_events(run / "cell_events.csv", expected_steps=1000)
    require(
        np.array_equal(events["before"], [int(r["occupied_cells"]) for r in resources[:-1]])
        and np.array_equal(events["after"], [int(r["occupied_cells"]) for r in resources[1:]]),
        "Event/resource alignment differs",
    )
    with np.load(output / "initial_reserves.npz") as saved:
        initial = saved["ring"].copy()
    reserve = torch.from_numpy(initial.copy())
    requested = 0.0
    for u in range(1001):
        if u:
            injection = reserve.clamp(max=0.02)
            requested += float(injection.double().sum())
            reserve.sub_(injection).clamp_(min=0)
        r = resources[u]
        require(
            abs(float(r["cumulative_requested"]) - requested) < 1e-7
            and abs(float(r["remaining_capacity"]) - float(reserve.double().sum())) < 1e-7,
            "Independent reserve budget differs",
        )
        if u in expected_updates:
            data = load_visual(run, u, index)
            d = displacement(condition, u)
            expected_cap = torch.roll(reserve, d, dims=1).numpy()
            require(np.array_equal(data["capacity"], expected_cap), f"{condition}_seed{seed} u={u} reserve/shift mismatch")
            ys = np.where(data["capacity"] > 0)[1]
            require(int(ys.min()) > 0 and int(ys.max()) < 399, f"{condition}_seed{seed} u={u} wraps/clips boundary")
            occupied = data["genome"] >= 0
            source = data["capacity"] > 0
            require(
                int(occupied.sum()) == int(r["occupied_cells"])
                and int((occupied & source).sum()) == int(r["occupied_inside_source"])
                and int((occupied & ~source).sum()) == int(r["occupied_outside_source"])
                and int(source.sum()) == int(r["source_cells"]),
                "Capture occupancy alignment differs",
            )
            for label, plane in (("total_energy", 0), ("total_infra", 1)):
                require(abs(float(r[label]) - float(data["planes"][plane].sum(dtype=np.float64))) < 1e-7, "Capture channel/resource mismatch")
            if u in (0, 1000):
                state = load_state(run, u).numpy()
                require(
                    np.array_equal(state[0, [0, 1, 12]], data["planes"]) and np.array_equal(state[0, 13], data["genome"]),
                    "Initial/final full states differ from captures",
                )
                checkpoint = torch.load(run / f"checkpoint_{u:07d}/substrate.pt", weights_only=True, map_location="cpu").numpy()
                require(np.array_equal(state, checkpoint), "Full state/checkpoint mismatch")
    return {
        "key": f"{condition}_seed{seed}",
        "reused": condition == "static" and p["reused_static"],
        "completed_steps": 1000,
        "captures": len(expected_updates),
        "resource_checks": 1001,
        "event_rows": 1000,
        "source_identity_valid": True,
        "embedded_timestamps_valid": True,
        "budget_and_translation_valid": True,
    }


def _prefix_comparison(run_a, run_b, updates, upto_capture_inclusive, upto_log_inclusive, require_equal=True):
    idx_a = json.loads((run_a / "visual_states/index.json").read_text())
    idx_b = json.loads((run_b / "visual_states/index.json").read_text())
    map_a = {r["completed_update"]: r for r in idx_a["captures"]}
    map_b = {r["completed_update"]: r for r in idx_b["captures"]}
    max_plane_diff = 0.0
    max_occ_diff = 0
    all_hashes_equal = True
    for u in updates:
        if u > upto_capture_inclusive:
            continue
        va, vb = load_visual(run_a, u, idx_a), load_visual(run_b, u, idx_b)
        require(np.array_equal(va["capacity"], vb["capacity"]), f"Pre-divergence capacity differs at u={u}")
        plane_diff = float(np.max(np.abs(va["planes"] - vb["planes"])))
        occ_diff = int(np.count_nonzero((va["genome"] >= 0) != (vb["genome"] >= 0)))
        max_plane_diff = max(max_plane_diff, plane_diff)
        max_occ_diff = max(max_occ_diff, occ_diff)
        if map_a[u]["state_sha256"] != map_b[u]["state_sha256"]:
            all_hashes_equal = False
    res_a = {int(r["completed_update"]): r for r in numeric_rows(run_a / "resource_metrics.csv")}
    res_b = {int(r["completed_update"]): r for r in numeric_rows(run_b / "resource_metrics.csv")}
    res_diffs = {
        k: max(abs(res_a[u][k] - res_b[u][k]) for u in range(upto_log_inclusive + 1))
        for k in res_a[0]
        if k != "completed_update"
    }
    ev_a = read_rows(run_a / "cell_events.csv")[:upto_log_inclusive]
    ev_b = read_rows(run_b / "cell_events.csv")[:upto_log_inclusive]
    events_equal = ev_a == ev_b
    if require_equal:
        require(all_hashes_equal and max_plane_diff == 0.0 and max_occ_diff == 0 and events_equal,
                f"Expected bitwise physical identity through update {upto_log_inclusive}")
        require(max(res_diffs.values()) == 0.0, f"Resource logs differ through update {upto_log_inclusive}")
    return {
        "upto_captured_update": upto_capture_inclusive,
        "upto_logged_update": upto_log_inclusive,
        "full_state_hashes_equal": all_hashes_equal,
        "max_abs_plane_difference": max_plane_diff,
        "max_differing_occupied_cells": max_occ_diff,
        "resource_log_max_abs_differences": res_diffs,
        "cell_events_equal": events_equal,
    }


def validate_seed(output, seed):
    p = read_protocol(output)
    runs = {c: run_dir_for(p, c, seed) for c in CONDITIONS}
    run_checks = [validate_run(output, c, seed) for c in CONDITIONS]
    init = initial_equality(runs)
    pre_shift_continuing = _prefix_comparison(runs["static"], runs["continuing"], COMMON_UPDATES, 120, 124, require_equal=True)
    pre_shift_reversing = _prefix_comparison(runs["static"], runs["reversing"], COMMON_UPDATES, 120, 124, require_equal=True)
    common_moving = _prefix_comparison(runs["continuing"], runs["reversing"], MOVING_UPDATES, 620, 624, require_equal=True)
    # Also verify exact log/event equality through 624 (just before first reversed shift at 625)
    res_c = {int(r["completed_update"]): r for r in numeric_rows(runs["continuing"] / "resource_metrics.csv")}
    res_r = {int(r["completed_update"]): r for r in numeric_rows(runs["reversing"] / "resource_metrics.csv")}
    for u in range(625):
        require(res_c[u] == res_r[u], f"Seed {seed}: continuing/reversing resource_metrics differ at u={u}")
    ev_c = read_rows(runs["continuing"] / "cell_events.csv")
    ev_r = read_rows(runs["reversing"] / "cell_events.csv")
    require(ev_c[:624] == ev_r[:624], f"Seed {seed}: continuing/reversing cell_events differ through 624")
    # Confirm food fields first differ at 625
    vc625 = load_visual(runs["continuing"], 625)
    vr625 = load_visual(runs["reversing"], 625)
    require(not np.array_equal(vc625["capacity"], vr625["capacity"]), f"Seed {seed}: expected food difference at 625")
    first_occ_diff_dense = None
    for u in MOVING_UPDATES:
        if u >= 625:
            vc, vr = load_visual(runs["continuing"], u), load_visual(runs["reversing"], u)
            if not np.array_equal(vc["genome"] >= 0, vr["genome"] >= 0):
                first_occ_diff_dense = u
                break
    first_occ_diff_log = next((u for u in range(1001) if res_c[u]["occupied_cells"] != res_r[u]["occupied_cells"]), None)
    result = {
        "seed": seed,
        "runs": run_checks,
        "initial_equality": init,
        "pre_shift_vs_static_through_124": {
            "continuing": pre_shift_continuing,
            "reversing": pre_shift_reversing,
        },
        "continuing_vs_reversing_through_624": {
            **common_moving,
            "resource_metrics_equal_through_624": True,
            "cell_events_equal_through_624": True,
            "first_food_difference_update": 625,
            "first_captured_occupancy_difference_update": first_occ_diff_dense,
            "first_per_update_total_occupancy_difference": first_occ_diff_log,
        },
    }
    save_json(output / f"seed{seed}_validation.json", result)
    return result


def run_all(output):
    p = read_protocol(output, check_source=True)
    raw = Path(p["raw_directory"])
    raw.mkdir(parents=True, exist_ok=False)
    status = {}
    environment = os.environ | ENV
    environment["PYTHONPATH"] = os.pathsep.join([
        str(ROOT / "external/coralai"),
        str(ROOT / "external/coralai/coralai/dependencies/PyTorch-NEAT"),
    ])
    shutil.copy2(output / "protocol.json", raw / "protocol.json")
    conditions_to_run = MOVING if p["reused_static"] else CONDITIONS
    for seed in SEEDS:
        failed = []
        for condition in conditions_to_run:
            read_protocol(output, check_source=True)
            key = f"{condition}_seed{seed}"
            folder = raw / key
            folder.mkdir()
            command = [
                sys.executable,
                "-B",
                str(ROOT / "external/coralai/experiments/coral_dev/headless_coral.py"),
                "--config",
                str(output / "configs" / f"{key}.json"),
                "--visual-recording-spec",
                str(output / "visual_spec.json"),
            ]
            save_json(folder / "command.json", command)
            status[key] = {"state": "running", "command": command}
            save_json(output / "execution_status.json", status)
            print("Running", key, flush=True)
            try:
                with (folder / "console.log").open("w") as stream:
                    subprocess.run(command, cwd=ROOT, env=environment, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=1800)
                status[key] = {"state": "completed", "validation": validate_run(output, condition, seed)}
                print("Validated", key, flush=True)
            except (subprocess.SubprocessError, ValueError, OSError) as error:
                status[key] = {"state": "failed", "error": str(error)}
                failed.append(key)
            save_json(output / "execution_status.json", status)
        require(not failed, "Failed runs isolated; blocking second seed: " + str(failed))
        validate_seed(output, seed)
        print("SEED GATE PASSED:", seed, flush=True)
    print("Ring motion simulations completed and validated.", flush=True)


def geom_masks(initial_mask, condition, update):
    d = displacement(condition, update)
    translated = np.roll(initial_mask, d, axis=1)
    return {
        "displacement_y": d,
        "initial": initial_mask,
        "translated": translated,
        "initial_only": initial_mask & ~translated,
        "current_only": translated & ~initial_mask,
        "overlap": initial_mask & translated,
    }


def _frac(count, area):
    return float(count / area) if area > 0 else ""


def region_counts(occupied, masks, actual_food_mask):
    result = {}
    for label in ("initial", "translated", "initial_only", "current_only", "overlap"):
        m = masks[label]
        area = int(m.sum())
        cnt = int((occupied & m).sum())
        result[f"{label}_area"] = area
        result[f"in_{label}"] = cnt
        result[f"frac_{label}"] = _frac(cnt, area)
    act_area = int(actual_food_mask.sum())
    act_cnt = int((occupied & actual_food_mask).sum())
    result["actual_food_area"] = act_area
    result["in_actual_food"] = act_cnt
    result["frac_actual_food"] = _frac(act_cnt, act_area)
    return result


def dashed_outline(mask, roi, scale, width, dash):
    raw = outline_pixels(mask.T > 0, roi, scale, width)
    yy, xx = np.indices(raw.shape)
    return raw & (((yy + xx) // dash) % 2 == 0)


def panel_dual_outline(rgb, initial_mask, current_mask, roi, scale, outline_width, dash):
    x0, y0, x1, y1 = roi
    base = np.array(
        Image.fromarray(rgb).crop(roi).resize(((x1 - x0) * scale, (y1 - y0) * scale), Image.Resampling.NEAREST)
    )
    o_curr = outline_pixels(current_mask.T > 0, roi, scale, outline_width)
    o_init = dashed_outline(initial_mask, roi, scale, outline_width, dash)
    base[o_curr] = ORANGE
    base[o_init] = NEUTRAL
    return Image.fromarray(base), o_init, o_curr


def direction_label(condition, update):
    d = displacement(condition, update)
    if condition == "static":
        return "STATIC | shift +0y cells"
    if condition == "continuing":
        return f"DOWN (+2y / 125u) | shift +{d}y cells"
    if update < 500:
        return f"DOWN (+2y / 125u) | shift +{d}y cells"
    if update < 625:
        return f"DOWN (+2y) | turn armed; next UP at 625 (+{d}y)"
    if update == 1000:
        return "UP (-2y / 125u) | returned to +0y"
    return f"UP (-2y / 125u) | shift +{d}y cells"


def compose_overview(pair, seed, update, scales, initial_mask):
    canvas = Image.new("RGB", OVERVIEW_SIZE, PAGE)
    d = ImageDraw.Draw(canvas)
    d.text((40, 14), f"NEAT Coralai | ring motion pilot | seed {seed} | completed update {update:04d} / 1000", font=font(28, True), fill=WHITE)
    d.text((40, 50), "Solid orange = current food reserve (>0)   |   Dashed gray = initial ring footprint   |   RGB = E / I / rotation (empty dark)", font=font(20), fill=ORANGE)
    for cond, x in zip(CONDITIONS, (40, 680, 1320)):
        data = pair[cond]
        rgb = display_rgb(data, scales)
        curr_mask = data["capacity"] > 0
        p, _, _ = panel_dual_outline(rgb, initial_mask, curr_mask, WORLD, 1, 1, 2)
        p = p.resize((560, 560), Image.Resampling.NEAREST)
        canvas.paste(p, (x, 160))
        d.text((x, 90), cond.upper(), font=font(27, True), fill=WHITE)
        d.text((x, 124), direction_label(cond, update), font=font(19), fill=SUBTEXT if cond == "static" else ORANGE)
        occ = data["genome"] >= 0
        _, gcounts = np.unique(data["genome"][occ], return_counts=True)
        masks = geom_masks(initial_mask, cond, update)
        rc = region_counts(occ, masks, curr_mask)
        d.text((x, 734), f"Occupied {int(occ.sum()):,} | H {shannon_bits(gcounts):.2f} bits | actual food {rc['in_actual_food']:,}/{rc['actual_food_area']:,}", font=font(19), fill=WHITE)
        d.text((x, 764), f"Initial ring {rc['in_initial']:,}/7,374 ({rc['frac_initial']:.1%}) | translated geom {rc['in_translated']:,}/7,374 ({rc['frac_translated']:.1%})", font=font(18), fill=SUBTEXT)
        if rc["initial_only_area"] > 0:
            line3 = f"Initial-only {rc['in_initial_only']:,}/{rc['initial_only_area']:,} ({rc['frac_initial_only']:.1%}) | Current-only {rc['in_current_only']:,}/{rc['current_only_area']:,} ({rc['frac_current_only']:.1%})"
        else:
            line3 = "Initial-only: 0 cells (at initial ring) | Current-only: 0 cells"
        d.text((x, 794), line3, font=font(18), fill=NEUTRAL if rc["initial_only_area"] > 0 else SUBTEXT)
    d.text((40, 845), "Sample-wise counts at completed updates; occupancy redistribution does not establish organism locomotion or adaptation.", font=font(18), fill=SUBTEXT)
    d.text((40, 875), "Fixed full-world camera: 400x400 at 1.4x nearest | Fixed shared RGB max scales across all 6 runs | 10 updates/frame | 5 fps (50 updates/s) | No interpolation", font=font(17), fill=WHITE)
    return canvas


def locator_inset(initial_mask):
    image = np.empty((400, 400, 3), dtype=np.uint8)
    image[:] = EMPTY
    image[initial_mask.T] = (103, 121, 140)
    inset = Image.fromarray(image).resize((100, 100), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(inset)
    x0, y0, x1, y1 = CLOSEUP
    draw.rectangle((x0 // 4, y0 // 4, x1 // 4 - 1, y1 // 4 - 1), outline=WHITE, width=2)
    draw.rectangle((0, 0, 99, 99), outline=(103, 121, 140), width=1)
    return inset


def compose_closeup(pair, previous, seed, update, scales, initial_mask, inset):
    canvas = Image.new("RGB", CLOSEUP_SIZE, PAGE)
    d = ImageDraw.Draw(canvas)
    d.text((60, 14), f"NEAT Coralai | continuing vs reversing close-up | seed {seed} | completed update {update:04d} / 1000", font=font(27, True), fill=WHITE)
    d.text((1175, 22), f"Crop x{CLOSEUP[0]}:{CLOSEUP[2]}, y{CLOSEUP[1]}:{CLOSEUP[3]} | 7x nearest", font=font(18), fill=SUBTEXT)
    if update < 500:
        cue = "Identical downward shift schedules before update 500"
    elif update < 625:
        cue = "Reversal armed after 500; physical trajectories remain identical until 625"
    else:
        cue = "First reversed shift at 625: continuing moves DOWN (+2y), reversing moves UP (-2y)"
    d.text((60, 52), cue, font=font(21), fill=ORANGE if update >= 625 else WHITE)
    x0, y0, x1, y1 = CLOSEUP
    roi_init = initial_mask[x0:x1, y0:y1]
    roi_init_area = int(roi_init.sum())
    for cond, x in zip(MOVING, (60, 840)):
        data = pair[cond]
        rgb = display_rgb(data, scales)
        curr_mask = data["capacity"] > 0
        p, _, _ = panel_dual_outline(rgb, initial_mask, curr_mask, CLOSEUP, 7, 2, 7)
        canvas.paste(p, (x, 155))
        d.text((x, 90), cond.upper(), font=font(26, True), fill=WHITE)
        d.text((x, 122), direction_label(cond, update), font=font(19), fill=ORANGE)
        m = endpoint_metrics(previous[cond], data, CLOSEUP)
        roi_occ = data["genome"][x0:x1, y0:y1] >= 0
        roi_curr = curr_mask[x0:x1, y0:y1]
        in_init = int((roi_occ & roi_init).sum())
        in_curr = int((roi_occ & roi_curr).sum())
        tx = x if cond == "continuing" else x + 30
        d.text((tx, 870), f"ROI occupied {m['occupied']:,} | persistent {m['persistent_occupied']:,} | +{m['gains']:,} / -{m['losses']:,}", font=font(19), fill=WHITE)
        d.text((tx, 898), f"ROI in initial {in_init:,}/{roi_init_area:,} | in current {in_curr:,}/{int(roi_curr.sum()):,}", font=font(19), fill=SUBTEXT)
        note = "Start of dense window (450); interval counts begin next frame" if update == 450 else "vs previous 5-update frame; top-arc locator at center"
        d.text((tx, 926), note, font=font(17), fill=SUBTEXT)
    canvas.paste(inset, (750, 865))
    d.text((60, 976), "RGB: energy / infra / rotation (shared full-world max scales) | Solid orange: reserve > 0 | Dashed gray: initial ring | 5 updates/frame | 4 fps (20 updates/s) | No interpolation", font=font(17), fill=WHITE)
    return canvas


def encode_and_verify(frames_dir, path, fps, expected_count, size):
    cmd = [
        "ffmpeg", "-v", "error", "-framerate", str(fps), "-i", str(frames_dir / "frame_%04d.png"),
        "-frames:v", str(expected_count), "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "16",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    probe = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
             "-show_entries", "stream=width,height,nb_read_frames,r_frame_rate,duration", "-of", "json", str(path)],
            text=True,
        )
    )["streams"][0]
    require(
        int(probe["nb_read_frames"]) == expected_count
        and [int(probe["width"]), int(probe["height"])] == list(size)
        and probe["r_frame_rate"] == f"{fps}/1"
        and abs(float(probe["duration"]) - expected_count / fps) < 0.01,
        f"Video check failed for {path.name}: {probe}",
    )
    decoder = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    max_frame_mae = 0.0
    max_header_mae = 0.0
    byte_count = size[0] * size[1] * 3
    try:
        for i in range(expected_count):
            raw = bytearray()
            while len(raw) < byte_count:
                piece = decoder.stdout.read(byte_count - len(raw))
                require(bool(piece), f"Truncated video {path.name} at frame {i}")
                raw.extend(piece)
            decoded = np.frombuffer(raw, dtype=np.uint8).reshape(size[1], size[0], 3)
            with Image.open(frames_dir / f"frame_{i:04d}.png") as orig_img:
                orig = np.asarray(orig_img.convert("RGB"))
            err = np.abs(decoded.astype(np.int16) - orig.astype(np.int16))
            mae = float(err.mean())
            header_mae = float(err[:85].mean())
            require(header_mae < 5.0, f"Unclear header labels in {path.name} frame {i}: {header_mae}")
            require(mae < 12.0, f"Excessive video encoding error in {path.name} frame {i}: {mae}")
            max_frame_mae = max(max_frame_mae, mae)
            max_header_mae = max(max_header_mae, header_mae)
        require(not decoder.stdout.read(1), f"Unexpected extra frames in {path.name}")
        require(decoder.wait() == 0, decoder.stderr.read().decode())
    finally:
        if decoder.poll() is None:
            decoder.kill()
            decoder.wait()
        decoder.stdout.close()
        decoder.stderr.close()
    return {
        "file": path.name,
        "sha256": sha256(path),
        "probe": probe,
        "max_decoded_frame_mae": max_frame_mae,
        "max_decoded_header_mae": max_header_mae,
        "encode_command": cmd,
    }


def plot_summary(target, logs_by_seed, paired_rows, dense_rows, common_cr_diff):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"static": "#596579", "continuing": "#168a99", "reversing": "#d47b1b"}
    fig, axes = plt.subplots(4, 2, figsize=(13, 12), sharex=True, constrained_layout=True)
    for col, seed in enumerate(SEEDS):
        logs = logs_by_seed[seed]
        for cond in CONDITIONS:
            us = sorted(logs[cond])
            axes[0, col].plot(us, [logs[cond][u]["occupied_cells"] for u in us], label=cond.title(), color=colors[cond], lw=1.6)
        axes[0, col].set(title=f"Seed {seed}: ring motion occupancy & redistribution", ylabel="Total occupied cells" if col == 0 else "")
        axes[0, col].legend(fontsize=8)

        for cond, ls in (("continuing", "-"), ("reversing", "--")):
            sub = [r for r in paired_rows if r["seed"] == seed and r["condition"] == cond and r["initial_only_area"] > 0]
            us = [r["completed_update"] for r in sub]
            axes[1, col].plot(us, [r["delta_initial_only_vs_static"] for r in sub], color=colors[cond], linestyle=ls, lw=1.5, label=f"{cond}: initial-only (Δ vs static)")
            axes[1, col].plot(us, [r["delta_current_only_vs_static"] for r in sub], color=colors[cond], linestyle=":", lw=1.8, label=f"{cond}: current-only (Δ vs static)")
        axes[1, col].axhline(0, color="gray", lw=0.8)
        axes[1, col].set(ylabel="Moving − static occupied\n(geometric subregions)" if col == 0 else "")
        axes[1, col].legend(fontsize=7.5, ncol=1)

        sub_c = [r for r in paired_rows if r["seed"] == seed and r["condition"] == "continuing"]
        sub_r = [r for r in paired_rows if r["seed"] == seed and r["condition"] == "reversing"]
        axes[2, col].plot([r["completed_update"] for r in sub_c], [r["in_translated"] for r in sub_c], color=colors["continuing"], label="Continuing in own translated geom")
        axes[2, col].plot([r["completed_update"] for r in sub_r], [r["in_translated"] for r in sub_r], color=colors["reversing"], label="Reversing in own translated geom")
        axes[2, col].plot([r["completed_update"] for r in sub_c], [r["static_in_initial_ring"] for r in sub_c], color=colors["static"], ls="--", label="Static in initial ring geom")
        axes[2, col].set(ylabel="Occupied in current\nring geom (area 7,374)" if col == 0 else "")
        axes[2, col].legend(fontsize=7.5)

        merged_diff = dict(common_cr_diff[seed])
        for r in dense_rows:
            if r["seed"] == seed:
                merged_diff[r["completed_update"]] = r["differing_occupied_full_world"]
        m_us = sorted(merged_diff)
        axes[3, col].plot(m_us, [merged_diff[u] for u in m_us], color="#7c3aed", lw=1.6, label="Continuing vs reversing differing cells (0..1000 + 5u dense)")
        axes[3, col].set(ylabel="Continuing vs reversing\ndiffering cells" if col == 0 else "", xlabel="Completed update (dotted=shifts; black dashed=first upward shift 625)")
        axes[3, col].legend(fontsize=8)

        for ax in axes[:, col]:
            ax.grid(alpha=0.2)
            for su in range(125, 1001, 125):
                ax.axvline(su, color="gray", ls=":", lw=0.6)
            ax.axvline(500, color="#6b7280", ls="--", lw=0.9)
            ax.axvline(625, color="black", ls="--", lw=1.1)
    fig.savefig(target / "ring_motion_trajectories.png", dpi=150)
    plt.close(fig)


def analyze(output):
    p = read_protocol(output)
    target = output / "analysis"
    require(not target.exists(), "Refusing to overwrite existing ring motion analysis")
    for seed in SEEDS:
        validate_seed(output, seed)
    target.mkdir()

    with np.load(output / "initial_reserves.npz") as saved:
        initial_cap = saved["ring"].copy()
    initial_mask = initial_cap > 0

    runs = {(seed, c): run_dir_for(p, c, seed) for seed in SEEDS for c in CONDITIONS}
    indices = {k: json.loads((r / "visual_states/index.json").read_text()) for k, r in runs.items()}

    # Compute fixed shared full-world maxima across all 6 runs and all recorded updates
    scales = np.zeros(3, np.float32)
    for (seed, cond), run in runs.items():
        ups = COMMON_UPDATES if (cond == "static" and p["reused_static"]) else MOVING_UPDATES
        for u in ups:
            scales = np.maximum(scales, load_visual(run, u, indices[(seed, cond)])["planes"].max(axis=(1, 2)))

    common_rows = []
    paired_rows = []
    dense_rows = []
    summary_rows = []
    window_rows = []
    logs_by_seed = {}
    common_cr_diff = {}
    initial_final_arrays = []
    initial_final_keys = []
    closeup_crops = []
    closeup_keys = []

    windows = (
        ("pre_shift", 1, 124),
        ("common_down", 125, 624),
        ("post_turn", 625, 1000),
        ("early", 1, 500),
        ("late", 501, 1000),
        ("total", 1, 1000),
    )

    for seed in SEEDS:
        logs = logs_by_seed[seed] = {}
        occ_common = {c: [] for c in CONDITIONS}
        cap_common = {c: [] for c in CONDITIONS}
        entropy_common = {c: [] for c in CONDITIONS}
        common_data = {}
        for cond in CONDITIONS:
            run = runs[(seed, cond)]
            with (run / "resource_metrics.csv").open() as f:
                logs[cond] = {int(r["completed_update"]): {k: int(v) if k in {"completed_update", "occupied_cells", "occupied_inside_source", "occupied_outside_source", "source_cells"} else float(v) for k, v in r.items()} for r in csv.DictReader(f)}
            events = read_cell_events(run / "cell_events.csv", 1000)
            churn, repl = per_update_event_rates(events)
            for wname, lo, hi in windows:
                s_idx, e_idx = lo - 1, hi
                window_rows.append({
                    "seed": seed,
                    "condition": cond,
                    "window": wname,
                    "first_update": lo,
                    "last_update": hi,
                    "mean_occupied_before": float(events["before"][s_idx:e_idx].mean()),
                    "total_gains": int(events["gains"][s_idx:e_idx].sum()),
                    "total_losses": int(events["losses"][s_idx:e_idx].sum()),
                    "total_replacements": int(events["replacements"][s_idx:e_idx].sum()),
                    "mean_churn_rate": float(churn[s_idx:e_idx].mean()),
                    "mean_replacement_rate": float(repl[s_idx:e_idx].mean()),
                })
            previous = None
            for u in COMMON_UPDATES:
                data = load_visual(run, u, indices[(seed, cond)])
                common_data[(cond, u)] = data
                occ = data["genome"] >= 0
                occ_common[cond].append(occ)
                cap_common[cond].append(data["capacity"] > 0)
                _, gcounts = np.unique(data["genome"][occ], return_counts=True)
                ent = shannon_bits(gcounts)
                entropy_common[cond].append(ent)
                masks = geom_masks(initial_mask, cond, u)
                rc = region_counts(occ, masks, data["capacity"] > 0)
                ep = endpoint_metrics(previous, data, WORLD) if previous is not None else {}
                common_rows.append({
                    "run_id": f"{cond}_seed{seed}",
                    "seed": seed,
                    "condition": cond,
                    "completed_update": u,
                    "displacement_y": masks["displacement_y"],
                    "occupied_cells": int(occ.sum()),
                    "genome_shannon_bits": ent,
                    **rc,
                    **({f"interval_{k}": v for k, v in ep.items()} if ep else {}),
                })
                previous = data

            if not (cond == "static" and p["reused_static"]):
                initial_final_arrays.append(np.stack([load_state(run, u).numpy() for u in (0, 1000)]))
                initial_final_keys.append(f"{cond}_seed{seed}")
                closeup_crops.append({
                    "planes": np.stack([native_crop(load_visual(run, u, indices[(seed, cond)]), CLOSEUP)["planes"] for u in MOVING_UPDATES]),
                    "genome": np.stack([native_crop(load_visual(run, u, indices[(seed, cond)]), CLOSEUP)["genome"] for u in MOVING_UPDATES]),
                    "capacity": np.stack([native_crop(load_visual(run, u, indices[(seed, cond)]), CLOSEUP)["capacity"] for u in MOVING_UPDATES]),
                })
                closeup_keys.append(f"{cond}_seed{seed}")

            # Run-level summary
            changes = change_summary(occ_common[cond])
            late_occ = occ_common[cond][50:]
            metrics = churn_metrics(events)
            last_row = [r for r in common_rows if r["seed"] == seed and r["condition"] == cond][-1]
            res_end = logs[cond][1000]
            summary_rows.append({
                "run_id": f"{cond}_seed{seed}",
                "seed": seed,
                "condition": cond,
                "reused_static": cond == "static" and p["reused_static"],
                "final_displacement_y": displacement(cond, 1000),
                "initial_occupied": int(logs[cond][0]["occupied_cells"]),
                "endpoint_occupied": last_row["occupied_cells"],
                "endpoint_in_initial_ring_geom": last_row["in_initial"],
                "endpoint_frac_initial_ring_geom": last_row["frac_initial"],
                "endpoint_in_translated_ring_geom": last_row["in_translated"],
                "endpoint_frac_translated_ring_geom": last_row["frac_translated"],
                "endpoint_initial_only_area": last_row["initial_only_area"],
                "endpoint_in_initial_only_geom": last_row["in_initial_only"],
                "endpoint_frac_initial_only_geom": last_row["frac_initial_only"],
                "endpoint_current_only_area": last_row["current_only_area"],
                "endpoint_in_current_only_geom": last_row["in_current_only"],
                "endpoint_frac_current_only_geom": last_row["frac_current_only"],
                "endpoint_actual_food_area": last_row["actual_food_area"],
                "endpoint_in_actual_food": last_row["in_actual_food"],
                "endpoint_frac_actual_food": last_row["frac_actual_food"],
                "endpoint_genome_shannon_bits": last_row["genome_shannon_bits"],
                "mean_late_genome_shannon_bits": float(np.mean(entropy_common[cond][51:])),
                **metrics,
                "post_turn_churn_rate_625_1000": float(churn[624:].mean()),
                "post_turn_replacement_rate_625_1000": float(repl[624:].mean()),
                "snapshot_late_change": changes["late_change"],
                "snapshot_changed_from_start": changes["changed_from_start"],
                "samplewise_persistent_500_1000": int(np.logical_and.reduce(late_occ).sum()),
                "ever_occupied_500_1000": int(np.logical_or.reduce(late_occ).sum()),
                "samplewise_persistent_in_initial_ring_500_1000": int(np.logical_and.reduce([o & initial_mask for o in late_occ]).sum()),
                "initial_reserve_capacity": p["budget"]["total_capacity"],
                "final_remaining_capacity": float(res_end["remaining_capacity"]),
                "requested_energy": float(res_end["cumulative_requested"]),
                "delivered_energy": float(res_end["cumulative_delivered"]),
            })
            for fname in ("meta.json", "config.json", "cell_events.csv", "resource_metrics.csv"):
                shutil.copy2(run / fname, target / f"{cond}_seed{seed}_{fname}")
            save_json(target / f"{cond}_seed{seed}_captures.json", indices[(seed, cond)])

        # Paired common-update comparisons: each moving treatment vs paired static world on SAME geometric footprints
        for u in COMMON_UPDATES:
            s_data = common_data[("static", u)]
            s_occ = s_data["genome"] >= 0
            _, s_gcounts = np.unique(s_data["genome"][s_occ], return_counts=True)
            s_ent = shannon_bits(s_gcounts)
            for cond in MOVING:
                m_data = common_data[(cond, u)]
                m_occ = m_data["genome"] >= 0
                _, m_gcounts = np.unique(m_data["genome"][m_occ], return_counts=True)
                m_ent = shannon_bits(m_gcounts)
                masks = geom_masks(initial_mask, cond, u)
                m_rc = region_counts(m_occ, masks, m_data["capacity"] > 0)
                s_rc = region_counts(s_occ, masks, m_data["capacity"] > 0)
                both, either = m_occ & s_occ, m_occ | s_occ
                paired_rows.append({
                    "seed": seed,
                    "condition": cond,
                    "completed_update": u,
                    "displacement_y": masks["displacement_y"],
                    "total_occupied": int(m_occ.sum()),
                    "static_total_occupied": int(s_occ.sum()),
                    "delta_total_vs_static": int(m_occ.sum()) - int(s_occ.sum()),
                    "initial_ring_area": m_rc["initial_area"],
                    "in_initial_ring": m_rc["in_initial"],
                    "static_in_initial_ring": s_rc["in_initial"],
                    "delta_initial_ring_vs_static": m_rc["in_initial"] - s_rc["in_initial"],
                    "translated_ring_area": m_rc["translated_area"],
                    "in_translated": m_rc["in_translated"],
                    "static_in_translated": s_rc["in_translated"],
                    "delta_translated_vs_static": m_rc["in_translated"] - s_rc["in_translated"],
                    "initial_only_area": m_rc["initial_only_area"],
                    "in_initial_only": m_rc["in_initial_only"],
                    "static_in_initial_only": s_rc["in_initial_only"],
                    "delta_initial_only_vs_static": m_rc["in_initial_only"] - s_rc["in_initial_only"],
                    "frac_initial_only": m_rc["frac_initial_only"],
                    "static_frac_initial_only": s_rc["frac_initial_only"],
                    "current_only_area": m_rc["current_only_area"],
                    "in_current_only": m_rc["in_current_only"],
                    "static_in_current_only": s_rc["in_current_only"],
                    "delta_current_only_vs_static": m_rc["in_current_only"] - s_rc["in_current_only"],
                    "frac_current_only": m_rc["frac_current_only"],
                    "static_frac_current_only": s_rc["frac_current_only"],
                    "actual_food_area": m_rc["actual_food_area"],
                    "in_actual_food": m_rc["in_actual_food"],
                    "static_in_moving_actual_food": s_rc["in_actual_food"],
                    "delta_actual_food_vs_static": m_rc["in_actual_food"] - s_rc["in_actual_food"],
                    "differing_occupied_vs_static": int((m_occ != s_occ).sum()),
                    "jaccard_vs_static": float(both.sum() / either.sum()) if either.any() else 1.0,
                    "genome_shannon_bits": m_ent,
                    "static_genome_shannon_bits": s_ent,
                    "delta_shannon_vs_static": m_ent - s_ent,
                })

        common_cr_diff[seed] = {
            u: int(np.count_nonzero((common_data[("continuing", u)]["genome"] >= 0) != (common_data[("reversing", u)]["genome"] >= 0)))
            for u in COMMON_UPDATES
        }

        # Dense continuing vs reversing comparison (450..800 step 5)
        x0, y0, x1, y1 = CLOSEUP
        roi_init = initial_mask[x0:x1, y0:y1]
        prev_dense = None
        for u in DENSE_UPDATES:
            pair = {c: load_visual(runs[(seed, c)], u, indices[(seed, c)]) for c in MOVING}
            if prev_dense is None:
                prev_dense = pair
            oc = pair["continuing"]["genome"] >= 0
            or_ = pair["reversing"]["genome"] >= 0
            mc = geom_masks(initial_mask, "continuing", u)
            mr = geom_masks(initial_mask, "reversing", u)
            c_only_vs_r = mc["translated"] & ~mr["translated"]
            r_only_vs_c = mr["translated"] & ~mc["translated"]
            ep_c = endpoint_metrics(prev_dense["continuing"], pair["continuing"], CLOSEUP)
            ep_r = endpoint_metrics(prev_dense["reversing"], pair["reversing"], CLOSEUP)
            dense_rows.append({
                "seed": seed,
                "completed_update": u,
                "continuing_displacement_y": mc["displacement_y"],
                "reversing_displacement_y": mr["displacement_y"],
                "continuing_total_occupied": int(oc.sum()),
                "reversing_total_occupied": int(or_.sum()),
                "differing_occupied_full_world": int((oc != or_).sum()),
                "continuing_in_initial_ring": int((oc & initial_mask).sum()),
                "reversing_in_initial_ring": int((or_ & initial_mask).sum()),
                "continuing_in_own_translated": int((oc & mc["translated"]).sum()),
                "reversing_in_own_translated": int((or_ & mr["translated"]).sum()),
                "divergent_band_area": int(c_only_vs_r.sum()),
                "continuing_in_continuing_only_band": int((oc & c_only_vs_r).sum()),
                "reversing_in_continuing_only_band": int((or_ & c_only_vs_r).sum()),
                "continuing_in_reversing_only_band": int((oc & r_only_vs_c).sum()),
                "reversing_in_reversing_only_band": int((or_ & r_only_vs_c).sum()),
                "roi_continuing_occupied": ep_c["occupied"],
                "roi_reversing_occupied": ep_r["occupied"],
                "roi_continuing_persistent": ep_c["persistent_occupied"],
                "roi_reversing_persistent": ep_r["persistent_occupied"],
                "roi_continuing_in_initial": int(((pair["continuing"]["genome"][x0:x1, y0:y1] >= 0) & roi_init).sum()),
                "roi_reversing_in_initial": int(((pair["reversing"]["genome"][x0:x1, y0:y1] >= 0) & roi_init).sum()),
                "roi_continuing_in_current": int(((pair["continuing"]["genome"][x0:x1, y0:y1] >= 0) & (pair["continuing"]["capacity"][x0:x1, y0:y1] > 0)).sum()),
                "roi_reversing_in_current": int(((pair["reversing"]["genome"][x0:x1, y0:y1] >= 0) & (pair["reversing"]["capacity"][x0:x1, y0:y1] > 0)).sum()),
            })
            prev_dense = pair

    # Fill optional endpoint columns on update 0 rows
    ep_cols = sorted({k for r in common_rows for k in r if k.startswith("interval_")})
    for r in common_rows:
        for c in ep_cols:
            r.setdefault(c, "")

    write_csv(target / "common_capture_measurements.csv", common_rows)
    write_csv(target / "paired_common_trajectory.csv", paired_rows)
    write_csv(target / "dense_closeup_comparison.csv", dense_rows)
    write_csv(target / "summary.csv", summary_rows)
    write_csv(target / "window_events.csv", window_rows)

    # Top-level concise paired metrics CSV at key landmarks + compact 6-row summary
    landmark_rows = [r for r in paired_rows if r["completed_update"] in LANDMARKS]
    write_csv(output / "paired_metrics.csv", landmark_rows)
    write_csv(
        output / "metrics_table.csv",
        [
            {
                k: r[k]
                for k in (
                    "seed", "condition", "final_displacement_y", "endpoint_occupied",
                    "endpoint_in_initial_ring_geom", "endpoint_in_translated_ring_geom",
                    "endpoint_initial_only_area", "endpoint_in_initial_only_geom",
                    "endpoint_current_only_area", "endpoint_in_current_only_geom",
                    "endpoint_actual_food_area", "endpoint_in_actual_food",
                    "endpoint_genome_shannon_bits", "late_churn_rate", "post_turn_churn_rate_625_1000",
                    "samplewise_persistent_500_1000",
                )
            }
            for r in summary_rows
        ],
    )

    np.savez_compressed(
        target / "initial_final_states.npz",
        run_ids=np.array(initial_final_keys),
        completed_updates=np.array([0, 1000]),
        state=np.stack(initial_final_arrays),
    )
    np.savez_compressed(
        target / "closeup_native_states.npz",
        run_ids=np.array(closeup_keys),
        completed_updates=np.array(MOVING_UPDATES),
        crop_xyxy=np.array(CLOSEUP),
        planes=np.stack([c["planes"] for c in closeup_crops]),
        genome=np.stack([c["genome"] for c in closeup_crops]),
        capacity=np.stack([c["capacity"] for c in closeup_crops]),
    )

    plot_summary(target, logs_by_seed, paired_rows, dense_rows, common_cr_diff)

    # Render videos and verify trusted kernel + video decoding
    viewer = viewer_for_saved_states()
    kernel_errors = []
    videos = []
    endpoints = []
    inset = locator_inset(initial_mask)

    for seed in SEEDS:
        # 1) Three-condition overview video (101 common updates, 5 fps)
        with tempfile.TemporaryDirectory(dir=ROOT / ".cache", prefix="ring-overview-") as tmp:
            folder = Path(tmp)
            for i, u in enumerate(COMMON_UPDATES):
                pair = {c: load_visual(runs[(seed, c)], u, indices[(seed, c)]) for c in CONDITIONS}
                frame = compose_overview(pair, seed, u, scales, initial_mask)
                frame.save(folder / f"frame_{i:04d}.png")
                if u in (0, 500, 630, 1000):
                    frame.save(target / f"overview_seed{seed}_{u:04d}.png")
                if u == 1000:
                    endpoints.append(frame)
                if u in (0, 500, 1000):
                    for data in pair.values():
                        kernel_errors.append(verify_kernel(data, scales, viewer))
            vinfo = encode_and_verify(folder, target / f"overview_seed{seed}.mp4", 5, len(COMMON_UPDATES), OVERVIEW_SIZE)
            vinfo["seed"] = seed
            vinfo["kind"] = "overview"
            vinfo["updates"] = COMMON_UPDATES
            videos.append(vinfo)

        # 2) Continuing vs reversing dense close-up (71 updates 450..800 step 5, 4 fps)
        with tempfile.TemporaryDirectory(dir=ROOT / ".cache", prefix="ring-closeup-") as tmp:
            folder = Path(tmp)
            prev_pair = None
            for i, u in enumerate(DENSE_UPDATES):
                pair = {c: load_visual(runs[(seed, c)], u, indices[(seed, c)]) for c in MOVING}
                if prev_pair is None:
                    prev_pair = pair
                frame = compose_closeup(pair, prev_pair, seed, u, scales, initial_mask, inset)
                frame.save(folder / f"frame_{i:04d}.png")
                if u in (500, 625, 750, 800):
                    frame.save(target / f"closeup_seed{seed}_{u:04d}.png")
                if u in (450, 625, 800):
                    for data in pair.values():
                        kernel_errors.append(verify_kernel(data, scales, viewer))
                prev_pair = pair
            vinfo = encode_and_verify(folder, target / f"closeup_seed{seed}.mp4", 4, len(DENSE_UPDATES), CLOSEUP_SIZE)
            vinfo["seed"] = seed
            vinfo["kind"] = "closeup"
            vinfo["updates"] = DENSE_UPDATES
            videos.append(vinfo)

    gallery = Image.new("RGB", (OVERVIEW_SIZE[0], OVERVIEW_SIZE[1] * 2), PAGE)
    for idx, img in enumerate(endpoints):
        gallery.paste(img, (0, OVERVIEW_SIZE[1] * idx))
    gallery.save(target / "endpoint_gallery.png")

    manifest = {
        "protocol_sha256": sha256(output / "protocol.json"),
        "videos": videos,
        "renderer": "trusted max-norm energy/infrastructure/rotation; occupied cells only, empty RGB 8/13/21",
        "fixed_shared_fullworld_scales": scales.tolist(),
        "trusted_kernel_max_error": max(kernel_errors),
        "food_outlines": {
            "initial_ring": "dashed neutral gray RGB (176,189,206), drawn from full initial ring mask before crop",
            "current_food": "solid orange RGB (255,172,74), drawn from full remaining-reserve > 0 mask before crop",
        },
        "cameras": {
            "overview": {"roi": list(WORLD), "display_panel": [560, 560], "scale": 1.4, "capture_interval": 10, "fps": 5},
            "closeup": {"roi": list(CLOSEUP), "display_panel": [700, 700], "scale": 7, "capture_interval": 5, "fps": 4},
        },
        "scoring": "ASAL objective, scoring renderer, preprocessing, and simulator physics unchanged; no image models or optimization",
        "analysis_source_sha256": {str(Path(__file__).relative_to(ROOT)): sha256(Path(__file__))},
        "limitations": "Two predefined exploratory seeds (42, 43); 1,000-update horizon; sample-wise persistence does not establish uninterrupted survival or lineage; occupancy redistribution does not establish organism locomotion, adaptation, or superior behavior.",
    }
    save_json(target / "manifest.json", manifest)
    save_json(target / "artifact_sha256.json", {str(f.relative_to(target)): sha256(f) for f in sorted(target.iterdir()) if f.is_file()})
    print("Saved analysis:", target, "shared scales:", scales.tolist(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "run", "analyze"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path)
    parser.add_argument("--static-dir", type=Path)
    parser.add_argument("--rerun-static", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if args.stage == "prepare":
        if args.raw_dir is None:
            parser.error("prepare requires a fresh --raw-dir")
        prepare(output, args.raw_dir.resolve(), static_dir=args.static_dir, rerun_static=args.rerun_static)
    elif args.stage == "run":
        run_all(output)
    else:
        analyze(output)


if __name__ == "__main__":
    main()
