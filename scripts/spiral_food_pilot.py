#!/usr/bin/env python3
"""Run and analyze the bounded static-spiral versus static-ring Coralai pilot."""

import argparse
import csv
import hashlib
import json
import os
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
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for rel in ("external/coralai", "external/coralai/experiments/coral_dev", "external/coralai/coralai/dependencies/PyTorch-NEAT"):
    p = str(ROOT / rel)
    if p not in sys.path:
        sys.path.insert(0, p)

from coralai.provenance import effective_configuration, simulator_fingerprint
import environments
from scripts.analyze_food_movement import initial_controller_equality
from scripts.compare_food_movement import ENV
from scripts.compare_trail_reference import load_state, require, save_json, sha256, write_csv
from scripts.dense_food_reversal import display_rgb, endpoint_metrics, load_visual, verify_kernel
from scripts.food_geometry_pilot import substrate, validate_initial
from scripts.food_movement_records import validate_run_identity
from scripts.measure_behavior_change import churn_metrics, per_update_event_rates, read_cell_events
from scripts.render_food_gui_style import ORANGE, PAGE, WHITE, font, outline_pixels, viewer_for_saved_states
from scripts.ring_motion_pilot import encode_and_verify
from scripts.score_entropy import shannon_bits
from scripts.temporal_robustness import change_summary

PLAN_PATH = ROOT / "configs/spiral_food_pilot.json"
BASE_CONFIG_PATH = ROOT / "configs/food_direction_change/continues.json"
SEEDS = (42, 43)
LAYOUTS = ("ring", "spiral")
WORLD = (0, 0, 400, 400)
COMMON_UPDATES = list(range(0, 1001, 10))
SUBTEXT = (182, 194, 212)
PANEL_BORDER = (56, 70, 92)
RING_COLOR = "#34d399"
SPIRAL_COLOR = "#f59e0b"
PANEL_W = 560
FRAME_SIZE = (1280, 1420)
ALLOWED_SOURCE_CHANGES = ("experiments/coral_dev/resource_geometry.py",)


def load_plan():
    return json.loads(PLAN_PATH.read_text())


def configs_for(raw, ring_runs=None):
    plan = load_plan()
    base = json.loads(BASE_CONFIG_PATH.read_text())
    out = {}
    for seed in SEEDS:
        for layout_name in LAYOUTS:
            c = json.loads(json.dumps(base))
            c["seed"] = seed
            c["steps"] = plan["steps"]
            c["shape"] = plan["shape"]
            c["env_options"]["shift_interval"] = 0
            c["env_options"]["reverse_after_update"] = 0
            c["env_options"]["resource_layout"] = (
                dict(plan["ring_reference_layout"]) if layout_name == "ring" else dict(plan["resource_layout"])
            )
            c["save_frame_states"] = True
            c["frame_state_format"] = "npz"
            c["log_resource_metrics"] = True
            c["log_cell_events"] = True
            c["save_initial_checkpoint"] = True
            c["screenshot_interval"] = 1000
            c["max_screenshots"] = 2
            if layout_name == "ring" and ring_runs and str(seed) in ring_runs:
                c["output_dir"] = str(ring_runs[str(seed)])
            else:
                c["output_dir"] = str(raw / f"{layout_name}_seed{seed}" / "run")
            out[f"{layout_name}_seed{seed}"] = c
    return out


def compare_fingerprints(ref_fp, cur_fp, allowed_source_changes=ALLOWED_SOURCE_CHANGES):
    reasons = []
    if sorted(ref_fp.keys()) != sorted(cur_fp.keys()):
        reasons.append(f"Top-level provenance keys differ: {sorted(ref_fp.keys())} vs {sorted(cur_fp.keys())}")
    for key in sorted(set(ref_fp.keys()) & set(cur_fp.keys())):
        if key != "source_sha256" and ref_fp[key] != cur_fp[key]:
            reasons.append(f"Provenance {key} differs: {ref_fp[key]} vs {cur_fp[key]}")
    ref_src = ref_fp.get("source_sha256", {})
    cur_src = cur_fp.get("source_sha256", {})
    if set(ref_src.keys()) != set(cur_src.keys()):
        reasons.append(f"Source file list differs: {sorted(set(ref_src) ^ set(cur_src))}")
    diffs = sorted(k for k in (set(ref_src) & set(cur_src)) if ref_src[k] != cur_src[k])
    unexpected = [k for k in diffs if k not in set(allowed_source_changes)]
    if unexpected:
        reasons.append(f"Unexpected simulator source changes: {unexpected}")
    return len(reasons) == 0, reasons, diffs


def config_differences(cfg_a, cfg_b):
    eff_a = effective_configuration(cfg_a)
    eff_b = effective_configuration(cfg_b)
    diffs = {}
    for k in sorted(set(eff_a) | set(eff_b)):
        if k == "env_options":
            eo_a, eo_b = eff_a[k], eff_b[k]
            eo_d = {
                ek: {"ring": eo_a.get(ek), "spiral": eo_b.get(ek)}
                for ek in sorted(set(eo_a) | set(eo_b))
                if eo_a.get(ek) != eo_b.get(ek)
            }
            if eo_d:
                diffs["env_options"] = eo_d
        elif eff_a.get(k) != eff_b.get(k):
            diffs[k] = {"ring": eff_a.get(k), "spiral": eff_b.get(k)}
    return diffs


def check_ring_compatibility(ring_results_dir, ring_configs, expected_reserves):
    ring_dir = Path(ring_results_dir)
    protocol_path = ring_dir / "protocol.json"
    require(protocol_path.is_file(), f"Missing static ring protocol: {protocol_path}")
    ring_protocol = json.loads(protocol_path.read_text())
    current_fp = simulator_fingerprint()
    ok_proto, reasons, source_diffs = compare_fingerprints(ring_protocol.get("simulator_provenance", {}), current_fp)

    reserves_path = ring_dir / "initial_reserves.npz"
    require(reserves_path.is_file(), f"Missing static initial reserves: {reserves_path}")
    with np.load(reserves_path) as saved:
        for name in ("ribbon", "ring", "two_patches"):
            if not np.array_equal(saved[name], expected_reserves[name]):
                reasons.append(f"Current {name} initial reserve differs from archived baseline")

    reused_runs = {}
    run_hashes = {}
    for seed in SEEDS:
        ring_key = f"ring_seed{seed}"
        run_dir = Path(ring_protocol["raw_directory"]) / ring_key / "run"
        if not run_dir.is_dir():
            reasons.append(f"Missing raw static ring directory: {run_dir}")
            continue
        expected_cfg = dict(ring_configs[ring_key])
        expected_cfg["output_dir"] = str(run_dir)
        meta = validate_run_identity(run_dir, expected_cfg)
        ok_run, run_reasons, run_diffs = compare_fingerprints(meta.get("simulator_provenance", {}), current_fp)
        if not ok_run:
            reasons.extend(f"{ring_key}: {r}" for r in run_reasons)
        source_diffs = sorted(set(source_diffs) | set(run_diffs))
        index = json.loads((run_dir / "visual_states/index.json").read_text())
        if [r["completed_update"] for r in index["captures"]] != COMMON_UPDATES:
            reasons.append(f"{ring_key} missing 10-update capture schedule")
        if index["channels"] != [0, 1, 12]:
            reasons.append(f"{ring_key} visual channels differ")
        with (run_dir / "resource_metrics.csv").open() as f:
            res_updates = [int(r["completed_update"]) for r in csv.DictReader(f)]
        if res_updates != list(range(1001)):
            reasons.append(f"{ring_key} incomplete resource_metrics.csv")
        read_cell_events(run_dir / "cell_events.csv", expected_steps=1000)
        for req_path in (
            run_dir / "initial_state.pt",
            run_dir / "checkpoint_0000000/population.pkl",
            run_dir / "checkpoint_0001000/substrate.pt",
        ):
            if not req_path.is_file():
                reasons.append(f"{ring_key} missing {req_path.name}")
        cap0 = load_visual(run_dir, 0, index)["capacity"]
        if not np.array_equal(cap0, expected_reserves["ring"]):
            reasons.append(f"{ring_key} initial ring capacity differs from expected")
        reused_runs[str(seed)] = str(run_dir)
        run_hashes[ring_key] = {
            "meta_sha256": sha256(run_dir / "meta.json"),
            "config_sha256": sha256(run_dir / "config.json"),
            "initial_state_sha256": sha256(run_dir / "initial_state.pt"),
            "visual_index_sha256": sha256(run_dir / "visual_states/index.json"),
            "resource_metrics_sha256": sha256(run_dir / "resource_metrics.csv"),
            "cell_events_sha256": sha256(run_dir / "cell_events.csv"),
        }

    return {
        "compatible": len(reasons) == 0,
        "reasons": reasons,
        "ring_protocol_path": str(protocol_path),
        "ring_protocol_sha256": sha256(protocol_path),
        "reused_runs": reused_runs,
        "run_hashes": run_hashes,
        "allowed_source_changes": list(ALLOWED_SOURCE_CHANGES),
        "observed_source_diffs": source_diffs,
        "logging_or_physics_differences": "None; only experiments/coral_dev/resource_geometry.py changed to add 'spiral' layout support while ribbon, ring, two_patches, physics, NEAT, and visual recording remain identical.",
    }


def _count_components(mask, diag=True):
    h, w = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    nbrs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if diag:
        nbrs += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    sizes = []
    for sx, sy in zip(*np.nonzero(mask)):
        sx, sy = int(sx), int(sy)
        if visited[sx, sy]:
            continue
        stack = [(sx, sy)]
        visited[sx, sy] = True
        cnt = 0
        while stack:
            x, y = stack.pop()
            cnt += 1
            for dx, dy in nbrs:
                nx, ny = x + dx, y + dy
                if 0 <= nx < h and 0 <= ny < w and mask[nx, ny] and not visited[nx, ny]:
                    visited[nx, ny] = True
                    stack.append((nx, ny))
        sizes.append(cnt)
    return sorted(sizes, reverse=True)


def verify_spiral_geometry(plan):
    base = json.loads(BASE_CONFIG_PATH.read_text())
    common_opts = {k: base["env_options"][k] for k in ("spawn", "trail_width", "max_capacity", "inject_rate")}
    ring_dir = ROOT / plan["ring_geometry_results_dir"]
    with np.load(ring_dir / "initial_reserves.npz") as saved:
        ring_spec_cfg = json.loads((ring_dir / "configs/ring_seed42.json").read_text())
        ring_layout = ring_spec_cfg["env_options"]["resource_layout"]
        patch_spec_cfg = json.loads((ring_dir / "configs/two_patches_seed42.json").read_text())
        patch_layout = patch_spec_cfg["env_options"]["resource_layout"]
        archived_ribbon = saved["ribbon"].copy()
        archived_ring = saved["ring"].copy()
        archived_patches = saved["two_patches"].copy()

    seeded = {}
    caps = {}
    masks = {}
    metas = {}
    layouts = {
        "ribbon": None,
        "ring": ring_layout,
        "two_patches": patch_layout,
        "spiral": dict(plan["resource_layout"]),
    }
    for name, layout in layouts.items():
        opts = dict(common_opts)
        if layout is not None:
            opts["resource_layout"] = layout
        env = environments.make_env("trail", 4, opts)
        sub = substrate()
        env.seed(sub)
        seeded[name] = sub.mem.cpu().numpy().copy()
        cap = env.resource_state()["capacity"].numpy().copy()
        caps[name] = cap
        masks[name] = cap > 0
        metas[name] = getattr(env, "layout_metadata", None)

    require(np.array_equal(caps["ribbon"], archived_ribbon), "Ribbon baseline reserve changed")
    require(np.array_equal(caps["ring"], archived_ring), "Ring baseline reserve changed")
    require(np.array_equal(caps["two_patches"], archived_patches), "Two-patches baseline reserve changed")
    init_rules = validate_initial(seeded, masks)

    sp_cap = caps["spiral"]
    sp_mask = masks["spiral"]
    sp_meta = metas["spiral"]
    ring_cap = caps["ring"]
    ring_mask = masks["ring"]

    require(int(sp_mask.sum()) == int(ring_mask.sum()) == 7374, f"Area mismatch: spiral={int(sp_mask.sum())} ring={int(ring_mask.sum())}")
    cap_diff = float(sp_cap.sum(dtype=np.float64) - ring_cap.sum(dtype=np.float64))
    require(cap_diff == 0.0, f"Capacity sum mismatch: {cap_diff}")
    sp_vals = np.sort(sp_cap[sp_mask])
    ring_vals = np.sort(ring_cap[ring_mask])
    require(np.array_equal(sp_vals, ring_vals), "Per-cell capacity multiset differs between ring and spiral")

    fg8 = _count_components(sp_mask, diag=True)
    fg4 = _count_components(sp_mask, diag=False)
    bg4 = _count_components(~sp_mask, diag=False)
    bg8 = _count_components(~sp_mask, diag=True)
    require(fg8 == [7374], f"Spiral 8-connected components != [7374]: {fg8}")
    require(len(fg4) == 1, f"Spiral 4-connected disconnected: {fg4}")
    require(len(bg4) == 1 and len(bg8) == 1, f"Spiral encloses background hole / self-overlaps: bg4={bg4}, bg8={bg8}")

    xs, ys = np.where(sp_mask)
    xmin, xmax, ymin, ymax = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    require(xmin >= 10 and xmax <= 389 and ymin >= 10 and ymax <= 389, f"Spiral too close to grid boundary: {xmin, xmax, ymin, ymax}")
    require(sp_meta["coil_gap"] > 35.0, f"Coil separation too small: {sp_meta['coil_gap']}")
    require(sp_meta["implied_thickness"] < 0.8 * sp_meta["pitch"], "Spiral thickness risks coil overlap")

    return caps, {
        "area_spiral": int(sp_mask.sum()),
        "area_ring": int(ring_mask.sum()),
        "area_diff": 0,
        "total_capacity_spiral": float(sp_cap.sum(dtype=np.float64)),
        "total_capacity_ring": float(ring_cap.sum(dtype=np.float64)),
        "total_capacity_diff": cap_diff,
        "capacity_multiset_exact_equal": True,
        "foreground_8_components": fg8,
        "foreground_4_components": fg4,
        "background_4_component_count": len(bg4),
        "background_8_component_count": len(bg8),
        "bounds_xy_inclusive": [[xmin, xmax], [ymin, ymax]],
        "margin_to_border_min": min(xmin, ymin, 399 - xmax, 399 - ymax),
        "spiral_metadata": sp_meta,
        "ring_metadata": metas["ring"],
        "initial_channel_rules": init_rules,
        "unchanged_ribbon_ring_two_patches_bitwise": True,
    }


def prepare(output, raw, ring_dir=None):
    require(not output.exists() and not raw.exists(), "Refusing to overwrite protocol or raw recordings")
    output.parent.mkdir(parents=True, exist_ok=True)
    raw.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(raw.parent).free
    require(free > 2 * 1024**3, "Require >2 GiB free for spiral recordings and exports")

    plan = load_plan()
    ring_results_dir = Path(ring_dir) if ring_dir else (ROOT / plan["ring_geometry_results_dir"])
    caps, geometry_preflight = verify_spiral_geometry(plan)

    prelim_configs = configs_for(raw)
    compat = check_ring_compatibility(ring_results_dir, {k: prelim_configs[k] for k in prelim_configs if k.startswith("ring_")}, caps)
    require(compat["compatible"], "Ring references are incompatible: " + "; ".join(compat["reasons"]))

    configs = configs_for(raw, ring_runs=compat["reused_runs"])
    intended_diffs = {
        f"spiral_vs_ring_seed{seed}": config_differences(configs[f"ring_seed{seed}"], configs[f"spiral_seed{seed}"])
        for seed in SEEDS
    }
    for key, diffs in intended_diffs.items():
        require(set(diffs.keys()) <= {"output_dir", "env_options"}, f"Unexpected config difference in {key}: {diffs}")
        require(set(diffs.get("env_options", {}).keys()) == {"resource_layout"}, f"Unexpected env_options diff in {key}: {diffs}")
    compat["intended_config_differences"] = intended_diffs

    planned_keys = [f"spiral_seed{seed}" for seed in SEEDS]
    output.mkdir()
    (output / "configs").mkdir()
    (output / "sources").mkdir()
    np.savez_compressed(output / "initial_reserves.npz", **caps)
    for key in planned_keys:
        save_json(output / "configs" / f"{key}.json", configs[key])
    save_json(
        output / "visual_spec.json",
        {
            "updates": COMMON_UPDATES,
            "capture_interval": plan["capture_interval"],
            "phase": "after all completed-update operations",
        },
    )
    save_json(output / "ring_compatibility.json", compat)

    sources = [
        Path(__file__),
        PLAN_PATH,
        ROOT / "scripts/food_geometry_pilot.py",
        ROOT / "scripts/ring_motion_pilot.py",
        ROOT / "scripts/dense_food_reversal.py",
        ROOT / "external/coralai/experiments/coral_dev/resource_geometry.py",
        ROOT / "external/coralai/experiments/coral_dev/environments.py",
    ]
    for p in sources:
        shutil.copy2(p, output / "sources" / p.name)

    sp_vals = np.sort(caps["spiral"][caps["spiral"] > 0])
    protocol = {
        "schema_version": 1,
        "seeds": list(SEEDS),
        "layouts": list(LAYOUTS),
        "reused_ring": True,
        "ring_runs": compat["reused_runs"],
        "planned_simulations": planned_keys,
        "steps": plan["steps"],
        "shape": [plan["shape"], plan["shape"]],
        "capture_updates": COMMON_UPDATES,
        "configs": configs,
        "geometry_preflight": geometry_preflight,
        "budget": {
            "mask_area": int((caps["spiral"] > 0).sum()),
            "total_capacity": float(caps["spiral"].sum(dtype=np.float64)),
            "per_cell_min": float(sp_vals.min()),
            "per_cell_max": float(sp_vals.max()),
            "per_cell_mean": float(sp_vals.mean(dtype=np.float64)),
            "capacity_multiset_sha256": hashlib.sha256(sp_vals.tobytes()).hexdigest(),
        },
        "raw_directory": str(raw),
        "base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "branch": subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip(),
        "simulator_provenance": simulator_fingerprint(),
        "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in sources},
        "input_sha256": {
            str(p.relative_to(output)): sha256(p)
            for p in [
                *sorted((output / "configs").glob("*.json")),
                output / "visual_spec.json",
                output / "initial_reserves.npz",
                output / "ring_compatibility.json",
            ]
        },
        "disk_free_bytes": free,
        "environment": ENV,
        "notes": "Bounded static-spiral food pilot (2.5-turn Archimedean spiral, inner_radius=24, outer_radius=144, area=7374) vs compatible static-ring references across seeds 42 and 43.",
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
        '"$python_bin" scripts/spiral_food_pilot.py prepare --output-dir "$protocol_dir" --raw-dir "$raw_dir"',
        '"$python_bin" scripts/spiral_food_pilot.py run --output-dir "$protocol_dir"',
        '"$python_bin" scripts/spiral_food_pilot.py analyze --output-dir "$protocol_dir"',
    ]
    (output / "reproduce.sh").write_text("\n".join(repro_lines) + "\n")
    print(json.dumps({"protocol": str(output / "protocol.json"), "planned_simulations": planned_keys, "disk_free_GiB": free / 1024**3}, indent=2), flush=True)


def read_protocol(output, check_source=False):
    p = json.loads((output / "protocol.json").read_text())
    if check_source:
        require(simulator_fingerprint() == p["simulator_provenance"], "Simulator source changed after protocol freeze")
    for rel, expected in p["input_sha256"].items():
        require(sha256(output / rel) == expected, f"Protocol input changed: {rel}")
    return p


def run_dir_for(protocol, layout_name, seed):
    return Path(protocol["configs"][f"{layout_name}_seed{seed}"]["output_dir"])


def validate_run(output, layout_name, seed):
    p = read_protocol(output)
    run = run_dir_for(p, layout_name, seed)
    cfg = p["configs"][f"{layout_name}_seed{seed}"]
    meta = validate_run_identity(run, cfg)
    if layout_name == "ring":
        ok_fp, reasons_fp, _ = compare_fingerprints(meta["simulator_provenance"], p["simulator_provenance"])
        require(ok_fp, "; ".join(reasons_fp))
    else:
        require(meta["simulator_provenance"] == p["simulator_provenance"], f"{layout_name}_seed{seed} simulator fingerprint differs")

    index = json.loads((run / "visual_states/index.json").read_text())
    require([r["completed_update"] for r in index["captures"]] == COMMON_UPDATES, f"{layout_name}_seed{seed} capture schedule incomplete")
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
        initial = saved[layout_name].copy()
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
            f"{layout_name}_seed{seed} independent reserve budget differs at u={u}",
        )
        if u in COMMON_UPDATES:
            data = load_visual(run, u, index)
            require(np.array_equal(data["capacity"], reserve.numpy()), f"{layout_name}_seed{seed} u={u} capacity mismatch (food must be static)")
            occupied = data["genome"] >= 0
            source = data["capacity"] > 0
            require(
                int(occupied.sum()) == int(r["occupied_cells"])
                and int((occupied & source).sum()) == int(r["occupied_inside_source"])
                and int((occupied & ~source).sum()) == int(r["occupied_outside_source"])
                and int(source.sum()) == int(r["source_cells"]),
                f"{layout_name}_seed{seed} u={u} capture occupancy alignment differs",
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
        "key": f"{layout_name}_seed{seed}",
        "reused": layout_name == "ring",
        "completed_steps": 1000,
        "captures": len(COMMON_UPDATES),
        "resource_checks": 1001,
        "event_rows": 1000,
        "source_identity_valid": True,
        "budget_and_static_food_valid": True,
    }


def validate_seed(output, seed):
    p = read_protocol(output)
    runs = {layout: run_dir_for(p, layout, seed) for layout in LAYOUTS}
    run_checks = [validate_run(output, layout, seed) for layout in LAYOUTS]
    ctrl_eq = initial_controller_equality(runs)
    states = {layout: load_state(runs[layout], 0).numpy() for layout in LAYOUTS}
    with np.load(output / "initial_reserves.npz") as saved:
        masks = {layout: saved[layout] > 0 for layout in LAYOUTS}
    init_rules = validate_initial({"ribbon": states["ring"], "ring": states["ring"], "spiral": states["spiral"]}, {"ribbon": masks["ring"], "ring": masks["ring"], "spiral": masks["spiral"]})
    # Verify exact initial-resource divergence vs exact initial non-food equality
    require(not np.array_equal(load_visual(runs["ring"], 0)["capacity"], load_visual(runs["spiral"], 0)["capacity"]), "Ring and spiral reserves should differ")
    res_sp = {int(r["completed_update"]): r for r in csv.DictReader((runs["spiral"] / "resource_metrics.csv").open())}
    require(int(float(res_sp[1000]["completed_update"])) == 1000, "Spiral run did not finish at 1000")
    result = {
        "seed": seed,
        "runs": run_checks,
        "initial_controller_equality": ctrl_eq,
        "initial_channel_equality": init_rules,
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
    for seed in SEEDS:
        read_protocol(output, check_source=True)
        key = f"spiral_seed{seed}"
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
            v_run = validate_run(output, "spiral", seed)
            v_seed = validate_seed(output, seed)
            status[key] = {"state": "completed", "validation": v_run, "seed_gate": True}
            save_json(output / "execution_status.json", status)
            print("SEED GATE PASSED:", seed, v_seed["initial_controller_equality"]["initial_registered_controllers"], flush=True)
        except (subprocess.SubprocessError, ValueError, OSError) as error:
            status[key] = {"state": "failed", "error": str(error)}
            save_json(output / "execution_status.json", status)
            require(False, f"Seed {seed} failed ({key}); blocking later seeds: {error}")
    print("Static spiral simulations completed and validated.", flush=True)


def geometric_zones(ring_mask, spiral_mask, cx=199.5, cy=199.5, inner_r=24.0, outer_r=144.0, ring_r=112.0):
    xs, ys = np.indices((400, 400), dtype=np.float64)
    radius = np.hypot(xs - cx, ys - cy)
    annular_disk = (radius >= inner_r) & (radius <= outer_r)
    return {
        "spiral": {
            "own_food": spiral_mask,
            "outside_own_food": ~spiral_mask,
            "inner_core": (radius < inner_r) & (~spiral_mask),
            "intercoil_gap": annular_disk & (~spiral_mask),
            "outer_exterior": (radius > outer_r) & (~spiral_mask),
            "ring_interior": (radius < ring_r) & (~spiral_mask),
            "ring_exterior": (radius > ring_r) & (~spiral_mask),
        },
        "ring": {
            "own_food": ring_mask,
            "outside_own_food": ~ring_mask,
            "inner_core": (radius < inner_r) & (~ring_mask),
            "intercoil_gap": annular_disk & (~ring_mask),
            "outer_exterior": (radius > outer_r) & (~ring_mask),
            "ring_interior": (radius < ring_r) & (~ring_mask),
            "ring_exterior": (radius > ring_r) & (~ring_mask),
        },
    }


def _rate(num, den):
    return float(num / den) if den else 0.0


def zone_metrics(occ, zones):
    food = zones["own_food"]
    out = zones["outside_own_food"]
    in_food = int((occ & food).sum())
    in_out = int((occ & out).sum())
    food_area = int(food.sum())
    out_area = int(out.sum())
    frac_food = _rate(in_food, food_area)
    frac_out = _rate(in_out, out_area)
    in_inner = int((occ & zones["inner_core"]).sum())
    in_gap = int((occ & zones["intercoil_gap"]).sum())
    in_outer = int((occ & zones["outer_exterior"]).sum())
    in_ring_int = int((occ & zones["ring_interior"]).sum())
    in_ring_ext = int((occ & zones["ring_exterior"]).sum())
    return {
        "occupied_cells": int(occ.sum()),
        "own_food_area": food_area,
        "in_own_food": in_food,
        "frac_own_food": frac_food,
        "outside_own_food_area": out_area,
        "in_outside_own_food": in_out,
        "frac_outside_own_food": frac_out,
        "concentration_ratio": (frac_food / frac_out) if frac_out > 0 else float("inf"),
        "inner_core_area": int(zones["inner_core"].sum()),
        "in_inner_core": in_inner,
        "frac_inner_core": _rate(in_inner, int(zones["inner_core"].sum())),
        "annular_24_144_nonfood_area": int(zones["intercoil_gap"].sum()),
        "in_annular_24_144_nonfood": in_gap,
        "frac_annular_24_144_nonfood": _rate(in_gap, int(zones["intercoil_gap"].sum())),
        "outer_144_exterior_area": int(zones["outer_exterior"].sum()),
        "in_outer_144_exterior": in_outer,
        "frac_outer_144_exterior": _rate(in_outer, int(zones["outer_exterior"].sum())),
        "ring_interior_area": int(zones["ring_interior"].sum()),
        "in_ring_interior": in_ring_int,
        "frac_ring_interior": _rate(in_ring_int, int(zones["ring_interior"].sum())),
        "ring_exterior_area": int(zones["ring_exterior"].sum()),
        "in_ring_exterior": in_ring_ext,
        "frac_ring_exterior": _rate(in_ring_ext, int(zones["ring_exterior"].sum())),
    }


def render_panels(pair, scales, imposed_masks=None):
    """Return boundary-shown and boundary-hidden RGB panels on exact same recorded states."""
    out = {}
    for layout_name in LAYOUTS:
        data = pair[layout_name]
        rgb_hidden = display_rgb(data, scales)
        rgb_overlaid = rgb_hidden.copy()
        boundary_mask = (imposed_masks[layout_name] > 0) if imposed_masks is not None else (data["capacity"] > 0)
        edges = outline_pixels(boundary_mask.T, WORLD, 1, 1)
        rgb_overlaid[edges] = ORANGE
        out[layout_name] = {
            "overlaid": rgb_overlaid,
            "hidden": rgb_hidden,
            "edges": edges,
        }
    return out


def compose_comparison_frame(pair, seed, update, scales, zones_by_layout, imposed_masks=None):
    panels = render_panels(pair, scales, imposed_masks=imposed_masks)
    canvas = Image.new("RGB", FRAME_SIZE, PAGE)
    d = ImageDraw.Draw(canvas)
    d.text((40, 16), f"Seed {seed}: Static Ring vs. Static 2.5-Turn Spiral | Update {update:04d} / 1000", font=font(25, True), fill=WHITE)
    d.text((40, 52), "Identical physics, controllers, initial non-food substrate, and 7,374-cell / 294,956.16-unit capacity budget", font=font(17), fill=SUBTEXT)

    cols = (("ring", 40, "STATIC RING (REFERENCE, R=112)"), ("spiral", 680, "STATIC SPIRAL (2.5 TURNS, R=24..144)"))
    for layout_name, x, title in cols:
        d.text((x, 90), title, font=font(21, True), fill=WHITE)

    d.text((40, 120), "WITH IMPOSED ORANGE FOOD BOUNDARY (1-cell perimeter of 7,374-cell layout)", font=font(16, True), fill=ORANGE)
    d.text((40, 754), "BOUNDARY HIDDEN | EXACT SAME RECORDED STATES (DIRECT OCCUPIED STRUCTURE VIEW)", font=font(16, True), fill=SUBTEXT)

    for layout_name, x, _ in cols:
        data = pair[layout_name]
        occ = data["genome"] >= 0
        _, gcounts = np.unique(data["genome"][occ], return_counts=True)
        ent = shannon_bits(gcounts)
        zm = zone_metrics(occ, zones_by_layout[layout_name])

        overlaid_img = Image.fromarray(panels[layout_name]["overlaid"]).resize((PANEL_W, PANEL_W), Image.Resampling.NEAREST)
        hidden_img = Image.fromarray(panels[layout_name]["hidden"]).resize((PANEL_W, PANEL_W), Image.Resampling.NEAREST)
        canvas.paste(overlaid_img, (x, 146))
        canvas.paste(hidden_img, (x, 780))
        d.rectangle((x - 1, 145, x + PANEL_W, 146 + PANEL_W), outline=PANEL_BORDER, width=1)
        d.rectangle((x - 1, 779, x + PANEL_W, 780 + PANEL_W), outline=PANEL_BORDER, width=1)

        d.text(
            (x, 712),
            f"Occupied {zm['occupied_cells']:,} | Own food {zm['in_own_food']:,}/7,374 ({zm['frac_own_food']:.1%}) | Outside {zm['frac_outside_own_food']:.1%} ({zm['concentration_ratio']:.1f}x)",
            font=font(16),
            fill=WHITE,
        )
        if layout_name == "spiral":
            line2 = f"H {ent:.2f}b | Core r<24: {zm['in_inner_core']:,} ({zm['frac_inner_core']:.1%}) | Gap: {zm['in_annular_24_144_nonfood']:,} ({zm['frac_annular_24_144_nonfood']:.1%}) | Outer: {zm['in_outer_144_exterior']:,} ({zm['frac_outer_144_exterior']:.1%})"
        else:
            line2 = f"H {ent:.2f}b | Ring interior r<112: {zm['in_ring_interior']:,} ({zm['frac_ring_interior']:.1%}) | Exterior r>112: {zm['in_ring_exterior']:,} ({zm['frac_ring_exterior']:.1%})"
        d.text((x, 1348), line2, font=font(14), fill=SUBTEXT)

    d.text((40, 1378), "Full 400x400 grid -> 560x560 NEAREST | Fixed shared RGB max scales across all 4 runs | Empty RGB (8,13,21) | 10 updates/frame | 5 fps | No interpolation", font=font(15), fill=WHITE)
    return canvas


def plot_summary(target, logs_by_seed, common_rows):
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2), dpi=160, sharex=True)
    series = {
        (s, layout): [r for r in common_rows if r["seed"] == s and r["layout"] == layout]
        for s in SEEDS
        for layout in LAYOUTS
    }
    colors = {"ring": RING_COLOR, "spiral": SPIRAL_COLOR}
    labels = {"ring": "Static Ring (R=112)", "spiral": "Static Spiral (2.5 turns, R=24..144)"}
    for idx, seed in enumerate(SEEDS):
        ax_top, ax_bot = axes[0, idx], axes[1, idx]
        for layout in LAYOUTS:
            rows = series[(seed, layout)]
            ups = [r["completed_update"] for r in rows]
            ax_top.plot(ups, [r["occupied_cells"] for r in rows], color=colors[layout], lw=2.0, label=f"{labels[layout]} — total")
            ax_top.plot(ups, [r["in_own_food"] for r in rows], color=colors[layout], lw=1.6, ls="--", label=f"{labels[layout]} — own food")
            ax_bot.plot(ups, [100.0 * r["frac_own_food"] for r in rows], color=colors[layout], lw=2.0, label=f"{labels[layout]} — own food %")
            if layout == "spiral":
                ax_bot.plot(ups, [100.0 * r["frac_annular_24_144_nonfood"] for r in rows], color=colors[layout], lw=1.6, ls=":", label="Spiral coil gap (24..144 non-food) %")
                ax_bot.plot(ups, [100.0 * r["frac_outer_144_exterior"] for r in rows], color="#fb7185", lw=1.4, ls="-.", label="Spiral outer (r>144) %")
            else:
                ax_bot.plot(ups, [100.0 * r["frac_outside_own_food"] for r in rows], color=colors[layout], lw=1.5, ls=":", label="Ring outside food %")
        ax_top.set_title(f"Seed {seed}: Total vs. Own-Food Occupancy")
        ax_top.set_ylabel("Cells")
        ax_top.grid(alpha=0.25)
        ax_bot.set_title(f"Seed {seed}: Spatial Concentration (% of Region Occupied)")
        ax_bot.set_xlabel("Completed Update")
        ax_bot.set_ylabel("Occupied (%)")
        ax_bot.set_ylim(0, 102)
        ax_bot.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=8, loc="upper left")
    axes[1, 1].legend(fontsize=7.5, loc="best")
    fig.suptitle("Static Ring vs. Static 2.5-Turn Spiral Occupancy & Gap Behavior (10-Update Samples)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(target / "spiral_vs_ring_trajectories.png")
    plt.close(fig)


def analyze(output):
    p = read_protocol(output)
    target = output / "analysis"
    require(not target.exists(), "Refusing to overwrite existing spiral analysis")
    for seed in SEEDS:
        validate_seed(output, seed)
    target.mkdir()

    with np.load(output / "initial_reserves.npz") as saved:
        ring_cap = saved["ring"].copy()
        spiral_cap = saved["spiral"].copy()
    ring_mask = ring_cap > 0
    spiral_mask = spiral_cap > 0
    zones_by_layout = geometric_zones(ring_mask, spiral_mask)

    runs = {(seed, layout): run_dir_for(p, layout, seed) for seed in SEEDS for layout in LAYOUTS}
    indices = {k: json.loads((r / "visual_states/index.json").read_text()) for k, r in runs.items()}

    scales = np.zeros(3, np.float32)
    for (seed, layout), run in runs.items():
        for u in COMMON_UPDATES:
            scales = np.maximum(scales, load_visual(run, u, indices[(seed, layout)])["planes"].max(axis=(1, 2)))

    common_rows = []
    summary_rows = []
    concise_rows = []
    logs_by_seed = {}
    initial_final_arrays = []
    initial_final_keys = []

    for seed in SEEDS:
        logs = logs_by_seed[seed] = {}
        occ_series = {}
        end_metrics = {}
        for layout in LAYOUTS:
            run = runs[(seed, layout)]
            with (run / "resource_metrics.csv").open() as f:
                logs[layout] = {
                    int(r["completed_update"]): {
                        k: int(v) if k in {"completed_update", "occupied_cells", "occupied_inside_source", "occupied_outside_source", "source_cells"} else float(v)
                        for k, v in r.items()
                    }
                    for r in csv.DictReader(f)
                }
            events = read_cell_events(run / "cell_events.csv", 1000)
            churn, repl = per_update_event_rates(events)
            occ_list = []
            ent_list = []
            previous = None
            for u in COMMON_UPDATES:
                data = load_visual(run, u, indices[(seed, layout)])
                occ = data["genome"] >= 0
                occ_list.append(occ)
                _, gcounts = np.unique(data["genome"][occ], return_counts=True)
                ent = shannon_bits(gcounts)
                ent_list.append(ent)
                zm = zone_metrics(occ, zones_by_layout[layout])
                ep = (
                    endpoint_metrics(previous, data, WORLD)
                    if previous is not None
                    else {k: "" for k in ("occupied", "gains", "losses", "persistent_occupied", "genome_replacement")}
                )
                common_rows.append({
                    "run_id": f"{layout}_seed{seed}",
                    "seed": seed,
                    "layout": layout,
                    "completed_update": u,
                    "genome_shannon_bits": ent,
                    **zm,
                    **{f"interval_{k}": v for k, v in ep.items()},
                })
                previous = data

            occ_series[layout] = occ_list
            if layout == "spiral":
                initial_final_arrays.append(np.stack([load_state(run, u).numpy() for u in (0, 1000)]))
                initial_final_keys.append(f"{layout}_seed{seed}")

            changes = change_summary(occ_list)
            late_occ = occ_list[50:]  # updates 500..1000 step 10 (51 captures)
            metrics = churn_metrics(events)
            last_row = [r for r in common_rows if r["seed"] == seed and r["layout"] == layout][-1]
            res_end = logs[layout][1000]
            persistent_all = np.logical_and.reduce(late_occ)
            z = zones_by_layout[layout]
            row = {
                "run_id": f"{layout}_seed{seed}",
                "seed": seed,
                "layout": layout,
                "reused_reference": layout == "ring",
                "food_area": last_row["own_food_area"],
                "endpoint_active_food_area": int(res_end["source_cells"]),
                "endpoint_in_active_food": int(res_end["occupied_inside_source"]),
                "initial_reserve_capacity": p["budget"]["total_capacity"],
                "final_remaining_capacity": float(res_end["remaining_capacity"]),
                "requested_energy": float(res_end["cumulative_requested"]),
                "delivered_energy": float(res_end["cumulative_delivered"]),
                "initial_occupied": int(logs[layout][0]["occupied_cells"]),
                "endpoint_occupied": last_row["occupied_cells"],
                "endpoint_in_own_food": last_row["in_own_food"],
                "endpoint_frac_own_food": last_row["frac_own_food"],
                "endpoint_in_outside_own_food": last_row["in_outside_own_food"],
                "endpoint_frac_outside_own_food": last_row["frac_outside_own_food"],
                "endpoint_concentration_ratio": last_row["concentration_ratio"],
                "endpoint_in_inner_core": last_row["in_inner_core"],
                "endpoint_frac_inner_core": last_row["frac_inner_core"],
                "endpoint_in_annular_24_144_nonfood": last_row["in_annular_24_144_nonfood"],
                "endpoint_frac_annular_24_144_nonfood": last_row["frac_annular_24_144_nonfood"],
                "endpoint_in_outer_144_exterior": last_row["in_outer_144_exterior"],
                "endpoint_frac_outer_144_exterior": last_row["frac_outer_144_exterior"],
                "endpoint_in_ring_interior": last_row["in_ring_interior"],
                "endpoint_frac_ring_interior": last_row["frac_ring_interior"],
                "endpoint_in_ring_exterior": last_row["in_ring_exterior"],
                "endpoint_frac_ring_exterior": last_row["frac_ring_exterior"],
                "endpoint_genome_shannon_bits": last_row["genome_shannon_bits"],
                "mean_late_genome_shannon_bits": float(np.mean(ent_list[51:])),
                **metrics,
                "snapshot_late_change": changes["late_change"],
                "snapshot_changed_from_start": changes["changed_from_start"],
                "samplewise_persistent_500_1000": int(persistent_all.sum()),
                "ever_occupied_500_1000": int(np.logical_or.reduce(late_occ).sum()),
                "samplewise_persistent_in_own_food_500_1000": int((persistent_all & z["own_food"]).sum()),
                "samplewise_persistent_outside_own_food_500_1000": int((persistent_all & z["outside_own_food"]).sum()),
                "samplewise_persistent_in_annular_24_144_nonfood_500_1000": int((persistent_all & z["intercoil_gap"]).sum()),
                "samplewise_persistent_in_inner_core_500_1000": int((persistent_all & z["inner_core"]).sum()),
                "samplewise_persistent_in_outer_144_500_1000": int((persistent_all & z["outer_exterior"]).sum()),
                "endpoint_occupied_components_all": len(_count_components(occ_list[-1], diag=True)),
                "endpoint_occupied_components_outside_food": len(_count_components(occ_list[-1] & z["outside_own_food"], diag=True)),
            }
            summary_rows.append(row)
            end_metrics[layout] = row
            for fname in ("meta.json", "config.json", "cell_events.csv", "resource_metrics.csv"):
                shutil.copy2(run / fname, target / f"{layout}_seed{seed}_{fname}")
            save_json(target / f"{layout}_seed{seed}_captures.json", indices[(seed, layout)])

        ring_row = end_metrics["ring"]
        for layout in LAYOUTS:
            r = dict(end_metrics[layout])
            r["delta_occupied_vs_ring_same_seed"] = r["endpoint_occupied"] - ring_row["endpoint_occupied"]
            r["delta_own_food_vs_ring_same_seed"] = r["endpoint_in_own_food"] - ring_row["endpoint_in_own_food"]
            r["delta_entropy_vs_ring_same_seed"] = r["endpoint_genome_shannon_bits"] - ring_row["endpoint_genome_shannon_bits"]
            r["delta_persistent_vs_ring_same_seed"] = r["samplewise_persistent_500_1000"] - ring_row["samplewise_persistent_500_1000"]
            concise_rows.append(r)

    write_csv(target / "common_capture_measurements.csv", common_rows)
    write_csv(target / "summary.csv", summary_rows)
    write_csv(output / "metrics_table.csv", concise_rows)
    np.savez_compressed(
        target / "initial_final_states.npz",
        run_ids=np.array(initial_final_keys),
        updates=np.array([0, 1000]),
        states=np.stack(initial_final_arrays),
    )

    plot_summary(target, logs_by_seed, common_rows)

    viewer = viewer_for_saved_states()
    kernel_errors = []
    videos = []
    endpoints = []
    imposed_masks = {"ring": ring_mask, "spiral": spiral_mask}
    for seed in SEEDS:
        with tempfile.TemporaryDirectory(dir=ROOT / ".cache", prefix="spiral-compare-") as tmp:
            folder = Path(tmp)
            for i, u in enumerate(COMMON_UPDATES):
                pair = {layout: load_visual(runs[(seed, layout)], u, indices[(seed, layout)]) for layout in LAYOUTS}
                frame = compose_comparison_frame(pair, seed, u, scales, zones_by_layout, imposed_masks=imposed_masks)
                frame.save(folder / f"frame_{i:04d}.png")
                if u in (0, 250, 500, 750, 1000):
                    frame.save(target / f"compare_seed{seed}_{u:04d}.png")
                if u == 1000:
                    endpoints.append(frame)
                if u in (0, 500, 1000):
                    for data in pair.values():
                        kernel_errors.append(verify_kernel(data, scales, viewer))
            vinfo = encode_and_verify(folder, target / f"ring_vs_spiral_seed{seed}.mp4", 5, len(COMMON_UPDATES), FRAME_SIZE)
            vinfo["seed"] = seed
            vinfo["updates"] = COMMON_UPDATES
            videos.append(vinfo)

    gallery = Image.new("RGB", (FRAME_SIZE[0], FRAME_SIZE[1] * 2), PAGE)
    for idx, img in enumerate(endpoints):
        gallery.paste(img, (0, FRAME_SIZE[1] * idx))
    gallery.save(target / "endpoint_gallery.png")

    manifest = {
        "protocol_sha256": sha256(output / "protocol.json"),
        "videos": videos,
        "renderer": "trusted max-norm energy/infrastructure/rotation; occupied cells only, empty RGB 8/13/21",
        "fixed_shared_fullworld_scales": scales.tolist(),
        "trusted_kernel_max_error": max(kernel_errors),
        "views": {
            "overlaid": "solid orange RGB (255,172,74) 1-cell border on fixed 7,374-cell imposed food layout before NEAREST resize",
            "hidden": "identical recorded state array and shared RGB scales with zero food overlay",
        },
        "camera": {"roi": list(WORLD), "display_panel": [PANEL_W, PANEL_W], "capture_interval": 10, "fps": 5},
        "scoring": "ASAL objective, scoring renderer, preprocessing, controllers, mutation, and simulator physics unchanged; no optimization",
        "analysis_source_sha256": {str(Path(__file__).relative_to(ROOT)): sha256(Path(__file__))},
        "limitations": "Two predefined exploratory seeds (42, 43); 1,000-update horizon; sample-wise persistence does not establish uninterrupted survival or lineage; spatial concentration along the imposed spiral does not establish higher complexity or evolved maze navigation.",
    }
    save_json(target / "manifest.json", manifest)
    save_json(target / "artifact_sha256.json", {str(f.relative_to(target)): sha256(f) for f in sorted(target.iterdir()) if f.is_file()})
    print("Saved spiral analysis:", target, "shared scales:", scales.tolist(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "run", "analyze"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path)
    parser.add_argument("--ring-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if args.stage == "prepare":
        if args.raw_dir is None:
            parser.error("prepare requires a fresh --raw-dir")
        prepare(output, args.raw_dir.resolve(), ring_dir=args.ring_dir)
    elif args.stage == "run":
        run_all(output)
    else:
        analyze(output)


if __name__ == "__main__":
    main()
