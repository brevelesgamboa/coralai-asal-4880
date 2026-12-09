"""Four uncached public-path runs and passive, identified repeatability analysis."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import shutil
import time

import numpy as np
from PIL import Image
import torch

from scripts.coralai_search import ROOT, read_json, save_json, sha256
from scripts.coralai_illuminate import execute_candidate, seal
from scripts.coralai_protocol import (capture_sources, require_sources, temporal_settings, validate_protocol,
                                      ecosystem_measurements)
from scripts.coralai_temporal import TemporalEvaluator, require, temporal_score, write_csv
from scripts.clip_scoring import load_clip_image
from scripts.analyze_food_movement import initial_equality
from coralai.provenance import effective_configuration


def objectives(z, text):
    import jax
    import jax.numpy as jnp
    from asal_metrics import calc_supervised_target_score
    with jax.default_matmul_precision("highest"):
        supervised = float(jax.device_get(calc_supervised_target_score(jnp.asarray(z), text)))
    return {"temporal_loss": temporal_score(z)["loss_oe"], "supervised_loss": supervised}


def array_difference(left, right):
    require(left.shape == right.shape and left.dtype == right.dtype, "Compared array layouts differ")
    delta = np.abs(left.astype(np.float64) - right.astype(np.float64))
    return {"equal_values": bool(np.array_equal(left, right)), "equal_bytes": left.tobytes() == right.tobytes(),
            "different_values": int(np.count_nonzero(left != right)), "maximum_absolute_difference": float(delta.max()),
            "mean_absolute_difference": float(delta.mean())}


def compare_traces(left_run, right_run, csv_path):
    left = read_json(left_run / "repeatability/trace.json")
    right = read_json(right_run / "repeatability/trace.json")
    require([(r["completed_update"], r["phase"]) for r in left["records"]] ==
            [(r["completed_update"], r["phase"]) for r in right["records"]], "Trace schedules differ")
    completed = [[r for r in trace["records"] if r["phase"] == "completed"] for trace in (left, right)]
    rows, first_phase, first_rng = [], None, {}
    with np.load(left_run / "repeatability/arrays.npz") as la, np.load(right_run / "repeatability/arrays.npz") as ra:
        for a, b in zip(left["records"], right["records"]):
            for name in a["rng"]:
                if a["rng"][name] != b["rng"][name] and name not in first_rng:
                    first_rng[name] = {"completed_update": a["completed_update"], "phase": a["phase"]}
            if first_phase is None and (a["state_sha256"] != b["state_sha256"] or a.get("output_sha256") != b.get("output_sha256")):
                first_phase = {"completed_update": a["completed_update"], "phase": a["phase"],
                    "input_state_bytes_equal": (a["input_state_sha256"] == b["input_state_sha256"]) if "input_state_sha256" in a else None,
                    "output_buffer_initial_bytes_equal": (a["output_initial_sha256"] == b["output_initial_sha256"]) if "output_initial_sha256" in a else None,
                    "rng_states_equal": a["rng"] == b["rng"],
                    "different_channels": [i for i, (x, y) in enumerate(zip(a["channel_sha256"], b["channel_sha256"])) if x != y]}
                if "output_array" in a:
                    av, bv = la[a["output_array"]], ra[b["output_array"]]
                    first_phase["output_difference"] = array_difference(av, bv)
                    index = tuple(np.argwhere(av != bv)[0]) if np.any(av != bv) else None
                    if index is not None:
                        first_phase["first_different_output"] = {"index": list(map(int, index)), "left": float(av[index]), "right": float(bv[index])}
        for a, b in zip(*completed):
            av, bv = la[a["state_array"]], ra[b["state_array"]]
            occupied_a, occupied_b = av[0, 13] >= 0, bv[0, 13] >= 0
            diff = array_difference(av, bv)
            rows.append({"completed_update": a["completed_update"], "state_values_equal": diff["equal_values"],
                "state_bytes_equal": diff["equal_bytes"], "maximum_state_absolute_difference": diff["maximum_absolute_difference"],
                "different_state_values": diff["different_values"],
                "different_genome_ids": int((av[0, 13] != bv[0, 13]).sum()),
                "occupied_mask_disagreement_cells": int((occupied_a != occupied_b).sum()),
                "left_occupied_cells": int(occupied_a.sum()), "right_occupied_cells": int(occupied_b.sum()),
                "channel_maximum_absolute_difference": np.abs(av.astype(np.float64) - bv.astype(np.float64))[0].max(axis=(1, 2)).tolist(),
                "capacity_bytes_equal": a["capacity_sha256"] == b["capacity_sha256"],
                "last_injection_bytes_equal": a["last_injection_sha256"] == b["last_injection_sha256"],
                "controller_parameters_equal": a["controller_parameters_sha256"] == b["controller_parameters_sha256"],
                "genomes_equal": a["genomes_sha256"] == b["genomes_sha256"], "genome_order_equal": a["genome_keys"] == b["genome_keys"]})
    write_csv(csv_path, rows)
    initial_a, initial_b = completed[0][0], completed[1][0]
    runtime_changes = {k: [left["runtime"][k], right["runtime"][k]] for k in left["runtime"]
                       if left["runtime"][k] != right["runtime"][k]}
    return {"initial_full_state_bytes_equal": rows[0]["state_bytes_equal"],
        "initial_rng_states_equal": initial_a["rng"] == initial_b["rng"],
        "initial_genome_order_equal": initial_a["genome_keys"] == initial_b["genome_keys"],
        "initial_genomes_equal": initial_a["genomes_sha256"] == initial_b["genomes_sha256"],
        "initial_controller_parameters_equal": initial_a["controller_parameters_sha256"] == initial_b["controller_parameters_sha256"],
        "first_numerical_completed_update": next((r["completed_update"] for r in rows if not r["state_values_equal"]), None),
        "first_genome_id_completed_update": next((r["completed_update"] for r in rows if r["different_genome_ids"]), None),
        "first_occupancy_completed_update": next((r["completed_update"] for r in rows if r["occupied_mask_disagreement_cells"]), None),
        "first_differing_phase": first_phase, "first_rng_divergence": first_rng,
        "resource_capacity_equal_all_updates": all(r["capacity_bytes_equal"] for r in rows),
        "resource_injection_equal_all_updates": all(r["last_injection_bytes_equal"] for r in rows),
        "first_controller_parameter_divergence": next((r["completed_update"] for r in rows if not r["controller_parameters_equal"]), None),
        "first_chunk_event_difference": next((i for i, (a, b) in enumerate(zip(left["chunk_events"], right["chunk_events"])) if a != b), None),
        "chunk_event_counts": [len(left["chunk_events"]), len(right["chunk_events"])],
        "runtime_differences": runtime_changes, "final": rows[-1]}


def run(args):
    plan_path = Path(args.plan).resolve()
    plan = read_json(plan_path)
    p_path = ROOT / plan["protocol_source"]
    p = read_json(p_path)
    validate_protocol(p)
    require(plan["simulation_seed"] == 303 and plan["repetitions_per_configuration"] == 2
        and plan["maximum_diagnostic_executions"] == 4 and plan["cache_reuse"] is False, "Frozen four-execution diagnostic required")
    require(list(plan["configurations"]) == ["handmade", "novelty_selected"], "Use frozen selected configurations")
    smoke = ROOT / plan["smoke_source"]
    require(sha256(smoke / "manifest.json") == plan["smoke_manifest_sha256"], "Recorded smoke identity changed")
    for choice in plan["configurations"].values():
        record = read_json(smoke / "candidates" / f"{choice['smoke_logical_id']}.json")
        require(record["effective_settings_by_seed"][0] == choice["effective_config"], "Frozen configuration differs from smoke")
    output, raw = Path(args.output_dir).resolve(), Path(args.raw_dir).resolve()
    require(not output.exists() and not raw.exists(), "Diagnostic outputs must be fresh")
    require(raw.is_relative_to(ROOT / ".cache") and not output.is_relative_to(raw) and not raw.is_relative_to(output), "Keep raw observations in separate ignored .cache storage")
    output.mkdir(parents=True)
    raw.mkdir(parents=True)
    started = time.perf_counter()
    source = capture_sources(output, p_path)
    for path in (ROOT / "scripts/coralai_repeatability.py", plan_path):
        name = path.relative_to(ROOT).as_posix()
        source["source_sha256"][name] = sha256(path)
        target = output / "source" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    save_json(output / "plan.json", plan)
    evaluator = TemporalEvaluator(temporal_settings(p), output, renderer=p["renderer"])
    require(all(evaluator.model_identity.get(k) == v for k, v in p["model"].items()), "Pinned cached CLIP differs")
    text = evaluator.scorer.text_embeddings([p["supervised_target"]["text"]])
    np.save(output / "target_embedding.npy", np.asarray(text))
    signature = inspect.signature(evaluator.scorer.model.clip_model.get_image_features)
    require(signature.parameters["train"].default is False, "CLIP must use evaluation mode")
    records, attempts = [], 0
    for repetition in (1, 2):
        for label, choice in plan["configurations"].items():
            require_sources(source)
            identity = attempts
            attempts += 1
            save_json(output / "accounting.json", {"simulator_attempts": attempts, "maximum_diagnostic_attempts": 4,
                "simulation_cache_enabled": False, "confirmation_executions": 0})
            require(attempts <= 4, "Four-execution diagnostic budget exhausted")
            config = choice["effective_config"]
            record, score = execute_candidate(evaluator, config, output, raw, identity, None, [], 0,
                                             evaluation_options={"repeatability_trace": True})
            directory = output / "candidates" / f"{identity:06d}"
            z = np.load(directory / "embeddings.npy")
            values = objectives(z, text)
            record.update(execution_id=f"{label}_r{repetition}", repetition=repetition, configuration=label,
                raw_run=score["run"], scoring_directory=directory.relative_to(output).as_posix(), objectives=values,
                common_measurements=ecosystem_measurements(score["run"], score["measurements"]))
            save_json(directory / "execution.json", record)
            records.append(record)
    comparisons = {}
    for label in plan["configurations"]:
        a, b = [r for r in records if r["configuration"] == label]
        run_a, run_b = Path(a["raw_run"]), Path(b["raw_run"])
        require(effective_configuration(read_json(run_a / "config.json")) == effective_configuration(read_json(run_b / "config.json")), "Execution settings differ")
        comparison = compare_traces(run_a, run_b, output / f"{label}_per_update.csv")
        comparison["checkpoint_initial_equality"] = initial_equality({a["execution_id"]: run_a, b["execution_id"]: run_b})
        comparison["execution_ids"] = [a["execution_id"], b["execution_id"]]
        comparison["objectives"] = [a["objectives"], b["objectives"]]
        comparison["objective_difference_second_minus_first"] = {key: b["objectives"][key] - a["objectives"][key] for key in a["objectives"]}
        comparison["common_measurements"] = [a["common_measurements"], b["common_measurements"]]
        left_dir, right_dir = [output / r["scoring_directory"] for r in (a, b)]
        left_z, right_z = np.load(left_dir / "embeddings.npy"), np.load(right_dir / "embeddings.npy")
        comparison["embedding_difference"] = array_difference(left_z, right_z)
        pixels_a, pixels_b = [np.asarray(Image.open(d / "preview.png")) for d in (left_dir, right_dir)]
        comparison["final_scoring_image_difference"] = dict(array_difference(pixels_a, pixels_b),
            different_rgb_pixels=int(np.any(pixels_a != pixels_b, axis=-1).sum()))
        comparisons[label] = comparison
    image_checks = {}
    # These calls recompute embeddings from exact saved pixels; no simulator runs.
    for record in records:
        directory = output / record["scoring_directory"]
        images = [load_clip_image(directory / "scoring_images" / f"update_{u:07d}.png") for u in plan["scored_updates"]]
        first = np.asarray(evaluator.scorer.image_embeddings(images))
        second = np.asarray(evaluator.scorer.image_embeddings(images))
        np.save(directory / "recomputed_embeddings.npy", first)
        image_checks[record["execution_id"]] = {"saved_vs_recomputed": array_difference(np.load(directory / "embeddings.npy"), first),
            "recomputed_twice": array_difference(first, second)}
    handmade = read_json(smoke / "candidates/reference_handmade.json")
    selected = read_json(smoke / "candidates/temporal_novelty_o0_c0000.json")
    margin = handmade["objectives"]["temporal_novelty"]["per_seed_loss"][0] - selected["objectives"]["temporal_novelty"]["per_seed_loss"][0]
    matched = [{"repetition": rep, "handmade_minus_selected_temporal_loss":
        next(r for r in records if r["configuration"] == "handmade" and r["repetition"] == rep)["objectives"]["temporal_loss"] -
        next(r for r in records if r["configuration"] == "novelty_selected" and r["repetition"] == rep)["objectives"]["temporal_loss"]}
        for rep in (1, 2)]
    save_json(output / "comparisons.json", {"pairs": comparisons, "identical_saved_image_embedding_checks": image_checks,
        "smoke_margin_comparison": {"same_seed": 303, "same_scored_updates": plan["scored_updates"],
            "smoke_handmade_minus_selected_per_seed_temporal_loss": margin, "diagnostic_matched_repetitions": matched,
            "limit": "Per-seed/window losses only. One seed and two repeats per configuration cannot establish selection stability or compare variability with the smoke's two-seed mean-plus-SD aggregate."}})
    (output / "export").mkdir()
    exports = []
    for record in records:
        image = output / record["scoring_directory"] / "preview.png"
        destination = output / "export" / f"{record['execution_id']}.png"
        shutil.copyfile(image, destination)
        exports.append({"execution_id": record["execution_id"], "operation": "saved-frame export", "identical_bytes": sha256(image) == sha256(destination)})
    save_json(output / "export/export.json", exports)
    require_sources(source)
    save_json(output / "meta.json", {"schema_version": 1, "simulator_executions": attempts, "source": source,
        "simulation_cache_enabled": False, "simulation_seed": 303, "physics_contract": "coral_dev_perimeter8_v1",
        "renderer": p["renderer"], "model": evaluator.model_identity, "clip_train_default": False,
        "model_parameter_dtypes": evaluator.scorer.parameter_dtypes, "scoring_device": str(evaluator.scorer.device),
        "runtime_seconds": time.perf_counter() - started, "raw_directory": str(raw), "confirmation_executions": 0,
        "observation_policy": plan["instrumentation"], "execution_ids": [r["execution_id"] for r in records]})
    seal(output)
    print(json.dumps({"output": str(output), "simulator_executions": attempts,
        "pairs": {name: {key: data[key] for key in ("first_numerical_completed_update", "first_occupancy_completed_update", "first_differing_phase", "objective_difference_second_minus_first")} for name, data in comparisons.items()}}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--raw-dir", required=True, type=Path)
    run(parser.parse_args())
