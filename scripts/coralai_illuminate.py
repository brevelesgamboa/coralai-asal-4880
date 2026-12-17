"""Environment-configuration illumination using original Torch/Taichi Coralai.

Host-side candidate execution; existing ASAL final-image archive retention.
Saved-frame export never invokes the simulator or CLIP.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import shutil
from scripts.coralai_portability import git_provenance
import sys

import numpy as np
from PIL import Image, ImageDraw

from scripts.coralai_search import ROOT, read_json, save_json, sha256
from scripts.coralai_rendering import OCCUPANCY, renderer_metadata
from scripts.clip_scoring import CLIP_MODEL, CLIP_REVISION
from scripts.coralai_temporal import (TemporalEvaluator, apply_parameters, compare_budgets,
                                      require, validate_setup)
from coralai.provenance import comparable_configuration, simulator_fingerprint
from scripts.coralai_environment_bundle import snapshot_environment
from external.coralai.experiments.coral_dev.food_design import environment_identity

PHYSICS = "coral_dev_perimeter8_v1"
BOUNDS = {"shift_interval": {"min": 10, "max": 60, "integer": True},
          "shift_cells": {"min": 1, "max": 8, "integer": True}}
SOURCES = ("scripts/coralai_illuminate.py", "scripts/coralai_temporal.py", "scripts/coralai_portability.py",
           "scripts/coralai_environment_bundle.py", "scripts/coralai_food_designs.py", "scripts/coralai_workbench.py",
           "scripts/coralai_search.py", "scripts/coralai_rendering.py", "scripts/clip_scoring.py",
           "scripts/evaluate_survival.py", "scripts/analyze_food_movement.py",
           "substrates/coralai.py", "foundation_models/clip.py", "asal_metrics.py", "main_illuminate.py")


def config_key(config):
    return tuple(config["env_options"][name] for name in BOUNDS)


def propose(rng, config, seen, *, parent=None, sigma=.1):
    """Unique decoded worlds; clipping/rounding duplicates redraw deterministically.

    Children are Gaussian perturbations of the retained parent's decoded vector.
    Exhaustion fails before a duplicate simulation, without an unbounded loop.
    """
    center = None if parent is None else np.array([
        (parent["config"]["env_options"][name] - spec["min"]) / (spec["max"] - spec["min"])
        for name, spec in BOUNDS.items()])
    for attempt in range(10000):
        vector = rng.uniform(size=2) if center is None else np.clip(center + rng.normal(0, sigma, 2), 0, 1)
        candidate = apply_parameters(config, vector, BOUNDS)
        key = config_key(candidate)
        if key not in seen:
            seen.add(key)
            return candidate, vector.tolist(), attempt
    raise ValueError("Unique proposal attempts exhausted; no duplicate was executed")


def retain(records, capacity, k):
    """Reuse the tested JAX selection function, with original simulations on host."""
    import jax
    import jax.numpy as jnp
    from main_illuminate import select_archive
    pool = {"candidate_id": jnp.array([r["candidate_id"] for r in records]),
            "z": jnp.array(np.stack([r["descriptor"] for r in records]))}
    with jax.default_matmul_precision("highest"):
        archive, kept, killed = select_archive(pool, k, len(records) - capacity)
    return [int(x) for x in np.asarray(archive["candidate_id"])], np.asarray(kept).tolist(), np.asarray(killed).tolist()


def reconstruct(ids, descriptors, capacity, k):
    """Independent NumPy oracle; first pool row wins a removal tie."""
    z = np.asarray(descriptors, dtype=np.float32)
    distance = -(z @ z.T)
    np.fill_diagonal(distance, np.inf)
    killed = []
    for _ in range(len(ids) - capacity):
        nearest = np.partition(distance, k - 1, axis=1)[:, :k].mean(axis=1)
        index = int(np.argmin(nearest))
        killed.append(index)
        distance[index, :] = np.inf
        distance[:, index] = np.inf
    kept = [i for i in range(len(ids)) if i not in killed]
    return [ids[i] for i in kept], kept, killed


def verify_retention(output):
    archive = read_json(output / "archive.json")
    expected = list(range(archive["capacity"]))
    checks = []
    for trace in archive["selection"]:
        require(trace["pool_ids"][:len(expected)] == expected, "Pool lost prior retained identities")
        descriptors = []
        for identity in trace["pool_ids"]:
            record = read_json(output / "candidates" / f"{identity:06d}" / "candidate.json")
            if identity not in expected:
                require(record["parent_id"] in expected, "Child parent was not retained")
            descriptors.append(np.load(output / record["descriptor_file"]))
        actual = reconstruct(trace["pool_ids"], descriptors, archive["capacity"], archive["k_nbrs"])
        require(actual == (trace["retained_ids"], trace["kept_rows"], trace["removed_rows"]), "Independent retention differs")
        expected = actual[0]
        checks.append({"iteration": trace["iteration"], "retained_ids": expected, "matches": True})
    require(expected == archive["retained_ids"], "Final retained IDs differ")
    return {"method": "independent NumPy negative-cosine greedy removal from saved final descriptors",
            "tie_rule": "remove first pool row at exact minimum; survivors retain pool order", "checks": checks,
            "retained_ids": expected, "matches": True}


def source_record(output):
    simulator = simulator_fingerprint()
    paths = [ROOT / name for name in SOURCES]
    paths += [ROOT / "external/coralai" / name for name in simulator["source_sha256"]]
    sources = {path.relative_to(ROOT).as_posix(): sha256(path) for path in paths}
    for path in paths:
        destination = output / "source" / path.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
    git = git_provenance(ROOT)
    return {"git_head": git["head"], "git": git,
            "source_sha256": sources, "simulator_provenance": simulator,
            "command": shlex.join([sys.executable, *sys.argv]), "cwd": str(ROOT),
            "python": sys.executable}


def seal(output):
    save_json(output / "manifest.json", {p.relative_to(output).as_posix(): sha256(p)
        for p in sorted(output.rglob("*")) if p.is_file() and p.name != "manifest.json"})


def verify_artifacts(output):
    """Compact evidence is sufficient for export; raw checkpoints stay separate."""
    manifest = read_json(output / "manifest.json")
    for name in ("meta.json", "archive.json", "retention_verification.json", "scorer.json"):
        require(name in manifest, f"Missing artifact: {name}")
    for name, digest in manifest.items():
        require(sha256(output / name) == digest, f"Changed artifact: {name}")
    meta = read_json(output / "meta.json")
    require(meta["physics_contract"] == PHYSICS and meta["renderer"]["name"] == OCCUPANCY, "Unidentified physics/renderer")
    for identity in range(meta["candidate_executions"]):
        folder = f"candidates/{identity:06d}"
        for name in ("candidate.json", "effective_config.json", "embeddings.npy", "descriptor.npy", "scores.json", "run_meta.json", "raw_manifest.json", "initial_controller.json", "preview.png"):
            require(f"{folder}/{name}" in manifest, f"Missing candidate artifact: {folder}/{name}")
        record = read_json(output / folder / "candidate.json")
        z = np.load(output / folder / "embeddings.npy")
        require(record["candidate_id"] == identity and np.array_equal(z[-1], np.load(output / folder / "descriptor.npy")), "Descriptor/identity differs")
    verify_retention(output)
    return meta


def export_saved(output, destination):
    meta = verify_artifacts(output)
    archive = read_json(output / "archive.json")
    require(not destination.exists(), "Export destination must be fresh")
    destination.mkdir(parents=True)
    gallery = Image.new("RGB", (224 * len(archive["retained_ids"]), 260), "#202020")
    draw = ImageDraw.Draw(gallery)
    records = []
    for column, identity in enumerate(archive["retained_ids"]):
        source = output / "candidates" / f"{identity:06d}"
        target = destination / f"candidate_{identity:06d}"
        target.mkdir()
        for name in ("preview.png", "effective_config.json", "candidate.json", "scores.json", "descriptor.npy", "initial_controller.json"):
            shutil.copyfile(source / name, target / name)
        with Image.open(target / "preview.png") as frame:
            gallery.paste(frame, (224 * column, 36))
        record = read_json(source / "candidate.json")
        if environment_identity(record['config']) is not None:
            record['config'] = snapshot_environment(record['config'], target / 'environment')
            save_json(target / 'candidate.json', record)
            save_json(target / 'effective_config.json', record['config'])
        interval, cells = config_key(record["config"])
        draw.text((224 * column + 4, 4), f"ID {identity:06d}, parent {record['parent_id']}\ninterval {interval}, cells {cells}; update 200", fill="white")
        records.append({"candidate_id": identity, "source_preview_sha256": sha256(source / "preview.png"),
                        "export_preview_sha256": sha256(target / "preview.png")})
    gallery.save(destination / "gallery.png")
    save_json(destination / "export.json", {"operation": "saved-frame export; no simulation or model inference",
        "source": str(output), "physics_contract": meta["physics_contract"], "renderer": meta["renderer"], "entries": records})
    return records


def raw_manifest(run):
    return {p.relative_to(run).as_posix(): sha256(p) for p in sorted(run.rglob("*")) if p.is_file()}


def controller_record(run):
    """Save hashes plus canonical parameter bytes; original pickle stays local."""
    import pickle
    with (run / "checkpoint_0000000/population.pkl").open("rb") as stream:
        population = pickle.load(stream)
    digest = hashlib.sha256()
    for key in ("weights", "biases"):
        for tensor in population[key]:
            array = np.ascontiguousarray(tensor.cpu().numpy())
            digest.update(str((key, array.shape, str(array.dtype))).encode())
            digest.update(array.tobytes())
    return {"genome_keys": population["genome_keys"], "registered_controllers": len(population["genomes"]),
            "parameters_sha256": digest.hexdigest(),
            "population_pickle_sha256": sha256(run / "checkpoint_0000000/population.pkl"),
            "initial_state_sha256": sha256(run / "initial_state.pt"),
            "checkpoint": str(run / "checkpoint_0000000"),
            "rng_states": "Torch, NumPy and Python states in population.pkl; Taichi scheduling may diverge"}


def execute_candidate(evaluator, config, output, raw, identity, parent_id, vector, duplicates, *, evaluation_options=None):
    directory = output / "candidates" / f"{identity:06d}"
    score = evaluator.evaluate(config, directory, run_directory=raw / "candidates" / f"{identity:06d}" / "run", **(evaluation_options or {}))
    run = Path(score["run"])
    meta = read_json(run / "meta.json")
    require(meta["physics_contract"] == PHYSICS, "Wrong physics contract")
    require(score["renderer"]["name"] == OCCUPANCY, "Wrong scoring renderer")
    effective = read_json(directory / "effective_config.json")
    require(comparable_configuration(config) == comparable_configuration(effective), "Incorrect decoded world execution")
    z = np.load(directory / "embeddings.npy")
    require(z.ndim == 2 and len(z) == len(evaluator.settings["sampled_updates"]) and np.isfinite(z).all(), "Incomplete embeddings")
    np.save(directory / "descriptor.npy", z[-1])
    shutil.copyfile(directory / "scoring_images" / f"update_{config['steps']:07d}.png", directory / "preview.png")
    save_json(directory / "run_meta.json", meta)
    save_json(directory / "initial_controller.json", controller_record(run))
    from scripts.coralai_portability import repository_relative
    save_json(directory / "raw_manifest.json", {"run": str(run),
        "run_relative_to_repository": repository_relative(run), "sha256": raw_manifest(run)})
    record = {"candidate_id": identity, "parent_id": parent_id, "config": effective,
              "optimizer_vector": vector, "duplicate_proposals_rejected": duplicates,
              "simulation_seed": config["seed"], "physics_contract": PHYSICS, "renderer": score["renderer"],
              "descriptor_file": f"candidates/{identity:06d}/descriptor.npy",
              "descriptor": z[-1].tolist(), "temporal_loss_oe_diagnostic": score["loss_oe"],
              "temporal_novelty_diagnostic": score["novelty"]}
    if environment_identity(effective) is not None:
        record['environment_identity'] = environment_identity(effective)
    save_json(directory / "candidate.json", record)
    print(f"candidate {identity:06d}, parent {parent_id}, world {config_key(config)}, simulation {score['simulation_seconds']:.2f}s", flush=True)
    return record, score


def search(args):
    config, settings = read_json(args.config), read_json(args.search_config)
    require(getattr(args, "renderer", OCCUPANCY) == OCCUPANCY, "Initial integration uses the shared occupancy renderer")
    require(settings["parameters"] == BOUNDS and list(settings["parameters"]) == list(BOUNDS), "Use exact existing temporal parameter bounds/order")
    require(settings["model"] == CLIP_MODEL and settings["revision"] == CLIP_REVISION, "Use pinned cached CLIP")
    require(args.eval_seed == settings["simulation_seed"] == config["seed"], "Fixed simulation seed must match inputs")
    require(args.pop_size >= 2 and args.n_child >= 1 and args.n_iters >= 0 and 1 <= args.k_nbrs < args.pop_size
            and np.isfinite(args.sigma) and args.sigma > 0, "Invalid archive settings")
    require(args.pop_size + args.n_child * args.n_iters <= 408, "Finite world configuration space exhausted")
    config.update(screenshot_interval=20, max_screenshots=11, save_frame_states=True, save_initial_checkpoint=True)
    require(config["shape"] == 48 and config["steps"] == 200 and settings["sampled_updates"] == list(range(20, 201, 20)), "Initial adapter requires validated 48x48/200-update temporal schedule")
    validate_setup(config, settings)
    output, raw = Path(args.output_dir).resolve(), Path(args.raw_dir).resolve()
    require(not output.exists() and not raw.exists(), "Output and raw destinations must be fresh")
    require(raw.is_relative_to(ROOT / ".cache"), "Raw checkpoints must use ignored repository .cache storage")
    require(not output.is_relative_to(raw) and not raw.is_relative_to(output), "Keep compact output separate from raw storage")
    output.mkdir(parents=True)
    raw.mkdir(parents=True)
    config = snapshot_environment(config, output / 'environment')
    source = source_record(output)
    save_json(output / "search_settings.json", settings)
    save_json(output / "base_config.json", config)
    evaluator = TemporalEvaluator(settings, output, renderer=OCCUPANCY)
    rng = np.random.default_rng(args.seed)
    seen, records, scores, traces = set(), [], [], []
    for identity in range(args.pop_size):
        candidate, vector, duplicates = propose(rng, config, seen)
        record, score = execute_candidate(evaluator, candidate, output, raw, identity, None, vector, duplicates)
        records.append(record)
        scores.append(score)
    retained = records[:]
    for iteration in range(args.n_iters):
        children = []
        for _ in range(args.n_child):
            parent = retained[int(rng.integers(len(retained)))]
            candidate, vector, duplicates = propose(rng, config, seen, parent=parent, sigma=args.sigma)
            identity = len(records)
            record, score = execute_candidate(evaluator, candidate, output, raw, identity, parent["candidate_id"], vector, duplicates)
            records.append(record)
            children.append(record)
            scores.append(score)
        pool = retained + children
        selected, kept, killed = retain(pool, args.pop_size, args.k_nbrs)
        traces.append({"iteration": iteration, "pool_ids": [r["candidate_id"] for r in pool],
                       "retained_ids": selected, "kept_rows": kept, "removed_rows": killed})
        retained = [pool[i] for i in kept]
    from scripts.analyze_food_movement import initial_controller_equality
    controls = initial_controller_equality({str(r["candidate_id"]): Path(s["run"]) for r, s in zip(records, scores)})
    controls.update(compare_budgets(scores))
    save_json(output / "controls.json", controls)
    save_json(output / "archive.json", {"capacity": args.pop_size, "k_nbrs": args.k_nbrs,
        "retained_ids": [r["candidate_id"] for r in retained], "selection": traces,
        "retention": "main_illuminate.select_archive; greedy remove minimum mean k nearest negative cosine; first pool row wins removal ties"})
    save_json(output / "retention_verification.json", verify_retention(output))
    save_json(output / "meta.json", {"schema_version": 1, "kind": "original_coralai_environment_configuration_illumination",
        "simulator": "original Torch/Taichi Coralai via headless_coral.py subprocess; not the JAX simulator",
        "physics_contract": PHYSICS, "renderer": renderer_metadata(OCCUPANCY, (48, 48)),
        "model": evaluator.model_identity, "source": source, "raw_directory": str(raw),
        "raw_directory_relative": raw.relative_to(ROOT).as_posix(),
        "optimizer_seed": args.seed, "optimizer_rng": "NumPy default_rng; separate from simulation RNG",
        "simulation_seed": args.eval_seed, "simulation_seed_role": args.seed_role,
        "parameters": BOUNDS, "mutation_sigma_normalized": args.sigma,
        "candidate_executions": len(records), "archive_updates": args.n_iters,
        "duplicate_policy": "reject any previously decoded world; deterministic redraw, at most 10000 proposals",
        "descriptor": {"construction": "final-frame L2-normalized CLIP image embedding; no pooling, matching existing illumination",
                       "completed_update": 200, "temporal_embeddings": "20..200 every 20; initial update captured but unscored",
                       "adaptation": "original occupancy pixels replace the separate JAX simulator rendering; temporal scores are diagnostics only"},
        "replay": "saved-frame export uses compact artifacts; simulation re-execution requires matching source/model and starts from recorded seed/config; trail checkpoint continuation is unsupported; CPU scheduling can diverge",
        "limitations": "Development pipeline smoke only; no claim of scientific diversity, complexity, generalization or search improvement"})
    seal(output)
    verify_artifacts(output)
    export_saved(output, output / "export")
    print(json.dumps({"output": str(output), "retained_ids": [r["candidate_id"] for r in retained], "candidate_executions": len(records)}), flush=True)


def reexecute(output, identity, destination, raw):
    meta = verify_artifacts(output)
    require(not destination.exists() and not raw.exists(), "Re-execution destinations must be fresh")
    require(raw.is_relative_to(ROOT / ".cache"), "Use ignored .cache for raw checkpoints")
    for name, digest in meta["source"]["source_sha256"].items():
        require(sha256(ROOT / name) == digest, f"Recorded source differs: {name}")
    require(simulator_fingerprint() == meta["source"]["simulator_provenance"], "Simulator runtime differs")
    require(identity in read_json(output / "archive.json")["retained_ids"], "Identify a retained candidate")
    record = read_json(output / "candidates" / f"{identity:06d}" / "candidate.json")
    destination.mkdir(parents=True)
    evaluator = TemporalEvaluator(read_json(output / "search_settings.json"), destination, renderer=OCCUPANCY)
    require(evaluator.model_identity == meta["model"], "Recorded model differs")
    new, score = execute_candidate(evaluator, record["config"], destination, raw, identity, record["parent_id"], record["optimizer_vector"], 0)
    source = output / "candidates" / f"{identity:06d}"
    target = destination / "candidates" / f"{identity:06d}"
    saved_z, new_z = np.load(source / "embeddings.npy"), np.load(target / "embeddings.npy")
    result = {"operation": "fresh simulation re-execution from saved effective config and seed; not saved-frame export",
        "candidate_id": identity, "source": str(output), "physics_contract": PHYSICS,
        "initial_controller_parameters_equal": read_json(source / "initial_controller.json")["parameters_sha256"] == read_json(target / "initial_controller.json")["parameters_sha256"],
        "final_preview_bytes_equal": sha256(source / "preview.png") == sha256(target / "preview.png"),
        "maximum_embedding_absolute_difference": float(np.max(np.abs(saved_z - new_z))),
        "bitwise_embeddings_equal": bool(np.array_equal(saved_z, new_z)), "simulation_executions": 1,
        "interpretation": "CPU atomic scheduling can change trajectories despite identical config/seed; no equivalence assumed"}
    save_json(destination / "verification.json", result)
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    run = commands.add_parser("search")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--search-config", type=Path, required=True)
    run.add_argument("--output-dir", type=Path, required=True)
    run.add_argument("--raw-dir", type=Path, required=True)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--eval-seed", type=int, default=303)
    run.add_argument("--seed-role", required=True, choices=("development_smoke",))
    run.add_argument("--renderer", choices=(OCCUPANCY,), default=OCCUPANCY)
    run.add_argument("--pop-size", type=int, default=4)
    run.add_argument("--n-child", type=int, default=2)
    run.add_argument("--n-iters", type=int, default=1)
    run.add_argument("--k-nbrs", type=int, default=2)
    run.add_argument("--sigma", type=float, default=.1)
    for name in ("verify", "export", "reexecute"):
        command = commands.add_parser(name)
        command.add_argument("--run-dir", type=Path, required=True)
        if name != "verify":
            command.add_argument("--output-dir", type=Path, required=True)
        if name == "reexecute":
            command.add_argument("--candidate-id", type=int, required=True)
            command.add_argument("--raw-dir", type=Path, required=True)
    protocol = commands.add_parser("protocol", help="Validate or run the shared original-backend three-mode protocol")
    protocol.add_argument("--protocol", type=Path, required=True)
    protocol.add_argument("--action", choices=("validate", "smoke", "run"), default="validate")
    protocol.add_argument("--output-dir", type=Path)
    protocol.add_argument("--raw-dir", type=Path)
    protocol.add_argument("--resume", action="store_true", help="Resume completed executions of an identified replicated study; never retry failed attempts")
    args = parser.parse_args()
    if args.operation == "protocol":
        from scripts.coralai_protocol import run_protocol
        run_protocol(args)
    elif args.operation == "search":
        search(args)
    elif args.operation == "verify":
        verify_artifacts(args.run_dir.resolve())
        print(json.dumps(verify_retention(args.run_dir.resolve())))
    elif args.operation == "export":
        print(json.dumps(export_saved(args.run_dir.resolve(), args.output_dir.resolve())))
    else:
        reexecute(args.run_dir.resolve(), args.candidate_id, args.output_dir.resolve(), args.raw_dir.resolve())


if __name__ == "__main__":
    main()
