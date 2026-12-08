"""Frozen replicate-aware three-mode study, with identified execution reuse."""
import copy
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
from PIL import Image, ImageDraw

from scripts import coralai_protocol as shared
from scripts.coralai_search import ROOT, read_json, save_json as write_json, sha256
from scripts.coralai_temporal import TemporalEvaluator, require, temporal_score
from scripts.coralai_temporal_multiseed import with_seed
from scripts.coralai_illuminate import PHYSICS, execute_candidate, reconstruct, seal
from scripts.coralai_rendering import OCCUPANCY, renderer_metadata
from scripts.temporal_robustness import aggregate_losses, TIE
from scripts.analyze_food_movement import initial_equality
from coralai.provenance import effective_configuration

ID = "original_coralai_three_mode_replicated_v2"
REPLICATES = [0, 1]
BUDGET = {"scalar_population": 5, "scalar_generations": 3, "proposals_per_mode": 15,
          "illumination_initial": 5, "illumination_children": 5, "illumination_updates": 2,
          "archive_capacity": 5, "k_nbrs": 2, "identified_reexecutions": 0, "maximum_simulator_executions": 336}
DESCRIPTOR = "L2 normalize the equal seed mean of within-seed execution-replicate means of final-frame normalized CLIP embeddings; no temporal pooling"


def save_json(path, value):
    """Replace progress records atomically, keeping completed work on interruption."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    write_json(temporary, value)
    temporary.replace(path)


def require_committed_source(source):
    names = list(source["source_sha256"])
    subprocess.run(["git", "ls-files", "--error-unmatch", "--", *names], cwd=ROOT, stdout=subprocess.DEVNULL, check=True)
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *names], cwd=ROOT, check=True)


def validate(p):
    legacy = read_json(ROOT / "configs/shared_three_mode/protocol.json")
    require(p["schema_version"] == 2 and p["protocol_id"] == ID, "Unknown replicated protocol")
    for key in ("simulator", "physics_contract", "renderer", "model", "base_config", "capture", "initial_state_policy",
                "parameter_space", "confirmation_seed_audit", "supervised_target", "references", "selection"):
        require(p[key] == legacy[key], f"Fixed shared setting changed: {key}")
    require(p["seeds"] == dict(legacy["seeds"], optimizer=[0]), "Fixed study seeds differ")
    require(p["execution_replicates"] == REPLICATES and p["budgets"] == {"study": BUDGET}, "Authorized replicate budget differs")
    for mode in shared.MODES:
        expected = dict(legacy["modes"][mode])
        if mode == "illumination":
            expected["descriptor"] = DESCRIPTOR
        require(p["modes"][mode] == expected, f"Changed objective: {mode}")
    # Apply the original fixed-world, prompt, seed-audit and capture validation too.
    shared.validate_protocol(legacy)
    require(p["measurements"]["primary"] == legacy["measurements"]["primary"]
            and p["measurements"]["secondary"] == legacy["measurements"]["secondary"]
            and p["measurements"]["primary_completed_updates"] == legacy["measurements"]["primary_completed_updates"]
            and p["measurements"]["late_turnover_intervals"] == legacy["measurements"]["late_turnover_intervals"], "Changed measurements")
    return {"candidate_proposals": 45, "candidate_execution_upper_bound": 270,
        "training_reference_execution_upper_bound": 12, "training_execution_upper_bound": 282,
        "scalar_confirmation_execution_upper_bound": 12, "archive_confirmation_execution_upper_bound": 30,
        "confirmation_reference_execution_upper_bound": 12, "confirmation_execution_upper_bound": 54,
        "maximum_simulator_executions": 336, "simulation_seeds": p["seeds"]["training"],
        "confirmation_seeds": p["seeds"]["confirmation"], "execution_replicates": REPLICATES, "optimizer_seeds": [0]}


def aggregate_execution_losses(values):
    values = np.asarray(values, dtype=np.float64)
    require(values.shape == (3, 2) and np.isfinite(values).all(), "Need three seeds with two execution losses each")
    return {**aggregate_losses(values.mean(axis=1), 1.), "execution_losses_by_seed": values.tolist(),
        "within_seed_second_minus_first": (values[:, 1] - values[:, 0]).tolist(),
        "interpretation": "Mean plus sample standard deviation of three seed means is a robustness heuristic, not a confidence interval"}


def aggregate_execution_descriptors(values):
    values = np.asarray(values, dtype=np.float32)
    require(values.ndim == 3 and values.shape[:2] == (3, 2) and np.isfinite(values).all()
        and np.allclose(np.linalg.norm(values, axis=-1), 1, atol=1e-4), "Need normalized final embeddings for three seeds and two replicates")
    seed_means = values.mean(axis=1)
    mean = seed_means.mean(axis=0)
    norm = np.linalg.norm(mean)
    require(norm > 1e-8, "Final embeddings cancel")
    return {"descriptor": (mean / norm).tolist(), "execution_descriptors_by_seed": values.tolist(),
        "seed_mean_descriptors": seed_means.tolist(),
        "within_seed_l2_distance": np.linalg.norm(values[:, 1] - values[:, 0], axis=1).tolist(),
        "execution_l2_distance_from_mean": np.linalg.norm(values - mean, axis=-1).tolist()}


def cache_key(config, seed, replicate, contract):
    require(type(replicate) is int and replicate in REPLICATES, "Unknown execution replicate ID")
    return shared.canonical_hash({"config": effective_configuration(with_seed(config, seed)),
        "simulation_seed": seed, "execution_replicate_id": replicate, "contract": contract})


class ReplicatedEvaluations:
    def __init__(self, p, output, raw, source, plan, *, resume=False):
        self.p, self.output, self.raw, self.source, self.plan = p, output, raw, source, plan
        self.evaluator = TemporalEvaluator(shared.temporal_settings(p), output, renderer=OCCUPANCY)
        require(all(self.evaluator.model_identity.get(k) == v for k, v in p["model"].items()), "Pinned model differs")
        require(inspect.signature(self.evaluator.scorer.model.clip_model.get_image_features).parameters["train"].default is False,
                "CLIP must use evaluation mode")
        self.text = self.evaluator.scorer.text_embeddings([p["supervised_target"]["text"]])
        self.contract = {"protocol_sha256": shared.canonical_hash(p), "physics_contract": PHYSICS,
            "renderer": renderer_metadata(OCCUPANCY, (48, 48)), "model": copy.deepcopy(self.evaluator.model_identity),
            "source": source, "scoring_runtime": {"device": str(self.evaluator.scorer.device),
                "parameter_dtypes": self.evaluator.scorer.parameter_dtypes, "train": False,
                "environment": {k: os.environ.get(k) for k in ("JAX_PLATFORMS", "XLA_PYTHON_CLIENT_PREALLOCATE", "OMP_NUM_THREADS")}}}
        self.cache, self.evaluations, self.requests, self.execution_attempts = {}, [], [], []
        self.phase, self.allowed_confirmation = "training", {}
        if resume:
            require(read_json(output / "evaluation_contract.json") == self.contract, "Resume contract differs")
            ledger = read_json(output / "accounting.json")
            self.requests, self.execution_attempts = ledger["requests"], ledger["execution_attempts"]
            require(all(a["status"] == "completed" for a in self.execution_attempts),
                    "Incomplete or failed attempt preserved; stop for review, no automatic retry")
            for attempt in self.execution_attempts:
                directory = output / "evaluations/candidates" / f"{attempt['execution_id']:06d}"
                verify_completion(directory)
                result = read_json(directory / "shared_scores.json")
                self.evaluations.append(result)
                self.cache[result["cache_key"]] = result
        else:
            np.save(output / "target_embedding.npy", np.asarray(self.text))
            save_json(output / "evaluation_contract.json", self.contract)
        self.ledger()

    @property
    def attempts(self):
        return len(self.execution_attempts)

    def ledger(self):
        by_phase = {phase: sum(a["phase"] == phase for a in self.execution_attempts) for phase in ("training", "confirmation")}
        save_json(self.output / "accounting.json", {"simulator_executions": self.attempts,
            "completed_evaluations": len(self.evaluations), "remaining_execution_budget": 336 - self.attempts,
            "phase_attempts": by_phase, "evaluation_requests": len(self.requests),
            "cache_hits": sum(r["cache_hit"] for r in self.requests), "requests": self.requests,
            "execution_attempts": self.execution_attempts,
            "distinct_effective_configurations": len({shared.canonical_hash(with_seed(e["config"], 303)) for e in self.evaluations}),
            "cache_scope": "Identified study and completed-execution resume only; no historical imports or retries"})

    def begin_confirmation(self):
        gate = read_json(self.output / "confirmation_gate.json")
        require(sha256(self.output / "selections.json") == gate["selection_sha256"], "Frozen selections changed")
        for name, digest in gate["training_record_sha256"].items():
            require(sha256(self.output / name) == digest, "Frozen training record changed")
        self.allowed_confirmation = gate["allowed_configurations"]
        self.phase = "confirmation"

    def evaluate(self, config, seed, replicate, logical_id):
        import jax
        import jax.numpy as jnp
        from asal_metrics import calc_supervised_target_score
        require(seed in self.p["seeds"][self.phase], "Seed outside current phase")
        if self.phase == "confirmation":
            require(logical_id in self.allowed_confirmation and effective_configuration(with_seed(config, 303)) ==
                    self.allowed_confirmation[logical_id], "Configuration was not frozen for confirmation")
        require(shared.canonical_hash(self.p) == self.contract["protocol_sha256"] and
                self.evaluator.model_identity == self.contract["model"] and self.evaluator.renderer == OCCUPANCY,
                "Evaluation contract changed")
        shared.require_sources(self.source)
        config = effective_configuration(with_seed(config, seed))
        key = cache_key(config, seed, replicate, self.contract)
        cached = self.cache.get(key)
        request = {"phase": self.phase, "logical_id": logical_id, "simulation_seed": seed,
            "execution_replicate_id": replicate, "cache_key": key, "cache_hit": cached is not None}
        if cached is not None:
            request["execution_id"] = cached["execution_id"]
            self.requests.append(request)
            self.ledger()
            return cached
        require(self.attempts < 336, "Total execution budget exhausted")
        phase_limit = 282 if self.phase == "training" else 54
        require(sum(a["phase"] == self.phase for a in self.execution_attempts) < phase_limit, "Phase execution budget exhausted")
        identity = self.attempts
        request["execution_id"] = identity
        attempt = dict(request, status="started", execution_id=identity)
        self.requests.append(request)
        self.execution_attempts.append(attempt)
        self.ledger()  # Persist the attempt before launching a subprocess.
        try:
            started = time.perf_counter()
            _, score = execute_candidate(self.evaluator, config, self.output / "evaluations", self.raw / "evaluations",
                                            identity, None, [], 0)
            directory = self.output / "evaluations/candidates" / f"{identity:06d}"
            z = np.load(directory / "embeddings.npy")
            with jax.default_matmul_precision("highest"):
                text_loss = float(jax.device_get(calc_supervised_target_score(jnp.asarray(z), self.text)))
            require(np.isfinite(text_loss), "Nonfinite supervised loss")
            meta = read_json(directory / "run_meta.json")
            require("runtime_settings" in meta, "Missing observed simulator runtime")
            result = {"execution_id": identity, "evaluation_id": identity, "execution_replicate_id": replicate,
                "simulation_seed": seed, "phase": self.phase, "config": config, "cache_key": key,
                "contract_sha256": shared.canonical_hash(self.contract), "physics_contract": PHYSICS,
                "source_identity": shared.canonical_hash(self.source), "runtime_settings": meta["runtime_settings"],
                "renderer": OCCUPANCY, "model_identity": self.evaluator.model_identity,
                "supervised_loss": text_loss, "temporal_loss": score["loss_oe"], "descriptor": z[-1].tolist(),
                "measurements": shared.ecosystem_measurements(score["run"], score["measurements"]),
                "artifacts": directory.relative_to(self.output).as_posix(), "raw_run": score["run"],
                "simulation_seconds": score["simulation_seconds"], "scoring_seconds": score["scoring_seconds"],
                "total_seconds": time.perf_counter() - started}
            save_json(directory / "shared_scores.json", result)
            save_json(directory / "completion_manifest.json", {f.relative_to(directory).as_posix(): sha256(f)
                for f in sorted(directory.rglob("*")) if f.is_file() and f.name != "completion_manifest.json"})
            self.evaluations.append(result)
            self.cache[key] = result
            attempt["status"] = "completed"
            self.ledger()
            return result
        except BaseException as exc:
            attempt.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            self.ledger()
            raise

    def candidate(self, config, logical_id, identity, parent_id=None, vector=None, rejected=0):
        if self.phase == "confirmation":
            require(logical_id in self.allowed_confirmation and effective_configuration(with_seed(config, 303)) ==
                    self.allowed_confirmation[logical_id], "Configuration was not frozen for confirmation")
        path = self.output / "candidates" / f"{logical_id}.json"
        if path.exists():
            record = read_json(path)
            require(record["config"] == effective_configuration(config) and record["candidate_id"] == identity
                    and record["contract_sha256"] == shared.canonical_hash(self.contract), "Completed candidate identity changed")
            return record
        seeds = self.p["seeds"][self.phase]
        scores = []
        for seed in seeds:
            scores.append([self.evaluate(config, seed, replicate, logical_id) for replicate in REPLICATES])
            if logical_id == "reference_handmade" and seed == 303:
                self.integrity_checkpoint(scores[0])
        descriptors = aggregate_execution_descriptors([[e["descriptor"] for e in row] for row in scores])
        result = {"candidate_id": identity, "logical_id": logical_id, "parent_id": parent_id, "phase": self.phase,
            "optimizer_vector": vector, "rejected_duplicate_proposals": rejected, "config": effective_configuration(config),
            "simulation_seeds": seeds, "execution_replicate_ids": REPLICATES,
            "execution_ids_by_seed": [[e["execution_id"] for e in row] for row in scores],
            "effective_settings_by_seed_and_replicate": [[e["config"] for e in row] for row in scores],
            "physics_contract": PHYSICS, "renderer": OCCUPANCY, "contract_sha256": shared.canonical_hash(self.contract),
            **descriptors, "objectives": {mode: aggregate_execution_losses([[e["supervised_loss" if mode == "supervised" else "temporal_loss"]
                for e in row] for row in scores]) for mode in shared.MODES[:2]},
            "common_measurements_by_seed_and_replicate": [[e["measurements"] for e in row] for row in scores],
            "common_measurements_per_seed": [{metric: float(np.mean([e["measurements"][metric] for e in row]))
                for metric in shared.METRICS} for row in scores]}
        path.parent.mkdir(exist_ok=True)
        save_json(path, result)
        return result

    def integrity_checkpoint(self, entries):
        require([e["execution_id"] for e in entries] == [0, 1] and
                [e["execution_replicate_id"] for e in entries] == REPLICATES, "First two executions must be handmade replicates")
        checks = initial_equality({str(e["execution_id"]): Path(e["raw_run"]) for e in entries})
        for entry in entries:
            folder = self.output / entry["artifacts"]
            verify_completion(folder)
            verify_raw(folder)
            require(entry["simulation_seed"] == 303 and entry["config"] == with_seed(self.p["references"]["handmade"], 303), "Wrong integrity configuration")
            measurements = read_json(folder / "scores.json")["measurements"]
            require([r["completed_update"] for r in measurements] == list(range(0, 201, 20)), "Incomplete captures")
            for update in range(0, 201, 20):
                require((folder / "scoring_images" / f"update_{update:07d}.png").is_file(), "Missing scoring capture")
                require((Path(entry["raw_run"]) / "frame_states" / f"update_{update:07d}.pt").is_file(), "Missing state capture")
            require(read_json(folder / "run_meta.json")["simulator_provenance"] == self.source["simulator_provenance"], "Initial simulator identity differs")
        save_json(self.output / "initial_integrity.json", {"passed": True, "execution_ids": [0, 1],
            "matching_initial_conditions": checks, "complete_records_captures_provenance_verified": True,
            "numerical_repeat_equality_required": False})
        print("Initial integrity checkpoint passed: handmade seed 303, execution replicates 0 and 1", flush=True)


def verify_completion(folder):
    manifest = read_json(folder / "completion_manifest.json")
    for name, digest in manifest.items():
        require(sha256(folder / name) == digest, f"Completed execution artifact changed: {folder / name}")


def verify_raw(folder):
    manifest = read_json(folder / "raw_manifest.json")
    run = Path(manifest["run"])
    for name, digest in manifest["sha256"].items():
        require(sha256(run / name) == digest, f"Raw execution artifact changed: {run / name}")


def freeze_confirmation(service, selections, selected, references):
    path = service.output / "confirmation_gate.json"
    configs = {f"confirm_{r['logical_id']}": effective_configuration(with_seed(r["config"], 303))
               for r in list(references.values()) + [r for group in selected.values() for r in group]}
    frozen = {f.relative_to(service.output).as_posix(): sha256(f) for f in sorted((service.output / "candidates").glob("*.json"))
              if read_json(f)["phase"] == "training"}
    gate = {"selection_sha256": sha256(service.output / "selections.json"), "training_record_sha256": frozen,
        "allowed_configurations": configs, "training_execution_attempts": sum(a["phase"] == "training" for a in service.execution_attempts),
        "policy": "All selections frozen before any confirmation execution; confirm every retained entry without ranking by confirmation"}
    if path.exists():
        require(read_json(path) == gate, "Existing confirmation freeze differs")
    else:
        require(not any(a["phase"] == "confirmation" for a in service.execution_attempts), "Confirmation already began without frozen selections")
        save_json(path, gate)
    service.begin_confirmation()


def paired_record(record, references):
    return {"logical_id": record["logical_id"], "candidate_id": record["candidate_id"],
        "simulation_seeds": record["simulation_seeds"], "objectives": record["objectives"],
        "common_measurements_per_seed": record["common_measurements_per_seed"],
        "paired_vs_references": {label: {
            "measurements": {metric: [record["common_measurements_per_seed"][i][metric] -
                ref["common_measurements_per_seed"][i][metric] for i in range(3)] for metric in shared.METRICS},
            "losses": {mode: [record["objectives"][mode]["per_seed_loss"][i] -
                ref["objectives"][mode]["per_seed_loss"][i] for i in range(3)] for mode in shared.MODES[:2]}}
            for label, ref in references.items()}}


def export_records(output, records, evaluations):
    folder = output / "export"
    folder.mkdir(exist_ok=True)
    entries = []
    for record in records:
        for seed, ids in zip(record["simulation_seeds"], record["execution_ids_by_seed"]):
            for replicate, identity in enumerate(ids):
                source = output / evaluations[identity]["artifacts"] / "preview.png"
                destination = folder / f"{record['logical_id']}_s{seed}_r{replicate}.png"
                shutil.copyfile(source, destination)
                entries.append({"logical_id": record["logical_id"], "execution_id": identity, "simulation_seed": seed,
                    "execution_replicate_id": replicate, "path": destination.relative_to(output).as_posix(),
                    "source": source.relative_to(output).as_posix(), "sha256": sha256(destination)})
    # The first confirmation seed/replicate is a fixed display rule, never a selection.
    shown = [e for e in entries if e["simulation_seed"] == 610001 and e["execution_replicate_id"] == 0]
    gallery = Image.new("RGB", (224 * len(shown), 266), "#202020")
    draw = ImageDraw.Draw(gallery)
    for i, entry in enumerate(shown):
        with Image.open(output / entry["path"]) as image:
            gallery.paste(image, (224 * i, 42))
        draw.text((224 * i + 3, 3), f"{entry['logical_id']}\nseed 610001, replicate 0", fill="white")
    gallery.save(folder / "confirmation_gallery.png")
    save_json(folder / "export.json", {"operation": "Identified saved-frame export; no inference or simulation", "entries": entries})


def verify_study(output, *, raw=True, live_sources=False):
    """Independent reconstruction from individual saved executions and pool traces."""
    output = Path(output)
    for name, digest in read_json(output / "manifest.json").items():
        require(sha256(output / name) == digest, f"Changed study artifact: {name}")
    p = read_json(output / "protocol.json")
    plan = validate(p)
    contract = read_json(output / "evaluation_contract.json")
    require(shared.canonical_hash(p) == contract["protocol_sha256"], "Protocol hash differs")
    if live_sources:
        shared.require_sources(contract["source"])
    accounting = read_json(output / "accounting.json")
    attempts = accounting["execution_attempts"]
    require(len(attempts) <= 336 and all(a["status"] == "completed" for a in attempts), "Failed/incomplete or over-budget execution")
    require(accounting["simulator_executions"] == accounting["completed_evaluations"] == len(attempts), "Execution accounting differs")
    require(accounting["cache_hits"] == sum(r["cache_hit"] for r in accounting["requests"]), "Cache accounting differs")
    require(accounting["evaluation_requests"] == len(attempts) + accounting["cache_hits"], "Request accounting differs")
    executions = {}
    for identity, attempt in enumerate(attempts):
        require(identity == attempt["execution_id"], "Execution identities are not contiguous")
        folder = output / "evaluations/candidates" / f"{identity:06d}"
        verify_completion(folder)
        if raw:
            verify_raw(folder)
        e = read_json(folder / "shared_scores.json")
        require(e["contract_sha256"] == shared.canonical_hash(contract), "Execution contract differs")
        require(e["cache_key"] == cache_key(e["config"], e["simulation_seed"], e["execution_replicate_id"], contract), "Execution cache key differs")
        require(e["simulation_seed"] in p["seeds"][e["phase"]], "Seed phase leakage")
        z = np.load(folder / "embeddings.npy")
        require(e["descriptor"] == z[-1].tolist(), "Execution descriptor differs")
        require(e["temporal_loss"] == temporal_score(z)["loss_oe"], "Execution temporal objective differs")
        target = np.load(output / "target_embedding.npy")
        # Same algebra as the ASAL text objective, independent NumPy implementation.
        require(abs(e["supervised_loss"] + float((z @ target.T).mean())) < 1e-6, "Execution text objective differs")
        executions[identity] = e
    require(len({e["cache_key"] for e in executions.values()}) == len(executions), "Duplicate recorded execution identity")
    for request in accounting["requests"]:
        e = executions[request["execution_id"]]
        require(all(request[k] == e[k] for k in ("cache_key", "simulation_seed", "execution_replicate_id", "phase")), "Cache hit substituted another replicate/seed")
    candidates = {}
    for path in sorted((output / "candidates").glob("*.json")):
        r = read_json(path)
        group = [[executions[i] for i in row] for row in r["execution_ids_by_seed"]]
        require(len(group) == 3 and all(len(row) == 2 for row in group), "Candidate execution count differs")
        for seed, row in zip(r["simulation_seeds"], group):
            require([e["simulation_seed"] for e in row] == [seed, seed] and
                [e["execution_replicate_id"] for e in row] == REPLICATES and row[0]["execution_id"] != row[1]["execution_id"], "Replicate separation differs")
            require(all(e["config"] == with_seed(r["config"], seed) for e in row), "Executed configuration differs")
        for mode in shared.MODES[:2]:
            loss = np.array([[e["supervised_loss" if mode == "supervised" else "temporal_loss"] for e in row] for row in group], dtype=np.float64)
            means = np.sum(loss, axis=1) / 2
            saved = r["objectives"][mode]
            require(np.array_equal(means, saved["per_seed_loss"]) and saved["n_seeds"] == 3 and
                saved["selection_loss"] == float(means.mean() + means.std(ddof=1)), "Scalar replicate aggregation differs")
        z = np.asarray([[e["descriptor"] for e in row] for row in group], np.float32)
        mean = (z[:, 0] + z[:, 1]) / 2
        mean = (mean[0] + mean[1] + mean[2]) / 3
        expected = mean / np.linalg.norm(mean)
        require(np.array_equal(np.asarray(r["descriptor"], np.float32), expected), "Replicate descriptor differs")
        candidates[r["logical_id"]] = r
    selections = read_json(output / "selections.json")
    proposals = []
    for name, row in selections.items():
        mode = name.rsplit("_o", 1)[0]
        records = [candidates[n] for n in row["candidate_logical_ids"]]
        require(len(records) == 15, "Mode proposal count differs")
        proposals.extend(records)
        if mode != "illumination":
            best = candidates["reference_handmade"]
            for r in records:
                if r["objectives"][mode]["selection_loss"] < best["objectives"][mode]["selection_loss"] - TIE:
                    best = r
            require(row["retained_logical_ids"] == [best["logical_id"]], "Independent scalar selection differs")
        else:
            by_id = {r["candidate_id"]: r for r in records}
            previous = row["candidate_ids"][:5]
            require(len(row["selection_trace"]) == 2, "Archive trace incomplete")
            for trace in row["selection_trace"]:
                require(trace["pool_ids"][:5] == previous and len(trace["pool_ids"]) == 10, "Archive pool differs")
                pool = [by_id[i] for i in trace["pool_ids"]]
                expected = reconstruct(trace["pool_ids"], [r["descriptor"] for r in pool], 5, 2)
                require(expected == (trace["retained_ids"], trace["kept_rows"], trace["removed_rows"]), "Independent archive retention differs")
                require(all(r["parent_id"] in previous for r in pool[5:]), "Archive child parent not retained")
                previous = trace["retained_ids"]
            require(row["retained_ids"] == previous, "Final archive differs")
    require(len(proposals) == 45, "Total proposal count differs")
    gate = read_json(output / "confirmation_gate.json")
    require(gate["selection_sha256"] == sha256(output / "selections.json"), "Selection freeze differs")
    for name, digest in gate["training_record_sha256"].items():
        require(sha256(output / name) == digest, "Training freeze differs")
    expected_confirm = {f"confirm_{name}" for row in selections.values() for name in row["retained_logical_ids"]}
    expected_confirm |= {"confirm_reference_baseline", "confirm_reference_handmade"}
    require(set(gate["allowed_configurations"]) == expected_confirm, "Confirmation coverage differs")
    require({n for n, r in candidates.items() if r["phase"] == "confirmation"} == expected_confirm, "Missing retained-entry confirmation")
    require(all(a["phase"] == "training" for a in attempts[:gate["training_execution_attempts"]]) and
            all(a["phase"] == "confirmation" for a in attempts[gate["training_execution_attempts"]:]), "Confirmation began before freeze")
    for entry in read_json(output / "export/export.json")["entries"]:
        require(sha256(output / entry["path"]) == sha256(output / entry["source"]) == entry["sha256"], "Export differs from identified saved image")
    return {"verified": True, "proposals": len(proposals), "executions": len(attempts), "cache_hits": accounting["cache_hits"],
        "scalar_selections_reconstructed": True, "archive_retention_reconstructed": True,
        "raw_hashes_verified": raw, "live_sources_verified": live_sources, "maximum_simulator_executions": plan["maximum_simulator_executions"]}


def run_study(args):
    path = Path(args.protocol).resolve()
    p = read_json(path)
    plan = validate(p)
    if args.action == "validate":
        print(json.dumps({"protocol_sha256": shared.canonical_hash(p), **plan}), flush=True)
        return plan
    require(args.action == "run", "Replicated study does not launch development smoke")
    require(args.output_dir is not None and args.raw_dir is not None, "Fresh result and raw directories required")
    output, raw = Path(args.output_dir).resolve(), Path(args.raw_dir).resolve()
    require(path.is_relative_to(ROOT) and raw.is_relative_to(ROOT / ".cache") and not output.is_relative_to(raw)
            and not raw.is_relative_to(output), "Use separate result and ignored raw storage")
    resume = getattr(args, "resume", False)
    if resume:
        require(read_json(output / "protocol.json") == p and read_json(output / "plan.json") == plan, "Resume protocol/plan differs")
        source = read_json(output / "evaluation_contract.json")["source"]
        shared.require_sources(source)
    else:
        require(not output.exists() and not raw.exists(), "Study directories must be fresh")
        output.mkdir(parents=True)
        raw.mkdir(parents=True)
        source = shared.capture_sources(output, path)
        for name in ("scripts/coralai_replicated.py", "configs/shared_three_mode/protocol.json"):
            source["source_sha256"][name] = sha256(ROOT / name)
            target = output / "source" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, target)
        save_json(output / "protocol.json", p)
        save_json(output / "plan.json", plan)
    require_committed_source(source)
    started = time.perf_counter()
    service = ReplicatedEvaluations(p, output, raw, source, plan, resume=resume)
    try:
        references = {name: service.candidate(p["references"][name], f"reference_{name}", f"reference_{name}")
                      for name in ("handmade", "baseline")}
        selections, selected, candidates = {}, {}, []
        for mode in shared.MODES:
            if mode == "illumination":
                proposed, retained, traces = shared.illumination_search(service, 0, BUDGET, len(candidates))
            else:
                proposed, retained, traces = shared.scalar_search(service, mode, 0, BUDGET, len(candidates), references["handmade"])
            candidates.extend(proposed)
            name = f"{mode}_o0"
            selected[name] = retained
            selections[name] = {"proposal_count": len(proposed), "candidate_ids": [r["candidate_id"] for r in proposed],
                "candidate_logical_ids": [r["logical_id"] for r in proposed],
                "retained_ids": [r["candidate_id"] for r in retained], "retained_logical_ids": [r["logical_id"] for r in retained],
                "selection_trace": traces}
        save_json(output / "selections.json", selections)
        training_comparison = shared.common_comparison(selected, references, [0], p["seeds"]["training"])
        training_comparison["scope"] = "Training measurements; replicates averaged within seeds, equal weighting of all retained archive entries"
        save_json(output / "training_comparison.json", training_comparison)
        freeze_confirmation(service, selections, selected, references)
        confirmation_refs = {label: service.candidate(r["config"], f"confirm_{r['logical_id']}", r["candidate_id"])
                             for label, r in references.items()}
        confirmation = {name: [service.candidate(r["config"], f"confirm_{r['logical_id']}", r["candidate_id"]) for r in records]
                        for name, records in selected.items()}
        compare = shared.common_comparison(confirmation, confirmation_refs, [0], p["seeds"]["confirmation"])
        compare["scope"] = "Replicates averaged within seeds; three paired seed comparisons; archive entry mean includes all retained entries; no confirmation selection"
        save_json(output / "confirmation.json", {"simulation_seeds": p["seeds"]["confirmation"],
            "entries": {name: [paired_record(r, confirmation_refs) for r in records] for name, records in confirmation.items()},
            "references": {label: paired_record(r, {}) for label, r in confirmation_refs.items()}, "comparison": compare})
        checks = {}
        for seed in p["seeds"]["training"] + p["seeds"]["confirmation"]:
            entries = [e for e in service.evaluations if e["simulation_seed"] == seed]
            checks[str(seed)] = initial_equality({str(e["execution_id"]): Path(e["raw_run"]) for e in entries})
        save_json(output / "initial_state_checks.json", checks)
        gallery_records = list(references.values()) + [r for records in selected.values() for r in records]
        gallery_records += list(confirmation_refs.values()) + [r for records in confirmation.values() for r in records]
        export_records(output, gallery_records, {e["execution_id"]: e for e in service.evaluations})
        shared.require_sources(source)
        service.ledger()
        save_json(output / "meta.json", {"protocol_id": ID, "protocol_sha256": shared.canonical_hash(p), "profile": "study",
            "source": source, "plan": plan, "raw_directory": str(raw),
            "raw_directory_relative": raw.relative_to(ROOT).as_posix(), "proposals": len(candidates),
            "distinct_proposed_configurations": len({shared.canonical_hash(r["config"]) for r in candidates}),
            "proposals_by_mode": {name: row["proposal_count"] for name, row in selections.items()},
            "simulator_executions": service.attempts, "cache_hits": sum(r["cache_hit"] for r in service.requests),
            "wall_seconds_this_invocation": time.perf_counter() - started,
            "measurement_gaps": ["continuous entropy", "sampled-controller persistence", "lineage survival", "increasing complexity"],
            "interpretation": "Bounded three-mode study; expected numerical execution variability retained; image scores do not establish behavioral diversity"})
        seal(output)
        verification = verify_study(output, raw=True, live_sources=True)
        save_json(output / "verification.json", verification)
        seal(output)
        print(json.dumps({"output": str(output), **verification}), flush=True)
        return verification
    except BaseException as exc:
        service.ledger()
        save_json(output / "failure.json", {"error": f"{type(exc).__name__}: {exc}", "phase": service.phase,
            "attempts": service.attempts, "remaining_budget": 336 - service.attempts, "automatic_retry": False})
        raise
