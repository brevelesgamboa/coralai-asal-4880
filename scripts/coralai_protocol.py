"""Shared protocol orchestration using the existing original Coralai evaluator."""
import copy
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
from PIL import Image, ImageDraw

from scripts.coralai_search import (ROOT, MOVEMENT_SPACE, decode_configuration,
    parameter_center, read_json, save_json, sha256, validate_setup as validate_supervised)
from scripts.coralai_temporal import TemporalEvaluator, require, compare_budgets, validate_setup
from scripts.coralai_temporal_multiseed import occupancy_frames, with_seed
from scripts.coralai_illuminate import (PHYSICS, BOUNDS, execute_candidate,
    propose, reconstruct, retain, seal, source_record)
from scripts.coralai_rendering import OCCUPANCY, renderer_metadata
from scripts.clip_scoring import CLIP_MODEL, CLIP_REVISION
from scripts.temporal_robustness import aggregate_losses, change_summary, validate_seed_plan, TIE
from coralai.provenance import effective_configuration

MODES = ("supervised", "temporal_novelty", "illumination")
METRICS = ("late_occupied_fraction", "final_occupied_fraction", "late_occupancy_turnover",
           "final_genome_shannon_bits", "final_occupied_genome_ids")
EXTRA_SOURCES = ("scripts/coralai_protocol.py", "scripts/coralai_temporal_multiseed.py",
    "scripts/temporal_robustness.py", "scripts/score_entropy.py", "scripts/compare_trail_reference.py",
    "scripts/demo_controller_lookup_fix.py", "configs/dynamic_energy_demo/dynamic.json",
    "configs/asal_novelty_pilot/search.json", "configs/coralai_supervised.search.json")


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def temporal_settings(protocol):
    # Preserve the existing temporal schema and validation interface.
    settings = read_json(ROOT / "configs/asal_novelty_pilot/search.json")
    settings.update(model=protocol["model"]["model"], revision=protocol["model"]["revision"],
                    sampled_updates=protocol["capture"]["scored_updates"],
                    parameters=protocol["parameter_space"]["bounds"], simulation_seed=303)
    return settings


def supervised_settings(protocol):
    return dict(protocol["model"], prompt=protocol["supervised_target"]["text"],
        parameter_space=protocol["parameter_space"]["identity"], parameters=protocol["parameter_space"]["bounds"],
        search_seeds=protocol["seeds"]["training"], comparison_seeds=protocol["seeds"]["confirmation"],
        spread_penalty=protocol["modes"]["supervised"]["spread_penalty"], scoring_renderer=protocol["renderer"])


def validate_protocol(protocol):
    p = protocol
    require(p["schema_version"] == 1 and p["protocol_id"] == "original_coralai_three_mode_v1", "Unknown protocol identity")
    require(p["simulator"] == "original_torch_taichi_coralai" and p["physics_contract"] == PHYSICS, "Original corrected physics required")
    require(p["renderer"] == OCCUPANCY and p["model"] == {"model": CLIP_MODEL, "revision": CLIP_REVISION,
        "weights_sha256": "2a2994d89bebd77abba5a554789dd9152a7e25467b79d88f6bd237d2dec5051c"}, "Shared renderer/pinned CLIP required")
    require(p["parameter_space"]["identity"] == MOVEMENT_SPACE and p["parameter_space"]["bounds"] == BOUNDS
            and list(p["parameter_space"]["bounds"]) == list(BOUNDS), "Exact temporal movement space/order required")
    base = read_json(ROOT / "configs/dynamic_energy_demo/dynamic.json")
    base.update(screenshot_interval=20, max_screenshots=11, save_initial_checkpoint=True, frame_state_format="pt")
    require(p["base_config"] == effective_configuration(base), "Fixed original 48x48/200 configuration differs")
    require(p["capture"] == {"captured_updates": list(range(0, 201, 20)), "scored_updates": list(range(20, 201, 20)),
        "phase": "after all operations at completed update", "initial_update_scored": False}, "Unsupported capture contract")
    require(p["initial_state_policy"] == {"kind": "fresh_seeded_original_NEAT_per_evaluation",
        "same_seed_matches": ["initial_cell_tensor", "initial_resource_reserve", "50_initial_controllers", "controller_registry", "Torch_NumPy_Python_RNG"],
        "optimizer_rng_separate": True, "checkpoint_zero_required": True, "cpu_atomic_reexecution_may_diverge": True}, "Unsupported initialization policy")
    seeds = p["seeds"]
    validate_seed_plan(303, seeds["training"], seeds["confirmation"], 1.)
    require(seeds["training"] == [303, 7, 13] and seeds["development_evaluation"] == [303, 7], "Use declared training/development seeds")
    require(seeds["optimizer"] == [0, 1] and seeds["development_optimizer"] == [0], "Use declared optimizer seeds")
    audit_path = ROOT / p["confirmation_seed_audit"]["path"]
    require(sha256(audit_path) == p["confirmation_seed_audit"]["sha256"], "Seed audit changed")
    audit = read_json(audit_path)
    require(audit["reserved_confirmation_seeds"] == seeds["confirmation"] and not audit["reserved_seed_token_matches"]
        and not set(seeds["confirmation"]) & set(audit["individual_seed_values_found"]), "Confirmation seeds were previously used")
    target = p["supervised_target"]
    require(target["text"] == "branching colonies" and read_json(ROOT / target["source"])["prompt"] == target["text"]
            and sha256(ROOT / target["source"]) == target["source_sha256"], "Frozen literal supervised target differs")
    require(set(p["modes"]) == set(MODES), "Require all three modes")
    for mode in MODES:
        require(p["modes"][mode]["sigma"] == .1, "Version 1 uses sigma 0.1")
        if mode != "illumination":
            require(p["modes"][mode]["spread_penalty"] == 1., "Version 1 uses mean plus sample spread")
            require(p["modes"][mode]["optimizer"] == "evosax.Sep_CMA_ES"
                and p["modes"][mode]["seed_aggregation"] == "mean loss + 1.0 * sample standard deviation", "Unsupported scalar optimizer/aggregation")
    require(p["modes"]["supervised"]["objective"] == "asal_metrics.calc_supervised_target_score on ten scored frame embeddings and the one literal target"
        and p["modes"]["temporal_novelty"]["objective"] == "asal_metrics.calc_open_endedness_score on ten scored frame embeddings; unchanged zero mask", "Unsupported scalar objective")
    require(p["modes"]["illumination"]["descriptor"] ==
        "L2 normalize the arithmetic mean of per-seed final-frame normalized CLIP embeddings; no temporal pooling", "Unsupported descriptor construction")
    require(target["construction"] == "one exact literal prompt; no template, prefix, suffix or ensemble", "Unsupported prompt construction")
    refs = {"handmade": copy.deepcopy(p["base_config"]), "baseline": copy.deepcopy(p["base_config"])}
    refs["baseline"]["env_options"]["shift_interval"] = 0
    require(p["references"] == refs, "Reference configuration differs")
    require(p["measurements"]["primary"] == METRICS[0] and p["measurements"]["secondary"] == list(METRICS[1:])
            and p["measurements"]["primary_completed_updates"] == [120, 140, 160, 180, 200]
            and p["measurements"]["late_turnover_intervals"] == [[u, u + 20] for u in range(100, 200, 20)], "Unsupported measurement windows")
    for name, budget in p["budgets"].items():
        require(name in ("smoke", "study"), "Unknown budget profile")
        for key in ("scalar_population", "scalar_generations", "proposals_per_mode", "illumination_initial",
                    "illumination_children", "illumination_updates", "archive_capacity", "k_nbrs"):
            require(type(budget[key]) is int and budget[key] > 0, f"Invalid budget: {key}")
        require(budget["scalar_population"] >= 4 and budget["scalar_population"] * budget["scalar_generations"] == budget["proposals_per_mode"], "Scalar proposal accounting differs")
        require(budget["illumination_initial"] == budget["archive_capacity"] >= 2
            and budget["illumination_initial"] + budget["illumination_children"] * budget["illumination_updates"] == budget["proposals_per_mode"] <= 408
            and 1 <= budget["k_nbrs"] < budget["archive_capacity"], "Illumination proposal accounting differs")
    smoke = p["budgets"]["smoke"]
    require(smoke["proposals_per_mode"] <= 4 and smoke["maximum_simulator_executions"] == 29
        and smoke["identified_reexecutions"] in (0, 1) and p["budgets"]["study"]["identified_reexecutions"] == 0, "Development execution cap differs")
    validate_setup(p["base_config"], temporal_settings(p))
    validate_supervised(p["base_config"], supervised_settings(p))
    return {"protocol_id": p["protocol_id"], "protocol_sha256": canonical_hash(p),
            "training_seeds": seeds["training"], "unused_confirmation_seeds": seeds["confirmation"],
            "smoke_maximum_executions": budget_plan(p, "smoke")["maximum_simulator_executions"]}


def budget_plan(p, profile):
    b = p["budgets"][profile]
    optimizers = p["seeds"]["development_optimizer" if profile == "smoke" else "optimizer"]
    seeds = p["seeds"]["development_evaluation" if profile == "smoke" else "training"]
    proposals = len(MODES) * len(optimizers) * b["proposals_per_mode"]
    candidate_executions = proposals * len(seeds)
    references = len(p["references"]) * len(seeds)
    return {"candidate_proposals": proposals, "candidate_execution_upper_bound": candidate_executions,
            "reference_execution_upper_bound": references, "identified_reexecutions": b["identified_reexecutions"],
            "maximum_simulator_executions": candidate_executions + references + b["identified_reexecutions"],
            "optimizer_seeds": optimizers, "simulation_seeds": seeds}


def aggregate_descriptor(final_embeddings):
    z = np.asarray(final_embeddings, dtype=np.float32)
    require(z.ndim == 2 and len(z) >= 2 and np.isfinite(z).all()
        and np.allclose(np.linalg.norm(z, axis=1), 1, atol=1e-4), "Need normalized final-frame embeddings for every seed")
    mean = z.mean(axis=0)
    norm = np.linalg.norm(mean)
    require(norm > 1e-8, "Per-seed final embeddings cancel; descriptor undefined")
    return mean / norm


def ecosystem_measurements(run, measurements):
    from scripts.score_entropy import score_checkpoint
    updates = [r["completed_update"] for r in measurements]
    require(updates == list(range(0, 201, 20)), "Incomplete common measurement window")
    change = change_summary(occupancy_frames(run, updates[1:]))
    final = score_checkpoint(Path(run) / "frame_states/update_0000200.pt")
    return {"late_occupied_fraction": float(np.mean([r["occupied_fraction"] for r in measurements if r["completed_update"] >= 120])),
        "final_occupied_fraction": measurements[-1]["occupied_fraction"], "late_occupancy_turnover": change["late_change"],
        "final_genome_shannon_bits": final["genome_shannon_bits"], "final_occupied_genome_ids": final["occupied_genome_ids"]}


def capture_sources(output, protocol_path):
    record = source_record(output)
    p = read_json(protocol_path)
    extras = [ROOT / name for name in EXTRA_SOURCES] + [protocol_path, ROOT / p["confirmation_seed_audit"]["path"]]
    for source in extras:
        name = source.relative_to(ROOT).as_posix()
        record["source_sha256"][name] = sha256(source)
        target = output / "source" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    return record


def require_sources(record):
    from coralai.provenance import simulator_fingerprint
    require(record["simulator_provenance"] == simulator_fingerprint(), "Simulator source/runtime changed")
    for name, digest in record["source_sha256"].items():
        require(sha256(ROOT / name) == digest, f"Recorded source differs: {name}")


class SharedEvaluations:
    """One existing temporal execution/scoring path and invocation-local cache."""
    def __init__(self, p, output, raw, source, plan):
        self.p, self.output, self.raw, self.source, self.plan = p, output, raw, source, plan
        self.evaluator = TemporalEvaluator(temporal_settings(p), output, renderer=OCCUPANCY)
        require(all(self.evaluator.model_identity.get(key) == value for key, value in p["model"].items()), "Cached model identity/weights differ from protocol")
        self.text = self.evaluator.scorer.text_embeddings([p["supervised_target"]["text"]])
        np.save(output / "target_embedding.npy", np.asarray(self.text))
        self.contract = {"protocol_sha256": canonical_hash(p), "physics_contract": PHYSICS,
            "renderer": renderer_metadata(OCCUPANCY, (48, 48)), "model": copy.deepcopy(self.evaluator.model_identity), "source": source}
        save_json(output / "evaluation_contract.json", self.contract)
        self.cache, self.evaluations, self.requests = {}, [], []
        self.attempts = 0

    def ledger(self):
        save_json(self.output / "accounting.json", {"simulator_executions": self.attempts,
            "completed_evaluations": len(self.evaluations), "evaluation_requests": len(self.requests),
            "cache_hits": sum(r["cache_hit"] for r in self.requests), "requests": self.requests,
            "cache_scope": "current invocation only; all historical evidence excluded"})

    def evaluate(self, config, seed, logical_id, *, reexecution_of=None):
        import jax
        import jax.numpy as jnp
        from asal_metrics import calc_supervised_target_score
        require(seed in self.plan["simulation_seeds"] and seed not in self.p["seeds"]["confirmation"], "Seed is outside authorized evaluation plan")
        require(canonical_hash(self.p) == self.contract["protocol_sha256"] and self.evaluator.model_identity == self.contract["model"]
                and self.evaluator.renderer == OCCUPANCY, "Evaluation protocol/model/renderer changed")
        require_sources(self.source)
        config = with_seed(config, seed)
        key = canonical_hash({"config": effective_configuration(config), "contract": self.contract})
        cached = self.cache.get(key) if reexecution_of is None else None
        request = {"logical_id": logical_id, "simulation_seed": seed, "cache_key": key, "cache_hit": cached is not None,
                   "reexecution_of": reexecution_of}
        self.requests.append(request)
        if cached is not None:
            request["evaluation_id"] = cached["evaluation_id"]
            self.ledger()
            return cached
        require(self.attempts < self.plan["maximum_simulator_executions"], "Simulator execution budget exhausted")
        identity = self.attempts
        self.attempts += 1
        request["evaluation_id"] = identity
        self.ledger()  # Failed subprocess attempts still consume the execution budget.
        started = time.perf_counter()
        record, score = execute_candidate(self.evaluator, config, self.output / "evaluations", self.raw / "evaluations", identity, None, [], 0)
        directory = self.output / "evaluations/candidates" / f"{identity:06d}"
        z = np.load(directory / "embeddings.npy")
        with jax.default_matmul_precision("highest"):
            text_loss = float(jax.device_get(calc_supervised_target_score(jnp.asarray(z), self.text)))
        require(np.isfinite(text_loss), "Nonfinite supervised score")
        result = {"evaluation_id": identity, "simulation_seed": seed, "config": effective_configuration(config),
            "cache_key": key, "contract_sha256": canonical_hash(self.contract), "physics_contract": PHYSICS,
            "renderer": OCCUPANCY, "supervised_loss": text_loss, "temporal_loss": score["loss_oe"],
            "descriptor": z[-1].tolist(), "measurements": ecosystem_measurements(score["run"], score["measurements"]),
            "artifacts": directory.relative_to(self.output).as_posix(), "raw_run": score["run"],
            "simulation_seconds": score["simulation_seconds"], "scoring_seconds": score["scoring_seconds"],
            "total_seconds": time.perf_counter() - started, "reexecution_of": reexecution_of}
        save_json(directory / "shared_scores.json", result)
        if reexecution_of is None:
            self.cache[key] = result
        self.evaluations.append(result)
        self.ledger()
        return result

    def candidate(self, config, logical_id, identity, parent_id=None, vector=None, rejected=0):
        scores = [self.evaluate(config, seed, logical_id) for seed in self.plan["simulation_seeds"]]
        result = {"candidate_id": identity, "logical_id": logical_id, "parent_id": parent_id,
            "optimizer_vector": vector, "rejected_duplicate_proposals": rejected,
            "config": effective_configuration(config), "effective_settings_by_seed": [s["config"] for s in scores],
            "simulation_seeds": self.plan["simulation_seeds"], "evaluation_ids": [s["evaluation_id"] for s in scores],
            "physics_contract": PHYSICS, "renderer": OCCUPANCY, "contract_sha256": canonical_hash(self.contract),
            "descriptor": aggregate_descriptor([s["descriptor"] for s in scores]).tolist(),
            "objectives": {mode: aggregate_losses([s["supervised_loss" if mode == "supervised" else "temporal_loss"] for s in scores],
                 self.p["modes"][mode]["spread_penalty"]) for mode in MODES[:2]},
            "common_measurements_per_seed": [s["measurements"] for s in scores]}
        where = self.output / "candidates"
        where.mkdir(exist_ok=True)
        save_json(where / f"{logical_id}.json", result)
        return result


def scalar_search(service, mode, optimizer_seed, budget, first_id, handmade):
    import evosax
    import jax
    import jax.numpy as jnp
    p = service.p
    settings = supervised_settings(p)
    strategy = evosax.Sep_CMA_ES(popsize=budget["scalar_population"], num_dims=2, sigma_init=p["modes"][mode]["sigma"])
    parameters = strategy.default_params.replace(clip_min=0., clip_max=1.)
    rng, init_rng = jax.random.split(jax.random.PRNGKey(optimizer_seed))
    state = strategy.initialize(init_rng, parameters).replace(mean=jnp.asarray(parameter_center(p["base_config"], settings)))
    best, candidates, generations = handmade, [], []
    for generation in range(budget["scalar_generations"]):
        rng, ask_rng = jax.random.split(rng)
        vectors, asked = strategy.ask(ask_rng, state, parameters)
        losses = []
        for vector in np.asarray(vectors):
            identity = first_id + len(candidates)
            name = f"{mode}_o{optimizer_seed}_c{len(candidates):04d}"
            # Both scalar modes use the explicit opt-in supervised movement decoder.
            config = decode_configuration(p["base_config"], vector, settings)
            record = service.candidate(config, name, identity, vector=vector.tolist())
            candidates.append(record)
            loss = record["objectives"][mode]["selection_loss"]
            losses.append(loss)
            if loss < best["objectives"][mode]["selection_loss"] - TIE:
                best = record
        state = strategy.tell(vectors, jnp.asarray(losses), asked, parameters)
        generations.append({"generation": generation, "candidate_ids": [r["candidate_id"] for r in candidates[-len(losses):]], "losses": losses})
    folder = service.output / "optimizers" / f"{mode}_o{optimizer_seed}"
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / "state.npz", **{k: np.asarray(v) for k, v in state.__dict__.items()}, rng=np.asarray(rng))
    save_json(folder / "selection.json", {"selected_id": best["candidate_id"], "selected_logical_id": best["logical_id"], "generations": generations})
    return candidates, [best], []


def illumination_search(service, optimizer_seed, budget, first_id):
    rng, seen, candidates, traces = np.random.default_rng(optimizer_seed), set(), [], []
    p = service.p
    def child(parent=None):
        config, vector, rejected = propose(rng, p["base_config"], seen, parent=parent, sigma=p["modes"]["illumination"]["sigma"])
        identity = first_id + len(candidates)
        record = service.candidate(config, f"illumination_o{optimizer_seed}_c{len(candidates):04d}", identity,
                                   parent_id=None if parent is None else parent["candidate_id"], vector=vector, rejected=rejected)
        candidates.append(record)
        return record
    archive = [child() for _ in range(budget["illumination_initial"])]
    for iteration in range(budget["illumination_updates"]):
        children = [child(archive[int(rng.integers(len(archive)))]) for _ in range(budget["illumination_children"])]
        pool = archive + children
        ids, kept, killed = retain(pool, budget["archive_capacity"], budget["k_nbrs"])
        independent = reconstruct([r["candidate_id"] for r in pool], [r["descriptor"] for r in pool], budget["archive_capacity"], budget["k_nbrs"])
        require((ids, kept, killed) == independent, "Independent archive reconstruction differs")
        traces.append({"iteration": iteration, "pool_ids": [r["candidate_id"] for r in pool],
            "retained_ids": ids, "kept_rows": kept, "removed_rows": killed, "independently_verified": True})
        archive = [pool[i] for i in kept]
    return candidates, archive, traces


def common_comparison(selections, references, optimizer_seeds, seeds):
    by_optimizer, overall = {}, {}
    for optimizer in optimizer_seeds:
        by_optimizer[str(optimizer)] = {}
        for mode in MODES:
            records = selections[f"{mode}_o{optimizer}"]
            # Archive entries receive equal weight before optimizer-seed aggregation.
            values = [{metric: float(np.mean([r["common_measurements_per_seed"][i][metric] for r in records])) for metric in METRICS}
                      for i in range(len(seeds))]
            differences = {label: [{metric: row[metric] - reference["common_measurements_per_seed"][i][metric] for metric in METRICS}
                for i, row in enumerate(values)] for label, reference in references.items()}
            by_optimizer[str(optimizer)][mode] = {"candidate_ids": [r["candidate_id"] for r in records],
                "per_seed": values, "paired_differences": differences}
    for mode in MODES:
        per_seed = [{metric: float(np.mean([by_optimizer[str(o)][mode]["per_seed"][i][metric] for o in optimizer_seeds])) for metric in METRICS} for i in range(len(seeds))]
        overall[mode] = {"per_seed": per_seed, "paired_vs_references": {label: {metric: {
            "per_seed_differences": [row[metric] - reference["common_measurements_per_seed"][i][metric] for i, row in enumerate(per_seed)],
            "mean": float(np.mean([row[metric] - reference["common_measurements_per_seed"][i][metric] for i, row in enumerate(per_seed)])),
            "sample_std": float(np.std([row[metric] - reference["common_measurements_per_seed"][i][metric] for i, row in enumerate(per_seed)], ddof=1))}
            for metric in METRICS} for label, reference in references.items()}}
    return {"simulation_seeds": seeds, "primary_measurement": METRICS[0], "by_optimizer": by_optimizer, "overall": overall,
        "scope": "Common ecosystem measurements only; objective values are not compared across modes. Development smoke establishes pipeline operation only."}


def verify_evidence(output, *, live_sources=False):
    manifest = read_json(output / "manifest.json")
    for name in ("protocol.json", "meta.json", "evaluation_contract.json", "accounting.json", "comparison.json", "selections.json", "initial_state_checks.json"):
        require(name in manifest, f"Missing evidence: {name}")
    for name, digest in manifest.items():
        require(sha256(output / name) == digest, f"Changed evidence: {name}")
    contract = read_json(output / "evaluation_contract.json")
    require(contract["physics_contract"] == PHYSICS and contract["renderer"]["name"] == OCCUPANCY, "Wrong evidence contract")
    if live_sources:
        require_sources(contract["source"])
    selections = read_json(output / "selections.json")
    p = read_json(output / "protocol.json")
    require(canonical_hash(p) == contract["protocol_sha256"], "Protocol identity differs")
    budget = p["budgets"][read_json(output / "meta.json")["profile"]]
    accounting = read_json(output / "accounting.json")
    evaluations = {}
    for identity in range(accounting["completed_evaluations"]):
        folder = f"evaluations/candidates/{identity:06d}"
        for name in ("shared_scores.json", "embeddings.npy", "initial_controller.json", "raw_manifest.json", "run_meta.json", "effective_config.json", "preview.png"):
            require(f"{folder}/{name}" in manifest, f"Missing identified evaluation artifact: {folder}/{name}")
        evaluation = read_json(output / folder / "shared_scores.json")
        require(evaluation["evaluation_id"] == identity and evaluation["contract_sha256"] == canonical_hash(contract), "Evaluation provenance differs")
        evaluations[identity] = evaluation
    all_records = []
    for path in (output / "candidates").glob("*.json"):
        require(path.relative_to(output).as_posix() in manifest, "Candidate is absent from manifest")
        record = read_json(path)
        require(record["contract_sha256"] == canonical_hash(contract), "Candidate contract differs")
        per_seed = [evaluations[i] for i in record["evaluation_ids"]]
        require(record["effective_settings_by_seed"] == [e["config"] for e in per_seed]
            and record["simulation_seeds"] == [e["simulation_seed"] for e in per_seed], "Candidate effective settings/seed identities differ")
        final_z = [np.load(output / e["artifacts"] / "embeddings.npy")[-1] for e in per_seed]
        require(np.array_equal(np.asarray(record["descriptor"], np.float32), aggregate_descriptor(final_z)), "Saved aggregate descriptor differs")
        all_records.append(record)
    records = {r["candidate_id"]: r for r in all_records if isinstance(r["candidate_id"], int)}
    for name, row in selections.items():
        previous = row["candidate_ids"][:budget["archive_capacity"]]
        for trace in row["selection_trace"]:
            require(trace["pool_ids"][:budget["archive_capacity"]] == previous, "Retained identities changed between updates")
            pool = [records[i] for i in trace["pool_ids"]]
            expected = reconstruct(trace["pool_ids"], [r["descriptor"] for r in pool], budget["archive_capacity"], budget["k_nbrs"])
            require(expected == (trace["retained_ids"], trace["kept_rows"], trace["removed_rows"]), "Saved-pool retention mismatch")
            require(all(r["parent_id"] in previous for r in pool[budget["archive_capacity"]:]), "Child parent was not retained")
            previous = trace["retained_ids"]
        if row["selection_trace"]:
            require(row["retained_ids"] == previous, "Final retained identities differ")
        selected = [read_json(output / "candidates" / f"{identity}.json") for identity in row["retained_logical_ids"]]
        require([r["candidate_id"] for r in selected] == row["retained_ids"], "Selected candidate identity mismatch")
    return {"manifest_verified": True, "saved_retention_verified": True, "live_sources_verified": live_sources}


def run_protocol(args):
    protocol_path = Path(args.protocol).resolve()
    p = read_json(protocol_path)
    if p.get("schema_version") == 2:
        from scripts.coralai_replicated import run_study
        return run_study(args)
    validation = validate_protocol(p)
    if args.action == "validate":
        print(json.dumps({**validation, "smoke": budget_plan(p, "smoke"), "study_training": budget_plan(p, "study")}), flush=True)
        return validation
    profile = "smoke" if args.action == "smoke" else "study"
    plan, budget = budget_plan(p, profile), p["budgets"][profile]
    require(args.output_dir is not None and args.raw_dir is not None, "Execution requires fresh output and raw destinations")
    output, raw = Path(args.output_dir).resolve(), Path(args.raw_dir).resolve()
    require(protocol_path.is_relative_to(ROOT), "Protocol must be inside this checkout")
    require(not output.exists() and not raw.exists(), "Output and raw directories must be fresh")
    require(raw.is_relative_to(ROOT / ".cache") and not output.is_relative_to(raw) and not raw.is_relative_to(output), "Use separate ignored raw .cache storage")
    started = time.perf_counter()
    output.mkdir(parents=True)
    raw.mkdir(parents=True)
    source = capture_sources(output, protocol_path)
    save_json(output / "protocol.json", p)
    save_json(output / "plan.json", plan)
    service = SharedEvaluations(p, output, raw, source, plan)
    references = {name: service.candidate(config, f"reference_{name}", f"reference_{name}") for name, config in p["references"].items()}
    selections, selected_records, candidates = {}, {}, []
    for optimizer in plan["optimizer_seeds"]:
        for mode in MODES:
            if mode == "illumination":
                proposed, retained, traces = illumination_search(service, optimizer, budget, len(candidates))
            else:
                proposed, retained, traces = scalar_search(service, mode, optimizer, budget, len(candidates), references["handmade"])
            candidates.extend(proposed)
            name = f"{mode}_o{optimizer}"
            selected_records[name] = retained
            selections[name] = {"proposal_count": len(proposed), "candidate_ids": [r["candidate_id"] for r in proposed],
                "retained_ids": [r["candidate_id"] for r in retained], "retained_logical_ids": [r["logical_id"] for r in retained],
                "selection_trace": traces}
            save_json(output / "selections.json", selections)
    if budget["identified_reexecutions"]:
        identified = selected_records[f"illumination_o{plan['optimizer_seeds'][0]}"][0]
        original = next(e for e in service.evaluations if e["evaluation_id"] == identified["evaluation_ids"][0])
        repeated = service.evaluate(original["config"], original["simulation_seed"], "identified_reexecution", reexecution_of=original["evaluation_id"])
        old, new = output / original["artifacts"], output / repeated["artifacts"]
        save_json(output / "reexecution.json", {"candidate_id": identified["candidate_id"], "logical_id": identified["logical_id"],
            "original_evaluation_id": original["evaluation_id"], "new_evaluation_id": repeated["evaluation_id"],
            "simulation_seed": original["simulation_seed"], "operation": "new simulation from saved config and seed; not saved-frame export",
            "initial_controller_parameters_equal": read_json(old / "initial_controller.json")["parameters_sha256"] == read_json(new / "initial_controller.json")["parameters_sha256"],
            "preview_bytes_equal": sha256(old / "preview.png") == sha256(new / "preview.png"),
            "maximum_embedding_absolute_difference": float(np.max(np.abs(np.load(old / "embeddings.npy") - np.load(new / "embeddings.npy")))),
            "cpu_atomic_scheduling_may_diverge": True})
    from scripts.analyze_food_movement import initial_equality
    checks = {}
    for seed in plan["simulation_seeds"]:
        entries = [e for e in service.evaluations if e["simulation_seed"] == seed]
        runs = {str(e["evaluation_id"]): Path(e["raw_run"]) for e in entries}
        scores = [read_json(output / e["artifacts"] / "scores.json") for e in entries]
        checks[str(seed)] = {**initial_equality(runs), **compare_budgets(scores)}
    save_json(output / "initial_state_checks.json", checks)
    save_json(output / "comparison.json", common_comparison(selected_records, references, plan["optimizer_seeds"], plan["simulation_seeds"]))
    # Export the primary seed's saved pixels for both references and every selected entry.
    gallery_records = list(references.values()) + [record for records in selected_records.values() for record in records]
    gallery = Image.new("RGB", (224 * len(gallery_records), 260), "#202020")
    draw = ImageDraw.Draw(gallery)
    (output / "export").mkdir()
    exports = []
    for column, record in enumerate(gallery_records):
        evaluation = next(e for e in service.evaluations if e["evaluation_id"] == record["evaluation_ids"][0])
        source_image = output / evaluation["artifacts"] / "preview.png"
        target = output / "export" / f"{record['logical_id']}.png"
        shutil.copyfile(source_image, target)
        with Image.open(target) as frame:
            gallery.paste(frame, (224 * column, 36))
        draw.text((column * 224 + 3, 3), f"{record['logical_id']}\nseed {plan['simulation_seeds'][0]}, update 200", fill="white")
        exports.append({"logical_id": record["logical_id"], "candidate_id": record["candidate_id"],
                        "evaluation_id": evaluation["evaluation_id"], "sha256": sha256(target), "saved_bytes_match": sha256(target) == sha256(source_image)})
    gallery.save(output / "export/gallery.png")
    save_json(output / "export/export.json", {"operation": "saved-frame export; no inference or simulation", "entries": exports})
    require_sources(source)
    elapsed = time.perf_counter() - started
    save_json(output / "meta.json", {"protocol_id": p["protocol_id"], "protocol_sha256": canonical_hash(p), "profile": profile,
        "physics_contract": PHYSICS, "renderer": OCCUPANCY, "model": service.evaluator.model_identity, "source": source,
        "raw_directory": str(raw), "raw_directory_relative": raw.relative_to(ROOT).as_posix(),
        "proposals": len(candidates), "simulator_executions": service.attempts,
        "cache_hits": sum(r["cache_hit"] for r in service.requests), "evaluation_requests": len(service.requests),
        "simulation_seeds_executed": sorted({e["simulation_seed"] for e in service.evaluations}), "confirmation_executions": 0,
        "wall_seconds": elapsed, "simulation_seconds": sum(e["simulation_seconds"] for e in service.evaluations),
        "scoring_seconds": sum(e["scoring_seconds"] for e in service.evaluations),
        "mean_evaluation_seconds": float(np.mean([e["total_seconds"] for e in service.evaluations])),
        "interpretation": "Development smoke verifies pipeline operation; no scientific search or cross-mode superiority claim" if profile == "smoke" else "Training only; no automatic confirmation phase"})
    study = budget_plan(p, "study")
    confirmation_entries = len(p["seeds"]["optimizer"]) * (2 + p["budgets"]["study"]["archive_capacity"])
    confirmation_runs = (confirmation_entries + len(p["references"])) * len(p["seeds"]["confirmation"])
    maximum = study["maximum_simulator_executions"] + confirmation_runs
    save_json(output / "next_study_budget.json", {"status": "recommendation only; not executed",
        "training": study, "confirmation_selected_or_retained_configurations": confirmation_entries,
        "confirmation_selected_or_retained_execution_upper_bound": confirmation_entries * len(p["seeds"]["confirmation"]),
        "confirmation_reference_executions": len(p["references"]) * len(p["seeds"]["confirmation"]),
        "confirmation_execution_upper_bound": confirmation_runs, "total_execution_upper_bound": maximum,
        "estimated_seconds_from_smoke_mean_evaluation": maximum * float(np.mean([e["total_seconds"] for e in service.evaluations])),
        "runtime_limitations": "Warmup, I/O and system load vary; duplicate/cache savings are not assumed in the upper bound"})
    seal(output)
    verify_evidence(output, live_sources=True)
    result = read_json(output / "meta.json")
    print(json.dumps({key: result[key] for key in ("proposals", "simulator_executions", "cache_hits", "wall_seconds", "simulation_seeds_executed")}), flush=True)
    return result
