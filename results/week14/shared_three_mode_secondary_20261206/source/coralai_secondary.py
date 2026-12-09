"""Post-study secondary measurements from saved tensors and controller registries.

No simulator, search, image model, or controller forward pass is imported/run.
"""
import argparse
import csv
from datetime import datetime
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import pickle
import shutil
import sys

import numpy as np
import torch

from scripts.score_entropy import score_checkpoint, shannon_bits

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "configs/shared_three_mode/secondary_measurements.json"
SPEC_SHA256 = "26c8008c642eb190feb68493fc7989603952e079314dd1997828f0d7551ce3e5"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False).encode()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def table(path, rows):
    require(bool(rows), f"Empty table: {path}")
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def resource_entropy(values, width):
    """Entropy of the declared zero-hurdle, within-bin uniform reconstruction."""
    x = np.asarray(values, np.float64).reshape(-1)
    require(np.isfinite(width) and width > 0, "Invalid resource bin width")
    require(np.isfinite(x).all() and (x >= 0).all(), "Resources must be finite and nonnegative")
    positive = x[x > 0]
    unique, counts = np.unique(positive, return_counts=True)
    result = {"n_cells": len(x), "n_positive": len(positive), "positive_distinct_values": len(unique),
        "zero_fraction": None, "zero_indicator_entropy_bits": None, "positive_smoothed_entropy_bits": None,
        "mixed_reference_entropy_bits": None, "positive_max_empirical_mass": None, "positive_tied_fraction": None,
        "degenerate_positive": len(unique) == 1, "status": "empty_scope"}
    if len(x) == 0:
        return result
    p0 = float(np.count_nonzero(x == 0) / len(x))
    atom_entropy = shannon_bits([np.count_nonzero(x == 0), len(positive)])
    result.update(zero_fraction=p0, zero_indicator_entropy_bits=atom_entropy)
    if not len(positive):
        result.update(status="no_positive_values", mixed_reference_entropy_bits=0.)
        return result
    _, bin_counts = np.unique(np.floor(positive / width), return_counts=True)
    h = shannon_bits(bin_counts) + float(np.log2(width))
    result.update(status="smoothed_positive_distribution", positive_smoothed_entropy_bits=h,
        mixed_reference_entropy_bits=atom_entropy + (1 - p0) * h,
        positive_max_empirical_mass=float(counts.max() / len(positive)),
        positive_tied_fraction=float(counts[counts > 1].sum() / len(positive)))
    return result


class MappingUnavailable(ValueError):
    pass


def controller_signature(weights, biases, architecture):
    """Identity of deployed affine contents, with explicit shapes and layout."""
    def array(value):
        if torch.is_tensor(value):
            value = value.detach().cpu().numpy()
        value = np.asarray(value)
        require(value.dtype.kind in "fiu" and np.isfinite(value).all(), "Invalid controller numbers")
        result = value.astype("<f4")
        require(np.array_equal(value.astype(np.float64), result.astype(np.float64)), "Controller values lose deployed float32 precision")
        result[result == 0] = 0.  # Canonicalize signed zero.
        return np.ascontiguousarray(result)
    w, b = array(weights), array(biases)
    if w.ndim == 3 and w.shape[0] == 1:
        w = w[0]
    n_in, n_out = architecture["n_inputs"], architecture["n_outputs"]
    require(w.shape == (n_out, n_in), "Incorrect deployed weight shape")
    require(b.shape in ((n_out,), (n_out, 1), (1, n_out, 1)), "Incorrect deployed bias shape")
    b = b.reshape(n_out)
    header = {"architecture": architecture, "W_shape": list(w.shape), "b_shape": list(b.shape), "dtype": "little_endian_float32"}
    return hashlib.sha256(canonical(header) + b"\0" + w.tobytes() + b.tobytes()).hexdigest()


def registry(population, architecture):
    try:
        weights, biases = population["weights"], population["biases"]
        n = len(weights)
        if (population["genome_id_semantics"] != "local_index" or
            population["genome_keys"] != list(range(n)) or len(biases) != n or len(population["genomes"]) != n):
            raise MappingUnavailable("Inconsistent checkpoint controller registry")
        return {i: controller_signature(w, b, architecture) for i, (w, b) in enumerate(zip(weights, biases))}
    except (KeyError, TypeError, ValueError) as exc:
        raise MappingUnavailable(str(exc)) from exc


def controller_counts(genome_plane, mapping):
    if mapping is None:
        raise MappingUnavailable("No validated mapping for this capture")
    plane = np.asarray(genome_plane)
    require(np.isfinite(plane).all() and np.equal(plane, np.floor(plane)).all(), "Invalid genome labels")
    ids, counts = np.unique(plane[plane >= 0].astype(np.int64), return_counts=True)
    grouped = {}
    for identity, count in zip(ids, counts):
        if int(identity) not in mapping:
            raise MappingUnavailable(f"Unmapped occupied local ID {identity}")
        signature = mapping[int(identity)]
        grouped[signature] = grouped.get(signature, 0) + int(count)
    h = shannon_bits(list(grouped.values()))
    return grouped, {"occupied_cells": int(counts.sum()), "occupied_local_ids": len(ids),
        "distinct_controllers": len(grouped), "controller_shannon_bits": h,
        "effective_controllers": float(2 ** h) if grouped else 0., "duplicate_id_excess": len(ids) - len(grouped)}


def sampled_persistence(updates, observations):
    require(bool(updates) and len(updates) == len(observations) and all(b > a for a, b in zip(updates, updates[1:])), "Invalid observation schedule")
    if any(row is None for row in observations):
        return {"status": "missing_mapping", "observed_capture_count": sum(row is not None for row in observations)}, []
    signatures = sorted(set().union(*(set(row) for row in observations)))
    details = []
    for signature in signatures:
        counts = [row.get(signature, 0) for row in observations]
        spans, first = [], None
        for i in range(len(updates) + 1):
            present = i < len(updates) and counts[i] > 0
            if present and first is None:
                first = i
            if not present and first is not None:
                spans.append({"first_update": updates[first], "last_update": updates[i - 1],
                    "capture_count": i - first, "elapsed_updates": updates[i - 1] - updates[first]})
                first = None
        details.append({"signature": signature, "occupied_counts": counts,
            "present_updates": [u for u, n in zip(updates, counts) if n > 0],
            "observed_presence_spans": spans, "recurrences": len(spans) - 1})
    initial, final = set(observations[0]), set(observations[-1])
    common = set.intersection(*(set(row) for row in observations))
    jaccards = [len(set(a) & set(b)) / len(set(a) | set(b)) for a, b in zip(observations, observations[1:]) if set(a) | set(b)]
    # Undefined empty-empty intervals are not averaged away.
    all_intervals_defined = len(jaccards) == len(updates) - 1
    summary = {"status": "complete", "observed_capture_count": len(updates), "ever_distinct_controllers": len(signatures),
        "first_to_final_content_retention_fraction": len(initial & final) / len(initial) if initial else None,
        "first_all_samples_retention_fraction": len(common) / len(initial) if initial else None,
        "mean_adjacent_content_jaccard": float(np.mean(jaccards)) if all_intervals_defined else None,
        "recurring_content_fraction": sum(d["recurrences"] > 0 for d in details) / len(details) if details else None,
        "recurring_content_count": sum(d["recurrences"] > 0 for d in details),
        "present_all_samples_count": len(common),
        "mean_longest_observed_span_captures": float(np.mean([max(s["capture_count"] for s in d["observed_presence_spans"]) for d in details])) if details else None}
    return summary, details


def mean_complete(values):
    return None if not values or any(value is None for value in values) else float(np.mean(values))


class Inputs:
    def __init__(self, study, spec):
        self.study, self.files, self.missing = study, {}, []
        require(sha(study / "manifest.json") == spec["study_manifest_sha256"], "Study checkpoint identity changed")
        self.master = read(study / "manifest.json")
        self.files[str(study / "manifest.json")] = spec["study_manifest_sha256"]

    def check(self, path, expected):
        path = Path(path)
        if not path.is_file():
            self.missing.append(str(path))
            raise FileNotFoundError(path)
        digest = sha(path)
        require(digest == expected, f"Changed analysis input: {path}")
        self.files[str(path)] = digest
        return path

    def compact(self, name):
        return self.check(self.study / name, self.master[name])


def append_only_mapping(config, populations, maps, log_rows):
    """Apply only the specific audited frozen-source proof in the specification."""
    if set(populations) != {0, 200}:
        raise MappingUnavailable("Both native endpoint registries are required for the prefix proof")
    if (config["steps"], config["radiate_interval"], config["cleanup_interval"], config["emergency_pop_cap"]) != (200, 50, 1000, 1000):
        raise MappingUnavailable("Configuration is outside the append-only proof")
    if any(populations[u]["time_last_cull"] != 0 or populations[u]["timestep"] != u for u in [0, 200]):
        raise MappingUnavailable("Controller compaction/culling or timestamp mismatch")
    if len(log_rows) != 200 or [int(r["step"]) for r in log_rows] != list(range(200)):
        raise MappingUnavailable("Incomplete population timeline")
    sizes = [len(maps[0])] + [int(r["n_genomes"]) for r in log_rows]
    if sizes[0] != 50 or sizes[-1] != len(maps[200]) or max(sizes) > 65:
        raise MappingUnavailable("Population timeline exceeds the source-derived bound")
    for update in range(1, 201):
        change = sizes[update] - sizes[update - 1]
        if change < 0 or change > (5 if update in [51, 101, 151] else 0):
            raise MappingUnavailable("Population timeline is not the proven append-only schedule")
    if any(maps[0][i] != maps[200].get(i) for i in maps[0]):
        raise MappingUnavailable("Initial deployed controller prefix changed")
    return {u: {i: maps[200][i] for i in range(sizes[u])} for u in range(0, 201, 20)}


def analyze_run(identity, evaluation, inputs, spec, contract):
    folder = evaluation["artifacts"]
    raw_manifest = read(inputs.compact(folder + "/raw_manifest.json"))
    run = Path(raw_manifest["run"])
    require(str(run) == evaluation["raw_run"], "Raw execution location differs")
    def raw(name):
        return inputs.check(run / name, raw_manifest["sha256"][name])
    config, meta = read(raw("config.json")), read(raw("meta.json"))
    config.pop("output_dir", None)
    require(config == evaluation["config"] and meta["seed"] == evaluation["simulation_seed"]
        and meta["completed_steps"] == 200 and meta["physics_contract"] == "coral_dev_perimeter8_v1", "Execution settings differ")
    require(meta["simulator_provenance"] == contract["source"]["simulator_provenance"]
        and evaluation["contract_sha256"] == hashlib.sha256(canonical(contract)).hexdigest(), "Execution source identity differs")
    scores = read(inputs.compact(folder + "/scores.json"))
    measures = {r["completed_update"]: r for r in scores["measurements"]}
    require(list(measures) == spec["windows"]["captures"], "Capture schedule differs")
    with raw("step_log.csv").open() as stream:
        logs = list(csv.DictReader(stream))
    populations, maps, checkpoint_times, reasons = {}, {}, {}, []
    for u in (0, 200):
        try:
            ck = read(raw(f"checkpoint_{u:07d}/meta.json"))
            require(ck["step"] == u and ck["git_hash"] == spec["study_source_revision"], "Checkpoint revision/timestamp label differs")
            with raw(f"checkpoint_{u:07d}/population.pkl").open("rb") as stream:
                pop = pickle.load(stream)
            require(pop["timestep"] == u, "Population timestamp differs")
            maps[u] = registry(pop, spec["controller"]["architecture"])
            require(ck["n_genomes"] == len(maps[u]), "Registry count differs from checkpoint metadata")
            populations[u], checkpoint_times[u] = pop, datetime.fromisoformat(ck["timestamp"])
        except (MappingUnavailable, FileNotFoundError, KeyError) as exc:
            maps.pop(u, None)
            reasons.append(f"checkpoint {u}: {exc}")
    if len(checkpoint_times) == 2:
        require(checkpoint_times[200] >= checkpoint_times[0], "Checkpoint wall-clock timestamps reversed")
    try:
        capture_maps = append_only_mapping(config, populations, maps, logs)
        proof = "frozen_source_append_only_prefix_verified"
    except (MappingUnavailable, KeyError) as exc:
        capture_maps = maps
        proof = "native_endpoints_only"
        reasons.append(str(exc))
    frame_rows, atom_rows, diversity_rows, observations = [], [], [], []
    run_values = {}
    for u in spec["windows"]["captures"]:
        state_path = raw(f"frame_states/update_{u:07d}.pt")
        require(sha(state_path) == measures[u]["state_sha256"], "Saved measurement/state hash differs")
        base = score_checkpoint(state_path, bin_width=spec["entropy"]["primary_bin_width"])
        state = torch.load(state_path, map_location="cpu", weights_only=True).numpy()[0]
        require(base["grid_shape"] == [48, 48], "Unexpected study grid")
        resource = torch.load(raw(f"frame_states/resource_{u:07d}.pt"), weights_only=True)
        require(resource["completed_update"] == u, "Resource capture timestamp differs")
        if u in populations:
            native = torch.load(raw(f"checkpoint_{u:07d}/substrate.pt"), weights_only=True)
            require(np.array_equal(native.numpy()[0], state), "Native registry/state capture misalignment")
        if u:
            require(int(logs[u - 1]["n_alive"]) == base["alive_cells"], "Population log timestamp differs")
        occupied = state[13] >= 0
        for variable, settings in spec["resources"]["variables"].items():
            for scope in spec["resources"]["scopes"]:
                values = state[settings["channel"]].reshape(-1) if scope == "all_grid" else state[settings["channel"]][occupied]
                positive, counts = np.unique(values[values > 0], return_counts=True)
                for value, count in zip(positive[counts > 1], counts[counts > 1]):
                    atom_rows.append({"execution_id": identity, "completed_update": u, "resource": variable,
                        "scope": scope, "value": float(value), "count": int(count)})
                for width in spec["entropy"]["sensitivity_bin_widths"]:
                    frame_rows.append({"execution_id": identity, "completed_update": u, "resource": variable,
                        "scope": scope, "bin_width": width, **resource_entropy(values, width)})
        try:
            counts, diversity = controller_counts(state[13], capture_maps.get(u))
            observations.append(counts)
            diversity_rows.append({"execution_id": identity, "completed_update": u, "status": "complete", **diversity})
        except MappingUnavailable as exc:
            observations.append(None)
            diversity_rows.append({"execution_id": identity, "completed_update": u, "status": str(exc),
                **dict.fromkeys(["occupied_cells", "occupied_local_ids", "distinct_controllers", "controller_shannon_bits", "effective_controllers", "duplicate_id_excess"])})
    late = spec["windows"]["late_resource_and_diversity_frames"]
    for variable in spec["resources"]["variables"]:
        for scope in spec["resources"]["scopes"]:
            for width in spec["entropy"]["sensitivity_bin_widths"]:
                rows = [r for r in frame_rows if r["resource"] == variable and r["scope"] == scope and r["bin_width"] == width]
                for metric in ["mixed_reference_entropy_bits", "positive_smoothed_entropy_bits", "zero_fraction"]:
                    prefix = f"{variable}.{scope}.h{width:g}.{metric}"
                    run_values["late." + prefix] = mean_complete([r[metric] for r in rows if r["completed_update"] in late])
                    run_values["final." + prefix] = rows[-1][metric]
    for metric in ["distinct_controllers", "controller_shannon_bits", "effective_controllers", "duplicate_id_excess"]:
        run_values["late." + metric] = mean_complete([r[metric] for r in diversity_rows if r["completed_update"] in late])
        run_values["final." + metric] = diversity_rows[-1][metric]
    full_summary, details = sampled_persistence(spec["windows"]["captures"], observations)
    summaries = {"full": full_summary}
    for label, window in [("full", spec["windows"]["persistence_full"]), ("late", spec["windows"]["persistence_late"])]:
        selected = [observations[spec["windows"]["captures"].index(u)] for u in window]
        summary, _ = sampled_persistence(window, selected)
        summaries[label] = summary
        for metric in ["first_to_final_content_retention_fraction", "first_all_samples_retention_fraction",
                       "mean_adjacent_content_jaccard", "recurring_content_fraction", "ever_distinct_controllers"]:
            run_values[f"persistence.{label}.{metric}"] = summary.get(metric)
    coverage = {"execution_id": identity, "captures": len(frame_rows) // 12,
        "mapped_captures": sum(o is not None for o in observations), "mapping_proof": proof,
        "unavailable_reasons": reasons, "native_checkpoint_updates": sorted(maps), "persistence": summaries}
    return frame_rows, atom_rows, diversity_rows, {"execution_id": identity, "updates": spec["windows"]["captures"], "controllers": details}, run_values, coverage


def aggregate_roles(roles, run_values, metrics):
    seeds, within, paired, summary = [], [], [], []
    by_role = {}
    for role in roles:
        rows = []
        for seed, ids in zip([610001, 610002, 610003], role["execution_ids_by_seed"]):
            values = {}
            for metric in metrics:
                a, b = [run_values[i][metric] for i in ids]
                values[metric] = mean_complete([a, b])
                within.append({"role": role["role"], "simulation_seed": seed, "metric": metric,
                    "replicate_0": a, "replicate_1": b, "second_minus_first": None if a is None or b is None else b - a})
            rows.append(values)
            seeds.append({"role": role["role"], "simulation_seed": seed, **values})
        by_role[role["role"]] = rows
    archive_roles = [r["role"] for r in roles if r["role"].startswith("illumination:")]
    by_role["illumination:all_entries_mean"] = [{metric: mean_complete([by_role[r][i][metric] for r in archive_roles]) for metric in metrics} for i in range(3)]
    for role, rows in by_role.items():
        if role.startswith("reference:"):
            continue
        for reference in ["reference:baseline", "reference:handmade"]:
            for metric in metrics:
                differences = [None if rows[i][metric] is None or by_role[reference][i][metric] is None else
                    rows[i][metric] - by_role[reference][i][metric] for i in range(3)]
                for seed, delta in zip([610001, 610002, 610003], differences):
                    paired.append({"role": role, "reference": reference, "simulation_seed": seed, "metric": metric, "difference": delta})
                complete = all(d is not None for d in differences)
                summary.append({"role": role, "reference": reference, "metric": metric, "available_seed_pairs": sum(d is not None for d in differences),
                    "difference_seed_610001": differences[0], "difference_seed_610002": differences[1], "difference_seed_610003": differences[2],
                    "mean_difference": float(np.mean(differences)) if complete else None,
                    "sample_std_difference": float(np.std(differences, ddof=1)) if complete else None,
                    "positive_seeds": sum(d > 0 for d in differences if d is not None), "negative_seeds": sum(d < 0 for d in differences if d is not None)})
    return seeds, within, paired, summary


def analyze(args):
    require(sha(SPEC) == SPEC_SHA256, "Secondary specification changed after freeze")
    spec = read(SPEC)
    study, output = ROOT / spec["study"], Path(args.output_dir).resolve()
    require(not output.exists(), "Derived analysis destination must be fresh")
    inputs = Inputs(study, spec)
    contract = read(inputs.compact("evaluation_contract.json"))
    require(contract["source"]["git_head"] == spec["study_source_revision"], "Wrong frozen study source")
    for name, digest in spec["controller"]["append_only_source_sha256"].items():
        require(sha(inputs.compact("source/" + name)) == digest, "Audited controller source differs")
    confirmation = read(inputs.compact("confirmation.json"))
    roles = []
    for label, row in confirmation["references"].items():
        roles.append({"role": "reference:" + label, "logical_id": row["logical_id"]})
    for mode, rows in confirmation["entries"].items():
        for row in rows:
            role = "illumination:" + str(row["candidate_id"]) if mode == "illumination_o0" else mode.rsplit("_o", 1)[0]
            roles.append({"role": role, "logical_id": row["logical_id"]})
    evaluations = {}
    for role in roles:
        candidate = read(inputs.compact("candidates/" + role["logical_id"] + ".json"))
        require(candidate["phase"] == "confirmation" and candidate["simulation_seeds"] == [610001, 610002, 610003], "Cohort seed leakage")
        role["execution_ids_by_seed"] = candidate["execution_ids_by_seed"]
        for seed, ids in zip(candidate["simulation_seeds"], candidate["execution_ids_by_seed"]):
            for replicate, identity in enumerate(ids):
                e = read(inputs.compact(f"evaluations/candidates/{identity:06d}/shared_scores.json"))
                require(e["execution_id"] == identity and e["phase"] == "confirmation" and e["simulation_seed"] == seed
                    and e["execution_replicate_id"] == replicate, "Execution/seed/replicate mismatch")
                evaluations[identity] = e
    require(len(evaluations) == 48 and len(roles) == 9, "Incomplete frozen confirmation cohort")
    output.mkdir(parents=True)
    shutil.copyfile(SPEC, output / "specification.json")
    frames, atoms, diversity, run_rows, coverages, values = [], [], [], [], [], {}
    with (output / "controller_observations.jsonl").open("w") as details:
        for identity, evaluation in sorted(evaluations.items()):
            f, a, d, history, value, coverage = analyze_run(identity, evaluation, inputs, spec, contract)
            frames.extend(f); atoms.extend(a); diversity.extend(d); coverages.append(coverage)
            details.write(json.dumps(history, allow_nan=False) + "\n")
            values[identity] = value
            run_rows.append({"execution_id": identity, "simulation_seed": evaluation["simulation_seed"],
                "execution_replicate_id": evaluation["execution_replicate_id"], **value})
    seed_rows, within, paired, summary = aggregate_roles(roles, values, list(next(iter(values.values()))))
    for name, rows in [("resource_frames.csv", frames), ("resource_positive_atoms.csv", atoms), ("controller_frames.csv", diversity),
        ("executions.csv", run_rows), ("seed_means.csv", seed_rows), ("within_seed_differences.csv", within),
        ("paired_seeds.csv", paired), ("paired_summary.csv", summary)]:
        table(output / name, rows)
    save(output / "sensitivity.json", resource_sensitivity(summary))
    save(output / "cohort.json", {"logical_roles": roles, "actual_execution_ids": sorted(evaluations), "unique_executions": 48,
        "supervised_shares_handmade_reference": next(r for r in roles if r["role"] == "supervised")["execution_ids_by_seed"] ==
            next(r for r in roles if r["role"] == "reference:handmade")["execution_ids_by_seed"]})
    save(output / "coverage.json", {"resource_frames": len(frames) // 12, "controller_mapped_captures": sum(c["mapped_captures"] for c in coverages),
        "resource_status_counts": {status: sum(r["status"] == status for r in frames) for status in sorted({r["status"] for r in frames})},
        "unavailable_run_metrics": sum(v is None for r in values.values() for v in r.values()), "executions": coverages,
        "unavailable_claims": ["ancestry", "uninterrupted survival between captures", "spatial organization from marginal resource entropy", "increasing complexity"]})
    require(sha(SPEC) == SPEC_SHA256, "Specification changed during calculation")
    for name, digest in inputs.files.items():
        require(sha(name) == digest, f"Analysis input changed during calculation: {name}")
    save(output / "inputs.json", {"sha256": inputs.files, "missing": inputs.missing})
    (output / "source").mkdir()
    sources = {}
    for path in [Path(__file__).resolve(), ROOT / "scripts/score_entropy.py", SPEC]:
        destination = output / "source" / path.name
        shutil.copyfile(path, destination)
        sources[str(path.relative_to(ROOT))] = sha(path)
    save(output / "provenance.json", {"analysis_id": spec["analysis_id"], "specification_sha256": SPEC_SHA256,
        "source_sha256": sources, "python": sys.version, "packages": {n: version(n) for n in ["numpy", "torch", "matplotlib"]},
        "operation": "Saved-data post-study secondary analysis; no simulation, model inference or new selection",
        "argv": sys.argv, "study_source_revision": spec["study_source_revision"], "study_manifest_sha256": spec["study_manifest_sha256"]})
    figures(output, summary)
    seal(output)
    print(json.dumps({"output": str(output), "executions": len(evaluations), "captures": len(diversity),
        "mapped_captures": sum(c["mapped_captures"] for c in coverages), "resource_rows": len(frames)}))


def seal(output):
    save(output / "manifest.json", {str(p.relative_to(output)): sha(p) for p in sorted(output.rglob("*")) if p.is_file() and p.name != "manifest.json"})


def resource_sensitivity(summary):
    primary = [r for r in summary if ".h0.1." in r["metric"] and r["metric"].startswith("late.")
        and r["metric"].endswith(("mixed_reference_entropy_bits", "positive_smoothed_entropy_bits"))]
    result = []
    for row in primary:
        all_widths = [next(r for r in summary if r["role"] == row["role"] and r["reference"] == row["reference"] and
            r["metric"] == row["metric"].replace(".h0.1.", f".h{h:g}.")) for h in [.05,.1,.2]]
        differences = [[r[f"difference_seed_{seed}"] for seed in [610001,610002,610003]] for r in all_widths]
        signs = [[None if d is None else int(np.sign(d)) for d in ds] for ds in differences]
        result.append({"role": row["role"], "reference": row["reference"], "metric": row["metric"], "widths": [.05,.1,.2],
            "mean_differences": [r["mean_difference"] for r in all_widths], "per_seed_differences": differences,
            "per_seed_signs": signs, "seed_sign_changes_across_widths": sum(len({signs[j][i] for j in range(3)}) > 1 for i in range(3))})
    return result


def figures(output, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    roles = ["supervised", "temporal_novelty", *[f"illumination:{i}" for i in [36,37,38,42,43]], "illumination:all_entries_mean"]
    labels = ["Supervised = handmade", "Temporal novelty", "Archive 36", "Archive 37", "Archive 38", "Archive 42", "Archive 43", "Archive mean"]
    def get(role, metric):
        return next(r for r in summary if r["role"] == role and r["reference"] == "reference:handmade" and r["metric"] == metric)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True, layout="constrained")
    for ax, metric, scale, title in zip(axes, ["late.controller_shannon_bits", "persistence.late.first_all_samples_retention_fraction"],
            [1,100], ["Late controller Shannon difference (bits)", "Content present at all late samples (percentage points)"]):
        for j, seed in enumerate([610001,610002,610003]):
            ax.scatter([scale*get(role,metric)[f"difference_seed_{seed}"] for role in roles], np.arange(len(roles)) + (j-1)*.13,
                s=30, label=str(seed), alpha=.8)
        ax.scatter([scale*get(role,metric)["mean_difference"] for role in roles], np.arange(len(roles)), marker="D", s=20, color="black", label="Three-seed mean")
        ax.axvline(0, color="gray", lw=.8)
        ax.set_xlabel(title)
        ax.set_yticks(np.arange(len(roles)), labels)
        ax.grid(axis="x", alpha=.15)
    axes[0].invert_yaxis()
    axes[1].legend(fontsize=8)
    fig.suptitle("Paired differences versus handmade; two executions averaged within seed\nLate diversity: updates 120-200; sampled presence: 100,120,...,200")
    fig.savefig(output / "controller_persistence.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1,2,figsize=(11,5),sharey=True,layout="constrained")
    arrays = [np.asarray([[get(role,f"late.{variable}.all_grid.h{h:g}.mixed_reference_entropy_bits")["mean_difference"]
        for h in [.05,.1,.2]] for role in roles]) for variable in ["energy","infrastructure"]]
    limit = max(float(np.abs(a).max()) for a in arrays)
    for ax, data, variable in zip(axes, arrays, ["Energy", "Infrastructure"]):
        plot = ax.imshow(data, cmap="RdBu_r",vmin=-limit,vmax=limit,aspect="auto")
        ax.set_xticks([0,1,2],["0.05","0.10 (primary)","0.20"])
        ax.set_yticks(np.arange(len(roles)),labels)
        ax.set_title(variable)
        ax.set_xlabel("Uniform reconstruction bin width, native resource units")
        for i in range(len(roles)):
            for j in range(3):
                ax.text(j,i,f"{data[i,j]:+.3f}",ha="center",va="center",fontsize=8,
                    color="white" if abs(data[i,j])>.6*limit else "black")
    fig.colorbar(plot,ax=axes,shrink=.75,label="Mean paired mixed-reference entropy difference (bits)")
    fig.suptitle("Declared smoothing sensitivity versus handmade\nAll grid cells; mean of late frames, execution replicates, then three seeds")
    fig.savefig(output / "resource_sensitivity.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    analyze(parser.parse_args())
