"""Content provenance for headless CoralDev references, including uncommitted code."""

import ast
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys


def runtime_settings(substrate):
    """Observe the initialized simulator runtime without changing its options."""
    import os
    import torch
    import taichi as ti
    cfg = ti.lang.impl.current_cfg()
    names = ("arch", "cpu_max_num_threads", "cpu_block_dim", "default_fp", "default_ip",
             "fast_math", "random_seed", "debug", "offline_cache", "opt_level", "advanced_optimization")
    return {"python": sys.version, "pid": os.getpid(), "byteorder": sys.byteorder,
        "state_device": str(substrate.mem.device), "state_dtype": str(substrate.mem.dtype),
        "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
        "torch_default_dtype": str(torch.get_default_dtype()),
        "torch_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "torch_float32_matmul_precision": torch.get_float32_matmul_precision(),
        "taichi": {name: str(getattr(cfg, name)) for name in names if hasattr(cfg, name)},
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "environment": {key: os.environ.get(key) for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "PYTHONHASHSEED", "TI_NUM_THREADS", "TI_ARCH", "JAX_PLATFORMS")},
        "unknown_policy": "Absent environment values are unset; unobserved runtime settings are unknown"}

CORALAI_ROOT = Path(__file__).resolve().parents[1]


def simulator_fingerprint():
    """Hash simulator/vendored source and NEAT configuration, independent of HEAD."""
    files = set((CORALAI_ROOT / "coralai").rglob("*.py"))
    files.update((CORALAI_ROOT / "experiments/coral_dev").glob("*.py"))
    files.add(CORALAI_ROOT / "experiments/coral_dev/neat.config")
    loaded = sys.modules.get("coralai.evolver")
    if loaded is not None and Path(loaded.__file__).resolve() != CORALAI_ROOT / "coralai/evolver.py":
        raise ValueError("Controller source is not this repository's evolver.py")
    return {"schema_version": 1,
            "source_sha256": {p.relative_to(CORALAI_ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in sorted(files)},
            "package_versions": {name: version(name) for name in ("torch", "taichi", "neat-python", "numpy")},
            "python_version": list(sys.version_info[:3])}


def effective_configuration(config):
    """Use the runner's literal defaults without importing/executing its CLI."""
    tree = ast.parse((CORALAI_ROOT / "experiments/coral_dev/headless_coral.py").read_text())
    defaults = next(ast.literal_eval(node.value) for node in tree.body
                    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "DEFAULT_CONFIG" for t in node.targets))
    unknown = set(config) - set(defaults)
    if unknown:
        raise ValueError(f"Unknown headless settings: {sorted(unknown)}")
    result = defaults | config
    result.pop("output_dir")  # Destination path has no simulation effect.
    return result


def comparable_configuration(config):
    """Compare validated food contents/settings after a runner freezes its assets.

    Keep runnable configurations and historical non-design contracts unchanged.
    A copied filename is storage provenance, not a different environment.
    """
    from copy import deepcopy
    result = deepcopy(effective_configuration(config))
    if (result.get('env_options') or {}).get('food_design'):
        from experiments.coral_dev.food_design import environment_identity
        identity = environment_identity(result)
        result['env_options'] = dict(identity['trail_settings'], food_design=identity)
    return result


def validate_checkpoint_resume(checkpoint_dir, physics_contract):
    """Reject continuation in live code with an unknown/different run contract.

    Historical snapshots keep their own experiment caller. Loading a state for
    analysis is separate from continuing it through today's live entry points.
    """
    path = Path(checkpoint_dir).resolve().parent / "meta.json"
    try:
        metadata = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise ValueError(
            "Cannot verify checkpoint physics contract from run meta.json. "
            "Use the recorded source/runtime for historical continuation.") from error
    if not isinstance(metadata, dict) or metadata.get("physics_contract") != physics_contract:
        raise ValueError(
            "Checkpoint physics contract is missing or incompatible. "
            "Use the recorded source/runtime or frozen snapshot for historical "
            "continuation; a fresh run uses the corrected direction contract.")
    if metadata.get("simulator_provenance") != simulator_fingerprint():
        raise ValueError(
            "Checkpoint simulator source/runtime fingerprint differs from live code. "
            "Use the recorded source/runtime for continuation.")
