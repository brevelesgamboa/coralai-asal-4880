"""Opt-in passive repeatability observations. No RNG draws or numerical writes."""
import functools
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import sys

import numpy as np
import torch


def array_hash(value):
    value = np.ascontiguousarray(value)
    return hashlib.sha256(str((value.dtype.str, value.shape)).encode() + value.tobytes()).hexdigest()


def object_hash(value):
    return hashlib.sha256(pickle.dumps(value, protocol=4)).hexdigest()


def rng_fingerprints():
    return {"python": object_hash(random.getstate()), "numpy": object_hash(np.random.get_state()),
            "torch": array_hash(torch.get_rng_state().numpy())}


class RepeatabilityTrace:
    """Buffer observations until completion to avoid per-kernel file I/O.

    Reads/copies can affect timing and scheduling. They never set runtime options,
    call a random generator, or change simulation tensors or controller caches.
    """
    def __init__(self, directory, substrate, evolver, env):
        import taichi as ti
        self.directory = Path(directory)
        self.directory.mkdir(exist_ok=False)
        self.substrate, self.evolver, self.env = substrate, evolver, env
        self.update, self.records, self.arrays, self.events = 0, [], {}, []
        cfg = ti.lang.impl.current_cfg()
        names = ("arch", "cpu_max_num_threads", "cpu_block_dim", "default_fp", "default_ip", "fast_math",
                 "random_seed", "debug", "offline_cache", "opt_level", "advanced_optimization")
        self.runtime = {"python": sys.version, "pid": os.getpid(), "byteorder": sys.byteorder,
            "state_device": str(substrate.mem.device), "state_dtype": str(substrate.mem.dtype),
            "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
            "torch_default_dtype": str(torch.get_default_dtype()), "torch_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "torch_float32_matmul_precision": torch.get_float32_matmul_precision(),
            "taichi": {name: str(getattr(cfg, name)) for name in names if hasattr(cfg, name)},
            "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            "environment": {key: os.environ.get(key) for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "PYTHONHASHSEED", "TI_NUM_THREADS", "TI_ARCH", "TI_ENABLE_CUDA", "JAX_PLATFORMS")},
            "python_hash_probe": hash("coralai_repeatability_probe"),
            "taichi_rng": "No ti.random calls in the executed controller/physics kernels; config seed recorded, no Taichi RNG state API used",
            "observer": "read-only copies/fingerprints; buffered until finish; timing/scheduling may be affected; no deterministic settings enabled"}

    def capture(self, phase, *, extra=None, input_hash=None, output_input_hash=None):
        state = self.substrate.mem.detach().cpu().numpy()
        record = {"completed_update": self.update, "phase": phase, "state_sha256": array_hash(state),
                  "channel_sha256": [array_hash(plane) for plane in state[0]], "rng": rng_fingerprints()}
        if input_hash is not None:
            record["input_state_sha256"] = input_hash
        if output_input_hash is not None:
            record["output_initial_sha256"] = output_input_hash
        if extra is not None:
            value = extra.detach().cpu().numpy().copy()
            key = f"u{self.update:07d}_{phase}_output"
            self.arrays[key] = value
            record.update(output_sha256=array_hash(value), output_array=key)
        if self.update <= 4 or phase == "completed":
            key = f"u{self.update:07d}_{phase}_state"
            self.arrays[key] = state.copy()
            record["state_array"] = key
        if phase == "completed":
            resource = self.env.resource_state()
            for name in ("capacity", "last_injection"):
                value = resource[name].detach().cpu().numpy().copy()
                key = f"u{self.update:07d}_{name}"
                self.arrays[key] = value
                record[name + "_sha256"] = array_hash(value)
            record["resource"] = {key: value for key, value in resource.items() if not torch.is_tensor(value)}
            e = self.evolver
            record.update(genome_keys=list(e.genome_keys), genomes_sha256=object_hash(e.genomes),
                ages_sha256=object_hash(e.ages),
                controller_parameters_sha256=object_hash([[array_hash(t.detach().cpu().numpy()) for t in tensors]
                    for tensors in (e.combined_weights, e.combined_biases)]),
                key_to_local_sha256=None if e._key_to_local_cache is None else array_hash(e._key_to_local_cache.cpu().numpy()))
        self.records.append(record)

    def install_physics_taps(self):
        import physics
        for name in ("activate_outputs", "invest_liquidate", "explore_physics", "energy_physics",
                     "flow_energy_up", "distribute_energy", "distribute_infra"):
            original = getattr(physics, name)
            def wrap(function, phase):
                @functools.wraps(function)
                def observe(*args, **kwargs):
                    before = array_hash(self.substrate.mem.detach().cpu().numpy())
                    output = args[1] if phase in ("flow_energy_up", "distribute_energy", "distribute_infra") else None
                    before_output = None if output is None else array_hash(output.detach().cpu().numpy())
                    result = function(*args, **kwargs)
                    self.capture(phase, extra=output, input_hash=before, output_input_hash=before_output)
                    return result
                return observe
            setattr(physics, name, wrap(original, name))
        original_chunk = self.evolver.set_chunk
        def set_chunk(*args, **kwargs):
            self.events.append({"completed_update": self.update, "arguments": [int(v) for v in args], "keyword_arguments": kwargs})
            return original_chunk(*args, **kwargs)
        self.evolver.set_chunk = set_chunk

    def finish(self):
        np.savez_compressed(self.directory / "arrays.npz", **self.arrays)
        (self.directory / "trace.json").write_text(json.dumps({"schema_version": 1, "runtime": self.runtime,
            "records": self.records, "chunk_events": self.events}, indent=2, allow_nan=False) + "\n")
