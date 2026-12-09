"""Opt-in, read-only visual captures; never retain controllers or full checkpoints."""
import hashlib
import json
from pathlib import Path

import numpy as np

CHANNELS = (0, 1, 12)


def array_hash(array):
    array = np.ascontiguousarray(array)
    header = json.dumps([array.dtype.str, list(array.shape)]).encode()
    return hashlib.sha256(header + array.tobytes()).hexdigest()


class VisualRecorder:
    def __init__(self, directory, spec, config):
        self.directory = Path(directory)
        updates = spec.get("updates")
        if (not isinstance(updates, list) or not updates or
                any(type(u) is not int for u in updates) or
                updates != sorted(set(updates)) or updates[0] != 0 or
                updates[-1] != config["steps"] or config.get("resume_from") or
                any(u < 0 or u > config["steps"] for u in updates)):
            raise ValueError("Visual updates must be sorted, unique, include 0/final, and describe a fresh run")
        self.directory.mkdir(exist_ok=False)
        self.updates = set(updates)
        self.config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        self.records = []
        self.metadata = {"spec": spec, "effective_config": config,
                         "config_sha256": self.config_hash, "channels": list(CHANNELS),
                         "orientation": "native x,y; RGB display transposes to y,x",
                         "phase": "after all operations at completed update", "captures": self.records}

    def capture(self, update, state, resource):
        if update not in self.updates:
            return
        if self.records and update <= self.records[-1]["completed_update"]:
            raise ValueError("Duplicate or out-of-order visual capture")
        if resource["completed_update"] != update:
            raise ValueError("Resource/visual embedded timestamp mismatch")
        if state.ndim != 4 or state.shape[:2] != (1, 14) or not np.isfinite(state).all():
            raise ValueError("Require finite full native 14-channel state")
        genome = state[0, 13]
        capacity = np.asarray(resource["capacity"])
        if (capacity.shape != genome.shape or not np.isfinite(capacity).all() or
                np.any(capacity < 0) or not np.array_equal(genome, np.round(genome))):
            raise ValueError("Invalid genome/reserve planes")
        record = {"completed_update": update, "state_sha256": array_hash(state),
                  "capacity_sha256": array_hash(capacity)}
        path = self.directory / f"update_{update:07d}.npz"
        np.savez_compressed(path, completed_update=update, config_sha256=self.config_hash,
                            planes=state[0, list(CHANNELS)], genome=genome.astype(np.int32),
                            capacity=capacity, state_sha256=record["state_sha256"])
        record["file_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.records.append(record)
        (self.directory / "index.json").write_text(json.dumps(self.metadata, indent=2) + "\n")

    def finish(self):
        if {r["completed_update"] for r in self.records} != self.updates:
            raise ValueError("Incomplete visual capture schedule")
