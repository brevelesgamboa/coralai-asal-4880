"""Lightweight recording contracts; importing these does not load the simulator."""

import json
from pathlib import Path

from external.coralai.coralai.provenance import effective_configuration


def expected_captures(steps, capture_interval):
    if steps < 0 or capture_interval <= 0:
        raise ValueError("Require nonnegative steps and a positive capture interval")
    updates = list(range(0, steps + 1, capture_interval))
    if updates[-1] != steps:
        updates.append(steps)
    return updates


def validate_run_identity(run_dir, expected_config):
    """Check recorded completion and both copies of the effective configuration."""
    run_dir = Path(run_dir)
    try:
        config = json.loads((run_dir / "config.json").read_text())
        meta = json.loads((run_dir / "meta.json").read_text())
        if not isinstance(config, dict) or not isinstance(meta, dict):
            raise ValueError("Metadata/config must be JSON objects")
        expected = effective_configuration(expected_config)
        if effective_configuration(config) != expected:
            raise ValueError("effective config mismatch in config.json")
        if not isinstance(meta.get("effective_config"), dict):
            raise ValueError("meta.json requires effective_config")
        if effective_configuration(meta["effective_config"]) != expected:
            raise ValueError("effective config mismatch in meta.json")
        if meta.get("completed_steps") != expected["steps"] or meta.get("start_step") != 0:
            raise ValueError(f"completed_steps/start_step mismatch; expected {expected['steps']} fresh updates")
        if meta.get("seed") != expected["seed"] or meta.get("shape") != [expected["shape"]] * 2:
            raise ValueError("shape or seed mismatch in meta.json")
        if meta.get("resumed_from") is not None or expected.get("resume_from") is not None:
            raise ValueError("Expected a fresh run, not checkpoint restore")
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise ValueError(f"Invalid run records in {run_dir}: {error}") from error
    return meta
