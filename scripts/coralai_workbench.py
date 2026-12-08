"""GUI data and process controls. Importing this module never starts a simulator."""
from copy import deepcopy
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import uuid
from scripts.coralai_portability import resolve_interpreter
from external.coralai.coralai.process_control import launch_owned, stop_owned, release_process

ROOT = Path(__file__).resolve().parents[1]
CORAL = ROOT / "external/coralai"
STUDY = ROOT / "results/week14/shared_three_mode_study_20261205"
SECONDARY = ROOT / "results/week14/shared_three_mode_secondary_20261206"
ORIGINAL_ARCHIVE = ROOT / "results/week14/original_coralai_illumination_smoke_20261205"
RAW = ROOT / ".cache/coralai_gui"
TERMINAL = {"completed", "interrupted", "failed"}
MEASUREMENTS = {
    "Controller diversity (bits)": ("late.controller_shannon_bits",
        "Shannon entropy of occupied controller contents, not local IDs."),
    "Sampled content persistence": ("persistence.late.first_all_samples_retention_fraction",
        "Fraction present at update 100 and every 20-update capture through 200; not ancestry or continuous survival."),
    "Smoothed energy entropy (bits)": ("late.energy.all_grid.h0.1.mixed_reference_entropy_bits",
        "Whole grid, zero atom plus positive uniform bins of width 0.1 native units. Sensitive to smoothing."),
    "Smoothed infra entropy (bits)": ("late.infrastructure.all_grid.h0.1.mixed_reference_entropy_bits",
        "Same declared smoothing for infrastructure; marginal resources, not spatial organization."),
}


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def configuration(value):
    """Expand the actual headless defaults without importing its CLI or Taichi."""
    import ast
    tree = ast.parse((CORAL / "experiments/coral_dev/headless_coral.py").read_text())
    defaults = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == "DEFAULT_CONFIG" for t in n.targets))
    value = deepcopy(value)
    # Historical destinations are storage provenance, never a new execution target.
    value.pop("output_dir", None)
    unknown = set(value) - set(defaults)
    if unknown:
        raise ValueError(f"Unsupported settings: {sorted(unknown)}")
    result = defaults | value
    result.pop("output_dir")
    for key in ("steps", "shape", "screenshot_interval", "log_interval", "radiate_interval", "cleanup_interval"):
        if type(result[key]) is not int or result[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if type(result["seed"]) is not int or not 0 <= result["seed"] < 2**32:
        raise ValueError("Seed must be an integer from 0 to 4294967295")
    if type(result["mutation_enabled"]) is not bool:
        raise ValueError("Mutation must be enabled or disabled")
    if result["backend"] != "cpu" or result["device"] != "cpu":
        raise ValueError("This GUI slice supports original Coralai on CPU only")
    if result["resume_from"]:
        raise ValueError("Run settings create a fresh execution; checkpoint resume is separate")
    if result["env"] != "trail":
        raise ValueError("This GUI slice supports the recorded trail food configurations")
    from external.coralai.experiments.coral_dev.food_design import validate_config
    validate_config(result)
    return result


def validate_shape_for_config(config, shape):
    """Validate editable world grid size against any active native-geometry resource layout."""
    if type(shape) is not int or not 32 <= shape <= 512:
        raise ValueError("Grid size must be an integer from 32 to 512")
    from external.coralai.experiments.coral_dev.food_design import validate_config
    validate_config(config | {"shape": shape})
    layout = (config.get("env_options") or {}).get("resource_layout")
    if layout is not None and shape != 400:
        raise ValueError("Food-geometry presets require their native 400x400 world; load Baseline or Handmade for custom grid sizes")
    return shape


@dataclass
class Preset:
    label: str
    config: dict
    provenance: dict
    logical_id: str | None = None
    role: str | None = None


class Catalog:
    def __init__(self, study=STUDY, secondary=SECONDARY):
        self.study, self.secondary = Path(study), Path(secondary)
        self.contract = read_json(self.study / "evaluation_contract.json")
        self.source_revision = read_json(self.study / "meta.json")["source"]["git_head"]
        self.exports = read_json(self.study / "export/export.json")["entries"]
        selections = read_json(self.study / "selections.json")
        self.presets = []

        def add(label, logical, role):
            path = self.study / "candidates" / f"{logical}.json"
            self.presets.append(Preset(label, configuration(read_json(path)["config"]),
                {"configuration_source": path.relative_to(ROOT).as_posix(), "sha256": digest(path),
                 "recorded_physics": self.contract["physics_contract"],
                 "recorded_source_revision": self.source_revision,
                 "recorded_scoring_renderer": self.contract["renderer"]["name"]}, logical, role))

        add("Baseline", "reference_baseline", "reference:baseline")
        add("Handmade", "reference_handmade", "reference:handmade")
        supervised = selections["supervised_o0"]["retained_logical_ids"]
        if supervised != ["reference_handmade"]:
            raise ValueError("Recorded supervised selection changed; review its GUI label")
        add("Supervised selection = handmade", supervised[0], "supervised")
        for logical in selections["temporal_novelty_o0"]["retained_logical_ids"]:
            add("Temporal-novelty selection", logical, "temporal_novelty")
        archive = selections["illumination_o0"]
        for candidate_id, logical in zip(archive["retained_ids"], archive["retained_logical_ids"], strict=True):
            add(f"Archive {candidate_id}", logical, f"illumination:{candidate_id}")
        # Full recorded configurations retain their native 400x400 geometry.
        for name, directory, stem in [
            ("Food: ribbon", "food_geometry_pilot_20261202", "ribbon"),
            ("Food: ring", "food_geometry_pilot_20261202", "ring"),
            ("Food: two patches", "food_geometry_pilot_20261202", "two_patches"),
            ("Food: spiral", "spiral_food_pilot_20261202", "spiral"),
        ]:
            path = ROOT / "results/week14" / directory / "analysis" / f"{stem}_seed42_config.json"
            meta = read_json(path.with_name(f"{stem}_seed42_meta.json"))
            self.presets.append(Preset(name + " (400x400)", configuration(read_json(path)),
                {"configuration_source": path.relative_to(ROOT).as_posix(), "sha256": digest(path),
                 "recorded_physics": meta.get("physics_contract", "not recorded; see source fingerprint"),
                 "recorded_simulator_provenance": meta["simulator_provenance"],
                 "interpretation": "Historical food settings, new execution uses current corrected physics"}))
        original = read_json(ORIGINAL_ARCHIVE / "meta.json")
        for candidate_id in read_json(ORIGINAL_ARCHIVE / "archive.json")["retained_ids"]:
            path = ORIGINAL_ARCHIVE / f"candidates/{candidate_id:06d}/candidate.json"
            self.presets.append(Preset(f"Original smoke archive {candidate_id:06d}",
                configuration(read_json(path)["config"]),
                {"configuration_source": path.relative_to(ROOT).as_posix(), "sha256": digest(path),
                 "recorded_physics": original["physics_contract"],
                 "recorded_source_revision": original["source"]["git_head"],
                 "recorded_scoring_renderer": original["renderer"]["name"]}, f"smoke:{candidate_id:06d}"))

    def previews(self, preset):
        if not preset.logical_id:
            return []
        if preset.logical_id.startswith("smoke:"):
            candidate_id = int(preset.logical_id.split(":")[1])
            path = f"candidates/{candidate_id:06d}/preview.png"
            manifest = read_json(ORIGINAL_ARCHIVE / "manifest.json")
            return [{"execution_id": candidate_id, "simulation_seed": preset.config["seed"],
                     "execution_replicate_id": 0, "path": path, "sha256": manifest[path],
                     "study_directory": str(ORIGINAL_ARCHIVE)}]
        matches = [e for e in self.exports if e["logical_id"] == "confirm_" + preset.logical_id]
        return list({e["execution_id"]: e for e in matches}.values())

    def artifact(self, entry):
        base = Path(entry.get("study_directory", self.study)).resolve()
        if base not in {self.study.resolve(), ORIGINAL_ARCHIVE.resolve()}:
            raise ValueError("Unknown recorded study")
        path = (base / entry["path"]).resolve()
        if not path.is_relative_to(base) or digest(path) != entry["sha256"]:
            raise ValueError("Recorded preview path or hash mismatch")
        return path

    def measurements(self, preset):
        if not preset.role:
            return {}
        with (self.secondary / "seed_means.csv").open() as file:
            rows = [r for r in csv.DictReader(file) if r["role"] == preset.role]
        return {label: (sum(float(r[key]) for r in rows) / len(rows) if rows else None)
                for label, (key, _) in MEASUREMENTS.items()}

    def atlas(self, original=False):
        base = ORIGINAL_ARCHIVE if original else self.study
        path = base / ("export/gallery.png" if original else "export/confirmation_gallery.png")
        manifest = read_json(base / "manifest.json")
        # The atlas is an existing saved export, never regenerated in the GUI.
        relative = path.relative_to(base).as_posix()
        if original:
            # This historical gallery was exported after its study manifest.
            # Preserve that evidence; individual previews remain hash checked.
            if not path.is_file():
                raise ValueError("Original saved gallery is missing")
            return path
        expected = manifest[relative]
        if digest(path) != expected:
            raise ValueError("Recorded atlas hash mismatch")
        return path


class Workbench:
    """Pending settings are separate from the immutable effective config of a job."""
    def __init__(self, catalog=None, storage=RAW, popen=subprocess.Popen):
        self.catalog = catalog or Catalog()
        self.storage, self.popen = Path(storage), popen
        self.process = self.job = self.effective = None
        self.pending = deepcopy(self.catalog.presets[1].config)
        self.provenance = deepcopy(self.catalog.presets[1].provenance)
        self._log = None
        self.stop_requested = False

    def load(self, preset):
        self.pending = deepcopy(preset.config)
        self.provenance = deepcopy(preset.provenance)

    def status(self):
        if self.job is None:
            return {"status": "ready", "completed_updates": 0}
        path = self.job / "control/status.json"
        result = read_json(path) if path.exists() else {"status": "starting", "completed_updates": 0}
        if self.process is None:return result
        exit_code = self.process.poll()
        if exit_code is not None and (result["status"] not in TERMINAL or
                                      (exit_code != 0 and result["status"] == "completed")):
            result.update(status="interrupted" if self.stop_requested and result["status"] != "completed" else "failed", exit_code=exit_code,
                          detail="Worker exited before finalization; inspect worker.log and retained artifacts")
            atomic_json(path, result)
            meta_path = self.job / "run/meta.json"
            if meta_path.exists():
                try:
                    meta = read_json(meta_path)
                except json.JSONDecodeError:
                    meta = None  # Preserve a partial startup write for diagnosis.
                if isinstance(meta, dict):
                    meta.update(status=result["status"], completed_steps=result["completed_updates"],
                                finalization_incomplete=True, worker_exit_code=exit_code)
                    atomic_json(meta_path, meta)
        if exit_code is not None and self._log is not None:
            self._log.close()
            self._log = None
        if exit_code is not None:release_process(self.process)
        return result

    @property
    def active(self):
        return self.process is not None and self.process.poll() is None

    def start(self, paused=False):
        if self.active:
            raise ValueError("Stop or finish the current execution before starting another")
        self.effective = configuration(self.pending)
        self.storage.mkdir(parents=True, exist_ok=True)
        identity = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex
        self.job = self.storage / identity
        self.job.mkdir()
        (self.job / "control").mkdir()
        reference = self.effective['env_options'].get('food_design')
        if reference is not None:
            from external.coralai.experiments.coral_dev.food_design import load_design, save_design
            design = load_design(reference)
            design.settings.update({k: v for k, v in self.effective['env_options'].items() if k != 'food_design'})
            frozen = save_design(design, self.job / 'environment')
            self.effective['env_options']['food_design'] = frozen
        atomic_json(self.job / "config.json", self.effective)
        atomic_json(self.job / "launch.json", {"execution_id": identity, "purpose": "GUI exploratory execution",
                    "owner_pid": os.getpid(),
                    "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                    "preset_provenance": self.provenance,
                    "interface_source_sha256": {p.relative_to(ROOT).as_posix(): digest(p) for p in
                        [Path(__file__), ROOT / "scripts/coralai_gui.py", CORAL / "experiments/coral_dev/workbench.py",
                         ROOT / "scripts/coralai_gui_controls.py", ROOT / "scripts/coralai_atlas.py",
                         ROOT / "scripts/coralai_atlas_jobs.py", ROOT / "scripts/coralai_desktop.py",
                         ROOT / "scripts/coralai_gui_display.py", ROOT / "scripts/coralai_gui_search.py",
                         ROOT / "scripts/coralai_rendering.py", ROOT / "scripts/coralai_world_view.py",
                         ROOT / "scripts/coralai_world_view_ui.py", ROOT / "configs/shared_three_mode/secondary_measurements.json",
                         ROOT / "scripts/coralai_gui_fonts.py", ROOT / "scripts/coralai_food_editor.py",
                         ROOT / "scripts/coralai_food_designs.py", ROOT / "scripts/coralai_comparison.py",
                         ROOT / "scripts/coralai_comparison_ui.py", ROOT / "scripts/coralai_exports.py",
                         ROOT / "configs/coralai_gui_profiles.json", ROOT / "scripts/coralai_portability.py",
                         CORAL / "coralai/process_control.py"]},
                    "reproducibility": "New simulation; parallel numerical execution can change trajectories"})
        self.stop_requested = False
        self.command("pause" if paused else "resume")
        command = [resolve_interpreter(), str(CORAL / "experiments/coral_dev/headless_coral.py"),
                   "--config", str(self.job / "config.json"), "--output-dir", str(self.job / "run"),
                   "--interactive-control", str(self.job / "control")]
        self._log = (self.job / "worker.log").open("w")
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(CORAL) + os.pathsep + environment.get("PYTHONPATH", "")
        self.process = None
        try:
            self.process = launch_owned(command, popen=self.popen, cwd=self.job, env=environment,
                                      stdout=self._log, stderr=subprocess.STDOUT)
        except Exception as error:
            self._log.close()
            self._log = None
            atomic_json(self.job / "control/status.json", {"status": "failed", "completed_updates": 0,
                "error": str(error), "detail": "Worker launch failed; inputs and worker.log were retained"})
            raise
        return self.job

    def command(self, action):
        if action not in {"pause", "resume", "stop"}:
            raise ValueError(action)
        if self.job is not None:
            if action == "stop":
                self.stop_requested = True
            atomic_json(self.job / "control/request.json", {"action": action})

    def save_config(self):
        self.storage.mkdir(parents=True, exist_ok=True)
        path = self.storage / f"settings_{uuid.uuid4().hex}.json"
        atomic_json(path, configuration(self.pending))
        atomic_json(path.with_suffix(".provenance.json"), self.provenance)
        return path

    def close(self):
        self.command("stop")
        if self.active:
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                stop_owned(self.process, timeout=5)
        return self.status()

    def export_png(self, image=None, recorded=None, scoring=False, frame_update=None, mode=None, path=None, execution_id=None):
        """Copy an identified recorded PNG or reuse the existing state exporter."""
        self.storage.mkdir(parents=True, exist_ok=True)
        path = Path(path) if path is not None else self.storage / f"export_{uuid.uuid4().hex}.png"
        if path.exists() or path.with_suffix(".json").exists():raise ValueError("Export destination already exists")
        path.parent.mkdir(parents=True,exist_ok=True)
        if recorded is not None:
            shutil.copyfile(recorded, path)
            provenance = {"operation": "copy saved artifact", "source": str(recorded), "source_sha256": digest(recorded)}
        else:
            from scripts.coralai_rendering import (render_rotation_rgb, render_colony_hsv_rgb,
                                                   render_scoring_state, rgb_image,
                                                   OCCUPANCY, ROTATION_RGB, COLONY_HSV_RGB)
            if image is None:
                raise ValueError("No live state is available")
            effective_mode = mode or ("scoring" if scoring else "rotation")
            if effective_mode == "scoring":
                out = rgb_image(render_scoring_state(image))
                renderer_name = OCCUPANCY
            elif effective_mode == "hsv":
                out = render_colony_hsv_rgb(image)
                renderer_name = COLONY_HSV_RGB
            else:
                out = render_rotation_rgb(image)
                renderer_name = ROTATION_RGB
            out.save(path)
            provenance = {"operation": "export current saved live state", "execution_id": execution_id or self.job.name,
                          "completed_updates": frame_update, "renderer": renderer_name}
        atomic_json(path.with_suffix(".json"), provenance | {"sha256": digest(path)})
        return path

    def recent_runs(self, limit=12):
        """Return newest GUI simulation directories stored under self.storage."""
        if not self.storage.is_dir():
            return []
        runs = []
        candidates = sorted((p for p in self.storage.iterdir() if p.is_dir() and (p / "config.json").is_file()),
                            key=lambda p: p.name, reverse=True)
        for directory in candidates:
            if len(runs) >= limit:
                break
            try:
                config = read_json(directory / "config.json")
                status = read_json(directory / "control/status.json") if (directory / "control/status.json").is_file() else {}
                launch = read_json(directory / "launch.json") if (directory / "launch.json").is_file() else {}
            except (json.JSONDecodeError, OSError):
                continue
            screenshots = sorted((directory / "run/screenshots").glob("step_*.png")) if (directory / "run/screenshots").is_dir() else []
            live_pt = directory / "control/live_state.pt"
            source_info = launch.get("preset_provenance") or {}
            runs.append({
                "directory": directory,
                "execution_id": launch.get("execution_id", directory.name),
                "seed": config.get("seed"),
                "shape": config.get("shape"),
                "steps": config.get("steps"),
                "status": status.get("status", "unknown"),
                "completed_updates": status.get("completed_updates", 0),
                "config": config,
                "source": source_info.get("configuration_source", ""),
                "live_state": live_pt if live_pt.is_file() else None,
                "final_screenshot": screenshots[-1] if screenshots else None,
            })
        return runs
