#!/usr/bin/env python3
"""Unit tests for the bounded static-spiral food pilot."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TI_CPU_MAX_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for rel in ("external/coralai", "external/coralai/experiments/coral_dev"):
    p = str(ROOT / rel)
    if p not in sys.path:
        sys.path.insert(0, p)

import environments
import resource_geometry
from scripts import spiral_food_pilot as sfp
from scripts.compare_trail_reference import save_json
from scripts.dense_food_reversal import display_rgb
from scripts.render_food_gui_style import ORANGE, outline_pixels, viewer_for_saved_states


class SpiralFoodPilotTest(unittest.TestCase):
    def test_valid_and_invalid_spiral_layouts(self):
        plan = sfp.load_plan()
        spec = dict(plan["resource_layout"])
        resource_geometry.validate_layout(spec)

        bad_specs = [
            {"kind": "spiral", "center": [199.5, 199.5], "inner_radius": 50.0, "outer_radius": 50.0, "turns": 2.5},
            {"kind": "spiral", "center": [199.5, 199.5], "inner_radius": 24.0, "outer_radius": 144.0, "turns": 0.0},
            {"kind": "spiral", "center": [199.5, 199.5], "inner_radius": 24.0, "outer_radius": 144.0},
            {"kind": "spiral", "center": [199.5, 199.5], "inner_radius": 24.0, "outer_radius": 144.0, "turns": 2.5, "extra": 1},
        ]
        for bad in bad_specs:
            with self.assertRaises(ValueError):
                resource_geometry.validate_layout(bad)

        # Overlapping coils must raise cleanly inside rearrange_ribbon
        trail = np.zeros((400, 400), dtype=np.float32)
        prog = np.zeros((400, 400), dtype=np.float32)
        trail[50:60, :300] = 20.0
        prog[50:60, :300] = 1.0
        import torch
        t_t = torch.from_numpy(trail)
        p_t = torch.from_numpy(prog)
        with self.assertRaises(ValueError):
            resource_geometry.rearrange_ribbon(
                t_t,
                p_t,
                {"kind": "spiral", "center": [199.5, 199.5], "inner_radius": 24.0, "outer_radius": 60.0, "turns": 15.0},
            )
        # Out-of-bounds radius must raise cleanly
        with self.assertRaises(ValueError):
            resource_geometry.rearrange_ribbon(
                t_t,
                p_t,
                {"kind": "spiral", "center": [199.5, 199.5], "inner_radius": 24.0, "outer_radius": 220.0, "turns": 2.5},
            )

    def test_verify_spiral_geometry_parity_and_topology(self):
        plan = sfp.load_plan()
        caps, preflight = sfp.verify_spiral_geometry(plan)
        self.assertEqual(preflight["area_spiral"], 7374)
        self.assertEqual(preflight["area_ring"], 7374)
        self.assertEqual(preflight["total_capacity_diff"], 0.0)
        self.assertTrue(preflight["capacity_multiset_exact_equal"])
        self.assertEqual(preflight["foreground_8_components"], [7374])
        self.assertEqual(len(preflight["foreground_4_components"]), 1)
        self.assertEqual(preflight["background_4_component_count"], 1)
        self.assertEqual(preflight["background_8_component_count"], 1)
        self.assertGreaterEqual(preflight["margin_to_border_min"], 50)
        self.assertGreater(preflight["spiral_metadata"]["coil_gap"], 40.0)
        self.assertTrue(preflight["unchanged_ribbon_ring_two_patches_bitwise"])
        self.assertIsNotNone(caps["spiral"])

    def test_compare_fingerprints_allows_only_resource_geometry(self):
        base = {
            "schema_version": 1,
            "python_version": "3.11.18",
            "package_versions": {"torch": "2.7.1"},
            "source_sha256": {
                "experiments/coral_dev/resource_geometry.py": "aaa",
                "experiments/coral_dev/environments.py": "bbb",
                "coralai/environment.py": "ccc",
            },
        }
        only_geom = {
            **base,
            "source_sha256": {
                "experiments/coral_dev/resource_geometry.py": "ddd",
                "experiments/coral_dev/environments.py": "bbb",
                "coralai/environment.py": "ccc",
            },
        }
        ok, reasons, diffs = sfp.compare_fingerprints(base, only_geom)
        self.assertTrue(ok, reasons)
        self.assertEqual(diffs, ["experiments/coral_dev/resource_geometry.py"])

        bad_env = {
            **base,
            "source_sha256": {
                "experiments/coral_dev/resource_geometry.py": "ddd",
                "experiments/coral_dev/environments.py": "eee",
                "coralai/environment.py": "ccc",
            },
        }
        ok_bad, reasons_bad, _ = sfp.compare_fingerprints(base, bad_env)
        self.assertFalse(ok_bad)
        self.assertTrue(any("environments.py" in r for r in reasons_bad))

        bad_pkg = {**only_geom, "package_versions": {"torch": "2.8.0"}}
        ok_pkg, _, _ = sfp.compare_fingerprints(base, bad_pkg)
        self.assertFalse(ok_pkg)

    def test_seed42_gate_blocks_seed43_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            raw = root / "raw"
            sfp.prepare(out, raw)
            self.assertTrue((out / "protocol.json").is_file())
            self.assertTrue((out / "ring_compatibility.json").is_file())
            self.assertEqual(sorted((out / "configs").glob("*.json")), [out / "configs/spiral_seed42.json", out / "configs/spiral_seed43.json"])

            with self.assertRaises(ValueError):
                sfp.prepare(out, root / "raw2")

            launched = []

            def fake_subproc(cmd, **kwargs):
                launched.append(Path(cmd[cmd.index("--config") + 1]).name)
                return mock.Mock(returncode=0)

            with (
                mock.patch.object(sfp.subprocess, "run", side_effect=fake_subproc),
                mock.patch.object(sfp, "validate_run", side_effect=ValueError("synthetic failure on seed 42")),
            ):
                with self.assertRaises(ValueError):
                    sfp.run_all(out)

            self.assertEqual(launched, ["spiral_seed42.json"])
            status = sfp.json.loads((out / "execution_status.json").read_text())
            self.assertEqual(status["spiral_seed42"]["state"], "failed")
            self.assertNotIn("spiral_seed43", status)

    def test_zone_partition_and_dual_view_rendering(self):
        ring_mask = np.zeros((400, 400), dtype=bool)
        spiral_mask = np.zeros((400, 400), dtype=bool)
        ring_mask[100:110, 100:110] = True
        spiral_mask[195:205, 225:235] = True
        zones = sfp.geometric_zones(ring_mask, spiral_mask)
        sp_z = zones["spiral"]
        # Exact partition of 400x400 world
        total_cells = (
            int(sp_z["own_food"].sum())
            + int(sp_z["inner_core"].sum())
            + int(sp_z["intercoil_gap"].sum())
            + int(sp_z["outer_exterior"].sum())
        )
        self.assertEqual(total_cells, 400 * 400)
        self.assertFalse(np.any(sp_z["inner_core"] & sp_z["intercoil_gap"]))
        self.assertFalse(np.any(sp_z["intercoil_gap"] & sp_z["outer_exterior"]))

        occ = np.zeros((400, 400), dtype=bool)
        occ[198:202, 226:230] = True   # inside spiral_mask
        occ[200:202, 200:202] = True   # inside inner_core (r < 24)
        occ[250:255, 250:255] = True   # inside intercoil_gap (r ~ 71)
        occ[10:15, 10:15] = True       # inside outer_exterior
        zm = sfp.zone_metrics(occ, sp_z)
        self.assertEqual(
            zm["in_inner_core"] + zm["in_annular_24_144_nonfood"] + zm["in_outer_144_exterior"],
            zm["in_outside_own_food"],
        )
        self.assertEqual(zm["in_own_food"] + zm["in_outside_own_food"], zm["occupied_cells"])

        # Rendering contract: hidden == raw display_rgb, overlaid differs only along exact perimeter pixels
        planes = np.zeros((3, 400, 400), dtype=np.float32)
        planes[:, occ] = 0.5
        genome = np.where(occ, 7, -1).astype(np.int32)
        pair = {
            "ring": {"planes": planes, "genome": genome, "capacity": ring_mask.astype(np.float32)},
            "spiral": {"planes": planes, "genome": genome, "capacity": spiral_mask.astype(np.float32)},
        }
        scales = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        rendered = sfp.render_panels(pair, scales)
        for layout in ("ring", "spiral"):
            expected_hidden = display_rgb(pair[layout], scales)
            self.assertTrue(np.array_equal(rendered[layout]["hidden"], expected_hidden))
            edges = outline_pixels((pair[layout]["capacity"] > 0).T, sfp.WORLD, 1, 1)
            self.assertTrue(np.all(rendered[layout]["overlaid"][edges] == np.array(ORANGE, dtype=np.uint8)))
            self.assertTrue(np.array_equal(rendered[layout]["overlaid"][~edges], expected_hidden[~edges]))

        frame = sfp.compose_comparison_frame(pair, 42, 0, scales, zones)
        self.assertEqual(frame.size, sfp.FRAME_SIZE)

        # Kernel parity sanity
        viewer = viewer_for_saved_states()
        self.assertLess(sfp.verify_kernel(pair["spiral"], scales, viewer), 1e-6)


if __name__ == "__main__":
    unittest.main()
