"""Regression checks for the ring-motion pilot; no NEAT simulations launched."""
import hashlib
import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from scripts.food_geometry_pilot import substrate
from scripts.ring_motion_pilot import (
    COMMON_UPDATES,
    CONDITIONS,
    DENSE_UPDATES,
    MOVING_UPDATES,
    NEUTRAL,
    ORANGE,
    check_static_compatibility,
    configs_for,
    displacement,
    geom_masks,
    panel_dual_outline,
    prepare,
    read_protocol,
    region_counts,
    run_all,
    verify_ring_motion_geometry,
)
from environments import make_env


class RingMotionPilotTests(unittest.TestCase):
    def test_schedule_and_displacement_match_protocol(self):
        self.assertEqual(COMMON_UPDATES, list(range(0, 1001, 10)))
        self.assertEqual(DENSE_UPDATES, list(range(450, 801, 5)))
        self.assertIn(625, DENSE_UPDATES)
        self.assertNotIn(625, COMMON_UPDATES)
        self.assertEqual(len(MOVING_UPDATES), 136)
        self.assertEqual(displacement("static", 1000), 0)
        self.assertEqual(displacement("continuing", 500), 8)
        self.assertEqual(displacement("continuing", 625), 10)
        self.assertEqual(displacement("continuing", 1000), 16)
        self.assertEqual(displacement("reversing", 500), 8)
        self.assertEqual(displacement("reversing", 624), 8)
        self.assertEqual(displacement("reversing", 625), 6)
        self.assertEqual(displacement("reversing", 750), 4)
        self.assertEqual(displacement("reversing", 875), 2)
        self.assertEqual(displacement("reversing", 1000), 0)

    def test_configs_lock_unrelated_settings(self):
        configs = configs_for(Path("/tmp/ring-motion-test"))
        self.assertEqual(len(configs), 6)
        base = configs["static_seed42"]
        for seed in (42, 43):
            for cond in CONDITIONS:
                cfg = configs[f"{cond}_seed{seed}"]
                self.assertEqual(cfg["seed"], seed)
                self.assertEqual(cfg["steps"], 1000)
                self.assertEqual(cfg["shape"], 400)
                self.assertEqual(cfg["screenshot_interval"], 1000)
                self.assertEqual(cfg["max_screenshots"], 2)
                self.assertEqual(cfg["env_options"]["resource_layout"], base["env_options"]["resource_layout"])
                if cond == "static":
                    self.assertEqual(cfg["env_options"]["shift_interval"], 0)
                    self.assertEqual(cfg["env_options"]["reverse_after_update"], 0)
                elif cond == "continuing":
                    self.assertEqual(cfg["env_options"]["shift_interval"], 125)
                    self.assertEqual(cfg["env_options"]["reverse_after_update"], 0)
                else:
                    self.assertEqual(cfg["env_options"]["shift_interval"], 125)
                    self.assertEqual(cfg["env_options"]["reverse_after_update"], 500)

    def test_ring_translation_preserves_depleted_reserves_without_wrap(self):
        cfg = configs_for(Path("/tmp/ring-motion-test"))["static_seed42"]
        env = make_env("trail", 4, cfg["env_options"])
        sub = substrate()
        env.seed(sub)
        cap = env._capacity.numpy().copy()
        summary = verify_ring_motion_geometry(cfg["env_options"], cap)
        self.assertEqual(summary["static"]["y_bounds_over_1000_updates"], [83, 316])
        self.assertEqual(summary["continuing"]["y_bounds_over_1000_updates"], [83, 332])
        self.assertEqual(summary["reversing"]["y_bounds_over_1000_updates"], [83, 324])
        self.assertEqual(summary["continuing"]["final_displacement_y"], 16)
        self.assertEqual(summary["reversing"]["final_displacement_y"], 0)

    def test_geometric_regions_and_depletion_separation(self):
        init = np.zeros((20, 20), dtype=bool)
        init[5:10, 5:10] = True  # 25 cells
        masks = geom_masks(init, "continuing", 250)  # shift +4y
        self.assertEqual(masks["displacement_y"], 4)
        self.assertEqual(int(masks["initial"].sum()), 25)
        self.assertEqual(int(masks["translated"].sum()), 25)
        self.assertEqual(int(masks["overlap"].sum()), 5)
        self.assertEqual(int(masks["initial_only"].sum()), 20)
        self.assertEqual(int(masks["current_only"].sum()), 20)
        # Depleted cell inside translated ring does not change geometric mask areas
        actual_food = masks["translated"].copy()
        actual_food[5, 9] = False
        occ = np.zeros((20, 20), dtype=bool)
        occ[5:10, 5:9] = True  # 20 cells in initial_only
        occ[5:10, 10:14] = True  # 20 cells in current_only
        rc = region_counts(occ, masks, actual_food)
        self.assertEqual(rc["initial_only_area"], 20)
        self.assertEqual(rc["in_initial_only"], 20)
        self.assertEqual(rc["frac_initial_only"], 1.0)
        self.assertEqual(rc["current_only_area"], 20)
        self.assertEqual(rc["in_current_only"], 20)
        self.assertEqual(rc["actual_food_area"], 24)
        self.assertEqual(rc["in_actual_food"], 20)

        # Zero shift sets initial_only/current_only areas to 0 and empty string fractions
        zero_masks = geom_masks(init, "static", 250)
        rc0 = region_counts(occ, zero_masks, init)
        self.assertEqual(rc0["initial_only_area"], 0)
        self.assertEqual(rc0["frac_initial_only"], "")
        self.assertEqual(rc0["frac_current_only"], "")

    def test_dual_outlines_mark_initial_neutral_and_current_orange_without_crop_edge(self):
        rgb = np.zeros((16, 16, 3), dtype=np.uint8)
        init = np.zeros((16, 16), dtype=bool)
        curr = np.zeros((16, 16), dtype=bool)
        init[2:8, 2:8] = True
        curr[2:8, 8:14] = True
        img, o_init, o_curr = panel_dual_outline(rgb, init, curr, (0, 0, 16, 16), 2, 1, 2)
        arr = np.asarray(img)
        self.assertTrue(o_init.any() and o_curr.any())
        self.assertTrue(np.all(arr[o_curr & ~o_init] == ORANGE))
        self.assertTrue(np.all(arr[o_init] == NEUTRAL))

        # Full-ones mask inside ROI must produce zero outline pixels on crop edges
        full = np.ones((16, 16), dtype=bool)
        _, oi, oc = panel_dual_outline(rgb, full, full, (2, 2, 14, 14), 2, 1, 2)
        self.assertFalse(oi.any())
        self.assertFalse(oc.any())

    def test_static_compatibility_detects_provenance_mismatch(self):
        configs = configs_for(Path("/tmp/ring-motion-test"))
        with tempfile.TemporaryDirectory() as tmp:
            sdir = Path(tmp)
            (sdir / "protocol.json").write_text(json.dumps({"simulator_provenance": {"mismatch": True}, "raw_directory": tmp}))
            res = check_static_compatibility(sdir, configs, np.zeros((400, 400), dtype=np.float32))
            self.assertFalse(res["compatible"])
            self.assertTrue(any("simulator_provenance" in r for r in res["reasons"]))

    def test_existing_directories_protected_and_tamper_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            with self.assertRaises(ValueError):
                prepare(p, p / "raw")
            with patch("scripts.ring_motion_pilot.read_protocol", return_value={"raw_directory": str(p)}), \
                 patch("scripts.ring_motion_pilot.subprocess.run") as launch:
                with self.assertRaises(FileExistsError):
                    run_all(p)
                launch.assert_not_called()

            spec = p / "visual_spec.json"
            spec.write_text("{}")
            (p / "protocol.json").write_text(json.dumps({"input_sha256": {"visual_spec.json": hashlib.sha256(spec.read_bytes()).hexdigest()}}))
            read_protocol(p)
            spec.write_text('{"tampered":true}')
            with self.assertRaisesRegex(ValueError, "Frozen protocol input changed"):
                read_protocol(p)

    def test_seed42_failure_blocks_seed43(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            raw = p / "raw"
            (p / "protocol.json").write_text("{}")
            fake_proto = {"raw_directory": str(raw), "reused_static": True}
            with patch("scripts.ring_motion_pilot.read_protocol", return_value=fake_proto), \
                 patch("scripts.ring_motion_pilot.subprocess.run") as launch, \
                 patch("scripts.ring_motion_pilot.validate_run", side_effect=[ValueError("seed42 failure"), {}]), \
                 patch("scripts.ring_motion_pilot.validate_seed") as gate:
                with self.assertRaisesRegex(ValueError, "Failed runs isolated"):
                    run_all(p)
                self.assertEqual(launch.call_count, 2)
                gate.assert_not_called()
                self.assertFalse((raw / "continuing_seed43").exists())
                status = json.loads((p / "execution_status.json").read_text())
                self.assertEqual(status["continuing_seed42"]["state"], "failed")
                self.assertEqual(status["reversing_seed42"]["state"], "completed")


if __name__ == "__main__":
    unittest.main()
