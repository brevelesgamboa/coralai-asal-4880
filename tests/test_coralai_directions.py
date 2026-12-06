"""Independent movement oracles through the live CoralDev physics pipeline."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import taichi as ti
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "external/coralai"),
                str(ROOT / "external/coralai/experiments/coral_dev"),
                str(ROOT / "external/coralai/coralai/dependencies/PyTorch-NEAT")]

from experiment import CoralDevExperiment


# Explicit (dx, dy, child heading) for forward, left, right at each heading.
# Array coordinates are (x, y), not screen coordinates. No production lookup
# or turn helper supplies this oracle.
DESTINATIONS = (
    ((1, 0, 0), (1, -1, 7), (1, 1, 1)),
    ((1, 1, 1), (1, 0, 0), (0, 1, 2)),
    ((0, 1, 2), (1, 1, 1), (-1, 1, 3)),
    ((-1, 1, 3), (0, 1, 2), (-1, 0, 4)),
    ((-1, 0, 4), (-1, 1, 3), (-1, -1, 5)),
    ((-1, -1, 5), (-1, 0, 4), (0, -1, 6)),
    ((0, -1, 6), (-1, -1, 5), (1, -1, 7)),
    ((1, -1, 7), (0, -1, 6), (1, 0, 0)),
)


class CoralDevDirectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ti.init(arch=ti.cpu, cpu_max_num_threads=1, debug=True)

    def setUp(self):
        self.exp = CoralDevExperiment()
        self.sub = self.exp.make_substrate((9, 9), torch.device("cpu"))
        self.phases = {}
        kernel = torch.tensor(self.exp.kernel)
        self.ev = SimpleNamespace(
            kernel=kernel, dir_kernel=kernel[1:],
            dir_order=torch.tensor(self.exp.dir_order),
            observe_cell_events=lambda phase: self.phases.__setitem__(phase, self.sub.mem.clone()),
        )
        self.clear()

    def clear(self):
        self.sub.mem.zero_()
        self.sub.mem[0, 13] = -1
        self.phases.clear()

    def cell(self, xy, heading, action=1, *, genome=1, energy=1.0, infra=1.0):
        x, y = xy
        self.sub.mem[0, 13, x, y] = genome
        self.sub.mem[0, 12, x, y] = heading
        self.sub.mem[0, 0, x, y] = energy
        self.sub.mem[0, 1, x, y] = infra
        # Raw outputs: explore channels are no/forward/left/right at 4..7.
        # The activation stage raises the no-action value to the mean, so a
        # positive raw directional value still wins and zero selects no action.
        if action:
            self.sub.mem[0, 4 + action, x, y] = 10.0

    def assert_single_claim(self, parent, heading, action):
        self.clear()
        self.cell(parent, heading, action)
        dx, dy, child_heading = DESTINATIONS[heading][action - 1]
        target = ((parent[0] + dx) % 9, (parent[1] + dy) % 9)
        self.exp.run_physics(self.sub, self.ev)
        expected = torch.full((9, 9), -1.0)
        expected[parent] = expected[target] = 1
        torch.testing.assert_close(self.sub.mem[0, 13], expected)
        self.assertEqual(int(self.sub.mem[0, 12, *target]), child_heading)
        self.assertEqual(int(self.sub.mem[0, 12, *parent]), heading)
        self.assertTrue(torch.equal(self.sub.mem[0, 0], torch.zeros(9, 9)))
        expected_infra = torch.zeros(9, 9)
        expected_infra[parent] = 1.0
        expected_infra[target] = 0.9
        torch.testing.assert_close(self.sub.mem[0, 1], expected_infra)
        self.assertAlmostEqual(float(self.sub.mem[0, :2].sum()), 1.9, places=6)

    def test_heading_zero_forward_through_live_caller(self):
        self.assert_single_claim((4, 4), 0, 1)

    def test_all_headings_actions_and_grid_edges_through_live_caller(self):
        for parent in ((4, 4), (0, 0), (8, 8), (0, 8), (8, 0)):
            for heading in range(8):
                for action in (1, 2, 3):
                    with self.subTest(parent=parent, heading=heading, action=action):
                        self.assert_single_claim(parent, heading, action)

    def test_no_action_dead_cells_and_subthreshold_bids_make_no_claim(self):
        for action, energy, genome in ((0, 1.0, 1), (1, 0.099, 1), (1, 1.0, -1)):
            with self.subTest(action=action, energy=energy, genome=genome):
                self.clear()
                self.cell((4, 4), 0, action, energy=energy, genome=genome)
                self.exp.run_physics(self.sub, self.ev)
                self.assertEqual(int((self.sub.mem[0, 13] >= 0).sum()), int(genome >= 0))
                self.assertAlmostEqual(float(self.sub.mem[0, 0].sum()), energy, places=6)
                self.assertAlmostEqual(float(self.sub.mem[0, 1].sum()), 1.0, places=6)

    def test_minimum_bid_is_accepted(self):
        self.cell((4, 4), 0, energy=0.1)
        self.exp.run_physics(self.sub, self.ev)
        self.assertEqual(int(self.sub.mem[0, 13, 5, 4]), 1)
        self.assertAlmostEqual(float(self.sub.mem[0, 0].sum()), 0.0, places=6)
        self.assertAlmostEqual(float(self.sub.mem[0, 1, 5, 4]), 0.09, places=6)

    def test_energy_flow_still_includes_center_and_all_eight_neighbors(self):
        self.sub.mem[0, 1] = 1.0
        self.cell((4, 4), 0, action=0, energy=0.9)
        self.exp.run_physics(self.sub, self.ev)
        expected = torch.zeros(9, 9)
        expected[3:6, 3:6] = 0.1
        torch.testing.assert_close(self.sub.mem[0, 0], expected)
        torch.testing.assert_close(self.sub.mem[0, 1], torch.ones(9, 9))

    def test_competing_bids_charge_winner_once_and_loser_fraction(self):
        self.cell((3, 4), 0, genome=1, energy=1.0)
        self.cell((5, 4), 4, genome=2, energy=0.5)
        self.exp.run_physics(self.sub, self.ev)
        claim = self.phases["colonization"][0]
        self.assertEqual(int(claim[13, 4, 4]), 1)
        self.assertEqual(int(claim[12, 4, 4]), 0)
        self.assertAlmostEqual(float(claim[0, 3, 4]), 0.0, places=6)
        self.assertAlmostEqual(float(claim[0, 5, 4]), 0.4, places=6)
        self.assertAlmostEqual(float(claim[1, 4, 4]), 0.9, places=6)
        # The unchanged energy-flow stage redistributes the loser's remainder
        # between its infrastructure (1) and the target's infrastructure (.9).
        self.assertAlmostEqual(float(self.sub.mem[0, 0, 5, 4]), 0.4 / 1.9, places=6)
        self.assertAlmostEqual(float(self.sub.mem[0, 0, 4, 4]), 0.4 * 0.9 / 1.9, places=6)
        self.assertAlmostEqual(float(self.sub.mem[0, :2].sum()), 3.3, places=6)

    def test_equal_attack_bids_keep_first_perimeter_neighbor(self):
        self.cell((3, 4), 0, genome=1)
        self.cell((5, 4), 4, genome=2)
        self.exp.run_physics(self.sub, self.ev)
        # At target (4,4), (+1,0) is visited before (-1,0). Strict greater-than
        # retains that first bid. This tie rule predates the direction fix.
        claim = self.phases["colonization"][0]
        self.assertEqual(int(claim[13, 4, 4]), 2)
        self.assertEqual(int(claim[12, 4, 4]), 4)
        self.assertAlmostEqual(float(claim[0, 3, 4]), 0.8, places=6)
        self.assertAlmostEqual(float(claim[0, 5, 4]), 0.0, places=6)
        self.assertAlmostEqual(float(self.sub.mem[0, :2].sum()), 3.7, places=6)

    def test_equal_defense_bid_does_not_replace_defender(self):
        self.cell((3, 4), 0, genome=1)
        self.cell((4, 4), 7, action=0, genome=2)
        self.exp.run_physics(self.sub, self.ev)
        claim = self.phases["colonization"][0]
        self.assertEqual(int(claim[13, 4, 4]), 2)
        self.assertEqual(int(claim[12, 4, 4]), 7)
        self.assertAlmostEqual(float(claim[0, 3, 4]), 0.8, places=6)
        self.assertAlmostEqual(float(claim[1].sum()), 2.0, places=6)

    def test_infrastructure_defense_is_preserved(self):
        self.exp.defense_coeff = 0.5
        self.cell((3, 4), 0, genome=1)
        self.cell((4, 4), 2, action=0, genome=2, energy=0.2, infra=2.0)
        self.exp.run_physics(self.sub, self.ev)
        claim = self.phases["colonization"][0]
        self.assertEqual(int(claim[13, 4, 4]), 2)
        self.assertEqual(int(claim[12, 4, 4]), 2)
        self.assertAlmostEqual(float(claim[0, 3, 4]), 0.8, places=6)
        self.assertAlmostEqual(float(claim[1].sum()), 3.0, places=6)

    def test_mutual_attacks_use_preclaim_state(self):
        self.cell((3, 4), 0, genome=1)
        self.cell((4, 4), 4, genome=2, energy=0.5)
        self.exp.run_physics(self.sub, self.ev)
        claim = self.phases["colonization"][0]
        self.assertEqual(int(claim[13, 3, 4]), 1)
        self.assertEqual(int(claim[13, 4, 4]), 1)
        self.assertEqual(int(claim[12, 4, 4]), 0)
        self.assertAlmostEqual(float(claim[0, 3, 4]), 0.0, places=6)
        self.assertAlmostEqual(float(claim[0, 4, 4]), 0.4, places=6)
        self.assertAlmostEqual(float(claim[1, 4, 4]), 1.9, places=6)
        self.assertAlmostEqual(float(self.sub.mem[0, :2].sum()), 3.3, places=6)

    def test_conquered_attacker_still_sends_its_previous_genome(self):
        self.cell((3, 4), 0, genome=1, energy=1.2)
        self.cell((4, 4), 0, genome=2, energy=0.8)
        self.exp.run_physics(self.sub, self.ev)
        self.assertEqual(int(self.sub.mem[0, 13, 4, 4]), 1)
        self.assertEqual(int(self.sub.mem[0, 13, 5, 4]), 2)
        self.assertEqual(int(self.sub.mem[0, 12, 5, 4]), 0)
        self.assertAlmostEqual(float(self.sub.mem[0, 0].sum()), 0.0, places=6)
        self.assertAlmostEqual(float(self.sub.mem[0, 1, 4, 4]), 2.08, places=6)
        self.assertAlmostEqual(float(self.sub.mem[0, 1, 5, 4]), 0.72, places=6)
        self.assertAlmostEqual(float(self.sub.mem[0, :2].sum()), 3.8, places=6)

    def test_real_controller_forward_and_live_physics_preserve_dimensions(self):
        from coralai import evolver
        from scripts.verify_controller_lookup import fixture

        ev = fixture(evolver, n=2)
        ev.substrate = self.sub
        ev.kernel, ev.dir_kernel, ev.dir_order = self.ev.kernel, self.ev.dir_kernel, self.ev.dir_order
        ev.sense_chinds = self.sub.windex[self.exp.sense_chs]
        ev.act_chinds = self.sub.windex[self.exp.act_chs]
        ev.combined_weights = [torch.zeros(1, 10, 24) for _ in range(2)]
        ev.combined_biases = [torch.zeros(1, 10, 1) for _ in range(2)]
        ev.combined_biases[1][0, 3, 0] = 10.0
        ev._invalidate_weight_cache()
        self.cell((4, 4), 0, action=0)
        output = torch.zeros(10, 9, 9)
        evolver.apply_weights_and_biases(
            self.sub.mem, output, ev.sense_chinds, *ev.get_combined_weights(),
            ev.dir_kernel, ev.dir_order, self.sub.ti_indices, ev._get_key_to_local())
        self.sub.mem[0, ev.act_chinds] = output
        self.exp.run_physics(self.sub, ev)
        self.assertEqual(tuple(self.sub.mem.shape), (1, 14, 9, 9))
        self.assertEqual(tuple(ev.get_combined_weights()[0].shape), (2, 1, 10, 24))
        self.assertEqual(int(self.sub.mem[0, 13, 5, 4]), 1)
        self.assertEqual(int(self.sub.mem[0, 12, 5, 4]), 0)


if __name__ == "__main__":
    unittest.main()
