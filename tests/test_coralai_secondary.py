"""Saved-data secondary estimators, content identity and observation semantics."""
import copy
import math
import unittest

import numpy as np

from scripts.coralai_secondary import (MappingUnavailable, aggregate_roles, append_only_mapping,
    controller_counts, controller_signature, mean_complete, registry, resource_entropy, resource_sensitivity, sampled_persistence)


class SecondaryTests(unittest.TestCase):
    def test_uniform_entropy_and_predefined_widths(self):
        # Exactly balanced bins reconstruct Uniform(0,2), whose entropy is 1 bit.
        x = (np.arange(2000) + .5) * 2 / 2000
        for width in [.05, .1, .2]:
            result = resource_entropy(x, width)
            self.assertAlmostEqual(result["positive_smoothed_entropy_bits"], 1., places=12)
            self.assertEqual(result["zero_fraction"], 0.)

    def test_exponential_known_entropy_with_deterministic_quantiles(self):
        # Exp(rate=1): true entropy = 1/ln(2); no sampled RNG or jitter.
        x = -np.log1p(-(np.arange(200000) + .5) / 200000)
        h = resource_entropy(x, .1)["positive_smoothed_entropy_bits"]
        q = math.exp(-.1)
        exact_smoothed = -math.log2(1 - q) - q / (1 - q) * math.log2(q) + math.log2(.1)
        self.assertAlmostEqual(h, exact_smoothed, delta=.001)
        self.assertAlmostEqual(h, 1 / math.log(2), delta=.002)

    def test_zero_mixture_positive_atoms_and_empty_scope(self):
        positive = (np.arange(2000) + .5) * 2 / 2000
        result = resource_entropy(np.r_[np.zeros(2000), positive], .1)
        self.assertEqual(result["zero_fraction"], .5)
        self.assertAlmostEqual(result["mixed_reference_entropy_bits"], 1.5)
        point = resource_entropy([1, 1, 1], .1)
        self.assertTrue(point["degenerate_positive"])
        self.assertEqual(point["positive_tied_fraction"], 1.)
        self.assertAlmostEqual(point["positive_smoothed_entropy_bits"], math.log2(.1))
        zeros = resource_entropy([0, 0], .1)
        self.assertEqual(zeros["mixed_reference_entropy_bits"], 0.)
        self.assertIsNone(zeros["positive_smoothed_entropy_bits"])
        empty = resource_entropy([], .1)
        self.assertEqual(empty["status"], "empty_scope")
        self.assertIsNone(empty["mixed_reference_entropy_bits"])
        for x in [[-1], [float("nan")], [float("inf")]]:
            with self.assertRaises(ValueError):
                resource_entropy(x, .1)

    def signatures(self):
        architecture = {"n_inputs": 2, "n_outputs": 1, "activation": "identity"}
        a = controller_signature([[1, 2]], [0], architecture)
        b = controller_signature([[3, 4]], [.5], architecture)
        return architecture, a, b

    def test_numeric_shape_architecture_and_signed_zero_canonicalization(self):
        architecture, expected, _ = self.signatures()
        actual = controller_signature(np.array([[[1., 2.]]], dtype=">f4"), np.array([[[-0.]]]), architecture)
        self.assertEqual(actual, expected)
        self.assertNotEqual(expected, controller_signature([[1, 2]], [0], dict(architecture, activation="tanh")))
        self.assertNotEqual(expected, controller_signature([[1, 2]], [1], architecture))
        with self.assertRaises(ValueError):
            controller_signature([[1., 2.]], [.1], architecture)  # Float64 .1 is not deployed float32.
        with self.assertRaises(ValueError):
            controller_signature([[float("nan"), 2]], [0], architecture)

    def test_bijective_relabeling_registry_reordering_and_duplicate_ids(self):
        _, a, b = self.signatures()
        expected, diversity = controller_counts([[0, 0, 1, -1]], {0: a, 1: b})
        relabeled, _ = controller_counts([[9, 9, 7, -1]], {7: b, 9: a})
        compacted, _ = controller_counts([[1, 1, 0, -1]], {0: b, 1: a})
        duplicate, duplicate_diversity = controller_counts([[0, 1, 2, -1]], {0: a, 1: a, 2: b})
        self.assertEqual(expected, {a: 2, b: 1})
        self.assertEqual(expected, relabeled)
        self.assertEqual(expected, compacted)
        self.assertEqual(expected, duplicate)
        self.assertEqual(duplicate_diversity["duplicate_id_excess"], 1)
        self.assertAlmostEqual(diversity["controller_shannon_bits"], -(2/3)*math.log2(2/3) - (1/3)*math.log2(1/3))
        architecture = {"n_inputs": 2, "n_outputs": 1, "activation": "identity"}
        # Build the reordered map from an actual compacted checkpoint registry.
        compacted_population = {"genome_id_semantics":"local_index", "genome_keys":[0,1],
            "genomes":["B","A"], "weights":[[[3,4]],[[1,2]]], "biases":[[.5],[0]]}
        actual_mapping = registry(compacted_population, architecture)
        actual_counts, _ = controller_counts([[1,1,0,-1]], actual_mapping)
        self.assertEqual(expected, actual_counts)

    def test_disappearance_recurrence_and_missing_observations(self):
        summary, rows = sampled_persistence([0, 20, 40, 60], [{"A": 2}, {}, {"A": 1}, {"A": 3}])
        self.assertEqual(rows[0]["occupied_counts"], [2, 0, 1, 3])
        self.assertEqual(rows[0]["present_updates"], [0, 40, 60])
        self.assertEqual(rows[0]["recurrences"], 1)
        self.assertEqual([s["capture_count"] for s in rows[0]["observed_presence_spans"]], [1, 2])
        self.assertEqual(summary["first_to_final_content_retention_fraction"], 1.)
        self.assertEqual(summary["first_all_samples_retention_fraction"], 0.)
        missing, details = sampled_persistence([0, 20, 40], [{"A": 1}, None, {"A": 1}])
        self.assertEqual(missing["status"], "missing_mapping")
        self.assertEqual(details, [])

    def test_empty_world_and_missing_or_inconsistent_registry(self):
        architecture, a, _ = self.signatures()
        counts, diversity = controller_counts([[-1, -1]], {})
        self.assertEqual(counts, {})
        self.assertEqual(diversity["controller_shannon_bits"], 0.)
        self.assertEqual(diversity["effective_controllers"], 0.)
        summary, _ = sampled_persistence([0,20], [{},{}])
        self.assertIsNone(summary["first_all_samples_retention_fraction"])
        self.assertIsNone(summary["mean_adjacent_content_jaccard"])
        for mapping in [None, {}, {9: a}]:
            with self.assertRaises(MappingUnavailable):
                controller_counts([[0]], mapping)
        with self.assertRaises(MappingUnavailable):
            registry({}, architecture)
        pop = {"genome_id_semantics": "local_index", "genome_keys": [1], "weights": [[[1,2]]], "biases": [[0]], "genomes": [0]}
        with self.assertRaises(MappingUnavailable):
            registry(pop, architecture)

    def test_registry_prefix_proof_rejects_compaction_or_overwrite(self):
        config = {"steps":200,"radiate_interval":50,"cleanup_interval":1000,"emergency_pop_cap":1000}
        pops = {u: {"timestep":u,"time_last_cull":0} for u in [0,200]}
        maps = {0:{i:str(i) for i in range(50)},200:{i:str(i) for i in range(55)}}
        logs = [{"step":u-1,"n_genomes":50 if u<51 else 55} for u in range(1,201)]
        result = append_only_mapping(config,pops,maps,logs)
        self.assertEqual(len(result[40]),50)
        self.assertEqual(len(result[60]),55)
        bad = copy.deepcopy(logs)
        bad[110]["n_genomes"] = 54
        with self.assertRaises(MappingUnavailable):
            append_only_mapping(config,pops,maps,bad)
        maps[200][0] = "changed"
        with self.assertRaises(MappingUnavailable):
            append_only_mapping(config,pops,maps,logs)

    def test_replicates_are_averaged_within_three_seeds_and_archive_equal_weight(self):
        roles, values, next_id = [], {}, 0
        for role, level in [("reference:baseline",0),("reference:handmade",1),("supervised",1),
                            *[(f"illumination:{i}",i) for i in range(5)]]:
            ids=[]
            for seed in range(3):
                ids.append([next_id,next_id+1])
                values[next_id]={"metric":level}
                values[next_id+1]={"metric":level+2}
                next_id+=2
            roles.append({"role":role,"execution_ids_by_seed":ids})
        seeds,within,paired,summary=aggregate_roles(roles,values,["metric"])
        entry=next(r for r in summary if r["role"]=="illumination:all_entries_mean" and r["reference"]=="reference:baseline")
        self.assertEqual(entry["mean_difference"],2.)
        self.assertEqual(entry["available_seed_pairs"],3)
        self.assertEqual(entry["sample_std_difference"],0.)
        self.assertEqual(within[0]["second_minus_first"],2)
        self.assertIsNone(mean_complete([1,None,2]))

    def test_sensitivity_retains_both_entropy_definitions_and_every_fixed_width(self):
        summary=[]
        for measure in ['mixed_reference_entropy_bits','positive_smoothed_entropy_bits']:
            for width,delta in [(.05,-1),(.1,2),(.2,3)]:
                summary.append({'role':'fixture','reference':'reference:handmade',
                    'metric':f'late.energy.all_grid.h{width:g}.{measure}', 'mean_difference':delta,
                    **{f'difference_seed_{seed}':delta for seed in [610001,610002,610003]}})
        results=resource_sensitivity(summary)
        self.assertEqual(len(results),2)
        for row in results:
            self.assertEqual(row['widths'],[.05,.1,.2])
            self.assertEqual(row['mean_differences'],[-1,2,3])
            self.assertEqual(row['seed_sign_changes_across_widths'],3)
        with self.assertRaises(ValueError):
            sampled_persistence([],[])


if __name__ == "__main__":
    unittest.main()
