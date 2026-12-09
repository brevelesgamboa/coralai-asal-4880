"""Pure geometry/resource tests; no NEAT simulations are launched."""
import copy
import hashlib
import json
import random
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts.food_geometry_pilot import (substrate,configs_for,validate_initial,measurement,
                                         LAYOUTS,UPDATES,read_protocol,run_all)
from environments import TrailEnvironment,make_env
from resource_geometry import components,validate_layout

SPECS={
    'ring':{'kind':'ring','center':[199.5,199.5],'radius':112.0},
    'two_patches':{'kind':'two_patches','centers':[[119.5,199.5],[279.5,199.5]]},
}


def envs():
    result={}
    for name in LAYOUTS:
        env=TrailEnvironment(4,resource_layout=SPECS.get(name));s=substrate();env.seed(s)
        result[name]=(env,s)
    return result


class GeometryTests(unittest.TestCase):
    def test_default_ribbon_matches_frozen_native_hashes(self):
        env=TrailEnvironment();s=substrate();env.seed(s)
        trail,progress=env._build_trail(400,400,s.torch_device)
        for array,digest in [(trail.numpy(),'6a4e615a6be837f349aed0198e087d85cf4c747ff841229811f6d77e11cdde87'),
                             (progress.numpy(),'0d1e750c189154ede031f26789c7564e341aaf84d3d5e93de716258782b924df'),
                             (env._capacity.numpy(),'0ce0ff093495b5ce05f717514e8c3b8a44934b4f15ca7602c3c3dfaf81afc1b4')]:
            self.assertEqual(hashlib.sha256(array.tobytes()).hexdigest(),digest)
        self.assertNotIn('resource_layout',env.to_dict());self.assertNotIn('layout_metadata',env.to_dict())

    def test_ring_has_one_component_and_one_hole_and_patches_are_separated(self):
        values=envs()
        for name,(env,_) in values.items():
            mask=env._capacity.numpy()>0
            self.assertEqual(int(mask.sum()),7374)
            self.assertFalse(mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any())
            if name=='ring':
                self.assertEqual(components(mask),[7374]);self.assertEqual(len(components(~mask)),2)
            if name=='two_patches':self.assertEqual(components(mask),[3687,3687])

    def test_complete_capacity_distribution_matches_without_normalization(self):
        values=envs();original=values['ribbon'][0]._capacity.numpy();baseline=np.sort(original[original>0])
        for env,_ in values.values():
            capacity=env._capacity.numpy();np.testing.assert_array_equal(np.sort(capacity[capacity>0]),baseline)
            self.assertAlmostEqual(float(capacity.sum(dtype=np.float64)),294956.1356315613,places=7)

    def test_masks_deterministic_without_consuming_rng(self):
        before=random.getstate();np_before=np.random.get_state();torch_before=torch.get_rng_state()
        a=envs();b=envs()
        for name in LAYOUTS:np.testing.assert_array_equal(a[name][0]._capacity.numpy(),b[name][0]._capacity.numpy())
        self.assertEqual(before,random.getstate());np.testing.assert_array_equal(np_before[1],np.random.get_state()[1]);self.assertEqual(np_before[2:],np.random.get_state()[2:])
        self.assertTrue(torch.equal(torch_before,torch.get_rng_state()))

    def test_initial_channels_differ_only_by_documented_food_rules(self):
        values=envs();states={n:s.mem.numpy() for n,(_,s) in values.items()};masks={n:e._capacity.numpy()>0 for n,(e,_) in values.items()}
        validate_initial(states,masks)
        states['ring']=states['ring'].copy();states['ring'][0,12,0,0]=1
        with self.assertRaisesRegex(ValueError,'Non-food'):validate_initial(states,masks)

    def test_same_release_depletion_and_supply_budget(self):
        values=envs()
        initial={n:e._capacity.clone() for n,(e,_) in values.items()}
        for _ in range(25):
            for env,s in values.values():env.step(s)
        requested=[]
        for name,(env,s) in values.items():
            r=env.resource_state();requested.append(r['cumulative_requested'])
            self.assertEqual(r['completed_update'],25)
            self.assertLess(abs(r['cumulative_requested']-7374*.02*25),.002)
            expected=initial[name].numpy().copy()
            for _ in range(25):
                expected-=np.minimum(expected,np.float32(.02))
                np.maximum(expected,np.float32(0),out=expected)
            np.testing.assert_array_equal(env._capacity.numpy(),expected)
            # Preserve the established float32 machinery, including its measured residual.
            subtraction_bound=float(np.spacing(initial[name].numpy())[initial[name].numpy()>0].sum(dtype=np.float64))*.5*25
            self.assertLessEqual(abs(env._initial_capacity-r['remaining_capacity']-r['cumulative_requested']),subtraction_bound)
            addition_bound=float(np.spacing(np.float32(s.mem[0,0].max())))*.5*7374*25
            self.assertLessEqual(abs(r['cumulative_delivered']-r['cumulative_requested']),addition_bound)
            self.assertTrue(torch.all(env._capacity<=initial[name]))
        self.assertLess(max(requested)-min(requested),1e-8)

    def test_invalid_overlapping_and_out_of_bounds_masks_fail(self):
        for spec in ({'kind':'ring','center':[1,2],'radius':True},{'kind':'ring','center':[1,float('nan')],'radius':10},
                     {'kind':'unknown'},{'kind':'two_patches','centers':[[1,2]]}):
            with self.assertRaises(ValueError):validate_layout(spec)
        for spec in ({'kind':'ring','center':[199.5,199.5],'radius':1000},
                     {'kind':'two_patches','centers':[[199.5,199.5],[199.5,199.5]]}):
            with self.assertRaises(ValueError):TrailEnvironment(resource_layout=spec).seed(substrate())

    def test_scope_is_six_static_runs_with_common_recording_schedule(self):
        configs=configs_for(Path('/tmp/food-geometry-test'))
        self.assertEqual(len(configs),6);self.assertEqual(UPDATES,list(range(0,1001,10)))
        for c in configs.values():
            self.assertEqual(c['steps'],1000);self.assertEqual(c['shape'],400)
            self.assertEqual(c['env_options']['shift_interval'],0);self.assertEqual(c['env_options']['reverse_after_update'],0)
            self.assertIsNone(c['env_options'].get('release_schedule'))
            self.assertEqual(c['checkpoint_interval'],1000)

    def test_own_mask_and_common_location_measurements_are_distinct(self):
        data={'genome':np.array([[1,-1],[-1,2]])};own=np.array([[1,0],[0,0]],bool);common=np.array([[0,0],[0,1]],bool)
        row=measurement(data,own,common)
        self.assertEqual(row['inside_own_current_food'],1);self.assertEqual(row['outside_own_current_food'],1)
        self.assertEqual(row['occupied_in_common_initial_ribbon_mask'],1);self.assertEqual(row['genome_shannon_bits'],1)
        self.assertEqual(row['own_food_occupied_fraction'],1)

    def test_frozen_inputs_cannot_be_changed_after_prepare(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory);spec=output/'visual_spec.json';spec.write_text('{}')
            (output/'protocol.json').write_text(json.dumps({'input_sha256':{'visual_spec.json':hashlib.sha256(spec.read_bytes()).hexdigest()}}))
            read_protocol(output);spec.write_text('{"changed":true}')
            with self.assertRaisesRegex(ValueError,'Frozen protocol input changed'):read_protocol(output)

    def test_existing_raw_directory_is_protected_before_subprocess_launch(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)
            with patch('scripts.food_geometry_pilot.read_protocol',return_value={'raw_directory':str(output)}),patch('scripts.food_geometry_pilot.subprocess.run') as launch:
                with self.assertRaises(FileExistsError):run_all(output)
                launch.assert_not_called()

    def test_failure_isolated_within_seed_and_blocks_second_seed(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory);(output/'protocol.json').write_text('{}');raw=output/'raw'
            with patch('scripts.food_geometry_pilot.read_protocol',return_value={'raw_directory':str(raw)}),patch('scripts.food_geometry_pilot.subprocess.run') as launch,patch('scripts.food_geometry_pilot.validate_run',side_effect=[ValueError('bad run'),{},{}]),patch('scripts.food_geometry_pilot.validate_seed') as gate:
                with self.assertRaisesRegex(ValueError,'Failed runs isolated'):run_all(output)
                self.assertEqual(launch.call_count,3);gate.assert_not_called()
                self.assertFalse((raw/'ribbon_seed43').exists())
                status=json.loads((output/'execution_status.json').read_text())
                self.assertEqual(status['ribbon_seed42']['state'],'failed')
                self.assertEqual(status['ring_seed42']['state'],'completed')


if __name__=='__main__':unittest.main()
