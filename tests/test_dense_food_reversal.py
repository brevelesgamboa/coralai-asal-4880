"""Recording is read-only; saved updates and display geometry stay aligned."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from external.coralai.experiments.coral_dev.visual_recording import VisualRecorder, array_hash
from scripts.dense_food_reversal import (DENSE, UPDATES, display_rgb, endpoint_metrics,
                                         direction, panel, load_visual, sha256, native_crop)
from scripts.render_food_gui_style import ORANGE


class DenseReversalTests(unittest.TestCase):
    def test_schedule_brackets_both_intervention_and_actual_shift(self):
        self.assertEqual(DENSE,list(range(450,801,5)))
        self.assertTrue(set((0,500,620,625,750,800,1000)) <= set(UPDATES))
        self.assertEqual(len(UPDATES),97)
        self.assertIn('DOWN',direction('reverses',500))
        self.assertIn('UP',direction('reverses',625))
        self.assertIn('DOWN',direction('continues',625))

    def test_recorder_does_not_mutate_state_or_consume_numpy_rng(self):
        state=np.zeros((1,14,3,4),dtype=np.float32);state[0,13]=-1
        capacity=np.ones((3,4),dtype=np.float32)
        before=state.copy();reserve=capacity.copy();rng=np.random.get_state()
        with tempfile.TemporaryDirectory() as tmp:
            recorder=VisualRecorder(Path(tmp)/'frames',{'updates':[0,5]},{'steps':5})
            recorder.capture(0,state,{'completed_update':0,'capacity':capacity})
            with np.load(Path(tmp)/'frames/update_0000000.npz') as saved:
                np.testing.assert_array_equal(saved['planes'],state[0,[0,1,12]])
                self.assertEqual(str(saved['state_sha256']),array_hash(state))
            with self.assertRaisesRegex(ValueError,'Incomplete'):recorder.finish()
            with self.assertRaisesRegex(ValueError,'timestamp'):
                recorder.capture(5,state,{'completed_update':4,'capacity':capacity})
            recorder.capture(5,state,{'completed_update':5,'capacity':capacity});recorder.finish()
        np.testing.assert_array_equal(state,before);np.testing.assert_array_equal(capacity,reserve)
        after=np.random.get_state()
        self.assertEqual(rng[0],after[0]);np.testing.assert_array_equal(rng[1],after[1]);self.assertEqual(rng[2:],after[2:])

    def test_refuse_overwrite_and_invalid_schedule(self):
        with tempfile.TemporaryDirectory() as tmp:
            for updates in ([0,0,5],[5,0],[0,4],[False,5]):
                with self.assertRaises(ValueError):VisualRecorder(Path(tmp)/'new',{'updates':updates},{'steps':5})
            with self.assertRaises(FileExistsError):VisualRecorder(tmp,{'updates':[0,5]},{'steps':5})

    def test_loader_rejects_wrong_embedded_update_even_with_valid_file_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp);path=run/'visual_states'
            recorder=VisualRecorder(path,{'updates':[0,5]},{'steps':5})
            state=np.zeros((1,14,400,400),dtype=np.float32)
            recorder.capture(0,state,{'completed_update':0,'capacity':np.ones((400,400),dtype=np.float32)})
            saved_path=path/'update_0000000.npz'
            with np.load(saved_path) as saved:data={k:saved[k] for k in saved.files}
            data['completed_update']=5
            np.savez_compressed(saved_path,**data)
            index=json.loads((path/'index.json').read_text())
            index['captures'][0]['file_sha256']=sha256(saved_path)
            with self.assertRaisesRegex(ValueError,'embedded update'):load_visual(run,0,index)

    def test_fixed_scales_orientation_and_empty_mask(self):
        data={'planes':np.zeros((3,4,5),np.float32),'genome':np.full((4,5),-1)}
        data['planes'][:,2,3]=[2,1,4];data['genome'][2,3]=7
        rgb=display_rgb(data,[4,4,8])
        np.testing.assert_array_equal(rgb[3,2],[127,63,127])
        np.testing.assert_array_equal(rgb[0,0],[8,13,21])
        # A new local maximum does not rescale an unchanged pixel.
        data['planes'][:,0,0]=[4,4,8]
        np.testing.assert_array_equal(display_rgb(data,[4,4,8])[3,2],rgb[3,2])

    def test_food_outline_uses_saved_reserve_and_does_not_invent_crop_edge(self):
        rgb=np.zeros((5,6,3),np.uint8);capacity=np.ones((6,5))
        result=np.asarray(panel(rgb,capacity,(1,1,5,4),3))
        self.assertFalse(np.any(np.all(result==ORANGE,axis=-1)))
        capacity[:]=0;capacity[2:4,2:4]=1
        result=np.asarray(panel(rgb,capacity,(1,1,5,4),3))
        self.assertTrue(np.all(result[3,4]==ORANGE));self.assertFalse(result[0,0].any())

    def test_endpoint_gain_loss_persistence_and_replacement_are_distinct(self):
        a={'genome':np.array([[1,-1],[2,3]])};b={'genome':np.array([[4,5],[-1,3]])}
        self.assertEqual(endpoint_metrics(a,b,(0,0,2,2)),dict(occupied=3,gains=1,losses=1,persistent_occupied=2,genome_replacement=1))
        self.assertEqual(endpoint_metrics(a,a,(0,0,2,2))['gains'],0)

    def test_compact_export_preserves_native_xy_axes_and_detaches_source(self):
        data={'planes':np.arange(3*4*5).reshape(3,4,5),'genome':np.arange(20).reshape(4,5)}
        crop=native_crop(data,(1,2,4,5))
        self.assertEqual(crop['planes'].shape,(3,3,3))
        self.assertEqual(crop['genome'][0,0],data['genome'][1,2])
        data['genome'][:]=-1
        self.assertEqual(crop['genome'][0,0],7)


if __name__=='__main__':unittest.main()
