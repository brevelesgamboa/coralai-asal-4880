"""Saved-state alignment, orientation and video-timing checks; no simulation."""

import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from scripts.build_visual_review_pack import ReviewSource, encode, event_choices, native_views
from tests import test_compare_temporal_direct as fixtures


class ReviewTests(unittest.TestCase):
    def test_occupancy_and_reserves_share_xy_orientation_and_integer_scale(self):
        state = np.zeros((1, 14, 4, 4), dtype=np.float32); state[0, 13] = -1
        state[0, 13, 2, 1] = 3
        capacity = np.zeros((4, 4)); capacity[2, 1] = 60
        occupied, reserve = [np.asarray(image) for image in native_views(state, capacity, 8)]
        self.assertTrue((occupied[2:4, 4:6] == (69, 211, 230)).all())
        self.assertTrue((reserve[2:4, 4:6] == (255, 220, 55)).all())
        self.assertTrue((reserve[4:6, 2:4] == 0).all())
        with self.assertRaisesRegex(ValueError, 'ROI'):
            native_views(state, capacity, 8, [0, 0, 5, 5])
        with self.assertRaisesRegex(ValueError, 'integer'):
            native_views(state, capacity, 7)

    def test_capture_requires_real_update_and_embedded_resource_timestamp(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec, _, run, _, _ = fixtures.ExactExecutionTests().build(root)
            source = ReviewSource(run, 'fixture', spec['config'])
            state, capacity = source.capture(2)
            self.assertEqual(source.captures['2']['embedded_completed_update'], 2)
            with self.assertRaisesRegex(ValueError, 'scheduled'):
                source.capture(3)
            import torch
            torch.save({'completed_update': 3, 'capacity': torch.ones((4, 4))}, run / 'frame_states/resource_0000002.pt')
            with self.assertRaisesRegex(ValueError, 'completed_update'):
                source.capture(2)

    def test_selection_keeps_unfavorable_near_tie_and_uses_all_six(self):
        rows = [{'execution': str(i), 'event_churn_rate': str(v)} for i, v in enumerate((.5, .4, .02, .019, .01, .009))]
        pairs = [{'seed': 101, 'difference_event_churn_rate': -.1, 'image_novelty_gain': .01},
                 {'seed': 202, 'difference_event_churn_rate': -.001, 'image_novelty_gain': -.01},
                 {'seed': 404, 'difference_event_churn_rate': -.002, 'image_novelty_gain': -.01}]
        self.assertEqual(event_choices(rows, pairs), ('0', '5', 202))
        with self.assertRaises(ValueError): event_choices(rows[:-1], pairs)
        changed = copy.deepcopy(pairs); changed[1]['image_novelty_gain'] = .01
        with self.assertRaisesRegex(ValueError, 'unfavorable'): event_choices(rows, changed)

    def test_mp4_has_exact_saved_frame_count_rate_and_protects_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'two_frames.mp4'
            clip = {'updates': [0, 50], 'fps': 2}
            with patch('scripts.build_visual_review_pack.compose', return_value=Image.new('RGB', (32, 32), 'blue')):
                result = encode(clip, path)
                self.assertEqual(result['ffprobe']['nb_read_frames'], '2')
                self.assertEqual(float(result['ffprobe']['duration']), 1)
                with self.assertRaisesRegex(ValueError, 'already exists'): encode(clip, path)


if __name__ == '__main__':
    unittest.main()
