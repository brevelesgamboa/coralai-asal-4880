"""GUI data/lifecycle tests use saved artifacts and fixtures, never study executions."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest

import numpy as np
import torch

from scripts.coralai_workbench import (Catalog, Workbench, configuration, read_json,
                                       atomic_json, ROOT, MEASUREMENTS)
from external.coralai.coralai.interactive import InteractiveControl


class FakeProcess:
    def __init__(self):
        self.returncode = None

    def poll(self):
        return self.returncode

    def wait(self, timeout):
        self.returncode = 0


class GuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = Catalog()

    def test_actual_presets_and_frozen_selections(self):
        p = self.catalog.presets
        self.assertEqual(len(p), 17)
        self.assertEqual(p[0].config["env_options"]["shift_interval"], 0)
        self.assertEqual(p[1].config["env_options"]["shift_interval"], 25)
        self.assertEqual(p[1].config, p[2].config)
        self.assertIn("= handmade", p[2].label)
        expected = [(31,6), (33,8), (44,4), (50,8), (49,8), (44,2)]
        self.assertEqual([(v.config['env_options']['shift_interval'], v.config['env_options']['shift_cells'])
                          for v in p[3:9]], expected)
        self.assertEqual([v.label for v in p[4:9]], ['Archive 36','Archive 37','Archive 38','Archive 42','Archive 43'])
        for preset in p:
            source = ROOT / preset.provenance['configuration_source']
            data = read_json(source)
            self.assertEqual(preset.config, configuration(data.get('config', data)))
            self.assertNotIn('output_dir', preset.config)

    def test_native_food_layouts_are_not_rescaled(self):
        for preset, kind in zip(self.catalog.presets[9:13], [None, 'ring', 'two_patches', 'spiral'], strict=True):
            self.assertEqual(preset.config['shape'], 400)
            layout = preset.config['env_options'].get('resource_layout')
            self.assertEqual(layout and layout['kind'], kind)
            self.assertIn('not recorded', preset.provenance['recorded_physics'])
        self.assertEqual(self.catalog.presets[10].config['env_options']['resource_layout']['radius'], 112)

    def test_configuration_defaults_and_rejections(self):
        config = deepcopy(self.catalog.presets[1].config)
        del config['mutation_enabled']
        self.assertTrue(configuration(config)['mutation_enabled'])
        for key, value in [('backend','jax'),('device','cuda'),('steps',0),('seed',True),
                           ('seed',2**32),('mutation_enabled',1),('resume_from','old/checkpoint'),
                           ('env','invented'),('unknown',3)]:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                configuration(config | {key: value})

    def test_recorded_loading_deduplicates_and_validates_hashes(self):
        for preset in self.catalog.presets[:9]:
            previews = self.catalog.previews(preset)
            self.assertEqual(len(previews), 6)
            self.assertEqual(len({p['execution_id'] for p in previews}), 6)
            self.assertTrue(self.catalog.artifact(previews[0]).is_file())
        self.assertTrue(self.catalog.atlas().is_file())
        self.assertTrue(self.catalog.atlas(original=True).is_file())
        self.assertEqual([p.logical_id for p in self.catalog.presets[13:]],
                         ['smoke:000001','smoke:000003','smoke:000004','smoke:000005'])
        for preset in self.catalog.presets[13:]:
            previews = self.catalog.previews(preset)
            self.assertEqual(len(previews), 1)
            self.assertTrue(self.catalog.artifact(previews[0]).is_file())
            self.assertEqual(self.catalog.measurements(preset), {})
        bad = deepcopy(self.catalog.previews(self.catalog.presets[0])[0])
        bad['sha256'] = '0'*64
        with self.assertRaises(ValueError):
            self.catalog.artifact(bad)
        bad['path'] = '../outside.png'
        with self.assertRaises(ValueError):
            self.catalog.artifact(bad)
        values = self.catalog.measurements(self.catalog.presets[1])
        self.assertEqual(set(values), set(MEASUREMENTS))
        self.assertAlmostEqual(values['Controller diversity (bits)'], 2.969092433077538)
        self.assertTrue(0 <= values['Sampled content persistence'] <= 1)
        self.assertEqual(values, self.catalog.measurements(self.catalog.presets[2]))

    def test_worker_dispatch_and_pending_effective_boundary(self):
        calls, process = [], FakeProcess()
        def launch(command, **kwargs):
            calls.append((command, kwargs))
            return process
        with tempfile.TemporaryDirectory() as tmp:
            model = Workbench(self.catalog, tmp, launch)
            self.assertEqual(model.status()['status'], 'ready')
            first = model.start(paused=True)
            command, kwargs = calls[0]
            self.assertTrue(command[1].endswith('/experiments/coral_dev/headless_coral.py'))
            self.assertIn('--interactive-control', command)
            self.assertNotIn('jax', ' '.join(command))
            self.assertEqual(kwargs['cwd'], first)
            self.assertEqual(read_json(first/'control/request.json')['action'], 'pause')
            effective = deepcopy(model.effective)
            model.load(self.catalog.presets[3])
            model.pending['seed'] = 999
            self.assertEqual(model.effective, effective)
            self.assertEqual(read_json(first/'config.json'), effective)
            with self.assertRaises(ValueError):
                model.start()
            model.command('resume')
            self.assertEqual(read_json(first/'control/request.json')['action'], 'resume')
            model.command('stop')
            process.returncode = -15
            self.assertEqual(model.status()['status'], 'interrupted')
            process = FakeProcess()
            second = model.start()
            self.assertNotEqual(first, second)
            self.assertEqual(model.effective['seed'], 999)
            process.returncode = 1
            self.assertEqual(model.status()['status'], 'failed')

    def test_completed_status_is_preserved_and_crash_is_not_completion(self):
        process = FakeProcess()
        with tempfile.TemporaryDirectory() as tmp:
            model = Workbench(self.catalog, tmp, lambda *a, **k: process)
            job = model.start()
            atomic_json(job/'control/status.json', {'status':'completed','completed_updates':40})
            process.returncode = 0
            model.command('stop')  # Closing a completed viewer does not change its status.
            self.assertEqual(model.status()['status'], 'completed')
            process.returncode = 1
            (job/'run').mkdir()
            atomic_json(job/'run/meta.json', {'completed_steps':40})
            self.assertEqual(model.status()['status'], 'failed')
            self.assertTrue(read_json(job/'run/meta.json')['finalization_incomplete'])

    def test_save_config_and_export_saved_pixels_without_simulation(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Workbench(self.catalog, tmp)
            saved = model.save_config()
            self.assertEqual(configuration(read_json(saved)), model.pending)
            self.assertTrue(saved.with_suffix('.provenance.json').exists())
            original = self.catalog.artifact(self.catalog.previews(self.catalog.presets[0])[0])
            copied = model.export_png(recorded=original)
            self.assertEqual(original.read_bytes(), copied.read_bytes())
            self.assertEqual(read_json(copied.with_suffix('.json'))['operation'], 'copy saved artifact')
            self.assertIsNone(model.process)

    def test_live_png_export_uses_saved_frame_and_renderer_identity(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            model = Workbench(self.catalog, tmp)
            model.job = Path(tmp)/'fixture-execution'
            state = torch.zeros(1,14,2,2)
            state[0,13] = -1
            state[0,13,0,1] = 3
            exported = model.export_png(image=state, scoring=True, frame_update=7)
            pixels = np.asarray(Image.open(exported))
            np.testing.assert_array_equal(pixels[0,0], [0,0,0])
            np.testing.assert_array_equal(pixels[-1,0], [255,255,255])
            np.testing.assert_array_equal(pixels[-1,-1], [0,0,0])
            provenance = read_json(exported.with_suffix('.json'))
            self.assertEqual(provenance['completed_updates'], 7)
            self.assertEqual(provenance['renderer'], 'occupancy_binary_nearest_v1')
            self.assertEqual(provenance['execution_id'], 'fixture-execution')

    def test_close_requests_stop_and_retains_interrupted_state(self):
        process = FakeProcess()
        with tempfile.TemporaryDirectory() as tmp:
            model = Workbench(self.catalog, tmp, lambda *a, **k: process)
            job = model.start()
            atomic_json(job/'control/status.json', {'status':'paused','completed_updates':7})
            self.assertEqual(model.close()['status'], 'interrupted')
            self.assertEqual(read_json(job/'control/request.json')['action'], 'stop')

    def test_interactive_gate_pause_resume_stop_and_exact_frame_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory, run = Path(tmp)/'control', Path(tmp)/'run'
            directory.mkdir(); run.mkdir()
            atomic_json(Path(tmp)/'launch.json', {'owner_pid':__import__('os').getpid()})
            atomic_json(directory/'request.json', {'action':'pause'})
            state = torch.zeros(1,14,2,2)
            control = InteractiveControl(directory, run, {'physics_contract':'fixture'}, state)
            result = []
            thread = threading.Thread(target=lambda: result.append(control.gate(0)))
            thread.start()
            deadline = time.monotonic() + 2
            while read_json(directory/'status.json')['status'] != 'paused' and time.monotonic()<deadline:
                time.sleep(.005)
            self.assertEqual(read_json(directory/'status.json')['status'], 'paused')
            self.assertTrue(thread.is_alive())
            atomic_json(directory/'request.json', {'action':'resume'})
            thread.join(2)
            self.assertEqual(result, [True])
            state[0,0,0,0] = 3
            control.publish(7, 'running', force=True)
            frame = torch.load(directory/'live_state.pt', weights_only=True)
            self.assertEqual(frame['completed_updates'], 7)
            self.assertEqual(frame['state'][0,0,0,0].item(), 3)
            atomic_json(directory/'request.json', {'action':'stop'})
            self.assertFalse(control.gate(7))
            control.finish(7, 'interrupted')
            self.assertEqual(read_json(run/'meta.json')['status'], 'interrupted')
            self.assertEqual(read_json(run/'meta.json')['completed_steps'], 7)


class RendererTests(unittest.TestCase):
    def test_existing_live_renderer_supports_native_shapes_in_fixed_viewport(self):
        # Renderer fixture only, no evolver or simulator execution.
        import sys
        sys.path.insert(0, str(ROOT/'external/coralai'))
        import taichi as ti
        from coralai.visualization import Visualization
        ti.init(arch=ti.cpu)
        view = Visualization.__new__(Visualization)
        view.image = ti.Vector.field(3, ti.f32, shape=(20,16))
        for width, height in [(4,4), (8,6)]:
            values = torch.zeros(1,3,width,height)
            for x in range(width):
                for y in range(height):
                    values[0,:,x,y] = torch.tensor([x+1,y+1,x+y+1])
            scale = torch.tensor([width,height,width+height-1], dtype=torch.float32)
            view.write_to_renderer(values, scale, torch.tensor([0,1,2]), torch.ones(3,dtype=torch.int32), 0, 16)
            image = view.image.to_numpy()
            for i in range(16):
                for j in range(16):
                    expected = values[0,:,i*width//16,j*height//16].numpy()/scale.numpy()
                    np.testing.assert_allclose(image[i,j], expected, rtol=1e-6)
            np.testing.assert_allclose(image[16:], .06, rtol=1e-6)


if __name__ == '__main__':
    unittest.main()
