"""No simulator rollouts or model inference. Backend checks use tiny tensor fixtures."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from external.coralai.experiments.coral_dev.food_design import (
    Design, SETTINGS, CONTRACT, compile_design, distribute_budget, load_design, preview, save_design, sha)
from scripts.coralai_food_designs import (EditorModel, Viewport, from_config, generated_mask,
    pending_design, reserve_value, stroke_cells, experiment_imports)
from scripts.coralai_workbench import Catalog, Workbench, configuration, read_json, validate_shape_for_config


class DesignerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.capacity = np.zeros((48, 48), dtype=np.float32)
        # Independent asymmetric coordinate/reserve table catches xy transposition.
        self.table = [(0, 47, 3.5), (17, 5, 8.), (31, 12, .125)]
        for x, y, reserve in self.table:
            self.capacity[x, y] = reserve
        self.design = Design('Asymmetric food', self.capacity.copy())

    def bundle(self):
        return save_design(self.design, self.root / 'design')

    def fixture(self):
        experiment_imports()
        from environments import make_env
        ref = self.bundle()
        env = make_env('trail', options={'food_design': ref})
        sub = SimpleNamespace(mem=torch.zeros(1, 14, 48, 48), torch_device=torch.device('cpu'),
            ti_indices={None: SimpleNamespace(energy=0, infra=1, genome=13)})
        sub.mem[0, 13] = 7
        sub.mem[0, 1] = .2
        env.seed(sub)
        return env, sub

    def test_preview_backend_and_budget_agree_with_independent_coordinate_table(self):
        c = compile_design(self.design)
        self.assertEqual(c['covered_cells'], 3)
        self.assertEqual(c['initial_reserve_total'], 11.625)
        pixels = np.asarray(preview(self.design))
        expected_mask = np.zeros((48, 48), dtype=bool)
        env, sub = self.fixture()
        for x, y, reserve in self.table:
            expected_mask[x, y] = True
            self.assertEqual(env._capacity[x, y].item(), reserve)
            self.assertEqual(tuple(pixels[y, x]), (64, 196, 108))
            self.assertAlmostEqual(sub.mem[0, 0, x, y].item(), .4)
            self.assertAlmostEqual(sub.mem[0, 1, x, y].item(), .6)
        np.testing.assert_array_equal(env._capacity.numpy() > 0, expected_mask)
        self.assertEqual(sub.mem[0, 13].unique().tolist(), [7])
        self.assertEqual(env.resource_state()['initial_capacity'], 11.625)
        self.assertEqual(tuple(pixels[17, 5]), (22, 31, 44))
        self.assertEqual(sub.mem[0, 1, 5, 17].item(), np.float32(.2))

    def test_native_movement_reversal_and_clipped_delivery_accounting(self):
        env, sub = self.fixture()
        env.shift_interval, env.shift_cells, env.reverse_after_update = 1, 2, 1
        env.inject_rate = .125
        # Update 1: +2 with y wrapping; full substrate clips all delivery.
        sub.mem[0, 0] = 100
        env.step(sub)
        self.assertEqual(env._capacity[0, 1].item(), 3.375)
        self.assertEqual(env._capacity[17, 7].item(), 7.875)
        self.assertEqual(env._capacity[31, 14].item(), 0)
        state = env.resource_state()
        self.assertEqual((state['cumulative_requested'], state['cumulative_delivered'], state['cumulative_clipped']), (.375, 0., .375))
        # Update 2: reversed -2, without moving genomes or infra.
        sub.mem[0, 0] = 0
        env.step(sub)
        self.assertEqual(env._capacity[0, 47].item(), 3.25)
        self.assertEqual(sub.mem[0, 0, 0, 47].item(), .125)
        self.assertEqual(sub.mem[0, 13].unique().tolist(), [7])
        self.assertEqual(env.resource_state()['remaining_capacity'], 11.)
        self.assertEqual(env.resource_state()['cumulative_delivered'], .25)

    def test_empty_mask_explicit_and_no_food_or_replenishment(self):
        self.design.capacity.fill(0)
        env, sub = self.fixture()
        env.step(sub)
        self.assertEqual(compile_design(self.design)['reserve_range'], None)
        self.assertEqual(env.resource_state()['remaining_capacity'], 0)
        self.assertEqual(sub.mem[0, 0].sum().item(), 0)
        self.assertEqual(compile_design(self.design)['covered_cells'], 0)
        self.assertEqual(distribute_budget(np.zeros((48,48), bool), 0).sum(), 0)
        with self.assertRaisesRegex(ValueError, 'empty'):
            distribute_budget(np.zeros((48,48), bool), 100)
        with self.assertRaises(ValueError):
            distribute_budget(self.capacity > 0, 0)

    def test_exact_budget_lock_rounding_and_bounds(self):
        for n in (1, 3, 7, 100, 2304):
            mask = np.zeros((48, 48), bool); mask.flat[:n] = True
            a = distribute_budget(mask, 1000)
            self.assertEqual(a.dtype, np.dtype('float32'))
            self.assertEqual(a.sum(dtype=np.float64), 1000)
            self.assertEqual(int((a > 0).sum()), n)
            self.assertLessEqual(len(np.unique(a[mask])), 2)
        for budget in (-1, 1.2, True, 2**40+1):
            with self.assertRaises(ValueError):
                distribute_budget(self.capacity > 0, budget)
        for value in ('nan', 'inf', '-1', '0', '1e100', '1e-100'):
            with self.assertRaises(ValueError):
                reserve_value(value)

    def test_save_reopen_hashes_and_copy_does_not_mutate_original(self):
        reference = self.bundle()
        before = {p.name: p.read_bytes() for p in (self.root/'design').iterdir()}
        loaded = load_design(reference)
        np.testing.assert_array_equal(loaded.capacity, self.capacity)
        self.assertEqual(loaded.settings, SETTINGS)
        with Image.open(self.root/'design/mask.png') as mask:
            self.assertEqual(mask.size, (48,48))
            self.assertEqual(mask.getpixel((17,5)), 255)
        editor = EditorModel(loaded)
        editor.set_reserve(4)
        new_reference = editor.save(self.root/'versions')
        self.assertNotEqual(new_reference, reference)
        self.assertEqual(before, {p.name: p.read_bytes() for p in (self.root/'design').iterdir()})
        self.assertEqual(load_design(new_reference).capacity[17,5], 4)
        with self.assertRaises(FileExistsError):
            save_design(loaded, self.root/'design')

    def test_invalid_assets_values_versions_and_dimensions_are_rejected(self):
        reference = self.bundle()
        path = Path(reference['spec_file'])
        original = json.loads(path.read_text())
        for key, value in [('version',2), ('backend','jax'), ('grid',[32,48]), ('indexing','yx')]:
            wrong = deepcopy(original); wrong[key] = value
            path.write_text(json.dumps(wrong))
            with self.assertRaises(ValueError):load_design(path)
        path.write_text(json.dumps(original))
        with self.assertRaisesRegex(ValueError, 'hash'):
            load_design(reference)
        self.assertIsInstance(load_design(path), Design)
        reserve_file = path.parent/'reserves.npy'
        reserve_file.write_bytes(b'not a reserve array')
        with self.assertRaisesRegex(ValueError, 'hash'):
            load_design(path)
        reserve_file.unlink()
        with self.assertRaisesRegex(ValueError, 'Cannot load'):
            load_design(path)
        for array in (np.zeros((16,16),np.float32), np.zeros((48,32),np.float32),
                      self.capacity.astype('float64'), np.full((48,48),np.inf,np.float32),
                      np.full((48,48),-1,np.float32)):
            with self.assertRaises(ValueError):compile_design(Design('Bad',array))

    def test_reserve_content_must_match_mask_even_with_rehashed_files(self):
        reference = self.bundle(); path = Path(reference['spec_file'])
        spec = json.loads(path.read_text())
        np.save(path.parent/'reserves.npy', np.zeros((48,48),np.float32), allow_pickle=False)
        spec['reserves']['sha256'] = sha((path.parent/'reserves.npy').read_bytes())
        path.write_text(json.dumps(spec))
        with self.assertRaisesRegex(ValueError, 'content'):
            load_design(path)

    def test_undo_is_bounded_and_one_snapshot_can_cover_a_stroke(self):
        model = EditorModel(self.design, limit=2)
        original = model.design.capacity.copy()
        mask = original > 0
        model.remember()
        for x in range(8):
            mask[x, 1] = True
            model.change(mask, remember=False)
        model.undo()
        np.testing.assert_array_equal(model.design.capacity, original)
        model.set_reserve(4); model.set_reserve(5); model.set_reserve(6)
        self.assertEqual(len(model.history),2)
        model.undo(); self.assertEqual(model.design.capacity[17,5],5)
        model.undo(); self.assertEqual(model.design.capacity[17,5],4)
        model.locked_budget = 1000
        model.change(mask)
        self.assertEqual(model.design.capacity.sum(dtype=np.float64),1000)
        with self.assertRaises(ValueError):model.change(np.zeros_like(mask))
        self.assertEqual(model.design.capacity.sum(dtype=np.float64),1000)
        model.undo(); self.assertEqual(model.design.capacity.sum(dtype=np.float64),1000)

    def test_coordinate_transform_fit_zoom_offsets_edges_and_fast_stroke(self):
        cases = [
            (Viewport(48,48,10,20,30),(25,35),(0,0)),
            (Viewport(48,48,10,20,30),(499.9,509.9),(47,47)),
            (Viewport(48,48,.5,12,0),(35.9,23.9),(47,47)),
            (Viewport(48,48,16),(24+320,8+160),(21,10)),
        ]
        for transform, point, expected in cases:self.assertEqual(transform.cell(*point),expected)
        for point in [(19,30),(20,29),(500,30),(20,510)]:
            self.assertIsNone(cases[0][0].cell(*point))
        self.assertEqual(list(stroke_cells((1,1),(4,4))),[(1,1),(2,2),(3,3),(4,4)])

    def test_existing_generators_preserve_requested_cell_count_and_reject_invalid(self):
        for kind, radius in [('ring',14.),('two_patches',14.),('spiral',18.)]:
            mask = generated_mask(kind,(48,48),180,radius,4.,1.5)
            self.assertEqual(int(mask.sum()),180)
            self.assertFalse(mask[0].any() or mask[-1].any())
        with self.assertRaises(ValueError):generated_mask('ring',(48,48),100,80.,4.,1.5)
        with self.assertRaises(ValueError):generated_mask('spiral',(48,48),2000,18.,4.,4.)

    def test_copy_actual_initial_gradient_and_schedule_without_rng_draws(self):
        config = Catalog().presets[1].config
        experiment_imports()
        from environments import make_env
        env = make_env('trail', config['env_param'], config['env_options'])
        sub = SimpleNamespace(mem=torch.zeros(1,14,48,48), torch_device=torch.device('cpu'),
            ti_indices={None:SimpleNamespace(energy=0,infra=1,genome=13)})
        env.seed(sub)
        import random
        before = (random.getstate(), torch.get_rng_state().clone(), np.random.get_state())
        copied = from_config(config, {'recorded':True})
        np.testing.assert_array_equal(copied.capacity, env._capacity.numpy())
        self.assertGreater(np.unique(copied.capacity).size,2)
        self.assertEqual(copied.settings['shift_interval'],25)
        self.assertEqual(random.getstate(),before[0])
        self.assertTrue(torch.equal(torch.get_rng_state(),before[1]))
        np.testing.assert_array_equal(np.random.get_state()[1],before[2][1])
        copied.capacity.fill(0)
        self.assertGreater(env._capacity.sum().item(),0)

    def test_dispatch_snapshots_effective_spec_and_does_not_follow_later_edits(self):
        from tests.test_coralai_gui import FakeProcess
        ref = self.bundle()
        config = pending_design(Catalog().presets[1].config, ref)
        config['seed'], config['steps'] = 303, 40
        config['env_options']['shift_interval'] = 3
        model = Workbench(storage=self.root/'jobs', popen=lambda *a,**k:FakeProcess())
        model.pending = config
        job = model.start(paused=True)
        self.addCleanup(model._log.close)
        frozen = model.effective['env_options']['food_design']
        self.assertTrue(Path(frozen['spec_file']).is_relative_to(job))
        self.assertEqual(load_design(frozen).settings['shift_interval'],3)
        self.assertEqual(read_json(job/'config.json')['seed'],303)
        self.assertEqual(read_json(job/'launch.json')['execution_id'],job.name)
        (Path(ref['spec_file']).parent/'reserves.npy').unlink()
        np.testing.assert_array_equal(load_design(frozen).capacity,self.capacity)
        old = deepcopy(model.effective)
        model.pending['seed'] = 4
        self.assertEqual(model.effective,old)

    def test_configuration_compatibility_and_native_grid_are_explicit(self):
        ref = self.bundle(); config = pending_design(Catalog().presets[1].config,ref)
        self.assertEqual(configuration(config)['shape'],48)
        for update in [dict(shape=100),dict(env_param=4),dict(backend='jax'),dict(device='cuda'),dict(env='flat')]:
            with self.assertRaises(ValueError):configuration(config | update)
        with self.assertRaises(ValueError):validate_shape_for_config(config,100)
        for key in ('resource_layout','max_capacity','trail_width'):
            bad = deepcopy(config); bad['env_options'][key] = 20
            with self.assertRaises(ValueError):configuration(bad)


class NativeDesignerTests(unittest.TestCase):
    def test_actual_canvas_edit_resize_scroll_scale_save_and_pending_transfer(self):
        import tkinter as tk
        from scripts.coralai_desktop import Desktop
        try:root = tk.Tk()
        except tk.TclError as error:self.skipTest(f'Desktop unavailable: {error}')
        app = None
        try:
            with tempfile.TemporaryDirectory() as tmp:
                args = SimpleNamespace(config=None, window_size=(1280,800), ui_scale=1., dpi_scale=None,
                                       tab='food', preferences=Path(tmp)/'preferences.json')
                app = Desktop(root,args)
                editor = app.food_editor
                root.update()
                self.assertEqual(app.book.select(), str(editor))
                # Native Entry receives real Tk character events, including spaces.
                entry = editor.name.entry; entry.focus_force(); root.update(); entry.delete(0,'end')
                for char in 'Food test':
                    entry.event_generate('<KeyPress>',keysym='space' if char==' ' else char)
                    entry.event_generate('<KeyRelease>',keysym='space' if char==' ' else char)
                entry.event_generate('<Return>'); root.update()
                self.assertEqual(editor.name.model.committed,'Food test')
                def event_at(kind,x,y):
                    v=editor.viewport
                    cx=v.left+(x+.5)*v.scale-float(editor.canvas.canvasx(0))
                    cy=v.top+(y+.5)*v.scale-float(editor.canvas.canvasy(0))
                    editor.canvas.event_generate(kind,x=round(cx),y=round(cy)); root.update()
                event_at('<ButtonPress-1>',2,3); event_at('<B1-Motion>',5,3); event_at('<ButtonRelease-1>',5,3)
                for x in range(2,6):self.assertEqual(editor.model.design.capacity[x,3],20.)
                self.assertEqual(len(editor.model.history),1)
                editor.undo(); self.assertEqual(editor.model.design.capacity.sum(),0)
                root.geometry('1500x900'); app.apply_ui_scale(1.5); root.update()
                editor.tool.set('Rectangle')
                event_at('<ButtonPress-1>',7,9); event_at('<B1-Motion>',9,10); event_at('<ButtonRelease-1>',9,10)
                self.assertEqual(int((editor.model.design.capacity>0).sum()),6)
                self.assertEqual(editor.model.design.capacity[9,10],20.)
                # A zoomed canvas uses content coordinates after native scrolling.
                editor.zoom.set('32x'); editor.draw(); root.update()
                editor.canvas.xview_moveto(.25); editor.canvas.yview_moveto(.2); root.update()
                self.assertGreater(editor.canvas.canvasx(0),0)
                self.assertGreater(editor.canvas.canvasy(0),0)
                editor.tool.set('Brush')
                v=editor.viewport
                x=int((max(editor.canvas.canvasx(0),v.left)+32-v.left)/v.scale)
                y=int((max(editor.canvas.canvasy(0),v.top)+32-v.top)/v.scale)
                event_at('<ButtonPress-1>',x,y); event_at('<ButtonRelease-1>',x,y)
                self.assertEqual(editor.model.design.capacity[x,y],20., f'{x=},{y=}, {editor.viewport=}, canvas={editor.canvas.winfo_width()}x{editor.canvas.winfo_height()} offset={editor.canvas.canvasx(0)},{editor.canvas.canvasy(0)} message={app.message.get()}')
                with patch('scripts.coralai_food_designs.USER_DESIGNS',Path(tmp)/'designs'):
                    editor.use()
                    saved = deepcopy(editor.reference)
                self.assertEqual(app.book.select(),str(app.run_tab))
                self.assertEqual(app.model.pending['env_options']['food_design'],saved)
                self.assertEqual(configuration(app.model.pending)['shape'],48)
                editor.model.design.capacity.fill(0)
                self.assertGreater(load_design(saved).capacity.sum(),0)
                with patch('scripts.coralai_food_editor.protect_draft', return_value=True):
                    editor.open(saved['spec_file'])
                self.assertTrue(editor.model.design.name.startswith('Copy of'))
                self.assertGreater(editor.model.design.capacity.sum(),0)
        finally:
            if app is not None:
                app.model.close(); app.jobs.close(); app.pool.shutdown(wait=True)
            for callback in root.tk.call('after','info'):
                root.after_cancel(callback)
            root.destroy()


if __name__ == '__main__':unittest.main()
