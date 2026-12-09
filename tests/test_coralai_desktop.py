"""Headless editing/focus wiring and saved-data tests. No simulation or inference."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import inspect
import tempfile
import time
import tkinter as tk
import unittest
from unittest.mock import Mock, patch
import numpy as np
from PIL import Image

from scripts.coralai_gui_controls import EditBuffer, EntryField, ImageCache, ScrollPanel, integer, target
from scripts.coralai_gui_search import supervised_plan, supervised_command
from scripts.coralai_desktop import Desktop, detect_initial_ui_scale
from scripts.coralai_workbench import ROOT, Catalog, Workbench, read_json, atomic_json, validate_shape_for_config
from scripts.coralai_atlas import AtlasLibrary, demo_spec, validate_budget, generation_command
from scripts.coralai_atlas_jobs import AtlasJobs, action_command
from scripts.coralai_gui_display import derived_display, export_contact_sheet, export_display, HSV_DISPLAY_LEGEND
from scripts.coralai_rendering import COLONY_HSV_RGB, render_colony_hsv_rgb


class EditingTests(unittest.TestCase):
    def test_saved_typography_preferences_validate_and_preserve_fallback(self):
        from scripts.coralai_gui_fonts import saved_scale,store_scale
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'preferences.json'
            self.assertEqual(saved_scale(path,1.25),1.25)
            store_scale(path,1.5);self.assertEqual(saved_scale(path,1.25),1.5)
            path.write_text('{"schema_version":1,"ui_scale":50}')
            self.assertEqual(saved_scale(path,1.25),1.25)

    def test_font_selection_rejects_fixed_fallback_and_measures_scaling(self):
        from scripts.coralai_gui_fonts import scalable_family
        face=Mock();face.metrics.side_effect=[13,20,40]
        with patch('scripts.coralai_gui_fonts.font.families',return_value=['fixed','Liberation Sans']),patch('scripts.coralai_gui_fonts.font.Font',return_value=face):
            self.assertEqual(scalable_family(None,['DejaVu Sans','fixed','Liberation Sans']),'Liberation Sans')
    def test_persistent_native_variable_accepts_text_until_explicit_commit(self):
        interpreter=tk.Tcl()
        applied=[]
        field=EntryField.__new__(EntryField)
        field.model=EditBuffer(303,integer(0,2**32-1),applied.append)
        field.variable=tk.StringVar(interpreter,value='303')
        field.error=tk.StringVar(interpreter)
        field.variable.trace_add('write',field._changed)
        # This is the persistent variable the native Entry class edits.
        # Empty and temporarily invalid numeric drafts must remain editable.
        for text in ['', '-', '40 3', '4294967296']:
            field.variable.set(text)
            self.assertEqual(field.model.text,text)
            self.assertFalse(field.commit())
            self.assertEqual(applied,[])
        field.variable.set('4294967295')
        self.assertEqual(field._enter(None),'break')
        self.assertEqual(applied,[2**32-1])
        field.variable.set('7')
        self.assertEqual(field._cancel(None),'break')
        self.assertEqual(field.variable.get(),'4294967295')
        self.assertEqual(applied,[2**32-1])

    def test_target_spaces_and_unicode_reach_effective_plan_and_cli_files(self):
        catalog=Catalog();spec=dict(simulation_seed=303,optimizer_seed=0,pop_size=4,n_iters=1)
        settings={}
        field=EditBuffer('branching colonies',target,lambda value:settings.update(prompt=value))
        field.text='coral colonies with spaces é 海'
        self.assertTrue(field.commit())
        plan=supervised_plan(spec,settings['prompt'],catalog.presets[1].config)
        self.assertEqual(plan['settings']['prompt'],field.text)
        self.assertEqual(plan['settings']['search_seeds'],[303,304])
        self.assertFalse(plan['settings']['heldout_after_search'])
        self.assertEqual(plan['evaluations'],10)
        command=supervised_command(plan,Path('/tmp/path with spaces'))
        self.assertEqual(command[command.index('--coralai_search_config')+1],'/tmp/path with spaces/search.json')
        with tempfile.TemporaryDirectory() as tmp:
            process=Mock();process.poll.return_value=None
            jobs=AtlasJobs(storage=tmp,popen=Mock(return_value=process))
            jobs.start(operation='supervised',spec=plan)
            recorded=read_json(jobs.job/'plan.json')
            self.assertEqual(recorded['spec']['settings']['prompt'],field.text)
            self.assertIn('main_opt.py',' '.join(action_command(recorded,jobs.job,None)))
            jobs.log.close()

    def test_seed_commit_reaches_effective_run_without_starting_simulator(self):
        with tempfile.TemporaryDirectory() as tmp:
            process=Mock();process.poll.return_value=None
            model=Workbench(storage=tmp,popen=Mock(return_value=process))
            edit=EditBuffer(model.pending['seed'],integer(0,2**32-1),lambda value:model.pending.update(seed=value))
            edit.text='123456';self.assertTrue(edit.commit())
            model.start()
            self.assertEqual(model.effective['seed'],123456)
            self.assertEqual(read_json(model.job/'config.json')['seed'],123456)
            edit.text='17';self.assertTrue(edit.commit())
            self.assertEqual(model.effective['seed'],123456)
            model._log.close()

    def test_no_frame_sync_or_keycode_character_reconstruction(self):
        source=inspect.getsource(Desktop.poll_workers)
        self.assertNotIn('.reset(',source)
        self.assertNotIn('.variable.set(',source)
        entry=inspect.getsource(EntryField)
        for key in ['<Return>','<KP_Enter>','<Escape>','<FocusOut>']:self.assertIn(key,entry)
        self.assertNotIn('keysym',entry);self.assertNotIn('keycode',entry)
        self.assertNotIn('get_events',inspect.getsource(Desktop))
        self.assertNotIn('bind_all',inspect.getsource(Desktop))

    def test_mode_aware_target_validation_and_scroll_delta_clamping(self):
        target_field = SimpleNamespace(commit=Mock(return_value=False), entry=SimpleNamespace(focus_set=Mock()))
        num_field = SimpleNamespace(commit=Mock(return_value=True), entry=SimpleNamespace(focus_set=Mock()))
        fake = SimpleNamespace(
            mode=SimpleNamespace(get=lambda: 'JAX controller atlas'),
            target=target_field,
            search_fields=[num_field, target_field],
            spec=demo_spec('jax'),
            target_settings={'prompt': ''},
            model=SimpleNamespace(pending=Catalog().presets[1].config),
            commit=Desktop.commit,
        )
        fake.commit = lambda fields: Desktop.commit(fake, fields)
        plan = Desktop.search_plan(fake)
        self.assertEqual(plan['operation'], 'generate')
        target_field.commit.assert_not_called()
        fake.mode = SimpleNamespace(get=lambda: 'Original supervised target search')
        with self.assertRaises(ValueError):
            Desktop.search_plan(fake)
        target_field.commit.assert_called_once()
        wheel_src = inspect.getsource(ScrollPanel._bind_wheel)
        self.assertIn('yview()', wheel_src)
        self.assertIn('(-1 if delta > 0 else 1)', wheel_src)

    def test_cancel_and_tab_allow_invalid_drafts_without_configuration_overwrite(self):
        applied=[];buffer=EditBuffer(303,integer(0,2**32-1),applied.append)
        buffer.text='';self.assertFalse(buffer.commit())
        self.assertEqual(buffer.text,'');self.assertEqual(buffer.committed,303)
        buffer.cancel();self.assertEqual(buffer.text,'303')
        # No custom Tab binding: traversal stays with the native toolkit.
        self.assertNotIn("bind('<Tab>'",inspect.getsource(EntryField))


class CacheAndDataTests(unittest.TestCase):
    def test_completed_artifacts_dispatch_at_16ms_without_polling_workers_at_60hz(self):
        from concurrent.futures import Future
        first=Future();first.set_result('ready')
        next_work=Future()
        view=SimpleNamespace(futures=[],closing=False,ui_seconds=[],worker_poll_time=0.,
            safe=lambda action:action(),poll_workers=Mock(),root=Mock(),poll=Mock())
        view.futures=[(first,lambda result:view.futures.append((next_work,lambda result:None)))]
        with patch('scripts.coralai_desktop.time.monotonic',return_value=.2):Desktop.poll(view)
        self.assertIs(view.futures[0][0],next_work)
        view.poll_workers.assert_called_once()
        self.assertEqual(view.root.after.call_args.args[0],16)
        with patch('scripts.coralai_desktop.time.monotonic',return_value=.25):Desktop.poll(view)
        view.poll_workers.assert_called_once()

    def test_lru_build_once_and_size_invalidation(self):
        cache=ImageCache(2);build=Mock(return_value='decoded')
        for _ in range(100):self.assertEqual(cache.get(('source',1280,800),build),'decoded')
        build.assert_called_once()
        cache.get(('source',2560,1600),build)
        self.assertEqual(cache.builds,2)
        cache.get(('other',2560,1600),build)
        self.assertEqual(len(cache.values),2)
        self.assertNotIn(('source',1280,800),cache.values)

    def test_native_list_widgets_and_no_image_redraw_for_unchanged_view(self):
        class Canvas:
            display_token=None
            def winfo_width(self):return 640
            def winfo_height(self):return 480
            def delete(self,*args):pass
            def create_image(self,*args,**kwargs):pass
        view=SimpleNamespace(cache=ImageCache(),root=object())
        canvas=Canvas();image=Image.new('RGB',(48,48))
        with patch('scripts.coralai_desktop.ImageTk.PhotoImage',return_value='texture') as upload:
            for _ in range(100):Desktop.paint(view,canvas,image,'recorded1')
            self.assertEqual(upload.call_count,1)
            self.assertEqual(view.cache.builds,1)
        self.assertIn('ttk.Treeview',inspect.getsource(Desktop.tree))
        self.assertNotIn('capabilities()',inspect.getsource(Desktop.poll_workers))

    def test_128_profile_is_explicit_adaptation_and_command_supports_workload(self):
        profile=read_json(ROOT/'configs/coralai_gui_profiles.json')['historical_128_adaptation']
        self.assertIn('adaptation',profile['label'])
        spec=validate_budget(profile['spec'])
        self.assertEqual(spec['evaluations'],1728)
        self.assertEqual(spec['total_updates'],864000)
        command=generation_command(spec,Path('/tmp/new job'),Path('/cached/model'))
        self.assertEqual(command[command.index('--pop_size')+1],'128')
        self.assertEqual(command[command.index('--rollout_steps')+1],'500')

    def test_saved_state_display_matches_recorded_mask_and_keeps_mapping(self):
        atlas=next(a for a in AtlasLibrary().archives if a.kind=='study').load()
        image,provenance=derived_display(atlas,atlas.entries[0])
        self.assertEqual(image.size,(48,48))
        pixels=np.asarray(image)
        self.assertTrue(np.any(pixels[:,:,0]!=pixels[:,:,1]))
        self.assertEqual(provenance['completed_updates'],200)
        self.assertGreater(provenance['controller_mapping']['controller_count'],0)
        with tempfile.TemporaryDirectory() as tmp:
            path=export_display(image,provenance,tmp)
            self.assertEqual(read_json(path.with_suffix('.json'))['operation'],provenance['operation'])
        bad=deepcopy(atlas.entries[0]);bad.provenance['recorded_execution_id']=0
        with self.assertRaises(ValueError):derived_display(atlas,bad)

    def test_missing_raw_data_has_explicit_scoring_fallback(self):
        atlas=next(a for a in AtlasLibrary().archives if a.kind=='study').load()
        with patch('scripts.coralai_gui_display.saved_run',side_effect=ValueError('raw unavailable')):
            with self.assertRaisesRegex(ValueError,'raw unavailable'):derived_display(atlas,atlas.entries[0])

    def test_saved_contact_sheet_retains_ids_and_individual_pixels(self):
        atlas=next(a for a in AtlasLibrary().archives if a.kind=='jax').load()
        with tempfile.TemporaryDirectory() as tmp:
            destination=export_contact_sheet(atlas,tmp,tile=64,columns=4)
            metadata=read_json(destination/'export.json')
            self.assertEqual(len(metadata['entries']),len(atlas.entries))
            for record,entry in zip(metadata['entries'],atlas.entries):
                self.assertEqual(record['entry_id'],entry.identity)
                np.testing.assert_array_equal(Image.open(destination/record['path']),np.asarray(entry.image()))

    def test_small_original_sheet_columns_derived_sheet_and_lazy_thumbnails(self):
        atlas=next(a for a in AtlasLibrary().archives if a.kind=='original').load()
        with tempfile.TemporaryDirectory() as tmp:
            saved_dir=export_contact_sheet(atlas,tmp,tile=64,columns=8,derived=False)
            with Image.open(saved_dir/'contact_sheet.png') as saved_sheet:
                self.assertEqual(saved_sheet.width, len(atlas.entries)*64)
            derived_dir=export_contact_sheet(atlas,tmp,tile=64,columns=8,derived=True)
            meta=read_json(derived_dir/'export.json')
            self.assertIn('derived saved-state contact sheet', meta['operation'])
            self.assertEqual(len(meta['entries']), len(atlas.entries))
            with Image.open(derived_dir/meta['entries'][0]['path']) as first_img:
                self.assertEqual(first_img.size, (48, 48))

        legacy_test4=next(a for a in AtlasLibrary().archives if a.kind=='legacy' and a.directory.name=='test4').load()
        class FakeTree:
            def __init__(self, n):
                self._children=[f'e{i}' for i in range(n)]
                self._images={}
            def get_children(self):return self._children
            def bbox(self, iid):return (0, 0, 200, 54) if int(iid[1:])<30 else ()
            def item(self, iid, option=None, **kw):
                if 'image' in kw:self._images[iid]=kw['image']
                if option=='image':return self._images.get(iid, '')
            def exists(self, iid):return iid in self._children
        tasks=[]
        class FakeRoot:
            def after_idle(self, fn):tasks.append(('idle', fn))
        fake_view=SimpleNamespace(
            atlas=legacy_test4, closing=False, archive_generation=1,
            scoring=SimpleNamespace(get=lambda: True),
            entries=FakeTree(len(legacy_test4.entries)),
            thumb_photos={}, entry_thumb_tokens={},
            thumb_cache=ImageCache(256), cache=ImageCache(48),
            thumb_inflight=False, thumb_rescan=False, root=FakeRoot(),
            async_call=lambda work, done: tasks.append(('async', work, done)),
            _build_thumbnail_image=lambda a, idx, sm: Image.new('RGB', (44, 44)),
        )
        fake_view._build_thumbnail_image = lambda a, idx, sm: Desktop._build_thumbnail_image(fake_view, a, idx, sm)
        fake_view.visible_thumbnails = lambda: Desktop.visible_thumbnails(fake_view)
        Desktop.visible_thumbnails(fake_view)
        self.assertEqual(len(tasks), 1)
        work_fn, done_fn = tasks[0][1], tasks[0][2]
        with patch('scripts.coralai_desktop.ImageTk.PhotoImage', side_effect=lambda im, **kw: f'photo:{id(im)}'):
            decoded=work_fn()
            self.assertEqual(len(decoded), 24)
            done_fn(decoded)
        # Re-scanning already populated rows must not touch cache or queue more work
        tasks.clear()
        fake_view.entries._children = [f'e{i}' for i in range(24)]
        Desktop.visible_thumbnails(fake_view)
        self.assertEqual(tasks, [])

        details_src = inspect.getsource(Desktop.update_details)
        self.assertIn('pack_forget()', details_src)
        study_src = inspect.getsource(Desktop.open_study)
        self.assertIn('async_call', study_src)

    def test_colony_hsv_display_shape_validation_and_contact_sheet(self):
        import torch
        state = torch.zeros(1, 14, 16, 16)
        state[0, 0, 2, 2] = 0.8
        state[0, 1, 2, 2] = 0.5
        state[0, 13] = -1.0
        state[0, 13, 3:6, 3:6] = 0.0
        state[0, 13, 8:11, 8:11] = 3.0
        img = render_colony_hsv_rgb(state)
        self.assertEqual(img.size, (16, 16))
        arr = np.asarray(img)
        self.assertFalse(np.array_equal(arr[4, 4], arr[9, 9]))
        self.assertLess(arr[0, 0].sum(), 60)
        with self.assertRaises(ValueError):
            render_colony_hsv_rgb(torch.zeros(1, 3, 8, 8))

        atlas = next(a for a in AtlasLibrary().archives if a.kind == 'original').load()
        hsv_img, prov = derived_display(atlas, atlas.entries[0], mode='hsv')
        self.assertEqual(hsv_img.size, (48, 48))
        self.assertEqual(prov['renderer'], COLONY_HSV_RGB)
        with tempfile.TemporaryDirectory() as tmp:
            hsv_dir = export_contact_sheet(atlas, tmp, tile=64, columns=8, derived=True, display_mode='hsv')
            meta = read_json(hsv_dir / 'export.json')
            self.assertEqual(meta['renderer'], HSV_DISPLAY_LEGEND)

    def test_shape_validation_and_recent_runs_list(self):
        catalog = Catalog()
        handmade = next(p for p in catalog.presets if p.label == 'Handmade')
        ring = next(p for p in catalog.presets if 'Food: ring' in p.label)
        self.assertEqual(validate_shape_for_config(handmade.config, 200), 200)
        self.assertEqual(validate_shape_for_config(ring.config, 400), 400)
        with self.assertRaises(ValueError):
            validate_shape_for_config(ring.config, 100)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, seed in (('20261206T010000_aaa', 42), ('20261206T020000_bbb', 43)):
                job = root / name
                (job / 'control').mkdir(parents=True)
                atomic_json(job / 'config.json', {'seed': seed, 'shape': 100, 'steps': 500})
                atomic_json(job / 'control/status.json', {'status': 'completed', 'completed_updates': 500})
                atomic_json(job / 'launch.json', {'execution_id': name})
            runs = Workbench(storage=root).recent_runs()
            self.assertEqual([r['execution_id'] for r in runs], ['20261206T020000_bbb', '20261206T010000_aaa'])
            self.assertEqual(runs[0]['seed'], 43)

    def test_detect_initial_ui_scale_respects_explicit_and_hidpi(self):
        fake_root = SimpleNamespace(
            tk=SimpleNamespace(call=lambda *a: '1.0'),
            winfo_screenwidth=lambda: 2560,
            winfo_screenheight=lambda: 1440,
        )
        self.assertEqual(detect_initial_ui_scale(fake_root, 1.5), 1.5)
        self.assertEqual(detect_initial_ui_scale(fake_root, None), 1.25)

    def test_configure_wrap_guard(self):
        configured = []
        lbl = SimpleNamespace(configure=lambda **kw: configured.append(kw['wraplength']))
        Desktop._set_wrap(None, (lbl,), 400)
        Desktop._set_wrap(None, (lbl,), 400)
        Desktop._set_wrap(None, (lbl,), 520)
        self.assertEqual(configured, [400, 520])


class NativeDesktopTests(unittest.TestCase):
    def test_teammate_gallery_is_selectable_and_displays_last_saved_world(self):
        try:root=tk.Tk()
        except tk.TclError as error:self.skipTest(f'Desktop unavailable: {error}')
        try:
            with tempfile.TemporaryDirectory() as tmp:
                args=SimpleNamespace(config=None,window_size=(1280,800),ui_scale=1.0,
                    dpi_scale=None,tab='atlases',preferences=Path(tmp)/'preferences.json')
                app=Desktop(root,args)
                root.update()
                index=next(i for i,a in enumerate(app.library.archives) if a.directory.name=='test5')
                item=f'a{index}'
                self.assertEqual(app.archives.item(item,'text'),'Gallery 5 | JAX | 128 worlds')
                parent=app.archives.parent(item)
                self.assertEqual(app.archives.item(parent,'text'),'Saved JAX world galleries | Undated')
                with patch.object(app.model,'start',side_effect=AssertionError('Browsing must not run simulation')), \
                     patch.object(app.jobs,'start',side_effect=AssertionError('Browsing must not start jobs')):
                    app.archives.selection_set(item);app.choose_archive()
                    deadline=time.monotonic()+10
                    while (app.atlas is None or len(app.entries.get_children())!=128) and time.monotonic()<deadline:
                        root.update();time.sleep(.01)
                    self.assertIsNotNone(app.atlas)
                    self.assertEqual(app.atlas.directory.name,'test5')
                    self.assertEqual(len(app.entries.get_children()),128)
                    app.entries.selection_set('e127');app.entries.see('e127');app.choose_entry()
                    deadline=time.monotonic()+10
                    while (app.atlas_viewer.frame is None or app.atlas_viewer.frame.provenance.get('entry_id')!='row:127') and time.monotonic()<deadline:
                        root.update();time.sleep(.01)
                    frame=app.atlas_viewer.frame
                    self.assertIsNotNone(frame)
                    self.assertEqual(frame.provenance['entry_id'],'row:127')
                    np.testing.assert_array_equal(np.asarray(frame.image),np.asarray(app.atlas.entries[127].image()))
                    self.assertIsNone(frame.data.grid);self.assertIsNone(frame.update)
                    self.assertEqual(frame.renderer,'unrecorded')
                    self.assertTrue(app.load_entry_button.instate(['disabled']))
                    self.assertFalse(app.model.active);self.assertFalse(app.jobs.active)
        finally:
            if 'app' in locals():app.pool.shutdown(wait=True)
            try:root.destroy()
            except tk.TclError:pass

    def test_actual_native_widget_entry_focus_deletion_tab_resize_and_wheel(self):
        try:root=tk.Tk()
        except tk.TclError as error:self.skipTest(f'Desktop unavailable: {error}')
        try:
            preference_dir=tempfile.TemporaryDirectory();self.addCleanup(preference_dir.cleanup)
            args=SimpleNamespace(config=None,window_size=(1280,800),ui_scale=1.0,dpi_scale=None,tab='run',preferences=Path(preference_dir.name)/'preferences.json')
            app=Desktop(root,args)
            root.update()
            app.status_text.set('Long active run status '*80);root.update()
            self.assertTrue(app.ui_scale_combo.winfo_ismapped())
            def type_native(widget,text):
                widget.focus_force();root.update()
                for char in text:
                    symbol='space' if char==' ' else char
                    widget.event_generate('<KeyPress>',keysym=symbol)
                    widget.event_generate('<KeyRelease>',keysym=symbol)
                root.update()
            # 1. Seed field editing & validation lifecycle
            app.seed.entry.focus_force();root.update()
            self.assertIs(root.focus_get(),app.seed.entry)
            self.assertGreater(int(app.seed.entry.cget('insertwidth')),0)
            app.seed.entry.delete(0,'end')
            type_native(app.seed.entry,'12345')
            app.seed.entry.icursor(3)
            app.seed.entry.event_generate('<Delete>');root.update()
            self.assertEqual(app.seed.variable.get(),'1235')
            app.seed.entry.event_generate('<BackSpace>');root.update()
            self.assertEqual(app.seed.variable.get(),'125')
            app.seed.entry.event_generate('<Left>');root.update()
            self.assertEqual(app.seed.entry.index('insert'),1)
            app.seed.entry.event_generate('<KP_Enter>');root.update()
            self.assertEqual(app.model.pending['seed'],125)
            app.seed.entry.insert('end',' bad');app.seed.entry.event_generate('<Escape>');root.update()
            self.assertEqual(app.seed.variable.get(),'125')
            app.seed.entry.event_generate('<Tab>');root.update()
            self.assertIs(root.focus_get(),app.food_interval.entry)
            app.world_shape.entry.focus_force();root.update()
            app.world_shape.entry.delete(0,'end');app.world_shape.entry.insert(0,'200')
            app.world_shape.entry.event_generate('<Return>');root.update()
            self.assertEqual(app.model.pending['shape'],200)
            self.assertIn('200 x 200',app.pending_text.get())
            app.ui_scale_var.set('150%');app.change_ui_scale();root.update()
            self.assertAlmostEqual(app.current_ui_scale,1.5)
            from tkinter import font
            first=font.nametofont('TkDefaultFont').metrics('linespace')
            app.apply_ui_scale(1.0);root.update()
            second=font.nametofont('TkDefaultFont').metrics('linespace')
            self.assertGreater(first,second)
            draft=app.seed.variable.get();app.style.theme_use('alt');root.update()
            self.assertEqual(app.seed.variable.get(),draft)
            self.assertEqual(app.style.lookup('TLabel','font'),'TkDefaultFont')
            self.assertGreater(font.nametofont('TkDefaultFont').metrics('linespace'),18)
            self.assertIn('CoralaiEntryFont',font.names(root))
            # 2. Supervised-search target field typing with spaces + mode preview & JAX sizes
            app.book.select(app.launch_tab);root.update()
            app.jax_grid.set('256');app.jax_render_size.set('512')
            jax_plan=app.preview_workload()
            self.assertEqual((jax_plan['spec']['grid'],jax_plan['spec']['render_size']),(256,512))
            app.mode.set('Original supervised target search');app.change_mode();root.update()
            self.assertIn('200x200',app.inherited_summary.get())
            app.target.entry.focus_force();root.update()
            app.target.entry.delete(0,'end')
            type_native(app.target.entry,'dense coral rings')
            app.target.entry.event_generate('<Return>');root.update()
            plan=app.preview_workload()
            self.assertEqual(plan['settings']['prompt'],'dense coral rings')
            # 3. 128-entry archive list navigation, resize, and HiDPI scaling
            app.book.select(app.atlas_tab);root.update()
            idx=next(i for i,a in enumerate(app.library.archives) if a.kind=='legacy' and a.directory.name=='test4')
            app.archives.selection_set(f'a{idx}');root.update()
            deadline=time.monotonic()+5
            while (app.atlas is None or len(app.entries.get_children())<128) and time.monotonic()<deadline:
                root.update();time.sleep(.01)
            self.assertEqual(len(app.entries.get_children()),128)
            root.geometry('1000x700');root.tk.call('tk','scaling',2.0);root.update()
            app.entries.focus_force();app.entries.selection_set('e0');app.entries.focus('e0')
            app.entries.event_generate('<Down>');root.update();self.assertEqual(app.entries.selection(),('e1',))
            before=app.entries.yview();app.entries.event_generate('<Button-5>');root.update()
            self.assertGreaterEqual(app.entries.yview()[0],before[0])
            with patch.object(app,'guard_replacement',return_value=True):
                app.close()
        finally:
            if 'app' in locals() and hasattr(app, 'pool'):
                app.pool.shutdown(wait=True)
            try:root.destroy()
            except tk.TclError:pass


if __name__=='__main__':unittest.main()
