"""Draft, form and saved-view regressions. No simulations, searches or inference."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as NS
import tempfile
import time
import tkinter as tk
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from scripts.coralai_desktop import Desktop
from scripts.coralai_food_editor import FoodEditor
from scripts.coralai_food_designs import GEOMETRY_FIELDS, geometry_area, generated_mask, library_items
from scripts.coralai_gui_controls import integer, EditBuffer
from scripts.coralai_gui_policy import (Draft, ModeDrafts, SEARCH_CAPABILITIES, protect_draft,
    design_snapshot, example_name, gallery_presentation)
from scripts.coralai_workbench import Catalog, atomic_json
from scripts.coralai_atlas import AtlasLibrary, demo_spec, generation_command
from scripts.coralai_gui_search import supervised_plan, supervised_command, temporal_plan, temporal_command
from scripts.coralai_comparison_ui import ComparisonWorkspace
from external.coralai.experiments.coral_dev.food_design import Design, save_design, load_design


class PolicyTests(unittest.TestCase):
    def test_prompt_maps_before_grab_and_discard_releases_the_caller(self):
        root=Mock();root.grab_current.return_value=None
        window=Mock();shown=[False];exists=[True];actions={}
        window.wait_visibility.side_effect=lambda:shown.__setitem__(0,True)
        def grab():
            if not shown[0]:raise tk.TclError('grab failed: window not viewable')
        window.grab_set.side_effect=grab
        window.winfo_exists.side_effect=lambda:exists[0]
        window.destroy.side_effect=lambda:exists.__setitem__(0,False)
        window.wait_window.side_effect=lambda:actions['Discard']()
        def button(*args,**kwargs):
            actions[kwargs['text']]=kwargs['command']
            return Mock()
        with patch('scripts.coralai_gui_policy.tk.Toplevel',return_value=window), \
             patch('scripts.coralai_gui_policy.ttk.Label'),patch('scripts.coralai_gui_policy.ttk.Frame'), \
             patch('scripts.coralai_gui_policy.ttk.Button',side_effect=button):
            save=Mock()
            self.assertTrue(protect_draft(root,'environment and simulation settings',save))
            save.assert_not_called()
        window.wait_visibility.assert_called_once()
        window.wait_window.assert_called_once()
        self.assertFalse(exists[0])

    def test_save_discard_cancel_and_save_failure(self):
        save = Mock(return_value=Path('/saved'))
        for choice, expected in [('cancel',False),('discard',True),('save',True)]:
            self.assertEqual(protect_draft(None,'design',save,ask=lambda:choice),expected)
        save.assert_called_once()
        self.assertFalse(protect_draft(None,'design',lambda:None,ask=lambda:'save'))

    def test_failed_grab_destroys_the_dialog(self):
        root=Mock();root.grab_current.return_value=None
        window=Mock();window.winfo_exists.return_value=True
        window.grab_set.side_effect=tk.TclError('fixture grab failure')
        with patch('scripts.coralai_gui_policy.tk.Toplevel',return_value=window), \
             patch('scripts.coralai_gui_policy.ttk.Label'),patch('scripts.coralai_gui_policy.ttk.Frame'), \
             patch('scripts.coralai_gui_policy.ttk.Button'):
            with self.assertRaisesRegex(tk.TclError,'fixture grab failure'):
                protect_draft(root,'simulation settings',Mock())
        window.destroy.assert_called_once()
        window.wait_window.assert_not_called()

    def test_actual_changes_and_uncommitted_buffers(self):
        interpreter = tk.Tcl()
        fields = {key:NS(variable=tk.StringVar(interpreter,value=str(value)), model=EditBuffer(value,parse))
            for key,value,parse in [('name','World',str),('width',48,integer(32,512)),('interval',0,integer(0,100)),
                                    ('reserve',20.,float),('area',180,integer(1,2304))]}
        design = Design('World',np.zeros((48,48),np.float32))
        snapshot = lambda:design_snapshot(design,fields,False)
        draft = Draft(snapshot())
        fields['width'].variable.set('048'); self.assertFalse(draft.dirty(snapshot()))
        for key,text in [('name','Changed'),('width',''),('interval','10'),('reserve','30'),('area','200')]:
            old = fields[key].variable.get();fields[key].variable.set(text)
            self.assertTrue(draft.dirty(snapshot()),key)
            fields[key].variable.set(old);self.assertFalse(draft.dirty(snapshot()),key)
        design.capacity[2,3]=1;self.assertTrue(draft.dirty(snapshot()))
        design.capacity[2,3]=0;self.assertFalse(draft.dirty(snapshot()))

    def test_mode_drafts_keep_incomplete_values_and_effective_spec(self):
        drafts=ModeDrafts();spec=demo_spec();spec['pop_size']=8
        original,_,_=drafts.switch('Original supervised target search',spec,{'pop_size':'','n_iters':'7'},'custom')
        self.assertEqual(original['backend'],'original')
        restored,texts,profile=drafts.switch('JAX controller atlas',original,{'pop_size':'12'},'Small development demo')
        self.assertEqual(restored,spec);self.assertEqual(texts,{'pop_size':'','n_iters':'7'});self.assertEqual(profile,'custom')

    def test_modes_validate_only_active_fields_and_keep_commands(self):
        catalog=Catalog();root=Path('/tmp/job with spaces')
        for mode,cap in SEARCH_CAPABILITIES.items():
            with self.subTest(mode=mode):
                spec=demo_spec(cap.backend)
                fields={key:NS(commit=Mock(return_value=key in cap.bounds),entry=Mock()) for key in spec}
                target=NS(commit=Mock(return_value=cap.target),entry=Mock())
                app=NS(mode=NS(get=lambda:mode),spec=deepcopy(spec),launch_inputs=fields,target=target,
                    target_settings={'prompt':'branching colonies'},model=NS(pending=deepcopy(catalog.presets[1].config)))
                app.active_search_fields=lambda:Desktop.active_search_fields(app)
                app.commit=lambda values:Desktop.commit(app,values)
                plan=Desktop.search_plan(app)
                for key in ('n_child','rollout_steps'):
                    if key not in cap.bounds: fields[key].commit.assert_not_called()
                if not cap.target:target.commit.assert_not_called()
                if cap.target:
                    expected=supervised_plan(spec,'branching colonies',app.model.pending)
                    self.assertEqual(plan,expected);self.assertEqual(supervised_command(plan,root),supervised_command(expected,root))
                elif 'temporal' in mode:
                    expected=temporal_plan(spec,app.model.pending)
                    self.assertEqual(plan,expected);self.assertEqual(temporal_command(plan,root),temporal_command(expected,root))
                else:
                    expected=temporal_plan(spec,app.model.pending,illumination=True)['spec'] if cap.backend=='original' else spec
                    self.assertEqual(generation_command(plan['spec'],root,Path('/cached model')),
                                     generation_command(expected,root,Path('/cached model')))
                    self.assertNotIn('prompt',plan['spec'])

    def test_geometry_fields_area_and_specific_spiral_failure(self):
        self.assertEqual(GEOMETRY_FIELDS['two_patches'],('area',))
        self.assertNotIn('inner',GEOMETRY_FIELDS['ring'])
        self.assertEqual(geometry_area('900',32),900)
        with self.assertRaisesRegex(ValueError,'900'):geometry_area('901',32)
        with self.assertRaisesRegex(ValueError,r'implied thickness: .*pitch'):
            generated_mask('spiral',(48,48),500,14.,4.,5.)

    def test_capability_bounds_match_authoritative_plan_validators(self):
        config=Catalog().presets[1].config
        for mode,cap in SEARCH_CAPABILITIES.items():
            def plan(spec):
                if cap.target:return supervised_plan(spec,'cells',config)
                if 'temporal' in mode:return temporal_plan(spec,config)
                if cap.backend=='original':return temporal_plan(spec,config,illumination=True)
                from scripts.coralai_atlas import validate_budget
                return validate_budget(spec)
            for key,(low,high) in cap.bounds.items():
                for value in (low,high):
                    with self.subTest(mode=mode,key=key,value=value):plan(demo_spec(cap.backend)|{key:value})
                for value in (low-1,high+1):
                    with self.subTest(mode=mode,key=key,value=value),self.assertRaises(ValueError):
                        plan(demo_spec(cap.backend)|{key:value})

    def test_display_names_do_not_change_scientific_records(self):
        catalog=Catalog();before=deepcopy(catalog.presets[1].config)
        self.assertIn('Selected by text-guided search',example_name(catalog.presets[1]))
        self.assertEqual(catalog.presets[1].config,before)
        libraries=AtlasLibrary(catalog).archives
        for atlas in libraries:
            identity=(atlas.directory,atlas.label)
            group,label,_=gallery_presentation(atlas)
            if atlas.kind=='legacy':self.assertIn('Undated',group);self.assertNotIn('2026',label)
            if atlas.kind=='study':self.assertIn('Week 14',group)
            self.assertEqual((atlas.directory,atlas.label),identity)
        with tempfile.TemporaryDirectory() as tmp:
            save_design(Design('Human name',np.zeros((48,48),np.float32)),Path(tmp)/'opaque id')
            self.assertEqual(library_items(tmp)[0]['name'],'Human name')

    def test_saved_view_polling_and_export_keep_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            job=Path(tmp);(job/'control').mkdir();(job/'control/live_state.pt').write_bytes(b'not read')
            interpreter=tk.Tcl();banner=tk.StringVar(interpreter,value='Saved world')
            app=NS(model=NS(status=lambda:{'status':'running','completed_updates':2},job=job,
                effective={'seed':303,'shape':48,'steps':40}),jobs=NS(status=lambda:{'status':'idle'},job=None),
                update_actions=Mock(),exports=NS(),last_sim=(0.,0),sim_samples=[(0.,0)],
                status_text=tk.StringVar(interpreter),run_banner=banner,view_kind='saved',view_generation=3,
                live_state=object(),live_static_image=None,live_origin={'execution_id':'saved-world'},
                frame_stamp='saved',frame_update=20,_last_terminal_run=None,busy=False,futures=[])
            Desktop.poll_workers(app)
            self.assertEqual(banner.get(),'Saved world');self.assertEqual(app.futures,[])
            work=[];app.root=None;app._live_mode=lambda:'hsv'
            app.exports=NS(destinations=NS(choose=lambda *a,**k:Path(tmp)/'view.png'),
                           submit=lambda name,path,action:work.append(action))
            from scripts.coralai_world_view import WorldFrame
            app.live_viewer=NS(frame=WorldFrame(Image.new('RGB',(8,8)),
                {'execution_id':'saved-world','completed_updates':20},'fixture'))
            Desktop.export_live(app);work[0]()
            metadata=__import__('json').loads((Path(tmp)/'view.json').read_text())
            self.assertEqual(metadata['execution_id'],'saved-world')
            self.assertEqual(metadata['completed_updates'],20)
            from scripts.coralai_world_view import ViewTransform
            from scripts.coralai_world_view_ui import WorldViewer
            def viewport_dialog(*args, **kwargs):
                Desktop.poll_workers(app)
                return Path(tmp)/'viewport.png'
            app.exports.destinations.choose=viewport_dialog
            viewport=NS(frame=app.live_viewer.frame,transform=ViewTransform((8,8),(100,100)),app=app)
            viewport.transform.fit()
            WorldViewer.export(viewport);work[1]()
            metadata=__import__('json').loads((Path(tmp)/'viewport.json').read_text())
            self.assertEqual(metadata['execution_id'],'saved-world')
            self.assertEqual(metadata['completed_updates'],20)
            from concurrent.futures import Future
            app.view_kind='live';app.frame_stamp=None;app.pool=Mock()
            app.pool.submit.return_value=Future()
            Desktop.poll_workers(app)
            old_state=app.live_state
            app.view_kind='saved';app.view_generation+=1
            app.futures[0][1]({'state':object(),'completed_updates':2})
            self.assertIs(app.live_state,old_state)
            self.assertEqual(app.live_origin['execution_id'],'saved-world')
            app.model.status=lambda:{'status':'completed','completed_updates':40}
            app.refresh_recent_runs=Mock();banner.set('Saved world')
            Desktop.poll_workers(app)
            app.refresh_recent_runs.assert_called_once()
            self.assertEqual(banner.get(),'Saved world')

    def test_no_common_timestamp_never_parses_empty(self):
        interpreter=tk.Tcl();queued=[]
        app=NS(selected=[object(),object()],common=[],timeline=Mock(),sync_toggle=Mock(),
            update=tk.StringVar(interpreter,value=''),independent=tk.BooleanVar(interpreter,value=False),
            times=[tk.StringVar(interpreter,value='20'),tk.StringVar(interpreter,value='40')],
            time_boxes=[Mock(),Mock()],token=0,mode=NS(get=lambda:'scoring'),message=tk.StringVar(interpreter),
            library=object(),desktop=NS(async_call=lambda work,done:queued.append((work,done))))
        ComparisonWorkspace.render(app)
        self.assertTrue(app.independent.get());self.assertEqual(len(queued),1)
        app.sync_toggle.configure.assert_called_with(state='disabled')
        with patch('scripts.coralai_comparison.compare',return_value=([],{})) as compare:
            queued[0][0]()
            self.assertEqual(compare.call_args.args[2],[20,40])

    def test_action_states_follow_worker_and_artifact_state(self):
        names=['start_button','pause_button','resume_button','stop_button','search_start_button',
               'search_cancel_button','search_open_button','search_load_button','load_entry_button']
        app=NS(model=NS(active=True),jobs=NS(active=False,generated_archive=None,supervised_config=None),
               entry=None,atlas=None,**{name:Mock() for name in names})
        Desktop.update_actions(app,{'status':'running'},{} )
        app.pause_button.configure.assert_called_with(state='normal')
        app.resume_button.configure.assert_called_with(state='disabled')
        app.start_button.configure.assert_called_with(state='disabled')
        Desktop.update_actions(app,{'status':'paused'},{} )
        app.pause_button.configure.assert_called_with(state='disabled')
        app.resume_button.configure.assert_called_with(state='normal')
        app.model.active=False;app.jobs.active=True;app.jobs.generated_archive=Path('/saved')
        app.jobs.supervised_config=Path('/selection.json')
        Desktop.update_actions(app,{'status':'completed'},{} )
        app.search_cancel_button.configure.assert_called_with(state='normal')
        app.search_load_button.configure.assert_called_with(state='disabled')
        app.search_open_button.configure.assert_called_with(state='normal')
        app.jobs.active=False;app.entry=NS(config={});app.atlas=NS(backend='original')
        Desktop.update_actions(app,{'status':'completed'},{} )
        app.search_load_button.configure.assert_called_with(state='normal')
        app.load_entry_button.configure.assert_called_with(state='normal')


class NativeUsabilityTests(unittest.TestCase):
    def setUp(self):
        try:self.root=tk.Tk()
        except tk.TclError as error:self.skipTest(f'Display unavailable: {error}')
        self.tmp=tempfile.TemporaryDirectory();self.folder=Path(self.tmp.name)
        self.app=Desktop(self.root,NS(config=None,window_size=(1440,900),ui_scale=1.,dpi_scale=None,
            tab='food',preferences=self.folder/'preferences.json'))
        self.root.update()

    def tearDown(self):
        if not hasattr(self,'app'):return
        self.app.model.close();self.app.jobs.close();self.app.pool.shutdown(wait=True)
        for callback in self.root.tk.call('after','info'):self.root.after_cancel(callback)
        self.root.destroy();self.tmp.cleanup()

    def wait(self,predicate):
        deadline=time.monotonic()+10
        while time.monotonic()<deadline:
            self.root.update()
            if predicate():return
            time.sleep(.01)
        self.fail(self.app.message.get())

    def answer_dialogs(self,choice):
        dialogs=[]
        def respond():
            def find_button(widget):
                for child in widget.winfo_children():
                    if child.winfo_class()=='TButton' and child.cget('text')==choice:return child
                    found=find_button(child)
                    if found is not None:return found
            for window in reversed(self.root.winfo_children()):
                if isinstance(window,tk.Toplevel) and window.title()=='Unsaved changes':
                    if str(window) not in dialogs:dialogs.append(str(window))
                    button=find_button(window)
                    if button is not None:button.invoke()
            self.root.after(10,respond)
        self.root.after(10,respond)
        return dialogs

    def test_discard_switches_spiral_to_ribbon_once_with_queued_selection(self):
        app=self.app
        app.book.select(app.run_tab)
        app.presets.selection_set('p12')
        self.wait(lambda:app._environment_loaded=='p12' and app.live_static_image is not None)
        app.seed.variable.set('777')
        app.food_editor.name.variable.set('Unsaved spiral edit')
        dialogs=self.answer_dialogs('Discard')
        app.presets.selection_set('p9')
        self.root.after_idle(lambda:app.presets.event_generate('<<TreeviewSelect>>'))
        self.wait(lambda:app._environment_loaded=='p9' and app.loaded_label=='Food shape: ribbon (400x400)')
        self.assertEqual(len(dialogs),1)
        self.assertEqual(app.model.pending,app.model.catalog.presets[9].config)
        self.assertEqual(app.presets.selection(),('p9',))
        self.wait(lambda:not app.food_editor.dirty and not app.run_draft.dirty(app.run_snapshot()))
        self.assertNotIn('grab failed',app.message.get())
        self.assertFalse(app.model.active);self.assertFalse(app.jobs.active)
        for index in (10,12,9):
            app.presets.selection_set(f'p{index}')
            self.wait(lambda:app._environment_loaded==f'p{index}' and
                app.live_origin.get('configuration')==app.model.catalog.presets[index].config)
        self.assertEqual(len(dialogs),1)

    def test_cancel_preserves_incomplete_fields_mask_and_previous_selection(self):
        app=self.app
        app.presets.selection_set('p12')
        self.wait(lambda:app._environment_loaded=='p12' and app.live_static_image is not None)
        config=deepcopy(app.model.pending)
        capacity=app.food_editor.model.design.capacity.copy()
        app.seed.variable.set('')
        app.food_editor.name.variable.set('Keep this edit')
        dialogs=self.answer_dialogs('Cancel')
        app.presets.selection_set('p9')
        self.wait(lambda:len(dialogs)==1 and not getattr(app,'_selecting_environment',False))
        self.root.update()
        self.assertEqual(app._environment_loaded,'p12')
        self.assertEqual(app.presets.selection(),('p12',))
        self.assertEqual(app.model.pending,config)
        self.assertEqual(app.seed.variable.get(),'')
        self.assertEqual(app.food_editor.name.variable.get(),'Keep this edit')
        np.testing.assert_array_equal(app.food_editor.model.design.capacity,capacity)
        self.assertTrue(app.food_editor.dirty)

    def test_save_preserves_old_settings_then_switches_despite_selector_refresh(self):
        app=self.app
        app.model.storage=self.folder/'settings'
        with patch('scripts.coralai_food_designs.USER_DESIGNS',self.folder/'library'):
            app.presets.selection_set('p12')
            self.wait(lambda:app._environment_loaded=='p12' and app.live_static_image is not None)
            app.seed.variable.set('777')
            app.food_editor.name.variable.set('Saved spiral edit')
            dialogs=self.answer_dialogs('Save')
            app.presets.selection_set('p9')
            self.wait(lambda:app._environment_loaded=='p9')
            self.wait(lambda:app.live_origin.get('configuration')==app.model.catalog.presets[9].config)
            self.assertEqual(len(dialogs),1)
            saved=[p for p in app.model.storage.glob('settings_*.json') if not p.name.endswith('.provenance.json')]
            self.assertEqual(len(saved),1)
            self.assertEqual(__import__('json').loads(saved[0].read_text())['seed'],777)
            self.assertEqual(library_items(self.folder/'library')[0]['name'],'Saved spiral edit')
            self.assertEqual(app.model.pending,app.model.catalog.presets[9].config)
            self.assertFalse(app.model.active)

    def test_drafts_geometry_staging_and_stale_import(self):
        app=self.app;editor=app.food_editor
        with patch('scripts.coralai_workbench.RAW',self.folder/'raw'),patch('scripts.coralai_food_designs.USER_DESIGNS',self.folder/'library'):
            editor.name.variable.set('Unsaved name');self.assertTrue(editor.dirty)
            with patch('scripts.coralai_food_editor.protect_draft',return_value=False):
                editor.blank()
            self.assertEqual(editor.name.variable.get(),'Unsaved name')
            def cancel_dialog():
                def visit(widget):
                    for child in widget.winfo_children():
                        if child.winfo_class()=='TButton' and child.cget('text')=='Cancel':child.invoke();return True
                        if visit(child):return True
                    return False
                visit(self.root)
            self.root.after(30,cancel_dialog)
            self.assertFalse(editor.guard())  # Actual native modal, programmatic Cancel.
            self.assertEqual(editor.name.variable.get(),'Unsaved name')
            editor.name.variable.set('Untitled food');self.assertFalse(editor.dirty)
            editor.budget.variable.set('invalid while unlocked')
            editor.brush.variable.set('invalid while hidden')
            editor.inner.variable.set('invalid spiral draft')
            editor.tool.set('Ring');editor.show_tool();self.root.update()
            self.assertFalse(editor.inner.winfo_ismapped());self.assertTrue(editor.radius.winfo_ismapped())
            editor.prepare()  # Inactive brush, spiral and budget fields do not block.
            mask=np.zeros((48,48),bool);mask[3:5,7:10]=True;editor.model.change(mask);editor.edited()
            editor.tool.set('Spiral');editor.show_tool()
            editor.inner.variable.set('4');editor.turns.variable.set('5');editor.area.variable.set('500')
            before=editor.model.design.capacity.copy();editor.generate('spiral')
            self.wait(lambda:editor.shape_controls.report is not None)
            self.assertIn('implied thickness:',editor.shape_controls.report['checked'].error)
            self.assertIn('Unapplied:',editor.geometry_message.get())
            np.testing.assert_array_equal(editor.model.design.capacity,before)
            editor.tool.set('Ring');editor.show_tool()
            reference=editor.run_reference();self.assertEqual(editor.run_reference(),reference)
            self.assertEqual(list((self.folder/'library').glob('*')),[])
            saved=editor.save();self.assertEqual(editor.save(),saved)
            self.assertTrue(Path(saved['spec_file']).is_relative_to(self.folder/'library'))
            self.assertEqual(len(library_items(self.folder/'library')),1)
            # Capture callback without running the importer; library completion
            # may finish after the user begins another field edit.
            queued=[]
            with patch.object(app,'async_call',side_effect=lambda work,done:queued.append(done)),patch(
                    'scripts.coralai_food_editor.filedialog.askopenfilename',return_value='portable.zip'):
                editor.import_environment()
            editor.name.variable.set('Keep this new edit')
            queued[0]((saved,deepcopy(app.model.pending)))
            self.assertEqual(editor.name.variable.get(),'Keep this new edit')
            self.assertIn('preserved',app.message.get())

    def test_named_environment_selection_and_cancelled_replacement(self):
        app=self.app;editor=app.food_editor
        with patch('scripts.coralai_food_designs.USER_DESIGNS',self.folder/'library'),patch.object(
                app.model,'start',side_effect=AssertionError('Selection must not start a simulation')):
            a=np.zeros((48,48),np.float32);a[2:5,7:9]=5
            ref=save_design(Design('Named example',a),self.folder/'library'/'opaque id')
            app.environment_source.set('My environments');app.refresh_environment_selector()
            app.presets.selection_set('d0');app.select_environment()
            self.wait(lambda:app.view_kind=='environment' and app.live_static_image is not None)
            self.assertIn('Named example',app.presets.item('d0','text'))
            self.assertEqual(app.model.pending['env_options']['food_design'],ref)
            self.assertFalse(app.model.active)
            self.assertEqual(editor.model.design.capacity.sum(),30.)
            editor.name.variable.set('Keep edited name')
            save_design(Design('A newer import',a),self.folder/'library'/'another id')
            with patch('scripts.coralai_desktop.protect_draft') as guard:
                app.refresh_environment_selector();self.root.update()
                guard.assert_not_called()
            self.assertEqual(app.presets.selection(),('d1',))
            self.assertEqual(editor.name.variable.get(),'Keep edited name')
            app.seed.variable.set('')
            app.environment_source.set('Examples');app.refresh_environment_selector()
            app.presets.selection_set('p0')
            with patch('scripts.coralai_desktop.protect_draft',return_value=False):app.select_environment()
            self.assertEqual(app.seed.variable.get(),'')
            self.assertEqual(app.model.pending['env_options']['food_design'],ref)
            self.assertFalse(app.presets.exists('p2'))

    def test_start_freezes_current_design_and_explicit_run_movement(self):
        from tests.test_coralai_gui import FakeProcess
        app=self.app;editor=app.food_editor;process=FakeProcess()
        app.model.storage=self.folder/'jobs';app.model.popen=Mock(return_value=process)
        with patch('scripts.coralai_workbench.RAW',self.folder/'raw'):
            editor.model.design.capacity[2,3]=5;editor.edited();editor.use()
            editor.model.design.capacity[10,15]=11;editor.edited()
            editor.interval.variable.set('7')
            app.food_interval.variable.set('9');app.food_interval.commit()
            app.seed.variable.set('303');app.steps.variable.set('40')
            app.start_simulation()
            effective=deepcopy(app.model.effective)
            frozen=load_design(effective['env_options']['food_design'])
            self.assertEqual(frozen.capacity[10,15],11)
            self.assertEqual(effective['env_options']['shift_interval'],9)
            self.assertEqual((effective['seed'],effective['steps']),(303,40))
            self.assertTrue(Path(effective['env_options']['food_design']['spec_file']).is_relative_to(app.model.job))
            editor.model.design.capacity.fill(0)
            self.assertEqual(load_design(effective['env_options']['food_design']).capacity.sum(),16)
            app.model.popen.assert_called_once()  # Mock only; no numerical worker.
            self.assertIn('headless_coral.py',app.model.popen.call_args.args[0][1])

    def test_search_buffers_profiles_actions_and_clear(self):
        app=self.app;app.book.select(app.launch_tab);self.root.update()
        self.assertFalse(app.target.winfo_ismapped())
        app.launch_inputs['pop_size'].variable.set('8')
        original=app.preview_workload()
        app.mode.set('Original supervised target search');app.change_mode();self.root.update()
        self.assertTrue(app.target.winfo_ismapped())
        self.assertFalse(app.launch_inputs['n_child'].winfo_ismapped())
        app.target.variable.set('rings with spaces');app.target.commit()
        app.launch_inputs['n_child'].variable.set('invalid and unused')
        plan=app.preview_workload();self.assertEqual(plan['settings']['prompt'],'rings with spaces')
        app.profile.set('Historical 128-world style, current JAX adaptation')
        with self.assertRaisesRegex(ValueError,'Select JAX explicitly'):app.load_profile()
        self.assertEqual(app.mode.get(),'Original supervised target search')
        app.mode.set('JAX controller atlas');app.change_mode();self.root.update()
        self.assertEqual(app.launch_inputs['pop_size'].variable.get(),'8')
        self.assertEqual(app.preview_workload(),original)
        app.launch_inputs['n_iters'].variable.set('2');self.assertIsNone(app.workload_plan)
        app.mode.set('Original supervised target search');app.change_mode();self.root.update()
        self.assertEqual(app.target.variable.get(),'rings with spaces')
        self.assertEqual(app.launch_inputs['n_child'].variable.get(),'invalid and unused')
        self.assertEqual(app.search_plan()['operation'],'supervised')
        app.poll_workers()
        self.assertEqual(str(app.pause_button.cget('state')),'disabled')
        self.assertEqual(str(app.resume_button.cget('state')),'disabled')
        self.assertEqual(str(app.search_cancel_button.cget('state')),'disabled')
        app.clear_view();app.poll_workers();self.assertEqual(app.run_banner.get(),'View cleared')
        app.set_job_progress(None);self.assertEqual(str(app.job_progress_bar.cget('mode')),'indeterminate')
        app.set_job_progress(20);self.assertEqual(app.job_progress_var.get(),20)
