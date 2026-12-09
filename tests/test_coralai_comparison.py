"""Comparison and export regressions use saved artifacts or fixtures, never rollouts."""
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from scripts.coralai_comparison import (Library, Execution, common_updates, compare,
    compatibility, definitions, export_comparison, number)
from scripts.coralai_exports import (Destinations, ExportPanel, EXPORTS, Result, verify_result,
    show_in_folder, copy_path)
from scripts.coralai_workbench import ROOT, read_json, digest, atomic_json
from scripts.coralai_gui_display import export_display, export_contact_sheet
from scripts.coralai_atlas import AtlasLibrary
from scripts.coralai_atlas_jobs import AtlasJobs, action_command, actual_progress


class ComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.library=Library();cls.records=cls.library.discover()
        cls.a=next(r for r in cls.records if r.identity=='study:222')
        cls.b=next(r for r in cls.records if r.identity=='study:228')
        cls.c=next(r for r in cls.records if r.identity=='study:234')

    def test_actual_execution_roles_are_deduplicated_and_frozen(self):
        ids=[r.identity for r in self.records]
        self.assertEqual(len(set(ids)),len(ids))
        self.assertIn('confirm_reference_handmade',self.a.roles)
        summaries=self.library.summaries([self.a,self.b])
        roles={r['role'] for r in summaries['rows']}
        self.assertEqual(roles,{'reference:handmade','reference:baseline','supervised'})
        self.assertIn('two executions within each seed',summaries['meaning'])
        self.assertTrue(any(r.identity.startswith('original-smoke:') for r in self.records))
        self.assertTrue(any(r.identity.startswith('workbench:') for r in self.records))

    def test_exact_timeline_and_missing_captures_without_nearest_or_interpolation(self):
        a=SimpleNamespace(captures={0:{},20:{},40:{}})
        b=SimpleNamespace(captures={10:{},20:{},30:{}})
        c=SimpleNamespace(captures={30:{}})
        self.assertEqual(common_updates([a,b]),[20])
        self.assertEqual(common_updates([a,b,c]),[])
        with self.assertRaisesRegex(ValueError,'actual recorded'):
            compare(self.library,[self.a,self.b],[21,20],'scoring')
        with self.assertRaises(ValueError):compare(self.library,[self.a,self.a],[20,20],'scoring')

    def test_units_entropy_dispatch_and_no_inference_or_subprocess(self):
        with patch('subprocess.Popen',side_effect=AssertionError('No process allowed')),patch(
                'scripts.coralai_comparison.resource_entropy',return_value={'mixed_reference_entropy_bits':-1.25}) as entropy:
            result=self.library.measurements(self.a,40)
        self.assertEqual(entropy.call_count,2)
        self.assertEqual(result['energy_entropy'],-1.25)
        self.assertTrue(0<=result['occupancy']<=1)
        defs=definitions()
        self.assertEqual(defs['controller_diversity']['units'],'bits')
        self.assertEqual(defs['occupancy']['units'],'fraction of grid cells')
        self.assertEqual(defs['resource_entropy']['settings']['primary_bin_width'],.1)
        self.assertEqual(defs['resource_entropy']['settings']['bin_anchor'],0)
        self.assertIn('not ancestry',defs['sampled_content_retention']['definition'])
        self.assertIsNone(number(''))

    def test_saved_measurements_remain_available_without_raw_tensor(self):
        record=deepcopy(self.a)
        record.captures[40].pop('state')
        record.captures[40].pop('checkpoint',None)
        image,frame=self.library.frame(record,40,'scoring')
        self.assertEqual(image.size,(224,224));self.assertEqual(frame['operation'],'recorded scoring pixels')
        measured=self.library.measurements(record,40)
        self.assertIsNotNone(measured['occupancy'])
        self.assertIsNotNone(measured['controller_diversity'])
        self.assertIsNotNone(measured['energy_entropy'])
        with self.assertRaisesRegex(ValueError,'unavailable'):self.library.frame(record,40,'hsv')
        record.captures[0].pop('checkpoint',None)
        source=self.library.metadata(record)
        self.assertEqual(source['initial_controller_identity'],source['initial_controller_provenance']['parameters_sha256'])
        self.assertIn('distinct encoding',source['initial_controller_identity_definition'])

    def test_registry_absence_is_not_replaced_with_genome_id_entropy(self):
        record=deepcopy(self.a);record.identity='fixture:new';record.execution_id=None
        measured=self.library.measurements(record,20)
        self.assertIsNone(measured['controller_diversity'])
        self.assertIn('registry',measured['unavailable']['controller_diversity'])
        persisted=self.library.persistence(record)
        self.assertIsNone(persisted['value']);self.assertEqual(persisted['status'],'missing_mapping')

    def test_unknown_timing_and_incompatible_registry_remain_explicit(self):
        from scripts.coralai_secondary import MappingUnavailable
        record=deepcopy(self.a);record.identity='fixture:new';record.execution_id=None
        with patch('scripts.coralai_comparison.registry',side_effect=MappingUnavailable('unknown architecture')):
            measured=self.library.measurements(record,200)
        self.assertIsNone(measured['controller_diversity'])
        self.assertIn('unknown architecture',' '.join(record.unavailable))
        with patch('scripts.coralai_comparison.resource_entropy',side_effect=ValueError('negative resources')):
            measured=self.library.measurements(self.a,20)
        self.assertIsNone(measured['energy_entropy']);self.assertIn('negative',measured['unavailable']['energy_entropy'])
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp);(path/'frame_states').mkdir();(path/'frame_states/update_0000010.pt').touch()
            unknown=Execution('fixture:unknown','unknown timing',path,{}, {})
            self.library.find_captures(unknown)
            self.assertEqual(unknown.captures,{})
            self.assertIn('No timestamped',unknown.unavailable[0])
        with self.assertRaises(ValueError):number('nan')

    def test_single_execution_and_frozen_within_seed_aggregation_stay_separate(self):
        summary=self.library.summaries([self.a])
        key='late.controller_shannon_bits'
        expected=(float(self.library.execution_rows[222][key])+float(self.library.execution_rows[223][key]))/2
        row=next(r for r in summary['rows'] if r['role']=='reference:handmade' and r['simulation_seed']=='610001')
        self.assertEqual(row[key],expected)
        persisted=self.library.persistence(self.a)
        self.assertEqual(persisted['window'],[100,120,140,160,180,200])
        self.assertEqual(persisted['value'],float(self.library.execution_rows[222]['persistence.late.first_all_samples_retention_fraction']))

    def test_compatibility_exposes_unknown_and_differences_without_paired_claim(self):
        a={'physics':'a','grid':[48,48],'seed':303,'initial_controller_identity':'x','initial_reserve_total':100,
           'measurement_windows':{'persistence':[0,40]}}
        b=a|{'physics':'b','grid':[400,400],'initial_controller_identity':None,'initial_reserve_total':200,
             'measurement_windows':{'persistence':[100,200]}}
        result=compatibility([a,b],[40,200])
        for key in ['physics','grid','initial_controller_identity','initial_reserve_total','capture_updates','measurement_windows']:
            self.assertIn(key,result['differences'])
        self.assertIn('initial_controller_identity',result['unknown'])
        self.assertIn('no controlled or paired claim',result['classification'])
        self.assertNotIn('paired_result',result)

    def test_resource_capture_timestamp_is_checked_before_measurement(self):
        import torch
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp);(run/'frame_states').mkdir()
            state=run/'frame_states/update_0000010.pt'
            torch.save(torch.zeros(1,14,48,48),state)
            torch.save({'completed_update':11},run/'frame_states/resource_0000010.pt')
            record=Execution('fixture:timing','timestamp mismatch',run,{'shape':[48,48]}, {},
                captures={10:{'state':state,'timestamp_basis':'completed update'}})
            with self.assertRaisesRegex(ValueError,'timestamp mismatch'):self.library.state(record,10)

    def test_three_saved_world_export_png_json_manifest_and_actual_times(self):
        with patch('subprocess.Popen',side_effect=AssertionError('No process allowed')):
            images,data=compare(self.library,[self.a,self.b,self.c],[20,40,60],'scoring')
            self.assertFalse(data['synchronized'])
            self.assertEqual([r['completed_update'] for r in data['frames']],[20,40,60])
            with tempfile.TemporaryDirectory(prefix='comparison spaces ') as tmp:
                destination=Path(tmp)/'readable comparison'
                export_comparison(images,data,destination)
                result=verify_result('comparison',destination)
                self.assertEqual(Path(result.main_image).name,'comparison.png')
                manifest=read_json(destination/'manifest.json')
                self.assertEqual(manifest['files']['comparison.png'],digest(destination/'comparison.png'))
                self.assertEqual(read_json(destination/'comparison.json')['measurements'],data['measurements'])
                self.assertTrue(manifest['inputs'])
                # A native 48-grid must fill a readable 420-pixel tile.
                with Image.open(destination/'comparison.png') as sheet:
                    self.assertEqual(sheet.getpixel((11,236)),images[0].getpixel((0,0)))
                self.assertIn('source_identities',manifest)
                with self.assertRaises(FileExistsError):export_comparison(images,data,destination)
                (destination/'comparison.json').write_text('{}')
                with self.assertRaisesRegex(ValueError,'hash'):verify_result('comparison',destination)


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='export spaces ');self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)

    def test_destination_selection_remember_cancel_and_collision(self):
        dest=Destinations(self.root/'prefs.json',self.root/'default exports')
        chosen=self.root/'custom destination';chosen.mkdir()
        dialogs=Mock();dialogs.asksaveasfilename.return_value=str(chosen/'nice image.png')
        path=dest.choose(None,dialogs=dialogs)
        self.assertEqual(path,chosen/'nice image.png')
        self.assertEqual(Destinations(dest.preferences,dest.default).initial(),chosen)
        self.assertEqual(dialogs.asksaveasfilename.call_args.kwargs['initialdir'],dest.default)
        dialogs.askdirectory.return_value=str(chosen)
        self.assertEqual(dest.choose(None,multiple=True,dialogs=dialogs),chosen)
        dialogs.asksaveasfilename.return_value=str(chosen/'wrong.jpg')
        with self.assertRaisesRegex(ValueError,'PNG'):dest.choose(None,dialogs=dialogs)
        dialogs.asksaveasfilename.return_value=''
        before=dest.preferences.read_bytes();self.assertIsNone(dest.choose(None,dialogs=dialogs));self.assertEqual(before,dest.preferences.read_bytes())
        (chosen/'nice image.png').write_bytes(b'old')
        dialogs.asksaveasfilename.return_value=str(chosen/'nice image.png')
        with self.assertRaises(ValueError):dest.choose(None,dialogs=dialogs)
        self.assertEqual((chosen/'nice image.png').read_bytes(),b'old')
        self.assertTrue(EXPORTS.is_relative_to(ROOT));self.assertNotIn('.cache',str(EXPORTS))

    def test_file_manager_selection_spaces_and_folder_fallback(self):
        path=self.root/'image with spaces.png';Image.new('RGB',(2,2)).save(path)
        run=Mock(return_value=SimpleNamespace(returncode=0,stderr=''))
        show_in_folder(path,run=run,which=lambda name:'/usr/bin/'+name)
        command=run.call_args.args[0]
        self.assertEqual(command[0],'gdbus');self.assertIn(path.as_uri(),command[-2])
        self.assertNotIn('shell',run.call_args.kwargs)
        run=Mock(side_effect=[SimpleNamespace(returncode=1,stderr='no bus'),SimpleNamespace(returncode=0,stderr='')])
        show_in_folder(path,run=run,which=lambda name:'/usr/bin/'+name)
        self.assertEqual(run.call_args.args[0],['gio','open',str(path.parent)])
        with self.assertRaisesRegex(ValueError,'Copy path'):
            show_in_folder(path,run=Mock(side_effect=OSError('unavailable')),which=lambda name:None)

    def test_clipboard_copies_absolute_path(self):
        root=Mock();path=self.root/'with spaces'
        copy_path(root,path)
        root.clipboard_clear.assert_called_once();root.clipboard_append.assert_called_once_with(str(path.resolve()))

    def test_multifile_export_verifies_individuals_and_recent_exports(self):
        atlas=next(a for a in AtlasLibrary().archives if a.kind=='legacy' and a.directory.name=='test1').load()
        destination=export_contact_sheet(atlas,self.root,tile=64,columns=2)
        result=verify_result('Contact sheet and individual PNGs',destination)
        self.assertEqual(Path(result.path),destination)
        self.assertEqual(Path(result.main_image).name,'contact_sheet.png')
        files=read_json(result.manifest)['files'];self.assertGreater(len(files),2)
        prefs=Destinations(self.root/'prefs.json',self.root/'default')
        for i in range(15):prefs.add(Result(str(i),str(self.root/str(i)),result.main_image))
        self.assertEqual(len(prefs.recent),12)
        self.assertEqual(Destinations(prefs.preferences,prefs.default).recent[0]['description'],'14')
        Image.new('RGB',(2,2)).save(destination/read_json(destination/'export.json')['entries'][0]['path'])
        with self.assertRaisesRegex(ValueError,'hash'):verify_result('changed',destination)

    def test_single_png_export_destination_and_overwrite_protection(self):
        path=self.root/'chosen image.png'
        export_display(Image.new('RGB',(2,2)),{'renderer':'fixture'},path=path)
        self.assertEqual(verify_result('PNG',path).path,str(path))
        with self.assertRaises(ValueError):export_display(Image.new('RGB',(2,2)),{},path=path)
        Image.new('RGB',(3,3),'red').save(path)
        with self.assertRaisesRegex(ValueError,'hash'):verify_result('changed PNG',path)

    def panel(self):
        tasks=[];desktop=SimpleNamespace(async_call=lambda work,done:tasks.append((work,done)),message=Mock())
        panel=ExportPanel(desktop,self.root/'prefs.json')
        panel.begin=Mock();panel.complete=Mock();panel.failed=Mock()
        return panel,tasks

    def test_async_success_only_after_completion_and_verification(self):
        panel,tasks=self.panel();job=self.root/'job';destination=self.root/'outputs'
        panel.track_job(job,'New high-resolution simulation',destination)
        panel.observe_job(job,{'status':'running'})
        self.assertEqual(tasks,[]);panel.complete.assert_not_called()
        panel.observe_job(job,{'status':'completed'})
        self.assertEqual(len(tasks),1);panel.complete.assert_not_called()
        work,done=tasks.pop();done(work())
        panel.failed.assert_called_once();panel.complete.assert_not_called()
        destination.mkdir();Image.new('RGB',(4,4)).save(destination/'contact_sheet.png')
        panel.track_job(job,'New high-resolution simulation',destination)
        panel.observe_job(job,{'status':'completed'})
        work,done=tasks.pop();done(work())
        panel.complete.assert_called_once();self.assertTrue(Path(panel.complete.call_args.args[0].main_image).is_file())

    def test_async_cancel_retains_partial_path_and_useful_error(self):
        panel,tasks=self.panel();job=self.root/'job';destination=self.root/'partial output'
        panel.track_job(job,'Render',destination)
        panel.observe_job(job,{'status':'interrupted','error':'Cancelled by user'})
        self.assertEqual(tasks,[]);panel.complete.assert_not_called()
        args=panel.failed.call_args.args
        self.assertEqual(args[1],str(destination));self.assertIn('Cancelled',args[2]);self.assertIn(str(job),args[2])

    def test_native_job_output_destination_and_progress_use_chosen_path(self):
        atlas=next(a for a in AtlasLibrary().archives if a.kind=='jax').load()
        fake=Mock();fake.poll.return_value=None
        jobs=AtlasJobs(storage=self.root/'jobs',popen=lambda *a,**k:fake)
        out=self.root/'high res result'
        job=jobs.start({'render_size':512},atlas=atlas,entry=atlas.entries[0],operation='highres',output_dir=out)
        self.addCleanup(jobs.log.close)
        plan=read_json(job/'plan.json');command=action_command(plan,job,None)
        self.assertEqual(command[command.index('--output_dir')+1],str(out))
        out.mkdir();Image.new('RGB',(2,2)).save(out/'row_0000.png')
        progress=actual_progress(job,plan)
        self.assertEqual(progress['evaluated_candidates'],1)
        self.assertIn('new JAX simulation',progress['stage'])


class NativeComparisonTests(unittest.TestCase):
    def test_native_compare_export_result_preview_clipboard_and_recent(self):
        import tkinter as tk
        from scripts.coralai_desktop import Desktop
        try:root=tk.Tk()
        except tk.TclError as error:self.skipTest(f'Display unavailable: {error}')
        app=None
        try:
            with tempfile.TemporaryDirectory(prefix='native comparison ') as tmp:
                tmp=Path(tmp)
                args=SimpleNamespace(config=None,window_size=(1440,900),ui_scale=1.,dpi_scale=None,tab='compare',preferences=tmp/'fonts.json')
                with patch('scripts.coralai_exports.PREFERENCES',tmp/'exports.json'):
                    app=Desktop(root,args)
                app.exports.destinations=Destinations(tmp/'exports.json',tmp/'exports')
                view=app.comparison
                def until(predicate):
                    deadline=time.monotonic()+20
                    while time.monotonic()<deadline:
                        root.update()
                        if predicate():return
                        time.sleep(.01)
                    self.fail('UI did not finish: '+app.message.get()+' | '+view.message.get())
                view.reload();until(lambda:view.library is not None)
                ids=[str(i) for i,r in enumerate(view.records) if r.identity in {'study:222','study:228'}]
                view.tree.selection_set(ids);view.select();until(lambda:view.data is not None)
                self.assertEqual(len(view.images),2)
                self.assertTrue(view.data['synchronized']);self.assertEqual(view.data['frames'][0]['completed_update'],200)
                view.independent.set(True);view.times[0].set(20);view.times[1].set(40);view.render()
                until(lambda:view.data is not None)
                self.assertFalse(view.data['synchronized'])
                with patch('scripts.coralai_exports.filedialog.askdirectory',return_value=str(tmp)):
                    view.export()
                until(lambda:app.exports.current is not None)
                result=app.exports.current
                self.assertTrue(Path(result.main_image).is_file());self.assertEqual(app.exports.path.get(),result.path)
                copy_path(root,app.exports.path.get());self.assertEqual(root.clipboard_get(),result.path)
                with patch('scripts.coralai_exports.show_in_folder') as opener:
                    app.exports.locate();until(lambda:not app.futures);opener.assert_called_once_with(result.path)
                viewer=app.exports.preview();until(lambda:viewer.image is not None)
                viewer.zoom.set('200%');viewer.draw();root.update()
                region=[float(v) for v in viewer.canvas.cget('scrollregion').split()]
                self.assertGreater(region[2],viewer.canvas.winfo_width())
                viewer.zoom.set('Fit');viewer.draw();root.update()
                with Image.open(result.main_image) as saved:self.assertEqual(viewer.image.size,saved.size)
                preview=[w for w in root.winfo_children() if isinstance(w,tk.Toplevel) and w.title().startswith('Export preview')]
                self.assertEqual(len(preview),1)
                app.exports.window.destroy();app.exports.show();root.update()
                self.assertEqual(app.exports.path.get(),result.path)
                self.assertEqual(app.exports.list.size(),1)
        finally:
            if app is not None:app.model.close();app.jobs.close();app.pool.shutdown(wait=True)
            for callback in root.tk.call('after','info'):root.after_cancel(callback)
            root.destroy()


if __name__=='__main__':unittest.main()
