"""Saved atlas, native-font UI and process tests; no search or model execution."""
from copy import deepcopy
import json
import os
from pathlib import Path
import pickle
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock,patch

import numpy as np
from PIL import Image

from scripts.coralai_workbench import ROOT,Catalog,read_json,atomic_json,digest
from scripts.coralai_atlas import (Atlas,AtlasLibrary,NumericUnpickler,demo_spec,validate_budget,
    generation_command,cached_clip)
from scripts.coralai_atlas_jobs import AtlasJobs,actual_progress,action_command,preflight,stop_group,worker



class AtlasTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.library=AtlasLibrary()

    def test_discovery_includes_teammate_128_world_gallery(self):
        originals=[a for a in self.library.archives if a.backend=='original']
        legacy=[a for a in self.library.archives if a.kind=='legacy']
        self.assertEqual(len(originals),2)
        self.assertEqual(len(legacy),5)
        self.assertEqual([len(a.load().entries) for a in legacy],[64,128,128,128,128])
        self.assertEqual([len(a.load().entries) for a in originals],[4,5])

    def test_teammate_saved_pixels_and_exports_keep_recorded_identity(self):
        from scripts.coralai_gui_policy import gallery_presentation
        from scripts.coralai_gui_display import export_contact_sheet
        from scripts.coralai_exports import verify_result
        atlas=next(a for a in self.library.archives if a.directory.name=='test5')
        expected_hash='5bd0d11aa9d9c97003982e00871d27a85a865c0a95246562a38049dcddf10b1a'
        self.assertEqual(digest(atlas.directory/'pop.pkl'),expected_hash)
        self.assertEqual(digest(atlas.directory/'data.pkl'),'4f1efd84aace12affb031f4a028fddada0e7aed5d96902a0ac6b31798cd8c23a')
        with patch('subprocess.Popen',side_effect=AssertionError('Saved images need no worker')):
            atlas.load()
            group,label,_=gallery_presentation(atlas)
            self.assertIn('Undated',group)
            self.assertEqual(label,'Gallery 5 | JAX | 128 worlds')
            caps=atlas.capabilities()
            self.assertTrue(caps['png_export'])
            self.assertFalse(caps['load_settings']);self.assertFalse(caps['reexecute'])
            with (atlas.directory/'pop.pkl').open('rb') as stream:
                recorded=NumericUnpickler(stream).load()
            for row in (0,63,127):
                expected=np.rint(np.clip(recorded['rgb'][row],0,1)*255).astype(np.uint8)
                np.testing.assert_array_equal(np.asarray(atlas.entries[row].image()),expected)
                self.assertEqual(atlas.entries[row].provenance['legacy_container_sha256'],expected_hash)
                self.assertIsNone(atlas.entries[row].config)
            with tempfile.TemporaryDirectory() as tmp:
                path=atlas.export_png(127,tmp)
                np.testing.assert_array_equal(np.asarray(Image.open(path)),np.asarray(atlas.entries[127].image()))
                sheet=export_contact_sheet(atlas,storage=tmp,tile=56,columns=8)
                result=verify_result('Teammate gallery',sheet)
                manifest=read_json(sheet/'export.json')
                self.assertEqual(len(manifest['entries']),128)
                self.assertEqual(manifest['entries'][-1]['entry_id'],'row:127')
                self.assertEqual(Path(result.main_image),sheet/'contact_sheet.png')

    def test_legacy_pixels_export_without_fabricating_replay_identity(self):
        atlas=next(a for a in self.library.archives if a.kind=='legacy' and a.directory.name=='test4').load()
        caps=atlas.capabilities()
        self.assertFalse(caps['reexecute']);self.assertFalse(caps['load_settings']);self.assertFalse(caps['saved_export'])
        self.assertEqual(atlas.entries[127].identity,'row:127')
        self.assertIn('unavailable',atlas.legend)
        with tempfile.TemporaryDirectory() as tmp:
            png=atlas.export_png(127,tmp)
            np.testing.assert_array_equal(Image.open(png),atlas.entries[127].image_array)
            self.assertEqual(read_json(png.with_suffix('.json'))['entry_id'],'row:127')
            with self.assertRaises(ValueError):Atlas(Path(tmp),'jax','bad','legacy','').load()
        import io
        with self.assertRaises(ValueError):NumericUnpickler(io.BytesIO(pickle.dumps(os.system))).load()

    def test_identified_jax_and_original_route_to_distinct_backends(self):
        jax_atlas=next(a for a in self.library.archives if a.kind=='jax').load()
        self.assertEqual(len(jax_atlas.entries),16)
        self.assertTrue(jax_atlas.capabilities()['reexecute'])
        self.assertFalse(jax_atlas.capabilities()['load_settings'])
        self.assertIsNone(jax_atlas.entries[0].config)
        self.assertIn('Genome hue',jax_atlas.legend)
        original=next(a for a in self.library.archives if a.kind=='original').load()
        self.assertEqual([e.identity for e in original.entries],[1,3,4,5])
        self.assertTrue(original.capabilities()['load_settings'])
        self.assertFalse(original.capabilities()['reexecute'])
        self.assertIn('white occupied',original.legend)
        with self.assertRaises(ValueError):Atlas(jax_atlas.directory,'original','bad','jax','').load()

    def test_checksum_and_world_source_checks_are_not_bypassed(self):
        source=next(a for a in self.library.archives if a.kind=='jax')
        with tempfile.TemporaryDirectory() as tmp:
            import shutil
            destination=Path(tmp)/'copy';shutil.copytree(source.directory,destination)
            meta=read_json(destination/'meta.json')
            first=next(iter(meta['world_source_sha256']))
            meta['world_source_sha256'][first]='0'*64
            atomic_json(destination/'meta.json',meta)
            atlas=Atlas(destination,'jax','fixture','jax','').load()
            self.assertFalse(atlas.capabilities()['reexecute'])
            meta['archive_sha256']='0'*64;atomic_json(destination/'meta.json',meta)
            with self.assertRaisesRegex(ValueError,'checksum'):Atlas(destination,'jax','fixture','jax','').load()

    def test_register_generated_copy_is_fresh_and_preserves_original(self):
        source=next(a for a in self.library.archives if a.kind=='jax')
        before=digest(source.directory/'archive.npz')
        with tempfile.TemporaryDirectory() as tmp:
            import shutil
            destination=Path(tmp)/'job/archive';shutil.copytree(source.directory,destination)
            library=AtlasLibrary();first=library.register(destination);second=library.register(destination)
            self.assertIs(first,second)
            self.assertEqual(len(first.load().entries),16)
            first.export_png(0,tmp)
            self.assertEqual(before,digest(source.directory/'archive.npz'))
            meta=read_json(destination/'meta.json');meta['status']='interrupted'
            atomic_json(destination/'meta.json',meta)
            other=AtlasLibrary().register(destination)
            self.assertIn('partial: interrupted',other.label)

    def test_discovery_excludes_export_and_reexecution_copies(self):
        source=next(a for a in self.library.archives if a.kind=='jax')
        import shutil
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for operation in ['generate','export','reexecute']:
                job=root/operation
                shutil.copytree(source.directory,job/'archive')
                atomic_json(job/'plan.json',{'operation':operation})
            with patch('scripts.coralai_atlas.JOBS',root):
                library=AtlasLibrary()
            discovered=[a.directory for a in library.archives if a.directory.is_relative_to(root)]
            self.assertEqual(discovered,[(root/'generate/archive').resolve()])


class JobTests(unittest.TestCase):
    def test_highres_is_identified_as_new_simulation_and_uses_fresh_output(self):
        import main_illuminate as module
        from types import SimpleNamespace
        from substrates.coralai_new import IMPLEMENTATION_VERSION
        metadata={'substrate':{'name':'coralai','implementation_version':IMPLEMENTATION_VERSION,'settings':{'grid':8}},
                  'arguments':{'rollout_steps':2},'archive_sha256':'fixture','world_source_sha256':{}}
        archive={'candidate_id':np.array([41]),'eval_key':np.array([[0,303]],dtype=np.uint32),
                 'params':np.zeros((1,2),dtype=np.float32)}
        archive.update({f'base_{key}':np.zeros(1,dtype=np.float32) for key in ['w1','b1','w2','b2']})
        sub=SimpleNamespace(substrate=SimpleNamespace())
        fixture=Mock(return_value={'rgb':np.full((64,64,3),.25,dtype=np.float32)})
        with tempfile.TemporaryDirectory() as tmp,patch.object(module,'load_archive',return_value=(metadata,archive)),patch.object(module.substrates,'create_substrate'),patch.object(module.substrates,'FlattenSubstrateParameters',return_value=sub),patch.object(module.jax,'jit',return_value=fixture):
            path=Path(tmp)/'fresh'
            _,manifest=module.render_archive_highres(Path(tmp),64,path,[41])
            self.assertIn('new JAX simulation',manifest['operation'])
            self.assertEqual(manifest['simulation_executions'],1)
            self.assertEqual(manifest['entries'][0]['eval_key'],[0,303])
            self.assertEqual(manifest['completed_updates_per_execution'],2)
            self.assertTrue((path/'contact_sheet.png').exists())
            fixture.assert_called_once()
            with self.assertRaises(FileExistsError):module.render_archive_highres(Path(tmp),64,path,[41])

    def test_sequential_dispatch_keeps_keys_ids_order_and_unquantized_embeddings(self):
        import main_illuminate as module
        key=np.array([0,303],dtype=np.uint32)
        params=np.array([[.12345,.2],[.23456,.3],[.34567,.4]],dtype=np.float32)
        calls=[]
        def evaluate(k,p,cid):
            calls.append((np.array(k),np.array(p),int(cid)))
            rgb=np.full((2,2,3),p[0],dtype=np.float32)
            # Stand-in for scoring the original float32 render. A premature
            # conversion to uint8 would alter this descriptor.
            return dict(params=p,rgb=rgb,z=np.array([p[0],p[1]],dtype=np.float32),
                        candidate_id=cid,eval_key=k)
        pop=module.evaluate_candidates(evaluate,key,params,41)
        np.testing.assert_array_equal(pop['candidate_id'],[41,42,43])
        np.testing.assert_array_equal(pop['eval_key'],[[0,303]]*3)
        np.testing.assert_array_equal(pop['params'],params)
        np.testing.assert_array_equal(pop['z'],params)
        self.assertEqual([item[2] for item in calls],[41,42,43])
        for i,item in enumerate(calls):
            np.testing.assert_array_equal(item[0],key)
            np.testing.assert_array_equal(item[1],params[i])
            expected=np.full((2,2,3),round(float(params[i,0])*255),dtype=np.uint8)
            np.testing.assert_array_equal(pop['rgb'][i],expected)
            self.assertNotEqual(float(pop['z'][i,0]),float(expected[0,0,0])/255)

    def test_demo_budgets_and_development_seed_validation(self):
        jax=validate_budget(demo_spec())
        self.assertEqual((jax['evaluations'],jax['total_updates']),(6,300))
        self.assertEqual(validate_budget(demo_spec('original'))['total_updates'],1200)
        for change in [{'pop_size':1},{'n_child':0},{'n_iters':1001},{'optimizer_seed':True},
                       {'simulation_seed':610001},{'backend':'invented'},{'pop_size':129}]:
            with self.assertRaises(ValueError):validate_budget(demo_spec()|change)
        with self.assertRaises(ValueError):validate_budget(demo_spec('original')|{'rollout_steps':50})

    def test_cli_argument_lists_dispatch_correctly_and_stay_offline(self):
        job=ROOT/'.cache/GUI path with spaces'
        jax=generation_command(demo_spec(),job,Path('/cache/clip snapshot'))
        original=generation_command(demo_spec('original'),job,Path('/cache/clip snapshot'))
        self.assertIn(str(ROOT/'main_illuminate.py'),jax)
        self.assertIn('--offline',jax)
        self.assertEqual(jax[jax.index('--rollout_steps')+1],'50')
        self.assertEqual(jax[jax.index('--save_dir')+1],str(job/'archive'))
        self.assertIn('scripts.coralai_illuminate',original)
        self.assertNotIn(str(ROOT/'main_illuminate.py'),original)
        self.assertEqual(original[original.index('--eval-seed')+1],'303')

    def test_reexecution_and_export_use_fresh_copy_with_native_cli_checks(self):
        source=next(a for a in AtlasLibrary().archives if a.kind=='jax').load()
        before=digest(source.directory/'archive.npz')
        with tempfile.TemporaryDirectory() as tmp:
            job=Path(tmp)/'new';job.mkdir()
            plan={'operation':'reexecute','backend':'jax','kind':'jax','source':str(source.directory),
                  'entry_id':source.entries[0].identity}
            command=action_command(plan,job,Path('/cached/model'))
            self.assertIn(str(ROOT/'illumination_results/res.py'),command)
            self.assertIn('--candidate_ids',command)
            self.assertEqual(command[command.index('--run_dir')+1],str(job/'archive'))
            self.assertEqual(before,digest(source.directory/'archive.npz'))
            with self.assertRaises(FileExistsError):action_command(plan,job,Path('/cached/model'))

    def test_missing_dependencies_fail_before_backend_start(self):
        with patch('scripts.coralai_atlas_jobs.importlib.util.find_spec',return_value=None):
            with self.assertRaisesRegex(ValueError,'Nothing was installed'):preflight()
        with tempfile.TemporaryDirectory() as tmp:
            job=Path(tmp);atomic_json(job/'plan.json',{'operation':'generate','backend':'jax','owner_pid':os.getpid()})
            with patch('scripts.coralai_atlas_jobs.preflight',side_effect=ValueError('Pinned model missing')),\
                 patch('scripts.coralai_atlas_jobs.signal.signal'),patch('scripts.coralai_atlas_jobs.subprocess.Popen') as launch:
                worker(job)
            self.assertFalse(launch.called)
            self.assertEqual(read_json(job/'status.json')['status'],'failed')
            self.assertIn('Pinned model missing',read_json(job/'status.json')['error'])

    def test_spawn_failure_and_cancel_before_backend_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            jobs=AtlasJobs(tmp,Mock(side_effect=OSError('Interpreter missing')))
            with self.assertRaises(OSError):jobs.start(demo_spec())
            self.assertEqual(jobs.status()['status'],'failed')
            self.assertFalse(jobs.active)
        with tempfile.TemporaryDirectory() as tmp:
            job=Path(tmp)
            atomic_json(job/'plan.json',{'operation':'generate','backend':'jax','owner_pid':os.getpid()})
            atomic_json(job/'cancel.json',{'cancel':True})
            with patch('scripts.coralai_atlas_jobs.preflight',return_value=None),\
                 patch('scripts.coralai_atlas_jobs.signal.signal'),patch('scripts.coralai_atlas_jobs.subprocess.Popen') as launch:
                worker(job)
            self.assertFalse(launch.called)
            self.assertEqual(read_json(job/'status.json')['status'],'interrupted')

    def test_no_teammate_wording_in_active_atlas_discovery_and_world_sources_preserved(self):
        atlas_src=(ROOT/'scripts/coralai_atlas.py').read_text().lower()
        self.assertNotIn('teammate',atlas_src)
        for atlas in AtlasLibrary().archives:
            self.assertNotIn('teammate',atlas.attribution.lower())
        jax_atlas=next(a for a in AtlasLibrary().archives if a.kind=='jax').load()
        self.assertTrue(jax_atlas.capabilities()['reexecute'])

    def test_jax_grid_render_size_supervised_progress_and_highres_export_command(self):
        import main_illuminate
        parsed=main_illuminate.parse_args(['--save_dir','/tmp/x','--grid','256','--render_size','512'])
        self.assertEqual((parsed.grid,parsed.render_size),(256,512))
        spec=validate_budget(demo_spec('jax')|{'grid':512,'render_size':768})
        self.assertEqual((spec['grid'],spec['render_size']),(512,768))
        cmd=generation_command(spec,ROOT/'.cache/job',Path('/cache/clip'))
        self.assertEqual(cmd[cmd.index('--grid')+1],'512')
        self.assertEqual(cmd[cmd.index('--render_size')+1],'768')
        with self.assertRaises(ValueError):
            validate_budget(demo_spec('original')|{'grid':100})
        with self.assertRaises(ValueError):
            validate_budget(demo_spec('jax')|{'grid':16})
        with self.assertRaises(ValueError):
            validate_budget(demo_spec('jax')|{'render_size':2048})

        with tempfile.TemporaryDirectory() as tmp:
            job=Path(tmp)/'sup'
            (job/'search/default/seed_303').mkdir(parents=True)
            (job/'search/candidates/g00_c00/seed_303').mkdir(parents=True)
            (job/'search/default/seed_303/scores.json').write_text('{}')
            (job/'search/candidates/g00_c00/seed_303/scores.json').write_text('{}')
            (job/'search/candidates/g00_c00/multi_seed_summary.json').write_text('{}')
            (job/'backend.log').write_text('line1\nline2\n')
            prog=actual_progress(job,{'operation':'supervised','backend':'original','spec':{'pop_size':1}})
            self.assertEqual(prog['evaluated_candidates'],2)
            self.assertEqual(prog['completed_iterations'],1)
            self.assertIn('line2',prog['log_tail'])

        source=next(a for a in AtlasLibrary().archives if a.kind=='jax')
        before=digest(source.directory/'archive.npz')
        with tempfile.TemporaryDirectory() as tmp:
            job=Path(tmp)/'hr';job.mkdir()
            plan={'operation':'highres','backend':'jax','kind':'jax','source':str(source.directory),'render_size':512}
            hr_cmd=action_command(plan,job,None)
            self.assertEqual(hr_cmd[hr_cmd.index('--render_size')+1],'512')
            self.assertEqual(hr_cmd[hr_cmd.index('--output_dir')+1],str(job/'highres'))
            self.assertEqual(before,digest(source.directory/'archive.npz'))

    def test_progress_hook_is_optional_and_reports_completed_work(self):
        from types import SimpleNamespace
        import main_illuminate
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'progress.json'
            main_illuminate.publish_progress(SimpleNamespace(progress_file=None),'disabled',0,0)
            self.assertFalse(path.exists())
            main_illuminate.publish_progress(SimpleNamespace(progress_file=path),'initial batch',4,0)
            self.assertEqual(read_json(path),{'stage':'initial batch','evaluated_candidates':4,'completed_iterations':0})

    def test_duplicate_guard_progress_cancel_and_fresh_jobs(self):
        process=Mock();process.poll.return_value=None
        with tempfile.TemporaryDirectory() as tmp:
            calls=[]
            def launch(command,**kwargs):calls.append((command,kwargs));return process
            jobs=AtlasJobs(tmp,launch)
            first=jobs.start(demo_spec())
            self.assertTrue(calls[0][1]['start_new_session'])
            self.assertEqual(calls[0][1]['env']['HF_HUB_OFFLINE'],'1')
            with self.assertRaises(ValueError):jobs.start(demo_spec())
            atomic_json(first/'progress.json',{'evaluated_candidates':4,'completed_iterations':0})
            self.assertEqual(actual_progress(first,read_json(first/'plan.json'))['evaluated_candidates'],4)
            jobs.cancel();self.assertTrue((first/'cancel.json').exists())
            process.poll.return_value=-15
            self.assertEqual(jobs.status()['status'],'interrupted')
            second=jobs.start(demo_spec())
            self.assertNotEqual(first,second)
            atomic_json(second/'status.json',{'status':'completed'})
            process.poll.return_value=0
            self.assertEqual(jobs.status()['status'],'completed')

    def test_reexecution_copy_is_not_presented_as_newly_generated_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            jobs=AtlasJobs(tmp)
            jobs.job=Path(tmp)/'job';(jobs.job/'archive').mkdir(parents=True)
            (jobs.job/'archive/archive.npz').write_bytes(b'fixture')
            for operation in ['export','reexecute']:
                atomic_json(jobs.job/'plan.json',{'operation':operation})
                self.assertIsNone(jobs.generated_archive)
            atomic_json(jobs.job/'plan.json',{'operation':'generate'})
            self.assertEqual(jobs.generated_archive,jobs.job/'archive')

    @unittest.skipUnless(sys.platform.startswith('linux'), 'Linux /proc process-group check')
    def test_cancel_terminates_real_dummy_descendants(self):
        # No simulator: exercise an actual CLI process group with a sleeping child.
        with tempfile.TemporaryDirectory() as tmp:
            pidfile=Path(tmp)/'child'
            code="import subprocess,sys,time,pathlib; p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)']); pathlib.Path(sys.argv[1]).write_text(str(p.pid)); time.sleep(30)"
            process=subprocess.Popen([sys.executable,'-c',code,str(pidfile)],start_new_session=True)
            try:
                deadline=time.monotonic()+3
                while not pidfile.exists() and time.monotonic()<deadline:time.sleep(.01)
                self.assertTrue(pidfile.exists())
                child=int(pidfile.read_text())
                stop_group(process,.3)
                self.assertIsNotNone(process.poll())
                stat=Path(f'/proc/{child}/stat')
                self.assertTrue(not stat.exists() or stat.read_text().split()[2]=='Z')
            finally:
                if process.poll() is None:stop_group(process,.3)

    def test_sequential_candidate_evaluation_avoids_large_vmap_and_keeps_uint8_rgb(self):
        import main_illuminate
        main_src=Path(main_illuminate.__file__).read_text()
        self.assertNotIn('jax.vmap(evaluate)',main_src)
        calls=[]
        def fake_eval(key,params,cid):
            calls.append(int(cid))
            rgb=np.full((8,8,3),0.5,dtype=np.float32)
            return {'params':params,'rgb':rgb,'z':np.ones(4,dtype=np.float32),'candidate_id':cid,'eval_key':key}
        prog=[]
        pop=main_illuminate.evaluate_candidates(fake_eval,np.array([0,1],dtype=np.uint32),np.zeros((3,5),dtype=np.float32),10,on_progress=prog.append)
        self.assertEqual(calls,[10,11,12])
        self.assertEqual(prog,[1,2,3])
        self.assertEqual(pop['rgb'].dtype,np.uint8)
        self.assertEqual(len(pop['rgb_float_sha256']),3)


if __name__=='__main__':unittest.main()
