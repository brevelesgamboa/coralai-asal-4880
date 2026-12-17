"""Portable inputs and all original search handoffs, with no simulator or model runs."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import stat
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import zipfile

import numpy as np
from PIL import Image
import torch

from scripts.coralai_environment_bundle import (
    export_bundle, import_bundle, snapshot_environment, save_selected_config, REQUIRED)
from scripts.coralai_food_designs import pending_design, experiment_imports
from scripts.coralai_workbench import Catalog, read_json, atomic_json, digest
from scripts.coralai_gui_search import supervised_plan, temporal_plan
from scripts.coralai_atlas import demo_spec
from scripts.coralai_atlas_jobs import AtlasJobs, action_command
from scripts.coralai_exports import verify_result, Destinations, ExportPanel
from external.coralai.experiments.coral_dev.food_design import (
    Design, SETTINGS, compile_design, load_design, save_design, environment_identity)

experiment_imports()
from coralai.provenance import comparable_configuration, effective_configuration


class BundleTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='portable food with spaces ')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.capacity = np.zeros((48,48), np.float32)
        self.capacity[0,47], self.capacity[17,5], self.capacity[31,12] = 3.5, 8, .125
        self.design = Design('Same human name', self.capacity, dict(SETTINGS,shift_interval=20,shift_cells=2))
        self.reference = save_design(self.design, self.root/'source library/item')
        self.config = pending_design(Catalog().presets[1].config, self.reference)
        self.identity = environment_identity(self.config)

    def bundle(self):
        output = export_bundle(self.reference,self.config,self.root/'export folder')
        return output/'environment.coralai-env.zip'

    def test_unversioned_export_keeps_identity_without_asserting_a_commit(self):
        from scripts.coralai_portability import git_provenance
        identity = git_provenance(self.root)
        with patch('scripts.coralai_environment_bundle.git_provenance',return_value=identity):
            archive = self.bundle()
        with zipfile.ZipFile(archive) as source:
            manifest = json.loads(source.read('bundle.json'))
        provenance = manifest['provenance']
        self.assertIsNone(provenance['source_revision'])
        self.assertEqual(provenance['git']['kind'],'unversioned')
        from scripts.coralai_workbench import ROOT
        self.assertEqual(provenance['source_sha256']['scripts/coralai_portability.py'],
                         digest(ROOT/'scripts/coralai_portability.py'))
        _,config = import_bundle(archive,self.root/'unversioned import')
        self.assertEqual(environment_identity(config),self.identity)

    def rewritten(self, archive, change):
        with zipfile.ZipFile(archive) as source:
            files = {i.filename:source.read(i) for i in source.infolist()}
        change(files)
        output = self.root / ('altered '+str(len(list(self.root.glob('altered*'))))+'.zip')
        with zipfile.ZipFile(output,'w') as target:
            for name,data in files.items():target.writestr(name,data)
        return output

    def test_round_trip_survives_source_removal_and_uses_native_backend(self):
        archive=self.bundle()
        transported=self.root/'another machine.zip';shutil.copyfile(archive,transported)
        shutil.rmtree(self.root/'source library');shutil.rmtree(archive.parent)
        reference,config=import_bundle(transported,self.root/'fresh library')
        np.testing.assert_array_equal(load_design(reference).capacity,self.capacity)
        self.assertEqual(environment_identity(config),self.identity)
        self.assertEqual(config['seed'],self.config['seed'])
        self.assertEqual(config['mutation_enabled'],self.config['mutation_enabled'])
        # Construction of the actual backend is enough to check input dispatch.
        from environments import make_env
        env=make_env(config['env'],config['env_param'],config['env_options'])
        np.testing.assert_array_equal(compile_design(env.food_design)['capacity'],self.capacity)
        self.assertEqual((env.shift_interval,env.shift_cells),(20,2))
        self.assertTrue(Path(reference['spec_file']).is_relative_to(self.root/'fresh library'))

    def test_transport_uses_existing_schema_relative_inputs_and_no_unrelated_data(self):
        archive=self.bundle()
        with zipfile.ZipFile(archive) as source:
            self.assertEqual(set(source.namelist()),REQUIRED|{'bundle.json'})
            config=json.loads(source.read('config.json'))
            spec=json.loads(source.read('environment.json'))
            manifest=json.loads(source.read('bundle.json'))
        self.assertEqual(spec['format'],'original_coralai_food')
        self.assertEqual(config['env_options']['food_design']['spec_file'],'environment.json')
        self.assertEqual(set(manifest['files']),REQUIRED)
        self.assertEqual(manifest['compatibility']['jax'],'unsupported')
        self.assertEqual(manifest['environment_identity'],self.identity)
        self.assertEqual(manifest['files']['config.json'],__import__('hashlib').sha256(
            json.dumps(config,indent=2).encode()+b'\n').hexdigest())

    def test_name_collision_creates_fresh_library_items_without_overwrites(self):
        archive=self.bundle(); library=self.root/'library'
        a,_=import_bundle(archive,library)
        before={p.name:p.read_bytes() for p in Path(a['spec_file']).parent.iterdir()}
        b,_=import_bundle(archive,library)
        self.assertNotEqual(a,b)
        self.assertEqual(load_design(a).name,load_design(b).name)
        self.assertEqual(before,{p.name:p.read_bytes() for p in Path(a['spec_file']).parent.iterdir()})

    def test_missing_or_corrupt_required_assets_leave_library_untouched(self):
        archive=self.bundle(); library=self.root/'library'
        for name in REQUIRED:
            for missing in (True,False):
                def change(files,name=name,missing=missing):
                    if missing:files.pop(name)
                    else:files[name]=b'corrupt'
                bad=self.rewritten(archive,change)
                with self.subTest(name=name,missing=missing),self.assertRaises(ValueError):
                    import_bundle(bad,library)
        self.assertFalse(library.exists())

    def test_optional_results_are_not_required_or_loaded(self):
        archive=self.bundle()
        def change(files):
            manifest=json.loads(files['bundle.json'])
            manifest['files']['optional/results.json']='0'*64
            files['bundle.json']=json.dumps(manifest).encode()
        _,config=import_bundle(self.rewritten(archive,change),self.root/'optional')
        self.assertEqual(environment_identity(config),self.identity)

    def test_manifest_traversal_and_forged_reserve_header_fail_before_allocation(self):
        archive=self.bundle()
        def unsafe(files):
            manifest=json.loads(files['bundle.json']);manifest['files']['../outside']='0'*64
            files['bundle.json']=json.dumps(manifest).encode()
        with self.assertRaisesRegex(ValueError,'path'):
            import_bundle(self.rewritten(archive,unsafe),self.root/'bad')
        def forged(files):
            import io,hashlib
            reserve=io.BytesIO()
            np.lib.format.write_array_header_1_0(reserve,dict(descr='<f4',fortran_order=False,shape=(2**40,2**40)))
            files['reserves.npy']=reserve.getvalue()
            spec=json.loads(files['environment.json'])
            spec['reserves']['sha256']=hashlib.sha256(files['reserves.npy']).hexdigest()
            files['environment.json']=json.dumps(spec).encode()
            config=json.loads(files['config.json'])
            config['env_options']['food_design']['sha256']=hashlib.sha256(files['environment.json']).hexdigest()
            files['config.json']=json.dumps(config).encode()
            manifest=json.loads(files['bundle.json'])
            for name in ('environment.json','reserves.npy','config.json'):
                manifest['files'][name]=hashlib.sha256(files[name]).hexdigest()
            files['bundle.json']=json.dumps(manifest).encode()
        with patch('numpy.load',side_effect=AssertionError('Must validate header before allocation')):
            with self.assertRaisesRegex(ValueError,'header'):
                import_bundle(self.rewritten(archive,forged),self.root/'bad')

    def test_missing_provenance_and_forged_preview_do_not_create_library_items(self):
        archive=self.bundle();library=self.root/'bad'
        def missing(files):
            manifest=json.loads(files['bundle.json']);manifest.pop('provenance')
            files['bundle.json']=json.dumps(manifest).encode()
        with self.assertRaises(ValueError):import_bundle(self.rewritten(archive,missing),library)
        def wrong_preview(files):
            import io,hashlib
            stream=io.BytesIO();Image.new('RGB',(48,48),'white').save(stream,format='PNG')
            files['preview.png']=stream.getvalue()
            manifest=json.loads(files['bundle.json'])
            manifest['files']['preview.png']=hashlib.sha256(files['preview.png']).hexdigest()
            files['bundle.json']=json.dumps(manifest).encode()
        with self.assertRaisesRegex(ValueError,'Preview'):
            import_bundle(self.rewritten(archive,wrong_preview),library)
        self.assertFalse(library.exists())

    def test_unsafe_paths_links_duplicates_and_oversized_inputs_are_rejected(self):
        archive=self.bundle()
        for name in ('../outside','/tmp/outside','C:/outside','a\\b','a/../b','a//b'):
            bad=self.rewritten(archive,lambda files,name=name:files.update({name:b'bad'}))
            with self.subTest(name=name),self.assertRaisesRegex(ValueError,'path'):
                import_bundle(bad,self.root/'bad library')
        with zipfile.ZipFile(archive,'a') as output:
            link=zipfile.ZipInfo('link');link.create_system=3
            link.external_attr=(stat.S_IFLNK|0o777)<<16
            output.writestr(link,'/tmp/outside')
        with self.assertRaisesRegex(ValueError,'path'):import_bundle(archive,self.root/'bad library')
        archive.unlink();archive=self.bundle_new_directory()
        with zipfile.ZipFile(archive,'a') as output:
            with self.assertWarns(UserWarning):output.writestr('mask.png',b'duplicate')
        with self.assertRaisesRegex(ValueError,'duplicate'):import_bundle(archive,self.root/'bad library')
        with patch('scripts.coralai_environment_bundle.MAX_BYTES',1):
            with self.assertRaisesRegex(ValueError,'size'):import_bundle(archive,self.root/'bad library')

    def bundle_new_directory(self):
        return export_bundle(self.reference,self.config,self.root/'second export')/'environment.coralai-env.zip'

    def test_incompatible_version_backend_config_dimensions_and_hashes_fail(self):
        archive=self.bundle()
        for key,value in [('version',2),('backend','jax'),('physics_contract','unknown')]:
            def change(files,key=key,value=value):
                manifest=json.loads(files['bundle.json']);manifest[key]=value
                files['bundle.json']=json.dumps(manifest).encode()
            with self.subTest(key=key),self.assertRaises(ValueError):
                import_bundle(self.rewritten(archive,change),self.root/'invalid')
        for key,value in [('shape',32),('backend','cuda'),('env_param',.5),('steps',0),('infra_decay',float('nan'))]:
            def change(files,key=key,value=value):
                config=json.loads(files['config.json']);config[key]=value
                files['config.json']=json.dumps(config).encode()
                manifest=json.loads(files['bundle.json'])
                manifest['files']['config.json']=__import__('hashlib').sha256(files['config.json']).hexdigest()
                files['bundle.json']=json.dumps(manifest).encode()
            with self.subTest(key=key),self.assertRaises(ValueError):
                import_bundle(self.rewritten(archive,change),self.root/'invalid')

    def test_relocated_config_compares_contents_and_effective_behavior(self):
        copied=snapshot_environment(self.config,self.root/'job inputs')
        self.assertNotEqual(effective_configuration(copied),effective_configuration(self.config))
        self.assertEqual(comparable_configuration(copied),comparable_configuration(self.config))
        changed=deepcopy(copied);changed['env_options']['shift_cells']=3
        self.assertNotEqual(comparable_configuration(changed),comparable_configuration(self.config))
        original=Catalog().presets[1].config
        self.assertEqual(comparable_configuration(original),effective_configuration(original))
        (self.root/'job inputs/mask.png').write_bytes(b'corrupt')
        with self.assertRaises(ValueError):comparable_configuration(copied)

    def test_shared_export_result_verifies_and_previews_existing_image(self):
        archive=self.bundle()
        result=verify_result('Portable environment',archive.parent)
        self.assertEqual(Path(result.main_image),archive.parent/'preview.png')
        destinations=Destinations(self.root/'prefs.json',self.root/'exports')
        destinations.add(result)
        self.assertEqual(destinations.recent[0]['path'],str(archive.parent))
        with patch('scripts.coralai_exports.ImagePreview') as preview:
            panel=SimpleNamespace(current=result,desktop=object())
            ExportPanel.preview(panel)
            preview.assert_called_once_with(panel.desktop,result.main_image)
        archive.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'hash'):verify_result('Portable environment',archive.parent)

    def plans(self):
        spec=demo_spec('original')
        return [supervised_plan(spec,'branching colonies',self.config),
                temporal_plan(spec,self.config),temporal_plan(spec,self.config,illumination=True)]

    def test_all_search_jobs_freeze_mask_and_config_before_worker_dispatch(self):
        import main_opt
        saved=[]
        for plan in self.plans():
            process=Mock();process.poll.return_value=None
            launch=Mock(return_value=process)
            jobs=AtlasJobs(self.root/'jobs',launch)
            operation=plan['operation']
            job=jobs.start(plan['spec'] if operation=='generate' else plan,operation=operation)
            jobs.log.close();jobs.log=None
            launch.assert_called_once()  # Mocked wrapper, never a simulator/model.
            recorded=read_json(job/'plan.json');config=read_json(job/'config.json')
            self.assertEqual(environment_identity(config),self.identity)
            self.assertEqual(recorded['environment_identity'],self.identity)
            self.assertEqual(read_json(job/'inputs/config.json'),config)
            self.assertTrue(Path(config['env_options']['food_design']['spec_file']).is_relative_to(job/'inputs'))
            command=action_command(recorded,job,Path('/unused pinned model'))
            if operation=='generate':
                self.assertIn('scripts.coralai_illuminate',command)
                self.assertEqual(command[command.index('--config')+1],str(job/'config.json'))
            else:
                args=main_opt.parse_args(command[2:])
                module='scripts.coralai_search' if operation=='supervised' else 'scripts.coralai_temporal'
                with patch(module+'.run_search') as execute:main_opt.main(args)
                execute.assert_called_once()
                if operation=='temporal':self.assertTrue(args.coralai_fresh_references)
            saved.append((job,config))
        shutil.rmtree(self.root/'source library')
        for job,config in saved:self.assertEqual(environment_identity(config),self.identity)

    def test_search_validation_rejects_jax_movement_and_grid_incompatibility(self):
        with self.assertRaisesRegex(ValueError,'JAX'):
            AtlasJobs(self.root/'jobs',Mock()).start(demo_spec('jax')|{'config':self.config})
        stationary=deepcopy(self.config);stationary['env_options']['shift_interval']=0
        with self.assertRaisesRegex(ValueError,'shift_interval'):temporal_plan(demo_spec('original'),stationary)
        small=deepcopy(self.config);small['steps']=40
        with self.assertRaisesRegex(ValueError,'200'):temporal_plan(demo_spec('original'),small,illumination=True)
        with self.assertRaises(ValueError):supervised_plan(demo_spec('original'),'cells',self.config|{'backend':'cuda'})

    def test_declared_parameters_preserve_mask_and_selected_artifacts_own_inputs(self):
        from scripts.coralai_search import decode_configuration
        from scripts.coralai_temporal import apply_parameters
        spec=demo_spec('original')
        settings=supervised_plan(spec,'cells',self.config)['settings']
        variants=[decode_configuration(self.config,[.3,.4],settings),
                  apply_parameters(self.config,[.5,.5],temporal_plan(spec,self.config)['settings']['parameters'])]
        selected=[]
        for index,config in enumerate(variants):
            identity=environment_identity(config)
            self.assertEqual(identity['mask_sha256'],self.identity['mask_sha256'])
            self.assertEqual(identity['capacity_sha256'],self.identity['capacity_sha256'])
            folder=self.root/f'selection {index}';folder.mkdir()
            save_selected_config(config,folder/'selected_config.json')
            save_selected_config(config,folder/'selected_config.json')
            selected.append((folder,identity))
        shutil.rmtree(self.root/'source library')
        for folder,identity in selected:
            self.assertEqual(environment_identity(read_json(folder/'selected_config.json')),identity)
            self.assertEqual(read_json(folder/'selected_environment.json')['capacity_sha256'],self.identity['capacity_sha256'])


class EvaluationArtifactTests(unittest.TestCase):
    """Exercise real evaluation/candidate code with a synthetic subprocess and scorer."""
    setUp = BundleTests.setUp
    def synthetic_runner(self, command, **_):
        config=read_json(command[command.index('--config')+1])
        run=Path(command[command.index('--output-dir')+1]);run.mkdir(parents=True)
        from scripts.coralai_environment_bundle import snapshot_environment
        from coralai.provenance import simulator_fingerprint
        effective=snapshot_environment(config,run/'environment')
        # Match the actual headless freeze: effective settings become spec settings.
        from external.coralai.experiments.coral_dev.food_design import trail_settings
        design=load_design(effective['env_options']['food_design'])
        design.settings=trail_settings(design.settings | {k:v for k,v in effective['env_options'].items() if k!='food_design'})
        effective['env_options']['food_design']=save_design(design,run/'effective environment')
        atomic_json(run/'config.json',effective)
        (run/'frame_states').mkdir();(run/'screenshots').mkdir()
        state=torch.zeros(1,14,48,48);state[0,13].fill_(-1);state[0,13,2:5,6:9]=7
        rgb=np.zeros((48,48,3),np.uint8);rgb[...,2]=((state[0,13].numpy()+1)/8*255).astype(np.uint8).T
        for update in range(0,201,20):
            torch.save(state,run/f'frame_states/update_{update:07d}.pt')
            torch.save(dict(completed_update=update,cumulative_delivered=0,cumulative_requested=0,
                cumulative_clipped=0,remaining_capacity=11.625),run/f'frame_states/resource_{update:07d}.pt')
            Image.fromarray(rgb).save(run/f'screenshots/step_{update:07d}.png')
        (run/'checkpoint_0000200').mkdir();torch.save(state,run/'checkpoint_0000200/substrate.pt')
        atomic_json(run/'meta.json',dict(physics_contract='coral_dev_perimeter8_v1',
            simulator_provenance=simulator_fingerprint(),effective_config=effective,
            completed_steps=200,seed=config['seed'],final_checkpoint='checkpoint_0000200',resource_budget={}))
        (run/'step_log.csv').write_text('step,n_alive\n200,9\n')

    def test_actual_temporal_evaluation_accepts_frozen_relocated_inputs_and_records_identity(self):
        from scripts.coralai_temporal import TemporalEvaluator
        settings=temporal_plan(demo_spec('original'),self.config)['settings']
        evaluator=TemporalEvaluator.__new__(TemporalEvaluator)
        evaluator.settings=settings;evaluator.model_sha256='f'*64
        evaluator.scorer=Mock();evaluator.scorer.image_embeddings.return_value=np.tile([[1.,0.]],(10,1))
        config=deepcopy(self.config);config['env_options']['shift_cells']=3
        with patch('scripts.coralai_temporal.subprocess.run',side_effect=self.synthetic_runner) as process:
            score=evaluator.evaluate(config,self.root/'evaluated')
        process.assert_called_once()
        self.assertEqual(score['environment_identity'],environment_identity(config))
        effective=read_json(self.root/'evaluated/effective_config.json')
        shutil.rmtree(self.root/'evaluated/run');shutil.rmtree(self.root/'source library')
        self.assertEqual(environment_identity(effective),score['environment_identity'])
        self.assertTrue(Path(effective['env_options']['food_design']['spec_file']).is_relative_to(self.root/'evaluated/environment'))

    def test_actual_supervised_evaluation_carries_config_and_mask_identity(self):
        from scripts.coralai_search import Evaluator
        from scripts.coralai_rendering import OCCUPANCY
        evaluator=Evaluator.__new__(Evaluator);evaluator.renderer=OCCUPANCY
        evaluator.scorer=Mock();evaluator.scorer.losses.return_value=np.full((10,1),-.5)
        evaluator.text=object()
        with patch('scripts.coralai_search.subprocess.run',side_effect=self.synthetic_runner):
            score=evaluator.evaluate(self.config,303,self.root/'supervised')
        self.assertEqual(score['environment_identity'],self.identity)
        config=read_json(self.root/'supervised/input_config.json')
        shutil.rmtree(self.root/'source library')
        self.assertEqual(environment_identity(config),self.identity)

    def test_actual_candidate_and_archive_export_keep_owned_design_and_identity(self):
        from scripts import coralai_illuminate as illumination
        from tests.test_coralai_illuminate import FixtureEvaluator
        output=self.root/'archive';output.mkdir()
        settings=temporal_plan(demo_spec('original'),self.config)['settings']
        # Fixture writes synthetic states/embeddings only, without model loading.
        evaluator=FixtureEvaluator(settings,output,renderer='occupancy_binary_nearest_v1')
        config=snapshot_environment(self.config,output/'environment')
        record,_=illumination.execute_candidate(evaluator,config,output,self.root/'raw',0,None,[.2,.3],0)
        self.assertEqual(record['environment_identity'],self.identity)
        atomic_json(output/'archive.json',{'retained_ids':[0]})
        destination=self.root/'saved export'
        with patch.object(illumination,'verify_artifacts',return_value={
                'physics_contract':illumination.PHYSICS,'renderer':{'name':'occupancy_binary_nearest_v1'}}):
            illumination.export_saved(output,destination)
        selected=read_json(destination/'candidate_000000/candidate.json')
        shutil.rmtree(output);shutil.rmtree(self.root/'source library')
        self.assertEqual(selected['environment_identity'],self.identity)
        self.assertEqual(environment_identity(selected['config']),self.identity)

    def test_selected_path_relocation_does_not_break_fixed_settings_validation(self):
        from scripts.coralai_search import fixed_settings,decode_configuration
        settings=supervised_plan(demo_spec('original'),'cells',self.config)['settings']
        selected=decode_configuration(self.config,[.3,.4],settings)
        target=self.root/'selected';target.mkdir()
        save_selected_config(selected,target/'selected_config.json')
        selected=read_json(target/'selected_config.json')
        self.assertEqual(fixed_settings(selected,settings),fixed_settings(self.config,settings))


class NativeEnvironmentTests(unittest.TestCase):
    def test_native_export_import_preview_and_three_search_previews_do_not_launch(self):
        import time
        import tkinter as tk
        from scripts.coralai_desktop import Desktop
        try:root=tk.Tk()
        except tk.TclError as error:self.skipTest(f'Display unavailable: {error}')
        app=None
        try:
            with tempfile.TemporaryDirectory(prefix='native portable food ') as temporary:
                folder=Path(temporary)
                args=SimpleNamespace(config=None,window_size=(1440,900),ui_scale=1.,dpi_scale=None,
                    tab='food',preferences=folder/'fonts.json')
                app=Desktop(root,args)
                app.exports.destinations=Destinations(folder/'preferences.json',folder/'exports')
                editor=app.food_editor
                def until(predicate):
                    deadline=time.monotonic()+20
                    while time.monotonic()<deadline:
                        root.update()
                        if predicate():return
                        time.sleep(.01)
                    self.fail(app.message.get())
                a=np.zeros((48,48),np.float32);a[2:6,7:9]=5
                design=Design('Portable native fixture',a,dict(SETTINGS,shift_interval=20,shift_cells=2))
                with patch('scripts.coralai_food_designs.USER_DESIGNS',folder/'library'),patch(
                        'scripts.coralai_environment_bundle.USER_DESIGNS',folder/'imported'),patch(
                        'scripts.coralai_exports.filedialog.askdirectory',return_value=str(folder)),patch(
                        'scripts.coralai_atlas_jobs.AtlasJobs.start',side_effect=AssertionError('No search launch')),patch(
                        'scripts.coralai_workbench.Workbench.start',side_effect=AssertionError('No simulation launch')):
                    editor.replace(design);editor.export_environment()
                    until(lambda:app.exports.current is not None)
                    result=app.exports.current
                    archive=Path(result.path)/'environment.coralai-env.zip'
                    self.assertTrue(archive.is_file())
                    viewer=app.exports.preview();until(lambda:viewer.image is not None)
                    self.assertEqual(viewer.image.size,(48,48))
                    viewer.zoom.set('200%');viewer.draw();root.update()
                    editor.blank()
                    with patch('scripts.coralai_food_editor.filedialog.askopenfilename',return_value=str(archive)):
                        editor.import_environment();until(lambda:editor.reference is not None)
                    np.testing.assert_array_equal(editor.model.design.capacity,a)
                    self.assertIsNotNone(editor.imported_config)
                    editor.use_search();root.update()
                    self.assertEqual(app.book.select(),str(app.launch_tab))
                    self.assertIsNone(editor.imported_config)
                    identity=environment_identity(app.model.pending)
                    for mode in ('Original supervised target search','Original temporal-novelty search','Original configuration atlas'):
                        app.mode.set(mode);app.change_mode()
                        plan=app.preview_workload()
                        config=plan.get('spec',plan)['config']
                        self.assertEqual(environment_identity(config),identity)
                    self.assertFalse(app.model.active);self.assertFalse(app.jobs.active)
        finally:
            if app is not None:app.model.close();app.jobs.close();app.pool.shutdown(wait=True)
            for callback in root.tk.call('after','info'):root.after_cancel(callback)
            root.destroy()


if __name__=='__main__':unittest.main()
