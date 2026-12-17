"""Host adapters and disposable workers only. No simulator or model execution."""
import ctypes
import importlib
import json
import os
from pathlib import Path, PureWindowsPath
import shutil
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from scripts import coralai_portability as host
from external.coralai.coralai import process_control as control


class PortabilityTests(unittest.TestCase):
    def test_git_identity_uses_this_checkout_and_captures_tracked_patch(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'working-tree.patch'
            record = host.git_provenance(patch_path=path)
            # Archive distributions legitimately have no Git metadata.
            if not (host.ROOT/'.git').exists():
                self.assertEqual(record['kind'], 'unversioned')
                self.assertFalse(path.exists())
                return
            expected = subprocess.check_output(['git','rev-parse','HEAD'],cwd=host.ROOT,text=True).strip()
            self.assertEqual(record['head'], expected)
            self.assertEqual(record['kind'], 'git')
            self.assertEqual(record['tracked_diff_sha256'], __import__('hashlib').sha256(path.read_bytes()).hexdigest())

    def test_source_copy_never_inherits_ancestor_git_identity(self):
        # This temporary folder deliberately sits under the real checkout.
        with tempfile.TemporaryDirectory(dir=host.ROOT/'.cache') as tmp, \
                patch.object(host.subprocess,'check_output',side_effect=AssertionError('No ancestor Git lookup')):
            path = Path(tmp)/'working-tree.patch'
            record = host.git_provenance(tmp,patch_path=path)
            self.assertEqual(record['kind'], 'unversioned')
            self.assertIsNone(record['head'])
            self.assertIsNone(record['tracked_diff_sha256'])
            self.assertFalse(record['working_tree_patch_available'])
            self.assertFalse(path.exists())

    def test_missing_git_and_foreign_top_level_remain_unversioned(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); (root/'.git').write_text('unavailable metadata fixture')
            for error in (FileNotFoundError('git'), subprocess.CalledProcessError(128,['git']), subprocess.TimeoutExpired(['git'],10)):
                with patch.object(host.subprocess,'check_output',side_effect=error):
                    self.assertIsNone(host.git_provenance(root)['head'])
            with patch.object(host.subprocess,'check_output',return_value=os.fsencode(root.parent)):
                self.assertEqual(host.git_provenance(root)['kind'], 'unversioned')

    def test_archive_execution_writers_keep_source_and_simulator_identities(self):
        from scripts import coralai_search, coralai_temporal, coralai_illuminate
        import main_illuminate
        missing = dict(kind='unversioned',head=None,branch=None,
            tracked_diff_sha256=None,working_tree_patch_available=False,reason='Archive fixture')
        with tempfile.TemporaryDirectory() as tmp:
            for name,module in [('supervised',coralai_search),('temporal',coralai_temporal),('original_atlas',coralai_illuminate)]:
                output = Path(tmp)/name;output.mkdir()
                with patch.object(module,'git_provenance',return_value=missing), \
                        patch.object(sys,'argv',['main_opt.py','--save_dir',str(output)]):
                    if module is coralai_search:module.provenance(output)
                    elif module is coralai_temporal:module.provenance(SimpleNamespace(),output,{'protected':'identity'})
                    else:record = module.source_record(output)
                if module is not coralai_illuminate:record=json.loads((output/'execution.json').read_text())
                self.assertEqual(record['git'], missing)
                self.assertIsNone(record.get('git_head',record.get('source_commit')))
                self.assertEqual(record['source_sha256']['scripts/coralai_portability.py'],
                    __import__('hashlib').sha256(Path(host.__file__).read_bytes()).hexdigest())
                if module is coralai_illuminate:self.assertTrue(record['simulator_provenance']['source_sha256'])
                if module is coralai_temporal:
                    self.assertFalse((output/'working-tree.patch').exists())
                    self.assertEqual(record['protected_starting_files_sha256'],{'protected':'identity'})
                    self.assertTrue((output/'reproduction.json').is_file())
            with patch.object(main_illuminate,'git_provenance',return_value=missing):
                record=main_illuminate.source_provenance(['main_illuminate.py'])
            self.assertIsNone(record['source_revision'])
            self.assertTrue(record['source_sha256']['main_illuminate.py'])

    def test_interpreter_default_and_explicit_windows_paths(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(host.resolve_interpreter(), sys.executable)
        value = 'C:\\Coral worlds\\Zoë\\Scripts\\python.exe'
        with patch.dict(os.environ, {'CORALAI_PYTHON': value}):
            self.assertEqual(host.resolve_interpreter(), value)
            self.assertEqual(host.resolve_interpreter('/other python'), '/other python')
        with self.assertRaises(ValueError):host.resolve_interpreter('')

    def test_launch_commands_share_resolver_without_shell(self):
        from scripts.coralai_atlas import demo_spec, generation_command
        from scripts.coralai_gui_search import supervised_plan, supervised_command, temporal_plan, temporal_command
        from scripts.coralai_workbench import Catalog
        value = 'C:\\Coral worlds\\Zoë\\Scripts\\python.exe'
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {'CORALAI_PYTHON': value}):
            for backend in ['original', 'jax']:
                self.assertEqual(generation_command(demo_spec(backend), Path(tmp), Path(tmp))[0], value)
            budget = dict(simulation_seed=303, optimizer_seed=1, pop_size=4, n_iters=1)
            config = Catalog().presets[1].config
            a = supervised_plan(budget, 'branching colonies', config)
            b = temporal_plan(budget, config)
            self.assertEqual(supervised_command(a, Path(tmp))[0], value)
            self.assertEqual(temporal_command(b, Path(tmp))[0], value)

    def test_optional_telemetry_and_import_without_resource(self):
        # Import dependencies before hiding the optional standard-library module.
        import main_illuminate
        with patch.dict(sys.modules, {'resource': None}):
            self.assertIsNone(host.peak_rss_mib())
            importlib.reload(main_illuminate)
            module = importlib.import_module('scripts.score_rendering_sensitivity')
            self.assertIsNone(module.peak_rss_mib())
        with patch.object(control.Path, 'read_text', side_effect=OSError('no proc')):
            self.assertIsNone(control.proc_info(999))

    def test_font_does_not_require_system_dejavu(self):
        font = host.image_font(18)
        self.assertGreater(font.getbbox('Food cells')[2], 0)

    def test_explorer_select_fallback_and_errors_keep_path(self):
        from scripts.coralai_exports import show_in_folder
        with tempfile.TemporaryDirectory(prefix='world Zoë ') as tmp:
            path = Path(tmp)/'export image.png';path.write_bytes(b'fixture')
            run = Mock(side_effect=[SimpleNamespace(returncode=1,stderr='select unavailable'),
                                    SimpleNamespace(returncode=0,stderr='')])
            show_in_folder(path, platform='nt', run=run)
            calls = run.call_args_list
            self.assertEqual(calls[0].args[0][1:], ['/select,', str(path)])
            self.assertEqual(calls[1].args[0][1:], [str(path.parent)])
            self.assertNotIn('shell', calls[0].kwargs)
            run.reset_mock();run.side_effect=OSError('desktop unavailable')
            with self.assertRaisesRegex(ValueError, 'Copy path'):show_in_folder(path, platform='nt', run=run)
            run.reset_mock();run.side_effect=None;run.return_value=SimpleNamespace(returncode=0)
            show_in_folder(path.parent, platform='nt', run=run)
            self.assertEqual(run.call_args.args[0][1:], [str(path.parent)])

    def test_manifest_lookup_uses_posix_on_windows(self):
        from scripts.coralai_workbench import Catalog
        base = PureWindowsPath('C:/Coral worlds/results/study')
        with patch('scripts.coralai_workbench.read_json',return_value={'export/confirmation_gallery.png':'abc'}), \
             patch('scripts.coralai_workbench.digest',return_value='abc'):
            path = Catalog.atlas(SimpleNamespace(study=base))
        self.assertEqual(path, base/'export/confirmation_gallery.png')

    def test_relocation_requires_hashes_and_rejects_traversal(self):
        with tempfile.TemporaryDirectory(prefix='relocated Zoë ') as tmp:
            root = Path(tmp);run=root/'.cache/raw/run';run.mkdir(parents=True)
            (run/'meta.json').write_bytes(b'identity 303')
            hashes={'meta.json':__import__('hashlib').sha256(b'identity 303').hexdigest()}
            for old in ['/home/old/repo/.cache/raw/run', 'C:\\old repo\\.cache\\raw\\run']:
                self.assertEqual(host.resolve_recorded(old,root=root/'missing checkout',data_root=root,hashes=hashes),run)
            with self.assertRaisesRegex(ValueError,'hash mismatch'):
                host.resolve_recorded('/old/.cache/raw/run',root=root,hashes={'meta.json':'wrong'})
            with self.assertRaisesRegex(ValueError,'Unsafe'):
                host.resolve_recorded(run,hashes={'../outside':'abc'})
            self.assertEqual(host.recorded_candidates('missing',relative='../outside',root=root),[root/'missing'])

    def test_portable_reproduction_argv_is_not_shell_code(self):
        with tempfile.TemporaryDirectory(prefix='reproduction Zoë ') as tmp:
            root=Path(tmp);output=root/'record';output.mkdir()
            host.write_reproduction(output, ['main_opt.py','--save_dir',str(root/'old'),
                '--coralai_config',str(root/'configs/food.json'),'--target','spaces & literal'],
                {'OMP_NUM_THREADS':'1','TI_OFFLINE_CACHE_FILE_PATH':str(root/'.cache/taichi')}, root=root)
            record=json.loads((output/'reproduction.json').read_text(encoding='utf-8'))
            self.assertEqual(record['argv'][2],'{output}')
            self.assertEqual(record['argv'][4],'{repo}/configs/food.json')
            self.assertEqual(record['argv'][-1],'spaces & literal')
            compile((output/'reproduce.py').read_text(), 'reproduce.py','exec')
            self.assertNotIn('.venv-novelty/bin', (output/'reproduce.py').read_text())

    def test_saved_comparison_relocation_checks_identity_and_capture_bytes(self):
        from scripts.coralai_comparison import Library
        from scripts.coralai_workbench import STUDY, read_json
        folder=STUDY/'evaluations/candidates/000222'
        raw=read_json(folder/'raw_manifest.json')
        source=host.resolve_recorded(raw['run'])
        if not (source/'frame_states/update_0000040.pt').is_file():
            self.skipTest('Local saved raw capture unavailable; no simulation will be started')
        with tempfile.TemporaryDirectory(prefix='saved worlds Zoë ') as tmp:
            target=host.recorded_candidates(raw['run'],root=Path(tmp))[0]
            for name in ['meta.json','config.json','frame_states/update_0000040.pt']:
                (target/name).parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(source/name,target/name)
            with patch.dict(os.environ,{'CORALAI_DATA_ROOT':tmp}):
                library=Library()
                record=library.recorded(folder,STUDY,222,['confirm_reference_handmade'],'study')
                self.assertEqual(record.run,target)
                self.assertEqual(tuple(library.state(record,40).shape),(1,14,48,48))
                (target/'frame_states/update_0000040.pt').write_bytes(b'corrupt')
                with self.assertRaisesRegex(ValueError,'hash mismatch'):library.state(record,40)
                # Missing raw metadata still permits the verified compact PNG.
                (target/'meta.json').unlink()
                record=library.recorded(folder,STUDY,222,['confirm_reference_handmade'],'study')
                image,_=library.frame(record,40,'scoring')
                self.assertEqual(image.size,(224,224))
                self.assertTrue(any('unavailable' in s for s in record.unavailable))

    def test_setup_commands_pin_cpu_and_refuse_existing_environments(self):
        from scripts import setup_windows as setup
        python=PureWindowsPath('C:/Coral worlds/Zoë/Scripts/python.exe')
        commands=setup.install_commands(python)
        self.assertIn('torch==2.7.1+cpu',commands[0])
        self.assertIn('https://download.pytorch.org/whl/cpu',commands[0])
        self.assertIn('--only-binary=:all:',commands[1])
        self.assertIn('--no-deps',commands[2])
        # Platform admission and refusal are independent of venv/pip effects.
        with tempfile.TemporaryDirectory() as tmp, patch.object(setup,'os',SimpleNamespace(name='nt')), \
             patch.object(setup.venv.EnvBuilder,'create') as create:
            with self.assertRaisesRegex(ValueError,'already exists'):setup.setup(tmp)
            create.assert_not_called()

    def test_setup_marks_success_after_verification_without_default_model_download(self):
        from scripts import setup_windows as setup
        with tempfile.TemporaryDirectory() as tmp:
            destination=Path(tmp)/'fresh environment'
            with patch.object(setup,'os',SimpleNamespace(name='nt')), \
                 patch.object(setup.platform,'platform',return_value='Windows fixture'), \
                 patch.object(setup.venv.EnvBuilder,'create',side_effect=lambda p:p.mkdir()), \
                 patch.object(setup.subprocess,'run') as run:
                setup.setup(destination)
                self.assertEqual(run.call_count,4)
                self.assertTrue(all('--download-only' not in c.args[0] for c in run.call_args_list))
                marker=json.loads((destination/'.coralai_setup_complete.json').read_text())
                self.assertFalse(marker['clip_download_requested'])
                self.assertEqual(marker['torch'],'2.7.1+cpu')
                # Failed verification cannot create a completion marker.
                run.side_effect=subprocess.CalledProcessError(1,['fixture pip'])
                failed=Path(tmp)/'partial environment'
                with self.assertRaisesRegex(RuntimeError,'Setup incomplete'):setup.setup(failed)
                self.assertTrue(failed.is_dir())
                self.assertFalse((failed/'.coralai_setup_complete.json').exists())


class WorkerTests(unittest.TestCase):
    def test_checkpoint_archive_metadata_never_discovers_ancestor_git(self):
        import torch
        from scripts.coralai_food_designs import experiment_imports
        experiment_imports()
        from coralai import evolver
        state = torch.zeros(1,14,48,48)
        fixture = SimpleNamespace(substrate=SimpleNamespace(mem=state,w=48,h=48),
            genomes={},genome_keys=[],ages={},combined_weights=[],combined_biases=[],
            timestep=40,energy_offset=0,time_last_cull=0)
        with tempfile.TemporaryDirectory(dir=host.ROOT/'.cache') as tmp:
            root=Path(tmp);source=root/'external/coralai/coralai/evolver.py'
            (root/'scripts').mkdir();(root/'scripts/coralai_portability.py').touch()
            with patch.object(evolver,'__file__',str(source)), \
                    patch('subprocess.check_output',side_effect=AssertionError('No ancestor Git lookup')):
                evolver.SpaceEvolver.save_checkpoint(fixture,root/'output',40)
            checkpoint=root/'output/checkpoint_0000040'
            metadata=json.loads((checkpoint/'meta.json').read_text())
            self.assertIsNone(metadata['git_hash'])
            self.assertEqual(metadata['git_source_state'],'unversioned')
            self.assertEqual(metadata['step'],40)
            self.assertTrue(torch.equal(torch.load(checkpoint/'substrate.pt',weights_only=True),state))

    def test_unversioned_interactive_launch_keeps_fingerprints(self):
        from scripts.coralai_workbench import Workbench
        missing = dict(kind='unversioned',head=None,reason='Archive fixture')
        process = Mock();process.poll.return_value=None
        with tempfile.TemporaryDirectory() as tmp, \
                patch('scripts.coralai_workbench.git_provenance',return_value=missing):
            model=Workbench(storage=tmp,popen=Mock(return_value=process))
            job=model.start()
            try:
                record=json.loads((job/'launch.json').read_text())
                self.assertIsNone(record['git_head'])
                self.assertEqual(record['git'],missing)
                self.assertTrue(record['interface_source_sha256'])
                self.assertTrue((job/'config.json').is_file())
            finally:model._log.close()

    def test_interactive_start_failure_retains_status_and_closes_log(self):
        from scripts.coralai_workbench import Workbench
        with tempfile.TemporaryDirectory() as tmp:
            model=Workbench(storage=tmp,popen=Mock(side_effect=OSError('fixture interpreter unavailable')))
            with self.assertRaisesRegex(OSError,'unavailable'):model.start()
            self.assertEqual(model.status()['status'],'failed')
            self.assertIn('fixture interpreter unavailable',model.status()['error'])
            self.assertIsNone(model._log)
            self.assertFalse(model.active)
            self.assertTrue((model.job/'config.json').is_file())

    @unittest.skipIf(os.name=='nt', 'POSIX ownership refusal')
    def test_stop_refuses_gui_and_reused_pid(self):
        with patch.object(control.os,'killpg') as kill:
            with self.assertRaisesRegex(ValueError,'unowned'):
                control.stop_owned(SimpleNamespace(pid=os.getpid()))
            with patch.object(control,'proc_info',return_value=(1,123,123,'new','S')):
                with self.assertRaisesRegex(ValueError,'identity changed'):
                    control.stop_owned(SimpleNamespace(pid=123,_coralai_identity=(1,123,123,'old','S')))
            kill.assert_not_called()

    def test_windows_bootstrap_is_assigned_before_command_release(self):
        events=[];job=Mock();job.assign.side_effect=lambda p:events.append('assigned')
        process=Mock();process.returncode=None
        process.stdin.write.side_effect=lambda value:events.append(json.loads(value))
        popen=Mock(return_value=process)
        argv=['C:\\World Zoë\\Scripts\\python.exe','-m','scripts.coralai_gui','a b']
        result=control.launch_owned(argv,platform='nt',popen=popen,job_factory=lambda:job,cwd='a b')
        self.assertIs(result,process)
        self.assertEqual(events,['assigned',argv])
        self.assertEqual(popen.call_args.kwargs['creationflags'],0x200)
        self.assertNotIn('start_new_session',popen.call_args.kwargs)
        process.stdin.close.assert_called_once()
        process.returncode=1
        control.stop_owned(process,.1)
        job.terminate.assert_called_once();job.close.assert_called_once()
        process.terminate.assert_not_called()

    def test_failed_containment_never_releases_command(self):
        job=Mock();job.assign.side_effect=OSError('containment refused')
        process=Mock()
        with self.assertRaisesRegex(OSError,'containment refused'):
            control.launch_owned(['not started'],platform='nt',popen=Mock(return_value=process),job_factory=lambda:job)
        process.stdin.write.assert_not_called();process.terminate.assert_called_once();job.close.assert_called_once()

    def test_windows_job_api_sets_kill_on_close_and_closes_handle(self):
        kernel=Mock();kernel.CreateJobObjectW.return_value=123
        job=control.WindowsJob(kernel)
        call=kernel.SetInformationJobObject.call_args
        self.assertEqual(call.args[1],9)
        # JOBOBJECT_EXTENDED_LIMIT_INFORMATION, Windows x64 fixed-width ABI.
        self.assertEqual(call.args[3],144)
        flags=ctypes.cast(call.args[2],ctypes.POINTER(ctypes.c_uint32))[4]
        self.assertEqual(flags,0x2000)
        job.assign(SimpleNamespace(_handle=456));job.terminate();job.close();job.close()
        kernel.AssignProcessToJobObject.assert_called_once_with(123,456)
        kernel.TerminateJobObject.assert_called_once_with(123,1)
        kernel.CloseHandle.assert_called_once_with(123)

    @unittest.skipUnless(sys.platform.startswith('linux'), 'Linux disposable sessions')
    def test_owned_linux_tree_includes_nested_sessions(self):
        self.check_dummy_tree(nested_session=True)

    @unittest.skipUnless(os.name=='nt', 'Native Windows Job Object acceptance pending')
    def test_native_windows_owned_descendants(self):
        self.check_dummy_tree(nested_session=False)

    def check_dummy_tree(self, nested_session):
        from external.coralai.coralai.process_liveness import owner_alive
        with tempfile.TemporaryDirectory(prefix='owned worker Zoë ') as tmp:
            pidfile=Path(tmp)/'child id'
            code = ("import subprocess,sys,time,pathlib; "
                f"p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'],start_new_session={nested_session!r}); "
                "pathlib.Path(sys.argv[1]).write_text(str(p.pid)); time.sleep(60)")
            process=control.launch_owned([sys.executable,'-c',code,str(pidfile)])
            try:
                deadline=time.monotonic()+8
                while not pidfile.exists() and time.monotonic()<deadline:time.sleep(.02)
                self.assertTrue(pidfile.exists(),'dummy child failed to start')
                child=int(pidfile.read_text())
                control.stop_owned(process,.5)
                self.assertIsNotNone(process.poll())
                info=control.proc_info(child)
                if os.name=='nt':
                    deadline=time.monotonic()+5
                    while owner_alive(child) and time.monotonic()<deadline:time.sleep(.02)
                    self.assertFalse(owner_alive(child))
                else:self.assertTrue(info is None or info[-1]=='Z')
            finally:
                if process.poll() is None:control.stop_owned(process,.5)


if __name__=='__main__':unittest.main()
