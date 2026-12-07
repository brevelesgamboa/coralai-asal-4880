"""Background CLI jobs, preflight and cancellation for both atlas backends."""
from copy import deepcopy
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import uuid

from scripts.coralai_atlas import (ROOT,JOBS,INTERPRETER,CLIP_WEIGHT_SHA,Atlas,validate_budget,
    cached_clip,generation_command)
from scripts.coralai_workbench import Catalog,read_json,atomic_json,digest
from external.coralai.coralai.process_liveness import owner_alive

TERMINAL={'completed','interrupted','failed'}


def preflight(needs_model=True):
    required=['jax','jaxlib','flax','evosax','transformers','numpy','PIL','torch','taichi','neat']
    missing=[name for name in required if importlib.util.find_spec(name) is None]
    if missing:raise ValueError('Missing dependencies: '+', '.join(missing)+'. Nothing was installed.')
    if not needs_model:return None
    clip=cached_clip()
    if digest(clip/'flax_model.msgpack')!=CLIP_WEIGHT_SHA:
        raise ValueError('Cached CLIP weight fingerprint differs from the pinned model; no download attempted')
    return clip


def action_command(plan,job,clip):
    operation=plan['operation']
    if operation in {'supervised','temporal'}:
        from scripts.coralai_gui_search import supervised_command,temporal_command
        return (supervised_command if operation=='supervised' else temporal_command)(plan['spec'],job)
    if operation=='generate':return generation_command(plan['spec'],job,clip)
    source=Path(plan['source'])
    atlas=Atlas(source,plan['backend'],'selected atlas',plan['kind'],'recorded backend').load()
    caps=atlas.capabilities()
    if operation=='highres':
        if atlas.backend!='jax' or not caps['saved_export']:
            raise ValueError(caps.get('reason') or 'High-resolution JAX rendering requires a verified identified JAX archive')
        render_size=int(plan.get('render_size',512))
        command=[str(INTERPRETER),str(ROOT/'illumination_results/res.py'),'--run_dir',str(source),
                 '--render_size',str(render_size),'--output_dir',str(plan.get('output_dir',job/'highres'))]
        if plan.get('entry_id') is not None:
            command.extend(['--candidate_ids',str(plan['entry_id'])])
        return command
    capability='reexecute' if operation=='reexecute' else 'saved_export'
    if not caps[capability]:raise ValueError(caps['reason'])
    if atlas.backend=='jax':
        # Native exporter/re-executor writes beside the archive. Use a fresh
        # copy, retaining the original source, metadata and hashes unchanged.
        target=Path(plan.get('output_dir',job/'archive'))
        shutil.copytree(source,target)
        command=[str(INTERPRETER),str(ROOT/'illumination_results/res.py'),'--run_dir',str(target),'--offline']
        if operation=='reexecute':
            command.extend(['--candidate_ids',str(plan['entry_id'])])
            if clip:command.extend(['--clip_model_path',str(clip)])
        return command
    command=[str(INTERPRETER),'-m','scripts.coralai_illuminate',
             'reexecute' if operation=='reexecute' else 'export',
             '--run-dir',str(source),'--output-dir',str(plan.get('output_dir',job/('reexecution' if operation=='reexecute' else 'export')))]
    if operation=='reexecute':command.extend(['--candidate-id',str(plan['entry_id']),'--raw-dir',str(job/'raw')])
    return command


def _log_tail(job, limit=8):
    for name in ('backend.log', 'worker.log'):
        path = Path(job) / name
        if path.exists():
            lines = [ln for ln in path.read_text(errors='replace').splitlines() if ln.strip()]
            if lines:
                return '\n'.join(lines[-limit:])
    return ''


def actual_progress(job,plan):
    job=Path(job)
    tail=_log_tail(job)
    path=job/'progress.json'
    if path.exists():
        try:
            data=read_json(path)
            if tail and 'log_tail' not in data:data['log_tail']=tail
            return data
        except json.JSONDecodeError:pass
    op=plan.get('operation')
    if op=='generate' and plan['spec']['backend']=='original':
        completed=len(list((job/'archive/candidates').glob('*/candidate.json')))
        return {'stage':'evaluating original candidates','evaluated_candidates':completed,'log_tail':tail}
    if op in {'supervised','temporal'}:
        search=job/'search'
        default_done=len(list((search/'default').glob('seed_*/scores.json')))
        cand_done=len(list((search/'candidates').glob('*/seed_*/scores.json')))
        if op=='temporal':
            default_done=sum((search/name/'scores.json').is_file() for name in ('fixed','hand'))
            cand_done=len(list((search/'candidates').glob('*/scores.json')))
        evaluated=default_done+cand_done
        pop=max(1,int(plan.get('spec',{}).get('pop_size',1)))
        cand_dirs=len(list((search/'candidates').glob('*/multi_seed_summary.json')))
        if op=='temporal':cand_dirs=cand_done
        label='temporal' if op=='temporal' else 'supervised'
        stage=('initializing CLIP and running baseline seeds' if evaluated==0
               else f'{label} search running ({cand_done} candidate executions done)')
        if (search/'completed.json').exists():
            stage=label+' search completed'
        return {'stage':stage,'evaluated_candidates':evaluated,'completed_iterations':cand_dirs//pop,'log_tail':tail}
    if op=='highres':
        rendered=len(list(Path(plan.get('output_dir',job/'highres')).glob('row_*.png')))
        return {'stage':f'rendering {plan.get("render_size", 512)}px new JAX simulation result from saved controllers',
                'evaluated_candidates':rendered,'log_tail':tail}
    if op=='generate' and plan.get('backend')=='jax':
        return {'stage':'initializing offline CLIP and compiling JAX rollout (first batch takes ~10-30s)',
                'evaluated_candidates':0,'completed_iterations':0,'log_tail':tail}
    return {'stage':'backend running; waiting for first completed batch','log_tail':tail}


def stop_group(process,timeout=5):
    """Terminate the CLI and its simulator children, then reap the direct child."""
    try:os.killpg(process.pid,signal.SIGTERM)
    except ProcessLookupError:pass
    try:process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:os.killpg(process.pid,signal.SIGKILL)
        except ProcessLookupError:pass
        process.wait(timeout=5)
    # The leader can exit before a descendant. Ensure no group member survives.
    try:os.killpg(process.pid,signal.SIGKILL)
    except ProcessLookupError:pass


def prepare_inputs(plan,job):
    """Freeze environment inputs before any worker or model can start."""
    if plan['operation'] not in {'supervised','temporal','generate'} or plan['backend']!='original':
        return
    from scripts.coralai_environment_bundle import snapshot_environment
    from external.coralai.experiments.coral_dev.food_design import environment_identity
    spec=plan['spec']
    config=deepcopy(spec['config'] if 'config' in spec else Catalog().presets[1].config)
    config['seed']=spec.get('simulation_seed',config['seed'])
    config=snapshot_environment(config,Path(job)/'inputs/environment')
    spec['config']=config
    settings=deepcopy(spec.get('settings',read_json(ROOT/'configs/asal_novelty_pilot/search.json')))
    if plan['operation']!='supervised':settings['simulation_seed']=config['seed']
    spec['settings']=settings
    plan['environment_identity']=environment_identity(config)
    (Path(job)/'inputs').mkdir(parents=True,exist_ok=True)
    atomic_json(Path(job)/'inputs/config.json',config)
    atomic_json(Path(job)/'config.json',config)
    atomic_json(Path(job)/'search.json',settings)


def worker(job):
    job=Path(job)
    plan=read_json(job/'plan.json')
    interrupted=False
    process=None
    def requested(*_):
        nonlocal interrupted
        interrupted=True
    signal.signal(signal.SIGTERM,requested)
    signal.signal(signal.SIGINT,requested)
    def publish(status,**extra):
        atomic_json(job/'status.json',{'status':status,'job_id':job.name,'operation':plan['operation'],
                    'backend':plan['backend'],**extra})
    try:
        publish('checking requirements',stage='Checking dependencies and local pinned weights')
        needs_model=plan['operation'] not in {'export','highres'}
        if plan['operation']=='reexecute' and plan['backend']=='jax':
            needs_model=read_json(Path(plan['source'])/'meta.json')['foundation_model']['name']=='clip'
        clip=preflight(needs_model)
        if interrupted or (job/'cancel.json').exists():
            publish('interrupted',partial=True);return
        if clip:
            # The original evaluator resolves the pinned model through HF cache.
            os.environ['HF_HUB_CACHE']=str(clip.parents[2])
            os.environ['HUGGINGFACE_HUB_CACHE']=str(clip.parents[2])
        if plan['backend']=='original' and plan['operation'] in {'generate','supervised','temporal'} and not (job/'config.json').exists():
            prepare_inputs(plan,job)
        command=action_command(plan,job,clip)
        atomic_json(job/'command.json',{'argv':command,'cwd':str(ROOT),'clip_snapshot':str(clip) if clip else None,
            'environment':{k:os.environ.get(k) for k in ['JAX_PLATFORMS','HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','OMP_NUM_THREADS']}})
        with (job/'backend.log').open('w') as log:
            process=subprocess.Popen(command,cwd=ROOT,env=os.environ.copy(),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            while process.poll() is None:
                if (job/'cancel.json').exists():interrupted=True
                if not owner_alive(plan.get('owner_pid')):interrupted=True
                if interrupted:
                    publish('cancelling',backend_pid=process.pid,**actual_progress(job,plan))
                    stop_group(process)
                    break
                publish('running',backend_pid=process.pid,**actual_progress(job,plan))
                time.sleep(.15)
        # A cancellation arriving after successful completion does not turn a
        # completed archive into an interrupted result.
        status='completed' if process.returncode==0 else ('interrupted' if interrupted else 'failed')
        if status!='completed':
            meta_path=job/'archive/meta.json'
            if meta_path.exists():
                try:
                    meta=read_json(meta_path)
                    meta.update(status=status,gui_partial_result=True)
                    atomic_json(meta_path,meta)
                except json.JSONDecodeError:pass
        error={}
        if status=='failed':
            tail='\n'.join((job/'backend.log').read_text(errors='replace').splitlines()[-8:])
            error={'error':f'Backend exit {process.returncode}. '+tail}
        publish(status,exit_code=process.returncode,partial=status!='completed',**actual_progress(job,plan),**error)
    except Exception as error:
        if process and process.poll() is None:stop_group(process)
        publish('interrupted' if interrupted else 'failed',error=str(error),partial=True)


class AtlasJobs:
    def __init__(self,storage=JOBS,popen=subprocess.Popen):
        self.storage,self.popen=Path(storage),popen
        self.job=self.process=None
        self.log=None

    @property
    def active(self):return self.process is not None and self.process.poll() is None

    @property
    def generated_archive(self):
        if self.job is None or read_json(self.job/'plan.json')['operation']!='generate':return None
        path=self.job/'archive'
        return path if (path/'archive.npz').exists() or (path/'archive.json').exists() else None

    @property
    def supervised_config(self):
        if self.job is None or read_json(self.job/'plan.json')['operation'] not in {'supervised','temporal'}:return None
        path=self.job/'search/selected_config.json'
        return path if path.exists() else None

    def status(self):
        if self.job is None:return {'status':'ready'}
        path=self.job/'status.json'
        try:result=read_json(path) if path.exists() else {'status':'starting'}
        except json.JSONDecodeError:result={'status':'starting'}
        plan_path=self.job/'plan.json'
        if plan_path.exists():
            try:
                plan=read_json(plan_path)
                if 'operation' not in result:result['operation']=plan.get('operation')
                if 'backend' not in result:result['backend']=plan.get('backend')
                if 'started_epoch' in plan and 'elapsed_seconds' not in result:
                    result['elapsed_seconds']=max(0.0,time.time()-float(plan['started_epoch']))
            except json.JSONDecodeError:pass
        if 'log_tail' not in result or not result.get('log_tail'):
            tail=_log_tail(self.job)
            if tail:result['log_tail']=tail
        exited=self.process is None or self.process.poll() is not None
        if exited and result['status'] not in TERMINAL:
            result.update(status='interrupted' if (self.job/'cancel.json').exists() else 'failed',partial=True,
                          error='Job worker exited before finalization; inspect worker.log and backend.log')
            atomic_json(path,result)
        if exited and self.log:
            self.log.close();self.log=None
        return result

    def start(self,spec=None,*,atlas=None,entry=None,operation='generate',output_dir=None):
        if self.active:raise ValueError('An atlas job is already active')
        if operation not in {'generate','export','reexecute','supervised','temporal','highres'}:raise ValueError('Unsupported atlas operation')
        if operation=='generate':
            spec=validate_budget(spec)
            if 'config' in spec:
                if spec['backend']!='original':raise ValueError('Original food designs cannot be dispatched to JAX')
                from scripts.coralai_gui_search import temporal_plan
                spec=temporal_plan(spec,spec['config'],illumination=True)['spec']
            plan={'operation':operation,'backend':spec['backend'],'spec':spec}
        elif operation in {'supervised','temporal'}:
            from scripts.coralai_gui_search import supervised_plan,temporal_plan
            # Validate again at the worker boundary; preserve the exact target.
            budget=dict(simulation_seed=spec['config']['seed'],optimizer_seed=spec['optimizer_seed'],
                        pop_size=spec['pop_size'],n_iters=spec['n_iters'])
            checked=(supervised_plan(budget,spec['settings']['prompt'],spec['config']) if operation=='supervised'
                     else temporal_plan(budget,spec['config']))
            plan={'operation':operation,'backend':'original','spec':checked}
        elif operation=='highres':
            if not any(entry is candidate for candidate in atlas.entries):
                raise ValueError('Select one recorded entry for the new high-resolution simulation')
            caps=atlas.capabilities()
            if atlas.backend!='jax' or not caps['saved_export']:
                raise ValueError(caps.get('reason') or 'High-resolution render requires a verified identified JAX archive')
            render_size=int((spec or {}).get('render_size',512))
            if not 64<=render_size<=1024:raise ValueError('High-resolution render size must be 64..1024')
            plan={'operation':'highres','backend':'jax','source':str(atlas.directory),'kind':atlas.kind,
                  'render_size':render_size,'entry_id':entry.identity if entry is not None else None}
        else:
            if operation=='reexecute' and not any(entry is candidate for candidate in atlas.entries):
                raise ValueError('Select a recorded entry from this atlas')
            caps=atlas.capabilities()
            if not caps['reexecute' if operation=='reexecute' else 'saved_export']:raise ValueError(caps['reason'])
            plan={'operation':operation,'backend':atlas.backend,'source':str(atlas.directory),'kind':atlas.kind,
                  'entry_id':entry.identity if entry else None}
        if output_dir is not None:
            if operation not in {'export','highres'}:raise ValueError('A visual output destination requires export or highres')
            output_dir=Path(output_dir).resolve()
            if output_dir.exists():raise ValueError('Visual output destination must be fresh')
            output_dir.parent.mkdir(parents=True,exist_ok=True)
            plan['output_dir']=str(output_dir)
        if self.process is not None:self.status()
        self.storage.mkdir(parents=True,exist_ok=True)
        identity=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex
        self.job=self.storage/identity;self.job.mkdir()
        try:
            prepare_inputs(plan,self.job)
        except Exception as error:
            atomic_json(self.job/'plan.json',plan)
            atomic_json(self.job/'status.json',{'status':'failed','error':str(error),'partial':True})
            raise
        plan.update(owner_pid=os.getpid(),started_epoch=time.time(),
                    purpose='GUI demonstration; separate from completed study',
                    integration_source_sha256={path:digest(ROOT/path) for path in
                        ['scripts/coralai_atlas_jobs.py','scripts/coralai_atlas.py','scripts/coralai_desktop.py',
                         'scripts/coralai_gui_controls.py','scripts/coralai_gui_search.py',
                         'scripts/coralai_environment_bundle.py','scripts/coralai_food_designs.py',
                         'configs/coralai_gui_profiles.json']})
        atomic_json(self.job/'plan.json',plan)
        self.log=(self.job/'worker.log').open('w')
        environment=os.environ.copy()
        environment.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',JAX_PLATFORMS='cpu',
                           XLA_PYTHON_CLIENT_PREALLOCATE='false',PYTHONUNBUFFERED='1',
                           MALLOC_TRIM_THRESHOLD_='131072')
        try:
            self.process=self.popen([str(INTERPRETER),'-m','scripts.coralai_atlas_jobs',str(self.job)],
                cwd=ROOT,env=environment,stdout=self.log,stderr=subprocess.STDOUT,start_new_session=True)
        except OSError as error:
            self.process=None;self.log.close();self.log=None
            atomic_json(self.job/'status.json',{'status':'failed','error':str(error),'partial':True})
            raise
        return self.job

    def cancel(self):
        if self.active:atomic_json(self.job/'cancel.json',{'cancel':True})

    def close(self):
        self.cancel()
        if self.active:
            try:self.process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                # The wrapper's handler stops the separate backend process group.
                self.process.terminate()
                try:self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    status=self.status()
                    if status.get('backend_pid'):
                        try:os.killpg(status['backend_pid'],signal.SIGKILL)
                        except ProcessLookupError:pass
                    self.process.kill();self.process.wait(timeout=5)
        return self.status()


if __name__=='__main__':worker(sys.argv[1])
