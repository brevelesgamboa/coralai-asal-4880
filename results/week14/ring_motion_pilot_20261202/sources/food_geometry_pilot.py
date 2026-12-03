"""Predeclare, run exactly six serial NEAT Coralai executions, and export saved evidence."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.compare_food_movement import ENV
from scripts.compare_trail_reference import require,sha256,save_json,write_csv,load_state,load_resource
from scripts.food_movement_records import validate_run_identity
from scripts.analyze_food_movement import initial_controller_equality
from scripts.measure_behavior_change import read_cell_events,churn_metrics
from scripts.temporal_robustness import change_summary
from scripts.score_entropy import shannon_bits
from scripts.dense_food_reversal import load_visual,display_rgb,panel,endpoint_metrics,verify_kernel
from scripts.render_food_gui_style import font,PAGE,WHITE,ORANGE,viewer_for_saved_states
from external.coralai.coralai.provenance import simulator_fingerprint,effective_configuration
from environments import make_env

LAYOUTS=('ribbon','ring','two_patches')
SEEDS=(42,43)
UPDATES=list(range(0,1001,10))
WORLD=(0,0,400,400)


def substrate():
    mem=torch.zeros(1,14,400,400);mem[0,1]=1;mem[0,13]=-1
    return SimpleNamespace(mem=mem,torch_device=torch.device('cpu'),
                           ti_indices={None:SimpleNamespace(energy=0,infra=1,genome=13)})


def configs_for(raw):
    plan=json.loads((ROOT/'configs/food_geometry_pilot.json').read_text())
    require(plan['seeds']==list(SEEDS) and plan['steps']==1000 and plan['shape']==400
            and plan['capture_interval']==10 and tuple(plan['layouts'])==LAYOUTS,'Pilot scope must stay at the predefined six executions')
    reference=json.loads((ROOT/'configs/food_direction_change/continues.json').read_text())
    result={}
    for seed in SEEDS:
        for name in LAYOUTS:
            config=json.loads(json.dumps(reference))
            config.update(seed=seed,screenshot_interval=1000,max_screenshots=2)
            config['env_options'].update(shift_interval=0,reverse_after_update=0)
            layout=plan['layouts'][name]
            if layout is not None:config['env_options']['resource_layout']=layout
            key=f'{name}_seed{seed}'
            result[key]=effective_configuration(config)|{'output_dir':str(raw/key/'run')}
    return result


def prepare(output,raw):
    require(not output.exists() and not raw.exists(),'Refusing to overwrite protocol or raw recordings')
    output.parent.mkdir(parents=True,exist_ok=True);raw.parent.mkdir(parents=True,exist_ok=True)
    free=shutil.disk_usage(raw.parent).free
    require(free>6*1024**3,'Require 6 GiB for six recordings and rendering scratch space')
    configs=configs_for(raw);food={};budgets={};sorted_capacity=None
    for name in LAYOUTS:
        c=configs[f'{name}_seed42'];env=make_env('trail',4,c['env_options']);s=substrate();env.seed(s)
        cap=env.resource_state()['capacity'].numpy().copy();mask=cap>0
        values=np.sort(cap[mask])
        if sorted_capacity is None:sorted_capacity=values
        require(np.array_equal(values,sorted_capacity),'Food area/capacity multiset must match exactly')
        require(not (mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any()),'Food touches boundary')
        food[name]=cap
        budgets[name]={'mask_area':int(mask.sum()),'total_capacity':float(cap.sum(dtype=np.float64)),
                       'per_cell_min':float(values.min()),'per_cell_max':float(values.max()),'per_cell_mean':float(values.mean(dtype=np.float64)),
                       'standing_energy_total':float(s.mem[0,0].double().sum()),
                       'added_infrastructure_requested':int(mask.sum())*.4,
                       'added_infrastructure_total':float((s.mem[0,1].double()-1).sum()),
                       'environment':env.to_dict(),'capacity_multiset_sha256':hashlib.sha256(values.tobytes()).hexdigest()}
    output.mkdir();(output/'configs').mkdir();(output/'sources').mkdir()
    np.savez_compressed(output/'initial_reserves.npz',**food)
    for key,c in configs.items():save_json(output/'configs'/f'{key}.json',c)
    save_json(output/'visual_spec.json',{'updates':UPDATES,'interval':10,'phase':'after all completed-update operations'})
    sources=[Path(__file__),ROOT/'configs/food_geometry_pilot.json',ROOT/'scripts/analyze_food_movement.py',
             ROOT/'scripts/dense_food_reversal.py',ROOT/'external/coralai/experiments/coral_dev/resource_geometry.py',
             ROOT/'external/coralai/experiments/coral_dev/environments.py']
    for p in sources:shutil.copy2(p,output/'sources'/p.name)
    protocol={'schema_version':1,'seeds':list(SEEDS),'layouts':list(LAYOUTS),'steps':1000,'shape':[400,400],
              'captures':UPDATES,'configs':configs,'budgets':budgets,'raw_directory':str(raw),
              'checkpoint_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
              'branch':subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip(),
              'simulator_provenance':simulator_fingerprint(),
              'source_sha256':{str(p.relative_to(ROOT)):sha256(p) for p in sources},
              'input_sha256':{str(p.relative_to(output)):sha256(p) for p in [*sorted((output/'configs').glob('*.json')),output/'visual_spec.json',output/'initial_reserves.npz']},
              'disk_free_bytes':free,'disk_budget_bytes':6*1024**3,
              'runtime_estimate':'6 x ~139 simulation seconds from dense seed42 recordings, plus initialization/compilation; no timing simulation',
              'environment':ENV,'comparison':'Exploratory, paired seeds 42/43; no held-out set, hypothesis test, search or optimization.',
              'supply':'Exact food area and complete reserve-value multiset matched. Existing init_energy=.4/seed_infra=.4 on each mask; identical .02 injection/clamp/depletion. No normalization, translation, reversal or feeding schedule.',
              'initialization':'Spread policy and identical per-seed controllers/RNG/genome/rotation/other channels. E=mask*.4 and I=1+mask*.4 legitimately differ at food locations.',
              'geometry_assignment':'Ring gradient follows angle clockwise from +x; patches interleave sorted reference reserve ranks in native x,y order. Ribbon progress gradient unchanged. Ring is thicker and patches wider than the reference ribbon to match area.',
              'measurements':'Occupancy and own-current-mask counts every update; living-genome Shannon bits and endpoint/persistence measures every10. Common reference is the initial ribbon mask, same coordinates for all layouts. Sample-wise persistence is occupied at each saved sample, not continuous survival or lineage.',
              'recording':'101 selected-channel/genome/reserve captures; event/resource logs every update; full state/frame checkpoints only0/1000, plus initial/final controller checkpoints. No intermediate synthesized states.'}
    save_json(output/'protocol.json',protocol)
    (output/'source_changes.patch').write_bytes(subprocess.check_output(['git','diff','HEAD','--','external/coralai','scripts/analyze_food_movement.py'],cwd=ROOT))
    print(json.dumps({'protocol':str(output/'protocol.json'),'preflight_budgets':budgets,'disk_free_GiB':free/1024**3},indent=2),flush=True)


def read_protocol(output,check_source=False):
    p=json.loads((output/'protocol.json').read_text())
    for f,h in p['input_sha256'].items():require(sha256(output/f)==h,'Frozen protocol input changed: '+f)
    if check_source:
        require(simulator_fingerprint()==p['simulator_provenance'],'Simulator source differs from frozen protocol')
        for f,h in p['source_sha256'].items():require(sha256(ROOT/f)==h,'Frozen source changed: '+f)
    return p


def validate_initial(states,masks):
    reference=states['ribbon'];other_channels=[i for i in range(14) if i not in (0,1)]
    for name,state in states.items():
        require(np.array_equal(state[:,other_channels],reference[:,other_channels]),'Non-food initial channels differ')
        mask=masks[name].astype(np.float32)
        require(np.array_equal(state[0,0],mask*np.float32(.4)),'Initial energy differs from fixed food rule')
        require(np.array_equal(state[0,1],np.ones_like(mask)+mask*np.float32(.4)),'Initial infrastructure differs from fixed food rule')
    return {'non_food_channels_equal':True,'food_dependent_energy_and_infrastructure_expected':True}


def validate_run(output,key):
    p=read_protocol(output);run=Path(p['raw_directory'])/key/'run';c=p['configs'][key]
    meta=validate_run_identity(run,c)
    require(meta['simulator_provenance']==p['simulator_provenance'],'Run simulator fingerprint differs')
    index=json.loads((run/'visual_states/index.json').read_text())
    require([r['completed_update'] for r in index['captures']]==UPDATES,'Capture schedule incomplete')
    require(index['channels']==[0,1,12] and index['effective_config']==json.loads((run/'config.json').read_text()),'Visual identity differs')
    require(index['config_sha256']==hashlib.sha256(json.dumps(index['effective_config'],sort_keys=True).encode()).hexdigest(),'Config hash differs')
    with (run/'resource_metrics.csv').open() as f:resources=list(csv.DictReader(f))
    require([int(r['completed_update']) for r in resources]==list(range(1001)),'Resource log incomplete')
    events=read_cell_events(run/'cell_events.csv',expected_steps=1000)
    require(np.array_equal(events['before'],[int(r['occupied_cells']) for r in resources[:-1]]) and
            np.array_equal(events['after'],[int(r['occupied_cells']) for r in resources[1:]]),'Event/resource alignment differs')
    name=key.rsplit('_seed',1)[0]
    with np.load(output/'initial_reserves.npz') as saved:initial=saved[name].copy()
    reserve=torch.from_numpy(initial.copy());requested=0.0
    for u in range(1001):
        if u:
            injection=reserve.clamp(max=.02);requested+=float(injection.double().sum());reserve.sub_(injection).clamp_(min=0)
        r=resources[u]
        require(abs(float(r['cumulative_requested'])-requested)<1e-7 and
                abs(float(r['remaining_capacity'])-float(reserve.double().sum()))<1e-7,'Independent reserve budget differs')
        if u in UPDATES:
            data=load_visual(run,u,index);occupied=data['genome']>=0;source=data['capacity']>0
            require(np.array_equal(data['capacity'],reserve.numpy()),'Static capacity/timestamp mismatch')
            require(int(occupied.sum())==int(r['occupied_cells']) and int((occupied&source).sum())==int(r['occupied_inside_source'])
                    and int((occupied&~source).sum())==int(r['occupied_outside_source']) and int(source.sum())==int(r['source_cells']),'Capture occupancy alignment differs')
            for label,plane in [('total_energy',0),('total_infra',1)]:
                require(abs(float(r[label])-float(data['planes'][plane].sum(dtype=np.float64)))<1e-7,'Capture channel/resource mismatch')
            if u in (0,1000):
                state=load_state(run,u).numpy()
                require(np.array_equal(state[0,[0,1,12]],data['planes']) and np.array_equal(state[0,13],data['genome']),'Initial/final full states differ from captures')
                checkpoint=torch.load(run/f'checkpoint_{u:07d}'/'substrate.pt',weights_only=True,map_location='cpu').numpy()
                require(np.array_equal(state,checkpoint),'Full state/checkpoint mismatch')
    return {'key':key,'completed_steps':1000,'captures':101,'resource_checks':1001,'event_rows':1000,
            'source_identity_valid':True,'embedded_timestamps_valid':True,'budget_valid':True}


def validate_seed(output,seed):
    p=read_protocol(output);runs={n:Path(p['raw_directory'])/f'{n}_seed{seed}'/'run' for n in LAYOUTS}
    checks=[validate_run(output,f'{n}_seed{seed}') for n in LAYOUTS]
    controllers=initial_controller_equality(runs)
    states={n:torch.load(run/'initial_state.pt',weights_only=True,map_location='cpu').numpy() for n,run in runs.items()}
    with np.load(output/'initial_reserves.npz') as saved:masks={n:saved[n]>0 for n in LAYOUTS}
    result={'seed':seed,'runs':checks,'controllers':controllers,'initial_states':validate_initial(states,masks)}
    save_json(output/f'seed{seed}_validation.json',result)
    return result


def run_all(output):
    p=read_protocol(output,True);raw=Path(p['raw_directory'])
    raw.mkdir(parents=True,exist_ok=False)
    status={};environment=os.environ|ENV
    environment['PYTHONPATH']=os.pathsep.join([str(ROOT/'external/coralai'),str(ROOT/'external/coralai/coralai/dependencies/PyTorch-NEAT')])
    shutil.copy2(output/'protocol.json',raw/'protocol.json')
    for seed in SEEDS:
        failed=[]
        for name in LAYOUTS:
            read_protocol(output,True)
            key=f'{name}_seed{seed}';folder=raw/key;folder.mkdir()
            command=[sys.executable,'-B',str(ROOT/'external/coralai/experiments/coral_dev/headless_coral.py'),
                     '--config',str(output/'configs'/f'{key}.json'),'--visual-recording-spec',str(output/'visual_spec.json')]
            save_json(folder/'command.json',command);status[key]={'state':'running','command':command};save_json(output/'execution_status.json',status)
            print('Running',key,flush=True)
            try:
                with (folder/'console.log').open('w') as stream:
                    subprocess.run(command,cwd=ROOT,env=environment,stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=1800)
                status[key]={'state':'completed','validation':validate_run(output,key)}
                print('Validated',key,flush=True)
            except (subprocess.SubprocessError,ValueError,OSError) as error:
                status[key]={'state':'failed','error':str(error)};failed.append(key)
            save_json(output/'execution_status.json',status)
        require(not failed,'Failed runs isolated; no retry or second-seed expansion: '+str(failed))
        validate_seed(output,seed)
        print('SEED GATE PASSED:',seed,'all three executions aligned and initialization matched',flush=True)
    print('Exactly six executions completed; protocol unchanged.',flush=True)


def measurement(data,own_mask,reference_mask,previous=None):
    occupied=data['genome']>=0;_,counts=np.unique(data['genome'][occupied],return_counts=True)
    return {'occupied':int(occupied.sum()),'inside_own_current_food':int((occupied&own_mask).sum()),
            'outside_own_current_food':int((occupied&~own_mask).sum()),'own_current_food_area':int(own_mask.sum()),
            'own_food_occupied_fraction':float((occupied&own_mask).sum()/max(own_mask.sum(),1)),
            'occupied_in_common_initial_ribbon_mask':int((occupied&reference_mask).sum()),
            'genome_shannon_bits':shannon_bits(counts),
            **({'endpoint_'+k:v for k,v in endpoint_metrics(previous,data,WORLD).items()} if previous is not None else {})}


def comparison_frame(pair,seed,update,scales,initial_masks):
    canvas=Image.new('RGB',(1920,900),PAGE);d=ImageDraw.Draw(canvas)
    d.text((30,16),f'NEAT Coralai | static food geometry | seed {seed} | completed update {update:04d}/1000',font=font(29,True),fill=WHITE)
    d.text((30,59),'Orange = imposed food boundary; the resource layout is designed, not an emergent organism shape',font=font(23),fill=ORANGE)
    for name,x in zip(LAYOUTS,(40,680,1320)):
        data=pair[name];rgb=display_rgb(data,scales)
        p=panel(rgb,initial_masks[name].astype(np.float32),WORLD,1).resize((560,560),Image.Resampling.NEAREST)
        canvas.paste(p,(x,161))
        d.text((x,110),name.replace('_',' ').upper(),font=font(28,True),fill=WHITE)
        occupied=data['genome']>=0;source=data['capacity']>0
        _,counts=np.unique(data['genome'][occupied],return_counts=True)
        d.text((x,740),f'Occupied {occupied.sum():,} | own-food {(occupied&source).sum():,}',font=font(22),fill=WHITE)
        d.text((x,775),f'Own-food occupied {(occupied&source).sum()/max(source.sum(),1):.1%} | H {shannon_bits(counts):.2f} bits',font=font(21),fill=WHITE)
    d.text((30,833),'RGB = energy / infrastructure / rotation on occupied cells; empty dark. Fixed shared full-world max scales. No genome colors.',font=font(20),fill=WHITE)
    d.text((30,865),'Fixed full-world camera: 400x400 cells at 1.4x nearest. 10 completed updates/frame | 5 fps | 50 updates/playback second. No interpolation.',font=font(20),fill=WHITE)
    return canvas


def encode(frames,path):
    cmd=['ffmpeg','-v','error','-framerate','5','-i',str(frames/'frame_%04d.png'),'-frames:v','101',
         '-an','-c:v','libx264','-preset','medium','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(path)]
    subprocess.run(cmd,check=True,capture_output=True)
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries',
                     'stream=width,height,nb_read_frames,r_frame_rate,duration','-of','json',str(path)],text=True))['streams'][0]
    require(probe['nb_read_frames']=='101' and probe['r_frame_rate']=='5/1' and abs(float(probe['duration'])-20.2)<.001
            and [probe['width'],probe['height']]==[1920,900],'Video frame/time/scale mismatch')
    subprocess.run(['ffmpeg','-v','error','-i',str(path),'-f','null','-'],check=True,capture_output=True)
    return {'file':path.name,'sha256':sha256(path),'probe':probe,'encode_command':cmd}


def analyze(output):
    p=read_protocol(output);raw=Path(p['raw_directory']);target=output/'analysis'
    require(not target.exists(),'Refusing to overwrite existing pilot analysis')
    for seed in SEEDS:validate_seed(output,seed)
    target.mkdir();scales=np.zeros(3,np.float32)
    with np.load(output/'initial_reserves.npz') as saved:initial_masks={n:saved[n]>0 for n in LAYOUTS}
    indices={};runs={};series=[];summary=[];genomes=[];initial_final=[];intervals=[]
    for seed in SEEDS:
        for name in LAYOUTS:
            key=f'{name}_seed{seed}';run=runs[key]=raw/key/'run'
            index=indices[key]=json.loads((run/'visual_states/index.json').read_text())
            previous=None;occupancy=[];maps=[];run_rows=[]
            events=read_cell_events(run/'cell_events.csv',1000)
            for u in UPDATES:
                data=load_visual(run,u,index);scales=np.maximum(scales,data['planes'].max(axis=(1,2)))
                row={'run_id':key,'seed':seed,'layout':name,'completed_update':u,
                     **measurement(data,data['capacity']>0,initial_masks['ribbon'],previous)}
                run_rows.append(row);occupancy.append(data['genome']>=0);maps.append(data['genome'])
                if u:
                    intervals.append({'run_id':key,'from_update':u-10,'to_update':u,
                                      'event_gains':int(events['gains'][u-10:u].sum()),'event_losses':int(events['losses'][u-10:u].sum()),
                                      'event_replacements':int(events['replacements'][u-10:u].sum()),
                                      **endpoint_metrics(previous,data,WORLD)})
                previous=data
            series.extend(run_rows);genomes.append(np.stack(maps))
            initial_final.append(np.stack([load_state(run,u).numpy() for u in (0,1000)]))
            changes=change_summary(occupancy);late=occupancy[50:]
            with (run/'resource_metrics.csv').open() as f:resources=list(csv.DictReader(f))
            metrics=churn_metrics(events);end=run_rows[-1]
            summary.append({'run_id':key,'seed':seed,'layout':name,'initial_occupied':run_rows[0]['occupied'],
                            'endpoint_occupied':end['occupied'],'endpoint_inside_own_current_food':end['inside_own_current_food'],
                            'endpoint_outside_own_current_food':end['outside_own_current_food'],
                            'endpoint_own_food_occupied_fraction':end['own_food_occupied_fraction'],
                            'mean_own_food_occupied_fraction_updates501_1000':float(np.mean([int(r['occupied_inside_source'])/max(int(r['source_cells']),1) for r in resources[501:]])),
                            'endpoint_in_common_initial_ribbon_mask':end['occupied_in_common_initial_ribbon_mask'],
                            'endpoint_genome_shannon_bits':end['genome_shannon_bits'],
                            'mean_late_genome_shannon_bits':float(np.mean([r['genome_shannon_bits'] for r in run_rows if r['completed_update']>500])),
                            **metrics,'snapshot_late_change':changes['late_change'],'snapshot_changed_from_start':changes['changed_from_start'],
                            'samplewise_persistent_locations_updates500_1000':int(np.logical_and.reduce(late).sum()),
                            'ever_occupied_locations_updates500_1000':int(np.logical_or.reduce(late).sum()),
                            'initial_reserve_capacity':p['budgets'][name]['total_capacity'],'initial_food_area':p['budgets'][name]['mask_area'],
                            'final_remaining_capacity':float(resources[-1]['remaining_capacity']),
                            'requested_energy':float(resources[-1]['cumulative_requested']),'delivered_energy':float(resources[-1]['cumulative_delivered'])})
            for f in ('meta.json','config.json','cell_events.csv','resource_metrics.csv'):
                shutil.copy2(run/f,target/f'{key}_{f}')
            save_json(target/f'{key}_captures.json',index)
    # All rows share a schema, with the first-frame endpoint fields explicitly absent.
    endpoint_fields=[k for k in series[1] if k.startswith('endpoint_')]
    for row in series:
        for field in endpoint_fields:row.setdefault(field,'')
    write_csv(target/'capture_measurements.csv',series);write_csv(target/'summary.csv',summary);write_csv(target/'interval_measurements.csv',intervals)
    keys=[f'{n}_seed{s}' for s in SEEDS for n in LAYOUTS]
    np.savez_compressed(target/'genome_records.npz',run_ids=np.array(keys),completed_updates=np.array(UPDATES),genome=np.stack(genomes))
    np.savez_compressed(target/'initial_final_states.npz',run_ids=np.array(keys),completed_updates=np.array([0,1000]),state=np.stack(initial_final))
    viewer=viewer_for_saved_states();errors=[];videos=[];endpoints=[]
    for seed in SEEDS:
        with tempfile.TemporaryDirectory(dir=ROOT/'.cache',prefix='geometry-frames-') as tmp:
            folder=Path(tmp)
            for i,u in enumerate(UPDATES):
                pair={n:load_visual(runs[f'{n}_seed{seed}'],u,indices[f'{n}_seed{seed}']) for n in LAYOUTS}
                frame=comparison_frame(pair,seed,u,scales,initial_masks);frame.save(folder/f'frame_{i:04d}.png')
                if u==1000:
                    frame.save(target/f'endpoint_seed{seed}.png');endpoints.append(frame)
                if u in (0,500,1000):
                    for data in pair.values():errors.append(verify_kernel(data,scales,viewer))
            videos.append(encode(folder,target/f'geometry_seed{seed}.mp4'))
    gallery=Image.new('RGB',(1920,1800),PAGE)
    for i,image in enumerate(endpoints):gallery.paste(image,(0,900*i))
    gallery.save(target/'endpoint_gallery.png')
    manifest={'protocol_sha256':sha256(output/'protocol.json'),'videos':videos,'renderer':'trusted max-norm energy/infrastructure/rotation; occupied cells only, empty RGB8/13/21',
              'fixed_shared_fullworld_scales':scales.tolist(),'trusted_kernel_max_error':max(errors),'food_outline':'imposed initial masks, not organism outlines; orange; static; actual cell edges',
              'camera':'full world, fixed400x400 ->560x560 nearest, 1.4x; identical all layouts and times',
              'samplewise_persistence_window':[500,1000],'samplewise_persistence_captures':51,'own_mask_comparisons':'each run uses its own current reserve>0 mask',
              'common_reference_mask':'initial static ribbon mask, identical locations in all six runs',
              'scoring':'ASAL objective, renderer, preprocessing and candidate generation untouched; no image models or optimization',
              'analysis_source_sha256':{str(Path(__file__).relative_to(ROOT)):sha256(Path(__file__))},
              'limitations':'Two predefined exploratory seeds; frames/intervals are repeated observations within each run. Imposed shapes and initial food-dependent E/I differ by design. Persistent sampled occupancy does not establish uninterrupted survival or lineage. No claims of generalization, adaptation, complexity or behavioral diversity.'}
    save_json(target/'manifest.json',manifest)
    save_json(target/'artifact_sha256.json',{str(f.relative_to(target)):sha256(f) for f in target.iterdir() if f.is_file()})
    print('Saved',target,'shared scales',scales.tolist(),flush=True)
    print(json.dumps(summary,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','run','analyze'))
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--raw-dir',type=Path)
    args=parser.parse_args();output=args.output_dir.resolve()
    if args.stage=='prepare':
        if args.raw_dir is None:parser.error('prepare requires a fresh --raw-dir')
        prepare(output,args.raw_dir.resolve())
    elif args.stage=='run':run_all(output)
    else:analyze(output)


if __name__=='__main__':main()
