"""Bounded seed-42 recording and saved-state ecosystem visualization (no search)."""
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

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.compare_food_direction import configurations, displacement
from scripts.compare_food_movement import ENV
from scripts.compare_trail_reference import load_state, load_resource, require, sha256, save_json, write_csv
from scripts.coralai_rendering import rgb_image
from scripts.food_movement_records import validate_run_identity
from scripts.render_food_gui_style import (font, outline_pixels, viewer_for_saved_states,
                                          PAGE, WHITE, ORANGE, CYAN, CLOSEUP)
from external.coralai.coralai.provenance import simulator_fingerprint

NAMES = ('continues', 'reverses')
DENSE = list(range(450, 801, 5))
CONTEXT = list(range(0, 1001, 25))
UPDATES = sorted(set(DENSE + CONTEXT))
CHANNELS = (0, 1, 12)


def load_visual(run, update, index=None):
    index = index or json.loads((run / 'visual_states/index.json').read_text())
    record = next(r for r in index['captures'] if r['completed_update'] == update)
    path = run / 'visual_states' / f'update_{update:07d}.npz'
    require(sha256(path) == record['file_sha256'], 'Visual file fingerprint mismatch')
    with np.load(path, allow_pickle=False) as saved:
        require(saved['completed_update'].shape == () and saved['completed_update'].dtype.kind in 'iu'
                and int(saved['completed_update']) == update, 'Visual embedded update mismatch')
        require(str(saved['config_sha256']) == index['config_sha256'], 'Visual configuration mismatch')
        require(str(saved['state_sha256']) == record['state_sha256'], 'Visual full-state fingerprint mismatch')
        result = {k: saved[k].copy() for k in ('planes', 'genome', 'capacity')}
    require(result['planes'].shape == (3, 400, 400) and result['genome'].shape == (400, 400)
            and result['capacity'].shape == (400, 400), 'Unexpected visual grid/channels')
    require(all(np.isfinite(v).all() for v in result.values()), 'Nonfinite visual input')
    return result


def validate_pair(recording):
    from scripts.analyze_food_movement import initial_equality
    protocol = json.loads((recording / 'protocol.json').read_text())
    runs = {n: recording / n / 'run' for n in NAMES}
    validation = initial_equality(runs)
    indices = {}
    resource_rows = {}
    for n, run in runs.items():
        meta = validate_run_identity(run, protocol['configs'][n])
        require(meta['simulator_provenance'] == protocol['simulator_provenance'], 'Runtime source fingerprint differs')
        index = indices[n] = json.loads((run / 'visual_states/index.json').read_text())
        require([r['completed_update'] for r in index['captures']] == UPDATES, 'Incomplete visual schedule')
        require(index['channels'] == list(CHANNELS), 'Visual channels changed')
        require(index['effective_config'] == json.loads((run/'config.json').read_text()), 'Index/run identity differs')
        expected_hash = hashlib.sha256(json.dumps(index['effective_config'], sort_keys=True).encode()).hexdigest()
        require(index['config_sha256'] == expected_hash, 'Index configuration hash differs')
        for filename, expected in [('resource_metrics.csv', list(range(1001))), ('cell_events.csv', list(range(1,1001)))]:
            with (run/filename).open() as stream:
                rows = list(csv.DictReader(stream))
                require([int(r['completed_update']) for r in rows] == expected, 'Incomplete update logs')
                if filename == 'resource_metrics.csv':
                    resource_rows[n] = {int(r['completed_update']):r for r in rows}
    differences = []
    initial_capacity = load_visual(runs['continues'], 0, indices['continues'])['capacity']
    # Independent reserve bookkeeping: same depletion, documented shifts, no wrap.
    import torch
    reserve = torch.from_numpy(initial_capacity.copy())
    for u in range(1001):
        if u:
            reserve.sub_(reserve.clamp(max=.02)).clamp_(min=0)
        if u not in UPDATES:
            continue
        pair = {n: load_visual(runs[n], u, indices[n]) for n in NAMES}
        for n, data in pair.items():
            row = resource_rows[n][u]
            occupied = data['genome'] >= 0
            inside = occupied & (data['capacity'] > 0)
            require(int(row['occupied_cells']) == int(occupied.sum()) and
                    int(row['occupied_inside_source']) == int(inside.sum()), 'Capture/resource occupancy alignment differs')
            for key, plane in [('total_energy',0),('total_infra',1)]:
                require(abs(float(row[key])-float(data['planes'][plane].sum(dtype=np.float64))) < 1e-7,
                        'Capture/resource channel alignment differs')
            expected = torch.roll(reserve, displacement(n,u), dims=1).numpy()
            require(np.array_equal(data['capacity'], expected), 'Food reserve shift/release alignment differs')
            bounds = np.where(initial_capacity > 0)[1]
            require(bounds.min()+displacement(n,u) >= 0 and bounds.max()+displacement(n,u) < 400, 'Food wraps')
            if u in CONTEXT:
                state = load_state(runs[n], u).numpy()
                require(np.array_equal(data['planes'], state[0,list(CHANNELS)]), 'Dense/base state differs')
                require(np.array_equal(data['genome'], state[0,13]), 'Dense/base genome differs')
                require(np.array_equal(data['capacity'], load_resource(runs[n],u)['capacity']), 'Dense/base food differs')
        a, b = (pair[n] for n in NAMES)
        identical_state = indices['continues']['captures'][UPDATES.index(u)]['state_sha256'] == indices['reverses']['captures'][UPDATES.index(u)]['state_sha256']
        if u < 625:
            require(identical_state and np.array_equal(a['capacity'],b['capacity']), 'Common-prefix trajectories differ; causal interpretation blocked')
        differences.append({'completed_update':u, 'full_states_equal': identical_state,
                            'differing_occupied_cells':int(np.count_nonzero((a['genome']>=0)!=(b['genome']>=0))),
                            'food_fields_equal':np.array_equal(a['capacity'],b['capacity'])})
    validation.update(captures_per_condition=len(UPDATES), dense_interval=5, dense_window=[450,800],
                      last_identical_pre_shift_capture=620, first_reversed_shift=625,
                      full_state_prefix_hashes_equal=True, food_independent_alignment_checks=2*len(UPDATES),
                      first_food_difference=next(r['completed_update'] for r in differences if not r['food_fields_equal']),
                      first_occupancy_difference=next((r['completed_update'] for r in differences if r['differing_occupied_cells']),None))
    return protocol, runs, indices, validation, differences


def record(output, historical):
    require(not output.exists(), 'Refusing to overwrite recording')
    configs = configurations()
    historical = historical.resolve()
    for n in NAMES:
        require(configs[n] == json.loads((historical/'configs'/f'{n}.json').read_text()), 'Original configuration differs')
    expected = json.loads(json.dumps(configs['continues']))
    expected['env_options']['reverse_after_update'] = 500
    require(expected == configs['reverses'], 'Intervention changes another setting')
    output.parent.mkdir(parents=True,exist_ok=True)
    free = shutil.disk_usage(output.parent).free
    require(free > 2*1024**3, 'Require 2 GiB available for two bounded recordings')
    output.mkdir()
    spec = {'updates':UPDATES, 'dense_window':[450,800], 'dense_interval':5, 'context_interval':25}
    save_json(output/'visual_spec.json',spec)
    current = simulator_fingerprint()
    old = json.loads((historical/'provenance.json').read_text())
    old_hashes = old['simulator_provenance']['continues']['source_sha256']
    changed = {k:{'historical':old_hashes.get(k),'current':v} for k,v in current['source_sha256'].items() if old_hashes.get(k)!=v}
    protocol = {'configs':configs,'seed':42,'grid':[400,400], 'horizon':1000, 'capture':spec,
                'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                'branch':subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip(),
                'simulator_provenance':current,'historical_provenance':old,
                'historical_source_differences':changed,'historical_directory':str(historical),
                'disk_available_bytes':free,'conservative_budget_bytes':2*1024**3,'environment':ENV,
                'interpretation':'Fresh recordings of original two conditions; historical source fingerprints are retained, not equated. No search or extra seed.'}
    save_json(output/'protocol.json',protocol)
    (output/'source_changes.patch').write_bytes(subprocess.check_output(['git','diff','HEAD','--','external/coralai'],cwd=ROOT))
    shutil.copy2(ROOT/'external/coralai/experiments/coral_dev/visual_recording.py',output/'visual_recording_source.py')
    env = os.environ | ENV
    env['PYTHONPATH'] = os.pathsep.join([str(ROOT/'external/coralai'),str(ROOT/'external/coralai/coralai/dependencies/PyTorch-NEAT')])
    for n in NAMES:
        folder=output/n
        folder.mkdir()
        save_json(folder/'input_config.json',configs[n])
        command=[sys.executable,'-B',str(ROOT/'external/coralai/experiments/coral_dev/headless_coral.py'),
                 '--config',str(folder/'input_config.json'),'--output-dir',str(folder/'run'),
                 '--visual-recording-spec',str(output/'visual_spec.json')]
        save_json(folder/'command.json',command)
        print('Recording original condition:',n,flush=True)
        with (folder/'console.log').open('w') as stream:
            subprocess.run(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=1800)
        meta=validate_run_identity(folder/'run',configs[n])
        require(meta['simulator_provenance']==current, 'Runtime source changed during recording')
        print(n,'completed',meta['completed_steps'],'updates in',round(meta['elapsed_seconds'],2),'seconds',flush=True)
    _,_,_,validation,differences=validate_pair(output)
    save_json(output/'validation.json',validation)
    write_csv(output/'paired_states.csv',differences)
    print(json.dumps(validation,indent=2),flush=True)


def display_rgb(data, scales):
    """Trusted max-normalization formula with fixed shared scales; empty mask is display-only."""
    values=data['planes'].transpose(2,1,0)/(np.asarray(scales,dtype=np.float32)+np.float32(1e-8))
    rgb=np.asarray(rgb_image(values)).copy()
    rgb[(data['genome']<0).T]=(8,13,21)
    return rgb


def endpoint_metrics(previous, current, roi=CLOSEUP):
    x0,y0,x1,y1=roi
    a,b=(d['genome'][x0:x1,y0:y1]>=0 for d in (previous,current))
    return {'occupied':int(b.sum()),'gains':int((~a&b).sum()),'losses':int((a&~b).sum()),
            'persistent_occupied':int((a&b).sum()),
            'genome_replacement':int((a&b&(previous['genome'][x0:x1,y0:y1]!=current['genome'][x0:x1,y0:y1])).sum())}


def native_crop(data, roi=CLOSEUP):
    x0,y0,x1,y1=roi
    return {k:v[...,x0:x1,y0:y1].copy() for k,v in data.items()}


def direction(name, u):
    if name=='continues' or u<500:return 'DOWN | shift +2y every 125 updates'
    if u<625:return 'DOWN | reversal enabled; next shift UP at 625'
    return 'UP | shift -2y every 125 updates'


def panel(rgb, capacity, roi, scale):
    x0,y0,x1,y1=roi
    image=np.array(Image.fromarray(rgb).crop(roi).resize(((x1-x0)*scale,(y1-y0)*scale),Image.Resampling.NEAREST))
    outline=outline_pixels(capacity.T>0,roi,scale,1)
    image[outline]=ORANGE
    return Image.fromarray(image)


def compose(pair, previous, update, scales, overview=False):
    canvas=Image.new('RGB',(1600,1000),PAGE);draw=ImageDraw.Draw(canvas)
    interval=25 if overview else 5;fps=5 if overview else 4
    draw.text((40,14),f'NEAT Coralai | seed 42 | completed update {update:04d} / 1000',font=font(29,True),fill=WHITE)
    extent = 'World 400x400 | 1.75x nearest' if overview else 'Crop x300:400, y100:200 | 7x nearest'
    draw.text((1120,25),extent,font=font(18),fill=(174,190,207))
    phase='Both conditions identical before first reversed shift' if update<625 else 'Food paths differ from 625; cell changes are not organism locomotion'
    draw.text((40,53),phase,font=font(23),fill=WHITE)
    roi=(0,0,400,400) if overview else CLOSEUP
    scale=1 if overview else 7
    for n,x in zip(NAMES,(60,840)):
        data=pair[n];rgb=display_rgb(data,scales)
        label='CONTINUING' if n=='continues' else 'REVERSING'
        draw.text((x,88),label,font=font(26,True),fill=WHITE)
        draw.text((x,119),direction(n,update),font=font(20),fill=ORANGE)
        p=panel(rgb,data['capacity'],roi,scale)
        if overview:p=p.resize((700,700),Image.Resampling.NEAREST)
        canvas.paste(p,(x,150))
        context=Image.fromarray(rgb).resize((100,100),Image.Resampling.NEAREST)
        cd=ImageDraw.Draw(context)
        cd.rectangle(tuple(int(v/4) for v in CLOSEUP),outline=WHITE,width=1)
        canvas.paste(context,(x,863))
        metrics=endpoint_metrics(previous[n],data,roi)
        draw.text((x+115,863),f'Occupied {metrics["occupied"]:,} | persistent {metrics["persistent_occupied"]:,}',font=font(20),fill=WHITE)
        draw.text((x+115,890),f'Endpoint gains +{metrics["gains"]:,} / losses -{metrics["losses"]:,}',font=font(20),fill=WHITE)
        note = ('Start of clip; interval counts begin next frame' if update == (0 if overview else 450)
                else f'vs previous {interval}-update frame; context at left')
        draw.text((x+115,918),note,font=font(18),fill=(174,190,207))
    draw.text((40,968),f'RGB: energy / infrastructure / rotation; fixed shared max scales. Empty dark. Orange: remaining food reserve > 0.  |  {interval} updates/frame; {fps} fps',font=font(17),fill=WHITE)
    return canvas


def verify_kernel(data,scales,vis):
    import torch
    state=torch.zeros(1,14,400,400)
    state[0,list(CHANNELS)]=torch.from_numpy(data['planes'])
    vis.write_to_renderer(state,torch.tensor(scales,dtype=torch.float32),vis.chinds,
                          torch.ones(3,dtype=torch.int32),0,400)
    actual=vis.image.to_numpy().transpose(1,0,2)
    expected=data['planes'].transpose(2,1,0)/(np.asarray(scales,dtype=np.float32)+np.float32(1e-8))
    error=float(np.max(np.abs(actual-expected)))
    require(error<=2e-7,'Exporter differs from trusted ecosystem kernel')
    return error


def render(recording,output):
    require(not output.exists(),'Refusing to overwrite visual output')
    protocol,runs,indices,validation,differences=validate_pair(recording)
    output.mkdir(parents=True)
    save_json(output/'protocol.json',protocol)
    save_json(output/'validation.json',validation)
    write_csv(output/'paired_states.csv',differences)
    shutil.copy2(recording/'source_changes.patch',output/'source_changes.patch')
    shutil.copy2(recording/'visual_recording_source.py',output/'visual_recording_source.py')
    for n in NAMES:
        save_json(output/f'{n}_capture_index.json',indices[n])
        shutil.copy2(runs[n]/'meta.json',output/f'{n}_run_meta.json')
        shutil.copy2(runs[n]/'cell_events.csv',output/f'{n}_cell_events.csv')
        shutil.copy2(runs[n]/'resource_metrics.csv',output/f'{n}_resource_metrics.csv')
    scales=np.zeros(3,dtype=np.float32)
    for n in NAMES:
        for u in UPDATES:
            scales=np.maximum(scales,load_visual(runs[n],u,indices[n])['planes'].max(axis=(1,2)))
    viewer=viewer_for_saved_states()
    errors=[verify_kernel(load_visual(runs[n],u,indices[n]),scales,viewer) for n in NAMES for u in (0,500,625,800,1000)]
    metrics=[];videos=[]
    for overview,timeline,fps,name in [(False,DENSE,4,'closeup_450_800.mp4'),(True,CONTEXT,5,'full_world_0_1000.mp4')]:
        with tempfile.TemporaryDirectory(dir=ROOT/'.cache',prefix='dense-frames-') as temporary:
            folder=Path(temporary)
            for i,u in enumerate(timeline):
                pair={n:load_visual(runs[n],u,indices[n]) for n in NAMES}
                prior_u=u-(25 if overview else 5)
                previous={n:load_visual(runs[n],prior_u,indices[n]) for n in NAMES} if prior_u in UPDATES else pair
                frame=compose(pair,previous,u,scales,overview)
                frame.save(folder/f'frame_{i:04d}.png')
                if not overview:
                    for n in NAMES:metrics.append({'condition':n,'previous_update':prior_u if prior_u in UPDATES else u,'completed_update':u,**endpoint_metrics(previous[n],pair[n])})
                    if u in (450,500,620,625,750,800):frame.save(output/f'closeup_{u:04d}.png')
            command=['ffmpeg','-v','error','-framerate',str(fps),'-i',str(folder/'frame_%04d.png'),'-frames:v',str(len(timeline)),
                     '-an','-c:v','libx264','-preset','medium','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(output/name)]
            subprocess.run(command,check=True,capture_output=True)
        probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0',
                         '-show_entries','stream=width,height,nb_read_frames,r_frame_rate,duration','-of','json',str(output/name)],text=True))['streams'][0]
        require(int(probe['nb_read_frames'])==len(timeline) and [probe['width'],probe['height']]==[1600,1000], 'Video geometry/count mismatch')
        require(probe['r_frame_rate']==f'{fps}/1' and abs(float(probe['duration'])-len(timeline)/fps)<.001,'Video timebase mismatch')
        subprocess.run(['ffmpeg','-v','error','-i',str(output/name),'-f','null','-'],check=True,capture_output=True)
        videos.append({'file':name,'updates':timeline,'fps':fps,'probe':probe,'sha256':sha256(output/name),'encode_command':command})
    write_csv(output/'closeup_endpoint_measurements.csv',metrics)
    # Fixed-location persistence across the whole displayed window; no lineage claim.
    persistence={}
    for n in NAMES:
        masks=[load_visual(runs[n],u,indices[n])['genome'][300:400,100:200]>=0 for u in DENSE]
        persistence[n]={'always_occupied_locations':int(np.logical_and.reduce(masks).sum()),
                        'ever_occupied_locations':int(np.logical_or.reduce(masks).sum()),
                        'window':[450,800],'samples':len(DENSE)}
    # Small native ROI export permits checking every displayed count without checkpoints.
    roi_data=[[native_crop(load_visual(runs[n],u,indices[n])) for u in UPDATES] for n in NAMES]
    np.savez_compressed(output/'closeup_native_states.npz',conditions=np.array(NAMES),
                        completed_updates=np.array(UPDATES),channels=np.array(CHANNELS),
                        crop_xyxy=np.array(CLOSEUP),
                        planes=np.stack([[d['planes'] for d in group] for group in roi_data]),
                        genome=np.stack([[d['genome'] for d in group] for group in roi_data]),
                        capacity=np.stack([[d['capacity'] for d in group] for group in roi_data]))
    del roi_data
    manifest={'recording_directory':str(recording),'display_channels':list(CHANNELS),'genome_colors':'none; genome IDs used only for occupancy and replacement counts',
              'normalization':'raw / (fixed shared max + float32(1e-8)); maxima over both runs, all recorded full-world planes; occupied cells only; empty RGB=8,13,21',
              'fixed_scales':scales.tolist(),'trusted_kernel_max_error':max(errors),'closeup_roi_xyxy':list(CLOSEUP),
              'selection':'Same pre-existing fixed crop as historical review pack; no favorable-run selection; only original seed42 pair',
              'food_overlay':'remaining reserve>0, actual cell edges, no false crop edge; closeup one output pixel; overview one native pixel enlarged nearest (1-2 output pixels)',
              'scoring':'ASAL objective, scoring renderer and preprocessing unchanged; no embeddings generated',
              'videos':videos,'persistence':persistence,'view_scales':{'closeup_native_cells':[100,100],'closeup_scale':7,'world_native_cells':[400,400],'world_scale':1.75,'resampling':'nearest'},
              'native_roi_export':{'file':'closeup_native_states.npz','sha256':sha256(output/'closeup_native_states.npz'),
                                   'axes':'condition, update, [RGB channel], native x, native y'},
              'limitations':'Two paired conditions, one seed. Fixed-location persistence is not organism identity. Five-update endpoints miss intra-interval events. Food shifts are discrete. No motion interpolation.',
              'source_sha256':{str(p.relative_to(ROOT)):sha256(p) for p in [Path(__file__),ROOT/'scripts/render_food_gui_style.py',ROOT/'scripts/coralai_rendering.py']}}
    save_json(output/'manifest.json',manifest)
    print('Rendered',output,'shared scales',scales.tolist(),'persistence',persistence,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('record','render'))
    parser.add_argument('--recording-dir',type=Path,required=True)
    parser.add_argument('--historical-dir',type=Path)
    parser.add_argument('--output-dir',type=Path)
    args=parser.parse_args()
    if args.stage=='record':
        if args.historical_dir is None:parser.error('record requires --historical-dir')
        record(args.recording_dir.resolve(),args.historical_dir)
    else:
        if args.output_dir is None:parser.error('render requires --output-dir')
        render(args.recording_dir.resolve(),args.output_dir.resolve())


if __name__=='__main__':main()
