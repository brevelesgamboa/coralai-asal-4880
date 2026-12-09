"""Independent saved-data arithmetic checks; no simulation or model inference."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import pickle
import shutil

import numpy as np
import torch


def verify(output):
    def read(path):
        return json.loads(Path(path).read_text())
    def sha(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    def rows(name):
        with (output / name).open() as stream:
            return list(csv.DictReader(stream))
    for name,digest in read(output / "manifest.json").items():
        assert sha(output/name)==digest,name
    provenance=read(output/"provenance.json")
    inputs=read(output/"inputs.json")["sha256"]
    study=Path(read(output/"specification.json")["study"])
    assert sha(study/"manifest.json")==provenance["study_manifest_sha256"]
    cohort=read(output/"cohort.json")
    assert len(cohort["actual_execution_ids"])==48
    resource={(int(r['execution_id']),int(r['completed_update']),r['resource'],r['scope'],float(r['bin_width'])):r for r in rows('resource_frames.csv')}
    diversity={(int(r['execution_id']),int(r['completed_update'])):r for r in rows('controller_frames.csv')}
    entropy_errors=[]
    controller_errors=[]
    count_checks=0
    # Check every captured controller diversity with tensor-content tuples rather
    # than the production SHA256 signatures. No local-ID persistence assumption.
    for identity in cohort['actual_execution_ids']:
        e=read(study/f'evaluations/candidates/{identity:06d}/shared_scores.json')
        run=Path(e['raw_run'])
        with (run/'checkpoint_0000200/population.pkl').open('rb') as stream:
            population=pickle.load(stream)
        contents=[(tuple(w.numpy().reshape(-1).tolist()),tuple(b.numpy().reshape(-1).tolist()))
                  for w,b in zip(population['weights'],population['biases'])]
        for update in range(0,201,20):
            path=run/f'frame_states/update_{update:07d}.pt'
            assert sha(path)==inputs[str(path)]
            state=torch.load(path,weights_only=True).numpy()[0]
            occupied=state[13]>=0
            counts=Counter(contents[int(i)] for i in state[13][occupied])
            n=sum(counts.values())
            h=-sum((v/n)*math.log2(v/n) for v in counts.values()) if n else 0.
            row=diversity[identity,update]
            assert len(counts)==int(row['distinct_controllers'])
            controller_errors.append(abs(h-float(row['controller_shannon_bits'])))
            count_checks+=1
            # Representative deterministic entropy subset: every configuration's
            # replicate 0, all three seeds, updates 0/120/200, both scopes/resources.
            if e['execution_replicate_id']!=0 or update not in [0,120,200]:
                continue
            for variable,channel in [('energy',0),('infrastructure',1)]:
                for scope in ['all_grid','occupied_cells']:
                    x=state[channel].reshape(-1) if scope=='all_grid' else state[channel][occupied]
                    x=x.astype(float)
                    p0=np.count_nonzero(x==0)/len(x)
                    positive=x[x>0]
                    for width in [.05,.1,.2]:
                        edges=np.arange(int(np.floor(positive.max()/width))+2,dtype=float)*width
                        counts,_=np.histogram(positive,bins=edges)
                        q=counts[counts>0]/len(positive)
                        density=q/width
                        h=-sum(float(f)*math.log2(float(f))*width for f in density)
                        binary=-sum(p*math.log2(p) for p in [p0,1-p0] if p)
                        actual=resource[identity,update,variable,scope,width]
                        entropy_errors.append(abs(h-float(actual['positive_smoothed_entropy_bits'])))
                        entropy_errors.append(abs(binary+(1-p0)*h-float(actual['mixed_reference_entropy_bits'])))
    assert max(controller_errors)<2e-12,max(controller_errors)
    assert max(entropy_errors)<2e-12,max(entropy_errors)
    histories=[json.loads(line) for line in (output/'controller_observations.jsonl').read_text().splitlines()]
    persistence_checks=0
    for history in histories:
        for controller in history['controllers']:
            present=np.array(controller['occupied_counts'])>0
            indices=np.flatnonzero(present)
            starts=[int(i) for i in indices if i==0 or not present[i-1]]
            ends=[int(i) for i in indices if i==len(present)-1 or not present[i+1]]
            assert controller['recurrences']==len(starts)-1
            assert controller['present_updates']==[history['updates'][i] for i in indices]
            assert [(s['first_update'],s['last_update'],s['capture_count']) for s in controller['observed_presence_spans']]==[
                (history['updates'][a],history['updates'][b],b-a+1) for a,b in zip(starts,ends)]
            persistence_checks+=1
    # Rebuild every seed mean directly from two execution rows; frames/replicates
    # never become extra seed observations.
    executions={int(r['execution_id']):r for r in rows('executions.csv')}
    seed_rows={(r['role'],int(r['simulation_seed'])):r for r in rows('seed_means.csv')}
    aggregate_checks=0
    for role in cohort['logical_roles']:
        for seed,ids in zip([610001,610002,610003],role['execution_ids_by_seed']):
            for metric in next(iter(executions.values())):
                if metric in ['execution_id','simulation_seed','execution_replicate_id']:
                    continue
                vals=[executions[i][metric] for i in ids]
                expected=None if '' in vals else (float(vals[0])+float(vals[1]))/2
                saved=seed_rows[role['role'],seed][metric]
                assert (saved=='' and expected is None) or float(saved)==expected
                aggregate_checks+=1
    results={'passed':True,'input_state_hashes_checked':528,'controller_diversity_frames_checked':count_checks,
        'controller_histories_checked':persistence_checks,'entropy_arithmetic_comparisons':len(entropy_errors),
        'maximum_controller_entropy_error_bits':max(controller_errors),'maximum_resource_entropy_error_bits':max(entropy_errors),
        'replicate_to_seed_aggregates_checked':aggregate_checks,
        'arithmetic_tolerance_bits':2e-12,'tolerance_scope':'Independent float64 arithmetic agreement only; no tolerance on measured treatment effects',
        'no_simulation_or_inference':True}
    (output/'independent_checks.json').write_text(json.dumps(results,indent=2)+'\n')
    shutil.copyfile(__file__,output/'source'/Path(__file__).name)
    # Derivation source and checks are appended to this new analysis only.
    manifest={str(p.relative_to(output)):sha(p) for p in sorted(output.rglob('*')) if p.is_file() and p.name!='manifest.json'}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(results))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis-dir',type=Path,required=True)
    verify(parser.parse_args().analysis_dir.resolve())
