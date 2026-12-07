"""Explicit original-backend supervised plans, using the existing public CLI."""
from copy import deepcopy
from scripts.coralai_atlas import ROOT, INTERPRETER, CONFIRMATION
from scripts.coralai_gui_controls import target
from scripts.coralai_workbench import configuration, read_json


def supervised_plan(spec, prompt, pending):
    prompt=target(prompt)
    config=configuration(pending)
    seed=spec['simulation_seed']
    if type(seed) is not int or not 0<=seed<2**32-1 or {seed,seed+1} & CONFIRMATION:
        raise ValueError('Choose two adjacent development seeds outside the reserved confirmation seeds')
    if not 4<=spec['pop_size']<=16 or not 1<=spec['n_iters']<=10:
        raise ValueError('Supervised GUI search supports population 4..16 and iterations 1..10')
    if type(spec['optimizer_seed']) is not int or not 0<=spec['optimizer_seed']<2**32:
        raise ValueError('Optimizer seed must be uint32')
    # Use the supported recorded search schema; never run held-out comparisons.
    settings=deepcopy(read_json(ROOT/'configs/coralai_supervised.search.json'))
    comparisons=[s for s in (401,402,403,404,405) if s not in {seed,seed+1}][:3]
    settings.update(prompt=prompt,search_seeds=[seed,seed+1],comparison_seeds=comparisons,
                    heldout_after_search=False,scoring_renderer='occupancy_binary_nearest_v1')
    config.update(seed=seed)
    from scripts.coralai_search import validate_setup
    validate_setup(config,settings)
    if not config['save_frame_states'] or config.get('frame_state_format','pt')!='pt':
        raise ValueError('Supervised scoring requires supported PT frame captures')
    evaluations=2*(1+spec['pop_size']*spec['n_iters'])
    return {'operation':'supervised','backend':'original','config':config,'settings':settings,
            'optimizer_seed':spec['optimizer_seed'],'pop_size':spec['pop_size'],'n_iters':spec['n_iters'],
            'evaluations':evaluations,'total_updates':evaluations*config['steps'],
            'interpretation':'New exploratory search; two development seeds, no held-out runs. Not the frozen study protocol.'}


def supervised_command(plan,job):
    return [str(INTERPRETER),str(ROOT/'main_opt.py'),'--substrate','coralai',
            '--coralai_config',str(job/'config.json'),'--coralai_search_config',str(job/'search.json'),
            '--coralai_objective','supervised','--pop_size',str(plan['pop_size']),
            '--coralai_renderer','occupancy_binary_nearest_v1',
            '--n_iters',str(plan['n_iters']),'--seed',str(plan['optimizer_seed']),
            '--save_dir',str(job/'search')]
