"""Read-only comparison of identified saved original-Coralai executions.

No rollouts, controller forwards, inference or alternate measurement formulas.
"""
from dataclasses import dataclass, field
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.coralai_workbench import (ROOT, RAW, STUDY, SECONDARY, ORIGINAL_ARCHIVE,
    Catalog, read_json, digest, atomic_json)
from scripts.coralai_gui_controls import ImageCache
from scripts.coralai_rendering import (OCCUPANCY, GENOME_RGB, COLONY_HSV_RGB,
    render_genome_rgb, render_colony_hsv_rgb, render_scoring_state, rgb_image)
from scripts.coralai_gui_display import DISPLAY_LEGEND, HSV_DISPLAY_LEGEND
from scripts.coralai_secondary import (SPEC, SPEC_SHA256, resource_entropy, registry,
    controller_counts, sampled_persistence, MappingUnavailable)
from scripts.score_entropy import score_checkpoint
from scripts.coralai_portability import resolve_recorded

MODES = {'hsv': (COLONY_HSV_RGB, HSV_DISPLAY_LEGEND+' Local-ID hues do not identify the same controller contents across executions.'),
         'minmax': (GENOME_RGB, DISPLAY_LEGEND+' Per-frame normalization is not a shared numeric color scale; ID colors do not establish shared contents.'),
         'scoring': (OCCUPANCY, 'Binary occupancy scoring view: white occupied, black empty; no overlays in scoring pixels.')}


def rows(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream))


def number(value):
    if value in (None,''):return None
    result=float(value)
    if not np.isfinite(result):raise ValueError('Measurement table contains a nonfinite value')
    return result


def definitions():
    if digest(SPEC) != SPEC_SHA256:
        raise ValueError('Secondary measurement specification identity changed')
    spec = read_json(SPEC)
    return {'specification': str(SPEC), 'sha256': SPEC_SHA256,
        'occupancy': {'definition': spec['resources']['occupancy'], 'units': 'fraction of grid cells', 'window': 'selected completed update'},
        'controller_diversity': {'definition': spec['controller']['diversity'], 'units': 'bits', 'window': 'selected completed update'},
        'sampled_content_retention': {'definition': 'Controller contents present at the first and every sampled capture, divided by contents present at the first; not ancestry or continuous survival.',
            'units': 'fraction', 'window': 'explicit capture updates; unavailable when a required mapping is absent'},
        'resource_entropy': {'definition': spec['entropy']['mixed_reference_entropy_bits'], 'units': 'bits relative to zero atom plus native-unit Lebesgue measure',
            'scope': 'all_grid', 'settings': spec['entropy'], 'resources': spec['resources']['variables'], 'window': 'selected completed update'},
        'study_windows': spec['windows'], 'study_aggregation': spec['aggregation'],
        'interpretation': 'Supported measurements are not a proven complexity score.'}


@dataclass
class Execution:
    identity: str
    label: str
    run: Path
    meta: dict
    config: dict
    compact: Path | None = None
    expected: dict = field(default_factory=dict)
    captures: dict = field(default_factory=dict)
    roles: list = field(default_factory=list)
    execution_id: int | None = None
    replicate: int | None = None
    phase: str = 'exploratory'
    inputs: dict = field(default_factory=dict)
    unavailable: list = field(default_factory=list)
    recorded_measurements: dict = field(default_factory=dict)
    recorded_renderer: dict = field(default_factory=dict)

    def checked(self, path):
        path = Path(path).resolve()
        value = digest(path)
        expected = self.expected.get(str(path))
        if expected is not None and value != expected:
            raise ValueError(f'Recorded input hash mismatch: {path}')
        prior = self.inputs.get(str(path))
        if prior is not None and value != prior:
            raise ValueError(f'Input changed since loading: {path}')
        self.inputs[str(path)] = value
        return path

    def json(self, path):
        return read_json(self.checked(path))

    def source(self):
        return {'identity': self.identity, 'label': self.label, 'raw_run': str(self.run),
            'execution_id': self.execution_id, 'replicate': self.replicate, 'phase': self.phase,
            'roles': self.roles, 'seed': self.config.get('seed'), 'grid': self.meta.get('shape'),
            'configured_duration': self.config.get('steps'), 'completed_updates': self.meta.get('completed_steps'),
            'status': self.meta.get('status', 'recorded'), 'physics': self.meta.get('physics_contract', 'unavailable'),
            'simulator': self.meta.get('simulator_provenance'), 'runtime': self.meta.get('runtime_settings'),
            'environment': self.meta.get('env'), 'effective_config': self.config,
            'unavailable': self.unavailable, 'recorded_scoring_renderer': self.recorded_renderer}


class Library:
    def __init__(self, storage=RAW, catalog=None):
        self.catalog, self.storage = catalog or Catalog(), Path(storage)
        self.cache = ImageCache(32)
        self.spec = read_json(SPEC)
        self.definitions = definitions()
        self.records = []
        self.manifests = {}
        self.secondary_manifest = read_json(SECONDARY/'manifest.json')
        self.secondary_inputs = {str(SECONDARY/'manifest.json'):digest(SECONDARY/'manifest.json'), str(SPEC):SPEC_SHA256}
        self.controller_rows = {(int(r['execution_id']), int(r['completed_update'])): r for r in self.secondary('controller_frames.csv')}
        self.resource_rows = {(int(r['execution_id']),int(r['completed_update']),r['resource']):r for r in self.secondary('resource_frames.csv') if r['scope']=='all_grid' and float(r['bin_width'])==self.spec['entropy']['primary_bin_width']}
        self.execution_rows = {int(r['execution_id']): r for r in self.secondary('executions.csv')}
        self.seed_rows = self.secondary('seed_means.csv')
        self.cohort = self.secondary('cohort.json', json_data=True)

    def secondary(self, name, json_data=False):
        path = SECONDARY/name
        if digest(path) != self.secondary_manifest[name]:
            raise ValueError(f'Frozen secondary measurement changed: {name}')
        self.secondary_inputs[str(path)] = self.secondary_manifest[name]
        return read_json(path) if json_data else rows(path)

    def discover(self):
        records = []
        grouped = {}
        for entry in self.catalog.exports:
            grouped.setdefault(entry['execution_id'], set()).add(entry['logical_id'])
        for identity, roles in grouped.items():
            folder = STUDY/f'evaluations/candidates/{identity:06d}'
            records.append(self.recorded(folder, STUDY, identity, sorted(roles), 'study'))
        for identity in read_json(ORIGINAL_ARCHIVE/'archive.json')['retained_ids']:
            records.append(self.recorded(ORIGINAL_ARCHIVE/f'candidates/{identity:06d}', ORIGINAL_ARCHIVE,
                identity, [f'original smoke archive {identity}'], 'original-smoke'))
        if self.storage.is_dir():
            for job in sorted(self.storage.iterdir(), reverse=True):
                if not (job/'run/meta.json').is_file() or not (job/'launch.json').is_file():
                    continue
                try:
                    meta, launch = read_json(job/'run/meta.json'), read_json(job/'launch.json')
                    status = read_json(job/'control/status.json') if (job/'control/status.json').exists() else {}
                    if status.get('status') not in {'completed', 'interrupted', 'failed'}:
                        continue
                    meta['status'] = status['status']
                    record = Execution('workbench:'+launch['execution_id'],
                        f"Workbench {launch['execution_id']} ({status['status']})", (job/'run').resolve(), meta,
                        read_json(job/'run/config.json'))
                    for path in [job/'launch.json', job/'run/config.json', job/'run/meta.json']:
                        record.checked(path)
                    self.find_captures(record)
                    records.append(record)
                except (OSError, ValueError, KeyError):
                    continue  # Incomplete startup is not a recorded execution.
        self.records = records
        return records

    def recorded(self, folder, base, identity, roles, prefix):
        if base not in self.manifests:self.manifests[base]=read_json(base/'manifest.json')
        manifest = self.manifests[base]
        prefix_path=folder.relative_to(base).as_posix()+'/'
        expected = {str((base/p).resolve()): h for p,h in manifest.items() if p.startswith(prefix_path)}
        def checked_json(path):
            if digest(path) != expected[str(path.resolve())]:
                raise ValueError(f'Recorded input changed: {path}')
            return read_json(path)
        raw = checked_json(folder/'raw_manifest.json')
        # Verify the execution identity eagerly, then verify large captures on
        # access through Execution.checked. Compact previews need no raw data.
        identity_hashes = {p:h for p,h in raw['sha256'].items() if p in {'meta.json', 'config.json'}}
        raw_unavailable = None
        try:
            run = resolve_recorded(raw['run'], relative=raw.get('run_relative_to_repository'), hashes=identity_hashes)
        except FileNotFoundError as error:
            raw_unavailable = str(error)
            run = ROOT/'.cache/unavailable_recorded_data'/f'{prefix}_{identity}'
        expected.update({str((run/p).resolve()):h for p,h in raw['sha256'].items()})
        meta = checked_json(folder/'run_meta.json')
        config = checked_json(folder/'effective_config.json')
        shared = checked_json(folder/'shared_scores.json') if prefix == 'study' else {}
        seed = shared.get('simulation_seed', config['seed'])
        replicate = shared.get('execution_replicate_id')
        logicals={r.removeprefix('confirm_') for r in roles}
        names=sorted({p.label for p in self.catalog.presets if p.logical_id in logicals}) if prefix=='study' else roles
        title=', '.join(names or roles)
        record = Execution(f'{prefix}:{identity}', f"{title} | {shared.get('phase','smoke')} execution {identity} | seed {seed} | r{replicate if replicate is not None else '?'}",
            run, meta, config, folder, expected, roles=roles, execution_id=identity,
            replicate=replicate, phase=shared.get('phase','smoke'))
        if raw_unavailable:record.unavailable.append(raw_unavailable)
        for path in [base/'manifest.json', folder/'raw_manifest.json', folder/'run_meta.json', folder/'effective_config.json']:
            record.checked(path)
        score = record.json(folder/'scores.json')
        record.recorded_measurements={r['completed_update']:r for r in score['measurements']}
        record.recorded_renderer=score.get('renderer',{})
        for row in score['measurements']:
            u = row['completed_update']
            image = folder/f'scoring_images/update_{u:07d}.png'
            if image.is_file():
                record.captures[u] = {'scoring': image, 'timestamp_basis': 'recorded scores completed_update'}
        self.find_captures(record)
        return record

    def find_captures(self, record):
        # Filenames are interpreted only for runners recording this timing rule.
        timing = record.meta.get('frame_update_rule', '')
        if 'completed update' in timing:
            for path in sorted((record.run/'frame_states').glob('update_*.pt')):
                u = int(path.stem.split('_')[-1])
                record.captures.setdefault(u, {})['state'] = path
                record.captures[u]['timestamp_basis'] = timing
        for checkpoint in sorted(record.run.glob('checkpoint_*')):
            path = checkpoint/'meta.json'
            if not path.is_file():continue
            info = record.json(path)
            u = info['step']
            state = checkpoint/'substrate.pt'
            if state.is_file():
                record.captures.setdefault(u, {}).setdefault('state', state)
                record.captures[u]['checkpoint'] = checkpoint
                record.captures[u].setdefault('timestamp_basis','native checkpoint meta.step')
        if not record.captures:
            record.unavailable.append('No timestamped saved captures are available')

    def state(self, record, update):
        import torch
        path = record.captures[update].get('state')
        if path is None:
            return None
        record.checked(path)
        resource=record.run/f'frame_states/resource_{update:07d}.pt'
        if resource.is_file():
            saved=torch.load(record.checked(resource),weights_only=True)
            if saved['completed_update']!=update:raise ValueError('Capture resource timestamp mismatch')
        score_checkpoint(path, bin_width=self.spec['entropy']['primary_bin_width'])
        state = torch.load(path, map_location='cpu', weights_only=True)
        if list(state.shape[2:]) != record.meta['shape']:
            raise ValueError('Saved state grid disagrees with execution metadata')
        return state

    def mapping(self, record, update):
        import pickle
        checkpoint = record.captures[update].get('checkpoint')
        if checkpoint is None:return None
        path = checkpoint/'population.pkl'
        if not path.is_file():return None
        # Discovery supplies only repository-owned study/workbench native files.
        from os import environ
        data_root = environ.get('CORALAI_DATA_ROOT')
        if not record.run.is_relative_to(ROOT) and not (data_root and record.run.is_relative_to(Path(data_root).resolve())):
            raise ValueError('Controller registries require repository-owned recordings')
        try:
            with record.checked(path).open('rb') as stream:
                population = pickle.load(stream)
            if population['timestep'] != update:
                raise MappingUnavailable('Controller registry timestamp mismatch')
            return registry(population, self.spec['controller']['architecture'])
        except (MappingUnavailable, KeyError, TypeError, FileNotFoundError, ModuleNotFoundError) as error:
            reason=f'Controller mapping unavailable at {update}: {error}'
            if reason not in record.unavailable:record.unavailable.append(reason)
            return None

    def metadata(self, record):
        source = record.source()
        first = min(record.captures) if record.captures else None
        mapping = self.mapping(record, first) if first == 0 else None
        source['initial_controller_identity'] = (hashlib.sha256(json.dumps(mapping,sort_keys=True).encode()).hexdigest() if mapping else None)
        source['initial_controller_identity_definition'] = 'Ordered local-ID to deployed-content signatures from native update-0 registry'
        if record.compact is not None and (record.compact/'initial_controller.json').is_file():
            source['initial_controller_provenance']=record.json(record.compact/'initial_controller.json')
            if source['initial_controller_identity'] is None:
                source['initial_controller_identity']=source['initial_controller_provenance']['parameters_sha256']
                source['initial_controller_identity_definition']='Recorded controller_record parameter hash; distinct encoding from the native content-map hash'
        else:
            source['initial_controller_provenance']={'native_registry_content_map_sha256':source['initial_controller_identity']}
        resource = record.run/'frame_states/resource_0000000.pt'
        source['initial_reserve_total'] = record.meta.get('resource_budget',{}).get('initial_capacity')
        if resource.is_file():
            import torch
            data = torch.load(record.checked(resource), weights_only=True)
            if data['completed_update'] != 0:raise ValueError('Initial reserve timestamp mismatch')
            source['initial_reserve_total'] = data['initial_capacity']
        return source

    def frame(self, record, update, mode):
        if mode not in MODES:raise ValueError('Unsupported comparison display mode')
        if update not in record.captures:raise ValueError('Requested update was not captured')
        cap = record.captures[update]
        paths = [record.checked(p) for k,p in cap.items() if k in {'state','scoring'}]
        token = (record.identity,update,mode,tuple(record.inputs[str(p.resolve())] for p in paths))
        def build():
            state = self.state(record, update)
            if mode == 'scoring' and 'scoring' in cap and record.recorded_renderer.get('name')==OCCUPANCY:
                with Image.open(cap['scoring']) as image:display = image.convert('RGB')
                if state is not None and not np.array_equal(np.asarray(display),np.asarray(rgb_image(render_scoring_state(state)))):
                    raise ValueError('Saved scoring image and raw state differ')
                origin = 'recorded scoring pixels'
            elif state is not None:
                display = (render_colony_hsv_rgb(state) if mode == 'hsv' else render_genome_rgb(state) if mode == 'minmax'
                    else rgb_image(render_scoring_state(state)))
                origin = 'derived from saved state; scoring inputs unchanged'
            else:
                raise ValueError('This display mode needs a saved state, which is unavailable')
            return display, {'identity':record.identity,'completed_update':update,'renderer':MODES[mode][0],
                'legend':MODES[mode][1], 'operation':origin,'timestamp_basis':cap['timestamp_basis']}
        return self.cache.get(token,build)

    def measurements(self, record, update):
        state = self.state(record, update)
        result = dict(completed_update=update, occupancy=None, controller_diversity=None,
                      energy_entropy=None, infrastructure_entropy=None, unavailable={})
        recorded=record.recorded_measurements.get(update,{})
        result['occupancy']=recorded.get('occupied_fraction')
        secondary=record.identity.startswith('study:')
        controller=self.controller_rows.get((record.execution_id,update)) if secondary else None
        if controller and controller['status']=='complete':result['controller_diversity']=number(controller['controller_shannon_bits'])
        for name in ['energy','infrastructure']:
            saved=self.resource_rows.get((record.execution_id,update,name)) if secondary else None
            if saved:result[name+'_entropy']=number(saved['mixed_reference_entropy_bits'])
        if state is None:
            result['unavailable']['state'] = 'Saved tensor unavailable; only identified recorded measurement tables are shown. Other values remain unavailable'
            return result
        base = score_checkpoint(record.captures[update]['state'], bin_width=.1)
        result['occupancy'] = base['alive_cells'] / (base['grid_shape'][0]*base['grid_shape'][1])
        for name, ch in [('energy',0),('infrastructure',1)]:
            try:result[name+'_entropy'] = resource_entropy(state[0,ch].numpy(), self.spec['entropy']['primary_bin_width'])['mixed_reference_entropy_bits']
            except ValueError as error:
                result[name+'_entropy']=None;result['unavailable'][name+'_entropy']=str(error)
        row = self.controller_rows.get((record.execution_id,update)) if record.identity.startswith('study:') else None
        if row and row['status']=='complete':
            result['controller_diversity'] = number(row['controller_shannon_bits'])
        else:
            mapping = self.mapping(record,update)
            if mapping is not None:
                result['controller_diversity'] = controller_counts(state[0,13].numpy(),mapping)[1]['controller_shannon_bits']
            else:result['unavailable']['controller_diversity'] = 'No validated native registry for this capture'
        return result

    def persistence(self, record):
        row = self.execution_rows.get(record.execution_id) if record.identity.startswith('study:') else None
        if row:
            return {'window':self.spec['windows']['persistence_late'],
                'value':number(row['persistence.late.first_all_samples_retention_fraction']),
                'source':'frozen secondary late-window execution table'}
        updates = sorted(record.captures)
        if len(updates) < 2:return {'window':updates,'value':None,'reason':'At least two mapped captures are required'}
        observations = []
        for u in updates:
            mapping = self.mapping(record,u)
            state = self.state(record,u) if mapping is not None else None
            observations.append(controller_counts(state[0,13].numpy(),mapping)[0] if state is not None else None)
        summary,_ = sampled_persistence(updates,observations)
        return {'window':updates,'value':summary.get('first_all_samples_retention_fraction'),
            'source':'existing sampled_persistence on available recorded schedule', 'status':summary['status'],
            'reason':'Unvalidated intermediate mappings stay unavailable; local IDs do not prove controller identity'}

    def summaries(self, selected):
        roles = {r for role in self.cohort['logical_roles'] for record in selected
                 if record.identity.startswith('study:') and any(record.execution_id in ids for ids in role['execution_ids_by_seed'])
                 for r in [role['role']]}
        keys = ['late.controller_shannon_bits','persistence.late.first_all_samples_retention_fraction',
                'late.energy.all_grid.h0.1.mixed_reference_entropy_bits','late.infrastructure.all_grid.h0.1.mixed_reference_entropy_bits']
        return {'aggregation':self.spec['aggregation'], 'windows':self.spec['windows'],
            'meaning':'Frozen confirmation summaries: mean of two executions within each seed. Each seed is shown separately; no new pooling or paired inference. Supervised selected handmade and shares its executions, not independent evidence.',
            'availability':'available' if roles else 'unavailable outside the frozen confirmation cohort',
            'logical_roles':[role for role in self.cohort['logical_roles'] if role['role'] in roles],
            'rows':[{k:(row[k] if k in ['role','simulation_seed'] else number(row[k])) for k in ['role','simulation_seed',*keys]}
                    for row in self.seed_rows if row['role'] in roles]}


def common_updates(records):
    return sorted(set.intersection(*(set(r.captures) for r in records))) if records else []


def compatibility(sources, updates):
    keys = ['physics','simulator','grid','configured_duration','completed_updates','seed',
            'initial_controller_identity','initial_controller_identity_definition','initial_reserve_total','environment','effective_config','runtime','measurement_windows']
    differences = {}; unknown = []
    for key in keys:
        values = [s.get(key) for s in sources]
        if any(v is None for v in values):unknown.append(key)
        if any(v != values[0] for v in values[1:]):differences[key] = values
    if len(set(updates)) > 1:differences['capture_updates'] = updates
    return {'classification':'Descriptive comparison of saved single executions; no controlled or paired claim',
            'differences':differences,'unknown':unknown,
            'caution':'A shared seed does not guarantee identical initial controllers or trajectories. Measurement windows and sampling must also match.'}


def compare(library, records, updates, mode):
    if len(records) not in {2,3} or len({r.identity for r in records}) != len(records):
        raise ValueError('Choose two or three distinct executions')
    if len(updates) != len(records):raise ValueError('Each execution needs an actual recorded update')
    if any(u not in r.captures for r,u in zip(records,updates)):raise ValueError('Use only actual recorded capture updates')
    images, frames, measures, sources = [], [], [], []
    for record,u in zip(records,updates):
        try:image,frame = library.frame(record,u,mode)
        except ValueError as error:
            image = Image.new('RGB',(224,224),'#17202c')
            ImageDraw.Draw(image).text((10,90),'Display unavailable',fill='white')
            frame = {'identity':record.identity,'completed_update':u,'unavailable':str(error)}
        images.append(image);frames.append(frame)
        measures.append({'identity':record.identity,'frame':library.measurements(record,u),'persistence':library.persistence(record)})
        source=library.metadata(record)
        source['measurement_windows']={'frame':[u],'sampled_content_retention':measures[-1]['persistence']['window']}
        sources.append(source)
    data = {'operation':'Read saved captures; no simulation or inference', 'display_mode':mode,
        'renderer':MODES[mode][0],'legend':MODES[mode][1],
        'renderer_source_sha256':{'scripts/coralai_rendering.py':digest(ROOT/'scripts/coralai_rendering.py')},'synchronized':len(set(updates))==1,
        'common_updates':common_updates(records),'frames':frames,'measurements':measures,'sources':sources,
        'compatibility':compatibility(sources,updates),'definitions':library.definitions,
        'study_summary':library.summaries(records)}
    data['inputs'] = {p:h for r in records for p,h in r.inputs.items()} | library.secondary_inputs
    return images,data


def export_comparison(images, data, destination):
    """The displayed saved captures and supported values, plus a verifiable manifest."""
    import textwrap
    destination = Path(destination).resolve(); destination.mkdir(parents=True,exist_ok=False)
    tile, heading, foot = 440, 225, 330
    sheet = Image.new('RGB',(len(images)*tile,heading+tile+foot),'#101722')
    draw=ImageDraw.Draw(sheet);font=ImageFont.load_default(size=16)
    draw.text((12,10),'Coralai comparison | saved captures | descriptive single executions',font=font,fill='white')
    draw.text((12,34),'Synchronized common update' if data['synchronized'] else 'Independent actual recorded updates',font=font,fill='#f0cb73')
    for i,(image,frame,measurement) in enumerate(zip(images,data['frames'],data['measurements'])):
        x=i*tile
        source=data['sources'][i]
        title=source['label'].split('|')[0].strip()
        draw.multiline_text((x+10,60),'\n'.join(textwrap.wrap(title,43)[:3]),font=font,fill='white')
        label=f"{frame['identity']} | update {frame['completed_update']}"
        draw.multiline_text((x+10,118),'\n'.join(textwrap.wrap(label,43)),font=font,fill='white')
        context=f"seed {source.get('seed')} | grid {source.get('grid')} | initial reserve {source.get('initial_reserve_total')}"
        draw.multiline_text((x+10,174),'\n'.join(textwrap.wrap(context,43)),font=font,fill='#c0d6ee')
        factor=min((tile-20)/image.width,(tile-20)/image.height)
        thumb=image.resize((max(1,round(image.width*factor)),max(1,round(image.height*factor))),Image.Resampling.NEAREST)
        sheet.paste(thumb,(x+(tile-thumb.width)//2,heading+(tile-thumb.height)//2))
        lines=[]
        for name,unit in [('occupancy','fraction'),('controller_diversity','bits'),('energy_entropy','bits'),('infrastructure_entropy','bits')]:
            value=measurement['frame'][name]
            label={'occupancy':'Occupancy','controller_diversity':'Controller diversity','energy_entropy':'Smoothed energy entropy','infrastructure_entropy':'Smoothed infra entropy'}[name]
            lines.append(f"{label}: {value:.6g} {unit}" if value is not None else f'{label}: unavailable')
        p=measurement['persistence'];value=p['value']
        lines.append('Sampled content retention: '+(f'{value:.6g} fraction' if value is not None else 'unavailable'))
        lines+=textwrap.wrap('Retention window: '+str(p['window']),45)
        if frame.get('unavailable'):lines+=textwrap.wrap(frame['unavailable'],45)
        draw.multiline_text((x+10,heading+tile+6),'\n'.join(lines),font=font,fill='white')
    # Full legends, definitions, windows and compatibility remain readable in JSON.
    legend=data['legend']+' Resource entropy: h=0.1, zero atom + uniform positive bins; all grid. Definitions and source identities in comparison.json.'
    draw.multiline_text((12,sheet.height-92),'\n'.join(textwrap.wrap(legend,max(60,len(images)*51))),font=font,fill='#bcd2e9')
    sheet.save(destination/'comparison.png')
    atomic_json(destination/'comparison.json',data)
    atomic_json(destination/'manifest.json',{'schema_version':1,'operation':data['operation'],
        'inputs':data['inputs'],'frames':data['frames'],'display_mode':data['display_mode'],
        'renderer':data['renderer'],'renderer_source_sha256':data['renderer_source_sha256'],'definitions':data['definitions'],'source_identities':data['sources'],
        'implementation_sha256':{Path(__file__).relative_to(ROOT).as_posix():digest(__file__)},
        'files':{name:digest(destination/name) for name in ['comparison.png','comparison.json']}})
    return destination
