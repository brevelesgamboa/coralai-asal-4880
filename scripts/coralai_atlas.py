"""Saved atlas discovery and bounded CLI plans for the existing workbench."""
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import pickle
import uuid
from scripts.coralai_portability import resolve_interpreter

import numpy as np
from PIL import Image

from scripts.coralai_workbench import (ROOT, RAW, STUDY, ORIGINAL_ARCHIVE, Catalog,
                                       configuration, digest, read_json, atomic_json)

JOBS = RAW / "atlas_jobs"
CLIP_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
CLIP_WEIGHT_SHA = "2a2994d89bebd77abba5a554789dd9152a7e25467b79d88f6bd237d2dec5051c"
CONFIRMATION = {610001,610002,610003}
LEGACY_GALLERIES = {'test1':64, 'test2':128, 'test3':128, 'test4':128, 'test5':128}
JAX_LEGEND = "Genome hue; infrastructure brightness; energy glow; green reserve background. Separate JAX simulator."
ORIGINAL_LEGEND = "Recorded binary occupancy: white occupied, black empty. 224x224 nearest-neighbor scoring pixels; no resource or genome colors."


class NumericUnpickler(pickle.Unpickler):
    """Recorded numerical populations contain only dictionaries/NumPy arrays."""
    def find_class(self, module, name):
        allowed = {("numpy._core.multiarray","_reconstruct"):np._core.multiarray._reconstruct,
                   ("numpy.core.multiarray","_reconstruct"):np._core.multiarray._reconstruct,
                   ("numpy","ndarray"):np.ndarray, ("numpy","dtype"):np.dtype}
        if (module,name) not in allowed:
            raise ValueError("Historical atlas contains a non-numerical pickle object")
        return allowed[module,name]


@dataclass
class AtlasEntry:
    label: str
    identity: int | str
    row: int
    preview: Path | None = None
    image_array: np.ndarray | None = None
    config: dict | None = None
    provenance: dict = field(default_factory=dict)
    preset: object = None

    def image(self):
        if self.preview:
            expected = self.provenance.get("preview_sha256")
            if expected and digest(self.preview)!=expected:
                raise ValueError("Recorded preview hash mismatch")
            with Image.open(self.preview) as image:
                return image.convert("RGB")
        return Image.fromarray(self.image_array)


@dataclass
class Atlas:
    directory: Path
    backend: str
    label: str
    kind: str
    attribution: str
    entries: list = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    loaded: bool = False

    @property
    def legend(self):
        if self.kind=="legacy":
            return "Historical saved RGB; renderer and source metadata unavailable. Row indices are not recorded candidate IDs."
        return ORIGINAL_LEGEND if self.backend=="original" else JAX_LEGEND

    def load(self, catalog=None):
        if self.loaded:
            return self
        if (self.kind in {'jax','legacy'}) != (self.backend=='jax'):
            raise ValueError('Atlas kind and backend disagree')
        if self.kind=="study":
            catalog=catalog or Catalog()
            presets=[p for p in catalog.presets if (p.role or "").startswith("illumination:")]
            for row,preset in enumerate(presets):
                preview=catalog.previews(preset)[0]
                self.entries.append(AtlasEntry(preset.label,int(preset.role.split(':')[1]),row,
                    catalog.artifact(preview),config=preset.config,preset=preset,
                    provenance=preset.provenance | {"preview_sha256":preview["sha256"],
                       "recorded_execution_id":preview["execution_id"],"recorded_seed":preview["simulation_seed"]}))
            self.metadata=read_json(self.directory/'meta.json')
        elif self.kind=="original":
            self.metadata=read_json(self.directory/'meta.json')
            manifest=read_json(self.directory/'manifest.json')
            for row,cid in enumerate(read_json(self.directory/'archive.json')['retained_ids']):
                folder=self.directory/f'candidates/{cid:06d}'
                path=f'candidates/{cid:06d}/preview.png'
                candidate=read_json(folder/'candidate.json')
                self.entries.append(AtlasEntry(f"Candidate {cid:06d}",cid,row,folder/'preview.png',
                    config=configuration(candidate['config']),provenance={
                        "recorded_physics":self.metadata['physics_contract'],
                        "recorded_source_revision":self.metadata['source']['git_head'],
                        "recorded_scoring_renderer":self.metadata['renderer']['name'],
                        "preview_sha256":manifest[path],"configuration_source":str(folder/'candidate.json')}))
        elif self.kind=="jax":
            self.metadata=read_json(self.directory/'meta.json')
            path=self.directory/'archive.npz'
            if digest(path)!=self.metadata['archive_sha256']:
                raise ValueError("JAX archive checksum mismatch")
            with np.load(path,allow_pickle=False) as values:
                rgb=values['rgb']
                ids=values['candidate_id']
                if rgb.dtype!=np.uint8 or rgb.ndim!=4 or rgb.shape[-1]!=3 or len(ids)!=len(rgb):
                    raise ValueError("Malformed identified JAX previews")
                for row,cid in enumerate(ids):
                    self.entries.append(AtlasEntry(f"Candidate {int(cid):06d}",int(cid),row,
                        image_array=rgb[row].copy(),provenance={
                            "archive_sha256":self.metadata['archive_sha256'],
                            "source_revision":self.metadata['provenance']['source_revision'],
                            "effective_parameter_sha256":values['effective_parameter_sha256'][row].decode(),
                            "eval_key":values['eval_key'][row].tolist(),
                            "substrate":self.metadata['substrate']}))
        elif self.kind=="legacy":
            # Never accept arbitrary user pickle paths through atlas discovery.
            if self.directory.resolve() not in {(ROOT/'illumination_results'/name).resolve() for name in LEGACY_GALLERIES}:
                raise ValueError("Only the recorded numerical JAX populations are supported")
            path=self.directory/'pop.pkl'
            with path.open('rb') as file:
                values=NumericUnpickler(file).load()
            rgb=values['rgb']
            if not isinstance(rgb,np.ndarray) or rgb.ndim!=4 or rgb.shape[-1]!=3 or not np.isfinite(rgb).all():
                raise ValueError("Malformed historical saved RGB")
            images=np.rint(np.clip(rgb,0,1)*255).astype(np.uint8)
            fingerprint=digest(path)
            for row,image in enumerate(images):
                self.entries.append(AtlasEntry(f"Saved row {row:03d}",f"row:{row}",row,image_array=image,
                    provenance={"legacy_container_sha256":fingerprint,"source_revision":"unrecorded",
                                "renderer":"unrecorded","candidate_id":"unrecorded"}))
            self.metadata={"legacy":True,"container_sha256":fingerprint,"controller_shape":list(values['params'].shape),
                           "interpretation":"Saved pixels only; missing world keys, base tensors and source/model replay identity"}
        else:
            raise ValueError("Unknown atlas kind")
        self.loaded=True
        return self

    def capabilities(self):
        self.load()
        result={"browse":True,"png_export":True,"load_settings":self.backend=='original',
                "saved_export":False,"reexecute":False,"reason":""}
        if self.kind=='legacy':
            result['reason']='Legacy pixels only: required replay metadata is absent.'
        elif self.backend=='jax':
            world=self.metadata.get('world_source_sha256',{})
            matches=bool(world) and all((ROOT/f).is_file() and digest(ROOT/f)==sha for f,sha in world.items())
            result['saved_export']=matches and self.metadata.get('schema_version')==2
            result['reexecute']=result['saved_export'] and self.metadata['foundation_model']['name'] in {'clip','pixels'}
            recorded=self.metadata.get('provenance',{}).get('source_sha256',{})
            result['generation_source_matches']=all(recorded.get(path)==digest(ROOT/path) for path in ['main_illuminate.py','asal_metrics.py'])
            result['reexecution_validated']=False
            result['reason']='Eligible to attempt reconstruction with world/model checks. Generation source match: '+str(result['generation_source_matches'])+'. No re-execution has been validated by this capability check.' if result['reexecute'] else 'Recorded source/schema differs; browse saved pixels only.'
        elif self.kind=='original':
            sources=self.metadata['source']['source_sha256']
            simulator=self.metadata['source']['simulator_provenance']['source_sha256']
            result['saved_export']=True
            result['reexecute']=all((ROOT/f).is_file() and digest(ROOT/f)==sha for f,sha in sources.items()) and all(
                (ROOT/'external/coralai'/f).is_file() and digest(ROOT/'external/coralai'/f)==sha for f,sha in simulator.items())
            result['reason']='Re-execution also checks recorded runtime and model.' if result['reexecute'] else 'Recorded source differs. Load settings for a new original-Coralai execution instead.'
        else:
            result['reason']='Load settings for a new execution; shared-study records have no standalone candidate re-execution CLI.'
        return result

    def export_png(self,index,storage=RAW,path=None):
        entry=self.entries[index]
        storage=Path(storage); storage.mkdir(parents=True,exist_ok=True)
        path=Path(path) if path is not None else storage/f'atlas_{uuid.uuid4().hex}.png'
        if path.exists() or path.with_suffix('.json').exists():raise ValueError('Export destination already exists')
        path.parent.mkdir(parents=True,exist_ok=True)
        if entry.preview:
            entry.image()  # Check the recorded source before copying its bytes.
            path.write_bytes(entry.preview.read_bytes())
        else:
            entry.image().save(path)
        atomic_json(path.with_suffix('.json'),{"operation":"saved visual export; no simulation or inference",
            "atlas":str(self.directory),"backend":self.backend,"attribution":self.attribution,
            "entry_id":entry.identity,"archive_row":entry.row,"provenance":entry.provenance,
            "renderer":self.legend,"sha256":digest(path)})
        return path


class AtlasLibrary:
    def __init__(self,catalog=None):
        self.catalog=catalog or Catalog()
        self.archives=[]
        self.refresh()

    def refresh(self):
        existing={a.directory.resolve():a for a in self.archives}
        def add(directory,backend,label,kind,attribution):
            directory=Path(directory).resolve()
            if directory not in existing:
                existing[directory]=Atlas(directory,backend,label,kind,attribution)
        add(ORIGINAL_ARCHIVE,'original','Original Coralai archive (4 retained)','original','Original Torch/Taichi configuration-search integration')
        add(STUDY,'original','Completed study archive (5 retained)','study','Original Coralai shared three-mode study')
        for path in sorted((ROOT/'results/optional/atlas_validation').glob('*/archive.npz')):
            add(path.parent,'jax','JAX controller atlas: '+path.parent.name,'jax','JAX controller-atlas backend; versioned validation')
        for name,count in LEGACY_GALLERIES.items():
            directory=ROOT/'illumination_results'/name
            if (directory/'pop.pkl').exists():
                add(directory,'jax',f'Saved JAX {name} ({count} worlds)','legacy','Saved JAX controller-search atlas; replay identity unrecorded')
        for path in sorted(JOBS.glob('*/archive/meta.json')):
            plan=path.parent.parent/'plan.json'
            if not plan.exists() or read_json(plan).get('operation')!='generate':
                continue  # Native export/re-execution copies retain their source identity.
            if not ((path.parent/'archive.npz').exists() or (path.parent/'archive.json').exists()):
                continue
            try:self.register(path.parent,existing)
            except json.JSONDecodeError:continue  # A live writer can be between updates.
        self.archives=list(existing.values())
        return self.archives

    def register(self,directory,existing=None):
        directory=Path(directory).resolve()
        meta=read_json(directory/'meta.json')
        target=existing if existing is not None else {a.directory.resolve():a for a in self.archives}
        partial=' (partial: '+meta['status']+')' if meta.get('status') in {'interrupted','failed','running'} else ''
        if meta.get('schema_version')==2 and (directory/'archive.npz').exists():
            target.setdefault(directory,Atlas(directory,'jax','JAX GUI job: '+directory.parent.name+partial,'jax','JAX controller-search backend; GUI development job'))
        elif meta.get('kind')=='original_coralai_environment_configuration_illumination' and (directory/'archive.json').exists():
            target.setdefault(directory,Atlas(directory,'original','Original GUI job: '+directory.parent.name,'original','Original Coralai configuration-search backend; GUI development job'))
        else:
            raise ValueError("No supported saved atlas is available in this job yet")
        if existing is None:self.archives=list(target.values())
        return target[directory]


def validate_budget(value):
    spec=dict(value)
    if spec.get('backend') not in {'original','jax'}:
        raise ValueError('Select original Coralai or the JAX controller atlas')
    limits = (128,32,1000,4096) if spec['backend']=='jax' else (32,8,10,200)
    for key,low,high in zip(('pop_size','n_child','n_iters','rollout_steps'), (2,1,0,1), limits):
        if type(spec.get(key)) is not int or not low<=spec[key]<=high:
            raise ValueError(f'{key} must be {low}..{high}')
    for key in ['optimizer_seed','simulation_seed']:
        if type(spec.get(key)) is not int or not 0<=spec[key]<2**32 or spec[key] in CONFIRMATION:
            raise ValueError(f'{key} must be a development uint32 seed, excluding reserved confirmation seeds')
    if spec['backend']=='original' and spec['rollout_steps']!=200:
        raise ValueError('Original illumination requires its supported 200-update schedule')
    grid = spec.get('grid', 128 if spec['backend']=='jax' else 48)
    render_size = spec.get('render_size', 224)
    if spec['backend']=='jax':
        if type(grid) is not int or not 32<=grid<=512:
            raise ValueError('JAX grid size must be an integer 32..512 (recommended 128, 256, or 512)')
        if type(render_size) is not int or not 64<=render_size<=1024:
            raise ValueError('JAX visual render size must be an integer 64..1024 (recommended 224, 512, or 768)')
    else:
        if grid!=48:
            raise ValueError('Original configuration atlas requires its supported 48x48 grid')
        if render_size!=224:
            raise ValueError('Original configuration atlas scoring requires 224x224')
    spec['grid']=grid
    spec['render_size']=render_size
    spec['evaluations']=spec['pop_size']+spec['n_child']*spec['n_iters']
    if spec['backend']=='original' and spec['evaluations']>64:
        raise ValueError('Original GUI demonstrations are limited to 64 candidate evaluations')
    spec['total_updates']=spec['evaluations']*spec['rollout_steps']
    return spec


def demo_spec(backend='jax'):
    return dict(backend=backend,pop_size=4,n_child=2,n_iters=1,
                rollout_steps=50 if backend=='jax' else 200,optimizer_seed=0,simulation_seed=303,
                grid=(128 if backend=='jax' else 48),render_size=224)


def cached_clip():
    candidates=[]
    for variable in ['HF_HUB_CACHE','HUGGINGFACE_HUB_CACHE']:
        if os.environ.get(variable):candidates.append(Path(os.environ[variable]))
    if os.environ.get('HF_HOME'):candidates.append(Path(os.environ['HF_HOME'])/'hub')
    candidates.extend([Path.home()/'.cache/huggingface/hub',
        Path.home()/'.var/app/com.visualstudio.code/cache/huggingface/hub',ROOT/'.cache/atlas-hf/hub'])
    required=['flax_model.msgpack','config.json','preprocessor_config.json','tokenizer_config.json','vocab.json','merges.txt']
    for hub in candidates:
        path=hub/f'models--openai--clip-vit-base-patch32/snapshots/{CLIP_REVISION}'
        if all((path/name).is_file() for name in required):
            return path
    raise ValueError('Pinned CLIP is not cached. No download was attempted. Use the existing prepared model cache.')


def generation_command(spec,job,clip):
    spec=validate_budget(spec)
    job,clip=Path(job),Path(clip)
    common=['--seed',str(spec['optimizer_seed'])]
    if spec['backend']=='jax':
        return [resolve_interpreter(),str(ROOT/'main_illuminate.py'),'--substrate','coralai',
            '--substrate_config',str(ROOT/'configs/atlas_validation.json'),'--foundation_model','clip',
            '--clip_model_path',str(clip),'--offline','--eval_seed',str(spec['simulation_seed']),
            '--grid',str(spec['grid']),'--render_size',str(spec['render_size']),
            '--pop_size',str(spec['pop_size']),'--n_child',str(spec['n_child']),'--n_iters',str(spec['n_iters']),
            '--rollout_steps',str(spec['rollout_steps']),'--k_nbrs',str(min(2,spec['pop_size']-1)),
            '--record_selection','--save_dir',str(job/'archive'),'--progress_file',str(job/'progress.json'),*common]
    return [resolve_interpreter(),'-m','scripts.coralai_illuminate','search',
        '--config',str(job/'config.json'),'--search-config',str(job/'search.json'),
        '--output-dir',str(job/'archive'),'--raw-dir',str(job/'raw'),
        '--eval-seed',str(spec['simulation_seed']),'--seed-role','development_smoke',
        '--pop-size',str(spec['pop_size']),'--n-child',str(spec['n_child']),'--n-iters',str(spec['n_iters']),
        '--k-nbrs',str(min(2,spec['pop_size']-1)),*common]
