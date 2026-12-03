"""Five labeled NEAT review clips from saved states only; no simulator entry point."""

import argparse
import copy
import csv
from fractions import Fraction
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.compare_temporal_direct import (read_json, require, sha256, validate_execution, write_json)  # noqa: E402
from scripts.food_movement_records import expected_captures, validate_run_identity  # noqa: E402
from scripts.measure_behavior_change import load_frame  # noqa: E402
from scripts.compare_trail_reference import load_resource, occupancy_image, reserve_image  # noqa: E402


class ReviewSource:
    def __init__(self, run, label, config):
        self.run, self.label, self.config = Path(run).resolve(), label, config
        self.meta = validate_run_identity(self.run, config)
        self.hashes = {name: sha256(self.run / name) for name in ('config.json', 'meta.json')}
        self.captures = {}

    def capture(self, update):
        require(update in expected_captures(self.config['steps'], self.config['screenshot_interval']), 'Update was not scheduled')
        state = load_frame(self.run, update)
        require(state.shape == (1, 14, self.config['shape'], self.config['shape']), 'State shape differs')
        resource = load_resource(self.run, update)
        capacity = np.asarray(resource['capacity'])
        require(capacity.shape == state.shape[2:] and np.isfinite(capacity).all() and (capacity >= 0).all(), 'Invalid saved reserves')
        suffix = self.config.get('frame_state_format', 'pt')
        for prefix in ('update', 'resource'):
            name = f'frame_states/{prefix}_{update:07d}.{suffix}'
            self.hashes[name] = sha256(self.run / name)
        self.captures[str(update)] = {'embedded_completed_update': int(resource['completed_update']),
                                       'occupied_cells_full_grid': int((state[0, 13] >= 0).sum())}
        return state, capacity

    def metadata(self):
        return {'run': str(self.run), 'label': self.label, 'config': self.config,
                'simulator': 'NEAT Coralai coral_dev', 'simulator_provenance': self.meta['simulator_provenance'],
                'input_sha256': self.hashes, 'captures': self.captures}


def native_views(state, capacity, tile, roi=None):
    require(np.isfinite(state).all(), 'Nonfinite saved state')
    images = [occupancy_image(torch.from_numpy(state)), reserve_image(capacity)]
    width, height = images[0].size
    box = tuple(roi) if roi else (0, 0, width, height)
    x0, y0, x1, y1 = box
    require(0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height, 'ROI lies outside recorded grid')
    require(x1 - x0 == y1 - y0 and tile % (x1 - x0) == 0, 'Use identical integer nearest-neighbor scale')
    return [image.crop(box).resize((tile, tile), Image.Resampling.NEAREST) for image in images]


def font(size):
    for path in ('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', '/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf'):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


def compose(clip, update):
    tile, margin = clip['tile'], 16
    width, height = 2 * tile + 3 * margin, 2 * tile + 232
    canvas = Image.new('RGB', (width, height), (17, 22, 31))
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 10), clip['title'], fill='white', font=font(17))
    draw.text((margin, 38), f'NEAT Coralai | completed update {update:04d} | saved states only', fill='#d4d8de', font=font(15))
    roi = clip.get('roi')
    scale = f'ROI x{roi[0]}:{roi[2]}, y{roi[1]}:{roi[3]}' if roi else 'Full grids'
    draw.text((margin, 64), f"Capture every {clip['capture_interval']} updates | playback {clip['fps']} saved frames/s | {scale}",
              fill='#d4d8de', font=font(13))
    for column, source in enumerate(clip['sources']):
        x = margin + column * (tile + margin)
        config = source.config
        options = config['env_options']
        interval = options['shift_interval']
        movement = f"shift {options['shift_cells']} every {interval}" if interval else 'fixed food'
        draw.text((x, 94), f"{source.label} | seed {config['seed']} | {movement}", fill='white', font=font(14))
        state, capacity = source.capture(update)
        occupied, reserve = native_views(state, capacity, tile, roi)
        draw.text((x, 118), 'Occupancy: genome >= 0 (cyan)', fill='#45d3e6', font=font(14))
        canvas.paste(occupied, (x, 140))
        draw.text((x, 152 + tile), 'Remaining food reserve: shared scale 0..60', fill='#ffac4a', font=font(13))
        canvas.paste(reserve, (x, 176 + tile))
    draw.text((margin, height - 44), clip['note'], fill='#d4d8de', font=font(13))
    draw.text((margin, height - 23), 'Nearest display scaling; no intermediate states or model-generated frames.', fill='#d4d8de', font=font(13))
    return canvas


def encode(clip, output):
    require(not output.exists(), f'Output already exists: {output}')
    first = compose(clip, clip['updates'][0])
    command = ['ffmpeg', '-v', 'error', '-n', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{first.width}x{first.height}',
               '-r', str(clip['fps']), '-i', 'pipe:0', '-an', '-c:v', 'libx264', '-threads', '2', '-preset', 'medium', '-crf', '20',
               '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(output)]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE) as process:
        try:
            for index, update in enumerate(clip['updates']):
                frame = first if index == 0 else compose(clip, update)
                process.stdin.write(frame.tobytes())
            process.stdin.close()
            error = process.stderr.read().decode()
            require(process.wait() == 0, f'Video encoding failed: {error}')
        except Exception:
            process.kill(); process.wait()
            raise
    data = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0',
        '-show_entries', 'stream=width,height,nb_read_frames,avg_frame_rate,duration', '-of', 'json', str(output)], text=True))['streams'][0]
    require(int(data['nb_read_frames']) == len(clip['updates']), 'Encoded frame count differs')
    require(Fraction(data['avg_frame_rate']) == clip['fps'], 'Playback rate differs')
    require(abs(float(data['duration']) - len(clip['updates']) / clip['fps']) < .01, 'Encoded duration differs')
    return {'ffprobe': data, 'bytes': output.stat().st_size, 'sha256': sha256(output), 'encoder_argv': command}


def event_choices(rows, pairs):
    require(len(rows) == 6 and len(pairs) == 3, 'Expected all six event executions')
    ordered = sorted(rows, key=lambda r: (float(r['event_churn_rate']), r['execution']))
    require(all(np.isfinite(float(r['event_churn_rate'])) for r in ordered), 'Nonfinite selection metric')
    near = min(pairs, key=lambda r: (abs(float(r['difference_event_churn_rate'])), int(r['seed'])))
    require(float(near['image_novelty_gain']) < 0, 'Closest-turnover pair is not an unfavorable image case; review selection')
    return ordered[-1]['execution'], ordered[0]['execution'], int(near['seed'])


def plan(args):
    sources = {}

    def add(key, run, label, config):
        sources[key] = ReviewSource(run, label, config)
        return sources[key]

    manifest = read_json(args.food_batch_dir / 'batch_manifest.json')
    seed = min({int(r['seed']) for r in manifest['planned_runs'] if r['condition'] == 'fixed'} &
               {int(r['seed']) for r in manifest['planned_runs'] if r['condition'] == 'faster'})
    food = []
    for condition in ('fixed', 'faster'):
        config = dict(manifest['condition_configs'][condition], seed=seed)
        food.append(add(f'food/{condition}/{seed}', args.food_batch_dir / 'runs' / condition / f'seed_{seed}' / 'run', condition, config))
    reverse = [add(f'reversal/{name}', args.reversal_dir / 'local' / name / 'run', name,
                   read_json(args.reversal_dir / 'configs' / f'{name}.json')) for name in ('continues', 'reverses')]
    protocol = read_json(args.event_protocol)
    settings = protocol['settings']
    with (args.event_analysis_dir / 'executions.csv').open() as stream: rows = list(csv.DictReader(stream))
    with (args.event_analysis_dir / 'paired_by_seed.csv').open() as stream: pairs = list(csv.DictReader(stream))
    high, low, near_seed = event_choices(rows, pairs)
    for seed_value in protocol['evaluation_seeds']:
        for role in ('hand', 'selected'):
            execution = f'seed_{seed_value}/{role}'
            config = copy.deepcopy(protocol['configurations'][role]); config['seed'] = seed_value
            _, _, _, _, contract, _ = validate_execution(args.event_recording_dir,
                {'execution': execution, 'config': config, 'seed': seed_value}, settings, raw_root=args.event_recording_dir)
            require(contract['simulator'] == protocol['simulator'], 'Fresh event source differs from protocol')
            add(execution, args.event_recording_dir / execution / 'run', role, config)
    first_seed = protocol['evaluation_seeds'][0]
    clips = [
        {'name': '01_fixed_faster_seed1101.mp4', 'title': 'Fixed versus faster food | exploratory matched seed',
         'sources': food, 'updates': list(range(0, 1001, 50)), 'capture_interval': 50, 'fps': 4, 'tile': 400,
         'selection': 'Lowest shared exploratory seed; chosen before viewing, not maximum treatment effect.',
         'note': 'Matched seed and scale. Food movement is reserve motion, not cell locomotion.'},
        {'name': '02_continue_reverse_seed42.mp4', 'title': 'Continuing versus reversing food | intervention close-up',
         'sources': reverse, 'updates': list(range(400, 1001, 25)), 'capture_interval': 25, 'fps': 4, 'tile': 400,
         'roi': [300, 100, 400, 200], 'selection': 'Only recorded reversal seed; previously audited fixed ROI. Window brackets the intervention.',
         'note': 'Reversal enabled at update 500; first reversed shift 625. Fixed crop, no camera tracking.'},
        {'name': '03_hand_selected_seed101.mp4', 'title': 'Hand versus selected | first existing evaluation seed',
         'sources': [sources[f'seed_{first_seed}/{r}'] for r in ('hand', 'selected')],
         'updates': list(range(0, 201, 20)), 'capture_interval': 20, 'fps': 2, 'tile': 384,
         'selection': 'First pre-existing evaluation seed. Selected image novelty is better but occupancy turnover is lower.',
         'note': 'Fresh event-recorded trajectories; occupancy is a diagnostic view, not RGB morphology.'},
        {'name': '04_hand_selected_seed202_near_tie.mp4', 'title': 'Hand versus selected | closest turnover pair; image result unfavorable',
         'sources': [sources[f'seed_{near_seed}/{r}'] for r in ('hand', 'selected')],
         'updates': list(range(0, 201, 20)), 'capture_interval': 20, 'fps': 2, 'tile': 384,
         'selection': 'Minimum absolute paired turnover difference across the three seeds; selected has worse image loss. Descriptive near tie, not statistical equivalence.',
         'note': 'Near tie in normalized event turnover; selected image loss is worse. Same update times.'},
        {'name': '05_high_low_turnover.mp4', 'title': 'High versus low turnover | descriptive extrema among six executions',
         'sources': [sources[high], sources[low]], 'updates': list(range(0, 201, 20)), 'capture_interval': 20, 'fps': 2, 'tile': 384,
         'selection': 'Maximum/minimum scored-window event churn among ALL six fresh executions. Different seeds and configs; not a paired treatment effect.',
         'note': 'Different seeds/configurations. Extremes illustrate turnover, not useful behavior or complexity.'},
    ]
    # File labels must agree with dynamic deterministic selection.
    require(seed == 1101 and first_seed == 101 and near_seed == 202, 'Selection changed; update clip labels explicitly')
    for clip in clips:
        require(all(all(u in expected_captures(s.config['steps'], s.config['screenshot_interval']) for u in clip['updates']) for s in clip['sources']),
                'Compared sources lack a common capture schedule')
    return clips, sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('food-batch-dir', 'reversal-dir', 'event-recording-dir', 'output-dir'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--event-protocol', type=Path, default=Path('results/week14/issue47_event_recording/protocol.json'))
    parser.add_argument('--event-analysis-dir', type=Path, default=Path('results/week14/issue47_event_recording/analysis'))
    args = parser.parse_args()
    require(not args.output_dir.exists(), f'Output already exists: {args.output_dir}')
    require(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'Existing ffmpeg/ffprobe required')
    require(shutil.disk_usage(args.output_dir.parent if args.output_dir.parent.exists() else ROOT).free > 256 * 1024**2,
            'Require 256 MiB free for review encoding')
    clips, sources = plan(args)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    outputs = []
    for clip in clips:
        result = encode(clip, args.output_dir / clip['name'])
        outputs.append({k: v for k, v in clip.items() if k != 'sources'} |
                       {'sources': [str(s.run) for s in clip['sources']], **result})
        print('Created', clip['name'], result['bytes'], 'bytes', flush=True)
    for source in sources.values():
        require(all(sha256(source.run / name) == digest for name, digest in source.hashes.items()), 'A recorded input changed')
    write_json(args.output_dir / 'manifest.json', {'clips': outputs,
        'sources': {key: source.metadata() for key, source in sources.items() if source.captures},
        'source_sha256': {name: sha256(ROOT / name) for name in ('scripts/build_visual_review_pack.py', 'scripts/compare_trail_reference.py',
            'scripts/compare_temporal_direct.py', 'scripts/measure_behavior_change.py', 'scripts/coralai_rendering.py')},
        'selection_inputs_sha256': {str(p): sha256(p) for p in (args.food_batch_dir / 'batch_manifest.json', args.event_protocol,
            args.event_analysis_dir / 'executions.csv', args.event_analysis_dir / 'paired_by_seed.csv')},
        'interpretation': 'Review examples from existing NEAT recordings, not the separate JAX atlas. Reserve view uses physical shared scale 0..60 and occupancy is binary cyan. Cropped reversal omits global context. Sparse saved frames cannot show intermediate dynamics.',
        'command_argv': sys.argv})


if __name__ == '__main__':
    main()
