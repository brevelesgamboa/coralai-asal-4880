"""Export every atlas entry or replay identified candidates; never rerun search."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from main_illuminate import export_gallery, replay_archive, render_archive_highres


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run_dir', type=Path, required=True)
    parser.add_argument('--candidate_ids', nargs='+', type=int, help='reconstruct these saved candidate IDs and compare images/embeddings')
    parser.add_argument('--clip_model_path', type=Path)
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--render_size', type=int, help='Run saved controllers again at this display resolution, without CLIP; this executes simulations')
    parser.add_argument('--output_dir', type=Path, help='Destination folder for high-resolution render output')
    args = parser.parse_args()
    if args.render_size:
        out, manifest = render_archive_highres(args.run_dir, render_size=args.render_size,
                                               destination=args.output_dir, candidate_ids=args.candidate_ids)
        print({'output': str(out), 'count': len(manifest['entries']), 'render_size': args.render_size})
    elif args.candidate_ids:
        print(replay_archive(args.run_dir, args.candidate_ids, args.clip_model_path, args.offline))
    else:
        print(export_gallery(args.run_dir)['counts'])


if __name__ == '__main__':
    main()
