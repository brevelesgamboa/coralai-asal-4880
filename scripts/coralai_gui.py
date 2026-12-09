"""Single repository-root launcher for the Coral Dev desktop workbench."""
from pathlib import Path
import runpy
import sys


def main():
    coral = Path(__file__).resolve().parents[1] / "external/coralai"
    sys.path[:0] = [str(coral / "experiments/coral_dev"), str(coral)]
    entry = coral / "experiments/coral_dev/run.py"
    sys.argv = [str(entry), "--workbench", *sys.argv[1:]]
    runpy.run_path(str(entry), run_name="__main__")


if __name__ == "__main__":
    main()
