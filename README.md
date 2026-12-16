# Coralai + ASAL

> **BEFORE FINAL SUBMISSION: ADD THE OFFICIAL COURSE DESIGNATION, CAL POLY, FULL TEAM ROSTER, AND INSTRUCTOR.**

> **BEFORE FINAL SUBMISSION: ADD THE FINAL REPORT LINK AND VERIFY THAT ITS CLAIMS, FIGURES, AND REPRODUCTION INSTRUCTIONS MATCH THIS REPOSITORY.**

CSC 4880 work on Coralai ecosystems and ASAL image scoring. Completed supporting studies cover food-movement exploration/confirmation, saved-state rendering sensitivity, #47 same-execution temporal and cell-event diagnostics, visual review clips, dense seed-42 reversal, static geometry / ring-motion / static spiral pilots, and a 2×2 mutation-control study. Development is paused here for presentation preparation; open proposal gaps (held-out/confirmation seeds on exploratory spatial pilots, ASAL temporal generalization/renderer sensitivity, equal-budget causal controls, and NEAT CPU vs. JAX simulator equivalence) are documented in the guide.

- Start with the [combined analysis, essential figures, videos, and reproduction guide](docs/food_movement_batch.md).
- Use the [development entry points and environments](docs/food_movement_batch.md#development-entry-points-and-environments), [remaining proposal gaps](docs/food_movement_batch.md#remaining-proposal-gaps), and [experiment index](docs/food_movement_batch.md#experiment-index) to find active workflows and evidence.
- [Archived experimental evidence](docs/food_movement_batch.md#archived-evidence-and-protocol) retains original reports, CSV/JSON, configurations and fingerprints.

Use Python 3.11 and the existing `.venv` for CPU simulation (`external/coralai/experiments/coral_dev/headless_coral.py`) and saved-data analysis. ASAL search, `#47` temporal/visual-review scripts, and CLIP scoring require `.venv-novelty`, including JAX and evosax; `.venv` alone is not the search environment. Historical CLIP/SigLIP studies use their recorded pinned environments and cached weights; see the guide. Raw checkpoints, `.cache/` simulation archives, and `*.log` console files stay local and ignored (not pushed to GitHub); committed compact exports in `results/` reproduce reported summary CSV metrics and provenance without local raw files. Never overwrite historical evidence when reproducing results.

Windows preparation implemented; native testing pending. On Windows 11 with x64 CPython 3.11 and Tcl/Tk installed, open PowerShell in this repository and run `py -3.11 -m scripts.setup_windows`, then `.\launch_coralai.cmd`. The launcher also supports double-click and another current directory. Setup creates a fresh CPU environment and leaves model downloads optional. See [Windows CPU setup and acceptance](docs/food_movement_batch.md#windows-cpu-setup-and-acceptance) for overrides, relocated data and the native checklist.

The current historical scoring view is energy/infrastructure/**rotation** (`energy_infrastructure_rotation_max_v1`). Genome-colored headless screenshots (`energy_infrastructure_genome_minmax_v1`) and occupancy views are separate representations. “Branching colonies” is a morphology target; occupancy, cell churn, and genome/controller Shannon entropy are separate ecosystem measurements.

Upstream: [ASAL](https://github.com/SakanaAI/asal), [Coralai](https://github.com/aidanbx/coralai), and the preserved [ASAL attribution/setup](docs/ASAL_UPSTREAM_README.md). Repository instructions and required records are in [AGENTS.md](external/coralai/AGENTS.md) and [logs](external/coralai/logs/). The [optional feeding-cycle study](optional/feeding_cycles/README.md) has its own scope.
