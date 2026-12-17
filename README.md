# Coralai + ASAL

> **BEFORE FINAL SUBMISSION: ADD THE OFFICIAL COURSE DESIGNATION, CAL POLY, FULL TEAM ROSTER, AND INSTRUCTOR.**

> **BEFORE FINAL SUBMISSION: ADD THE FINAL REPORT LINK AND VERIFY THAT ITS CLAIMS, FIGURES, AND REPRODUCTION INSTRUCTIONS MATCH THIS REPOSITORY.**

## Purpose and capabilities

This student project studies how food placement, movement and mutation affect evolving cellular ecosystems, and how well ASAL image scores describe their outcomes. Our contributions include original-Coralai search adapters, controlled experiment protocols, saved-state validation and measurements, and a desktop workbench for simulation, food design, search, comparison and export.

The primary simulator is [original Torch/Taichi Coralai](external/coralai/README.md), with NEAT controllers. The [separate JAX prototype](substrates/coralai_new.py) powers its own galleries and searches; simulator equivalence is not established. ASAL supplies the foundation-model scoring and search methods.

Watch the [30-second saved-world demonstration](results/optional/workbench_demo/workbench_demo.mp4) or its [comparison PNG](results/optional/workbench_demo/workbench_demo.png). This presentation uses existing original-Coralai states, with GUI controls omitted. [Provenance and playback details](docs/food_movement_batch.md#workbench-demonstration) distinguish it from a live screen recording or controlled study result.

## Installation

Start with an installed **CPython 3.11**, including pip, venv and **Tcl/Tk**. Linux may package Tk separately. From the repository root, use a fresh `.venv-novelty` destination:

```sh
python3.11 -m tkinter
python3.11 -m venv .venv-novelty
.venv-novelty/bin/python -m pip install torch==2.7.1+cpu --index-url https://download.pytorch.org/whl/cpu
.venv-novelty/bin/python -m pip install --only-binary=:all: -r configs/asal_novelty_pilot/requirements.lock.txt
.venv-novelty/bin/python -m pip install --no-deps ./external/coralai ./external/coralai/coralai/dependencies/PyTorch-NEAT
.venv-novelty/bin/python -m pip check
.venv-novelty/bin/python -m scripts.coralai_gui
```

Close the Tk test window before continuing. The [CPU lock](configs/asal_novelty_pilot/requirements.lock.txt), plus the explicit CPU Torch pin, is the recommended complete installation. Local packages use `--no-deps` to preserve that stack. Root [requirements.txt](requirements.txt) preserves the broader upstream ASAL/notebook environment. [Setup details](docs/food_movement_batch.md#development-entry-points-and-environments) explain the smaller simulation subset and historical environments.

On **Windows 11**, install x64 CPython 3.11 with Tcl/Tk. In PowerShell at the repository root, run `py -3.11 -m scripts.setup_windows`, then `.\launch_coralai.cmd`. This creates the same `.venv-novelty` name. See [Windows setup and acceptance](docs/food_movement_batch.md#windows-cpu-setup-and-acceptance).

Browsing saved results, food design, original simulations and saved-image comparison/export need **no model weights**. For model-backed search, explicitly prepare pinned CLIP assets:

```sh
.venv-novelty/bin/python -m scripts.setup_windows --download-only
```

This download-only path also works on Linux. It prepares six assets for `openai/clip-vit-base-patch32` at revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` in `.cache/atlas-hf/hub`, verifies the weight hash and starts no search. GUI search discovers this cache and loads offline. Windows uses `.venv-novelty\Scripts\python.exe`. Missing assets require network access; historical CLIP/SigLIP rescoring has separate requirements.

Pillow handles PNG/GIF previews and image exports. Video exporters require FFmpeg; dense-reversal rendering and optional full video validation also need `ffprobe` on PATH.

## Quick start and main workflows

1. In **Simulation**, choose **Examples** and an environment. Set seed, duration, food movement and mutation, then **Start simulation**. Pause, Resume and Stop control the worker. Edits apply to a new run. See [simulation and search controls](docs/food_movement_batch.md#original-coralai-gui).
2. In **Food designer**, edit a mask and reserves, save a design, or export/import a portable environment bundle. Prepare it for Run or Search through the editor. See [food creation and sharing](docs/food_movement_batch.md#food-designer).
3. **World galleries** browses saved original and JAX collections. **All results** expands saved files and previews images, JSON and tables. Open it directly with `.venv-novelty/bin/python -m scripts.coralai_gui --tab results`.
4. In **Create / search**, choose a mode, edit its fields and **Preview workload** before **Start search**. Original supervised, temporal-novelty and configuration-atlas modes remain distinct from JAX search.
5. In **Compare**, select two or three saved executions and actual capture updates. Export images or a comparison bundle; use **Exports**, **Preview**, **Show in folder** and **Copy path**. See [comparison/export](docs/food_movement_batch.md#comparison-and-discoverable-exports) and [world inspection](docs/food_movement_batch.md#world-inspector-and-navigation).

Useful commands that start no simulation or model inference. The two verifiers cover earlier trail/pilot and Week 13 movement/reversal evidence, not every indexed study:

```sh
.venv-novelty/bin/python main_opt.py --help
.venv-novelty/bin/python scripts/verify_food_results.py
.venv-novelty/bin/python scripts/verify_trail_results.py
.venv-novelty/bin/python scripts/analyze_novelty_sampling.py \
  --results-dir results/week12/issue37_novelty_multiseed \
  --output-dir .cache/reproduction/temporal_sampling
```

Use a fresh analysis destination each time. New jobs use ignored `.cache/coralai_gui/` directories; visual exports default to `data/exports/coralai/` or a chosen destination. Clones record actual Git identity. Git-free archives record an explicit unversioned state and null commit, retain content fingerprints and reject ancestor-checkout identity. Historical replay still requires matching sources, runtime and artifacts.

## Recorded results and reproduction

Use the [experiment guide and detailed index](docs/food_movement_batch.md#experiment-index). **A**: view committed evidence. **B**: recalculate from compact committed tables/embeddings. **C**: regenerate simulations, infer scores or recompute from raw states/controllers. [Reproduction inputs](docs/food_movement_batch.md#reproduction-inputs) separate fresh-checkout routes from historical requirements.

| Result family | A: saved evidence | Reanalysis and qualifications |
| --- | --- | --- |
| Food movement and rendering | [Exploration/confirmation](results/week14/food_movement_followup/report/exploratory_vs_confirmation.png), [rendering effects](results/week14/rendering_sensitivity/sensitivity.png) | Occupancy gains partly repeated; image scores and entropy were mixed. Inspect saved tables; full report pipelines require historical trees/raw runs (**C**). [Instructions](docs/food_movement_batch.md#reproduce-analysis-from-saved-evidence). |
| Geometry, moving rings and spirals | [Geometry CSV](results/week14/food_geometry_pilot_20261202/metrics_table.csv), [ring trajectories](results/week14/ring_motion_pilot_20261202/analysis/ring_motion_trajectories.png), [spiral gallery](results/week14/spiral_food_pilot_20261202/analysis/endpoint_gallery.png) | Seed-dependent patterns, with no consistent geometry winner or locomotion claim. Full analysis/rendering needs raw captures (**C**). [Geometry](docs/food_movement_batch.md#static-food-geometry-pilot), [ring](docs/food_movement_batch.md#ring-motion-pilot), [spiral](docs/food_movement_batch.md#static-spiral-food-pilot). |
| Mutation controls | [Summary](results/week14/mutation_control_study_20261202/mutation_control_summary.png), [per-seed CSV](results/week14/mutation_control_study_20261202/per_seed_condition_metrics.csv) | Effects depend on resource regime. Compact CSV plotting is **B**; checkpoint/controller validation is **C**. [Methods and reproduction](docs/food_movement_batch.md#mutation-control-study). |
| Temporal-search validation | [Same-execution comparison](results/week14/issue47_same_world/comparison.png), [event follow-up](results/week14/issue47_event_recording/analysis/paired_metrics.png) | The earlier selected world improved on one of three held-out seeds. Sampling analysis above uses committed embeddings (**B**); state/event checks need historical inputs (**C**). [Validation](docs/food_movement_batch.md#current-47-interpretation-and-validation). |
| Shared three-mode study | [Confirmation](results/week14/shared_three_mode_study_20261205/confirmation.json), [gallery](results/week14/shared_three_mode_study_20261205/export/confirmation_gallery.png) | Supervised retained handmade, with worse text loss than baseline on all three confirmation seeds; novelty outcomes were mixed. Collection needs recorded source/runtime and CLIP (**C**). [Study](docs/food_movement_batch.md#frozen-replicated-study). |
| Shared-study secondary measurements | [Diversity/persistence](results/week14/shared_three_mode_secondary_20261206/controller_persistence.png), [paired seeds](results/week14/shared_three_mode_secondary_20261206/paired_seeds.csv) | More diversity did not imply more sampled retention. Full recalculation needs raw states and controller mappings (**C**). [Definitions/inputs](docs/food_movement_batch.md#saved-study-secondary-measurements). |
| Separate JAX gallery | [16-world gallery](results/optional/atlas_validation/seed0_eval42_20261127/gallery_001.png), [mapping](results/optional/atlas_validation/seed0_eval42_20261127/gallery.json) | Saved-image export from a fresh archive copy needs no inference (**B**). Re-execution is a new JAX simulation (**C**). [Export instructions](docs/food_movement_batch.md#experiment-index). |
| Later workbench demo | [MP4](results/optional/workbench_demo/workbench_demo.mp4), [PNG](results/optional/workbench_demo/workbench_demo.png) | Playback is **A**; re-rendering needs the two local executions (**C**). This development pair does not extend the frozen study. [Captions and sources](docs/food_movement_batch.md#workbench-demonstration). |

Recent raw recordings and most worker logs are ignored. Some legacy runs/checkpoints are already tracked under `external/coralai/runs/` and are preserved. Exact historical reproduction can require recorded source snapshots/patches, raw state/resource captures, controller registries and model assets. These inputs are not interchangeable with newer executions. The [optional feeding-cycle study](optional/feeding_cycles/README.md) has separate scope.

## Credits

**Aidan Arnaud Barbieux** created Coralai: [upstream code](https://github.com/aidanbx/coralai), [implementation overview](external/coralai/README.md), [EINCASM predecessor paper](https://direct.mit.edu/isal/proceedings/isal/35/82/116945). ASAL is by **Akarsh Kumar, Chris Lu, Louis Kirsch, Yujin Tang, Kenneth O. Stanley, Phillip Isola and David Ha**: [paper](https://arxiv.org/abs/2412.17799), [upstream code](https://github.com/SakanaAI/asal), [preserved attribution/tutorial](docs/ASAL_UPSTREAM_README.md).

Major tools include PyTorch, Taichi, NEAT-Python, [vendored PyTorch-NEAT](external/coralai/coralai/dependencies/PyTorch-NEAT/README.md), JAX, Flax, evosax, Transformers/CLIP, NumPy, Pillow, Matplotlib and Tk. See also the [NEAT paper](http://nn.cs.utexas.edu/downloads/papers/stanley.ec02.pdf). Upstream ASAL figures retain their authors' credit in the preserved overview. The linked workbench demo uses project Coralai states and contains no borrowed ASAL footage. Existing [license](LICENSE) and vendored notices remain in place.

## Platform status and limitations

Linux x86_64 CPU installation and Tk workflows passed checks with CPython 3.11.18, Torch 2.7.1+cpu, Taichi 1.7.4 and JAX 0.4.38, including one bounded original run and search. Desktop interaction checks used programmatic events, not physical keyboard acceptance. **Windows 11 is prepared but not natively accepted**; macOS and project GPU execution are unverified.

CPU atomic scheduling can change trajectories. Trail checkpoint continuation is rejected because historical checkpoints omit food reserves. Legacy image-only galleries lack replay provenance. Image scores, visible filaments, diversity and sampled persistence do not establish behavioral diversity, ancestry, adaptation or increasing complexity. Full packaged-archive acceptance and unfinished-report review remain outstanding.
