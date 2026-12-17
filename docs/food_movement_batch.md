# Food movement, confirmation and rendering

Run commands from the repository root. Preserve historical evidence and use a **fresh output directory** for each reproduction. Simulation and model-scoring commands are identified separately from saved-data analysis.

## Development entry points and environments

The primary simulator is the NEAT Coralai headless runner at [headless_coral.py](../external/coralai/experiments/coral_dev/headless_coral.py). The batch runner supplies its import paths and serial CPU settings. ASAL optimization uses JAX infrastructure, but its `main_opt.py --substrate coralai` adapter still launches this NEAT simulator. The atlas's `main_illuminate.py --substrate coralai` instead uses the separate [JAX implementation](../substrates/coralai_new.py); equivalence between these simulators is not established.

| Work | Active entry point | Environment and requirements |
| --- | --- | --- |
| Interactive original Coralai and recorded results | [coralai_gui.py](../scripts/coralai_gui.py) launches the existing [run.py](../external/coralai/experiments/coral_dev/run.py) native workbench | Python 3.11 with standard-library Tk and X11/XWayland on Linux; no model loading for browsing |
| CPU simulations and batch resume | [run_food_movement_batch.py](../scripts/run_food_movement_batch.py); older controlled speed/reversal wrappers remain supported | Python 3.11, `.venv-novelty`, [CPU pins](../configs/food_movement_requirements.txt): Torch 2.7.1 CPU, Taichi 1.7.4, NumPy 2.2.1, Pillow 11.0.0, neat-python 0.92, Matplotlib 3.10.0 |
| Supervised / temporal ASAL search | [main_opt.py](../main_opt.py) dispatches to [coralai_search.py](../scripts/coralai_search.py), [coralai_temporal.py](../scripts/coralai_temporal.py), or [coralai_temporal_multiseed.py](../scripts/coralai_temporal_multiseed.py) | `.venv-novelty`, [locked dependencies](../configs/asal_novelty_pilot/requirements.lock.txt), JAX/JAXlib 0.4.38, evosax 0.1.6, pinned cached CLIP. Select `--coralai_objective supervised`, `temporal_novelty`, or `temporal_novelty_multiseed`. |
| Historical food-study image scoring | [score_food_movement_followup_vision.py](../scripts/score_food_movement_followup_vision.py); [score_rendering_sensitivity.py](../scripts/score_rendering_sensitivity.py) for renderer controls | Separate recorded CLIP/SigLIP interpreters and weight caches, described below; use their explicit overrides on another machine |
| Saved ecosystem analysis | [analyze_food_movement_batch.py](../scripts/analyze_food_movement_batch.py), [analyze_food_movement_followup.py](../scripts/analyze_food_movement_followup.py), [analyze_rendering_sensitivity.py](../scripts/analyze_rendering_sensitivity.py) | `.venv-novelty`; NumPy, Torch where needed for PT captures, Pillow, Matplotlib. No model inference. |
| #47 diagnostics | [analyze_novelty_sampling.py](../scripts/analyze_novelty_sampling.py), [measure_behavior_change.py](../scripts/measure_behavior_change.py) | `.venv-novelty`; NumPy for calculations, Matplotlib for figures, Torch only for legacy PT captures. These do not change the search objective. |
| Same-execution temporal validation | [compare_temporal_direct.py](../scripts/compare_temporal_direct.py); [analyze_temporal_event_recording.py](../scripts/analyze_temporal_event_recording.py) for the bounded event follow-up | `.venv-novelty`; reuses the canonical renderer through the existing substrate package, which imports evosax. `--score-controls` uses pinned cached CLIP offline. Both analysis CLIs read saved data; neither launches simulation or search. |
| Separate JAX atlas and replay/export | [main_illuminate.py](../main_illuminate.py), [illumination_results/res.py](../illumination_results/res.py) | `.venv-novelty`; saved model identity/cache for replay, no model inference for gallery export |
| Original Coralai environment-configuration illumination | [coralai_illuminate.py](../scripts/coralai_illuminate.py) | `.venv-novelty`; serial original Torch/Taichi subprocesses and cached pinned CLIP; command below |

Reuse existing environments; no dependency upgrade is required for these entry points. A simulation-only environment can run #47 diagnostics while lacking evosax for search. Check the intended interpreter first:

```bash
.venv-novelty/bin/python -c 'import numpy, torch, taichi, matplotlib'
.venv-novelty/bin/python main_opt.py --help
```

For a fresh complete CPU workbench/search environment, use CPython 3.11 with Tcl/Tk and a fresh destination. The following dependency sequence passed installation and `pip check` on Linux x86_64 with CPython 3.11.18, Torch 2.7.1+cpu, Taichi 1.7.4 and CPU JAX 0.4.38. Verification used a separate ignored environment under `.cache/submission_check/pass4/`; existing environments were preserved.

```bash
python3.11 -m venv .venv-novelty
.venv-novelty/bin/python -m pip install torch==2.7.1+cpu --index-url https://download.pytorch.org/whl/cpu
.venv-novelty/bin/python -m pip install --only-binary=:all: -r configs/asal_novelty_pilot/requirements.lock.txt
.venv-novelty/bin/python -m pip install --no-deps ./external/coralai ./external/coralai/coralai/dependencies/PyTorch-NEAT
.venv-novelty/bin/python -m pip check
.venv-novelty/bin/python -m scripts.coralai_gui --tab results
```

The lock is the complete CPU setup specification; [food_movement_requirements.txt](../configs/food_movement_requirements.txt) records the smaller simulation/analysis subset. The root `requirements.txt` describes the broader upstream ASAL environment. [setup_novelty_env.sh](../scripts/setup_novelty_env.sh) is the existing Linux x86_64 convenience setup, including a standalone Python runtime and pinned CLIP download. It is unnecessary when the environment is already prepared.

Browsing saved images/tables, food editing and bundle transport, comparison/export, and original simulation do not load model weights. CSV tables use the Python standard library. Model-backed search needs the six CLIP assets listed in [setup_windows.py](../scripts/setup_windows.py), at revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`; the Flax weight SHA-256 is `2a2994d89bebd77abba5a554789dd9152a7e25467b79d88f6bd237d2dec5051c`. Existing weights passed verification, with no model download. Set `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 JAX_PLATFORMS=cpu` for cached CPU search; GUI jobs set these automatically. PNG/GIF previews and exports use Pillow. MP4 creation/decoding needs FFmpeg; dense-reversal rendering and `verify_food_results.py --decode` also require `ffprobe` on PATH. Both system commands and the installed `imageio-ffmpeg` executable were available on the tested Linux host.

Source copies without `.git` can start new original Run/Search jobs and write provenance. They record `git.kind: unversioned`, null commit fields and an explicit reason, retain source/configuration/physics/model/execution identities, and do not create a Git patch. They never borrow a surrounding checkout's revision. Git checkouts record the actual HEAD and tracked diff identity. Historical replay still requires matching recorded fingerprints; removing Git metadata does not bypass compatibility checks. A disposable source copy passed one 48x48, seed-303, 40-update interactive run and one temporal search with two fresh references plus four proposals, all at 200 updates. Other search dispatch paths used fixtures. Full packaged-archive acceptance remains pending.

Saved-data analyzers share [analysis_stats.py](../scripts/analysis_stats.py) for ranks and correlations and [food_movement_records.py](../scripts/food_movement_records.py) for capture schedules and run identity. The single-model `score_food_movement_batch_vision.py` remains a compatibility wrapper; use the pinned follow-up scoring workflow for the reported CLIP/SigLIP comparison. Archived source copies and compatibility CLIs remain available for historical workflows.

### Windows CPU setup and acceptance

**Windows preparation implemented; native testing pending.** Use Windows 11 x64 CPython 3.11 from the official installer, including Tcl/Tk, pip and the Python launcher. From PowerShell:

```powershell
Set-Location 'C:\path with spaces\coralai-asal-4880'
py -3.11 -m scripts.setup_windows
.\launch_coralai.cmd
```

Setup refuses an existing `.venv-novelty`. `--venv 'C:\fresh environment'` chooses another fresh directory; then set `$env:CORALAI_PYTHON = 'C:\fresh environment\Scripts\python.exe'` before launching. Workers normally use the running interpreter; this explicit override propagates to new jobs. Double-click `launch_coralai.cmd`, or invoke its full quoted path from another directory with PowerShell's `&` operator. The launcher changes to the repository, enables UTF-8 locally, and retains failure messages. No global configuration changes are required.

Setup explicitly installs `torch==2.7.1+cpu`, the unchanged `configs/asal_novelty_pilot/requirements.lock.txt`, then vendored Coralai and PyTorch-NEAT with `--no-deps`. Coralai declares legacy `dask` and `noise` extras unused by these active paths; setup does not resolve them or change the scientific pins. A missing pinned Windows wheel fails visibly and retains the incomplete environment for inspection. Windows package installation has not been tested here.

Browsing, designing, saved-image export and simulation need no CLIP download. Only when model-backed search is wanted, explicitly run:

```powershell
.\.venv-novelty\Scripts\python.exe -m scripts.setup_windows --download-only
```

This downloads only the six required CLIP assets at revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` into `.cache/atlas-hf/hub`, verifies the recorded weight hash, and starts no job. First-time setup also accepts `--download-clip`. Search workers retain offline loading and CPU defaults.

Copied raw recordings can be supplied with `.\launch_coralai.cmd --data-root 'D:\Coral data'`; that root must mirror repository-relative locations such as `.cache/shared_three_mode_study_20261205/`. Existing absolute references are rebased only at known repository anchors. Recorded metadata and accessed captures remain hash checked. Compact recorded previews and measurements remain available without raw data. New relative manifest keys use `/`. Scoped LF attributes protect active source fingerprints; historical bytes and strict source checks stay intact. Generated temporal-search reproduction uses `python reproduce.py --repo REPOSITORY --output FRESH_DIRECTORY` with `reproduction.json`, after restoring its recorded source/runtime. This creates a new execution and promises no identical trajectory. Missing peak-memory telemetry is recorded as null.

Native Windows acceptance remains open:

1. Run setup in a checkout containing spaces and Unicode. Confirm CPU Torch, Tk imports, refusal to overwrite, and useful dependency failures. Model download remains optional.
2. Run `.\.venv-novelty\Scripts\python.exe -m unittest tests.test_coralai_portability tests.test_process_liveness -v`. The Windows test must actually clean its disposable Job Object descendants. The Linux session test and unavailable local raw fixture can skip.
3. Launch from another directory and by double-click. Physically type into seed/target fields; test focus, editing, clipboard, mode drafts, fonts, DPI scaling and scrolling.
4. Browse saved galleries with raw data absent, then with an explicitly copied data root. Import/export an environment, compare saved captures, preview a saved export, Copy path and select it in real Explorer. Test spaces, Unicode, fallback errors and recent exports.
5. Separately authorize a tiny CPU development run to accept Taichi compilation, Start/Pause/Resume/Stop, close/cancel descendant cleanup and interrupted status. No study, search, inference or GPU run is part of this preparation.

Recorded Linux preparation checks passed 192 checks with nine platform/display skips, followed by 29 launch/failure checks with one native Windows skip. They used fixtures, saved data, mocked Windows APIs, and disposable sleeping process trees. These checks do not establish native Windows installation or desktop acceptance.

### Corrected direction contract

`CoralDevExperiment.run_physics` now passes the eight perimeter offsets to exploration. Previously it passed the full nine-entry neighborhood, so forward at heading 0 selected the center and left could write heading 8. Headings 0..7 index `(1,0), (1,1), (0,1), (-1,1), (-1,0), (-1,-1), (0,-1), (1,-1)` in array `(x,y)` coordinates; forward/left/right select `h`, `(h-1)%8`, `(h+1)%8`, with grid wrapping. The center remains in the energy-flow neighborhood. Controller dimensions remain 24 inputs and 10 outputs. Independent live-caller fixtures are in [test_coralai_directions.py](../tests/test_coralai_directions.py).

New `headless_coral.py`, `run.py` and compatibility `headless_coral_dev` run metadata records `physics_contract=coral_dev_perimeter8_v1` and `simulator_provenance` source/runtime fingerprints, including working-file changes. Live checkpoint resume requires matching contract and fingerprints. Historical continuation requires its recorded source/runtime, or its frozen experiment snapshot with the recorded framework; the snapshot loader retains the old caller. Trail checkpoint continuation remains unsupported in the headless runner. A fresh execution of an old configuration uses corrected physics and is a new experiment.

The historical food-movement and #47 studies predate this correction and retain their recorded source versions, hashes and manifests. The shared three-mode study below records the corrected physics separately. Historical results do not validate corrected movement.

### Original Coralai GUI

Use the existing environment and one launcher from the repository root:

```bash
.venv-novelty/bin/python -m scripts.coralai_gui
```

Windows workers use owned kill-on-close Job Objects; Linux workers use isolated sessions with process-group cleanup. Shutdown is bounded, and incomplete jobs retain their status and logs.

`run.py --workbench` opens native Tk controls around the original-Coralai worker and JAX/original atlas runners. The Text size selector applies shared scalable fonts and saves its preference under ignored GUI storage; `--ui-scale` overrides it. Window dimensions follow Tk DPI, with an optional `--dpi-scale` override. Theme changes preserve drafts and focus, and focused fields scroll into view.

In Simulation, choose **Examples**, **My environments**, or **Current design**, then select a named environment to preview it directly. Adjust Simulation settings and choose **Start simulation**. My environments reads names from the existing library. Handmade has a **Selected by text-guided search** badge; its duplicate configuration is hidden while recorded runs remain distinct. Save / Discard / Cancel protects changed settings and environment drafts, including uncommitted text. Native entries retain caret, selection, clipboard, deletion, cursor keys, spaces and composed input. Enter commits, Escape cancels and Tab moves focus. Changes apply at a new-run boundary. Pause, Resume and Stop follow worker state; Clear view only clears the image. Recent simulations opens saved views that remain stable during worker polling and export with their own identity.

**World galleries** groups the completed shared study (Week 14, collection label 2026-12-05), dated workbench jobs and developer integration checks. Examples separately groups the food layouts (Week 14, 2026-12-02). Repeated gallery jobs share a settings group while every job remains selectable. Saved JAX galleries remain undated with unrecorded weeks; their Git check-in date is not an execution date. Gallery 5 contains the teammate's 128 saved worlds from `illumination_results/test5`. Select it under **Saved JAX world galleries | Undated** to browse or export existing images. These files lack simulation/replay provenance, so settings loading and re-execution remain unavailable. The JAX validation collection carries its recorded 2026-11-27 label and unrecorded week. Lists use names and settings; Details retains IDs, paths, hashes, physics, renderers and provenance. Controller-content colors uses stable content hues, infrastructure brightness and cell-energy glow. Binary occupancy scoring remains separately labelled. Saved-image export uses existing artifacts. JAX high-resolution re-runs create new simulations and can follow different trajectories.

Recorded results retain their original physics, renderer and source identity. **Run these settings** prepares a new original-Coralai simulation using current physics. JAX controllers remain separate. Details / Help explains resource guides, local controller IDs, numerical variability and supported measurement meanings. Study / measurements retains controller diversity, sampled content persistence and smoothed resource entropy with definitions and observation windows.

**All results** browses saved files under `results/`, `illumination_results/`, and `docs/`, grouped by week or collection. Expand folders to read text/JSON, preview CSV/TSV tables (up to 200 data rows), or view saved images and the first frame of GIFs. Filter the top-level list by item or group name; items also available in other tabs are labelled. Open selected in file explorer uses the system file association for a file or opens a folder. Binary data and videos have descriptive placeholders. Browsing starts no simulation, search, model inference, or download. Open this tab directly with `.venv-novelty/bin/python -m scripts.coralai_gui --tab results`.

In Create / search, choose a mode and edit its applicable fields, then Preview workload and explicitly Start search. Text-guided search alone shows the text target. Each mode preserves its draft, including incomplete edits; inactive fields do not block validation. Changes invalidate workload previews. The 128-world JAX gallery profile requires explicitly selecting JAX and retains the existing 1,728-evaluation, 864,000-update plan. Original text-guided search inherits simulation grid and duration; temporal novelty uses its 200-update sampling schedule, and original illumination requires 48x48 with 200 updates. Compatibility and movement bounds remain visible. Initialization is indeterminate until measured progress exists. Open world gallery or Run selected settings becomes available when compatible saved artifacts exist.

Recorded Fedora GUI checks include 150 fixture/saved-data checks and 11 native Tk checks; world-viewer checks covered 120 headless and seven native cases. Programmatic events do not establish physical mouse/keyboard acceptance. Pass 4 additionally verified host file-manager dispatch and Copy path on the real Linux desktop; compositor latency, physical input and native Windows acceptance remain unverified. The [GUI verification record](<../external/coralai/logs/2026-12-06 Sun/2026-12-06 Sun 18.12 native text and isolated AMD probes.md>) retains earlier input and performance observations. The supported project execution path uses CPU Torch, Taichi and JAX; available Vulkan initialization does not establish GPU interoperability.

Raw executions and worker logs use fresh ignored `.cache/coralai_gui/` directories with effective settings, seed, execution identity and source/physics provenance. Persistent visual exports use the destination described under [Comparison and discoverable exports](#comparison-and-discoverable-exports).

#### World inspector and navigation

Simulation and World galleries have a collapsible World inspector beside the image. Hover for coordinates and available cell values, click to pin, and use Clear selection to return to hover. Definitions / source retains renderer definitions, content signatures, units and provenance. Original state captures provide occupancy, controller ID, energy and infrastructure. Timestamp-matched food snapshots add remaining reserves; design previews show initial reserves only. Image-only results retain recorded dimensions/timing where known and show cell values as unavailable. Composite sheets have no single world grid.

Wheel zoom centers on the pointer, clamped at world edges. Middle or right drag pans. Fit world fills the available space; Actual size uses one source-image pixel per canvas pixel. Click the canvas to focus it before using plus/minus. Native text editing and form scrolling retain their own bindings. Selection follows actual nearest-neighbor cell samples in the binary scoring image, including grids larger than 224 cells.

The display-only renderer `colony_content_hsv_display_v2` hashes deployed controller contents with the existing secondary-measurement signature. Unchanged contents retain their hue across ID cleanup; identical contents share a hue. Infrastructure and energy still change brightness/glow. Old local-ID hues and frame-normalized RGB can change without controller-content changes. Missing content mappings produce gray occupied cells. New interactive executions include matching signatures and food snapshots; older recordings may lack them. Recorded images, scoring renderers, Compare's explicitly labelled local-ID HSV view, selections and historical hashes retain their definitions.

Export full world PNG retains the whole viewed image. Export viewport writes the visible crop with its actual source update, renderer, source identity and crop bounds; selection outlines are omitted. Both use Exports, including Preview, Show in folder, Copy path and Recent exports. The persistent default remains `data/exports/coralai/`. Viewing, inspection, zoom and export never rerun a simulation or model. Live image loading/summaries are capped at four refreshes per second, rendering uses the artifact worker, and pointer lookups reuse the displayed snapshot.

#### Comparison and discoverable exports

Open Compare, load saved simulations, Ctrl-click two or three rows, then compare the selection. Filter by name or seed. References, original ASAL selections, gallery entries and terminal workbench runs preserve actual execution identities. Common-update controls synchronize exact saved captures. Without a common update, synchronized viewing is disabled and each column shows its actual saved update. Measurement definitions and comparison details retains compatibility, units, windows and source identities.

HSV, min/max and binary occupancy views reuse existing renderers. Display images remain separate from scoring inputs; local-ID colors do not identify common controller contents across runs. Details identify source/physics/runtime, grid, duration, seed, initial controllers, reserve budgets and observation-window differences or unknowns. These are descriptive single-execution views, with no new controlled or paired claim. Shared seeds do not promise identical trajectories. Existing occupancy, content diversity, sampled retention and smoothed resource entropy retain their definitions, units and windows. Entropy uses the frozen all-grid zero-atom/positive-bin settings, width 0.1. Unsupported mappings remain unavailable. Frozen confirmation summaries stay separate, preserving the two-executions-within-seed means and individual seed rows.

Export comparison bundle writes PNG, underlying JSON and an input/source/definition manifest. All visual exports now ask for a native file or folder destination and remember the last folder. The persistent ignored default is `data/exports/coralai/`. Fresh multi-file folders preserve existing outputs. After verified completion, the shared Exports panel shows the operation and selectable absolute path. Preview opens the existing main image with Fit/zoom, without simulation, CLIP or atlas regeneration. Show in folder selects the file on supported Fedora file managers, otherwise opens its parent; Copy path remains available on failure. The header Exports button reopens the panel and 12 Recent exports. Multi-file outputs preview their contact sheet once. Native gallery and high-resolution jobs retain progress, errors and partial-output paths; high-resolution re-runs remain labelled as new simulations. Display tiles enlarge saved pixels without changing individual or scoring images.

Saved-data comparison, export, preview and clipboard checks are recorded in the [comparison/export record](<../external/coralai/logs/2026-12-06 Sun/2026-12-06 Sun 19.08 comparison workspace and discoverable exports.md>).

#### Food designer

Open Food designer for the Current design, or select an environment in Simulation and choose Edit environment. Use New blank grid to resize explicitly. Brush, Eraser and Rectangle edit the mask. Ring, Two patches and Spiral show applicable fields with exact native keyboard entry and synchronized sliders. The area slider uses individually backend-validated choices with possible gaps; radius and turns intervals are preliminary guides at the current width. Exact entries outside those guides still receive native validation. Checks are debounced for 250 ms, cached and coalesced in the existing worker; stale results are discarded. Apply shape is disabled until the request is valid. Fit area to shape explicitly selects a checked area while preserving radii and turns. Other shapes may have untested feasible sizes, so a sampled maximum is not generally a capacity guarantee.

For the reported 48x48 spiral with outer radius 14, inner radius 4 and 1.5 turns, pitch is 6.66667 cells and thickness must stay below 5.33333 cells. The spacing ceiling is 480 cells; counts 466..480 fail background topology, making 465 the maximum valid area. A 2,000-cell request has implied thickness 30.4631 cells. Fit selects 465, while a previously applied 200-cell preview stays unchanged until Apply shape. The Applied preview label and expandable Shape constraint details separate requested and applied settings. Applied parameters and mask identity travel in design provenance through save, reopen, execution snapshots and portable export. Incomplete or rejected requests preserve the design. Clear and Undo retain at most 20 mask edits; preview zoom preserves grid coordinates. Larger-grid checks can take longer and remain background work.

Supported grids are square, 32 through 512 cells per side. The original runner cannot accept rectangular designs or resize a recorded mask. Accounting shows covered cells, actual float32 reserve range and compiled initial reserve total. Uniform reserve on food explicitly replaces gradients. The optional initial budget lock accepts whole units from 0 through 2^40 and distributes adjacent float32 values with an exact compiled sum. A positive budget on an empty mask is rejected. This is an initial reserve budget, not total energy delivered. Existing float32 depletion, substrate saturation and release schedules remain in effect; no replenishment is added. Movement rolls remaining reserves along y with wrapping; reversal applies strictly after its enabling update.

**Save environment** creates a fresh item in ignored `data/user_designs/original_coralai/`; unchanged saves reuse that item. Reopen it by name under My environments, or use Open file. Editing creates a copy. Format `original_coralai_food`, version 1, backend `original_coralai`, contract `trail_finite_mask_float32_xy_v1` stays unchanged: versioned JSON, binary grayscale `mask.png`, lossless float32 `reserves.npy` in `[x,y]` order and verified file/content hashes. Missing assets, invalid values, unsupported versions and inconsistent masks are rejected.

**Use in Run** prepares Current design without creating a library version. Unsaved inputs are staged under ignored GUI storage. Review seed, updates and mutation, then Start simulation. Start freezes the current design independently into the job and backend artifacts; explicit simulation-form movement edits override the design settings. Active runs retain their effective inputs. Original-Coralai designs use CPU and retain physics/source/content identities. Historical evidence keeps its recorded behavior.

Portable sharing uses `original_coralai_environment_bundle`, version 1, as a ZIP envelope around the same food specification. Export environment bundle writes `environment.coralai-env.zip` plus a preview in a fresh folder under the chosen destination, default `data/exports/coralai/`. The ZIP contains `environment.json`, lossless `mask.png` and `reserves.npy`, a configuration with a relative specification reference, `preview.png`, and `bundle.json` with file/content hashes, source provenance, CPU compatibility and physics contract `coral_dev_perimeter8_v1`. It contains inputs only. Import validates paths, sizes, versions, dimensions and hashes before creating a fresh UUID library item. Optional recorded results are unnecessary. Exports provides Preview, Show in folder, Copy path and Recent exports; preview loads saved pixels only.

Workflow: create or edit food, inspect the initial reserve budget, then Save environment. Export its bundle through Exports. On another checkout, Import environment bundle or reopen My environments by name. Use in Run prepares Simulation; Use in Search prepares the original search controls without launching a job. Text-guided search varies the declared radiation/decay parameters. Temporal novelty and illumination vary declared movement parameters, with the mask and initial reserves fixed. Existing backend validators reject incompatible schedules, grids or movement settings. Jobs and selected results own frozen environment inputs. In Compare, select saved simulations, inspect compatibility and recorded captures, then export.

Designer checks cover compiler/backend agreement, budgets, bundle validation, coordinate transforms, undo and dispatch. The [designer implementation record](<../external/coralai/logs/2026-12-06 Sun/2026-12-06 Sun 18.47 food designer implementation.md>) retains fixture/native-Tk checks and the single 48x48, seed-303, 40-update development execution, including reserve accounting. Portable-input fixtures and programmatic Tk controls do not consume study executions.

#### Workbench demonstration

The tracked [MP4 demonstration](../results/optional/workbench_demo/workbench_demo.mp4) and [representative PNG](../results/optional/workbench_demo/workbench_demo.png) are finished project presentation exports from saved original-Coralai worlds, not a live GUI recording. GUI controls are omitted. Both preserve the local presentation originals byte for byte; no ASAL footage is included.

| File | Playback / size | SHA-256 |
| --- | --- | --- |
| `workbench_demo.mp4` | 30 seconds, 1600x900, H.264/yuv420p, 15 fps, 450 frames; 5,364,134 bytes | `53b8e0945a2f4a936b0eb9c9c6d4f84597758c91e6c90b7e1f5eaa2a03c2c61b` |
| `workbench_demo.png` | 1600x900 final comparison; 911,337 bytes | `3878e44ea28b4557488a13b4dfd26e3fc4082e3551e122de96b06be8eff0d507` |

Sources are workbench executions `20261207T220751_47b1991c1bd5467b8e085cce50257716` (stationary) and `20261207T221042_f20b8776433140d1aa0c428bacee8797` (moving +1 y cell/update, wrapping). Both used original Torch/Taichi Coralai on CPU, 512x512, seed 303, 2,000 updates and physics `coral_dev_perimeter8_v1`; their launch records identify source commit `1130c75f3f5d1ff67d98633b5a9549fcefa23b20`. Attribution is to this project's presentation work using Aidan Arnaud Barbieux's Coralai simulator. The ignored `.cache/coralai_gui/<execution_id>/run/` records remain external inputs for re-rendering. Their `meta.json` hashes are `aed2aac36fa21bf4c1f3816ae5b378c04f02af500ff348c92335c991ab3662d3` and `9086ba5c1b0e9961253f95fd5988691ecdcdafde4b5ef369ed400a8c539575e3`, respectively. Playback of the committed media needs none of those raw inputs.

Playback shows initial food placement (0-5 s), stationary saved updates 200 through 2,000 at one second per capture (5-15 s), energy (15-17 s), infrastructure (17-19 s), a saved-cell zoom (19-22 s), then moving-left/stationary-right at update 2,000 (22-30 s). No states are interpolated; playback time is unrelated to simulation wall time. Controller colors use `colony_content_hsv_display_v2` with timestamp-matched mappings. Empty pixels are black for presentation. Green marks initial food reserves. Heatmaps are presentation views of saved channels 0/1 with fixed ranges 0-30 energy and 0-40 infrastructure, not additional GUI features or scoring inputs. The imposed spiral food geometry, visible thin structures and this one development pair establish neither organism locomotion nor improved complexity nor a controlled treatment effect. The pair is separate from the frozen 48x48 shared study.

### Isolated AMD trial and generation identity

Two binary stacks were investigated in `.cache/amd_gpu_probe/` and the existing rootless Podman runtime, preserving `.venv` and `.venv-novelty`. [Official Torch 2.7.1 ROCm 6.3 binaries](https://pytorch.org/get-started/previous-versions/) with process-local `HSA_OVERRIDE_GFX_VERSION=10.3.0` detect a 12 GB AMD device and complete synchronized float32 matmul and conv2d/backward. Maximum CPU differences were 9.24e-7 for matmul, 1.91e-6 for convolution, 5.72e-6 for input gradients and 1.37e-4 for weight gradients (relative L2 at most 5.47e-7). However, ordinary GPU addition fails with `HIP error: invalid device function`. This is partial arithmetic feasibility, not a working project stack or speedup result. The trial helpers and runtimes are local-only and are not a fresh-checkout workflow. Recorded details remain in the GUI verification record linked above and ignored `.cache/amd_gpu_probe/` evidence.

No matching ROCm plugin for pinned JAX 0.4.38 was found in the checked AMD/PyPI releases. The [published JAX 0.7.1 / ROCm 7.1 alternative](https://rocm.docs.amd.com/projects/install-on-linux/en/docs-7.1.0/install/3rd-party/jax-install.html) imports the project's Flax 0.10.2, Transformers 4.47.1, evosax and substrate modules in isolation. Host plugin loading lacks `librocprofiler-register.so.0` and `libhipblas.so.3`. The same-version official container also lacked `libdw.so.1`; installing Ubuntu's `libdw1` only inside rootless probe containers resolved that dependency. Initialization then aborted with an HSA agent-node-0 “Memory in use” error, with and without the gfx override. Its cause remains unresolved; it is not evidence of an OOM or leak. No driver, host package, SELinux or global environment setting changed. The retained image is `rocm/jax@sha256:7e923ebfc117b2028c63991bfa1fbe274150ea94513c9530ece783f1a2f8a65e`.

The atlas and original ASAL adapters use **JAX/Flax CLIP**; historical SigLIP scoring uses a separate Torch path. No successful compiled JAX GPU operation or end-to-end candidate/CLIP benchmark was obtained. CPU remains the supported project execution path.

Sequential candidate dispatch preserves fixed evaluation keys, IDs, order and optimizer RNG use. Embeddings are computed from float renders before host uint8 preview conversion. New metadata names `sequential_single_candidate_float_scoring_host_uint8_preview_v1`. Population batching can change floating-point execution and subsequent retention; full numerical equivalence was not established. Replay eligibility checks world/model identities, while generation also depends on `main_illuminate.py`, selection code, arguments and runtime. Historical files remain unchanged. Kernel logs confirm a Python OOM victim with about 20 GB anonymous RSS at the earlier failed job's time, but saved status lacks its PID for definitive association. Different-grid peak-RAM probes do not establish a leak or a matched memory improvement. Details and machine-readable checks remain in ignored `.cache/amd_gpu_probe/`.

### Original Coralai illumination and shared scoring pixels

The direction correction is checkpointed in commit `6237411`. The separate original-backend adapter performs **environment-configuration illumination**, preserving normal spatial NEAT inside each simulation. It uses the temporal decoder unchanged: integer `shift_interval` 10..60 and integer `shift_cells` 1..8. Initial decoded worlds are distinct. Children perturb retained parents in normalized coordinates with Gaussian sigma 0.1; previously decoded configurations are rejected and redrawn deterministically. Optimizer seed 0 is separate from fixed simulation seed 303, labeled `development_smoke`.

`occupancy_binary_nearest_v1` preserves the validated temporal renderer: genome channel 13 >= 0, white occupied and black empty, x/y transpose, RGB NEAREST resize to 224x224, float32 /255 followed by the cached CLIP processor's recorded mean/std. Bijective nonnegative genome-ID relabeling leaves scoring pixels unchanged. CLIP is `openai/clip-vit-base-patch32`, revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`; weights, processor hashes and package versions are recorded. This establishes consistent pixels, without validating occupancy as behavioral complexity.

Original supervised and temporal interfaces expose `main_opt.py --coralai_renderer occupancy_binary_nearest_v1`; supervised use requires `save_frame_states=true` with PT captures. Historical supervised genome RGB and food-study rotation RGB retain distinct identities `energy_infrastructure_genome_minmax_v1` and `energy_infrastructure_rotation_max_v1`. Defaults retain their historical pixels. Cached temporal references require matching renderer, source, configuration and capture hashes; old evidence is neither rescored nor reinterpreted.

The archive reuses `main_illuminate.select_archive` on the host. Its descriptor is the **final-frame normalized CLIP embedding**, preserving the existing illumination construction, without temporal pooling. Ten embeddings at completed updates 20..200 and temporal ASAL scores are saved as diagnostics; update zero is captured but unscored. Greedy removal uses mean k-neighbor negative cosine, removing the first pool row on exact ties. All candidate IDs, parent IDs, pool order and removal decisions are saved.

The bounded development smoke command was:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 JAX_PLATFORMS=cpu \
XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=1 \
.venv-novelty/bin/python -m scripts.coralai_illuminate search \
  --config configs/dynamic_energy_demo/dynamic.json \
  --search-config configs/asal_novelty_pilot/search.json \
  --renderer occupancy_binary_nearest_v1 --seed 0 --eval-seed 303 \
  --seed-role development_smoke --pop-size 4 --n-child 2 --n-iters 1 \
  --k-nbrs 2 --sigma 0.1 \
  --output-dir results/week14/original_coralai_illumination_smoke_20261205 \
  --raw-dir .cache/original_coralai_illumination_smoke_20261205
```

The adapter fixes the validated 48x48, 200-update schedule and saves initial controllers. Both output locations must be fresh. [Compact evidence](../results/week14/original_coralai_illumination_smoke_20261205/) includes source copies and hashes, full effective configurations, controller provenance, frame embeddings, final descriptors, previews, archive traces, an integrity manifest and independent NumPy retention verification. `export/` contains every retained entry and one labeled gallery. Raw captures, initial/final controller checkpoints, RNG states and per-run source snapshots stay in the ignored `.cache` directory; compact per-candidate manifests record their hashes. Preserve that directory for controller inspection.

The smoke completed six executions and retained IDs `000001`, `000003`, `000004`, `000005`; independent saved-pool reconstruction removed rows 2 then 0. Initial tensors, 50 controllers, registries and initial RNG states matched across candidates. Nominal resource budgets matched; maximum delivered-energy difference was 0.000039707, within the existing 0.005 tolerance, with zero clipping. All four exports match their saved preview hashes. The one permitted [re-execution of ID 000001](../results/week14/original_coralai_illumination_smoke_20261205_reexecution_id000001/verification.json) matched controller parameters, preview bytes and embeddings exactly; this observation does not guarantee deterministic future trajectories.

Read-only verification and saved-frame export accept `verify --run-dir RUN` and `export --run-dir RUN --output-dir FRESH` through the same module. Neither operation runs simulation or CLIP. `reexecute --run-dir RUN --candidate-id ID --output-dir FRESH --raw-dir .cache/FRESH` executes one identified retained configuration from its recorded seed and requires matching source/runtime/model identities. It is a new execution, separate from saved-frame export; CPU atomic scheduling may change its trajectory. Trail checkpoint continuation remains unsupported.

After the smoke, a direct-CLI compatibility fix moved the shared-renderer import below the repository path bootstrap in `coralai_search.py`. No evaluation calculations changed. The smoke's source copy and hashes remain as executed. Strict future re-execution of this evidence requires its recorded sources, including that import placement; saved export and verification remain available with current code. No further simulation was run after this fix.

This smoke establishes pipeline operation only. It does not establish diversity, complexity, generalization or search improvement. The shared protocol below aligns future searches; historical search results cannot validate corrected physics or this new integration.

### Shared three-mode protocol

[protocol.json](../configs/shared_three_mode/protocol.json) declares `original_coralai_three_mode_v1`: corrected original Torch/Taichi Coralai, the occupancy renderer and pinned CLIP above, 48x48 cells, 200 completed updates, saved states at 0..200 every 20, and ten scored frames excluding zero. It fixes every runner setting and searches only integer shift interval 10..60 and shift cells 1..8 through the existing temporal decoder. Supervised decoding opts into `parameter_space=temporal_movement_v1`; the historical top-level radiation/decay path remains `legacy_radiation_decay_v1`, including its original configurations.

Training seeds are **303, 7, 13** and optimizer seeds are **0, 1**, with independent RNGs. Confirmation seeds **610001, 610002, 610003** were reserved after checking 8,418 recorded text files, including ignored raw-run metadata; the [audit](../configs/shared_three_mode/confirmation_seed_audit.json) records its scope and inventory fingerprint. Confirmation is never run automatically. The exact frozen supervised target is **`branching colonies`**, one literal prompt without templates or an ensemble, taken from the existing supervised settings before new scores were collected.

Both scalar modes reuse Sep-CMA-ES. Supervised minimizes the existing ASAL negative image/text cosine averaged over ten frames; temporal novelty minimizes the existing ASAL zero-masked temporal objective. Both select by per-seed mean loss plus sample standard deviation, requiring improvement greater than 1e-7 over the earlier entry; handmade wins ties and baseline is excluded. Illumination reuses greedy embedding retention. Its multi-seed descriptor explicitly normalizes the arithmetic mean of the normalized **final-frame** embeddings, without pooling time. Children come from retained parents. All modes save complete per-seed settings, stable logical and numeric IDs, scores, embeddings and source/model/physics contracts.

Validate without model loading or simulation:

```bash
.venv-novelty/bin/python -m scripts.coralai_illuminate protocol \
  --protocol configs/shared_three_mode/protocol.json --action validate
```

The bounded development smoke command is:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 JAX_PLATFORMS=cpu \
XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=1 \
.venv-novelty/bin/python -m scripts.coralai_illuminate protocol \
  --protocol configs/shared_three_mode/protocol.json --action smoke \
  --output-dir results/week14/shared_three_mode_smoke_20261205 \
  --raw-dir .cache/shared_three_mode_smoke_20261205
```

The smoke uses optimizer seed 0, evaluation seeds 303/7 and four proposals per mode. Illumination starts with two entries and adds two children before retaining two, so it exercises archive selection. Baseline is fixed food (interval 0, cells 4); handmade uses interval 25, cells 4. These are the only reference configurations, evaluated once per seed and shared across modes. Scalar duplicates consume proposal slots. Exact effective-config/seed/contract matches reuse only this invocation's saved evaluation; every cache hit is counted. Illumination rejects repeated decoded worlds within an optimizer archive and records redraws. Maximum cost is 24 candidate simulations, four reference simulations and one identified re-execution, before cache savings.

The primary ecosystem measurement is mean occupied fraction at saved updates **120, 140, 160, 180, 200**. Secondary measurements are final occupied fraction, occupancy turnover over the five intervals from 100 to 200, final genome Shannon bits and final occupied genome count. Comparisons pair simulation seeds, subtract each reference, average archive entries equally within optimizer seed, then average optimizer seeds equally. Report individual paired differences, means and sample standard deviations. Objective values are never compared across modes. Initial tensors, reserve, controllers, registries and saved RNG states must match within each simulation seed across configurations.

[Smoke evidence](../results/week14/shared_three_mode_smoke_20261205/) contains `protocol.json`, source copies, `evaluation_contract.json`, execution/cache accounting, complete candidate records, saved-pool retention traces, common measurements, initial-state checks, a labeled saved-frame gallery, re-execution verification and an integrity manifest. Raw captures and initial/final controller checkpoints stay under the matching ignored `.cache` directory. The source gate runs before cache reuse and execution, and again before sealing evidence. The prior illumination smoke retains its original source identity.

The completed smoke used **17 simulations in 64.62 seconds**, with 29 evaluation requests and 12 cache hits: four reference simulations, twelve unique candidate simulations and one re-execution. Supervised selected `reference_handmade`; novelty selected `temporal_novelty_o0_c0000` (ID 4); illumination retained `illumination_o0_c0002` and `illumination_o0_c0003` (IDs 10, 11). Independent saved-pool reconstruction removed IDs 9 then 8. Initial state/controller/RNG checks passed per seed, with zero resource clipping. At protocol checkpoint `2c41dfa`, source fingerprints matched the collected evidence. Subsequent diagnostic instrumentation has its own recorded source identity; smoke evidence remains unchanged.

Re-execution of illumination ID 10 on seed 303 matched initial controller parameters but differed in final pixels, with maximum embedding-component difference 0.0244679. This is a separate trajectory; original selection evidence remains intact. All saved-frame gallery exports match their recorded source pixels. No confirmation seed or seed 13 was executed in development.

Per-update occupancy, energy and infrastructure totals are available in raw step logs; capture-level resource delivery/reserve diagnostics remain in each evaluation's scores. Only final genome entropy is recorded by this shared driver; a sampled series can be reconstructed from captured tensors. Continuous-resource entropy and sampled controller-content persistence were unfinished at smoke collection; the post-study analysis below now supplies those measurements. Ancestry and uninterrupted survival remain unmeasured. Occupancy turnover is sampled morphological change, not locomotion or adaptation. The smoke supports pipeline operation only. The unreplicated `original_coralai_three_mode_v1` study plan was superseded by the completed replicated study below; its `--action run` plan was not executed.

The superseded budget and runtime estimate remain in [next_study_budget.json](../results/week14/shared_three_mode_smoke_20261205/next_study_budget.json). Use the [frozen replicated study](#frozen-replicated-study) for the executed protocol, budget and confirmation results.

### Repeat-run variability

Checkpoint `2c41dfa` retains the smoke's differing re-execution explicitly. Its original/re-execution pair has identical scientific configuration, initial full tensor, controller ordering/mapping, genomes, and Python/NumPy/Torch RNG states. Final controller parameters and RNG states also match, despite differing final cells. Saved captures match through update 160 and differ by 180; they cannot locate the first transient numerical difference. Historical per-process thread settings were not recorded. [Historical trace checks](../results/week14/shared_three_mode_repeatability_historical_trace_20261205.json) preserve these comparisons without changing the smoke.

[Frozen diagnostic choices](../configs/shared_three_mode/repeatability_diagnostic.json) selected handmade `(25,4)` and novelty-selected ID 4 `(18,3)` before collecting results. Each received two independent 48x48, 200-update executions at development seed 303, bypassing simulation cache. The public headless runner's optional `--repeatability-trace` buffers read-only state/RNG/controller observations and kernel outputs. It draws no randomness, writes no simulation values, and changes no runtime settings. Observation can affect timing/scheduling. [Evidence](../results/week14/shared_three_mode_repeatability_20261205/) records four executions, 52.33 seconds including tracing/scoring/analysis, and no confirmation runs; raw traces remain in the matching ignored `.cache` directory. Executed command:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 JAX_PLATFORMS=cpu \
XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=1 \
.venv-novelty/bin/python -m scripts.coralai_repeatability \
  --plan configs/shared_three_mode/repeatability_diagnostic.json \
  --output-dir results/week14/shared_three_mode_repeatability_20261205 \
  --raw-dir .cache/shared_three_mode_repeatability_20261205
```

**Established cause:** `flow_energy_up` performs parallel float32 additions into shared destination cells. In both pairs its complete state input and zeroed output buffer were byte-identical, with equal RNG states, but its output differed by up to 5.9604645e-8. This is floating-point accumulation-order variation, amplified by subsequent decisions. No seeding, restoration, capture or preprocessing defect was found. All initial tensors, reserves, 50 controllers, registry ordering and RNG states matched. Resource capacity and injection matched at all 201 updates; trail has no weather randomness. NumPy/Torch RNG states remained matched. Python RNG and controller parameters diverged later at radiation updates 101/51, after physical divergence. The executed Taichi kernels contain no random draws. Each execution was fresh, without checkpoint restoration.

| Pair measurement | Handmade | Selected ID 4 |
| --- | ---: | ---: |
| First numerical completed update | 1 | 5 |
| First genome/occupancy difference | 7 | 13 |
| Final occupied cells, repeats 1 / 2 | 1,604 / 1,732 | 1,709 / 1,655 |
| Final occupied-mask disagreement | 778 / 2,304 | 750 / 2,304 |
| Final maximum energy / infra difference | 0.902723 / 4.896979 | 0.529552 / 6.095786 |
| Different final scoring-image pixels, 224x224 | 17,022 | 16,348 |
| Maximum embedding-component difference, ten frames | 0.0362770 | 0.0759357 |
| Temporal loss, repeat 2 minus 1 | -0.00201434 | +0.000803709 |
| Supervised loss, repeat 2 minus 1 | +0.000673696 | -0.00300214 |

All four used CPU float32, Torch threads 1/inter-op 12, Taichi threads 12, default fast-math enabled, unchanged library versions, and the same affinity/options. Only process IDs and the unset `PYTHONHASHSEED` hash probe differed; identical kernel inputs isolate numerical accumulation before any evolutionary RNG divergence. CLIP used float32 CPU evaluation with `train=False`, the same pinned weights/processor and occupancy preprocessing. Normal captures match passive completed-state observations exactly.

Export means copying an identified saved image: all exports matched bytes. Recomputing embeddings twice from those identical saved PNGs also matched bitwise, with zero objective difference. Starting simulation again produces a separate execution identity and can change states, pixels, embeddings and objectives. Cache hits reference one identified recorded realization; equal configuration/seed keys do not promise identical future executions. No tolerance was introduced and no deterministic mode or physics correction was applied. Four observation tests and 22 affected existing tests passed; no extra full executions were used.

For the same seed 303 and ten-frame temporal loss, the smoke's handmade-minus-selected margin was +0.001398742. Diagnostic paired differences were +0.002617657 and -0.000200391. These are comparable per-seed quantities; they do not test the smoke's two-seed mean-plus-standard-deviation selection or establish its stability. The diagnostic required a within-seed replicate, aggregation and cache-identity policy before study execution. The replicated protocol below supplies that policy within the same execution ceiling. The original protocol and historical evidence remain unchanged.


### Frozen replicated study

[replicated_study.json](../configs/shared_three_mode/replicated_study.json) defines `original_coralai_three_mode_replicated_v2`. Optimizer seed 0 proposes 15 configurations per mode. Each configuration uses training seeds 303, 7, 13 and execution replicates 0/1. Replicate IDs never enter simulation seeding or initialization. Every cache hit identifies an existing configuration/seed/replicate execution under the frozen source, physics, runtime, renderer and model contract.

Scalar selection averages the two execution losses within each seed, then minimizes mean plus sample standard deviation across the three seed means. This is a robustness heuristic, not a confidence interval. Illumination averages final-frame embeddings within seed, averages equally across seeds, then normalizes once. Individual losses, descriptors and dispersion remain recorded. Frames and execution replicates are not additional simulation seeds.

| Budget component | Maximum executions |
| --- | ---: |
| 45 training proposals x 3 seeds x 2 replicates | 270 |
| Two training references x 3 x 2 | 12 |
| Two scalar winners x 3 confirmation seeds x 2 | 12 |
| Five archive entries x 3 x 2 | 30 |
| Two confirmation references x 3 x 2 | 12 |
| Total attempts, including failures | **336** |

Both scalar searches use population 5 for three generations. Illumination uses five initial entries and two batches of five children, retaining five. Duplicate configurations may reuse matching recorded replicates. Attempts, proposals, distinct configurations and cache hits are counted separately. Failed attempts stop collection without retries or budget expansion. Selections and training-record hashes are frozen before confirmation seeds 610001, 610002, 610003; every retained entry is confirmed with no preferred archive entry chosen from confirmation.

The first two executions are the handmade reference at seed 303, replicates 0/1. Complete initial tensors, resources, controller mappings and RNG states must match, with complete captures and scoring provenance. Their integrity check gates further collection and counts within the budget. Simulator runtime/thread observations are saved per process; unset or unobserved settings are not inferred. Physics and deterministic runtime options are unchanged. Completed execution records, cache identities and progress are saved; `--resume` reuses completed work under the identical contract and stops on incomplete or failed attempts.

Collection requires committed source. The recorded command below used cached weights and the existing environment; a reproduction needs fresh result/raw destinations and the recorded source/runtime:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 JAX_PLATFORMS=cpu \
XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=1 \
.venv-novelty/bin/python -m scripts.coralai_illuminate protocol \
  --protocol configs/shared_three_mode/replicated_study.json --action run \
  --output-dir results/week14/shared_three_mode_study_20261205 \
  --raw-dir .cache/shared_three_mode_study_20261205 \
  > .cache/shared_three_mode_study_20261205_console.log 2>&1
```

Diagnostic checkpoint `697a2d1` and study-source checkpoint `ac28882` identify the recorded sources. The frozen protocol hash is `b505522bb361310b6dc4325e5c16968650567911e361e4f2a11452aceb4e67f3`. [Study evidence](../results/week14/shared_three_mode_study_20261205/) records 45 proposals, 36 distinct proposed worlds and 37 worlds including references. There were 270 completed attempts, zero failures: 222 training and 48 confirmation. Of 330 evaluator requests, 60 hit identified execution records. Supervised selected the handmade reference, so six confirmation winner/reference role slots share the same completed candidate record without new evaluator requests. Thus 336 planned role slots equal 270 executions, 60 execution-cache hits and six shared record slots; 66 executions remain unused. Recorded collection/analysis time was 944.50 seconds before final verification.

Training selected handmade `(25,4)` for supervised, novelty ID 20 `(31,6)`, and archive IDs 36 `(33,8)`, 37 `(44,4)`, 38 `(50,8)`, 42 `(49,8)`, 43 `(44,2)`. Scalar training aggregates were -0.243768082 and 0.892246631 respectively. Both scalar selections and both archive updates were reconstructed independently. All compact/raw artifact hashes, initial-state checks across six seeds, and 108 export role entries covering 96 unique saved images passed. Simulator source and observed non-PID runtime settings stayed fixed across all 270 processes. [verification.json](../results/week14/shared_three_mode_study_20261205/verification.json) records the checks.

Confirmation uses seed order **610001, 610002, 610003**, after averaging execution replicates within seed. The table gives paired differences in late occupied fraction, in percentage points. Every frozen entry is included in retained order; no archive entry was selected from confirmation.

| Entry, movement interval/cells | Versus baseline, three seeds | Versus handmade, three seeds |
| --- | --- | --- |
| Supervised: handmade, 25/4 | +17.27, +2.51, +3.42 | 0, 0, 0 |
| Novelty ID 20, 31/6 | +19.44, +2.07, +4.18 | +2.17, -0.44, +0.75 |
| Archive ID 36, 33/8 | +10.58, +2.34, +2.21 | -6.69, -0.16, -1.21 |
| Archive ID 37, 44/4 | +9.31, +2.09, +0.67 | -7.96, -0.42, -2.75 |
| Archive ID 38, 50/8 | +11.85, +3.06, +3.52 | -5.42, +0.56, +0.10 |
| Archive ID 42, 49/8 | +8.95, +2.99, +4.96 | -8.32, +0.48, +1.53 |
| Archive ID 43, 44/2 | +4.05, +1.49, +0.11 | -13.22, -1.02, -3.31 |

The equally weighted archive mean differed from handmade by -8.32, -0.11, -1.13 points, and from baseline by +8.95, +2.40, +2.30. Novelty's temporal-loss differences versus handmade were +0.000231326, -0.000072002, +0.002347320, worsening on two seeds. Its robustness aggregate was 0.891961458 versus handmade 0.892252988 because dispersion was smaller, despite a worse mean loss. Supervised retained handmade; its confirmation text loss was worse than baseline on all three seeds. [confirmation.json](../results/week14/shared_three_mode_study_20261205/confirmation.json) retains all individual losses, seed means, secondary measurements and paired reference differences, including negative and mixed outcomes.

Across 111 unique training configuration/seed pairs, maximum absolute replicate differences were 0.00321130 supervised loss, 0.00769377 temporal loss and 5.217 percentage points late occupancy. Across 24 confirmation pairs they were 0.00641599, 0.00375742 and 2.717 points. Ten confirmation pairs had nonzero loss differences; no passing tolerance was applied to variability. [analysis.json](../results/week14/shared_three_mode_study_20261205/analysis.json) records signed differences, dispersion, accounting and runtime checks. These observations do not establish selection stability or uncertainty bounds.

Raw checkpoint arrays, controller registries and mappings remain in the identified ignored `.cache/shared_three_mode_study_20261205/` runs. The secondary analysis below completes declared smoothed resource-entropy and sampled controller-content measurements. Image scores alone establish neither lineage survival nor increasing complexity nor behavioral diversity. No additional experiments or GUI work were started.


### Saved-study secondary measurements

Completed-study checkpoint `2881669` preserves selections, primary analysis and evidence. [Secondary specification](../configs/shared_three_mode/secondary_measurements.json), SHA-256 `26c8008c642eb190feb68493fc7989603952e079314dd1997828f0d7551ce3e5`, was fixed before calculating these comparisons. This is post-study secondary analysis, not a preregistered primary endpoint. [Derived evidence](../results/week14/shared_three_mode_secondary_20261206/) is separate from the original study; no simulations, searches, confirmation seeds or model inference were added. The 66 unused executions remain unused.

Energy and infrastructure use their native simulator units per cell, separately over all grid cells and occupied cells. Exact zeros remain an atom with mass `p0`. Positive values are uniformly reconstructed within zero-anchored bins of width `w=0.1`, with fixed sensitivity widths `0.05, 0.2`. Positive density entropy is `h+=H2(q)+log2(w)` bits relative to one native resource unit; mixed-reference entropy is `H2(p0)+(1-p0)*h+`, relative to a zero atom plus Lebesgue measure. This follows the [differential-entropy definition](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.Uniform.entropy.html) for the declared reconstructed density, not the unsmoothed empirical data. Positive ties are explicitly smoothed and separately recorded; no random jitter is used. Empty scopes are undefined; all-zero scopes have mixed entropy zero and undefined positive entropy. Negative differential values are valid. These marginal resource measures do not measure spatial organization or quality.

Controller signatures include the effective 10x24 affine weights, ten biases, sensing/output order and shared activation contract, canonicalized to little-endian float32 with signed-zero normalization. Identical contents share a signature despite different local IDs. Native registries exist at updates 0/200. The audited frozen source, matching initial tensor prefix, complete population logs and ID bounds prove immutable append-only registries between them: at most 65 controllers, no cleanup/culling. All **48 unique confirmation executions and 528 captures** passed; 432 intermediate captures use that checked prefix. Missing mappings would remain unavailable. Supervised's handmade record is counted once.

Per-controller histories contain occupied-cell counts, present captures, consecutive observed-presence spans and recurrence after sampled absence. Late persistence is the fraction of contents present at update 100 also present at every capture through 200, sampled every 20 updates. Full-window summaries use 0–200. Diversity/resource summaries average 120/140/160/180/200 within runs, then two executions within each seed, then report three paired seed differences and descriptive mean/sample SD. Archive entries receive equal weight. No archive winner is chosen.

Mean paired differences versus handmade are below. Resource columns use whole-grid late mixed-reference entropy at width 0.1; persistence is in percentage points.

| Entry | Controller Shannon, bits | Late sampled retention, points | Energy entropy, bits | Infra entropy, bits |
| --- | ---: | ---: | ---: | ---: |
| Supervised = handmade | 0 | 0 | 0 | 0 |
| Novelty ID 20 | -0.090 | +1.72 | +0.046 | -0.080 |
| Archive 36 | +0.166 | -3.24 | +0.084 | -0.066 |
| Archive 37 | +0.174 | -4.79 | +0.062 | -0.043 |
| Archive 38 | +0.011 | -6.63 | +0.037 | -0.008 |
| Archive 42 | +0.276 | +0.89 | +0.032 | +0.007 |
| Archive 43 | +0.437 | -2.36 | +0.128 | -0.047 |
| Equal archive mean | +0.213 | -3.22 | +0.069 | -0.031 |

The archive mean controller-entropy differences were +0.348/+0.110/+0.180 bits across seeds 610001/610002/610003; late-retention differences were -0.06/-4.33/-5.28 points. Higher content diversity did not imply higher sampled retention. Duplicate IDs inflated richness in 52 captures, by up to two IDs; 113 content histories disappeared and later recurred, without establishing ancestry or continuous survival. Resource comparisons depend on declared smoothing: 28 overlapping paired-seed entropy contrasts change sign across widths, including mean whole-grid infrastructure contrasts for entries 37/38/42. Archive mean infrastructure differences range from -0.054764 to -0.000279 bits. All settings and both scopes remain reported in [sensitivity.json](../results/week14/shared_three_mode_secondary_20261206/sensitivity.json); no favorable setting was selected.

[Controller/persistence figure](../results/week14/shared_three_mode_secondary_20261206/controller_persistence.png), [resource sensitivity figure](../results/week14/shared_three_mode_secondary_20261206/resource_sensitivity.png), [all paired seeds](../results/week14/shared_three_mode_secondary_20261206/paired_seeds.csv), and [coverage](../results/week14/shared_three_mode_secondary_20261206/coverage.json) provide the full results. Ten focused tests passed. [Independent checks](../results/week14/shared_three_mode_secondary_20261206/independent_checks.json) matched 528 diversity frames, 2,499 histories, 1,728 resource-entropy calculations and 2,430 replicate-to-seed aggregates; maximum arithmetic discrepancy was 1.1e-14 bits. All specified numerical measurements are available. Unsmoothed differential entropy, ancestry, uninterrupted survival, behavioral diversity and increasing complexity remain unsupported.

Recompute from matching recorded raw states and controller checkpoints, which are excluded from Git. Use a fresh analysis destination:

```bash
OMP_NUM_THREADS=1 .venv-novelty/bin/python -m scripts.coralai_secondary \
  --output-dir .cache/reproduction/shared_three_mode_secondary
OMP_NUM_THREADS=1 .venv-novelty/bin/python -m scripts.verify_coralai_secondary \
  --analysis-dir .cache/reproduction/shared_three_mode_secondary
```

The verifier appends checks and source fingerprints to the new analysis. Neither command should target the archived analysis directory.

## Findings

We tested how food movement changes occupied-cell counts and genome entropy, whether the exploratory effect repeats on fresh seeds, and whether genome display relabeling changes image scores at a fixed saved state. The exploratory and confirmation cohorts remain separate.

The exploratory cohort used four conditions × seeds 1101–1105 (20 runs). Confirmation used fixed/faster × fresh seeds 1106–1110 (10 runs), with **final occupied cells, faster minus fixed**, declared primary before execution. All differences below are faster minus fixed; signs refer to the named outcome.

| Outcome | Exploratory mean; signs + / − / 0 (5 pairs) | Confirmation mean; signs + / − / 0 (5 fresh pairs) |
| --- | ---: | ---: |
| Final occupied cells (primary) | +1,979.6; 5 / 0 / 0 | +590.8; 4 / 1 / 0 |
| Time-averaged occupied cells (updates 1–1000) | +623.1; 5 / 0 / 0 | +470.1; 4 / 1 / 0 |
| Final same-mask food overlap (cells) | +1,179.0; 5 / 0 / 0 | +1,304.0; 5 / 0 / 0 |
| Final genome Shannon entropy (bits) | −0.319; 0 / 5 / 0 | −0.098; 2 / 3 / 0 |

**Higher same-mask food overlap repeated in all 10 seed pairs.** The occupied-cell increase partially repeated, with a smaller fresh-seed mean. Confirmation differences were +363, +491, +2,746, −689 and +43 cells for seeds 1106–1110. The exploratory increase was about 11.1% of fixed-food mean occupancy. Genome entropy changes were mixed in confirmation. The historical original report's ambiguous “Signs” column meant food-overlap signs; current JSON summaries distinguish those from occupancy signs explicitly.

![Matched-seed occupancy, overlap and entropy differences; exploratory and confirmation cohorts remain separate](../results/week14/food_movement_followup/report/exploratory_vs_confirmation.png)

The exact image-scoring prompt was **“branching colonies”**. CLIP cosine and SigLIP raw logits have separate scales. Twenty snapshots per run (completed updates 50–1000) are repeated observations, summarized within runs before matched-seed comparisons.

| Historical rotation-rendered run-mean score | Exploratory faster−fixed mean; agreement with occupancy sign | Confirmation faster−fixed mean; agreement with occupancy sign |
| --- | ---: | ---: |
| CLIP cosine | −0.00237320; 0/5 | −0.000186646; 3/5 |
| SigLIP logit | +0.00111156; 2/5 | −0.166879; 0/5 |

The exploratory SigLIP mean is close to zero because positive and negative pair differences cancel. **“Branching colonies” is a morphology target: disagreement with population counts alone is not scoring failure.** [All seed pairs](../results/week14/food_movement_followup/report/followup_per_seed_pairs.csv) and [descriptive correlations](../results/week14/food_movement_followup/report/followup_correlations.csv) retain the detail.

### Rendering sensitivity

Historical scoring displays **energy/infrastructure/rotation**, not genome ID. All 600 historical scoring PNGs reproduced exactly, and all 3,000 genome-relabeling controls left those inputs unchanged. The separate **genome-based screenshot renderer** changed scores and condition rankings at fixed ecosystem state:

| Model / cohort | Mean absolute change in 20-frame run mean | Faster/fixed reversals vs screenshot baseline | Largest paired-gap change |
| --- | ---: | ---: | ---: |
| CLIP / exploratory | 0.002807 cosine | 4/25 | 0.002559 cosine |
| CLIP / confirmation | 0.001337 cosine | 8/25 | 0.006535 cosine |
| SigLIP / exploratory | 0.3065 logits | 4/25 | 0.9188 logits |
| SigLIP / confirmation | 0.4397 logits | 7/25 | 0.6967 logits |

Each **25 is five matched seed pairs under five mappings**, not 25 independent pairs. Reversals require both gaps to exceed numerical near-tie thresholds (CLIP 1e−6; SigLIP 1e−4); these are not significance or perceptual-importance cutoffs. For confirmation CLIP, the median absolute paired-gap change / historical absolute gap was 1.38, excluding historical near-ties. [Every seed/mapping gap](../results/week14/rendering_sensitivity/faster_fixed_pairs.csv) and [all-condition rank changes](../results/week14/rendering_sensitivity/condition_rank_changes.csv) include magnitudes and flags.

![Rendering effects and paired-gap changes, labeled by model and cohort](../results/week14/rendering_sensitivity/sensitivity.png)

All 600 screenshot baselines matched their saved pixels. Historical score reproduction differed by at most 2.24e−7 CLIP / 1.91e−6 SigLIP; all 420 unchanged-image repeats were exact. The [representative gallery](../results/week14/rendering_sensitivity/representative_gallery.png) was chosen before scoring, with no examples selected for extreme changes.

### Interpretation and limitations

The historical follow-up report's suggestion that the SigLIP/entropy correlation directly reflected genome-color diversity is **superseded**: genome ID is absent from that scoring input. Screenshot sensitivity is a direct rendering intervention, while the cause of the historical correlation remains unresolved. Keep the rotation renderer for comparable ASAL measurements; a separate rendering comparison is justified before substituting genome screenshots or changing an optimization input. Invariance to genome IDs does not by itself validate morphology sensitivity.

Five seeds per cohort, one morphology prompt, finite horizons, and five display mappings limit inference. The intervention combines ID assignment with per-frame normalization and does not establish sensitivity to all colors or renderers. Occupancy, genome entropy and image scores do not establish locomotion, adaptation, behavioral diversity or stronger survival claims. CPU atomic ordering can prevent bitwise trajectory reproduction; trail checkpoint restore omits reserves and is rejected.

### Current #47 interpretation and validation

The existing temporal search is functional, but its selected world improved on only one of three held-out seeds. Sampling diagnostics on 45 distinct configurations and three search seeds estimate reliability 0.41 for the existing loss and 0.55 for the all-earlier-frame average; the latter is a diagnostic alternative, not an adopted objective. This does not establish behavioral validity or increasing complexity.

The historical [sampling README](../results/week14/issue47_sampling/README.md) and JSON retain the original mean-only, best-of-45 noise illustration. Its numerical comparison to the search's 0.0021195 **mean-plus-SD** gain is superseded: the mean-loss improvement was 0.0003981, with 0.0017215 contributed by reduced SD. The current analyzer uses all **64 proposal evaluations plus a separate hand-designed reference**, the recorded penalty, shared seed effects, and the search's incumbent/tie rule. It remains a conditional Gaussian illustration: adaptive CMA-ES proposals and correlations among repeated configurations are not modeled, so its percentile is not a calibrated search p-value. No historical results have been rewritten or rerun to obtain a new null estimate.

Direct faster-minus-fixed late-churn differences are +0.002438 in exploration (five positive pairs; exact p=0.0625) and -0.003523 in confirmation (one positive/four negative; p=0.125). Keep cohorts separate. This does not demonstrate a repeatable increase in churn or establish an absence of an effect; with five pairs, the test's minimum two-sided p is 0.0625.

Direct analysis now checks the manifest's expected completion count, seed/configuration identity in both config and metadata, the exact capture schedule including initial/final states, snapshot shape/finite values, and embedded completed-update timestamps. PT state tensors use their timestamped companion resource captures. Invalid present runs fail rather than producing a normal-looking late-run summary. Missing event files remain explicitly listed in `missing_or_skipped`. `--skip-snapshots` deliberately omits snapshot checks/metrics but still validates run identity and event completion; use a fresh output directory for the retry. Undefined constant-input rank correlations are JSON null/empty CSV fields, not perfect agreement.

The same-execution snapshot comparison below supplies direct validation on the saved temporal candidates. The historical runs lack event records; the separate six-run event follow-up below now supplies them for fresh executions on the previously evaluated seeds. Controlled food/growth/persistence questions in [#36](https://github.com/brevelesgamboa/coralai-asal-4880/issues/36) remain distinct.

### Same-execution temporal validation

[Saved evidence](../results/week14/issue47_same_world/) covers **all 202 executions**: 64 proposals × three search seeds (303/7/13), three hand baselines, six held-out executions (hand/selected × 101/202/404), and one fixed-food context run. Repeated configurations remain separate executions. Archived embeddings are matched to their original evaluation bytes, state/image hashes, configuration, seed, completion, source/model contracts and timestamped resource companions; configuration/seed equality alone never permits a match. Local raw captures from the `#37` tree remain gitignored under `.cache/recovered_worktrees/issue37_novelty_multiseed/results/week12/issue37_novelty_multiseed`; pass `--raw-root /path/to/original/result-tree` when validating against matching historical contract code (current `main` intentionally adds newer simulator config options). Another execution is not a substitute.

```bash
JAX_PLATFORMS=cpu HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
.venv-novelty/bin/python scripts/compare_temporal_direct.py \
  --results-dir results/week12/issue37_novelty_multiseed \
  --output-dir "$REPRO/same_world" --score-controls
```

Lower ASAL loss means greater image novelty. All direct summaries use the **same ten scored frames, updates 20–200**, excluding unscored update zero. Adjacent and actual closest-prior image intervals are recorded separately; event windows, when available, use completed updates `(start, end]`. First-to-final occupancy XOR is an endpoint displacement measure, not evidence of continuous persistence. Endpoint genome switches miss transient replacements. **None of the 202 executions recorded cell events**, so actual per-update churn and phase replacement rates are missing, never zero or inferred from sparse snapshots.

Across the 64 proposals, novelty versus adjacent occupancy-change Spearman correlations are **0.063, 0.420, −0.237** by search seed (descriptive mean 0.082); correlations with occupancy change over the actual closest-prior intervals are **0.350, 0.472, −0.056** (mean 0.255). This is weak, seed-dependent agreement, not interchangeable measurements. Balanced three-seed selection-statistic rankings are in `rankings.csv`; the mean-plus-SD selection statistic is distinguished from per-run image loss. The selected world has **less ongoing snapshot occupancy change on all three held-out seeds**, averaging −0.00993 of the grid per interval, while its held-out mean image loss is 0.000249 worse. More occupancy change or churn would not itself establish more useful behavior.

Synthetic identical-frame and food/energy-display controls produce identical scoring pixels and approximately zero novelty (8.1e−8 numerical residual). The first control embedding exactly reproduces its archived embedding. The separate reserve field is not an input to this binary renderer. This checks direct rendering leakage; food movement can still indirectly change real occupancy. A rigid translation of the entire saved 765-cell pattern, padded to a fixed 112×112 canvas with no clipping/wraparound and exact integer resizing, produces novelty 0.01483 versus approximately zero for its padded static baseline. Sensitivity to translation is descriptive, not automatically an objective defect or evidence of increasing complexity.

`coverage.csv` lists every execution and missing input; `executions.csv` and `intervals.csv` contain paired measurements; `seed_correlations.csv`, `rankings.csv` and `baseline_selected.csv` preserve seed/group distinctions. `summary.json`, `fingerprints.json`, `controls.csv/json/npz`, and two figures retain definitions, contracts, hashes and reproducible synthetic inputs/embeddings. Frames and overlapping intervals are repeated observations, not independent samples; there are no pooled-frame significance claims.

No replay is needed for this snapshot comparison. Missing historical events cannot be reconstructed from checkpoints. The smallest new recording is one fresh, fully paired execution with `log_cell_events=true`, newly computed embeddings and timestamped captures. To compare hand versus selected across the existing held-out seed plan, use **six fresh 200-update executions**, with no optimization. Required event fields are `completed_update`, `occupied_before`, `occupied_after`, `net_gains`, `net_losses`, and `{colonization,resource_death,chunk_death,radiation,cleanup,cull}_replacements`; the existing logger also saves each phase's gains/losses. Keep effective config, source/model fingerprints and state/image/embedding hashes. These would be new executions, never extensions of the old embeddings.

<details>
<summary>Bounded recording command (six simulations; completed in the follow-up below)</summary>

This is the bounded evaluator command used for the event follow-up, staged after the first pair with protocol and schema checks. For any separately authorized reproduction, change the destination to a fresh directory; the command refuses overwrite. It launches six simulations without optimization.

```bash
JAX_PLATFORMS=cpu HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TI_CPU_MAX_NUM_THREADS=1 \
.venv-novelty/bin/python - <<'PY'
import copy
from pathlib import Path
from scripts.coralai_temporal import TemporalEvaluator
from scripts.compare_temporal_direct import (
    read_json, validate_execution, paired_measurements, write_csv, write_json)
source = Path("results/week12/issue37_novelty_multiseed")
output = Path(".cache/same_world_event_recording")
output.mkdir(parents=True, exist_ok=False)
settings = read_json(source / "search_settings.json")
evaluator = TemporalEvaluator(settings, output)
rows, intervals, fingerprints = [], [], {}
for seed in settings["comparison_seeds"]:
    for label, filename in (("hand", "base_config.json"), ("selected", "selected_config.json")):
        config = copy.deepcopy(read_json(source / filename))
        config.update(seed=seed, log_cell_events=True, screenshot_interval=20, max_screenshots=11)
        execution = f"seed_{seed}/{label}"
        evaluator.evaluate(config, output / execution)
        spec = {"execution": execution, "config": config, "seed": seed}
        states, z, events, fingerprint, contract, _ = validate_execution(output, spec, settings)
        result, parts = paired_measurements(states, z, settings["sampled_updates"], events)
        rows.append({"execution": execution, "seed": seed, "role": label, **result})
        intervals.extend({"execution": execution, **part} for part in parts)
        fingerprints[execution] = {"fingerprint": fingerprint, "contract": contract}
write_csv(output / "paired.csv", rows)
write_csv(output / "intervals.csv", intervals)
write_json(output / "fingerprints.json", fingerprints)
PY
```

</details>

### Bounded event-recording follow-up

[Evidence](../results/week14/issue47_event_recording/) was recorded after checkpoint `f8bcc40`. **All six fresh executions completed**, hand/selected on existing evaluation seeds **101/202/404**. These are repeat recordings on previously evaluated seeds, not a new unseen confirmation set. The **200-completed-update horizon matches the original search and held-out evaluation**. Both configurations use the same 48×48 CPU NEAT simulator and trail settings; hand has `shift_interval=25, shift_cells=4`, selected `26,6`. Only event recording was enabled relative to the original evaluation configurations; both already used capture interval 20. The unchanged occupancy renderer, nearest-224 preprocessing, pinned cached CLIP and ASAL temporal objective were reused. Embeddings were computed anew for each execution.

The [protocol](../results/week14/issue47_event_recording/protocol.json) retains configurations, seeds, versions, environment, original/current simulator fingerprints and exact model/source hashes. The historical source differs in two files: inactive reversal/feeding extensions in `environments.py` (`reverse_after_update=0`, `release_schedule=None`) and a screenshot docstring in `headless_coral.py`. The fingerprints were **not treated as equal**. Every fresh execution matched its current runtime contract exactly, and rendering/scoring source hashes matched the established path. This preserves the original horizon/design without claiming identical historical source. About 422 GiB was available against a conservative 256 MiB budget; raw output used 13.5 MB and compact analysis about 1.0 MB. Existing `.venv-novelty` and cached weights were reused, without downloads or upgrades.

The [first-pair gate](../results/week14/issue47_event_recording/first_pair_validation.json) passed before the four remaining simulations started. Total validation covered **1,200 event rows, 66 timestamped captures and 60 new embeddings**, with configuration/seed identity, all event columns, nonnegative counters, phase/net occupancy balance, paired initial-state equality and hash-bound scoring images. Recomputed image losses differ from stored float32 losses by at most 8.68e−8. No cached trajectories or historical embeddings were reused.

All comparisons below use scored frames **20–200** and event updates **21–200**, not the unscored warm-up. Loss is lower-is-more-image-novel. Turnover/replacement rates are means of per-update counts divided by `max(occupied_before,1)`; counts can revisit cells and rates are not ratios of interval totals.

| Seed | Image loss hand → selected | Occupancy turnover rate hand → selected | Phase replacement rate hand → selected |
| --- | --- | --- | --- |
| 101 | 0.888191 → 0.887105 | 0.566113 → 0.520493 | 0.012481 → 0.014388 |
| 202 | 0.892006 → 0.892928 | 0.026259 → 0.026117 | 0.005362 → 0.004216 |
| 404 | 0.892344 → 0.893254 | 0.012255 → 0.011224 | 0.003224 → 0.002956 |

| Seed / configuration | Net gains | Net losses | Phase genome-ID replacements | First-to-final occupancy XOR |
| --- | ---: | ---: | ---: | ---: |
| 101 hand | 19,346 | 19,359 | 873 | 0.240885 |
| 101 selected | 18,900 | 18,910 | 1,042 | 0.236979 |
| 202 hand | 2,482 | 1,677 | 941 | 0.468316 |
| 202 selected | 2,452 | 1,582 | 697 | 0.471354 |
| 404 hand | 1,988 | 809 | 814 | 0.561198 |
| 404 selected | 1,712 | 675 | 690 | 0.510851 |

Selected has less occupancy turnover on all three seeds but greater image novelty on only seed 101; replacement rates increase on 101 and decrease on 202/404. Mean selected-minus-hand turnover is −0.015598, while mean image novelty gain is −0.000249 (selected worse). The descriptive mean replacement-rate difference is +0.000164 despite lower mean replacement counts: population normalization and very different seed dynamics matter, so retain the per-seed table. These diagnostics measure different aspects of trajectories; disagreement does not by itself make either wrong or make greater turnover useful behavior.

Event data exposes repeated changes between captures. Seed-101 hand has **38,705 net occupancy flips across completed updates**, versus **4,609 endpoint flips across the nine capture intervals**, a difference of 34,096. It also separates occupied-to-occupied genome-ID changes from occupancy changes. The [phase table](../results/week14/issue47_event_recording/analysis/phase_totals.csv) attributes recorded replacements here to colonization/radiation boundaries. These are state differences at observation boundaries, not every physical event or mutation and not unique lineages. Net per-update gains/losses can miss changes cancelling within a single update; phase counts can expose additional within-update turnover. The CSV contains no coordinates or lineage histories. First-to-final occupancy XOR measures endpoint displacement; continuous cell-level persistence remains unmeasured.

Temporal comparisons against the most similar **any earlier scored frame** are retained separately from adjacent capture intervals in [intervals.csv](../results/week14/issue47_event_recording/analysis/intervals.csv). Event windows are exactly `(start,end]`; overlapping closest-prior windows and frames are repeated observations, not extra independent runs. The evidence is three paired seeds, with no pooled-frame significance claims and no new confirmation claim. It motivates **further diagnosis, not an objective change**.

The read-only analysis command is:

```bash
JAX_PLATFORMS=cpu HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
.venv-novelty/bin/python scripts/analyze_temporal_event_recording.py \
  --recording-dir .cache/same_world_event_recording \
  --protocol results/week14/issue47_event_recording/protocol.json \
  --output-dir .cache/reproduction/event_analysis
```

Raw simulations remain in `.cache/same_world_event_recording`. The [compact records](../results/week14/issue47_event_recording/analysis/records/) preserve exact configurations, metadata, event CSVs, new embeddings, commands/logs, contracts, timestamped genome maps, capture hashes and exported-artifact fingerprints. [Paired results](../results/week14/issue47_event_recording/analysis/paired_by_seed.csv), [execution summaries](../results/week14/issue47_event_recording/analysis/executions.csv), [paired figure](../results/week14/issue47_event_recording/analysis/paired_metrics.png) and [interval figure](../results/week14/issue47_event_recording/analysis/interval_diagnostics.png) are retained without duplicating large checkpoint/population files.

### Visual review pack

The [five short MP4 comparisons](../results/week14/visual_review_pack_20261202/) use existing NEAT Coralai captures only. Each labels configuration, seed, completed update, occupancy/reserve renderer, capture interval and playback rate. [manifest.json](../results/week14/visual_review_pack_20261202/manifest.json) records source hashes, transparent selection rules, fixed reversal crop, frame counts and rates; the pack includes an unfavorable near-tie case and high/low turnover examples. Clips are 5.25–6.25 seconds, about 1.55 MB total. Raw data is read in place, with no interpolated states, simulations or atlas/dashboard work.

```bash
.venv-novelty/bin/python scripts/build_visual_review_pack.py \
  --food-batch-dir results/week14/food_movement_batch \
  --reversal-dir results/week13/food_direction_change/seed42_20261118 \
  --event-recording-dir .cache/same_world_event_recording \
  --output-dir .cache/reproduction/visual_review_pack
```

Use the corresponding restored local raw-capture directories on another machine (these ignored raw archives are not tracked on GitHub) and a fresh output destination. Existing `ffmpeg`/`ffprobe` are required.

### Dense seed-42 food reversal visualization

The [landscape close-up](../results/week14/dense_food_reversal_20261202/closeup_450_800.mp4) and [full-world overview](../results/week14/dense_food_reversal_20261202/full_world_0_1000.mp4) use the original continuing/reversing configurations: seed 42, 400×400, 1,000 completed updates, trail parameter 4, width 4, capacity 20, injection 0.02, and a two-cell downward shift every 125 updates. Only `reverse_after_update=500` differs. The shift at 500 remains downward; the first upward shift is **625**, followed by 750, 875, and 1000. Historical provenance names base `e7491627`; its environment file matches preserved commit `54de9f5`. The current source adds an inactive feeding extension plus recording instrumentation; the distinct source fingerprints are retained in [protocol.json](../results/week14/dense_food_reversal_20261202/protocol.json).

Exactly two fresh serial CPU recordings retain the original configurations and 25-update captures, adding selected-channel/reserve NPZs every five updates from **450–800**. There are 97 lightweight captures per condition including context and endpoints. Full checkpoints remain at 0 and 1000. Raw captures/checkpoints stay in `.cache/dense_food_reversal_20261202`; the compact output includes native crop arrays, event/resource logs, input hashes, configurations, metadata, stills and alignment checks.

The ecosystem is primary: RGB energy/infrastructure/rotation, using the trusted GUI kernel's max-normalization formula with **fixed shared full-world maxima** across both trajectories. Empty cells (`genome < 0`) are explicitly darkened. Genome IDs supply occupancy/replacement counts; no genome color mapping is used. The thin orange outline is actual remaining reserve `> 0`, distinct from energy already released. Both conditions share the historical fixed crop x300:400, y100:200 at 7× nearest enlargement and a full-world locator. The overview shares a 1.75× nearest enlargement. Display scales, timestamps and rates are in [manifest.json](../results/week14/dense_food_reversal_20261202/manifest.json). ASAL scoring, preprocessing, candidate generation and simulator physics are unchanged.

Re-rendering reads saved states only and requires `.venv`, Taichi/Torch/Pillow/NumPy, and existing ffmpeg/ffprobe; no model download or `.venv-novelty` is needed:

```bash
.venv-novelty/bin/python scripts/dense_food_reversal.py render \
  --recording-dir .cache/dense_food_reversal_20261202 \
  --output-dir .cache/reproduction/dense_food_reversal_review

# Separately authorized reproduction only: launches exactly TWO 1,000-update simulations.
# Every destination must be fresh; pass the local ignored historical seed-42 raw directory.
.venv-novelty/bin/python scripts/dense_food_reversal.py record \
  --historical-dir results/week13/food_direction_change/seed42_20261118 \
  --recording-dir .cache/reproduction/dense_food_reversal_recording
```

Both recordings completed (138.16/138.74 simulation seconds). Initial tensors, reserves, genomes, controllers, registries and RNG states match; captured full-state hashes match through 620, and resource/event rows match through 624. Food fields first differ at 625; the first **captured** occupancy difference is 630. All 82 original 25-update full states also match the new recordings exactly ([comparison](../results/week14/dense_food_reversal_20261202/historical_capture_comparison.csv)); this is observed trajectory agreement while source fingerprints remain distinct. Independent reserve accounting, resource-log/channel alignment and embedded timestamps pass for all 194 lightweight captures. [Verification](../results/week14/dense_food_reversal_20261202/verification.json) records 49 passing saved-data/display regression checks, video decoding and independent verification of all 142 displayed ROI measurement rows.

The close-up has 71 real frames, five updates apart, at 4 fps (17.75 seconds); the overview has 41 frames, 25 updates apart, at 5 fps (8.2 seconds). Both decode at 1600×1000; the fixed-scale exporter matches the trusted GUI kernel with zero formula error. [Stills at 500](../results/week14/dense_food_reversal_20261202/closeup_0500.png), [625](../results/week14/dense_food_reversal_20261202/closeup_0625.png) and [800](../results/week14/dense_food_reversal_20261202/closeup_0800.png) show enablement, the first opposite shift and later divergence. Outputs total about 27 MB, including a 16 MB native crop export; raw recordings occupy about 499 MiB, below the 2 GiB budget. No interpolated states, new embeddings, searches, geometry changes or additional seeds were used.

Branching occupied structures, local gains/losses and redistribution are easier to follow at this cadence. About 94.5% of currently occupied crop locations were also occupied in the preceding five-update frame, on average; 244 continuing / 249 reversing locations remain occupied at **every sampled frame** from 450–800. The blue branches retain visible structure alongside turnover and reappearance. At 800 the crop contains 1,457 continuing versus 1,570 reversing occupied cells; this single-seed endpoint difference is descriptive. The reserve paths diverge clearly, with a gradual occupancy response rather than an instant structural jump. Persistence here concerns fixed locations, not organism identity or uninterrupted occupancy between samples; endpoint gains/losses omit intermediate events. This is a useful fixed-camera recording foundation for separately controlled food-geometry comparisons, without establishing adaptation, locomotion or greater complexity.

### Static food-geometry pilot

The [frozen protocol](../results/week14/food_geometry_pilot_20261202/protocol.json) defines exactly six exploratory NEAT Coralai executions: ribbon, one closed ring and two separated patches × seeds **42/43**, each 1,000 completed updates on 400×400, CPU serial. All use `TrailEnvironment`, spread initialization, the same controllers/mutation rules and finite-reserve injection/depletion machinery; translation and reversal are disabled. The opt-in `resource_layout` leaves the default ribbon unchanged. All masks have **7,374 cells**, total initial reserve **294,956.1356315613**, and exactly the same sorted per-cell reserves (20–60; mean 39.99948), without normalization. Ring/patch widths differ from the ribbon to match area. The original ribbon gradient follows its path; matched reserve ranks follow ring angle or interleave across the two patches. Exact parameters, bounds, density, requested/actual initial infrastructure increments and source fingerprints were saved before the first run.

Food placement legitimately changes initial energy (`mask × 0.4`) and infrastructure (`1 + mask × 0.4`). Other initial channels, controllers, registries and RNG states are checked within each seed. Seed 42's three complete executions must pass the validation gate before seed 43 starts. Each run records 101 native selected-channel/genome/reserve captures at **0,10,…,1000**, complete event/resource logs, and full initial/final states/controller checkpoints only. Raw records stay in `.cache/food_geometry_pilot_20261202`; compact evidence is under [food_geometry_pilot_20261202](../results/week14/food_geometry_pilot_20261202/).

The comparison uses own-current-food-mask occupancy/fraction for each layout; a separate **common initial ribbon mask** supports comparisons at the same locations. Genome Shannon entropy uses occupied genome IDs; churn/replacement and snapshot-change definitions reuse existing analysis. Persistence means occupied at each saved sample, without establishing survival between samples or lineage. The full-world display uses occupied energy/infrastructure/rotation with fixed shared scales across all six runs; orange marks the **imposed food boundary**, not an emergent organism shape. ASAL scoring and optimization are unchanged.

Reproduction uses the existing `.venv` and ffmpeg/ffprobe, without model downloads. `prepare` computes masks/budgets and freezes inputs; `run` launches **six simulations** with no retries/calibration; `analyze` reads saved records. Use fresh protocol and raw destinations:

```bash
GEOM=.cache/reproduction/food_geometry_protocol
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv-novelty/bin/python scripts/food_geometry_pilot.py prepare \
  --output-dir "$GEOM" --raw-dir .cache/reproduction/food_geometry_raw
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv-novelty/bin/python scripts/food_geometry_pilot.py run --output-dir "$GEOM"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv-novelty/bin/python scripts/food_geometry_pilot.py analyze --output-dir "$GEOM"
```

For read-only re-rendering, copy the frozen inputs to a fresh destination; their recorded raw directory continues to point at the existing six executions:

```bash
.venv-novelty/bin/python - <<'PY'
from pathlib import Path
import shutil
src = Path('results/week14/food_geometry_pilot_20261202')
dst = Path('.cache/reproduction/food_geometry_saved')
dst.mkdir(parents=True, exist_ok=False)
for name in ('protocol.json', 'visual_spec.json', 'initial_reserves.npz'):
    shutil.copy2(src / name, dst / name)
shutil.copytree(src / 'configs', dst / 'configs')
PY
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv-novelty/bin/python scripts/food_geometry_pilot.py analyze \
  --output-dir .cache/reproduction/food_geometry_saved
```

All six runs completed and both seed gates passed: 606 timestamped captures, 6,000 complete per-update event records, exact within-seed controller/RNG/non-food-state identity, and independently checked reserve accounting. [Preflight checks](../results/week14/food_geometry_pilot_20261202/preflight_checks.json) record **65 passing regressions** without extra NEAT simulations; [independent checks](../results/week14/food_geometry_pilot_20261202/independent_checks.json) verify all 606 exported genome/occupancy/entropy rows, all 600 ten-update event intervals, six native initial/final state pairs and actual food-overlay pixels/scales. The protocol SHA-256 stayed `775a78aec4f4c7a84f3954022b1c83df28c170b266ce2a95f8da069230e380a4`. No runs were retried, selected out or added.

Review the [seed-42 video](../results/week14/food_geometry_pilot_20261202/analysis/geometry_seed42.mp4), [seed-43 video](../results/week14/food_geometry_pilot_20261202/analysis/geometry_seed43.mp4), [six-run endpoint gallery](../results/week14/food_geometry_pilot_20261202/analysis/endpoint_gallery.png), [concise metrics CSV](../results/week14/food_geometry_pilot_20261202/metrics_table.csv) or [complete summaries](../results/week14/food_geometry_pilot_20261202/analysis/summary.csv). Both videos decode at 1920×900, 101 real frames, 5 fps, 20.2 seconds; the exporter matches the trusted GUI kernel with zero formula error. Shared RGB scales are `[2.72898269, 12.26771450, 8]`. Decoded frames at updates 250/500/750/1000 were visually inspected. Compact native genome series, initial/final full states, exact `*_command.json` records and deduplicated initial NEAT genes/weights/biases/RNG are committed; complete initial/final controller checkpoints stay local, and the six local `*_console.log` files hashed in `artifact_sha256.json` are excluded from GitHub by repository `.gitignore` (`*.log`).

| Layout | Endpoint occupied cells, seed 42 / 43 | Own-current-food occupancy %, seed 42 / 43 | Late churn % per update, seed 42 / 43 | Persistent sampled locations, seed 42 / 43 |
| --- | --- | --- | --- | --- |
| Ribbon | 23,787 / 43,962 | 53.7 / 51.9 | 2.75 / 1.24 | 3,557 / 26,362 |
| Ring | 18,706 / 43,219 | 73.9 / 82.7 | 2.78 / 0.93 | 3,971 / 29,173 |
| Two patches | 14,280 / 38,268 | 88.5 / 70.1 | 2.14 / 1.33 | 4,074 / 29,962 |

Endpoints are completed update 1000. Late churn is the existing mean `(net gains + net losses) / occupied before` for updates 501–1000. Persistent locations are occupied at **all 51 samples from 500–1000**, including possible genome replacement and unobserved losses/reoccupation between samples. The canonical `mean_occupied_late` uses states immediately before updates 501–1000; the separate own-food mean uses completed states 501–1000. Frames and intervals are repeated observations within runs.

Initial reserve distributions and total requested supply match exactly across all six runs: 147,479.994833529 units requested. Seven minimum-capacity cells deplete at update 1000 in every layout, giving **7,367 current food cells** at the endpoint versus 7,374 initially. Own-mask measurements use actual recorded remaining reserve; orange overlays deliberately show the imposed initial layout. An independent check initially assumed an unchanged mask and was corrected to use recorded capacity; the simulation/data/protocol were unchanged. The existing float32 reserve-depletion-minus-requested residual is 3.242724709 units in all six; actual delivered totals differ by less than 0.002 units across runs because of float32 addition. These measured differences were retained without renormalization. Initial genotype-food overlap also differs by layout, while the underlying genotype field is identical within each seed.

Seed 42 shows an early transient outside food followed by clearer resource-aligned ribbon filaments, a ring band and compact patch cores, with substantial cell turnover through the late window. Seed 43 retains much more diffuse/background occupancy and weaker long filaments; its persistent-location counts are much higher across all layouts. The broad resource footprint is visible, but strength and texture differ by seed. Ribbon has the most endpoint occupancy in both seeds; own-food fraction and churn rankings between ring and patches change. Most of the large-scale shape follows the **imposed resource geometry**. This pilot supports visible resource-dependent pattern differences within its horizon, with no consistent geometry winner and no generalization, adaptation, complexity or behavioral-diversity claim. The ring is a useful candidate for a later matched movement/reversal diagnostic because its boundary is legible; it is not selected as a performance winner.

### Ring-motion pilot

The [frozen ring-motion protocol](../results/week14/ring_motion_pilot_20261202/protocol.json) tests three ring conditions across exploratory seeds **42 and 43** on the 400×400 CPU NEAT simulator for 1,000 completed updates: **static** (reused), **continuing** (+2y every 125 updates to `+16y` at 1000), and **reversing** (identical downward shifts through update 500 at `+8y`, `reverse_after_update=500`, first upward `-2y` shift at **625**, returning to `+0y` at 1000). Both reused static references (`ring_seed42`, `ring_seed43` from `food_geometry_pilot_20261202`) passed full [compatibility checks](../results/week14/ring_motion_pilot_20261202/static_compatibility.json) (identical simulator/controller provenance, identical initial reserves of 7,374 cells and total 294,956.1356315613, identical 1,000-update settings aside from `shift_interval`/`reverse_after_update`, and complete 10-update captures `0..1000`), so **only the four moving simulations** ran. Moving runs also capture every five updates across `450–800` (including `625`); intermediate static captures are not fabricated.

Both seed gates passed (`seed 42` validated before `seed 43` started): bitwise-equal initial states, reserves, 50 controllers, registries, and RNG states across all three conditions; bitwise-equal states and logs vs static through update `124`; and bitwise-equal `continuing` vs `reversing` states and logs through update `624`, diverging in food at `625` and total occupancy at `626` (seed 42) / `627` (seed 43). Preflight and independent checks ([preflight](../results/week14/ring_motion_pilot_20261202/preflight_checks.json), [independent checks](../results/week14/ring_motion_pilot_20261202/independent_checks.json)) verified 73 regression tests, all 36 landmark paired rows, 142 dense ROI rows, reserve depletion conservation without wraparound (`y` bounds `83..332` continuing, `83..324` reversing), zero trusted-kernel display error, and full-frame MP4 decoding.

```bash
RING=.cache/reproduction/ring_motion_protocol
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TI_CPU_MAX_NUM_THREADS=1 MPLBACKEND=Agg \
  .venv-novelty/bin/python scripts/ring_motion_pilot.py prepare --output-dir "$RING" --raw-dir .cache/reproduction/ring_motion_raw
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TI_CPU_MAX_NUM_THREADS=1 MPLBACKEND=Agg \
  .venv-novelty/bin/python scripts/ring_motion_pilot.py run --output-dir "$RING"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TI_CPU_MAX_NUM_THREADS=1 MPLBACKEND=Agg \
  .venv-novelty/bin/python scripts/ring_motion_pilot.py analyze --output-dir "$RING"
```

Review the [seed-42 overview](../results/week14/ring_motion_pilot_20261202/analysis/overview_seed42.mp4), [seed-43 overview](../results/week14/ring_motion_pilot_20261202/analysis/overview_seed43.mp4), [seed-42 close-up](../results/week14/ring_motion_pilot_20261202/analysis/closeup_seed42.mp4), [seed-43 close-up](../results/week14/ring_motion_pilot_20261202/analysis/closeup_seed43.mp4), [endpoint gallery](../results/week14/ring_motion_pilot_20261202/analysis/endpoint_gallery.png), [trajectory summary](../results/week14/ring_motion_pilot_20261202/analysis/ring_motion_trajectories.png), and [concise paired metrics CSV](../results/week14/ring_motion_pilot_20261202/paired_metrics.csv). Solid orange outlines mark actual remaining reserve (`>0`); dashed neutral gray outlines mark the initial ring footprint.

| Seed / condition | Final shift (y) | Endpoint occupied | In initial ring (7,374) | In translated ring (7,374) | Initial-only vs static (5,778 at +16y) | Current-only vs static (5,778 at +16y) | Late churn % (501–1000) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 static | 0 | 18,706 | 5,450 (73.9%) | 5,450 (73.9%) | n/a | n/a | 2.78% |
| 42 continuing | +16 | 18,959 | 3,699 (50.2%) | 5,485 (74.4%) | 2,517 vs 4,190 (−1,673) | 4,303 vs 2,435 (+1,868) | 2.69% |
| 42 reversing | 0 | 18,666 | 5,212 (70.7%) | 5,212 (70.7%) | n/a | n/a | 2.72% |
| 43 static | 0 | 43,219 | 6,101 (82.7%) | 6,101 (82.7%) | n/a | n/a | 0.93% |
| 43 continuing | +16 | 42,302 | 4,186 (56.8%) | 5,607 (76.0%) | 2,980 vs 4,668 (−1,688) | 4,401 vs 2,650 (+1,751) | 1.16% |
| 43 reversing | 0 | 41,885 | 5,322 (72.2%) | 5,322 (72.2%) | n/a | n/a | 1.15% |

Across both seeds, continuing translation redistributes occupancy from the vacated old ring band (`−1,673` and `−1,688` vs static in `initial_only`) into the newly visited ring band (`+1,868` and `+1,751` vs static in `current_only`). Reversing back to `+0y` restores most of the initial-ring occupation relative to continuing (`5,212` vs `3,699` in seed 42; `5,322` vs `4,186` in seed 43), while remaining below static (`−238` in seed 42; `−779` in seed 43). Seed 42 stays tightly concentrated on the ring with higher turnover (`2.69–2.78%`) and matches static ring occupancy closely (`+1.9%` in continuing), whereas seed 43 retains extensive background occupancy (`41.9k–43.2k` total, `0.93–1.16%` churn) and shows a larger moving-versus-static deficit in the ring (`−494` continuing, `−779` reversing). Sample-wise persistence and geometric redistribution do not establish continuous survival, organism locomotion, lineage tracking, adaptation, or superior behavior.

### Static spiral-food pilot

The [frozen static-spiral protocol](../results/week14/spiral_food_pilot_20261202/protocol.json) compares one predefined static **2.5-turn Archimedean spiral** (`center=[199.5, 199.5]`, `inner_radius=24.0`, `outer_radius=144.0`, arc length `1,326.25`, pitch `48.0`, implied thickness `5.52`, inter-coil gap `42.48`, bounds `x in [53, 322]`, `y in [89, 334]`, single 8-connected food component with 1 background component / zero closed holes) against the compatible static-ring references (`ring_seed42`, `ring_seed43` from `food_geometry_pilot_20261202`) across exploratory seeds **42 and 43** for 1,000 completed updates on the 400×400 CPU NEAT simulator. [Compatibility checks](../results/week14/spiral_food_pilot_20261202/ring_compatibility.json) verified bit-for-bit unchanged `ribbon`, `ring`, and `two_patches` reserves, identical `simulator_provenance` except the additive `experiments/coral_dev/resource_geometry.py` spiral handler, and identical effective configs aside from `env_options.resource_layout`, so **only `spiral_seed42` and `spiral_seed43`** executed serially (`seed 42` validated before `seed 43` launched). Both `ring` and `spiral` match exact `7,374`-cell food area, `294,956.1356315613` total initial capacity (`ff4e0f4f...` multiset hash), within-seed 50 NEAT controllers/RNG/non-food channels, `147,479.994833529` requested supply, and `7,367` active food cells remaining at update `1000`.

```bash
SPIRAL=.cache/reproduction/spiral_food_protocol
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TI_CPU_MAX_NUM_THREADS=1 MPLBACKEND=Agg \
  .venv-novelty/bin/python scripts/spiral_food_pilot.py prepare --output-dir "$SPIRAL" --raw-dir .cache/reproduction/spiral_food_raw
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TI_CPU_MAX_NUM_THREADS=1 MPLBACKEND=Agg \
  .venv-novelty/bin/python scripts/spiral_food_pilot.py run --output-dir "$SPIRAL"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TI_CPU_MAX_NUM_THREADS=1 MPLBACKEND=Agg \
  .venv-novelty/bin/python scripts/spiral_food_pilot.py analyze --output-dir "$SPIRAL"
```

Review the [seed-42 video](../results/week14/spiral_food_pilot_20261202/analysis/ring_vs_spiral_seed42.mp4), [seed-43 video](../results/week14/spiral_food_pilot_20261202/analysis/ring_vs_spiral_seed43.mp4), [endpoint gallery](../results/week14/spiral_food_pilot_20261202/analysis/endpoint_gallery.png), [seed-42 update 500 still](../results/week14/spiral_food_pilot_20261202/analysis/compare_seed42_0500.png), [seed-43 update 500 still](../results/week14/spiral_food_pilot_20261202/analysis/compare_seed43_0500.png), [trajectories](../results/week14/spiral_food_pilot_20261202/analysis/spiral_vs_ring_trajectories.png), and [concise metrics CSV](../results/week14/spiral_food_pilot_20261202/metrics_table.csv). Each `1280×1420` 5 fps MP4 places the solid orange 1-cell imposed food boundary on the top row and an identical-state **boundary-hidden view** on the bottom row at fixed shared RGB scales across all four runs (`trusted_kernel_max_error=0.0`). [Preflight checks](../results/week14/spiral_food_pilot_20261202/preflight_checks.json), [seed 42 validation](../results/week14/spiral_food_pilot_20261202/seed42_validation.json), [seed 43 validation](../results/week14/spiral_food_pilot_20261202/seed43_validation.json), and [independent checks](../results/week14/spiral_food_pilot_20261202/independent_checks.json) verified all 404 capture rows, 1,001 static-food reserve steps per run, full-frame MP4 decoding, and unchanged historical trees.

| Seed / layout | Endpoint occupied | In imposed food (7,374) | Outside food % | Concentration ratio | Annular gap 24..144 non-food % | Outer `r>144` % | Late churn % (501–1000) | Sample-wise persistent (500–1000) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 ring (reused) | 18,706 | 5,450 (73.9%) | 8.7% | 8.5× | 18.8% | 2.8% | 2.78% | 3,971 (65 in food) |
| 42 spiral | 21,511 | 4,211 (57.1%) | 11.3% | 5.0× | 23.4% | 4.2% | 2.73% | 4,069 (59 in food) |
| 43 ring (reused) | 43,219 | 6,101 (82.7%) | 24.3% | 3.4× | 31.0% | 20.4% | 0.93% | 29,173 (464 in food) |
| 43 spiral | 45,017 | 4,619 (62.6%) | 26.5% | 2.4× | 34.9% | 21.4% | 1.19% | 27,167 (438 in food) |

Both seeds concentrate occupation along the spiral (57.1% vs 11.3% outside in seed 42, 5.0×; 62.6% vs 26.5% in seed 43, 2.4×), keeping the spiral coils clearly visible even with the food boundary hidden, while occupying fewer own-food cells and more outside/gap cells than the compact ring (`+2,805` total in seed 42, `+1,798` in seed 43). In seed 42, dense thin diagonal/radial filaments protrude into and visibly bridge portions of the `42.5`-cell inter-coil gap (`23.4%` gap vs `4.2%` outer `r>144`) while high turnover (`2.73%` late churn) keeps exact cell-level persistence low inside food (`59` of `4,069` persistent cells at all 51 samples `500–1000`). In seed 43, a smoother bright blue halo traces the spiral with elevated diffuse annular gap (`34.9%`) and background (`21.4%`) occupation and lower churn (`1.19%`, `27,167` persistent cells). Higher outside occupation on the spiral reflects the longer peripheral perimeter adjacent to food rather than superior fitness, evolved maze navigation, or higher complexity.

### Mutation-control study

The [frozen mutation-control protocol](../results/week14/mutation_control_study_20261202/protocol.json) (plan [mutation_control_study.json](../configs/mutation_control_study.json)) runs on the NEAT CPU simulator at [headless_coral.py](../external/coralai/experiments/coral_dev/headless_coral.py) using `.venv` (no CLIP or visual scorer) and evaluates a 2×2 design crossing environment (`flat` vs. `patches`, `patch_param=8`) and mutation (`mutation_enabled=true` vs. `false`) across seeds **42–46** on a `100×100` grid for `1,000` completed updates (`20` serial CPU runs; predeclared late window: updates `501–1000`, sampled at checkpoints `550–1000`). Existing Oct 1 runs ([Week 6](../results/week6/README.md), [Week 7](../results/week7/entropy_by_run.csv), [Week 8](../results/week8/entropy_over_time/entropy_summary.csv)) could not be reused because they ran on older physics before `headless_coral.py` / `seed_empty`, sampled only `[0, 250, 500, 750, 1000]`, and contained zero mutation-disabled runs (`radiate_interval` was swept only down to `10` in [#4](../results/week8/issue4_radiate_interval/README.md)). Disabling mutation skips `DefaultGenome.mutate` while keeping spatial selection, NEAT `configure_crossover`, clonal/cell reproduction, radiation clearing (`radiate_interval=50`), empty-spot reseeding (`seed_empty=true`), and cleanup (`cleanup_interval=100`, `emergency_pop_cap=1000`) active, so `mut_off` is mutation-disabled rather than evolution-disabled. Opt-in `env_options={"weather_seed": seed}` isolates `PatchesEnvironment` weather RNG from mutation draws without changing default behavior. Because `flat` runs on a closed `20,000` E+I budget while `patches` periodically spawns nutrient patches (`5` spawns, `94,170–107,175` requested energy per seed), environment contrasts compare whole-environment regimes rather than equal total energy.

```bash
MUT=.cache/reproduction/mutation_control_protocol
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TI_CPU_MAX_NUM_THREADS=1 MPLBACKEND=Agg \
  .venv-novelty/bin/python scripts/mutation_control_study.py prepare --output-dir "$MUT" --raw-dir .cache/reproduction/mutation_control_raw
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TI_CPU_MAX_NUM_THREADS=1 MPLBACKEND=Agg \
  .venv-novelty/bin/python scripts/mutation_control_study.py run --output-dir "$MUT"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TI_CPU_MAX_NUM_THREADS=1 MPLBACKEND=Agg \
  .venv-novelty/bin/python scripts/mutation_control_study.py analyze --output-dir "$MUT"
```

Review the [per-seed summary CSV](../results/week14/mutation_control_study_20261202/per_seed_condition_metrics.csv), [summary figure](../results/week14/mutation_control_study_20261202/mutation_control_summary.png), and [paired contrasts JSON](../results/week14/mutation_control_study_20261202/analysis/condition_contrasts.json) (all reproducible offline from committed compact CSVs without local raw runs). Validation records ([preflight](../results/week14/mutation_control_study_20261202/preflight_checks.json), seeds [42](../results/week14/mutation_control_study_20261202/seed42_validation.json)–[46](../results/week14/mutation_control_study_20261202/seed46_validation.json), [independent checks](../results/week14/mutation_control_study_20261202/independent_checks.json), and [verification summary](../results/week14/mutation_control_study_20261202/verification.json)) confirmed bitwise identical initial 50 controllers, RNG states, and `initial_state.pt` across all four conditions per seed, bitwise identical patch `source_cells` / `cumulative_requested` schedules across all `5,005` `patches` rows (`mut_on` vs. `mut_off`), `0` novel node or connection alleles across all `210` `mut_off` checkpoints (vs. novel alleles in `10/10` `mut_on` runs), the diversity hierarchy (`controllers <= genotypes <= genome IDs <= alive cells`) on all `420` checkpoints, and unchanged historical trees. Raw checkpoints and 10-update state archives (`659 MiB` in `.cache/mutation_control_study_20261202`) stay local and ignored.

For **B**, redraw the summary directly from the three committed compact CSVs, without invoking the raw-dependent `analyze` stage:

```bash
MPLBACKEND=Agg .venv-novelty/bin/python - <<'PY'
import csv
from pathlib import Path
from scripts.mutation_control_study import plot_summary
source = Path('results/week14/mutation_control_study_20261202')
output = Path('.cache/reproduction/mutation_plot')
output.mkdir(parents=True, exist_ok=False)
def rows(name):
    with (source / name).open(newline='') as stream:
        data = list(csv.DictReader(stream))
    for row in data:
        for key, value in row.items():
            try: row[key] = float(value)
            except ValueError: pass
    return data
plot_summary(output, rows('per_seed_condition_metrics.csv'),
             rows('analysis/frame_metrics.csv'), rows('analysis/checkpoint_metrics.csv'))
PY
```

The `prepare/run/analyze` sequence above is **C** and requires full raw records or new simulations; this plot-only route does not revalidate their controller contents.

| Condition (`501–1000` mean ± SD, n=5) | Occupied cells | Living genome IDs | Distinct genotypes | Distinct controllers | Genome Shannon (bits) | Controller Shannon (bits) | Energy entropy (bits) | Infra entropy (bits) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `flat_mut_on` | `1,044.6 ± 625.7` | `30.16 ± 15.00` | `29.52 ± 14.25` | `29.16 ± 13.80` | `3.297 ± 1.003` | `3.274 ± 0.973` | `0.0081 ± 0.0076` | `1.086 ± 0.857` |
| `flat_mut_off` | `1,069.2 ± 701.6` | `27.48 ± 13.20` | `26.80 ± 12.80` | `26.58 ± 12.51` | `3.216 ± 0.951` | `3.202 ± 0.943` | `0.0108 ± 0.0108` | `1.088 ± 0.861` |
| `patches_mut_on` | `4,808.4 ± 1,635.4` | `26.60 ± 20.04` | `25.60 ± 19.51` | `24.50 ± 18.60` | `1.677 ± 0.946` | `1.661 ± 0.935` | `0.1463 ± 0.1959` | `1.350 ± 1.281` |
| `patches_mut_off` | `4,128.1 ± 1,996.8` | `21.46 ± 16.83` | `20.70 ± 16.52` | `20.34 ± 16.23` | `1.320 ± 1.009` | `1.313 ± 1.004` | `0.1507 ± 0.1510` | `1.400 ± 1.267` |

In `patches`, enabling mutation increases late-window controller Shannon entropy (`+0.348 ± 0.210` bits, positive in `5/5` seeds) and occupied population (`+680.2 ± 760.0` cells, `4/5` seeds; `seed 44` `-57.7`) while slightly lowering whole-grid infrastructure entropy (`-0.050 ± 0.041` bits, `0/5` seeds positive) and leaving `seed 45` `patches_mut_on` concentrated down to `2` living controllers (`0.020` bits vs. `5` / `0.597` bits in `patches_mut_off`) at update `1,000`. In `flat`, closed-budget population and diversity vary weakly across mutation (`-24.6 ± 136.9` cells, `2/5`; `+2.58 ± 4.19` distinct controllers, `3/5`; `+0.072 ± 0.208` controller bits, `3/5`), with `seed 45` nearly collapsing in both (`40` vs. `36` endpoint cells) and `seed 43` higher with mutation off (`1,813.9` vs. `1,574.7` cells). Across whole environments, `patches` supports much higher occupancy (`+3,763.8 ± 1,567.7` Mut ON, `+3,058.9 ± 1,863.4` Mut OFF, `5/5` seeds) and energy entropy (`5/5` Mut ON, `4/5` Mut OFF) but consistently lower genome/controller Shannon entropy (`-1.619 ± 0.787` and `-1.897 ± 0.640` bits, `0/5` positive) because dominant lineages sweep periodic patches. Because `configure_crossover` remains active without mutation, clonal/homologous crosses mint new genome IDs over identical controllers, confirming why distinct-controller counts avoid genome-ID inflation (`34` IDs vs. `30` distinct controllers in `patches_mut_off_seed46`).

### Remaining proposal gaps

- **Shared-study measurement scope**: The complete confirmation cohort now supports declared smoothed resource entropy, controller-content diversity and sampled content persistence. Unsmoothed entropy, ancestry, continuous survival, increasing complexity and behavioral diversity remain unsupported.

- **Held-out and confirmation seeds**: The dense reversal (`seed 42`) and static geometry / ring-motion / spiral (`seeds 42–43`) pilots remain exploratory, and `#47` event recording repeated only the existing evaluation seeds (`101/202/404`); fresh-seed confirmation remains unrun for those studies.
- **ASAL objective steering and renderer choice**: Issue `#37` temporal search improved on only `1/3` held-out seeds, genome screenshots vs. energy/infra/rotation renderers shift CLIP/SigLIP condition rankings, and no new search or objective redesign was performed.
- **Causal attribution in the 2×2 mutation control**: `patches` injects periodic spawns (`94.2k–107.2k` requested energy vs. a closed `20k` budget in `flat`), and `mutation_enabled=false` retains NEAT `configure_crossover`, selection, radiation clearing, and reseeding; separating energy-budget vs. patch-geometry effects and selection/crossover vs. pure no-evolution persistence (plus true lineage tracking) remains open.
- **Cross-simulator equivalence**: The active NEAT CPU engine ([headless_coral.py](../external/coralai/experiments/coral_dev/headless_coral.py)) and separate JAX atlas substrate ([coralai_new.py](../substrates/coralai_new.py)) remain unaligned.

## Archived evidence and protocol

The original reports are archived **in place**, preserving paths, data and fingerprints: [exploratory report](../results/week14/food_movement_batch/report/report.md), [follow-up report](../results/week14/food_movement_followup/report/followup_report.md), [confirmation report](../results/week14/food_movement_followup/confirmation/report/report.md), and [rendering report](../results/week14/rendering_sensitivity/report.md). Use this guide for the current interpretation; the follow-up's direct genome-color explanation is superseded above. CSV/JSON and figures remain reproducibility evidence. Raw runs/checkpoints for these recent batches stay local and must be restored for full saved-state validation. Older tracked runs under `external/coralai/runs/` remain preserved.

### Reproduction inputs

**A: Inspect committed evidence.** The linked CSV/JSON, figures and videos work without raw runs or model weights. Some legacy raw runs are committed under `external/coralai/runs/`; recent raw directories described below are ignored. Default `verify_food_results.py` and `verify_trail_results.py` check the earlier Week 13 movement/reversal and trail/pilot compact evidence without simulation or inference; they do not verify every indexed study. Their optional raw/decode modes have additional inputs.

**B: Reanalyze compact committed inputs.** `analyze_novelty_sampling.py` uses the committed #37 embeddings, scores and search records. The mutation summary can be plotted from committed CSVs using the example in its section. The identified JAX gallery can be copied to a fresh directory and exported without inference, as shown below. These routes do not repeat the original state-level measurements. Paired-seed tables in other result families can be inspected directly; they do not supply missing states or controller registries.

**C: Recompute from raw data, rescore or rerun.** The full food-batch analyzer needs per-run states, checkpoints and event/resource logs. The follow-up and rendering-sensitivity analyzers also enforce whole historical-tree fingerprints, including excluded raw files/logs, so their full commands do not work from compact Git files alone. Restore the identified original trees before using those commands; do not bypass the checks. Geometry, ring and spiral re-rendering needs the recorded `visual_states` and raw logs under their protocol's `.cache/` paths. Mutation validation needs raw states and complete controller checkpoints. Same-execution temporal/event validation needs the original #37 captures or separate event recordings, plus matching historical contract code. Shared-study secondary recomputation needs the identified raw states, timestamped controller mappings and registries. The workbench demo's raw source executions are identified above.

New simulations/searches need the recorded configurations and runtime dependencies; exact historical reproduction also needs the source snapshots/patches named in each protocol. Shared-study collection requires its recorded committed source. CLIP-backed scoring/search needs pinned model assets; historical CLIP/SigLIP rescoring needs its separately recorded environments and weights. Video rendering needs FFmpeg/ffprobe. New current-code runs produce new evidence and may follow different trajectories. Existing committed summaries remain the inspection route when external inputs are unavailable.

### Experiment index

In reproduction commands, set `REPRO=.cache/reproduction` and use a new destination for each invocation. **Simulation/search commands below launch new experiments; analysis/export commands read saved records.** Exact archived reproduction also requires the recorded source revision/patches and dependencies; current-code reproduction preserves the design but does not promise bitwise trajectories.

| Experiment | Result location | Configuration / seeds | Renderer | Summary CSV | Key figures | Reproduction command |
| --- | --- | --- | --- | --- | --- | --- |
| Shared three-mode secondary measurements | [secondary analysis](../results/week14/shared_three_mode_secondary_20261206/) | [Frozen post-study specification](../configs/shared_three_mode/secondary_measurements.json); all 48 confirmation executions, seeds 610001–610003, two execution replicates | Saved resource tensors and controller contents; no image inference | [Paired seeds](../results/week14/shared_three_mode_secondary_20261206/paired_seeds.csv), [coverage](../results/week14/shared_three_mode_secondary_20261206/coverage.json) | [Controller/persistence](../results/week14/shared_three_mode_secondary_20261206/controller_persistence.png), [entropy sensitivity](../results/week14/shared_three_mode_secondary_20261206/resource_sensitivity.png) | Raw-state analysis (C): `.venv-novelty/bin/python -m scripts.coralai_secondary --output-dir "$REPRO/secondary"`; verification: `-m scripts.verify_coralai_secondary --analysis-dir "$REPRO/secondary"` |
| Supervised search #31 | [issue31_patches](../results/week12/issue31_patches/) | [default](../configs/coralai_supervised.default.json), [search](../configs/coralai_supervised.search.json); search 42/7/13/21/99, held-out 101/202/303 | Genome screenshots, then CLIP/prompt | [candidates](../results/week12/issue31_patches/candidates.csv), [held-out](../results/week12/issue31_patches/heldout_check/comparison.csv) | CSV evidence; no committed summary figure | Search: `.venv-novelty/bin/python main_opt.py --substrate coralai --coralai_config configs/coralai_supervised.default.json --coralai_search_config configs/coralai_supervised.search.json --seed 0 --pop_size 6 --n_iters 5 --sigma 0.1 --save_dir "$REPRO/supervised"` |
| Temporal search #37 | [issue37_novelty_multiseed](../results/week12/issue37_novelty_multiseed/) | [dynamic](../configs/dynamic_energy_demo/dynamic.json), [multi-seed plan](../configs/asal_novelty_pilot/search_multiseed.json); search 303/7/13, held-out 101/202/404 | Binary occupancy; ten completed updates 20–200 | [comparison](../results/week12/issue37_novelty_multiseed/comparison.csv), [held-out](../results/week12/issue37_novelty_multiseed/heldout/comparison.csv) | [trajectory](../results/week12/issue37_novelty_multiseed/trajectory.png), [animation](../results/week12/issue37_novelty_multiseed/comparison.gif) | Search: `.venv-novelty/bin/python main_opt.py --substrate coralai --coralai_objective temporal_novelty_multiseed --coralai_config configs/dynamic_energy_demo/dynamic.json --coralai_search_config configs/asal_novelty_pilot/search_multiseed.json --coralai_fresh_references --coef_prompt 0 --coef_oe 1 --time_sampling 10 --seed 17 --pop_size 8 --n_iters 8 --sigma 0.25 --save_dir "$REPRO/temporal"` |
| Speed / reversal controls | [speed](../results/week13/food_movement_comparison/seed42_20261118/), [reversal](../results/week13/food_direction_change/seed42_20261118/) | [speed configs](../configs/food_movement_comparison/), [reversal configs](../configs/food_direction_change/); seed 42 | Saved genome RGB and occupancy/mask measurements | [speed](../results/week13/food_movement_comparison/seed42_20261118/comparison.csv), [reversal](../results/week13/food_direction_change/seed42_20261118/comparison.csv) | [speed trajectories](../results/week13/food_movement_comparison/seed42_20261118/trajectories.png), [reversal trajectories](../results/week13/food_direction_change/seed42_20261118/trajectories.png) | Simulations: `.venv-novelty/bin/python scripts/compare_food_movement.py --output-dir "$REPRO/speed"`; then `.venv-novelty/bin/python scripts/compare_food_direction.py --reference-dir "$REPRO/speed" --output-dir "$REPRO/reversal"` |
| Dense reversal visualization | [dense_food_reversal_20261202](../results/week14/dense_food_reversal_20261202/) | Original continuing/reversing configs; seed 42; 1,000 updates; [protocol](../results/week14/dense_food_reversal_20261202/protocol.json) | Occupied E/I/rotation, fixed shared scales; reserve outline | [ROI endpoints](../results/week14/dense_food_reversal_20261202/closeup_endpoint_measurements.csv), [paired states](../results/week14/dense_food_reversal_20261202/paired_states.csv) | [Close-up MP4](../results/week14/dense_food_reversal_20261202/closeup_450_800.mp4), [overview MP4](../results/week14/dense_food_reversal_20261202/full_world_0_1000.mp4) | Saved-data rendering: `.venv-novelty/bin/python scripts/dense_food_reversal.py render --recording-dir .cache/dense_food_reversal_20261202 --output-dir "$REPRO/dense_reversal"`; bounded recording command above |
| Static geometry pilot | [food_geometry_pilot_20261202](../results/week14/food_geometry_pilot_20261202/) | [Frozen configurations/protocol](../results/week14/food_geometry_pilot_20261202/protocol.json); ribbon/ring/two patches × exploratory 42/43; 1,000 updates | Occupied E/I/rotation, fixed scales across six; imposed food boundary | [Six-row metrics](../results/week14/food_geometry_pilot_20261202/metrics_table.csv), [complete summaries](../results/week14/food_geometry_pilot_20261202/analysis/summary.csv) | [Seed42](../results/week14/food_geometry_pilot_20261202/analysis/geometry_seed42.mp4), [seed43](../results/week14/food_geometry_pilot_20261202/analysis/geometry_seed43.mp4), [endpoints](../results/week14/food_geometry_pilot_20261202/analysis/endpoint_gallery.png) | `scripts/food_geometry_pilot.py prepare/run/analyze`; exact bounded and read-only commands above; [six-run wrapper](../results/week14/food_geometry_pilot_20261202/reproduce.sh) |
| Ring-motion pilot | [ring_motion_pilot_20261202](../results/week14/ring_motion_pilot_20261202/) | [Frozen protocol](../results/week14/ring_motion_pilot_20261202/protocol.json); static (reused)/continuing/reversing ring × seeds 42/43; 1,000 updates | Occupied E/I/rotation, shared scales across six; dashed gray initial / orange current ring | [Paired landmarks](../results/week14/ring_motion_pilot_20261202/paired_metrics.csv), [six-row summary](../results/week14/ring_motion_pilot_20261202/metrics_table.csv) | [Overview 42](../results/week14/ring_motion_pilot_20261202/analysis/overview_seed42.mp4), [overview 43](../results/week14/ring_motion_pilot_20261202/analysis/overview_seed43.mp4), [close-up 42](../results/week14/ring_motion_pilot_20261202/analysis/closeup_seed42.mp4), [close-up 43](../results/week14/ring_motion_pilot_20261202/analysis/closeup_seed43.mp4), [trajectories](../results/week14/ring_motion_pilot_20261202/analysis/ring_motion_trajectories.png) | `scripts/ring_motion_pilot.py prepare/run/analyze`; [four-run wrapper](../results/week14/ring_motion_pilot_20261202/reproduce.sh) |
| Static spiral-food pilot | [spiral_food_pilot_20261202](../results/week14/spiral_food_pilot_20261202/) | [Frozen protocol](../results/week14/spiral_food_pilot_20261202/protocol.json); static 2.5-turn spiral vs reused ring × seeds 42/43; 1,000 updates | Occupied E/I/rotation, shared scales across four; dual boundary-shown / boundary-hidden panels | [Four-row metrics](../results/week14/spiral_food_pilot_20261202/metrics_table.csv), [common captures](../results/week14/spiral_food_pilot_20261202/analysis/common_capture_measurements.csv) | [Seed 42](../results/week14/spiral_food_pilot_20261202/analysis/ring_vs_spiral_seed42.mp4), [Seed 43](../results/week14/spiral_food_pilot_20261202/analysis/ring_vs_spiral_seed43.mp4), [endpoints](../results/week14/spiral_food_pilot_20261202/analysis/endpoint_gallery.png), [trajectories](../results/week14/spiral_food_pilot_20261202/analysis/spiral_vs_ring_trajectories.png) | `scripts/spiral_food_pilot.py prepare/run/analyze`; [two-run wrapper](../results/week14/spiral_food_pilot_20261202/reproduce.sh) |
| Mutation-control study | [mutation_control_study_20261202](../results/week14/mutation_control_study_20261202/) | [Plan](../configs/mutation_control_study.json), [frozen protocol](../results/week14/mutation_control_study_20261202/protocol.json); flat/patches × mut on/off × seeds 42–46; 100×100, 1,000 updates | Saved state/checkpoint diversity + whole-grid resource entropy; `per_seed_condition_metrics.csv` | [Per-seed table](../results/week14/mutation_control_study_20261202/per_seed_condition_metrics.csv), [contrasts JSON](../results/week14/mutation_control_study_20261202/analysis/condition_contrasts.json) | [Summary figure](../results/week14/mutation_control_study_20261202/mutation_control_summary.png) | `scripts/mutation_control_study.py prepare/run/analyze`; [wrapper](../results/week14/mutation_control_study_20261202/reproduce.sh) |
| Food exploration, 20 runs | [food_movement_batch](../results/week14/food_movement_batch/) | [protocol/configs](../configs/food_movement_batch/), [manifest](../results/week14/food_movement_batch/batch_manifest.json); four conditions × 1101–1105 | Historical rotation RGB; occupancy measurements | [paired summary](../results/week14/food_movement_batch/report/paired_summary.csv) | [trajectories](../results/week14/food_movement_batch/report/trajectories.png), [matched occupancy](../results/week14/food_movement_batch/report/matched_updates_occupancy.png) | Raw-run analysis (C): `.venv-novelty/bin/python scripts/analyze_food_movement_batch.py --batch-dir results/week14/food_movement_batch --output-dir "$REPRO/exploratory_report"` |
| Food confirmation, 10 runs | [confirmation](../results/week14/food_movement_followup/confirmation/), [combined analysis](../results/week14/food_movement_followup/report/) | [frozen protocol](../results/week14/food_movement_followup/protocol.json), [manifest](../results/week14/food_movement_followup/confirmation/batch_manifest.json); fixed/faster × 1106–1110 | Same historical rotation RGB; cohorts remain separate | [per-seed pairs](../results/week14/food_movement_followup/report/followup_per_seed_pairs.csv) | [cohort comparison](../results/week14/food_movement_followup/report/exploratory_vs_confirmation.png), [image/ecosystem comparison](../results/week14/food_movement_followup/report/vision_vs_ecosystem.png) | Historical-tree analysis (C): `.venv-novelty/bin/python scripts/analyze_food_movement_followup.py --output-dir "$REPRO/followup_report"` |
| Rendering sensitivity | [rendering_sensitivity](../results/week14/rendering_sensitivity/) | [protocol](../results/week14/rendering_sensitivity/protocol.json), [mappings](../results/week14/rendering_sensitivity/mappings.json), [frame hashes](../results/week14/rendering_sensitivity/frames.json); the same 30 runs / 600 scored states | Rotation control versus genome screenshot relabeling | [paired effects](../results/week14/rendering_sensitivity/faster_fixed_pairs.csv), [rank changes](../results/week14/rendering_sensitivity/condition_rank_changes.csv) | [sensitivity](../results/week14/rendering_sensitivity/sensitivity.png), [gallery](../results/week14/rendering_sensitivity/representative_gallery.png) | Historical-tree analysis (C): `.venv-novelty/bin/python scripts/analyze_rendering_sensitivity.py --input-dir results/week14/rendering_sensitivity --output-dir "$REPRO/rendering_analysis"` |
| #47 sampling reliability | [issue47_sampling](../results/week14/issue47_sampling/) | Saved #37 candidates; 45 unique configurations from 64 proposals, seeds 303/7/13 | Saved occupancy-view CLIP embeddings | [score comparisons](../results/week14/issue47_sampling/scores_compared.csv) | [seed agreement](../results/week14/issue47_sampling/seed_agreement.png) | Compact analysis (B): `.venv-novelty/bin/python scripts/analyze_novelty_sampling.py --results-dir results/week12/issue37_novelty_multiseed --output-dir "$REPRO/sampling"`; corrected null interpretation above |
| #47 direct change | [exploratory](../results/week14/issue47_direct_change/exploratory/), [confirmation](../results/week14/issue47_direct_change/confirmation/) | Original batch manifests; 1101–1105 and 1106–1110, separately | Cell events and raw occupancy; no image model | [exploratory](../results/week14/issue47_direct_change/exploratory/paired_summary.csv), [confirmation](../results/week14/issue47_direct_change/confirmation/paired_summary.csv) | [exploratory churn](../results/week14/issue47_direct_change/exploratory/churn_over_time.png), [confirmation churn](../results/week14/issue47_direct_change/confirmation/churn_over_time.png) | Raw-event/state analysis (C): `.venv-novelty/bin/python scripts/measure_behavior_change.py --batch-dir results/week14/food_movement_batch --output-dir "$REPRO/direct_exploratory"`; separately repeat with batch `results/week14/food_movement_followup/confirmation` and output `"$REPRO/direct_confirmation"` |
| #47 same-execution validation | [issue47_same_world](../results/week14/issue47_same_world/) | All 202 #37 executions; source `cfd00c2`; same seeds/configurations above; [fingerprints](../results/week14/issue47_same_world/fingerprints.json) | Unchanged occupancy → pinned CLIP; synthetic controls labeled separately | [paired executions](../results/week14/issue47_same_world/executions.csv), [rankings](../results/week14/issue47_same_world/rankings.csv), [coverage](../results/week14/issue47_same_world/coverage.csv) | [comparison](../results/week14/issue47_same_world/comparison.png), [controls](../results/week14/issue47_same_world/controls.png) | Raw-state validation plus model inference (C): `.venv-novelty/bin/python scripts/compare_temporal_direct.py --results-dir results/week12/issue37_novelty_multiseed --output-dir "$REPRO/same_world" --score-controls` |
| #47 bounded event recording | [issue47_event_recording](../results/week14/issue47_event_recording/) | [Protocol/configs](../results/week14/issue47_event_recording/protocol.json); fresh hand/selected × 101/202/404; 200 updates, same original horizon | Unchanged occupancy → pinned CLIP; full cell-event counters | [Paired seeds](../results/week14/issue47_event_recording/analysis/paired_by_seed.csv), [executions](../results/week14/issue47_event_recording/analysis/executions.csv) | [Paired metrics](../results/week14/issue47_event_recording/analysis/paired_metrics.png), [intervals](../results/week14/issue47_event_recording/analysis/interval_diagnostics.png) | Raw-event analysis (C): `.venv-novelty/bin/python scripts/analyze_temporal_event_recording.py --recording-dir .cache/same_world_event_recording --protocol results/week14/issue47_event_recording/protocol.json --output-dir "$REPRO/event_analysis"`; serial recording command above launches exactly six simulations |
| Separate JAX atlas validation | [atlas_validation](../results/optional/atlas_validation/seed0_eval42_20261127/) | [settings](../configs/atlas_validation.json); optimizer seed 0, evaluation seed 42; 16 entries, 50 updates | JAX genome palette / infrastructure / energy / reserve RGB | No CSV; [gallery mapping](../results/optional/atlas_validation/seed0_eval42_20261127/gallery.json), `archive.npz`, `history.npz` | [gallery](../results/optional/atlas_validation/seed0_eval42_20261127/gallery_001.png) | Saved-image export (B), without inference: copy archive to a fresh directory as below, then `.venv-novelty/bin/python illumination_results/res.py --run_dir "$REPRO/atlas" --offline` |

Atlas export writes into its run directory. Protect the archived evidence by first making a fresh copy (copytree refuses an existing destination):

```bash
.venv-novelty/bin/python -c "import shutil; shutil.copytree('results/optional/atlas_validation/seed0_eval42_20261127', '$REPRO/atlas')"
.venv-novelty/bin/python illumination_results/res.py --run_dir "$REPRO/atlas" --offline
```

The [earlier one-seed temporal pilot](../results/week12/asal_novelty_pilot/seed303_452f3b2_20261111/) remains archived; use the indexed multi-seed workflow for continued development. The [optional feeding-cycle study](../optional/feeding_cycles/README.md) retains its separate scope and evidence.

The food-movement exploratory and confirmation batches used a 400×400 grid, 1,000 completed updates, captures/checkpoints every 50 including update 0, spread initialization, trail environment parameter 4, trail width 4, capacity 20, injection 0.02, infrastructure decay/defense 0, radiation interval 50, cleanup interval 100, genome cap 1000, and log interval 10. Execution was serial, headless, Taichi/Torch CPU with OMP/MKL/TI thread limits 1. The controller and all non-treatment settings are frozen in the manifests and source fingerprints.

| Food condition | Shift interval (updates) | Shift size (+y cells) | Reversal |
| --- | ---: | ---: | --- |
| fixed | 0 | 2 (unused) | none |
| slower | 250 | 2 | none |
| faster | 125 | 2 | none |
| slower_reverses | 250 | 2 | negative shifts after completed update 500 |

Occupancy means `state[0,13] >= 0`. Genome Shannon entropy is the distribution of living genome IDs, in bits; resource entropies use floor bins of width 1 over the whole grid. State and reserve masks use `(x,y)`. Image arrays transpose to `(row=y,column=x)`. Same-mask overlap evaluates both conditions in the **treatment's mask at the same completed update**, not their two different masks. Captures occur after the full update; the legacy `step_log.csv.step` corresponds to `completed_update = step + 1`. Radiation/cleanup retain their historical loop-index schedule. Matching seeds fixes initialization/settings; pre-shift bitwise equality is measured, not assumed (CPU atomic ordering can differ).

## Rendering and scoring

[scripts/coralai_rendering.py](../scripts/coralai_rendering.py) names the active saved-state displays. Future scoring metadata records their channels, normalization, quantization, orientation, dimensions and source hash. Existing artifacts retain their original metadata.

| Path | RGB channels | Normalization / dimensions |
| --- | --- | --- |
| `energy_infrastructure_rotation_max_v1` (historical 600-frame scoring) | 0 / 1 / 12: energy / infrastructure / rotation | Per channel `p/(max(p)+float32(1e-8))`; clip ×255 and truncate to uint8; 400×400 → RGB 224×224 LANCZOS, no overlays |
| `energy_infrastructure_genome_minmax_v1` (headless screenshots) | 0 / 1 / 13: energy / infrastructure / genome ID | Per-frame, per-channel min/max; constant plane zero; same uint8 truncation/orientation; native 400×400, then 224×224 LANCZOS only when scored |
| Legacy pilot [substrates/coralai.py](../substrates/coralai.py) | Energy/10, infrastructure/10, occupied mask ×0.25 | Fixed clipped scales, rounded uint8, 224×224 NEAREST; distinct from both Week 14 paths |

Both current RGB paths normalize across the full spatial plane including empty cells. Genome relabelings use copied display planes only, preserve negative IDs, and reuse each mapping within a cohort/seed across all conditions/times. The mapping union includes living IDs from updates 0–1000. This is a scalar blue intensity, not a categorical palette: per-frame extrema can change an ID's intensity over time. LANCZOS can spread blue differences into neighboring empty image pixels; raw empty pixels and red/green channels remain unchanged.

The prompt is exactly **`branching colonies`**, with no template. CLIP uses `openai/clip-vit-base-patch32@3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`, normalized cosine (`-ASAL target loss`); SigLIP uses `google/siglip-base-patch16-224@7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed`, raw `logits_per_image[:,0]` without sigmoid. CLIP loads RGB float32 /255 with its existing normalization; SigLIP uses the pinned slow processor (224 bicubic, rescale /255, mean/std 0.5), CPU float32 eager attention and text padding to 64. Keep these score scales separate. Average 20 snapshots at completed updates 50–1000 within each run; compare matched seeds, not independent frames.

Use [score_food_movement_followup_vision.py](../scripts/score_food_movement_followup_vision.py) for pinned two-model scoring. It checks cached weight hashes against the frozen protocol. Defaults use `.venv-novelty/bin/python` with `~/.cache/huggingface` for CLIP and `.venv-novelty/bin/python` with `data/model_cache/siglip-validation` for SigLIP; override paths explicitly when moving machines. Workers run offline. The older `score_food_movement_batch_vision.py` remains a compatibility entry point for optional single-model/occupancy runs and records unavailable models as skipped; it is not the pinned evidence pipeline. No new dependencies were added during cleanup.

## Reproduce analysis from saved evidence

The following full report commands are **C**, requiring the matching original raw runs or complete historical trees described under [Reproduction inputs](#reproduction-inputs). They are not fresh-checkout compact-only commands. Use the committed reports for **A**, or the sampling/plotting/archive-export routes for **B**.

```bash
.venv-novelty/bin/python scripts/analyze_food_movement_batch.py \
  --batch-dir results/week14/food_movement_batch --output-dir .cache/reproduction/exploratory_report
.venv-novelty/bin/python scripts/analyze_food_movement_followup.py \
  --output-dir .cache/reproduction/followup_report
.venv-novelty/bin/python scripts/analyze_rendering_sensitivity.py \
  --input-dir results/week14/rendering_sensitivity --output-dir .cache/reproduction/rendering_analysis
```

Choose new paths on subsequent invocations. The combined analyzer reads both saved cohorts and scoring directories by default; use its `--original-dir`, `--confirmation-dir` and corresponding `--*-vision-dir` flags for reproduced inputs. Analysis regenerates CSV/JSON and figures; the current interpretation lives in this guide. Markdown summaries are no longer regenerated. Post-hoc rendering analysis validates saved execution records against the frozen protocol/mappings/frame hashes and records subsequent source changes without treating analysis as rescoring.

## Reproduce scoring or simulations only when requested

Check `df -h .` before execution; allow about 0.244 GB per simulation (~4.9 GB for 20, ~2.4 GB for 10), plus reports/caches. Do not delete evidence to make space. Existing cached dependencies are preferred; recorded versions are in each batch's `requirements-used.txt` and [CPU requirements](../configs/food_movement_requirements.txt).

```bash
# Score saved states into a new directory, preserving prompt/models/preprocessing.
.venv-novelty/bin/python scripts/score_food_movement_followup_vision.py \
  --batch-dir results/week14/food_movement_batch --output-dir .cache/reproduction/exploratory_scores
.venv-novelty/bin/python scripts/score_food_movement_followup_vision.py \
  --batch-dir results/week14/food_movement_followup/confirmation --output-dir .cache/reproduction/confirmation_scores

# Rendering intervention: streams images; creates protocol before inference.
env MPLBACKEND=Agg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv-novelty/bin/python \
  scripts/score_rendering_sensitivity.py run --output-dir .cache/reproduction/rendering
.venv-novelty/bin/python scripts/analyze_rendering_sensitivity.py --input-dir .cache/reproduction/rendering --output-dir .cache/reproduction/rendering_analysis

# Future simulation reproductions, serial/headless CPU (not needed for analysis).
env -u DISPLAY -u WAYLAND_DISPLAY MPLBACKEND=Agg .venv-novelty/bin/python scripts/run_food_movement_batch.py \
  --output-dir .cache/reproduction/exploratory

env -u DISPLAY -u WAYLAND_DISPLAY MPLBACKEND=Agg .venv-novelty/bin/python scripts/run_food_movement_batch.py \
  --output-dir .cache/reproduction/confirmation --conditions fixed faster --seeds 1106 1107 1108 1109 1110
```

`--resume --output-dir <batch>` inherits the saved conditions, seeds, and recording schedule, skips verified completed runs, and archives interrupted attempts before restarting them from update 0. Add `--retry-failed` to retry failed runs; otherwise preserve them. Resume refuses changed simulator source/Python/package fingerprints or conditions; it retains initial provenance, dependency records, and patches. Trail **checkpoint restore** is unsupported because checkpoints omit food reserves; batch resume restarts a run rather than restoring its checkpoint. Scoring always refuses collisions, including with the deprecated `--force`. Analysis CLIs require a fresh output directory. Required session records follow [AGENTS.md](../external/coralai/AGENTS.md).

## Checks without simulations or model inference

```bash
env MPLBACKEND=Agg .venv-novelty/bin/python -m unittest \
  tests.test_food_movement_safety tests.test_rendering_sensitivity \
  tests.test_food_presentation tests.test_food_movement \
  tests.test_food_movement_batch.FoodMovementBatchTests.test_protocol_400_preflight_and_non_treatment_lock \
  tests.test_food_movement_batch.FoodMovementBatchTests.test_mask_outline_matches_rgb_and_occupancy_orientation \
  tests.test_food_movement_followup.FollowupTests.test_correlations_and_sign_counts \
  tests.test_food_movement_followup.FollowupTests.test_rank_agreements_keeps_clip_and_siglip_separate \
  tests.test_food_movement_followup.FollowupTests.test_tree_digest_detects_any_modification
```

Other batch/follow-up integration tests launch small simulations. CLIP device tests run separately in the CLIP environment (`python -m unittest tests.test_clip_devices`); they mock inference.

## Legacy pilot contract and validation

The [default config](../configs/coralai_pilot.default.json), [config schema](../schemas/coralai_pilot_config.schema.json), [result schema](../schemas/coralai_pilot_result.schema.json), and [format-only example](../examples/coralai_pilot_result.json) are authoritative for the older pilot interface. All fields are required and unknown fields rejected. Simulation fields select seed, shape, steps, environment, hardware, physics and recording; `evaluation` carries prompt/bin width and `output.root` selects a fresh run destination. Patch-specific defaults remain in the runner/schema, not duplicated here.

Each pilot `result.json` records effective config, success/failure, completed steps, relative artifact paths, provenance, optional CLIP/entropy evaluation, and structured errors. The runner saves a final checkpoint even when the interval is zero; evaluation starts null and runs separately. The [pilot validator](../scripts/validate_coralai_pilot.py) checks metadata, checkpoint presence without unpickling controllers, finite 14-channel states/integer IDs, completed-update/log alignment, exact rendered pixels, and entropy within 1e-9. `--baseline <result.json> --parameter <name>` rejects unrelated setting changes (except output.root), validates both runs, compares entropy/stored CLIP loss and provenance. Negative candidate-minus-baseline target loss means improved prompt alignment. These checks do not rerun simulations or CLIP. Legacy validation requires `jsonschema==4.23.0` in addition to Torch/NumPy/Pillow; the minimal batch environment does not include it. Preserve older checkpoint labels where loop-index timing differs.

```bash
.venv-novelty/bin/python scripts/validate_coralai_contract.py config configs/coralai_pilot.default.json
.venv-novelty/bin/python scripts/validate_coralai_contract.py result examples/coralai_pilot_result.json
# In an existing environment with jsonschema and Torch:
python -m unittest tests.test_coralai_contract tests.test_coralai_pilot_validation
# Replace RUN_ID and use a new output file:
.venv-novelty/bin/python scripts/validate_coralai_pilot.py data/raw/pilot/RUN_ID/result.json \
  --output .cache/reproduction/pilot_validation.json
```

Saved-file rendering/entropy tools are [substrates/coralai.py](../substrates/coralai.py), [score_entropy.py](../scripts/score_entropy.py), and [compare_entropy.py](../scripts/compare_entropy.py); [score_coralai.py](../scripts/score_coralai.py) requires the CLIP environment. See the preserved [Week 8 validation evidence](../results/week8/validation/README.md) for historical inputs and reports. For a future candidate comparison keep seed, horizon, grid, hardware, prompt and entropy bins fixed and change only the declared parameter.
