# Reproducing the layer-turn experiments

Run from the `CreativeGen-Challenge` root. The local run used Python with Torch 2.6.0+cu124, NumPy 2.1.3, SciPy 1.14.1, Pillow 11.2.1, Diffusers 0.33.1 and Transformers 4.51.3. Generation uses the FP16 SDXL base pinned in the JSON files. PyTorch must have access to a CUDA GPU. FFmpeg with libx264 is required for video output. The renderer itself runs on the CPU.

## Nocturne from three SDXL seeds

```powershell
$env:HF_HOME = (Resolve-Path '.venv/huggingface').Path
$env:HF_HUB_OFFLINE = '1'
.\.venv\Scripts\python.exe experiments/09-layer-shadows/replay_nocturne.py runs/e09-layer-shadows/another-nocturne --movie --size 1280 720
```

Use any Python environment with the dependencies above. Add `--archive` to read the three supplied PNGs and run only CPU fitting and rendering. Remove `--movie` to render the eight held poses without the camera approach or the full clip. The default canvas is 1920×1080. `nocturne-replay.json` stores the original 9179, 9206 and 9230 input digests, chosen move sequence and expected arrays. This replay reconstructs the selected fit after selection. For the earlier wider sweep see the `full-night/search.json` report.

The archived-input and regenerated-input runs verified the four arrays in each of the fitting, pruning and final geometry stages. The regenerated run also rendered every motion frame and verified that the two lossless frames at the camera cut were identical. The input files and fit use the same local SDXL environment. KCLOUD was unavailable during this run.

For a direct CPU-only re-render of archived final geometry:

```powershell
.\.venv\Scripts\python.exe experiments/09-layer-shadows/render.py runs/e09-layer-shadows/clear-set/full-night/connected/branched-2.npz runs/e09-layer-shadows/nocturne-held-poses --size 1280 720 --signed --smooth .63 --protect-thin --clearance .11 --penumbra .29 --style gallery --tight
```

The oblique two-turn study used a fixed 20° yaw and 14° pitch. To recreate its selected dark-shadow camera setup use `render.py` on `runs/e09-layer-shadows/two-turn/oblique-night/connected/solid.npz` with `--signed --smooth .45 --protect-thin --clearance .11 --style gallery --tight --penumbra .29 --tilt 20 14`. That file stores both the orthogonal and the trained directional masks.

The companion Nocturne source archive includes every input and selected geometry for the draft's four rendered comparison rows. Verify the masks with `python experiments/09-layer-shadows/replay_studies.py study-replay`. To repeat the separate controlled SDXL experiment from pure noise, run `python experiments/09-layer-shadows/from_noise.py runs/e09-layer-shadows/metamorphosis/smooth-closed-cycle/smooth-1.npz bloom-replay --cases 6 --resolution 512 --steps 28 --strength .64` with the CUDA SDXL environment. It generates 72 images and records the three arms and six matched seeds. `audit_rig.py` provides the signed-surface clearance check independently of the discrete turn audit.

## From three seeds to the marine film

```powershell
$env:HF_HOME = (Resolve-Path '.venv/huggingface').Path
$env:HF_HUB_OFFLINE = '1'
.\.venv\Scripts\python.exe experiments/09-layer-shadows/replay.py runs/e09-layer-shadows/another-replay --movie --deterministic
```

Add `--tide` to repeat the projected-outline cleanup and cast the selected three-color film with the refined sculpture. This repeats the recorded launch recipe. The archived geometry remains the reference for pixel-exact re-rendering.

The two environment settings use the local Hugging Face cache. For a machine with network access and no cache, leave offline mode disabled and let the pinned model download. Use a distinct run directory. The launcher generates boat 8103, wave 8175 and whale 8185 using their original settings, normalizes the silhouettes, repeats the selected geometry fit, and writes a video, a render audit and a replay report. `replay.json` records the selected route and input references. This path repeats the selected result after selection. Each individual generator JSON and the search scripts can also recreate the wider candidate pools.

In the first local replay, all three generated PNGs matched byte for byte. The wall masks at all three named poses and across all 64 depth combinations also matched. CUDA scatter addition gave a 17-voxel symmetric difference in the 5,803-voxel historical mesh, and the MP4 file has a different hash. Two repeated fits with deterministic CUDA enabled agreed exactly in all four saved arrays. KCLOUD has yet to be tested for this work.

## Physical Tides turntable

Use the archived indigo variant under `polish-tides/retouched/compact.npz`. The first command renders a fixed camera and fixed light over 64 stops and 192 reversible paths. The second command measures the shadow changes, and the last checks the forward and backward controls with Node. All files work offline.

```powershell
$result = 'runs/e09-layer-shadows'
$variant = "$result/polish-tides/retouched/compact.npz"
$camera = 'experiments/09-layer-shadows/turntable-camera.json'
$turntable = "$result/turntable-reproduced"
.\.venv\Scripts\python.exe experiments/09-layer-shadows/render_turntable.py $variant $turntable --framing $camera
.\.venv\Scripts\python.exe experiments/09-layer-shadows/audit_turntable.py $variant $turntable $camera
node experiments/09-layer-shadows/verify_turntable.cjs $turntable
```

To recreate the two material toggles at each angle, keep the same camera and use the calibrated absorption coefficients for the second render. The comparison checks static projections, exact transition endpoints and the decoded images before enabling the material switch.

```powershell
.\.venv\Scripts\python.exe experiments/09-layer-shadows/render_turntable.py $variant "$turntable/color" --framing $camera --pigments "$result/polish-tides/colored-transmission/calibrated.json"
.\.venv\Scripts\python.exe experiments/09-layer-shadows/compare_turntable_material.py $turntable
node experiments/09-layer-shadows/verify_turntable.cjs $turntable
```

To regenerate the current 12.558-second indigo film from the three original seeds, run `replay_tides_indigo.py` with a fresh output folder and `--movie`. Add `--archive` to use the supplied source PNGs with CPU geometry and rendering. The archived and regenerated 960×540 tests each matched 24 stored arrays and the three wall measurements. The reference photograph, geometry and settings are independent of the output size.

The browser applies a wider set of quarter turns in `spatial-view.html`. The exported geometry stays fixed in GPU memory while the orientation of each occupied slot changes. Use `package_spatial_view.py $variant $camera "$turntable/spatial-view.html"` to recreate it. `verify_spatial_view.cjs` checks the packed geometry, forward and reverse position math, and all 18 initial controls. The browser renderer requires WebGL 2.

## Three-dimensional diffusion study

`train_volumes.py` learns to reconstruct voxel volumes from three images and one directional light. Training data are procedurally authored volumes unless a mask bank is explicitly supplied. Copying the output of the reference `--grid 39 --width 20 --batch 20 --steps 9800 --log-every 700 --validation 64 --seed 14587` run preserves its checkpoint and schedule. Set `--physics 0` for the volume-only objective or `--physics .145` to add the light loss. Use `check_volumes.py` with the same seeds and the marine and nocturnal two-turn configurations to compare a generated volume with geometric controls. `posterior_volumes.py` compares four guidance strengths at inference. Actual mesh render tools use the signed relief or `--solid-slabs` mode.

## CPU render from an archived pose

```powershell
.\.venv\Scripts\python.exe experiments/09-layer-shadows/render.py runs/e09-layer-shadows/reinforced/marine/short-clean.npz runs/e09-layer-shadows/re-render --size 1600 900 --smooth .46 --clearance .14 --style kiln --movie
.\.venv\Scripts\python.exe experiments/09-layer-shadows/audit_layers.py runs/e09-layer-shadows/reinforced/marine/short-clean.npz runs/e09-layer-shadows/re-audit
```

The archived geometry for the newer color film is `runs/e09-layer-shadows/ray-repair/refined.npz`. Use the following parameters with `render.py` to reproduce that film.

```powershell
.\.venv\Scripts\python.exe experiments/09-layer-shadows/render.py runs/e09-layer-shadows/ray-repair/refined.npz runs/e09-layer-shadows/re-render-color --size 1920 1080 --style glass --smooth .31 --clearance .11 --signed --penumbra .28 --tilt .75 .65 --movie
```

Keep each geometry `.npz` beside its same-named `.json`. For an orbital study whose layers turn only around the light axis, `--continuous --smooth .24 --style beam` selects the curved relief renderer. The render report compares the light-buffer mask against the grid shadow and generated target independently.

## Recreate the 64-pose display and inspect the source

[Run results and visual comparisons](../../runs/e09-layer-shadows/RESULT.md) link the rendered files and data. `search.py` contains the discrete layer permutation and ray projection. `sequence_search.py` searches mixed-axis sequences. `orbit_search.py` and `orbit4.py` search two-turn and four-turn depth-axis sequences. `audit_layers.py` checks invariances and attributes visible pixels to each layer. `render.py` imports the deterministic triangle rasterizer from E04, which also imports the E01 mask helpers and the E02 voxel-mesh module.

## Reef and Tides

The selected carved volume and camera are stored beside the visual comparison. The local CPU render uses the same fixed wall and optics throughout its 273 frames. The optional second score independently reconstructs each camera-independent wall mask before mapping the moving contour to sound.

```powershell
$r = 'runs/e09-layer-shadows/polish-tides'
$shape = "$r/carved/mended-cutback/outer-shell.npz"
$camera = "$r/perspective-camera/camera-1.json"
$film = "$r/reproduced-reef"
.\.venv\Scripts\python.exe experiments/09-layer-shadows/cinematic_take.py $shape $camera $film --size 1920 1080 --clearance .055 --cavity .48
.\.venv\Scripts\python.exe experiments/09-layer-shadows/shadow_score.py $shape "$film/REEF_AND_TIDES.mp4" "$film/cinematic.json" "$film/score"
```

## Currents

The archived shape has three independently rotating parts along one depth axis. The continuous fields are stored in `slab_fields` inside the NPZ. `swept_currents.py` can regenerate those fields from the selected 2D curves and the two archived SDXL cutouts. The hand-designed rear taper in this version uses an analytic profile.

```powershell
$r = 'runs/e09-layer-shadows'
$c = "$r/currents"
.\.venv\Scripts\python.exe experiments/09-layer-shadows/swept_currents.py "$c/sdxl/current-1.npz" "$r/garden/raw" "$c/reproduced/rounded.npz"
.\.venv\Scripts\python.exe experiments/09-layer-shadows/current_study.py cast "$c/reproduced/rounded.npz" "$c/wide-camera.json" "$c/reproduced/wall" --environment plaster
.\.venv\Scripts\python.exe experiments/09-layer-shadows/assembly_clip.py "$c/reproduced/rounded.npz" "$c/reproduced/shaft" --size 1280 720 --tilt 8.2 3.1 --intro 39 --clearance .082 --short-shaft --environment plaster --timing tour --turn-limit 3
.\.venv\Scripts\python.exe experiments/09-layer-shadows/atlas.py "$c/reproduced/rounded.npz" "$c/reproduced/turn-three-layers.html" --solid-slabs --smooth .62 --clearance .082 --style gallery --tilt 8.2 3.1 --framing "$c/wide-camera.json" --protect-thin --environment plaster
node experiments/09-layer-shadows/verify_atlas.cjs "$c/reproduced/turn-three-layers.html"
```

`rear_fan.py` replaces the original rear hook with an apertured volume and retains both front parts. The selected `fan-2/fan.npz` has the initial quarter phases bundled in its JSON for `mounted_fan.py`. `fold_study.py` changes the receiver surface and solves the first ray intersection against both wall planes.

The 49×49 learned-layer study is defined in `train_currents.py`. `bank` produces the procedural curve dataset and `train` runs a conditional diffusion network. The optional `--physics 0` uses the same architecture with the shadow loss removed. `test` measures observed and unobserved poses and an equal-area geometric control. `choose_shadow_views.py` uses the two possible directions of a single legal quarter turn on each layer to select another observation. The training and independent inference commands use local CUDA.

## Closed paths and generated alternatives

The Reef tour uses the same mesh as the short film. It visits 64 held positions along a closed route around all three axes. The saved route is independent of the renderer. The rig check measures clearance over every turn, and the 64 images are rendered under one fixed lamp.

```powershell
$r = 'runs/e09-layer-shadows/polish-tides'
$shape = "$r/carved/mended-cutback/outer-shell.npz"
$camera = "$r/perspective-camera/camera-1.json"
$tour = "$r/carved/closed-64-free"
.\.venv\Scripts\python.exe experiments/09-layer-shadows/audit_rig.py $shape "$r/reproduced/rig.json" --route "$tour/64-turns.json" --smooth .62 --clearance .055 --protect-thin
.\.venv\Scripts\python.exe experiments/09-layer-shadows/mixed_tour.py $shape $camera "$tour/64-turns.json" "$r/reproduced/tour.html"
node experiments/09-layer-shadows/verify_mixed_tour.cjs "$r/reproduced/tour.html"
```

`closed_reef.py --free --attempts 256 --seed 875421 --film` searches for a loop from the same shape and camera. For Same Shadows, `mixed_shape_series.py` samples the saved 3D diffusion models with the recorded seeds and repairs the chosen volumes against three projected masks. `shadow_twins.py` compares the volumes after identical turns. Its measured meshes retain the same known views to within .990 IoU.

## Currents on two walls and under a nearby source

```powershell
$c = 'runs/e09-layer-shadows/currents'
$f = "$c/rear-fan/fan-2"
.\.venv\Scripts\python.exe experiments/09-layer-shadows/assembly_clip.py "$f/choreography/choreographed.npz" "$c/reproduced/folded-loop" --size 1600 900 --short-shaft --environment plaster --timing tour --intro 39 --tilt 8.2 3.1 --clearance .082 --fold-degrees -31
.\.venv\Scripts\python.exe experiments/09-layer-shadows/led_mount_tolerance.py "$f/fan.npz" "$c/wide-camera.json" "$c/reproduced/led" --design 3.25 --millimeters 1.6
.\.venv\Scripts\python.exe experiments/09-layer-shadows/front_mount.py "$f/fan.npz" "$c/wide-camera.json" "$c/reproduced/front-mount"
```

The LED simulation samples 13 emitter positions. The angled rod extends from the front axle toward the lamp, along an incident ray. The fixture study compares this direction with a coaxial extension across all 64 poses. The CAD dimensions and optical checks are simulation outputs. The off-camera fixture and real assembly have yet to be built.

The study of intermediate angles uses `continuous_currents.py`. `mesh_shadow_benchmark.py` evaluates the same inverse model using triangle-rasterized volumes under parallel light, tilted light and a finite emitter. Its saved observation array allows the `compare` step to run independently of the CPU raster pass. Both methods in the geometric comparison receive the same calibrated optical positions and material area.
