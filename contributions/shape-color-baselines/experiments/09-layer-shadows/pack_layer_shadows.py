"""Package the two current works and their local reproduction inputs."""

import argparse
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile

from pack_tides import collect
from search import ROOT


AREA=Path('runs/e09-layer-shadows')

INDEX='''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Layer Shadows</title>
<style>
  :root { color-scheme:light; color:#202e31; background:#f2eee4; font:16px system-ui,sans-serif; }
  main { max-width:1050px; margin:auto; padding:clamp(16px,5vw,55px); }
  h1,h2 { font-family:Georgia,serif; font-weight:400; margin:0 0 .32em; }
  h1 { font-size:clamp(38px,8vw,100px); letter-spacing:-.04em; }
  h2 { font-size:clamp(24px,5vw,48px); }
  video { display:block; width:100%; background:#1a2729; border:1px solid #5e716b; aspect-ratio:16/9; }
  p { max-width:56ch; line-height:1.62; }
  a { color:#255b5d; text-underline-offset:4px; }
  nav { display:flex; column-gap:17px; row-gap:8px; flex-wrap:wrap; margin:17px 0 24px; }
  section { margin-bottom:47px; }
</style>
<main>
  <h1>Layer Shadows</h1>
  <nav aria-label="Review documents">
    <a href="review-draft/Team_07_Layer_Shadows_Review.pdf">Four-page review</a>
    <a href="review-draft/Layer_Shadows_Poster_Review.pdf">Poster artwork</a>
    <a href="RESULT.md">Review results</a>
    <a href="../../experiments/09-layer-shadows/REPRO.md">Local reproduction</a>
      <a href="recognition/reef-round/PROMPTS.md">Viewer study materials</a>
  </nav>
  <nav aria-label="Short film">
    <a href="review-reel/LAYER_SHADOWS.mp4">Watch both works in 20 seconds</a>
    <a href="review-draft/Layer_Shadows_Exhibition.pdf">Exhibition poster</a>
  </nav>
  <section>
    <h2>Reef and Tides</h2>
    <p>Seven quarter turns carry a carved sculpture through a sailboat, a breaking wave and a whale.</p>
    <video controls preload="metadata" poster="polish-tides/carved/reef-final-candidate/hold-3-21.png">
      <source src="polish-tides/carved/reef-final-candidate/REEF_AND_TIDES.mp4" type="video/mp4">
    </video>
    <nav aria-label="Reef evidence">
      <a href="polish-tides/carved/reef-final-candidate/wall-score/REEF_WALL_SCORE.mp4">Score driven by the wall shadow</a>
      <a href="polish-tides/carved/reef-spatial/turn-all-axes.html">Turn the sculpture on all three axes</a>
      <a href="polish-tides/carved/closed-64-free/tour.html">Step through 64 poses</a>
      <a href="polish-tides/carved/closed-64-free/REEF_64_TURNS.mp4">Watch the 64-turn loop</a>
      <a href="polish-tides/carved/reef-final-candidate/REEF_AND_TIDES.glb">Download the animated Reef sculpture</a>
      <a href="polish-tides/carved/closed-64-free/REEF_64_TURNS.glb">Download the entire 64-turn sculpture sequence</a>
      <a href="polish-tides/layer-attribution/layer-cast.jpg">How the individual layers combine</a>
    </nav>
  </section>
  <section>
    <h2>Currents</h2>
    <p>Three curved parts come together on one shaft and cast a changing shadow across two wall faces. Twelve turns bring the sculpture back to its first pose.</p>
    <video controls preload="metadata" poster="currents/rear-fan/fan-2/choreography/folded-loop/held-0.png">
      <source src="currents/rear-fan/fan-2/choreography/folded-loop/one-axle.mp4" type="video/mp4">
    </video>
    <nav aria-label="Currents evidence">
      <a href="currents/rear-fan/fan-2/window-fold-film/CURRENTS_REAR_WINDOW.mp4">The pierced rear part turning</a>
      <a href="currents/rear-fan/fan-2/choreography/loop-film/one-axle.mp4">The same turns on a flat wall</a>
      <a href="currents/swept/atlas/turn-three-layers.html">Try all 64 poses</a>
      <a href="currents/swept/CURRENTS_ROUNDED.glb">Animated three-part model</a>
      <a href="currents/learned/three-known-fourth-surprise/same-three-different-rest.jpg">Shapes generated from three observations</a>
      <a href="currents/rear-fan/fan-2/front-mount-verified/support-compared.jpg">An angled support under a nearby LED</a>
      <a href="currents/rear-fan/fan-2/led-mount/simulation-layout.png">Lamp and support dimensions</a>
      <a href="currents/rear-fan/fan-2/show-the-lamp/CURRENTS_LIGHT_SOURCE.mp4">See the fixed LED before the first turn</a>
      <a href="currents/rear-fan/fan-2/colored-walls/film/CURRENTS_IN_COLOR.mp4">Colored absorption across the fold</a>
    </nav>
  </section>
  <section>
    <h2>Same Shadows</h2>
    <p>Two generated volumes match three views. A further turn gives them visibly different shadows.</p>
    <nav aria-label="Examples of generated volumes">
      <a href="volume-diffusion/reef-doubles/showcase/SAME_SHADOWS.mp4">Watch both sculptures turn</a>
      <a href="volume-diffusion/reef-doubles/showcase/twins-compared.jpg">Compare their walls</a>
    </nav>
  </section>
  <nav aria-label="Further interaction">
    <a href="workbench/index.html">Draw three shadows and build your own sculpture</a>
  </nav>
</main></html>
'''

RESULT='''# Layer Shadows review results

- [Reef and Tides](polish-tides/carved/reef-final-candidate/REEF_AND_TIDES.mp4) uses a single carved volume, seven legal quarter turns and one fixed directional source. The three wall IoUs are .832, .802 and .814. The video has 273 frames at 24 frames per second.
- [Reef's 64-turn loop](polish-tides/carved/closed-64-free/REEF_64_TURNS.mp4) uses the same geometry around all three axes. At the 64 distinct stops each adjacent shadow differs over at least 30.1% of its union with the next. The full path returns to the initial mesh pose and wall image.
- [Currents](currents/swept/on-axis-plaster/one-axle.mp4) shows three separately rotating curved parts on a common shaft. All [64 wall masks](currents/swept/plaster/64-wall-masks.jpg) differ. The weakest front, middle and rear turns change 34.0%, 30.4% and 31.9% of the silhouettes' union.
- [The pierced rear part](currents/rear-fan/fan-2/rear-reveal.jpg) changes the largest enclosed bright area from 13.8% to 4.2% of the opaque silhouette as it turns 90 degrees. The front and middle parts stay fixed.
- [Currents on two wall faces](currents/rear-fan/fan-2/choreography/folded-loop/one-axle.mp4) assembles the curved pieces and performs 12 turns. The assembled first and last stills are identical, and the fixed axle adds no central-ray shadow at their 13 held poses. The same turns were rendered on a flat wall for comparison.
- [The learned-layer test](currents/learned/heldout/partial-observations.json) uses three observed shadows and evaluates the 61 remaining poses. Diffusion plus optical repair raises mean unseen-wall IoU from .916 to .954 on the main generated shape family and from .912 to .940 on broader curves, compared with equal-area geometric fitting.
- [Same Shadows](volume-diffusion/reef-doubles/showcase/twins-compared.jpg) visualizes two generated volumes with pairwise wall overlaps of .990, .990 and .991 at the three matched poses. One additional shared turn gives a wall overlap of .853.
- [The written review](review-draft/Team_07_Layer_Shadows_Review.pdf) and [poster artwork](review-draft/Layer_Shadows_Poster_Review.pdf) summarize the works and their tests. Reproduction was tested locally. Human recognition trials, physical printing and KCLOUD reproduction are pending.
'''


def members():
    selected={name for name in collect(AREA) if 'turntable-physical' not in name.parts}
    clips=(
        'review-draft/layer-shadows.tex','review-draft/poster-review.tex','review-draft/led-front-support.jpg',
        'review-draft/Team_07_Layer_Shadows_Review.pdf','review-draft/Layer_Shadows_Poster_Review.pdf',
        'review-draft/poster-exhibition.tex','review-draft/poster-reef-wide.jpg',
        'review-draft/Layer_Shadows_Exhibition.pdf','review-draft/local-replay-v3.json',
        'review-reel/LAYER_SHADOWS.mp4','review-reel/reel.json',
        'polish-tides/perspective-camera/camera-1.json',
        'polish-tides/carved/mended-cutback/outer-shell.npz','polish-tides/carved/mended-cutback/outer-shell.json',
        'polish-tides/carved/mended-cutback/wall-outer-shell/three-shadows.png',
        'polish-tides/carved/reef-final-candidate/REEF_AND_TIDES.mp4','polish-tides/carved/reef-final-candidate/cinematic.json',
        'polish-tides/carved/reef-final-candidate/hold-0-13.png','polish-tides/carved/reef-final-candidate/hold-3-0.png',
        'polish-tides/carved/reef-final-candidate/hold-3-21.png','polish-tides/carved/reef-final-candidate/hold-7-32.png',
        'polish-tides/carved/reef-final-candidate/wall-score/REEF_WALL_SCORE.mp4',
        'polish-tides/carved/reef-final-candidate/wall-score/score.json',
        'polish-tides/carved/reef-spatial/turn-all-axes.html',
        'polish-tides/carved/reef-final-candidate/REEF_AND_TIDES.glb',
        'polish-tides/carved/reef-final-candidate/glb-check.json',
        'polish-tides/carved/closed-64-free/REEF_64_TURNS.mp4',
        'polish-tides/carved/closed-64-free/64-mixed-shadows.jpg',
        'polish-tides/carved/closed-64-free/64-turns.json',
        'polish-tides/carved/closed-64-free/tour.html','polish-tides/carved/closed-64-free/tour-check.json',
        'polish-tides/carved/closed-64-free/rig.json',
        'polish-tides/carved/closed-64-free/REEF_64_TURNS.glb',
        'polish-tides/carved/closed-64-free/reef-geometry.json',
        'polish-tides/carved/closed-64-free/reef-geometry.npz',
        'polish-tides/carved/closed-64-free/glb-check.json',
        'recognition/reef-round/PROMPTS.md','recognition/reef-round/wall-only.jpg',
        'recognition/reef-round/object-and-wall.jpg',
        'garden/raw/coral-8889.png','garden/raw/coral-8889.json','garden/raw/frond-8828.png','garden/raw/frond-8828.json',
        'currents/wide-camera.json','currents/sdxl/current-1.npz','currents/sdxl/current-1.json','currents/sdxl/sweep.json',
        'currents/swept/rounded.npz','currents/swept/rounded.json','currents/swept/CURRENTS_ROUNDED.glb',
        'currents/swept/glb-check.json','currents/swept/plaster/64-wall-masks.jpg','currents/swept/plaster/actual-wall.json',
        'currents/swept/three-rounded-parts/front.stl','currents/swept/three-rounded-parts/middle.stl',
        'currents/swept/three-rounded-parts/rear.stl','currents/swept/three-rounded-parts/mesh-check.json',
        'currents/swept/on-axis-plaster/one-axle.mp4','currents/swept/on-axis-plaster/held-2.png',
        'currents/swept/on-axis-plaster/assembly.json','currents/swept/plaster-film/layer-turns.mp4',
        'currents/swept/atlas/turn-three-layers.html','currents/swept/atlas/controls-check.json',
        'currents/folded-plaster-clean/fold--31-camera-1.json','currents/folded-plaster-clean/fold-audit.json',
        'currents/folded-plaster-clean/film/hold-2.png','currents/folded-plaster-clean/film/WALL_FOLD.mp4',
        'currents/folded-plaster-clean/film/fold-movie.json','currents/rear-fan/fan-2/rear-reveal.jpg',
        'currents/rear-fan/fan-2/fan.npz','currents/rear-fan/fan-2/fan.json','currents/rear-fan/fan-2/actual-rear-reveal.json',
        'currents/rear-fan/fan-2/window-flat-film/CURRENTS_REAR_WINDOW.mp4',
        'currents/rear-fan/fan-2/window-flat-film/film-check.json',
        'currents/rear-fan/fan-2/window-fold-film/CURRENTS_REAR_WINDOW.mp4',
        'currents/rear-fan/fan-2/window-fold-film/film-check.json',
        'currents/rear-fan/fan-2/choreography/choreographed.npz',
        'currents/rear-fan/fan-2/choreography/choreographed.json',
        'currents/rear-fan/fan-2/choreography/route-comparison.json',
        'currents/rear-fan/fan-2/choreography/loop-film/one-axle.mp4',
        'currents/rear-fan/fan-2/choreography/loop-film/assembly.json',
        'currents/rear-fan/fan-2/choreography/folded-loop/one-axle.mp4',
        'currents/rear-fan/fan-2/choreography/folded-loop/held-0.png',
        'currents/rear-fan/fan-2/choreography/folded-loop/held-6.png',
        'currents/rear-fan/fan-2/choreography/folded-loop/assembly.json',
        'currents/rear-fan/fan-2/led-mount/led-tolerance.json',
        'currents/rear-fan/fan-2/led-mount/placements.jpg',
        'currents/rear-fan/fan-2/led-mount/simulation-layout.png',
        'currents/rear-fan/fan-2/led-mount/stop-tolerance/stop-tolerance.json',
        'currents/rear-fan/fan-2/led-mount/stop-tolerance/stop-angles.jpg',
        'currents/rear-fan/fan-2/led-mount/led-stl/front.stl',
        'currents/rear-fan/fan-2/led-mount/led-stl/middle.stl',
        'currents/rear-fan/fan-2/led-mount/led-stl/rear.stl',
        'currents/rear-fan/fan-2/led-mount/led-stl/mesh-check.json',
        'currents/rear-fan/fan-2/front-mount-verified/support-compared.jpg',
        'currents/rear-fan/fan-2/front-mount-verified/fixture-study.json',
        'currents/rear-fan/fan-2/colored-walls/film/CURRENTS_IN_COLOR.mp4',
        'currents/rear-fan/fan-2/colored-walls/film-warm/CURRENTS_IN_COLOR.mp4',
        'currents/rear-fan/fan-2/colored-walls/pigment-test.json',
        'currents/rear-fan/fan-2/show-the-lamp/CURRENTS_LIGHT_SOURCE.mp4',
        'currents/rear-fan/fan-2/show-the-lamp/light-source-film.json',
        'currents/learned/physics/best.pt','currents/learned/physics/training.json',
        'currents/learned/shape-only/best.pt','currents/learned/shape-only/training.json',
        'currents/learned/heldout/partial-observations.json','currents/learned/active-views/view-selection.json',
        'currents/learned/three-known-fourth-surprise/same-three-different-rest.jpg',
        'currents/learned/three-known-fourth-surprise/distinct.json',
        'currents/learned/fractional/test/continuous-results.json',
        'currents/learned/fractional/test/same-family.jpg',
        'currents/learned/fractional/test/wider-curves.jpg',
        'currents/learned/fractional/test/paired-intervals.json',
        'currents/learned/layers.npz',
        'currents/learned/fractional/mixed/last.pt','currents/learned/fractional/mixed/training.json',
        'currents/learned/fractional/quarter-only/last.pt','currents/learned/fractional/quarter-only/training.json',
        'currents/learned/fractional/triangle-test/mesh-source.json',
        'currents/learned/fractional/triangle-test/mesh-inference.json',
        'currents/learned/fractional/triangle-test/mesh-observations.npz',
        'currents/learned/fractional/triangle-test/paired-intervals.json',
        'currents/learned/fractional/thickness/thickness-test.json',
        'currents/learned/fractional/blind-lamp/blind-calibration.json',
        'volume-diffusion/mixed-physics/best.pt','volume-diffusion/mixed-mask-bank-45/best.pt',
        'volume-diffusion/reef-doubles/physics/volume-1.npz','volume-diffusion/reef-doubles/physics/volume-1.json',
        'volume-diffusion/reef-doubles/physics/volume-series.json',
        'volume-diffusion/reef-doubles/augmented/volume-2.npz','volume-diffusion/reef-doubles/augmented/volume-2.json',
        'volume-diffusion/reef-doubles/augmented/volume-series.json',
        'volume-diffusion/reef-doubles/showcase/SAME_SHADOWS.mp4',
        'volume-diffusion/reef-doubles/showcase/twins-compared.jpg',
        'volume-diffusion/reef-doubles/showcase/twins.json',
        'sigil/clean-direct/sigil-1/sigil.npz','sigil/clean-direct/sigil-1/sigil.json',
    )
    # The independent curves use only the final ten held-out feather textures.
    feathers=sorted((ROOT/AREA/'garden/raw').glob('feather-*.png'))[-10:]
    if len(feathers)!=10:
        raise FileNotFoundError('The independent curve test needs ten held-out feather images.')
    inputs={p.relative_to(ROOT) for png in feathers for p in (png,png.with_suffix('.json'))}
    return selected|{AREA/name for name in clips}|inputs


def pack(destination):
    files=members()
    for link in re.findall(r'(?:href|poster|src)="([^"]+)"',INDEX):
        if link!='RESULT.md' and (ROOT/AREA/link).resolve().relative_to(ROOT.resolve()) not in files:
            raise ValueError(f'Archive index points to an omitted file: {link}')
    for path in files:
        if not (ROOT/path).is_file():
            raise FileNotFoundError(path)
    destination.parent.mkdir(parents=True,exist_ok=True)
    manifest={}
    with ZipFile(destination,'w',compression=ZIP_DEFLATED,compresslevel=6) as zipfile:
        def add(name,contents):
            zipfile.writestr(name,contents)
            manifest[name]=hashlib.sha256(contents).hexdigest()
        for path in sorted(files):
            add(path.as_posix(),(ROOT/path).read_bytes())
        add((AREA/'OPEN_THIS.html').as_posix(),INDEX.encode())
        add((AREA/'RESULT.md').as_posix(),RESULT.encode())
        add('README.txt',b'Open runs/e09-layer-shadows/OPEN_THIS.html after extracting the archive.\n'
                         b'The four-page review and poster artwork are local drafts.\n')
        zipfile.writestr('sha256.json',json.dumps(manifest,sort_keys=True,indent=2))
    with ZipFile(destination) as zipfile:
        assert zipfile.testzip() is None
        for name,digest in manifest.items():
            assert hashlib.sha256(zipfile.read(name)).hexdigest()==digest
    report=dict(files=len(manifest),bytes=destination.stat().st_size,sha256=hashlib.sha256(destination.read_bytes()).hexdigest())
    destination.with_suffix('.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    pack(a.out)
