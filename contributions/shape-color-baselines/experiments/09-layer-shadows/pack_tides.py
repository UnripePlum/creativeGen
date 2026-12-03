"""Package the verified Tides film, turntable, draft and replay sources for offline review."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from search import ROOT


INDEX = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>A Grammar of Tides</title>
<style>
:root { color-scheme:dark; background:#111a26; color:#f0e4ce; font:17px system-ui,sans-serif }
main { max-width:1040px; margin:auto; padding:clamp(16px,5vw,56px) }
h1 { font:400 clamp(30px,7vw,76px)/1 Georgia,serif; margin:0 }
video { display:block; width:100%; border:1px solid #536475; margin:20px 0 }
a { color:#eed1a3; text-underline-offset:4px }
nav { display:flex; flex-wrap:wrap; gap:12px 21px }
p { max-width:58ch; line-height:1.65 }
</style>
<main>
<h1>A Grammar of Tides</h1>
<p>One fixed beam. One sculpture that casts a sailboat, a wave and a breaching whale.</p>
<video controls preload="metadata" poster="polish-tides/indigo-film/state-3.png">
<source src="polish-tides/A_GRAMMAR_OF_TIDES.mp4" type="video/mp4">
</video>
<nav aria-label="Project assets">
<a href="turntable-physical/turntable.html">Turn the three depths and switch materials</a>
<a href="turntable-physical/spatial-view.html">Explore all three axes</a>
<a href="workbench/index.html">Sketch your own shadow sculpture</a>
<a href="polish-tides/colored-transmission/film/layer-turns.mp4">Colored shadows</a>
<a href="polish-tides/TIDES_HELD_WAVE.mp4">Shorter cut with a longer wave hold</a>
<a href="polish-tides/layer-attribution/layer-cast.jpg">How the three layers cast one shadow</a>
<a href="polish-tides/indigo-film/sculpture.glb">Animated sculpture</a>
<a href="tides-draft/Team_07_writeup_TIDES_DRAFT.pdf">Four-page draft</a>
<a href="recognition/indigo-round/PROMPTS.md">Viewer study materials</a>
<a href="../../experiments/09-layer-shadows/REPRO.md">Reproduce locally</a>
</nav>
</main></html>
"""


def collect(area):
    sources=ROOT/'experiments/09-layer-shadows'
    members = {p.relative_to(ROOT) for p in sources.iterdir()
               if p.is_file() and p.suffix in ('.py','.json','.js','.cjs','.md','.html')}
    members.update(Path(f'experiments/{sample}') for sample in (
        '01-shadow-pilot/generate.py','01-shadow-pilot/evaluate.py','01-shadow-pilot/geometry.py',
        '02-shadow-matching/voxel_mesh.py','04-final-render/render.py',
    ))
    selected = (
        'clean-sea/raw/boat-9104','maritime/raw/wave-8176','maritime/raw/whale-8185',
        'clear-set/preserve-tails/best','clear-set/preserve-tails/clean',
        'clear-set/preserve-tails/connected/solid','clear-set/preserve-tails/sculpted-ribs/narrow',
        'balanced-slabs/marine/guarded','polish-tides/retouched/compact',
    )
    for stem in selected:
        suffix = '.png' if '/raw/' in stem else '.npz'
        members.update([area/(stem+suffix),area/(stem+'.json')])
    evidence = (
        'tides-draft/tides.tex','tides-draft/poster-content.md','tides-draft/Team_07_writeup_TIDES_DRAFT.pdf',
        'clear-set/preserve-tails/camera-study/camera-1.json','clear-set/preserve-tails/search.json',
        'clear-set/preserve-tails/connected/comparison.json','balanced-slabs/marine/controls/controls.jpg',
        'balanced-slabs/marine/controls/controls.json','polish-tides/A_GRAMMAR_OF_TIDES.mp4',
        'polish-tides/feature-playback.jpg','polish-tides/parallax/opening.json',
        'polish-tides/layer-attribution/layer-cast.jpg','polish-tides/layer-attribution/layer-cast.json',
        'polish-tides/TIDES_HELD_WAVE.mp4','polish-tides/held-wave-playback.jpg',
        'polish-tides/indigo-film/state-0.png','polish-tides/indigo-film/state-3.png','polish-tides/indigo-film/state-7.png',
        'polish-tides/indigo-film/render.json','polish-tides/indigo-film/sculpture.glb','polish-tides/indigo-film/glb-check.json',
        'polish-tides/colored-transmission/calibrated.json','polish-tides/colored-transmission/film/layer-turns.mp4',
        'polish-tides/colored-transmission/atlas-calibrated/color-wall-audit.json',
        'volume-diffusion/volume-and-optics-validation/comparison.json',
        'volume-diffusion/volume-only-validation/comparison.json',
        'volume-diffusion/mixed-final-validation/mixed-validation.json',
        'volume-diffusion/mixed-full-tides/wall-diffusion/three-shadows.png',
        'tides-clean/rough/render.json','tides-clean/closest/render.json',
        'indigo-replay/from-seeds/replay-report.json',
        'recognition/indigo-round/PROMPTS.md','recognition/indigo-round/show-wall-only.jpg',
        'recognition/indigo-round/show-object-and-wall.jpg',
        'workbench/index.html','workbench/workbench-check.json',
        'workbench/samples/physical-check.jpg','workbench/samples/physical-check.json',
    )
    members.update(area/p for p in evidence)
    buttons=ROOT/area/'turntable-physical'
    names=('turntable.json','turntable.html','spatial-view.html','spatial-check.json','wall-audit.json','smallest-turns.jpg',
           'inputs.json','material-check.json','material-comparison.jpg','color/inputs.json','color/turntable.json')
    members.update(area/'turntable-physical'/name for name in names)
    for folder in (buttons,buttons/'color'):
        members.update(p.relative_to(ROOT) for p in folder.glob('*.webp'))
    members.update(p.relative_to(ROOT) for p in (buttons/'color').glob('transmission-*.npy'))
    return members


def pack(destination):
    area = Path('runs/e09-layer-shadows')
    manifest = {}
    members=collect(area)
    destination.parent.mkdir(parents=True,exist_ok=True)
    with ZipFile(destination,'w',compression=ZIP_DEFLATED,compresslevel=6) as bundle:
        def store(name,bytes_):
            bundle.writestr(name,bytes_)
            manifest[name] = hashlib.sha256(bytes_).hexdigest()

        for name in sorted(members):
            store(name.as_posix(),(ROOT/name).read_bytes())
        store((area/'VIEW.html').as_posix(),INDEX.encode())
        store('README.txt',('Open runs/e09-layer-shadows/VIEW.html after extracting the archive.\n'
                            'The source replay can run against the three archived PNGs on a CPU.\n'
                            'The PDF is a review draft.\n').encode())
        bundle.writestr('sha256.json',json.dumps(manifest,indent=2,sort_keys=True))
    with ZipFile(destination) as bundle:
        assert set(bundle.namelist())==set(manifest)|{'sha256.json'}
        assert bundle.testzip() is None
        for name,expected in manifest.items():
            assert hashlib.sha256(bundle.read(name)).hexdigest()==expected
    result=dict(files=len(manifest),size=destination.stat().st_size,sha256=hashlib.sha256(destination.read_bytes()).hexdigest())
    destination.with_suffix('.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('destination',type=Path)
    a=p.parse_args()
    pack(a.destination)
