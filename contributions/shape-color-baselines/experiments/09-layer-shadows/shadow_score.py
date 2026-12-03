"""Turn measured wall-shadow motion into an optional score for the film."""

import argparse
import hashlib
from itertools import groupby
import json
from pathlib import Path
import subprocess
import wave

import numpy as np
from scipy import ndimage

from cinematic_take import ease
from render import FPS, e04, load_model, transform
from score_tides import RATE, band, envelope, resonant, stereo
from search import layer_mask, rotate


def measurements(model, movie, timeline, out):
    description, scene, tags, _, _ = load_model(
        model, timeline.get('geometry_uses_clearance',.095), (320,180), 1, timeline.get('surface_smooth',.62), 'gallery',
        signed=True, tilt=(.65,.55), protect_thin=True,
    )
    scene.wall = timeline['wall_widths']*scene.n
    logical = np.arange(scene.n)-scene.n//2
    x0,z0 = scene.light_origin
    rows = np.rint((z0+logical)*scene.light_step).astype(int)
    cols = np.rint((logical-x0)*scene.light_step).astype(int)
    held = None
    previous = None
    body, normals = scene.faces, scene.normal
    fields = []
    digest = hashlib.sha256()
    xx = np.arange(scene.light_size)

    def cast(faces):
        vertices = scene.light_coordinates(faces.reshape(-1,3))
        depth,_ = e04.rasterize(vertices,scene.tri,scene.light_size,scene.light_size)
        return depth<scene.wall

    def add(frame, mask):
        nonlocal previous
        discrete = mask[np.ix_(rows,cols)]
        digest.update(discrete.tobytes())
        if hashlib.sha256(discrete.tobytes()).hexdigest()!=frame['mask_sha256']:
            raise ValueError(f"The independent cast differs from movie frame {frame['index']}")
        if fields and previous is mask:
            before = fields[-1]
            area, perimeter, center = before['area'], before['perimeter'], before['center']
            change = 0.
        else:
            area = int(mask.sum())
            edge = mask&~ndimage.binary_erosion(mask)
            perimeter = int(edge.sum())
            center = float(mask.sum(axis=0)@xx/max(area,1)/scene.light_size)
            change = 0. if previous is None else float(np.count_nonzero(previous^mask)/np.count_nonzero(previous|mask))
        fields.append(dict(frame=frame['index'],time_seconds=frame['index']/FPS,move=frame['at_move'],
                           kind=frame['kind'],area=area,perimeter=perimeter,center=center,change=change))
        previous=mask

    for (move,kind), frames in groupby(timeline['frames'], key=lambda f:(f['at_move'],f['kind'])):
        frames=list(frames)
        if kind!='motion':
            if held is None:
                held = cast(body)
            for frame in frames:
                add(frame,held)
            continue
        axis,layer,sign = description['moves'][move]
        active = layer_mask(tags,scene.n,axis,layer)
        for i,frame in enumerate(frames,1):
            part=frame.get('angle_fraction',ease(i/(len(frames)+1)))
            angle=sign*part*np.pi/2
            moved,_ = transform(body,normals,active,axis,angle)
            add(frame,cast(moved))
        body,normals=transform(body,normals,active,axis,sign*np.pi/2)
        tags[active]=np.rint(rotate(tags[active],axis,sign*np.pi/2)).astype(tags.dtype)
        held=None
    identical=digest.hexdigest()==timeline['mask_sequence_sha256']
    if not identical or len(fields)!=timeline['total_frames']:
        raise ValueError('Independent measured shadow digest or frame count did not match')
    probe=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
                                  'stream=nb_frames','-of','default=noprint_wrappers=1:nokey=1',str(movie)],text=True)
    if int(probe.strip())!=len(fields):
        raise ValueError('Movie frame count differs from the cast')
    payload=dict(wall_sample_resolution=[scene.light_size]*2,verified_discrete_shadow_digest=digest.hexdigest(),
                 fps=FPS,measurements=fields)
    (out/'wall-motion.json').write_text(json.dumps(payload,indent=2),encoding='utf-8')
    return payload


def compose(recorded, path):
    frames=recorded['measurements']
    end=len(frames)/FPS
    t=np.arange(round(end*RATE))/RATE
    key=np.arange(len(frames))/FPS
    profile=np.array([[frame[k] for k in ('area','perimeter','center','change')] for frame in frames])
    # Smooth the control signals in frames, then interpolate to the sample rate.
    filtered=ndimage.gaussian_filter1d(profile,.95,axis=0,mode='nearest')
    area,edge,center,change=[np.interp(t,key,signal) for signal in filtered.T]
    movement=np.clip(change/max(.00001,np.quantile(profile[:,3],.93)),0,1)
    area=(area-area.min())/max(1,np.ptp(area))
    edge=(edge-edge.min())/max(1,np.ptp(edge))
    spread=np.clip(2.8*(center-np.median(profile[:,2])),-.40,.40)
    bearings=np.sqrt(np.column_stack((.5-.5*spread,.5+.5*spread)))
    rng=np.random.default_rng(8185229)
    base=band(rng.standard_normal(len(t)),(45,228))
    tide=band(rng.standard_normal(len(t)),(272,1230))
    grit=band(rng.standard_normal(len(t)),(980,2680))
    room=band(rng.standard_normal((2,len(t))),(90,550)).T
    phase=np.cumsum(46.25*(1+.09*area)+7*movement)/RATE
    deep=np.sin(2*np.pi*phase)+.29*np.sin(6*np.pi*phase+.27*np.sin(2*np.pi*.31*t))
    spray=(.10+.29*movement)*tide+(.02+.16*edge)*movement*grit
    mix=(.12*deep*(.34+.50*area)+.26*base+spray)[:,None]*bearings+.09*room
    arrivals=[]
    for index,(before,moment) in enumerate(zip(frames,frames[1:]),1):
        if before['kind']!='motion' or moment['kind']!='hold':
            continue
        turn=moment['move']
        at=index/FPS
        duration,age=envelope(t,at,.007,.18)
        pan=float(spread[min(len(t)-1,index*RATE//FPS)])
        ring=resonant(age,180+12*(turn%4),((.25,1.,.17,0.),(.16,2.41,.085,.24),(.04,5.72,.06,0.)))
        mix+=((ring+.075*grit)*duration)[:,None]*stereo(pan)
        if turn in (3,7):
            pitch={3:196.,7:146.83}[turn]
            bloom,since=envelope(t,at-.06,.27,1.42)
            chord=resonant(since,pitch,((.10,1.,1.38,0.),(.05,1.50,1.23,0.),(.035,2.02,.62,0.)))
            mix+=(chord*bloom)[:,None]*stereo(-.15*pan)
        arrivals.append(dict(frame=index,move=turn,time_seconds=at))
    direct=mix.copy()
    for wait,level in ((.018,.18),(.037,.13),(.067,.09),(.111,.057),(.165,.04)):
        delay=round(wait*RATE)
        mix[delay:]+=level*direct[:-delay,::-1]
    fades=np.minimum(1,t/.38)*np.minimum(1,(end-t)/.80)
    mix=.76*np.tanh(1.62*mix)*fades[:,None]
    with wave.open(str(path),'wb') as output:
        output.setparams((2,2,RATE,0,'NONE',''))
        output.writeframes((mix*32767).astype('<i2').tobytes())
    return dict(sample_rate=RATE,samples=len(t),channels=2,contact_cues=arrivals,
                peak_dbfs=float(20*np.log10(np.max(np.abs(mix)))),
                dynamic_frame_count=int(np.count_nonzero(profile[:,3])),
                mapped_controls=['shadow area to low register','contour length to high-frequency texture',
                                 'shadow center to stereo position','mask change to wash amplitude'])


def video_digest(path):
    return subprocess.check_output(['ffmpeg','-v','error','-i',str(path),'-map','0:v:0','-c:v','copy',
                                    '-f','hash','-hash','sha256','-'],text=True).strip()


def run(model, movie, timeline, out):
    out.mkdir(parents=True,exist_ok=True)
    profile=measurements(model,movie,json.loads(timeline.read_bytes()),out)
    report=compose(profile,out/'wall-motion.wav')
    destination=out/'REEF_WALL_SCORE.mp4'
    subprocess.run(['ffmpeg','-v','error','-y','-i',str(movie),'-i',str(out/'wall-motion.wav'),'-map','0:v:0',
                    '-map','1:a:0','-c:v','copy','-c:a','aac','-b:a','192k','-movflags','+faststart',str(destination)],check=True)
    if video_digest(movie)!=video_digest(destination):
        raise ValueError('Changing the score also changed the video bitstream')
    subprocess.run(['ffmpeg','-v','error','-i',str(destination),'-f','null','-'],check=True)
    report.update(verified_discrete_shadow_digest=profile['verified_discrete_shadow_digest'],
                  encoded_video_digest=video_digest(destination),decoded=True)
    (out/'score.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path)
    parser.add_argument('video',type=Path)
    parser.add_argument('timeline',type=Path)
    parser.add_argument('out',type=Path)
    a=parser.parse_args()
    run(a.model,a.video,a.timeline,a.out)
