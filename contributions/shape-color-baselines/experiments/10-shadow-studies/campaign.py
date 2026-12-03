"""Search, re-fit and screen several shadow cube stories on a bounded local run."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
STORIES = ('relay','exchange','night','escape','shore','unlock','three-acts')
COARSE_ANGLES = (45.,56.,64.,72.,82.)


def now():
    return datetime.now(timezone.utc)


def write_status(folder, deadline, started, records, state):
    accepted = [row for row in records if 'score' in row]
    best = {}
    for record in accepted:
        story = record['story']
        if story not in best or record['score'] > best[story]['score']:
            best[story] = record
    payload = dict(started=started.isoformat(), until=deadline.isoformat(), checked=now().isoformat(),
                   pid=os.getpid(), state=state, completed=len(records), best=best)
    temporary = folder/'progress.tmp'
    temporary.write_text(json.dumps(payload,indent=2),encoding='utf-8')
    temporary.replace(folder/'progress.json')
    local=now().astimezone(deadline.tzinfo)
    state_text={'running':'진행 중','stopped':'중지','deadline':'시간 종료','limit':'지정 실험 수 완료'}[state]
    rows=['# 그림자 큐브 자동 탐색','',
          f'{local:%m월 %d일 %H:%M:%S} 기준 {state_text}. 실험 {len(records)}개 기록.',
          f'계산 종료 예정 {deadline:%m월 %d일 %H:%M %Z}.','',
          '점수는 벽 차폐와 목표 형상의 겹침, 그리고 화면 안에서 본체가 가리지 않는 면적을 이용한다.',
          '시각 검토를 끝낸 영상은 [수동 검토 기록](../RESULT.md)에 있다.','',
          '| 조합 | 광원 각도 | 격자 | 렌더 점수 | 화면 |',
          '| --- | ---: | ---: | ---: | --- |']
    for story,record in sorted(best.items()):
        still=Path(record['folder']).name+'/'+record.get('room','room')+'/pose-0.png'
        movie=''
        if 'movie' in record:
            movie=f' · [영상]({Path(record["folder"]).name}/film/TURN_OF_LIGHT.mp4)'
        rows.append(f'| {story} | {record["angle"]:.2f}° | {record["grid"]} | '
                    f'{record["score"]:.3f} | [첫 컷]({still}){movie} |')
    temporary=folder/'PROGRESS.tmp'
    temporary.write_text('\n'.join(rows)+'\n',encoding='utf-8')
    temporary.replace(folder/'PROGRESS.md')
    return best


def execute(script, arguments, log, deadline):
    remaining = (deadline-now()).total_seconds()
    if remaining <= 1:
        return 'deadline'
    with log.open('ab') as output:
        try:
            result = subprocess.run([sys.executable,str(HERE/script),*map(str,arguments)],
                                    stdout=output,stderr=subprocess.STDOUT,timeout=min(remaining,1500.))
            return None if not result.returncode else f'exit {result.returncode}'
        except subprocess.TimeoutExpired:
            return 'deadline' if now()>=deadline else 'trial limit'


def choose(index, best, rng):
    group, story_index = divmod(index,len(STORIES))
    story=STORIES[story_index]
    if group < len(COARSE_ANGLES):
        return story,COARSE_ANGLES[group],45,1,0.
    prior = best.get(story)
    if prior is None or group%4==3:
        return story,float(rng.uniform(39.,93.)),51,2,float(rng.choice((0.,4.,5.5,7.)))
    # After testing each story across a fixed grid, alternate small lamp-angle
    # refinements of its best fit with broader searches at a different scale.
    variation = 3. if group%4==1 else 8.
    angle=float(np.clip(prior['angle']+rng.normal(0.,variation),32.,98.))
    grid=(57,63,69,75)[(group//3)%4]
    distance=float(rng.choice((0.,4.,5.5,7.))) if group%4==2 else prior.get('point_distance',0.)
    return story,angle,grid,2,distance


def screen(destination,log,deadline,distance):
    best=None
    base=('--wall',2.55,'--lens',7.5,'--pitch',13,'--span',1.96) if distance else ()
    fallback=base+('--pitch',27,'--span',2.24)
    for label,settings in (('room',base),('higher-camera',fallback)):
        stage=destination/label
        failure=execute('corner_stage.py',(destination,stage,'--size',780,438,*settings),log,deadline)
        if not failure:
            failure=execute('review_corner.py',(stage,),log,deadline)
        if failure:
            if best is None:
                return {'error':failure}
            break
        wall=json.loads((stage/'verification.json').read_bytes())
        physical=np.asarray(wall['mesh_wall_iou'])
        visibility=min(min(item['visible'])*min(item.get('coverage',[1.])) for item in wall['visible'])
        result=dict(score=float((.60*physical.min()+.40*physical.mean())*visibility),
                    mesh_wall_iou=physical.tolist(),cast_visibility=visibility,room=label,
                    camera_arguments=list(settings))
        if best is None or result['score']>best['score']:
            best=result
        if visibility>=.965:
            break
    return best


def run(args):
    args.output.mkdir(exist_ok=True,parents=True)
    started=now()
    deadline=datetime.fromisoformat(args.until)
    if deadline.tzinfo is None:
        raise ValueError('The deadline needs a time zone')
    journal=args.output/'trials.jsonl'
    records=[json.loads(line) for line in journal.read_text(encoding='utf-8').splitlines()] if journal.exists() else []
    best=write_status(args.output,deadline,started,records,'running')
    index=len(records)
    stop_file=args.output/'STOP'
    while now()<deadline and not stop_file.exists() and (args.limit is None or index<args.limit):
        rng=np.random.default_rng(944800+index)
        story,angle,grid,starts,point_distance=choose(index,best,rng)
        angle=round(angle,3)
        destination=args.output/f'{index:04d}-{story}'
        destination.mkdir(exist_ok=True)
        mark=now().isoformat()
        log=destination/'run.log'
        arguments=(args.source,destination,'--story',story,'--icons',args.icons,'--angle',angle,
                   '--grid',grid,'--starts',starts,'--finalists',4 if grid<57 else 6,
                   '--routes',65 if grid<57 else 105,'--variants',19 if grid<57 else 35,'--seed',81000+index,
                   '--point-distance',point_distance)
        failure=execute('two_walls.py',arguments,log,deadline)
        record=dict(story=story,angle=angle,grid=grid,point_distance=point_distance,
                    started=mark,folder=destination.as_posix(),index=index)
        if failure:
            record['error']=failure
        else:
            selected=json.loads((destination/'study.json').read_bytes())['selected']
            figures=np.asarray(selected['iou'])
            record.update(grid_iou=figures.tolist(),cubies=selected['cubies'])
            screen_score=.60*figures.min()+.40*figures.mean()
            previous=best.get(story)
            if selected['cubies']==27 and (previous is None or screen_score>=previous['score']-.08):
                record.update(screen(destination,log,deadline,point_distance))
                improved=previous is None or record.get('score',0.)>=previous['score']+.030
                if improved and record.get('score',0.)>=.775 and (deadline-now()).total_seconds()>240:
                    film=destination/'film'
                    arguments=(destination,film,'--size',780,438,'--turn-frames',19,'--movie',
                               *record['camera_arguments'])
                    failure=execute('corner_stage.py',arguments,log,deadline)
                    if not failure:
                        failure=execute('review_corner.py',(film,),log,deadline)
                    if not failure:
                        record['movie']=(film/'TURN_OF_LIGHT.mp4').as_posix()
        record['ended']=now().isoformat()
        with journal.open('a',encoding='utf-8') as file:
            file.write(json.dumps(record)+'\n')
        records.append(record)
        best=write_status(args.output,deadline,started,records,'running')
        index+=1
    state='stopped' if stop_file.exists() else 'deadline' if now()>=deadline else 'limit'
    write_status(args.output,deadline,started,records,state)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('icons',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--until',required=True)
    parser.add_argument('--limit',type=int)
    run(parser.parse_args())
