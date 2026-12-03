"""Sculpt the strength of a measured solar update and render the result in SDXL."""

import argparse
import json
import os
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Thread
from time import perf_counter
import tkinter as tk

import numpy as np
from PIL import Image, ImageTk
from scipy.ndimage import gaussian_filter


GRID=(48,32)
SITE=72
CAP=1.30
BRUSH_RADIUS=34.
PAPER="#eee6d3"
INK="#1b3946"
FAINT="#52646a"
DISPLAY=(558,368)
VIEW=.55


def measured_height(study,settings):
    from solar_trace import composite

    with np.load(study/"gradients-144.npz") as dataset:
        saved={layer:dataset[layer][SITE] for layer in settings['gradient_layer']}
    scalar=composite(saved,settings['scale'])
    return np.sqrt(np.maximum(0,scalar-.105)).astype(np.float32)


def gain_for(original, edited, size):
    """A fixed gain field leaves the measured update's direction in each channel intact."""
    # Compare to the original height on both sides to remove resize/filter round-trip bias.
    proxy=np.asarray(Image.fromarray(original).resize(size,Image.Resampling.BILINEAR))
    altered=np.asarray(Image.fromarray(edited).resize(size,Image.Resampling.BILINEAR))
    gain=(altered**2+.018)/(proxy**2+.018)
    return gaussian_filter(gain.clip(0.,1.85),.44)


class Replay:
    def __init__(self,study,record,original):
        import torch
        from solar_trace import Tracer, SIZE

        self.torch=torch
        self.original=original
        self.model=Tracer(study,record['seed'],record['horizon'])
        initial=record['states'][SITE]
        self.picture,_,_=self.model.frame(.5,center=(initial['x'],initial['y']))
        self.update=self.model.last_update
        self.size=(SIZE[0]//8,SIZE[1]//8)
        assert torch.isfinite(self.update).all() and float(self.update.abs().max())>0.

    def render(self,height):
        from gradient_print import decode,finish,to_image
        from solar_trace import INDEX,STEPS

        torch=self.torch
        gain=gain_for(self.original,height,self.size)
        gain=torch.as_tensor(gain,device=self.update.device,dtype=torch.float32)[None,None]
        m=self.model
        with torch.no_grad():
            edited=(m.z.float()+self.update*gain).to(m.z.dtype)
            final=finish(m.pipe.unet,m.pipe.scheduler,edited,m.cond,INDEX,STEPS)
            return to_image(decode(m.pipe.vae,final))


def model_worker(study,settings,initial,jobs,replies):
    try:
        replay=Replay(study,settings,initial)
        replies.put(("ready",replay.picture))
        while True:
            task=jobs.get()
            while not jobs.empty():
                task=jobs.get()
            if task is None:
                break
            count,height=task
            start=perf_counter()
            result=replay.render(height)
            replies.put(("result",count,result,perf_counter()-start))
    except Exception as error:
        replies.put(("error",str(error)))


def brush_map(grid,x,y):
    rows,cols=grid.shape
    yy,xx=np.mgrid[0:rows,0:cols]
    sx=640/(cols-1)
    sy=416/(rows-1)
    dist=((xx-x)*sx)**2+((yy-y)*sy)**2
    return np.exp(-dist/(2*BRUSH_RADIUS**2))


class SculptWindow:
    def __init__(self,window,study):
        from solar_relief import PLATE, data_mesh

        self.window=window
        self.study=study
        self.settings=json.loads((study/"solar-144.json").read_bytes())
        raw=measured_height(study,self.settings)
        self.initial=np.asarray(Image.fromarray(raw).resize(GRID,Image.Resampling.BILINEAR)).copy()
        self.cap=max(CAP,float(self.initial.max())+.15)
        self.height=self.initial.copy()
        self.mesh=data_mesh(GRID)
        self.scale=np.array(DISPLAY)/np.array(PLATE)
        frame=Image.open(study/"frame-144-072.png").convert("RGB")
        self.cached=frame.crop((34,125,674,541))
        self.jobs=SimpleQueue()
        self.replies=SimpleQueue()
        self.ticket=0
        self.minimum_ticket=0
        self.applied_ticket=0
        self.ready=False
        self.last=None
        window.title("그래디언트 부조를 깎기")
        window.resizable(False,False)
        window.configure(bg=PAPER)
        body=tk.Frame(window,bg=PAPER,padx=26,pady=18)
        body.pack()
        title=("Malgun Gothic",28,"bold")
        text=("Malgun Gothic",11)
        label=("Malgun Gothic",11,"bold")
        tk.Label(body,text="그래디언트 부조를 깎기",font=title,fg=INK,bg=PAPER).grid(row=0,column=0,sticky="w")
        self.mode=tk.IntVar(value=-1)
        actions=tk.Frame(body,bg=PAPER)
        actions.grid(row=0,column=1,sticky="e")
        for amount,name in ((1,"높이기"),(-1,"낮추기")):
            tk.Radiobutton(actions,text=name,variable=self.mode,value=amount,font=text,fg=INK,bg=PAPER,
                           activebackground=PAPER,selectcolor=PAPER).pack(side=tk.LEFT,padx=4)
        tk.Button(actions,text="되돌리기",command=self.reset,font=("Malgun Gothic",10),fg=INK,bg="#e3d8c0",
                  relief="flat",padx=12,pady=4).pack(side=tk.LEFT,padx=(8,0))
        desc="오른쪽 지형을 문질러 높낮이를 바꾸고, 손을 떼면 그림에 적용해요."
        tk.Label(body,text=desc,font=text,fg=FAINT,bg=PAPER).grid(row=1,column=0,columnspan=2,sticky="w",pady=(2,16))
        for i,caption in enumerate(("적용된 풍경","높이를 편집할 지형")):
            tk.Label(body,text=caption,font=label,fg=INK,bg=PAPER).grid(row=2,column=i,sticky="w",padx=(14*i,0))
        self.scene=tk.Canvas(body,width=DISPLAY[0],height=DISPLAY[1],bg=PAPER,highlightthickness=0)
        self.relief=tk.Canvas(body,width=DISPLAY[0],height=DISPLAY[1],bg=PAPER,highlightthickness=0,cursor="crosshair")
        self.scene.grid(row=3,column=0,pady=(7,0))
        self.relief.grid(row=3,column=1,pady=(7,0),padx=(14,0))
        self.status=tk.Label(body,text="SDXL 준비 중",font=("Malgun Gothic",10),fg=FAINT,bg=PAPER)
        self.status.grid(row=4,column=0,columnspan=2,sticky="w",pady=(11,0))
        self.show_scene(self.cached)
        self.show_relief()
        self.relief.bind("<Button-1>",self.stroke)
        self.relief.bind("<B1-Motion>",self.stroke)
        self.relief.bind("<ButtonRelease-1>",self.release)
        window.protocol("WM_DELETE_WINDOW",self.close)
        Thread(target=model_worker,args=(study,self.settings,self.initial,self.jobs,self.replies),daemon=True).start()
        window.after(40,self.poll)

    def show_image(self,canvas,image):
        photo=ImageTk.PhotoImage(image.resize(DISPLAY,Image.Resampling.LANCZOS))
        canvas.delete("all")
        canvas.create_image(0,0,image=photo,anchor="nw")
        canvas.photo=photo

    def show_scene(self,image):
        self.show_image(self.scene,image)

    def show_relief(self):
        from solar_relief import HEIGHT_SCALE,PLATE,camera,plot_relief,project

        surface=plot_relief(self.height,self.cap,self.mesh,VIEW)
        self.show_image(self.relief,surface)
        yaw,pitch,ease=camera(VIEW)
        vertices=self.mesh[0].copy()
        vertices[:,2]=self.height.ravel()/self.cap*HEIGHT_SCALE*ease
        self.coords=project(vertices,yaw,pitch,PLATE,ease)[:,:2]*self.scale
        if self.last is not None:
            center=self.coords[self.last[1]*GRID[0]+self.last[0]]
            x,y=center
            self.relief.create_oval(x-9,y-9,x+9,y+9,outline="#8b573d",width=2)

    def stroke(self,event):
        distances=((self.coords-np.array([event.x,event.y]))**2).sum(axis=1)
        index=int(distances.argmin())
        if distances[index]>27**2:
            return
        row,col=divmod(index,GRID[0])
        if self.last is not None and (col-self.last[0])**2+(row-self.last[1])**2<2:
            return
        self.last=(col,row)
        self.ticket+=1
        sign=self.mode.get()
        change=brush_map(self.height,col,row)*(.23 if sign>0 else .38)
        self.height=np.clip(self.height+sign*change,0,self.cap)
        self.show_relief()
        self.status.configure(text="높낮이 편집 중")
        self.jobs.put((self.ticket,self.height.copy()))

    def release(self,event=None):
        if self.last is None:
            return
        self.last=None
        if self.applied_ticket!=self.ticket:
            self.status.configure(text="바뀐 그래디언트로 그림을 계산 중")

    def reset(self):
        self.height=self.initial.copy()
        self.ticket+=1
        self.minimum_ticket=self.ticket
        self.applied_ticket=self.ticket
        self.last=None
        self.show_relief()
        self.show_scene(self.cached)
        self.status.configure(text="처음 높이")

    def poll(self):
        while True:
            try:
                event=self.replies.get_nowait()
            except Empty:
                break
            if event[0]=="ready":
                self.ready=True
                self.cached=event[1]
                if not self.ticket:
                    self.show_scene(self.cached)
                    self.status.configure(text="부조 위를 문질러 보세요")
            elif event[0]=="result":
                _,revision,image,elapsed=event
                if revision>=self.minimum_ticket:
                    self.applied_ticket=revision
                    self.show_scene(image)
                    self.status.configure(text=f"새 높이로 표현한 결과  ·  {elapsed:.2f}초" if revision==self.ticket
                                          else "편집을 그림에 반영 중")
            elif event[0]=="error":
                self.status.configure(text="SDXL을 시작할 수 없어요")
                print(event[1],flush=True)
        self.window.after(40,self.poll)

    def close(self):
        self.jobs.put(None)
        self.window.destroy()


def probe(study):
    from PIL import ImageDraw, ImageFont
    from solar_relief import data_mesh, plot_relief

    settings=json.loads((study/"solar-144.json").read_bytes())
    x,y=(settings['states'][SITE][axis] for axis in ('x','y'))
    original=np.asarray(Image.fromarray(measured_height(study,settings)).resize(GRID,Image.Resampling.BILINEAR))
    yy,xx=np.mgrid[0:GRID[1],0:GRID[0]]
    distance=((xx/(GRID[0]-1)*640-x)**2+(yy/(GRID[1]-1)*416-y)**2)**.5
    lowered=(original*(1-np.clip((63-distance)/27,0,1))).astype(np.float32)
    replay=Replay(study,settings,original)
    check=replay.render(original)
    if np.abs(np.asarray(check,dtype=float)-np.asarray(replay.picture,dtype=float)).max()>1 or not np.allclose(gain_for(original,original,replay.size),1):
        raise RuntimeError("Identity check failed")
    start=perf_counter()
    changed=replay.render(lowered)
    elapsed=perf_counter()-start
    before,after=[np.asarray(k,dtype=np.float32)/255 for k in (check,changed)]
    ypix,xpix=np.mgrid[0:416,0:640]
    inside=(xpix-x)**2+(ypix-y)**2 < 19**2
    sea=(ypix>155)&(ypix<239)&(np.abs(xpix-x)<39)
    effect=dict(sun_drop=float((before[inside]-after[inside]).mean()),
                reflection_change=float(np.abs(before[sea]-after[sea]).mean()),
                normalized_magnitude_reduction=float(1-lowered.max()/original.max()),
                verify_identity=True,render_seconds=elapsed)
    if effect['sun_drop']<.05 or effect['reflection_change']>.035:
        raise RuntimeError(f"Sculpting did not isolate the sun: {effect}")
    out=study/"sculpt-check"
    out.mkdir(exist_ok=True)
    poster=Image.new("RGB",(1246,826),PAPER)
    draw=ImageDraw.Draw(poster)
    text=ImageFont.truetype("malgunbd.ttf",24)
    coords=data_mesh(GRID)
    cap=max(CAP,float(original.max())+.15)
    for j,(title,h,image) in enumerate((("처음 높이",original,check),("해 쪽 봉우리를 깎은 뒤",lowered,changed))):
        x=27+609*j
        draw.text((x,17),title,font=text,fill=INK)
        poster.paste(image.resize((583,379),Image.Resampling.LANCZOS),(x,59))
        topo=plot_relief(h,cap,coords,VIEW).resize((583,361),Image.Resampling.LANCZOS)
        poster.paste(topo,(x,450))
    poster.save(out/"lowering-the-peak.png")
    (out/"verification.json").write_text(json.dumps(effect,indent=2),encoding="utf-8")
    print(effect,flush=True)
    replay.model.close()


if __name__=="__main__":
    project=Path(__file__).resolve().parents[2]
    os.environ.setdefault("HF_HOME",str(project/".venv/huggingface"))
    os.environ.setdefault("HF_HUB_OFFLINE","1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study",type=Path,default=project/"runs/e12-gradient-print/solar-arc")
    parser.add_argument("--probe",action="store_true")
    args=parser.parse_args()
    if args.probe:
        probe(args.study)
    else:
        root=tk.Tk()
        SculptWindow(root,args.study)
        root.mainloop()
