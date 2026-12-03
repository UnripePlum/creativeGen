"""Drag a measured gradient, then ask SDXL to realize the new position."""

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


WIDTH, HEIGHT = 640, 416
DISPLAY = (545,354)
PAPER = "#efe7d4"
INK = "#1c3a46"
QUIET = "#4a6165"


def preview_pixels(base, template, origin, point, horizon, span):
    result=base.copy()
    dx,dy=np.rint(np.subtract(point,origin)).astype(int)
    xx,yy=np.meshgrid(np.arange(WIDTH),np.arange(HEIGHT))
    sx=xx-dx
    sky=yy<horizon
    sy=yy-np.where(sky,dy,0)
    okay=((sx>=0)&(sx<WIDTH)&(sy>=0)&(sy<HEIGHT)&(~sky|(sy<horizon))
          &(np.abs(xx-point[0])<span))
    remain=np.clip((horizon+28-point[1])/56,0,1)
    gain=np.where(sky,1.,remain)[okay,None]
    delta=template[sy[okay],sx[okay]].astype(np.float32)-base[sy[okay],sx[okay]]
    result[okay]=np.clip(base[okay]+delta*gain,0,255).astype(np.uint8)
    return Image.fromarray(result)


def perform(study,settings,jobs,replies):
    from solar_trace import Tracer, composite, print_field

    tracer=None
    try:
        tracer=Tracer(study,settings['seed'],settings['horizon'])
        grain=np.array([237.,226.,201.])+np.random.default_rng(247).normal(0,1.1,(HEIGHT,WIDTH,1))
        replies.put(("ready",))
        while True:
            job=jobs.get()
            while not jobs.empty():
                job=jobs.get()
            if job is None:
                break
            rev,point=job
            start=perf_counter()
            image,trace,_=tracer.frame(.5,center=point)
            impression=print_field(composite(trace,settings["scale"]),grain)
            replies.put(("result",rev,image,impression,perf_counter()-start))
    except Exception as error:
        replies.put(("error",str(error)))
    finally:
        if tracer is not None:
            tracer.close()


class Desktop:
    def __init__(self,window,study):
        self.window=window
        self.settings=json.loads((study/"solar-144.json").read_bytes())
        self.horizon=self.settings['horizon']
        reference=self.settings['states'][72]
        self.origin=(reference['x'],reference['y'])
        self.center=self.origin
        self.generation=0
        self.keyboard=None
        self.ready=False
        self.jobs=SimpleQueue()
        self.replies=SimpleQueue()
        previous=Image.open(study/"frame-144-072.png").convert("RGB")
        scene=previous.crop((34,125,674,541))
        impression=previous.crop((706,125,1346,541))
        self.scene_template=np.asarray(scene)
        self.print_template=np.asarray(impression)
        self.base=np.asarray(Image.open(study/f"ocean-{self.settings['seed']}.png").convert("RGB"))
        self.paper=(np.array([237.,226.,201.])+np.random.default_rng(247).normal(0,1.1,(HEIGHT,WIDTH,1)))
        self.paper=self.paper.clip(0,255).astype(np.uint8)
        window.title("빛을 끌기")
        window.configure(background=PAPER)
        window.resizable(False,False)
        font=("Malgun Gothic",12)
        body=tk.Frame(window,bg=PAPER,padx=30,pady=20)
        body.pack()
        tk.Label(body,text="빛을 끌기",font=("Malgun Gothic",29,"bold"),fg=INK,bg=PAPER).grid(row=0,column=0,sticky="w")
        tk.Button(body,text="처음 위치",command=self.reset,font=("Malgun Gothic",10),bg="#e6dcc7",fg=INK,
                  activebackground="#ddd0b6",relief="flat",padx=14,pady=5).grid(row=0,column=1,sticky="e")
        prompt="오른쪽 지문을 드래그해 해의 위치를 바꿔보세요."
        tk.Label(body,text=prompt,font=font,fg=QUIET,bg=PAPER).grid(row=1,column=0,columnspan=2,sticky="w",pady=(0,19))
        for i,text in enumerate(("SDXL 풍경","그래디언트 지문")):
            tk.Label(body,text=text,font=("Malgun Gothic",11,"bold"),fg=INK,bg=PAPER).grid(row=2,column=i,sticky="w",padx=(16*i,0))
        self.scene=tk.Canvas(body,width=DISPLAY[0],height=DISPLAY[1],highlightthickness=0,bg=PAPER)
        self.impression=tk.Canvas(body,width=DISPLAY[0],height=DISPLAY[1],highlightthickness=0,bg=PAPER,
                                  cursor="crosshair",takefocus=True)
        self.scene.grid(row=3,column=0,pady=(7,0))
        self.impression.grid(row=3,column=1,pady=(7,0),padx=(16,0))
        self.status=tk.Label(body,text="모델을 준비하는 중",font=("Malgun Gothic",10),fg=QUIET,bg=PAPER)
        self.status.grid(row=4,column=0,columnspan=2,sticky="w",pady=(13,0))
        self.images=()
        self.draw(scene,impression)
        self.impression.bind("<Button-1>",self.move)
        self.impression.bind("<B1-Motion>",self.move)
        self.impression.bind("<ButtonRelease-1>",self.release)
        for name,dx,dy in (("Left",-10,0),("Right",10,0),("Up",0,-8),("Down",0,8)):
            self.impression.bind(f"<{name}>",lambda event,dx=dx,dy=dy:self.arrow(dx,dy))
        window.protocol("WM_DELETE_WINDOW",self.close)
        Thread(target=perform,args=(study,self.settings,self.jobs,self.replies),daemon=True).start()
        window.after(45,self.poll)

    def draw(self,scene,impression):
        for canvas,image in zip((self.scene,self.impression),(scene,impression)):
            photo=ImageTk.PhotoImage(image.resize(DISPLAY,Image.Resampling.LANCZOS))
            canvas.delete("all")
            canvas.create_image(0,0,image=photo,anchor="nw")
            canvas.photo=photo

    def preview(self,x,y):
        self.center=(float(np.clip(x,30,WIDTH-30)),float(np.clip(y,32,self.horizon+38)))
        self.generation+=1
        scene=preview_pixels(self.base,self.scene_template,self.origin,self.center,self.horizon,86)
        printout=preview_pixels(self.paper,self.print_template,self.origin,self.center,self.horizon,118)
        self.draw(scene,printout)
        self.status.configure(text="이동 미리보기")

    def move(self,event):
        self.impression.focus_set()
        self.preview(event.x*WIDTH/DISPLAY[0],event.y*HEIGHT/DISPLAY[1])

    def release(self,event=None):
        self.jobs.put((self.generation,self.center))
        self.status.configure(text="이 위치에서 SDXL 계산 중" if self.ready else "모델이 준비되면 이 위치에서 계산할게요")

    def arrow(self,dx,dy):
        self.preview(self.center[0]+dx,self.center[1]+dy)
        if self.keyboard is not None:
            self.window.after_cancel(self.keyboard)
        self.keyboard=self.window.after(190,self.release)

    def reset(self):
        self.generation+=1
        self.center=self.origin
        self.draw(Image.fromarray(self.scene_template),Image.fromarray(self.print_template))
        self.status.configure(text="실제 그래디언트 결과")

    def poll(self):
        while True:
            try:
                item=self.replies.get_nowait()
            except Empty:
                break
            if item[0]=="ready":
                self.ready=True
                if self.generation==0:
                    self.status.configure(text="지문을 움직이면 새 위치를 계산합니다")
            elif item[0]=="result":
                _,tag,scene,impression,seconds=item
                if tag==self.generation:
                    self.draw(scene,impression)
                    self.status.configure(text=f"실제 그래디언트 결과  ·  {seconds:.1f}초")
            elif item[0]=="error":
                self.status.configure(text="SDXL 계산을 시작할 수 없어요")
                print(item[1],flush=True)
        self.window.after(45,self.poll)

    def close(self):
        self.jobs.put(None)
        self.window.destroy()


if __name__=="__main__":
    project=Path(__file__).resolve().parents[2]
    os.environ.setdefault("HF_HOME",str(project/".venv/huggingface"))
    os.environ.setdefault("HF_HUB_OFFLINE","1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--study",type=Path,default=project/"runs/e12-gradient-print/solar-arc")
    app=tk.Tk()
    Desktop(app,cli.parse_args().study)
    app.mainloop()
