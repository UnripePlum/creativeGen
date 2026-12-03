"""Summarize paired caption errors with intervals resampled by noise seed."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

LABELS = {
    "portrait": "Generated Mona Lisa",
    "plain-print": "Generated fingerprint",
    "original": "Original 12 traces",
    "woven": "Fingerprint woven into the traces",
    "diffusion": "Scale-guided SDXL output",
}
COLORS = {"fingerprint":"#c02b57","waveforms":"#286f98","eye":"#947019"}


def describe(config, seed=62036):
    rng=np.random.default_rng(seed)
    output=[]
    for item, widths in config["data"].items():
        for width,result in widths.items():
            matrices=np.asarray([row["errors"] for row in result["paired"]],dtype=np.float64)
            seeds=np.array([row["seed"] for row in result["paired"]])
            rest=matrices[...,1:]-matrices[...,:1]
            grouped=np.stack([rest[seeds==s].mean(axis=(0,1)) for s in np.unique(seeds)])
            indices=rng.integers(0,len(grouped),size=(4000,len(grouped)))
            low,high=np.quantile(grouped[indices].mean(axis=1),(.025,.975),axis=0)
            for index,caption in enumerate(config["names"][1:]):
                output.append(dict(item=item,width=int(width),caption=caption,
                                   mean=float(grouped[:,index].mean()*1000),
                                   low=float(low[index]*1000),high=float(high[index]*1000)))
    return output


def draw(config,rows,output):
    chart=Image.new("RGB",(1480,945),"#fbfaf7")
    pen=ImageDraw.Draw(chart)
    h1=ImageFont.truetype("segoeuib.ttf",38)
    h2=ImageFont.truetype("segoeuib.ttf",23)
    label=ImageFont.truetype("segoeui.ttf",19)
    small=ImageFont.truetype("segoeui.ttf",16)
    ink, muted="#242827","#5c645f"
    pen.text((65,34),"SDXL caption evidence across display sizes",font=h1,fill=ink)
    pen.text((65,94),"Error difference × 1,000. Negative values favor the caption over Mona Lisa.",font=label,fill=muted)
    lower=int(np.floor(min(row["low"] for row in rows)))
    upper=int(np.ceil(max(row["high"] for row in rows)))
    widths=config["widths"]
    for i,item in enumerate(config["data"]):
        x,y=65+(i%3)*468,152+(i//3)*365
        pen.text((x,y),LABELS.get(item,item),font=h2,fill=ink)
        left,top,right,bottom=x+48,y+51,x+417,y+273
        px=lambda width: left+(width-min(widths))/(max(widths)-min(widths))*(right-left)
        py=lambda value: bottom-(value-lower)/(upper-lower)*(bottom-top)
        for tick in range(lower,upper+1):
            fy=py(tick)
            pen.line((left,fy,right,fy),fill="#918f84" if tick==0 else "#dedcd2",width=2 if tick==0 else 1)
            pen.text((left-12,fy),str(tick),font=small,anchor="rm",fill=muted)
        for width in widths:
            pen.text((px(width),bottom+15),str(width),font=small,anchor="mt",fill=muted)
        for name,color in COLORS.items():
            conditions=sorted((row for row in rows if row["item"]==item and row["caption"]==name),
                              key=lambda row:row["width"])
            coordinates=[(px(row["width"]),py(row["mean"])) for row in conditions]
            pen.line(coordinates,fill=color,width=3)
            for (cx,cy),row in zip(coordinates,conditions):
                lo,hi=py(row["low"]),py(row["high"])
                pen.line((cx,lo,cx,hi),fill=color,width=2)
                pen.line((cx-4,lo,cx+4,lo),fill=color,width=2)
                pen.line((cx-4,hi,cx+4,hi),fill=color,width=2)
                pen.ellipse((cx-4,cy-4,cx+4,cy+4),fill=color)
    pen.text((65,870),"Display width in pixels. Error bars resample matched noise seeds.",font=label,fill=muted)
    for index,(name,color) in enumerate(COLORS.items()):
        x=860+index*161
        pen.line((x,882,x+29,882),fill=color,width=4)
        pen.text((x+37,882),name,font=label,anchor="lm",fill=ink)
    chart.save(output/"caption-evidence.png")


def main(scores,output):
    config=json.loads(scores.read_text(encoding="utf-8"))
    output.mkdir(parents=True,exist_ok=True)
    rows=describe(config)
    with (output/"paired-summary.csv").open("w",newline="",encoding="utf-8") as table:
        writer=csv.DictWriter(table,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    draw(config,rows,output)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    main(args.scores,args.output)
