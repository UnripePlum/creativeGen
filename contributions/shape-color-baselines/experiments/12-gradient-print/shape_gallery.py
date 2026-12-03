"""Show the visible edits at both scene scale and at the same two crops."""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def board(folder):
    cream="#eee8da"
    ink="#193444"
    muted="#52666d"
    dark=Image.new("RGB", (1570,1003),cream)
    pen=ImageDraw.Draw(dark)
    heading=ImageFont.truetype("malgunbd.ttf",45)
    section=ImageFont.truetype("malgunbd.ttf",24)
    note=ImageFont.truetype("malgun.ttf",18)
    assets=("original.png","crescent.png","broken-reflection.png")
    titles=("원본", "보름달에서 초승달로", "둥근 반사에서 물결로")
    positions=(44,544,1044)
    pen.text((44,39),"한 장면의 두 가지 형태 수정",font=heading,fill=ink)
    for i,(filename,title,x) in enumerate(zip(assets,titles,positions)):
        picture=Image.open(folder/filename).convert("RGB")
        pen.text((x,115),title,font=section,fill=ink)
        scene=picture.crop((24,22,763,493)).resize((480,306),Image.Resampling.LANCZOS)
        dark.paste(scene,(x,158))
        for j,(caption,crop) in enumerate((("달",(354,42,455,145)),("물 위 반사",(327,325,479,421)))):
            k=x+244*j
            pen.text((k,483),caption,font=note,fill=muted)
            tile=picture.crop(crop)
            tile.thumbnail((236,155))
            scale=min(236/tile.width,155/tile.height)
            tile=tile.resize((round(tile.width*scale),round(tile.height*scale)),Image.Resampling.LANCZOS)
            dark.paste(tile,(k+(236-tile.width)//2,513+(155-tile.height)//2))
        if i:
            pen.text((x,710),"실제 역전파 값으로 만든 지문",font=note,fill=muted)
            source=folder/filename.replace(".png","-print.png")
            print_tile=Image.open(source).convert("RGB").crop((24,22,763,493))
            print_tile.thumbnail((480,245),Image.Resampling.LANCZOS)
            dark.paste(print_tile,(x+(480-print_tile.width)//2,741))
    pen.line((44,692,1523,692),fill="#b9ad9c",width=1)
    dark.save(folder/"shape-comparison.png",optimize=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    board(parser.parse_args().folder)
