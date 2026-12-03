"""Arrange the two measured SDXL corrections as a single comparative print."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def make_gallery(folder):
    report=json.loads((folder/"trace.json").read_bytes())
    sheet=Image.new("RGB", (1570,944), "#ede6d8")
    draw=ImageDraw.Draw(sheet)
    heading=ImageFont.truetype("malgunbd.ttf", 49)
    section=ImageFont.truetype("malgunbd.ttf", 27)
    label=ImageFont.truetype("malgunbd.ttf", 21)
    detail=ImageFont.truetype("malgun.ttf", 20)
    ink="#162f3b"
    quiet="#50626a"
    accent="#85513a"
    x=(45,545,1045)
    width,height=(480,303)
    shared_crop=(24,22,763,493)
    draw.text((45,39),"한 장면의 두 지문",font=heading,fill=ink)
    draw.text((48,110),"같은 그림에 건 두 가지 수정 요구가 모델에 남긴 흔적",font=detail,fill=quiet)
    draw.line((45,154,1524,154),fill="#b9ae9c",width=1)

    def panel(path, column, y):
        base=Image.open(folder/path).convert("RGB").crop(shared_crop)
        sheet.paste(base.resize((width,height),Image.Resampling.LANCZOS),(x[column],y))

    for col,(title,asset) in enumerate((("원본", "original.png"),
                                       ("달을 밝히기", "moon-print.png"),
                                       ("물 위 반사를 밝히기", "reflection-print.png"))):
        draw.text((x[col],172),title,font=section,fill=ink)
        panel(asset,col,222)

    draw.text((x[0],551),"같은 초기 상태에서 다시 생성",font=label,fill=ink)
    draw.text((x[0],591),"오른쪽 두 인쇄물은 실제 그래디언트로 만든 지문.",font=detail,fill=quiet)
    draw.text((x[0],626),"아래 두 풍경은 그 그래디언트로 한 번 수정한 결과.",font=detail,fill=quiet)
    for i,name in enumerate(("moon","reflection"),1):
        edit=Image.open(folder/f"{name}-edit.png").convert("RGB").crop(shared_crop)
        small=edit.resize((width,height),Image.Resampling.LANCZOS)
        sheet.paste(small,(x[i],546))
        stats=report["brightness"][name]
        gain=stats["final_luminance_gain"]
        other=next(iter(stats["other_region_change"].values()))
        values=(gain,other) if name=="moon" else (other,gain)
        draw.text((x[i],869),"달 {:+.3f}     반사 {:+.3f}".format(*values),font=label,fill=accent)
    draw.text((45,906),"밝기는 0–1 척도에서의 평균 변화량",font=detail,fill=quiet)
    sheet.save(folder/"two-prints.png",optimize=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    make_gallery(parser.parse_args().folder)
