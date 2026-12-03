"""Create a balanced multi-resolution version of the same procedural training prints."""

import argparse
import json
from pathlib import Path

from PIL import Image

WIDTHS=(480,512,544,576,608,640)


def main(source,output):
    output.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((source/"dataset.json").read_text(encoding="utf-8"))
    records=[]
    for row in manifest["records"]:
        with Image.open(source/row["file"]) as image:
            for width in WIDTHS:
                size=(width,width*3//2)
                name=f"{Path(row['file']).stem}-{width}.png"
                image.resize(size,Image.Resampling.LANCZOS).save(output/name)
                records.append(dict(row,file=name,size=list(size)))
    (output/"dataset.json").write_text(json.dumps(manifest|dict(records=records,resolutions=WIDTHS),indent=2)+"\n",
                                      encoding="utf-8")
    print(f"{len(records)} resized examples from {len(manifest['records'])} source renders",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    main(args.source,args.output)
