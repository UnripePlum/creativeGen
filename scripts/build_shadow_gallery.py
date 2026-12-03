"""Write one HTML page of the saved shadow drawings.

Usage:
  python scripts/build_shadow_gallery.py
  python scripts/build_shadow_gallery.py --root outputs/spikes --out outputs/spikes/shadow_gallery.html
"""

from __future__ import annotations

import argparse
from pathlib import Path

from shadowgen.report.gallery import collect_cards, write_shadow_gallery


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("outputs/spikes"))
    parser.add_argument("--out", type=Path, default=Path("outputs/spikes/shadow_gallery.html"))
    args = parser.parse_args()
    cards = collect_cards(args.root)
    write_shadow_gallery(args.out, cards)
    print(f"{len(cards)} pictures -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
