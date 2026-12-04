"""scripts/ffhq_fetch.first_photos: which archive members become training photos."""
import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("huggingface_hub")
_SPEC = importlib.util.spec_from_file_location("ffhq_fetch", Path(__file__).parent.parent / "scripts" / "ffhq_fetch.py")
ffhq_fetch = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ffhq_fetch)


def test_first_photos_orders_by_file_name_and_skips_other_files():
    names = ["b/00069.png", "notes.txt", "a/00126.PNG", "b/00033.png"]
    assert ffhq_fetch.first_photos(names, 2) == ["b/00033.png", "b/00069.png"]


def test_first_photos_returns_all_when_fewer_than_count():
    assert ffhq_fetch.first_photos(["00001.jpg"], 5) == ["00001.jpg"]
