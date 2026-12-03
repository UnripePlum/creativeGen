"""The shadow gallery lists each composite beside its lines file."""

from pathlib import Path

from shadowgen.report.gallery import collect_cards, write_shadow_gallery


def test_collect_pairs_composite_with_lines_and_skips_sheets(tmp_path: Path):
    pair = tmp_path / "drawing_place" / "place1" / "images" / "teapot" / "a-bird"
    pair.mkdir(parents=True)
    (pair / "composite.png").write_bytes(b"c")
    (pair / "lines.png").write_bytes(b"l")
    sheet = tmp_path / "drawing_place" / "place1" / "sheets"
    sheet.mkdir()
    (sheet / "draw_composite.png").write_bytes(b"s")
    (sheet / "draw_lines.png").write_bytes(b"s")
    lone = tmp_path / "drawing_bird" / "duck1"
    lone.mkdir(parents=True)
    (lone / "composite.png").write_bytes(b"c")

    cards = collect_cards(tmp_path)
    assert [card.title for card in cards] == ["teapot / a-bird"]
    assert cards[0].composite.endswith("teapot/a-bird/composite.png")
    assert cards[0].lines.endswith("teapot/a-bird/lines.png")


def test_page_links_images_relative_to_the_scan_root(tmp_path: Path):
    pair = tmp_path / "drawing_pig" / "pig1"
    pair.mkdir(parents=True)
    (pair / "composite.png").write_bytes(b"c")
    (pair / "lines.png").write_bytes(b"l")
    page = tmp_path / "shadow_gallery.html"
    write_shadow_gallery(page, collect_cards(tmp_path))
    text = page.read_text(encoding="utf-8")
    assert 'src="drawing_pig/pig1/composite.png"' in text
    assert 'src="drawing_pig/pig1/lines.png"' in text
    assert "그림자 그림" in text
