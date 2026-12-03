import json

from shadowgen.report.review_samples import RatingItem, write_review_samples


def test_review_samples_json_shape(tmp_path):
    items = [RatingItem("abc", "a snail", "img/abc_c.jpg", "img/abc_l.jpg"),
             RatingItem("def", "한글 주제", "img/def_c.jpg", "img/def_l.jpg")]
    path = write_review_samples(tmp_path / "review" / "samples.json", "full+strength", items)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["run"] == "full+strength"
    assert data["items"][0] == {"sample_id": "abc", "subject": "a snail",
                                "composite": "img/abc_c.jpg", "lines": "img/abc_l.jpg"}
    assert data["items"][1]["subject"] == "한글 주제"
