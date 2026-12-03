import json
import math

from shadowgen.metrics.label_agreement import load_label_files, variant_agreement
from shadowgen.report.review_page import REQUIRED_STRINGS, ReviewItem, write_review_page
from shadowgen.report.samples import sample_id


def _labels(tmp_path, name, rater, labels):
    p = tmp_path / name
    p.write_text(json.dumps({"run": "r", "rater": rater, "timestamp": "t",
                             "labels": [{"sample_id": s, "rating": v} for s, v in labels]}))
    return p


def test_synthetic_labels_rank_the_informative_metric_first(tmp_path):
    truth = [2, 2, 2, 1, 0, 0, 0, 1, 2, 0]
    rows = [
        {"sample_id": f"s{i}", "good": t + 0.1 * i, "noise": (7 * i) % 5, "x.rank": 3 - t}
        for i, t in enumerate(truth)
    ]
    f = _labels(tmp_path, "a.json", "kim", [(f"s{i}", t) for i, t in enumerate(truth)])
    table = variant_agreement(rows, load_label_files([f]), ["noise", "good", "x.rank"], 3, 1.5, 0.5)
    by = {e["metric"]: e for e in table}
    assert table[0]["auc"] == 1.0 and table[-1]["metric"] == "noise"
    assert by["good"]["spearman"] > 0.9 and by["good"]["top_3_rated_2"] == 3
    assert by["x.rank"]["auc"] == 1.0  # lower rank = better, negated internally
    assert by["good"]["n_pos"] == 4 and by["good"]["n_neg"] == 4


def test_multiple_raters_are_averaged_and_later_file_wins(tmp_path):
    a1 = _labels(tmp_path, "a1.json", "kim", [("s0", 0), ("s1", 2)])
    a2 = _labels(tmp_path, "a2.json", "kim", [("s0", 2)])
    b = _labels(tmp_path, "b.json", "lee", [("s0", 1)])
    r = load_label_files([a1, a2, b])
    assert r == {"s0": 1.5, "s1": 2.0}


def test_auc_is_nan_without_negatives(tmp_path):
    f = _labels(tmp_path, "a.json", "kim", [("s0", 2), ("s1", 2)])
    rows = [{"sample_id": "s0", "m": 1.0}, {"sample_id": "s1", "m": 2.0}]
    assert math.isnan(variant_agreement(rows, load_label_files([f]), ["m"], 1, 1.5, 0.5)[0]["auc"])


def test_sample_id_is_stable_and_opaque():
    rec = {"stage": "st", "seed": 3, "metrics": {"run_name": "full", "shape": "mug",
                                                  "subject": "a cat", "method": "blob_init"}}
    sid = sample_id(rec)
    assert sid == sample_id(json.loads(json.dumps(rec))) and len(sid) == 12
    assert "blob" not in sid
    assert sample_id({**rec, "seed": 4}) != sid


def test_review_page_embeds_items_and_strings(tmp_path):
    strings = {k: f"<{k}>" for k in REQUIRED_STRINGS}
    page = write_review_page(tmp_path / "r.html", "run</script>", [ReviewItem("abc", "img/abc_c.jpg", "img/abc_l.jpg")], strings)
    html = page.read_text(encoding="utf-8")
    assert '"sample_id": "abc"' in html and "img/abc_c.jpg" in html
    assert "run<\\/script>" in html  # embedded JSON cannot close the script element
    assert "localStorage" in html and "try" in html
