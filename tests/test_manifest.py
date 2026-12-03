import multiprocessing as mp
from pathlib import Path

from shadowgen.manifest import RunRecord, append_record, read_records


def _rec(i: int) -> RunRecord:
    return RunRecord(
        stage="unit", seed=i, config={"seed": i, "path": Path("/x")}, outputs=[f"o{i}.png"],
        metrics={"clip": 0.1 * i}, runtime_s=1.5, peak_vram_mib=123.0,
    )


def test_append_and_read_back(tmp_path):
    path = tmp_path / "sub" / "manifest.jsonl"
    append_record(path, _rec(1))
    append_record(path, _rec(2))
    rows = read_records(path)
    assert [r["seed"] for r in rows] == [1, 2]
    assert rows[0]["config"]["path"] == "/x"
    assert rows[1]["outputs"] == ["o2.png"]
    assert rows[0]["timestamp"]


def test_read_missing_file_is_empty(tmp_path):
    assert read_records(tmp_path / "none.jsonl") == []


def _worker(path: str, start: int) -> None:
    for i in range(start, start + 50):
        append_record(Path(path), _rec(i))


def test_concurrent_appends_do_not_interleave(tmp_path):
    path = tmp_path / "manifest.jsonl"
    procs = [mp.Process(target=_worker, args=(str(path), k * 50)) for k in range(4)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    rows = read_records(path)
    assert sorted(r["seed"] for r in rows) == list(range(200))
