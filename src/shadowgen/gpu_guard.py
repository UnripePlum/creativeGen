"""Serialise our GPU jobs and wait for the shared GPU to be idle.

Contract
--------
``gpu_session(lock_path, max_foreign_mib, poll_interval_s, max_wait_s, query=...)`` is a
context manager that
  1. takes an exclusive cross-process ``flock`` on ``lock_path`` (our jobs never overlap), then
  2. polls ``query()`` (GPU memory in use, MiB) until it is <= ``max_foreign_mib``.
While we hold the lock no other job of ours runs, so any memory in use is foreign.
It never touches other processes. Raises :class:`GpuWaitTimeout` if ``max_wait_s > 0``
elapses first.

CLI: ``python -m shadowgen.gpu_guard [--exp FILE] [key=value ...] -- <cmd...>``
runs ``cmd`` inside a session and exits with its return code.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Iterator, Sequence

from shadowgen.config import Config, add_config_arguments, load_config_from_args

GpuMemoryQuery = Callable[[], int]
NVIDIA_SMI_CMD = ("nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits")


class GpuWaitTimeout(TimeoutError):
    pass


def nvidia_smi_used_mib() -> int:
    """Total GPU memory in use (MiB) summed over visible GPUs, via nvidia-smi."""
    out = subprocess.run(NVIDIA_SMI_CMD, check=True, capture_output=True, text=True).stdout
    return sum(int(line.strip()) for line in out.splitlines() if line.strip())


@contextlib.contextmanager
def gpu_session(
    lock_path: Path,
    max_foreign_mib: int,
    poll_interval_s: float,
    max_wait_s: float,
    query: GpuMemoryQuery = nvidia_smi_used_mib,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    log: Callable[[str], None] = lambda msg: print(f"[gpu_guard] {msg}", file=sys.stderr),
) -> Iterator[None]:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    deadline = clock() + max_wait_s if max_wait_s > 0 else None

    def check_deadline(what: str) -> None:
        if deadline is not None and clock() >= deadline:
            raise GpuWaitTimeout(f"gave up waiting for {what} after {max_wait_s}s")

    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        announced = False
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if not announced:
                    log(f"another shadowgen job holds {lock_path}; waiting")
                    announced = True
                check_deadline("the GPU lock")
                sleep(poll_interval_s)
        try:
            while True:
                used = query()
                if used <= max_foreign_mib:
                    break
                log(f"GPU busy: {used} MiB in use by other processes (> {max_foreign_mib}); waiting")
                check_deadline("an idle GPU")
                sleep(poll_interval_s)
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def gpu_session_from_config(cfg: Config, **kwargs) -> contextlib.AbstractContextManager[None]:
    g = cfg.gpu_guard
    return gpu_session(
        cfg.paths.locks / g.lock_file, g.max_foreign_mib, g.poll_interval_s, g.max_wait_s, **kwargs
    )


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        print("usage: python -m shadowgen.gpu_guard [--exp FILE] [k=v ...] -- <cmd...>", file=sys.stderr)
        return 2
    split = argv.index("--")
    cmd = argv[split + 1 :]
    if not cmd:
        print("gpu_guard: missing command after --", file=sys.stderr)
        return 2
    parser = argparse.ArgumentParser(prog="shadowgen.gpu_guard")
    add_config_arguments(parser)
    cfg = load_config_from_args(parser.parse_args(argv[:split]))
    with gpu_session_from_config(cfg):
        return subprocess.run(cmd).returncode


if __name__ == "__main__":
    raise SystemExit(main())
