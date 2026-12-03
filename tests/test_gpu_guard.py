import fcntl
import os

import pytest

from shadowgen.gpu_guard import GpuWaitTimeout, gpu_session


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


def test_waits_until_foreign_memory_drops(tmp_path):
    readings = iter([4000, 2000, 100])
    clock = FakeClock()
    with gpu_session(
        tmp_path / "gpu.lock", 500, 10, 0, query=lambda: next(readings),
        sleep=clock.sleep, clock=clock, log=lambda _m: None,
    ):
        entered_at = clock()
    assert entered_at == 20  # two polls of 10 s


def test_times_out_when_gpu_stays_busy(tmp_path):
    clock = FakeClock()
    with pytest.raises(GpuWaitTimeout):
        with gpu_session(
            tmp_path / "gpu.lock", 500, 10, 25, query=lambda: 9000,
            sleep=clock.sleep, clock=clock, log=lambda _m: None,
        ):
            pytest.fail("must not enter while busy")


def test_holds_exclusive_lock_and_releases_it(tmp_path):
    lock = tmp_path / "locks" / "gpu.lock"
    with gpu_session(lock, 500, 1, 0, query=lambda: 0, log=lambda _m: None):
        fd = os.open(lock, os.O_RDWR)
        try:
            with pytest.raises(BlockingIOError):
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(fd)
    fd = os.open(lock, os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)  # free again
    finally:
        os.close(fd)


def test_times_out_waiting_for_lock_held_elsewhere(tmp_path):
    lock = tmp_path / "gpu.lock"
    lock.touch()
    other = os.open(lock, os.O_RDWR)
    fcntl.flock(other, fcntl.LOCK_EX)
    clock = FakeClock()
    try:
        with pytest.raises(GpuWaitTimeout):
            with gpu_session(lock, 500, 5, 12, query=lambda: 0,
                             sleep=clock.sleep, clock=clock, log=lambda _m: None):
                pytest.fail("must not enter while lock is held")
    finally:
        os.close(other)
