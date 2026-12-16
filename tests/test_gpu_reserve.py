from types import SimpleNamespace

import pytest

from src.rag import gpu_reserve


class FakeCuda:
    def __init__(self, limit_mb, available=True):
        self.limit_mb, self.available, self.held = limit_mb, available, 0
        self.freed = []

    def is_available(self):
        return self.available


class FakeTorch:
    uint8 = "uint8"

    def __init__(self, limit_mb, available=True):
        self.cuda = FakeCuda(limit_mb, available)
        self.empty_cache_calls = 0

    def empty(self, size, dtype=None, device=None):
        mb = size // (1024 * 1024)
        if mb > self.cuda.limit_mb:
            raise RuntimeError("CUDA out of memory")
        self.cuda.held = mb
        return SimpleNamespace(mb=mb, numel=lambda: size)


def test_disabled_and_missing_cuda_do_nothing():
    assert gpu_reserve.reserve_gpu_memory(0, torch_module=FakeTorch(4096)) == 0
    assert gpu_reserve.reserve_gpu_memory(2048, torch_module=FakeTorch(4096, available=False)) == 0


def test_reserves_requested_size_and_keeps_allocator_cache():
    torch = FakeTorch(4096)
    assert gpu_reserve.reserve_gpu_memory(2048, torch_module=torch) == 2048
    assert torch.empty_cache_calls == 0


def test_backs_off_to_what_fits_and_never_raises():
    torch = FakeTorch(700)
    assert gpu_reserve.reserve_gpu_memory(2048, torch_module=torch, floor_mb=256) == 512
    assert gpu_reserve.reserve_gpu_memory(2048, torch_module=FakeTorch(100), floor_mb=256) == 0


def test_invalid_environment_value_is_ignored(monkeypatch):
    monkeypatch.setenv("GPU_RESERVE_MB", "lots")
    assert gpu_reserve.configured_reserve_mb() == 0
    monkeypatch.setenv("GPU_RESERVE_MB", "-5")
    assert gpu_reserve.configured_reserve_mb() == 0
    monkeypatch.setenv("GPU_RESERVE_MB", "2048")
    assert gpu_reserve.configured_reserve_mb() == 2048
    monkeypatch.setenv("GPU_RESERVE_MB", "999999")
    assert gpu_reserve.configured_reserve_mb() == 16384
