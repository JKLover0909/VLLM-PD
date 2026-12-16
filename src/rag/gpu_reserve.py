"""Hold GPU memory for this process after the models are loaded.

Memory freed by PyTorch tensors stays in the process allocator cache unless
``torch.cuda.empty_cache()`` is called. Allocating one large block and dropping
it therefore keeps that memory available to embedding and OCR instead of the
other processes sharing the GPU. It does not stop another process from taking
memory that is already free, nor survive a container restart.
"""

import logging
import os

logger = logging.getLogger(__name__)

MAX_RESERVE_MB = 16384
_STEP_MB = 256


def configured_reserve_mb() -> int:
    try:
        value = int(os.getenv("GPU_RESERVE_MB", "0"))
    except ValueError:
        return 0
    return max(0, min(value, MAX_RESERVE_MB))


def reserve_gpu_memory(megabytes: int, *, torch_module=None, floor_mb: int = _STEP_MB) -> int:
    """Return the number of MiB reserved; never raises."""
    if megabytes <= 0:
        return 0
    try:
        torch = torch_module
        if torch is None:
            import torch
        if not torch.cuda.is_available():
            return 0
        size = megabytes
        while size >= floor_mb:
            try:
                block = torch.empty(size * 1024 * 1024, dtype=torch.uint8, device="cuda")
            except RuntimeError:
                size = (size // 2 // _STEP_MB) * _STEP_MB  # strictly smaller each pass
                continue
            reserved = block.numel() // (1024 * 1024)
            del block  # stays in PyTorch's cache; do not call empty_cache()
            logger.info("Reserved %d MiB of GPU memory for embedding/OCR.", reserved)
            return reserved
        logger.warning("Could not reserve GPU memory (requested %d MiB).", megabytes)
    except Exception:
        logger.warning("GPU reservation skipped.", exc_info=True)
    return 0
