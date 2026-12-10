"""nvfp4 compute: W4A4 matmuls for Comfy ``nvfp4`` linears on the FP4 tensor cores, opt-in via ``nvfp4_compute``.

By default an :class:`~invokeai.backend.quantization.nvfp4.NVFP4Linear` decodes its packed 4-bit weight to the
compute dtype on every forward and multiplies in bf16/fp16, which is slower than a dense bf16 layer: the decode is
extra work and nothing runs in 4 bits. With ``nvfp4_compute`` on, the layer instead quantizes its *activation* to
nvfp4 as well (one Triton pass, ``nvfp4_matmul_kernels``) and multiplies on the FP4 tensor cores through
``torch._scaled_mm``. The checkpoint's weight, block scales and global scale go to cuBLAS exactly as stored: ComfyUI
already writes the block scales in cuBLAS's tiled layout, and its nibble order works as long as the activation is
packed the same way. Measured on a GB10 (sm_121) with Krea-2's MLP layers at 4608 tokens: ~3x the decoded path.

That changes numerics, which is why it is opt-in: the activation is rounded to 4 bits per element as well, so images
differ from the decoded path at the same seed. Against the decoded path a layer measures ~8-10 % relative output
error on random activations; the weight itself is not changed.

Memory: a call never needs more than the decoded path's per-forward transient (``NVFP4Linear.dequant_transient_bytes``):
rows are quantized and multiplied in chunks sized to stay below it (``_chunk_rows``). A layer whose weight partial
loading left in RAM streams it to the GPU per call, as the decoded path does.

Failures never fail a generation the decoded path could finish:

* An out-of-memory error propagates: the fallback would need more.
* A Triton cache ``OSError`` falls back for that call; repeated ones retire the device (see ``triton_kernels``).
* Any other error retires the device for nvfp4 compute until restart, with one warning.
* The first call per layer shape and dtype compares a slice of its rows with the decoded path and retires the device if
  they disagree by more than ``_FIRST_CALL_MAX_ERROR``.
"""

import functools
import importlib
import logging
import math
import threading
from collections.abc import Callable
from types import ModuleType

import torch

from invokeai.backend.util.logging import InvokeAILogger
from invokeai.backend.util.oom import is_oom_error
from invokeai.backend.util.triton_kernels import (
    TRITON_REQUIREMENT,
    FailureOutcome,
    TritonKernelHealth,
    is_missing_triton,
    relative_error,
)

logger = InvokeAILogger.get_logger(__name__)

_KERNELS_MODULE = "invokeai.backend.quantization.nvfp4_matmul_kernels"
_HALF_PRECISION = (torch.float16, torch.bfloat16)
# Block-scaled FP4 GEMMs: Blackwell (sm_100 datacenter, sm_120/121 workstation and GB10). Measured on sm_121 only.
_MIN_CAPABILITY = (10, 0)
# Largest relative L2 difference between a shape's first FP4 result and the decoded path. W4A4 measures ~0.08-0.10 on
# random activations and more on real ones with outlier channels; a broken kernel lands near 1 or above (all-zero
# output scores exactly 1, an unrelated one of the same magnitude ~1.4, a wrong scale far more).
_FIRST_CALL_MAX_ERROR = 0.5
# Rows of a shape's first call recomputed on the decoded path for that comparison, from the end of the input.
_FIRST_CALL_ROWS = 256
# Smallest chunk worth a GEMM launch, whatever the memory bound says.
_MIN_CHUNK_ROWS = 128

_nvfp4_compute_override: bool | None = None


def set_nvfp4_compute_enabled(enabled: bool | None) -> None:
    """Override the configured setting process-wide. Pass ``None`` to revert to the config value."""
    global _nvfp4_compute_override
    _nvfp4_compute_override = enabled


def is_nvfp4_compute_enabled() -> bool:
    if _nvfp4_compute_override is not None:
        return _nvfp4_compute_override
    try:
        from invokeai.app.services.config.config_default import get_config

        return bool(get_config().nvfp4_compute)
    except Exception:
        # Backend code may run outside a configured app (scripts, tests). Default to the decoded path.
        return False


_health = TritonKernelHealth()
_lock = threading.Lock()
_available: dict[torch.device, bool] = {}


@functools.cache
def _load_kernels() -> ModuleType | str:
    """The kernels module, or why it cannot be imported. Cached: an install does not gain Triton while running."""
    try:
        return importlib.import_module(_KERNELS_MODULE)
    except ModuleNotFoundError as e:
        if is_missing_triton(e):
            return f"it needs {TRITON_REQUIREMENT}"
        return f"loading its kernels failed ({e!r})"
    except Exception as e:
        return f"loading Triton failed ({e!r})"


def _unavailable_reason(device: torch.device) -> tuple[str, int] | None:
    """Why FP4 compute cannot run on ``device``, and how loudly to say so; None where it can."""
    if device.type != "cuda" or torch.version.hip is not None:
        return "it runs on NVIDIA GPUs only", logging.INFO
    if not hasattr(torch, "float4_e2m1fn_x2"):
        return f"this PyTorch ({torch.__version__}) has no FP4 dtype", logging.INFO
    major, minor = torch.cuda.get_device_capability(device)
    if (major, minor) < _MIN_CAPABILITY:
        required = ".".join(map(str, _MIN_CAPABILITY))
        return (
            f"it needs FP4 tensor cores (compute capability {required} or newer), this GPU has {major}.{minor}",
            logging.INFO,
        )
    kernels = _load_kernels()
    return (kernels, logging.WARNING) if isinstance(kernels, str) else None


def _kernels_available(device: torch.device) -> bool:
    available = _available.get(device)
    if available is None:
        with _lock:
            available = _available.get(device)
            if available is None:
                unavailable = _unavailable_reason(device)
                available = unavailable is None
                _available[device] = available
                if unavailable is not None:
                    reason, level = unavailable
                    logger.log(
                        level,
                        f"nvfp4_compute is enabled, but not used on {device}: {reason}. nvfp4 layers there decode "
                        "their weights per forward.",
                    )
    return available and not _health.is_retired(device)


def can_use_nvfp4_matmul(x: torch.Tensor, in_features: int) -> bool:
    """Whether a forward of ``x`` through an nvfp4 layer of this width may run on the FP4 tensor cores.

    Every condition falls back to the decoded path rather than raising. Checked per forward, cheap ones first.
    """
    if not is_nvfp4_compute_enabled():
        return False
    if x.dtype not in _HALF_PRECISION or x.numel() == 0:
        return False
    if x.shape[-1] != in_features or x.stride(-1) != 1:
        return False
    if torch.is_grad_enabled() and x.requires_grad:
        return False
    if torch.is_autocast_enabled(x.device.type):
        return False
    return _kernels_available(x.device)


def _chunk_rows(in_features: int, out_features: int, budget_bytes: int) -> int:
    """Rows quantized and multiplied at once so their packed copy, scales and the GEMM's own output stay within
    ``budget_bytes``, the decoded path's per-forward transient. The GEMM output is counted at 4 bytes per element: fp16
    inputs accumulate it in float32."""
    per_row = in_features // 2 + in_features // 16 + 4 * out_features
    return max(_MIN_CHUNK_ROWS, budget_bytes // per_row)


def nvfp4_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_2: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    budget_bytes: int,
    fallback: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """``F.linear`` of ``x`` with an nvfp4 weight on the FP4 tensor cores, or ``fallback(x)`` where that failed.

    Call only where :func:`can_use_nvfp4_matmul` agreed. ``fallback`` computes the same layer on the decoded path for
    any rows of ``x``.
    """
    kernels = _load_kernels()
    assert not isinstance(kernels, str), "can_use_nvfp4_matmul() was not consulted"
    in_features = x.shape[-1]
    try:
        rows = x.view(-1, in_features)
    except RuntimeError:
        return fallback(x)
    device = x.device
    out_features = weight.shape[0]
    key = (device, x.dtype, out_features, in_features, bias is not None)

    failure: tuple[FailureOutcome, str] | None = None
    out = torch.empty((rows.shape[0], out_features), dtype=x.dtype, device=device)
    try:
        weight, weight_scale, weight_scale_2 = weight.to(device), weight_scale.to(device), weight_scale_2.to(device)
        bias = bias.to(device) if bias is not None else None
        chunk = _chunk_rows(in_features, out_features, budget_bytes)
        for start in range(0, rows.shape[0], chunk):
            out[start : start + chunk] = kernels.nvfp4_rows(
                rows[start : start + chunk], weight, weight_scale, weight_scale_2, bias
            )
        if not _health.is_validated(key) and device.type == "cuda":
            # A fault the kernel raises asynchronously must surface here, inside this `try`, not in the reference
            # computation below.
            torch.cuda.synchronize(device)
    except Exception as e:
        failure = _kernel_failure(device, e)
    # Not inside the `try`: a decoded path that fails is not nvfp4 compute's failure.
    if failure is None and not _health.is_validated(key):
        failure = _validate(key, rows[-_FIRST_CALL_ROWS:], out[-_FIRST_CALL_ROWS:], fallback)
    if failure is None:
        _health.record_success(device)
        if _health.first_use(device):
            logger.info(f"nvfp4 compute: nvfp4 layers on {device} run on the FP4 tensor cores.")
        return out.view(*x.shape[:-1], out_features)

    del out
    outcome, error = failure
    if outcome is FailureOutcome.RETIRED:
        logger.warning(
            f"nvfp4 compute failed on {device} for a {out_features}x{in_features} layer, input {tuple(x.shape)} "
            f"{x.dtype} ({error}). nvfp4 layers on this device decode their weights until restart; set "
            "`nvfp4_compute: false` to stop using nvfp4 compute."
        )
    return fallback(x)


def _kernel_failure(device: torch.device, error: Exception) -> tuple[FailureOutcome, str]:
    """Account for a kernel exception and describe it. Out-of-memory errors propagate."""
    if isinstance(error, RuntimeError) and is_oom_error(error):
        raise error
    return _health.record_failure(device, error), repr(error)


def _validate(
    key: tuple, rows: torch.Tensor, out: torch.Tensor, fallback: Callable[[torch.Tensor], torch.Tensor]
) -> tuple[FailureOutcome, str] | None:
    """Compare a shape's first FP4 rows with the decoded path; the failure to act on, or None.

    A reference that is not finite or all zero says nothing about the kernel: the shape stays unvalidated for a later
    call to check, and this call's result stands.
    """
    expected = fallback(rows)
    reference = torch.linalg.vector_norm(expected, dtype=torch.float32).item()
    if not math.isfinite(reference) or reference == 0.0:
        return None
    error = relative_error(out, expected)
    if not math.isfinite(error) or error > _FIRST_CALL_MAX_ERROR:
        mismatch = RuntimeError(f"its first result differs from the decoded path by {error:.2f} (relative L2)")
        return _health.record_failure(rows.device, mismatch), repr(mismatch)
    _health.mark_validated(key)
    return None
