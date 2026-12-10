"""nvfp4 compute: W4A4 matmuls behind `NVFP4Linear` (`backend.quantization.nvfp4_matmul`).

With `nvfp4_compute` off, on a device without FP4 tensor cores, or where the FP4 path fails, `NVFP4Linear` must produce
exactly what the decoded path produces. Where it runs, it must agree with the decoded path to within 4-bit activation
error, serve the model cache's wrapper and LoRA sidecars, and fall back -- never fail -- when it breaks.

The CPU tests run everywhere: a fake kernels module computing on the decoded weight stands in for the Triton kernel and
cuBLAS, so they establish the policy and the routing. `TestOnBlackwellGpu` exercises the real path on an NVIDIA GPU with
FP4 tensor cores (compute capability 10.0+) and Triton; it is marked `slow`, so run it with `-m slow`.
"""

import logging
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import invokeai.backend.quantization.nvfp4_matmul as nvfp4_matmul
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
    apply_custom_layers_to_model,
)
from invokeai.backend.model_manager.taxonomy import ModelFormat
from invokeai.backend.patches.layer_patcher import LayerPatcher
from invokeai.backend.patches.layers.lora_layer import LoRALayer
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw
from invokeai.backend.quantization.block_scale_tiles import block_scale_grid
from invokeai.backend.quantization.dequantizing_linear import DequantizingLinear, requires_sidecar_patching
from invokeai.backend.quantization.nvfp4 import NVFP4Linear, dequantize_nvfp4_weight
from invokeai.backend.util.triton_kernels import TritonKernelHealth

CPU = torch.device("cpu")
# E2M1 code -> value, as ComfyUI and cuBLAS read it.
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


def _layer(out_features: int = 256, in_features: int = 128, bias: bool = True, seed: int = 0) -> NVFP4Linear:
    """A layer with random codes, power-of-two block scales and global scale: every decoded weight is exact."""
    g = torch.Generator().manual_seed(seed)
    weight = torch.randint(0, 256, (out_features, in_features // 2), dtype=torch.uint8, generator=g)
    exponents = torch.randint(-3, 3, (out_features, in_features // 16), generator=g)
    scale = block_scale_grid(torch.pow(2.0, exponents.float()).to(torch.float8_e4m3fn).view(torch.uint8))
    return NVFP4Linear(
        weight,
        scale.view(torch.float8_e4m3fn),
        torch.tensor(0.125),
        bias=torch.randn(out_features, generator=g) if bias else None,
    )


def _decoded(layer: NVFP4Linear, x: torch.Tensor) -> torch.Tensor:
    return DequantizingLinear.forward(layer, x)


@pytest.fixture(autouse=True)
def _fresh_state(monkeypatch):
    """Each test starts with no override, no retired or validated devices, and nothing probed."""
    monkeypatch.setattr(nvfp4_matmul, "_health", TritonKernelHealth())
    monkeypatch.setattr(nvfp4_matmul, "_available", {})
    nvfp4_matmul.set_nvfp4_compute_enabled(None)
    yield
    nvfp4_matmul.set_nvfp4_compute_enabled(None)


class FakeKernels:
    """Stands in for `nvfp4_matmul_kernels`: the decoded weight in float32, scaled by `factor` to tell it apart."""

    def __init__(self, factor: float = 1.0, error: Exception | None = None):
        self.factor = factor
        self.error = error
        self.calls: list[tuple[int, ...]] = []

    def nvfp4_rows(self, rows, weight, weight_scale, weight_scale_2, bias):
        self.calls.append(tuple(rows.shape))
        if self.error is not None:
            raise self.error
        w = dequantize_nvfp4_weight(weight, weight_scale.view(torch.float8_e4m3fn), weight_scale_2, torch.float32)
        out = F.linear(rows.float(), w, None if bias is None else bias.float()) * self.factor
        return out.to(rows.dtype)


@pytest.fixture
def fake(monkeypatch):
    """nvfp4 compute on, the CPU treated as capable, and a fake kernels module."""
    kernels = FakeKernels()
    monkeypatch.setattr(nvfp4_matmul, "_load_kernels", lambda: kernels)
    monkeypatch.setattr(nvfp4_matmul, "_unavailable_reason", lambda device: None)
    nvfp4_matmul.set_nvfp4_compute_enabled(True)
    return kernels


def test_off_by_default_the_layer_decodes_and_never_reaches_the_kernels(monkeypatch):
    kernels = FakeKernels(factor=2.0)
    monkeypatch.setattr(nvfp4_matmul, "_load_kernels", lambda: kernels)
    monkeypatch.setattr(nvfp4_matmul, "_unavailable_reason", lambda device: None)
    layer, x = _layer(), torch.randn(5, 128, dtype=torch.bfloat16)
    assert not nvfp4_matmul.is_nvfp4_compute_enabled()
    assert torch.equal(layer(x), _decoded(layer, x))
    assert kernels.calls == []


def test_on_a_device_without_fp4_tensor_cores_the_layer_decodes_and_says_why_once(monkeypatch, caplog):
    nvfp4_matmul.set_nvfp4_compute_enabled(True)
    layer, x = _layer(), torch.randn(5, 128, dtype=torch.bfloat16)
    with caplog.at_level(logging.INFO):
        assert torch.equal(layer(x), _decoded(layer, x))
        layer(x)
    notices = [r for r in caplog.records if "nvfp4_compute is enabled, but not used" in r.getMessage()]
    assert len(notices) == 1 and "NVIDIA GPUs only" in notices[0].getMessage()


def test_enabled_the_layer_runs_on_the_kernels_with_its_buffers_as_stored(fake):
    layer, x = _layer(), torch.randn(2, 3, 128, dtype=torch.bfloat16)
    out = layer(x)
    assert fake.calls == [(6, 128)]
    assert not nvfp4_matmul._health.is_retired(CPU), "the result must be the kernels', not a fallback's"
    assert nvfp4_matmul._health.is_validated((CPU, torch.bfloat16, 256, 128, True))
    assert out.shape == (2, 3, 256) and out.dtype == torch.bfloat16
    torch.testing.assert_close(out, _decoded(layer, x), rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    "x",
    [
        pytest.param(torch.randn(4, 128), id="fp32"),
        pytest.param(torch.randn(4, 128, dtype=torch.bfloat16, requires_grad=True), id="needs-grad"),
        pytest.param(torch.randn(128, 4, dtype=torch.bfloat16).t(), id="non-contiguous"),
        pytest.param(torch.randn(0, 128, dtype=torch.bfloat16), id="empty"),
    ],
)
def test_inputs_the_fp4_path_does_not_cover_take_the_decoded_path(fake, x):
    layer = _layer()
    assert torch.equal(layer(x), _decoded(layer, x))
    assert fake.calls == []


def test_rows_beyond_the_memory_budget_are_multiplied_in_chunks(fake, monkeypatch):
    monkeypatch.setattr(nvfp4_matmul, "_MIN_CHUNK_ROWS", 1)
    layer = _layer()
    x = torch.randn(300, 128, dtype=torch.bfloat16)
    per_row = 128 // 2 + 128 // 16 + 4 * 256
    out = nvfp4_matmul.nvfp4_linear(
        x,
        layer.weight,
        layer.weight_scale,
        layer.weight_scale_2,
        layer.bias,
        budget_bytes=per_row * 128,
        fallback=lambda rows: _decoded(layer, rows),
    )
    assert fake.calls == [(128, 128), (128, 128), (44, 128)]
    assert not nvfp4_matmul._health.is_retired(CPU)
    torch.testing.assert_close(out, _decoded(layer, x), rtol=1e-2, atol=1e-2)


def test_a_kernel_error_falls_back_retires_the_device_and_warns_once(fake, caplog):
    fake.error = RuntimeError("boom")
    layer, x = _layer(), torch.randn(4, 128, dtype=torch.bfloat16)
    with caplog.at_level(logging.WARNING):
        assert torch.equal(layer(x), _decoded(layer, x))
        assert torch.equal(layer(x), _decoded(layer, x))
    assert len(fake.calls) == 1, "a retired device must not try the kernels again"
    warnings = [r for r in caplog.records if "nvfp4 compute failed" in r.getMessage()]
    assert len(warnings) == 1 and "boom" in warnings[0].getMessage()


def test_a_first_result_far_from_the_decoded_path_retires_the_device(fake, caplog):
    fake.factor = -1.0
    layer, x = _layer(), torch.randn(4, 128, dtype=torch.bfloat16)
    with caplog.at_level(logging.WARNING):
        assert torch.equal(layer(x), _decoded(layer, x))
    assert "differs from the decoded path" in caplog.text
    assert nvfp4_matmul._health.is_retired(CPU)


def test_a_validated_shape_is_not_compared_again(fake, monkeypatch):
    layer, x = _layer(), torch.randn(4, 128, dtype=torch.bfloat16)
    layer(x)
    compared = []
    monkeypatch.setattr(nvfp4_matmul, "_validate", lambda *args: compared.append(args))
    layer(x)
    assert compared == []


def test_out_of_memory_propagates_rather_than_falling_back_to_a_path_that_needs_more(fake):
    fake.error = torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")
    layer, x = _layer(), torch.randn(4, 128, dtype=torch.bfloat16)
    with pytest.raises(torch.OutOfMemoryError):
        layer(x)
    assert not nvfp4_matmul._health.is_retired(CPU)


def test_a_lora_sidecar_adds_its_residual_on_top_of_the_fp4_result(fake):
    torch.manual_seed(3)
    model = torch.nn.Module()
    model.proj = _layer()
    apply_custom_layers_to_model(model)
    up, down = torch.randn(256, 4), torch.randn(4, 128)
    lora = ModelPatchRaw(layers={"lora-proj": LoRALayer(up=up, mid=None, down=down, alpha=None, bias=None)})
    x = torch.randn(3, 128, dtype=torch.bfloat16)

    with LayerPatcher.apply_smart_model_patches(
        model=model,
        patches=[(lora, 0.5)],
        prefix="lora-",
        dtype=torch.bfloat16,
        force_sidecar_patching=requires_sidecar_patching(model, ModelFormat.Checkpoint),
    ):
        patched = model.proj(x)

    assert len(fake.calls) == 1, "the base output must come from the FP4 path"
    assert not nvfp4_matmul._health.is_retired(CPU)
    expected = _decoded(model.proj, x).float() + 0.5 * F.linear(x.float(), up @ down)
    torch.testing.assert_close(patched.float(), expected, rtol=2e-2, atol=0.5)


def test_the_setting_is_read_from_the_config(monkeypatch):
    monkeypatch.setattr(
        "invokeai.app.services.config.config_default.get_config", lambda: SimpleNamespace(nvfp4_compute=True)
    )
    assert nvfp4_matmul.is_nvfp4_compute_enabled()
    nvfp4_matmul.set_nvfp4_compute_enabled(False)
    assert not nvfp4_matmul.is_nvfp4_compute_enabled()


def _blackwell_unavailable_reason() -> str | None:
    if not torch.cuda.is_available():
        return "needs CUDA"
    if torch.cuda.get_device_capability(0) < (10, 0):
        return "needs FP4 tensor cores (compute capability 10.0+)"
    if not hasattr(torch, "float4_e2m1fn_x2"):
        return "needs a PyTorch with FP4 dtypes"
    try:
        import triton  # noqa: F401
    except ImportError:
        return "needs Triton"
    return None


def _reference_quantize(x: torch.Tensor, global_scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The kernel's quantization written in plain PyTorch, as an independent check of its bytes."""
    rows, k = x.shape
    xb = x.float().view(rows, k // 16, 16)
    scale = (xb.abs().amax(-1) / (6.0 * global_scale)).to(torch.float8_e4m3fn)
    applied = scale.float() * global_scale
    q = torch.where(applied[..., None] > 0, xb / applied[..., None], 0.0)
    midpoints = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=x.device)
    code = (q.abs()[..., None] > midpoints).sum(-1).to(torch.uint8) | ((q < 0).to(torch.uint8) << 3)
    code = code.view(rows, k)
    packed = (code[:, 0::2] << 4) | code[:, 1::2]
    padded = -(-rows // 128) * 128
    grid = torch.zeros(padded, k // 16, dtype=torch.uint8, device=x.device)
    grid[:rows] = scale.view(torch.uint8)
    return packed, block_scale_grid(grid).flatten()


@pytest.mark.slow
@pytest.mark.skipif(_blackwell_unavailable_reason() is not None, reason=str(_blackwell_unavailable_reason()))
class TestOnBlackwellGpu:
    DEVICE = torch.device("cuda:0")

    @pytest.fixture(autouse=True)
    def _enabled(self):
        nvfp4_matmul.set_nvfp4_compute_enabled(True)

    @pytest.mark.parametrize("rows", [1, 77, 128, 4097])
    def test_the_quantizer_writes_the_reference_bytes(self, rows):
        from invokeai.backend.quantization.nvfp4_matmul_kernels import quantize_activation

        torch.manual_seed(rows)
        x = torch.randn(rows, 512, device=self.DEVICE, dtype=torch.bfloat16) * 3
        global_scale = (x.abs().amax().float() / (6 * 448)).reshape(())
        codes, scales = quantize_activation(x, global_scale)
        expected_codes, expected_scales = _reference_quantize(x, global_scale)
        assert torch.equal(scales.view(torch.uint8), expected_scales)
        assert torch.equal(codes.view(torch.uint8), expected_codes)

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
    def test_an_activation_nvfp4_holds_exactly_gives_the_decoded_result(self, dtype):
        """Every 16-element block holds a +-6 and otherwise E2M1 values, so the activation quantizes without loss:
        any disagreement is nibble order, scale layout or a global scale, not rounding."""
        torch.manual_seed(0)
        layer = _layer(out_features=256, in_features=512).to(self.DEVICE)
        codes = torch.randint(0, 16, (300, 512), device=self.DEVICE)
        x = E2M1.to(self.DEVICE)[codes]
        x.view(300, 32, 16)[:, :, 0] = 6.0
        x = x.to(dtype)
        out = layer(x)
        expected = _decoded(layer, x.float()).to(dtype)
        assert nvfp4_matmul._health.is_validated((self.DEVICE, dtype, 256, 512, True))
        # fp16 accumulates the GEMM output in float32 and rounds once. bf16 rounds the raw GEMM sum and again after the
        # global scales, so an element may land one bf16 step away: far below the 4-bit error, and not a layout error,
        # which moves every element.
        step = 2.0**-7 if dtype == torch.bfloat16 else 1e-3
        torch.testing.assert_close(out.float(), expected.float(), rtol=step, atol=step * expected.abs().max().item())

    @pytest.mark.parametrize("rows", [1, 77, 4097])
    def test_random_activations_stay_within_4_bit_error_of_the_decoded_path(self, rows):
        torch.manual_seed(rows)
        layer = _layer(out_features=512, in_features=1024, seed=rows).to(self.DEVICE)
        x = torch.randn(rows, 1024, device=self.DEVICE, dtype=torch.bfloat16)
        out = layer(x)
        expected = _decoded(layer, x)
        error = (torch.linalg.vector_norm((out - expected).float()) / torch.linalg.vector_norm(expected.float())).item()
        assert error < 0.15
        assert not nvfp4_matmul._health.is_retired(self.DEVICE)
