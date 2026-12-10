"""A sidecar LoKR on a Linear is applied as ``w1 @ X @ w2.T`` without materializing ``kron(w1, w2)``.

Every case is held to the dense update ``kron(w1, w2) * weight * scale`` computed independently of the code under
test, and the covered cases must not build that update at all (``LoKRLayer.get_weight`` is made to raise).
"""

import pytest
import torch
import torch.nn.functional as F

from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.custom_modules.custom_linear import (
    linear_lokr_forward,
)
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
    apply_custom_layers_to_model,
)
from invokeai.backend.patches.layer_patcher import LayerPatcher
from invokeai.backend.patches.layers.lokr_layer import LoKRLayer
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw
from invokeai.backend.quantization.int8_convrot import Int8ConvrotLinear


def _lokr(
    out1: int,
    in1: int,
    out2: int,
    in2: int,
    *,
    factor_w1: bool = False,
    factor_w2: bool = False,
    rank: int = 3,
    alpha: float | None = None,
    bias: torch.Tensor | None = None,
) -> LoKRLayer:
    def factor(
        rows: int, cols: int, split: bool
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        if split:
            return None, torch.randn(rows, rank) * 0.3, torch.randn(rank, cols) * 0.3
        return torch.randn(rows, cols) * 0.3, None, None

    w1, w1_a, w1_b = factor(out1, in1, factor_w1)
    w2, w2_a, w2_b = factor(out2, in2, factor_w2)
    return LoKRLayer(w1=w1, w1_a=w1_a, w1_b=w1_b, w2=w2, w2_a=w2_a, w2_b=w2_b, t2=None, alpha=alpha, bias=bias)


def _dense_update(layer: LoKRLayer, weight: float) -> torch.Tensor:
    """``kron(w1, w2) * weight * scale``, written out from the factors."""
    w1 = layer.w1 if layer.w1 is not None else layer.w1_a @ layer.w1_b
    w2 = layer.w2 if layer.w2 is not None else layer.w2_a @ layer.w2_b
    return torch.kron(w1, w2) * weight * layer.scale()


def _patched(model: torch.nn.Module, layer: LoKRLayer, weight: float, x: torch.Tensor) -> torch.Tensor:
    patch = ModelPatchRaw(layers={"lokr-proj": layer})
    with LayerPatcher.apply_smart_model_patches(
        model=model, patches=[(patch, weight)], prefix="lokr-", dtype=x.dtype, force_sidecar_patching=True
    ):
        return model.proj(x)


@pytest.fixture
def no_dense_update(monkeypatch):
    """Fail any test that builds the full ``[out, in]`` update."""

    def refuse(self, orig_weight):
        raise AssertionError("the dense LoKR update was materialized")

    monkeypatch.setattr(LoKRLayer, "get_weight", refuse)


VARIANTS = {
    "full": {},
    "factored-w1": {"factor_w1": True},
    "factored-w2": {"factor_w2": True},
    "factored-both": {"factor_w1": True, "factor_w2": True},
    "alpha": {"factor_w2": True, "alpha": 6.0},
}
# (out1, in1, out2, in2): a small w1 beside a large w2, as LyCORIS factorizes by default, and the reverse, so both
# matmul orders run.
SHAPES = {"small-w1": (4, 4, 24, 16), "large-w1": (24, 16, 4, 4), "rectangular": (2, 8, 48, 6)}


@pytest.mark.parametrize("shape", SHAPES.values(), ids=SHAPES.keys())
@pytest.mark.parametrize("variant", VARIANTS.values(), ids=VARIANTS.keys())
def test_a_sidecar_lokr_matches_its_dense_update_without_building_it(variant, shape, no_dense_update):
    torch.manual_seed(0)
    out1, in1, out2, in2 = shape
    layer = _lokr(*shape, **variant)
    model = torch.nn.Module()
    model.proj = torch.nn.Linear(in1 * in2, out1 * out2)
    apply_custom_layers_to_model(model)
    x = torch.randn(2, 5, in1 * in2)
    expected = model.proj(x) + F.linear(x, _dense_update(layer, 0.7))

    torch.testing.assert_close(_patched(model, layer, 0.7, x), expected, rtol=1e-4, atol=1e-4)


def test_on_a_quantized_linear_the_lokr_rides_beside_its_dequantizing_forward(no_dense_update):
    torch.manual_seed(1)
    out_features, in_features = 96, 256
    dense = torch.randn(out_features, in_features) * 0.05
    scale = dense.abs().amax(dim=1, keepdim=True) / 127.0
    q = (dense / scale).round().clamp(-127, 127).to(torch.int8)
    model = torch.nn.Module()
    model.proj = Int8ConvrotLinear(q, scale, convrot=False, bias=None, group_size=256)
    apply_custom_layers_to_model(model)
    layer = _lokr(4, 4, 24, 64)
    x = torch.randn(3, in_features)
    base = F.linear(x, q.float() * scale)

    expected = base + F.linear(x, _dense_update(layer, 0.5))
    torch.testing.assert_close(_patched(model, layer, 0.5, x), expected, rtol=1e-4, atol=1e-4)


def test_a_lokr_with_a_bias_takes_the_generic_path_and_still_adds_it():
    torch.manual_seed(2)
    bias = torch.randn(96)
    layer = _lokr(4, 4, 24, 16, bias=bias)
    model = torch.nn.Module()
    model.proj = torch.nn.Linear(64, 96)
    apply_custom_layers_to_model(model)
    x = torch.randn(3, 64)
    expected = model.proj(x) + F.linear(x, _dense_update(layer, 0.5), bias * 0.5)

    assert linear_lokr_forward(x, layer, 0.5, 96) is None
    torch.testing.assert_close(_patched(model, layer, 0.5, x), expected, rtol=1e-4, atol=1e-4)


def test_factors_that_do_not_tile_the_layer_are_left_to_the_generic_path():
    layer = _lokr(4, 4, 24, 16)
    assert linear_lokr_forward(torch.randn(3, 64), layer, 1.0, out_features=95) is None
    assert linear_lokr_forward(torch.randn(3, 63), layer, 1.0, out_features=96) is None


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_a_half_precision_input_gets_a_residual_in_its_own_dtype(dtype, no_dense_update):
    torch.manual_seed(3)
    layer = _lokr(4, 4, 24, 16)
    x = torch.randn(3, 64)
    reference = F.linear(x, _dense_update(layer, 0.5))
    layer.to(dtype=dtype)
    residual = linear_lokr_forward(x.to(dtype), layer, 0.5, 96)
    assert residual is not None and residual.dtype == dtype
    torch.testing.assert_close(residual.float(), reference, rtol=2e-2, atol=2e-2)
