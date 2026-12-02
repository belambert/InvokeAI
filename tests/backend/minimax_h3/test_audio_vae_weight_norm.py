"""The MiniMax H3 audio VAE must run partially loaded.

Its convolutions use `torch.nn.utils.weight_norm`, whose forward pre-hook rebuilds `weight` from
`weight_g` / `weight_v` *before* the cache's autocast forward runs. Under partial loading the cache
moves a module's parameters one at a time, so a module can hold `weight_g` on the GPU and `weight_v`
in RAM, and the hook fails ("weight_norm: expected v_in and g_in to be on the same device"). This
happens whenever the VAE is admitted with less VRAM than its size -- on a busy device, a few MB short.

The loader folds the reparametrization into plain weights (exact for inference), after which the
convolutions are ordinary autocast modules.
"""

from pathlib import Path

import pytest
import torch

from invokeai.backend.minimax_h3 import AutoencoderKLMiniMaxH3Audio
from invokeai.backend.model_manager.configs.main import Main_Diffusers_MiniMaxH3_Config
from invokeai.backend.model_manager.load.model_cache.cached_model.cached_model_with_partial_load import (
    CachedModelWithPartialLoad,
)
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
    apply_custom_layers_to_model,
)
from invokeai.backend.model_manager.load.model_loaders.minimax_h3 import MiniMaxH3DiffusersModel
from invokeai.backend.model_manager.taxonomy import SubModelType
from tests.backend.model_manager.load.model_cache.cached_model.utils import parameterize_mps_and_cuda

TINY_CONFIG = {
    "encoder_dim": 8,
    "encoder_rates": (2, 2),
    "latent_dim": 16,
    "latent_channels": 4,
    "num_attention_heads": 2,
    "decoder_dim": 16,
    "decoder_rates": (2, 2),
    "decoder_kernel_sizes": (4, 4),
    "resblock_kernel_sizes": (3,),
    "resblock_dilation_sizes": ((1, 3),),
}


def _has_weight_norm(model: torch.nn.Module) -> bool:
    return any(name.endswith(("weight_g", "weight_v")) for name, _ in model.named_parameters())


@pytest.fixture
def audio_vae_dir(tmp_path: Path) -> Path:
    torch.manual_seed(0)
    AutoencoderKLMiniMaxH3Audio(**TINY_CONFIG).save_pretrained(tmp_path / "audio_vae")
    return tmp_path


def _load_through_loader(model_dir: Path, monkeypatch) -> AutoencoderKLMiniMaxH3Audio:
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.minimax_h3.TorchDevice.choose_torch_device",
        lambda: torch.device("cpu"),
    )
    loader = object.__new__(MiniMaxH3DiffusersModel)
    config = Main_Diffusers_MiniMaxH3_Config.model_construct(path=str(model_dir))
    return loader._load_model(config, SubModelType.AudioVAE)


def _load_unfolded(model_dir: Path) -> AutoencoderKLMiniMaxH3Audio:
    return AutoencoderKLMiniMaxH3Audio.from_pretrained(model_dir / "audio_vae", torch_dtype=torch.float32)


def test_the_loader_folds_weight_norm(audio_vae_dir: Path, monkeypatch) -> None:
    assert _has_weight_norm(_load_unfolded(audio_vae_dir)), "fixture should exercise weight_norm"

    model = _load_through_loader(audio_vae_dir, monkeypatch)

    assert not _has_weight_norm(model)
    assert model.dtype == torch.float32


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
def test_folding_preserves_encode_and_decode(audio_vae_dir: Path, monkeypatch, device: str) -> None:
    reference = _load_unfolded(audio_vae_dir).to(device).eval()
    folded = _load_through_loader(audio_vae_dir, monkeypatch).to(device).eval()

    torch.manual_seed(1)
    latents = torch.randn(2, TINY_CONFIG["latent_channels"], 6, device=device)
    waveform = torch.randn(2, 1, 64, device=device)
    with torch.no_grad():
        torch.testing.assert_close(folded.decode(latents).sample, reference.decode(latents).sample)
        torch.testing.assert_close(
            folded.encode(waveform).latent_dist.mode(), reference.encode(waveform).latent_dist.mode()
        )


@parameterize_mps_and_cuda
@pytest.mark.parametrize("vram_fraction", [0.0, 0.5, 0.98])
def test_a_partially_loaded_audio_vae_decodes(audio_vae_dir: Path, monkeypatch, device: str, vram_fraction) -> None:
    model = _load_through_loader(audio_vae_dir, monkeypatch).eval()
    torch.manual_seed(1)
    latents = torch.randn(2, TINY_CONFIG["latent_channels"], 6)
    with torch.no_grad():
        expected = model.decode(latents).sample

    apply_custom_layers_to_model(model)
    cached = CachedModelWithPartialLoad(model, torch.device(device), keep_ram_copy=True)
    loaded = cached.partial_load_to_vram(int(cached.total_bytes() * vram_fraction))
    assert loaded < cached.total_bytes(), "the model must actually be split across devices"

    with torch.no_grad():
        decoded = model.decode(latents.to(device)).sample

    torch.testing.assert_close(decoded.cpu(), expected, rtol=1e-4, atol=1e-5)
