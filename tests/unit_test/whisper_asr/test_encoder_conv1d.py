# SPDX-License-Identifier: Apache-2.0
"""Check Whisper integration with SGLang's CPU Conv1d layer."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import sglang.kernels.fused_op as fused_op
import sglang.srt.layers.conv as sglang_conv
import torch
import torch.nn.functional as F
from sglang.srt.utils import cpu_has_amx_support
from transformers import WhisperConfig

from sglang_omni.models.whisper_asr.sglang_model import (
    WhisperAMXLinear,
    WhisperEncoder,
    WhisperModel,
)


def create_encoder() -> WhisperEncoder:
    return WhisperEncoder(
        WhisperConfig(
            num_mel_bins=80, d_model=64, encoder_layers=0, max_source_positions=65
        )
    )


@torch.no_grad()
def test_whisper_encoder_uses_sglang_conv1d_state_dict_layout() -> None:
    encoder = create_encoder()

    assert isinstance(encoder.conv1, sglang_conv.Conv1dLayer)
    assert isinstance(encoder.conv2, sglang_conv.Conv1dLayer)
    assert encoder.state_dict()["conv1.weight"].shape == (64, 80, 3)
    assert encoder.state_dict()["conv2.weight"].shape == (64, 64, 3)


def test_model_weight_packing_includes_encoder_conv1d(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = WhisperModel(
        WhisperConfig(
            vocab_size=32,
            num_mel_bins=80,
            d_model=64,
            encoder_layers=0,
            decoder_layers=0,
            encoder_attention_heads=4,
            decoder_attention_heads=4,
            encoder_ffn_dim=128,
            decoder_ffn_dim=128,
            max_source_positions=65,
            max_target_positions=16,
        )
    )
    conv1_pack = Mock()
    conv2_pack = Mock()
    model.encoder.conv1.quant_method = SimpleNamespace(
        process_weights_after_loading=conv1_pack
    )
    model.encoder.conv2.quant_method = SimpleNamespace(
        process_weights_after_loading=conv2_pack
    )
    monkeypatch.setattr(WhisperAMXLinear, "pack_amx_weights", lambda module: None)

    model.pack_amx_weights()

    conv1_pack.assert_called_once_with(model.encoder.conv1)
    conv2_pack.assert_called_once_with(model.encoder.conv2)


def test_whisper_conv1d_native_fallback_remains_differentiable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    encoder = create_encoder().to(dtype=torch.bfloat16)
    features = torch.randn(2, 80, 19, dtype=torch.bfloat16, requires_grad=True)
    monkeypatch.setattr(sglang_conv, "use_intel_amx_backend", lambda _: False)

    with torch.no_grad():
        expected = F.gelu(
            F.conv1d(features, encoder.conv1.weight, encoder.conv1.bias, 1, 1)
        )
        torch.testing.assert_close(F.gelu(encoder.conv1(features)), expected)

    encoder.conv1(features).sum().backward()
    assert features.grad is not None


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.no_grad()
def test_whisper_encoder_amx_conv1d_matches_native(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype
) -> None:
    if not cpu_has_amx_support() or not hasattr(torch.ops.sgl_kernel, "conv1d_cpu"):
        pytest.skip("The SGLang Intel AMX Conv1d kernel is unavailable")
    else:
        monkeypatch.setattr(sglang_conv, "_is_cpu", True)
        monkeypatch.setattr(sglang_conv, "_is_cpu_amx_available", True)
        monkeypatch.setattr(fused_op, "_platform_key", lambda: "cpu")
        encoder = create_encoder().to(dtype=dtype)
        if not hasattr(encoder.conv1, "quant_method"):
            pytest.skip("SGLang Conv1d weight packing is unavailable")
        else:
            features = torch.randn(2, 80, 129, dtype=dtype)
            expected = encoder(features)
            for convolution in (encoder.conv1, encoder.conv2):
                convolution.quant_method.process_weights_after_loading(convolution)
                assert convolution.use_intel_amx_backend

            monkeypatch.setattr(encoder.conv2, "forward_cpu", pytest.fail)
            actual = encoder(features)
            tolerance = 2e-3 if dtype == torch.float16 else 1e-2
            torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
