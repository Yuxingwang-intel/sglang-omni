from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from transformers import WhisperConfig

from sglang_omni.models.whisper_asr import sglang_model as whisper_sglang_model
from sglang_omni.models.whisper_asr.sglang_model import (
    WhisperDecoder,
    WhisperDecoderLayerNorm,
    WhisperEncoder,
    WhisperLayerNorm,
)


def make_config() -> WhisperConfig:
    return WhisperConfig(
        d_model=8,
        encoder_layers=1,
        decoder_layers=1,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=16,
        decoder_ffn_dim=16,
        vocab_size=32,
        max_source_positions=8,
        max_target_positions=8,
    )


def test_flashinfer_layer_norm_is_decoder_only() -> None:
    config = make_config()
    encoder = WhisperEncoder(config)
    decoder = WhisperDecoder(config)
    decoder_layer = decoder.layers[0]

    assert type(encoder.layers[0].self_attn_layer_norm) is WhisperLayerNorm
    assert type(encoder.layers[0].final_layer_norm) is WhisperLayerNorm
    assert type(encoder.layer_norm) is WhisperLayerNorm
    assert isinstance(decoder_layer.self_attn_layer_norm, WhisperDecoderLayerNorm)
    assert isinstance(decoder_layer.encoder_attn_layer_norm, WhisperDecoderLayerNorm)
    assert isinstance(decoder_layer.final_layer_norm, WhisperDecoderLayerNorm)
    assert isinstance(decoder.layer_norm, WhisperDecoderLayerNorm)


def test_decoder_layer_norm_cpu_fallback_matches_pytorch() -> None:
    layer_norm = WhisperDecoderLayerNorm(8)
    hidden_states = torch.randn(3, 8)

    actual = layer_norm(hidden_states)
    expected = F.layer_norm(
        hidden_states,
        layer_norm.normalized_shape,
        layer_norm.weight,
        layer_norm.bias,
        layer_norm.eps,
    )

    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(3, 64), (2, 7, 64)])
@torch.no_grad()
def test_decoder_layer_norm_dispatches_cpu_kernel(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype, shape: tuple[int, ...]
) -> None:
    layer_norm = WhisperDecoderLayerNorm(64, dtype=dtype)
    hidden_states = torch.randn(shape, dtype=dtype)
    calls = []

    def layernorm_cpu(
        states: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        epsilon: float,
    ) -> torch.Tensor:
        calls.append((states, weight, bias, epsilon))
        return F.layer_norm(states, (64,), weight, bias, epsilon)

    monkeypatch.setattr(whisper_sglang_model, "cpu_has_amx_support", lambda: True)
    monkeypatch.setattr(
        torch.ops.sgl_kernel, "layernorm_cpu", layernorm_cpu, raising=False
    )
    actual = layer_norm(hidden_states)

    assert len(calls) == 1
    assert calls[0][0] is hidden_states
    assert calls[0][1] is layer_norm.weight
    assert calls[0][2] is layer_norm.bias
    assert calls[0][3] == layer_norm.eps
    torch.testing.assert_close(
        actual,
        F.layer_norm(
            hidden_states, (64,), layer_norm.weight, layer_norm.bias, layer_norm.eps
        ),
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(3, 64), (2, 7, 64)])
@torch.no_grad()
def test_decoder_layer_norm_cpu_kernel_matches_pytorch(
    dtype: torch.dtype, shape: tuple[int, ...]
) -> None:
    if not whisper_sglang_model.cpu_has_amx_support() or not hasattr(
        torch.ops.sgl_kernel, "layernorm_cpu"
    ):
        pytest.skip("The SGLang CPU LayerNorm kernel is unavailable")
    else:
        torch.manual_seed(51)
        layer_norm = WhisperDecoderLayerNorm(64, dtype=dtype)
        layer_norm.weight.copy_(torch.randn_like(layer_norm.weight))
        layer_norm.bias.copy_(torch.randn_like(layer_norm.bias))
        hidden_states = torch.randn(shape, dtype=dtype)
        expected = F.layer_norm(
            hidden_states,
            layer_norm.normalized_shape,
            layer_norm.weight,
            layer_norm.bias,
            layer_norm.eps,
        )
        actual = layer_norm(hidden_states)
        tolerance = 2e-3 if dtype == torch.float16 else 1e-2
        torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize(
    "case",
    [
        "float32",
        "mixed_dtype",
        "noncontiguous",
        "rank1",
        "rank4",
        "no_affine",
        "no_bias",
        "empty",
        "autocast",
        "no_amx",
        "no_kernel",
        "grad",
    ],
)
def test_decoder_layer_norm_cpu_ineligible_inputs_fall_back(
    monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    dtype = torch.float32 if case in ("float32", "mixed_dtype") else torch.bfloat16
    layer_norm = WhisperDecoderLayerNorm(
        8, dtype=dtype, elementwise_affine=case != "no_affine", bias=case != "no_bias"
    )
    input_dtype = torch.bfloat16 if case == "mixed_dtype" else dtype
    if case == "noncontiguous":
        hidden_states = torch.randn(3, 16, dtype=input_dtype)[:, ::2]
    elif case == "rank1":
        hidden_states = torch.randn(8, dtype=input_dtype)
    elif case == "rank4":
        hidden_states = torch.randn(2, 2, 3, 8, dtype=input_dtype)
    elif case == "empty":
        hidden_states = torch.randn(0, 8, dtype=input_dtype)
    else:
        hidden_states = torch.randn(3, 8, dtype=input_dtype)

    monkeypatch.setattr(
        whisper_sglang_model, "cpu_has_amx_support", lambda: case != "no_amx"
    )
    if case == "no_kernel":
        monkeypatch.setattr(torch.ops, "sgl_kernel", SimpleNamespace())
    else:
        monkeypatch.setattr(
            torch.ops.sgl_kernel, "layernorm_cpu", pytest.fail, raising=False
        )

    with (
        torch.set_grad_enabled(case == "grad"),
        torch.autocast("cpu", enabled=case == "autocast"),
    ):
        actual = layer_norm(hidden_states)
        expected = F.layer_norm(
            hidden_states,
            layer_norm.normalized_shape,
            layer_norm.weight,
            layer_norm.bias,
            layer_norm.eps,
        )
        torch.testing.assert_close(actual, expected)
        if case == "grad":
            actual.sum().backward()
            assert layer_norm.weight.grad is not None
        else:
            pass


@torch.no_grad()
def test_decoder_layer_norm_compile_dispatches_cpu_kernel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    layer_norm = WhisperDecoderLayerNorm(8, dtype=torch.bfloat16)
    hidden_states = torch.randn(3, 8, dtype=torch.bfloat16)
    calls: list[int] = []

    def layernorm_cpu(
        states: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        epsilon: float,
    ) -> torch.Tensor:
        calls.append(1)
        return F.layer_norm(states, (weight.shape[0],), weight, bias, epsilon)

    monkeypatch.setattr(whisper_sglang_model, "cpu_has_amx_support", lambda: True)
    monkeypatch.setattr(
        torch.ops.sgl_kernel, "layernorm_cpu", layernorm_cpu, raising=False
    )
    actual = torch.compile(layer_norm, backend="eager", fullgraph=True)(hidden_states)
    expected = F.layer_norm(
        hidden_states,
        layer_norm.normalized_shape,
        layer_norm.weight,
        layer_norm.bias,
        layer_norm.eps,
    )
    assert calls == [1]
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(3, 64), (2, 7, 64)])
@torch.no_grad()
def test_layer_norm_fused_add_cpu_kernel_matches_pytorch(
    dtype: torch.dtype, shape: tuple[int, ...]
) -> None:
    if not whisper_sglang_model.cpu_has_amx_support() or not hasattr(
        torch.ops.sgl_kernel, "fused_add_layernorm_cpu"
    ):
        pytest.skip("The SGLang CPU fused add LayerNorm kernel is unavailable")
    else:
        torch.manual_seed(61)
        layer_norm = WhisperDecoderLayerNorm(64, dtype=dtype)
        layer_norm.weight.copy_(torch.randn_like(layer_norm.weight))
        layer_norm.bias.copy_(torch.randn_like(layer_norm.bias))
        hidden_states = torch.randn(shape, dtype=dtype)
        residual = torch.randn(shape, dtype=dtype)
        expected_residual = residual + hidden_states
        expected = F.layer_norm(
            expected_residual,
            layer_norm.normalized_shape,
            layer_norm.weight,
            layer_norm.bias,
            layer_norm.eps,
        )
        actual, updated_residual = layer_norm(hidden_states, residual)
        tolerance = 2e-3 if dtype == torch.float16 else 1e-2
        torch.testing.assert_close(
            updated_residual, expected_residual, rtol=tolerance, atol=tolerance
        )
        torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)


@torch.no_grad()
def test_layer_norm_fused_add_compile_skips_inplace_kernel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    layer_norm = WhisperDecoderLayerNorm(8, dtype=torch.bfloat16)
    hidden_states = torch.randn(3, 8, dtype=torch.bfloat16)
    residual = torch.randn(3, 8, dtype=torch.bfloat16)
    layernorm_calls: list[int] = []

    def layernorm_cpu(
        states: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        epsilon: float,
    ) -> torch.Tensor:
        layernorm_calls.append(1)
        return F.layer_norm(states, (weight.shape[0],), weight, bias, epsilon)

    monkeypatch.setattr(whisper_sglang_model, "cpu_has_amx_support", lambda: True)
    monkeypatch.setattr(
        torch.ops.sgl_kernel, "fused_add_layernorm_cpu", pytest.fail, raising=False
    )
    monkeypatch.setattr(
        torch.ops.sgl_kernel, "layernorm_cpu", layernorm_cpu, raising=False
    )

    actual, updated_residual = torch.compile(
        layer_norm, backend="eager", fullgraph=True
    )(hidden_states, residual)
    expected_residual = residual + hidden_states
    expected = F.layer_norm(
        expected_residual,
        layer_norm.normalized_shape,
        layer_norm.weight,
        layer_norm.bias,
        layer_norm.eps,
    )
    assert layernorm_calls == [1]
    torch.testing.assert_close(updated_residual, expected_residual)
    torch.testing.assert_close(actual, expected)


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_decoder_layer_norm_traces_native_layer_norm_on_cuda_when_compiling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compiling WhisperDecoderLayerNorm on CUDA float16 inputs traces without graph-breaking on FlashInfer."""
    torch.manual_seed(0)
    monkeypatch.delenv("FLASHINFER_USE_CUDA_NORM", raising=False)
    layer_norm = WhisperDecoderLayerNorm(8, device="cuda", dtype=torch.float16)
    hidden_states = torch.randn(3, 8, device="cuda", dtype=torch.float16)
    expected = F.layer_norm(
        hidden_states,
        layer_norm.normalized_shape,
        layer_norm.weight,
        layer_norm.bias,
        layer_norm.eps,
    )

    calls = 0

    def recording_flashinfer_norm(
        input_states: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        epsilon: float,
    ) -> torch.Tensor:
        nonlocal calls
        calls += 1
        return F.layer_norm(input_states, (weight.shape[0],), weight, bias, epsilon)

    monkeypatch.setattr(
        whisper_sglang_model, "flashinfer_layer_norm", recording_flashinfer_norm
    )
    eager_actual = layer_norm(hidden_states)
    assert calls == 1
    torch.testing.assert_close(eager_actual, expected)

    monkeypatch.setattr(whisper_sglang_model, "flashinfer_layer_norm", pytest.fail)
    compiled_actual = torch.compile(layer_norm, fullgraph=True)(hidden_states)
    torch.testing.assert_close(compiled_actual, expected, rtol=1e-3, atol=1e-3)
