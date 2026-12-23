# SPDX-License-Identifier: Apache-2.0
"""CPU policy tests for Whisper ASR (no accelerator required)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from sglang.srt.utils import cpu_has_amx_support, use_intel_amx_backend

from sglang_omni.models.whisper_asr import engine_builder
from sglang_omni.models.whisper_asr.engine_builder import WhisperASREngineBuilder
from sglang_omni.models.whisper_asr.sglang_model import (
    WhisperAMXLinear,
    WhisperAMXLMHead,
)
from sglang_omni.platforms.cpu import CPUOmniPlatform
from sglang_omni.platforms.cuda import CUDAOmniPlatform
from sglang_omni.scheduling.generation_batch_policy import (
    build_generation_batch_overrides,
)


def whisper_builder() -> WhisperASREngineBuilder:
    return WhisperASREngineBuilder(
        encoder_attention_backend="auto",
        max_running_requests=4,
        max_new_tokens=32,
        mem_fraction_static=0.2,
    )


def build_attention_arguments(
    attention_backend: str,
    prefill_attention_backend: str | None = None,
    decode_attention_backend: str | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        quantization=None,
        attention_backend=attention_backend,
        prefill_attention_backend=prefill_attention_backend,
        decode_attention_backend=decode_attention_backend,
    )


def test_whisper_accelerator_disables_compile_and_keeps_async_decode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(engine_builder, "current_platform", CUDAOmniPlatform())
    builder = whisper_builder()

    assert builder.generation_defaults(dtype="float16")["enable_torch_compile"] is False
    assert builder.extra_scheduler_kwargs()["enable_async_decode"] is True


def test_whisper_cpu_disables_compile_and_async_decode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(engine_builder, "current_platform", CPUOmniPlatform())
    builder = whisper_builder()

    defaults = builder.generation_defaults(dtype="float16")
    assert "attention_backend" not in defaults
    assert defaults["disable_cuda_graph"] is False
    assert defaults["enable_torch_compile"] is False
    assert defaults["cuda_graph_backend_prefill"] == "disabled"
    assert builder.extra_scheduler_kwargs()["enable_async_decode"] is False


def test_whisper_cpu_decode_graph_can_be_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(engine_builder, "current_platform", CPUOmniPlatform())
    builder = whisper_builder()

    overrides = build_generation_batch_overrides(
        **builder.generation_defaults(dtype="bfloat16"),
        server_args_overrides={"enable_torch_compile": True},
    )

    assert overrides["disable_cuda_graph"] is False
    assert overrides["enable_torch_compile"] is True
    assert overrides["cuda_graph_backend_prefill"] == "disabled"


@pytest.mark.parametrize(
    "attention_arguments",
    [
        build_attention_arguments("triton"),
        build_attention_arguments("intel_amx", prefill_attention_backend="triton"),
        build_attention_arguments("intel_amx", decode_attention_backend="triton"),
    ],
)
def test_whisper_cpu_rejects_unsupported_attention_backend(
    attention_arguments: SimpleNamespace,
) -> None:
    with pytest.raises(ValueError, match="supports intel_amx or torch_native"):
        CPUOmniPlatform().apply_model_worker_backend_policy(
            attention_arguments,
            SimpleNamespace(quantization=None),
            "WhisperForConditionalGeneration",
        )


@pytest.mark.parametrize(
    "attention_arguments",
    [
        build_attention_arguments("intel_amx"),
        build_attention_arguments("torch_native"),
        build_attention_arguments(
            "triton",
            prefill_attention_backend="intel_amx",
            decode_attention_backend="torch_native",
        ),
    ],
)
def test_whisper_cpu_accepts_supported_attention_backends(
    attention_arguments: SimpleNamespace,
) -> None:
    effective_quantization = CPUOmniPlatform().apply_model_worker_backend_policy(
        attention_arguments,
        SimpleNamespace(quantization=None),
        "WhisperForConditionalGeneration",
    )

    assert effective_quantization is None


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_whisper_amx_linear_matches_torch_linear(dtype: torch.dtype) -> None:
    if not cpu_has_amx_support() or not hasattr(
        torch.ops.sgl_kernel, "weight_packed_linear"
    ):
        pytest.skip("SGLang CPU AMX linear is unavailable")
    else:
        torch.manual_seed(31)
        linear = WhisperAMXLinear(64, 128).to(dtype=dtype)
        expected_weight = linear.weight.detach().clone()
        expected_bias = linear.bias.detach().clone()
        linear.pack_amx_weights()
        assert use_intel_amx_backend(linear)
        assert not linear.weight.requires_grad
        assert linear.bias.dtype == torch.float32
        assert not linear.bias.requires_grad
        hidden_states = torch.randn(2, 7, 64, dtype=dtype)
        expected = F.linear(hidden_states, expected_weight, expected_bias)
        actual = linear(hidden_states)
        tolerance = 2e-3 if dtype == torch.float16 else 2e-2
        torch.testing.assert_close(
            actual.float(), expected.float(), rtol=tolerance, atol=tolerance
        )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("vocab_size", [32, 37])
@torch.no_grad()
def test_whisper_amx_lm_head_matches_torch_matmul(
    dtype: torch.dtype, vocab_size: int
) -> None:
    if not cpu_has_amx_support() or not hasattr(
        torch.ops.sgl_kernel, "weight_packed_linear"
    ):
        pytest.skip("SGLang CPU AMX linear is unavailable")
    else:
        torch.manual_seed(37)
        embedding_weight = torch.randn(vocab_size, 64, dtype=dtype)
        lm_head = WhisperAMXLMHead(embedding_weight)
        assert use_intel_amx_backend(lm_head)
        assert lm_head.weight.shape[0] % 16 == 0
        hidden_states = torch.randn(3, 64, dtype=dtype)
        expected = torch.matmul(hidden_states, embedding_weight.T)
        actual = torch.ops.sgl_kernel.weight_packed_linear(
            hidden_states, lm_head.weight, None, True
        )[:, :vocab_size]
        tolerance = 2e-3 if dtype == torch.float16 else 2e-2
        torch.testing.assert_close(
            actual.float(), expected.float(), rtol=tolerance, atol=tolerance
        )


def test_whisper_cpu_speculative_standalone_overrides(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    source = tmp_path / "draft"
    source.mkdir()
    (source / "config.json").write_text('{"model_type": "whisper"}')
    (source / "model.safetensors").write_bytes(b"weights")
    monkeypatch.setattr(engine_builder, "current_platform", CPUOmniPlatform())
    builder = whisper_builder()
    overrides: dict[str, object] = {
        "speculative_algorithm": "STANDALONE",
        "speculative_draft_model_path": str(source),
        "speculative_num_steps": 4,
        "enable_torch_compile": True,
        "cuda_graph_backend_prefill": "disabled",
    }

    builder.adjust_overrides(overrides)
    try:
        assert overrides["enable_torch_compile"] is False
        assert overrides["speculative_eagle_topk"] == 1
        assert overrides["speculative_num_draft_tokens"] == 5
        assert overrides["disable_overlap_schedule"] is True
        assert overrides["enable_mixed_chunk"] is False
        assert builder.enable_async_decode is False
        infra = builder.infra_kwargs()
        assert infra["supports_speculative_decoding"] is True
    finally:
        if builder.draft_checkpoint is not None:
            builder.draft_checkpoint.cleanup()
        else:
            pass


@pytest.mark.parametrize(
    "extra_overrides,message",
    [
        ({"attention_backend": "torch_native"}, "requires the intel_amx"),
        ({"tp_size": 2}, "requires one CUDA GPU or CPU"),
    ],
)
def test_whisper_cpu_speculative_rejects_invalid_config(
    monkeypatch: pytest.MonkeyPatch,
    extra_overrides: dict[str, object],
    message: str,
) -> None:
    monkeypatch.setattr(engine_builder, "current_platform", CPUOmniPlatform())
    builder = whisper_builder()
    overrides: dict[str, object] = {
        "speculative_algorithm": "STANDALONE",
        "speculative_draft_model_path": "/unused",
        **extra_overrides,
    }
    with pytest.raises(ValueError, match=message):
        builder.adjust_overrides(overrides)
