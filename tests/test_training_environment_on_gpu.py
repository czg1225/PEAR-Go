import importlib
import importlib.util

import pytest
import torch
from flashinfer.artifacts import ArtifactPath, CheckSumHash
from flashinfer.jit.cubin_loader import get_artifact, safe_urljoin
from flashinfer.jit.env import FLASHINFER_CUBIN_DIR

DEVICE = "cuda"
# LMCache's compiled CUDA operators, under the name of its version
LMCACHE_OPS_MODULES = ("lmcache.cuda_ops", "lmcache.c_ops")
# the actor's attention shape: Qwen3.8-27B's query heads, key and value heads and head dimension
QUERY_HEAD_N, KV_HEAD_N, HEAD_DIM = 24, 4, 256
SEQUENCE_STARTS = (0, 40, 64)  # two sequences of a varlen batch, by their first tokens and the batch's end
MAX_SEQUENCE_LENGTH = 40
BLACKWELL_MAJOR = 10  # of the compute capability of a B200 (10.0) and a GB300 (10.3)
# scripts/install.sh verl leaves out on a B200 what its recipes do not run
NOT_ON_B200_REASON = "not installed for a B200"


def actor_attention_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The starts of a varlen batch's sequences, and its queries, keys and values."""
    starts = torch.tensor(SEQUENCE_STARTS, device=DEVICE, dtype=torch.int32)
    query, key, value = (
        torch.randn(SEQUENCE_STARTS[-1], head_n, HEAD_DIM, device=DEVICE, dtype=torch.bfloat16, requires_grad=True)
        for head_n in (QUERY_HEAD_N, KV_HEAD_N, KV_HEAD_N)
    )
    return starts, query, key, value


def test_lmcache_imports_with_its_cuda_operators():
    pytest.importorskip("lmcache", reason=NOT_ON_B200_REASON)
    importlib.import_module("lmcache.integration.vllm.lmcache_mp_connector")

    ops_modules = [module for module in LMCACHE_OPS_MODULES if importlib.util.find_spec(module)]
    importlib.import_module(ops_modules[0])


def test_the_environment_holds_every_trtllm_attention_kernel_flashinfer_lists(monkeypatch):
    # as on a GPU machine (scripts/gpu_process_variables.sh): a file the environment's flashinfer-cubin lacks raises
    monkeypatch.setenv("FLASHINFER_NO_DOWNLOAD", "1")
    kernel_dir = ArtifactPath.TRTLLM_GEN_FMHA

    checksums = get_artifact(safe_urljoin(kernel_dir, "checksums.txt"), CheckSumHash.TRTLLM_GEN_FMHA)
    kernel_names = [line.split()[1] for line in checksums.decode().splitlines()]

    assert kernel_names
    assert not [name for name in kernel_names if not (FLASHINFER_CUBIN_DIR / kernel_dir / name).is_file()]


def test_flash_attn_2_varlen_runs_forward_and_backward_at_the_actor_s_attention_shape():
    if importlib.util.find_spec("flash_attn_2_cuda") is None:
        pytest.skip(NOT_ON_B200_REASON)
    from flash_attn import flash_attn_varlen_func

    starts, query, key, value = actor_attention_inputs()

    output = flash_attn_varlen_func(
        query, key, value, starts, starts, MAX_SEQUENCE_LENGTH, MAX_SEQUENCE_LENGTH, causal=True
    )
    output.sum().backward()

    assert torch.isfinite(query.grad).all()


def test_flash_attn_4_varlen_runs_forward_and_backward_at_the_actor_s_attention_shape():
    if torch.cuda.get_device_capability()[0] < BLACKWELL_MAJOR:
        pytest.skip("the actor runs flash-attn 4 on Blackwell")
    from flash_attn.cute.interface import flash_attn_varlen_func

    starts, query, key, value = actor_attention_inputs()

    output, _ = flash_attn_varlen_func(
        query,
        key,
        value,
        cu_seqlens_q=starts,
        cu_seqlens_k=starts,
        max_seqlen_q=MAX_SEQUENCE_LENGTH,
        max_seqlen_k=MAX_SEQUENCE_LENGTH,
        causal=True,
    )
    output.sum().backward()

    assert torch.isfinite(query.grad).all()
