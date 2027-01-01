# SPDX-License-Identifier: Apache-2.0

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from vllm.config import CUDAGraphMode

from vllm_ascend.attention import glm54_sparse_decode, sfa_v1
from vllm_ascend.attention.sfa_v1 import AscendSFAImpl


def _tensor(shape, dtype, device="npu:0"):
    return torch.empty(shape, dtype=dtype, device=device)


def _make_case(tokens=4, heads=8):
    impl = AscendSFAImpl.__new__(AscendSFAImpl)
    impl.scale = 0.125
    impl.enable_sparse_sfa_turboquant = False
    impl.enable_sparse_sfa_c8 = True
    impl.kv_lora_rank = 512
    impl.qk_rope_head_dim = 64
    impl.sfa_qsfa_tile_size = 128
    impl.sfa_qsfa_packed_kv_head_dim = 656
    impl.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(model_type="glm_loop_text", index_topk=2048),
            hf_config=SimpleNamespace(),
        )
    )
    args = {
        "ql_nope": _tensor((tokens, heads, 512), torch.bfloat16),
        "q_pe": _tensor((tokens, heads, 64), torch.bfloat16),
        "kv_cache": (_tensor((1, 128, 1, 656), torch.float8_e4m3fn),),
        "topk_indices": _tensor((tokens, 2048), torch.int32),
        "attn_metadata": SimpleNamespace(
            block_table=_tensor((1, 16), torch.int32),
            num_actual_tokens=tokens,
            num_input_tokens=tokens,
            block_size=128,
            num_prefills=0,
            pcp_has_global_prefill=False,
            query_start_loc=_tensor((2,), torch.int32),
        ),
        "actual_seq_lengths_query": _tensor((1,), torch.int32),
        "actual_seq_lengths_key": _tensor((1,), torch.int32),
    }
    return impl, args


def _call(impl, args):
    return impl._try_flashinfer_qsfa_local(
        args["ql_nope"],
        args["q_pe"],
        args["kv_cache"],
        args["topk_indices"],
        args["attn_metadata"],
        args["actual_seq_lengths_query"],
        args["actual_seq_lengths_key"],
    )


def _prep_module(monkeypatch):
    module_name = "vllm_ascend.ops.triton.query_gather_prep"
    module = ModuleType(module_name)
    module.prep_query_head_major = Mock(
        side_effect=AssertionError("head-major prep must not run for H<64")
    )
    module.prep_query_padded_token_major = Mock(
        side_effect=AssertionError("token-major prep must not run for the head-major path")
    )
    monkeypatch.setitem(sys.modules, module_name, module)
    return module


def _patch_head_major(monkeypatch, packed_query):
    module = _prep_module(monkeypatch)
    prep = Mock(return_value=packed_query)
    module.prep_query_head_major = prep
    return prep, module


def _patch_token_major(monkeypatch, workspace):
    module = _prep_module(monkeypatch)
    prep = Mock(return_value=None)
    module.prep_query_padded_token_major = prep
    monkeypatch.setattr(sfa_v1, "_get_token_major_workspace", lambda device, dtype, heads: workspace)
    return prep, module


@pytest.fixture
def env(monkeypatch):
    config = SimpleNamespace(ascend_fusion_config=SimpleNamespace(fusion_ops_flashinfer_qsfa=True))
    monkeypatch.setattr(glm54_sparse_decode, "get_ascend_config", lambda: config)
    monkeypatch.setattr(glm54_sparse_decode, "is_950", lambda: True)
    monkeypatch.setattr(
        glm54_sparse_decode,
        "get_forward_context",
        lambda: SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.NONE),
    )
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(glm54_sparse_decode, "get_pcp_group", lambda: SimpleNamespace(world_size=1))
    return config


def test_try_flashinfer_qsfa_local_maps_arguments(env, monkeypatch):
    with FakeTensorMode():
        impl, args = _make_case()
        workspace = _tensor((1024, 32, 576), torch.bfloat16)
        prep, _ = _patch_token_major(monkeypatch, workspace)
        send = _tensor((1, 4 * (8 * 256 + 8)), torch.int32)
        op = Mock(side_effect=AssertionError("hot path calls the pipeline directly"))
        run = Mock(return_value=send)
        monkeypatch.setattr(sfa_v1, "get_flashinfer_qsfa_op", lambda: op)
        monkeypatch.setattr(sfa_v1, "run_flashinfer_qsfa", run)
        result = _call(impl, args)
        assert workspace._flashinfer_qsfa_padded_heads == 8
        assert workspace._flashinfer_qsfa_padded_tokens == 4

    prep.assert_called_once()
    assert prep.call_args.args[0] is args["ql_nope"]
    assert prep.call_args.args[1] is args["q_pe"]
    assert prep.call_args.args[2] is workspace
    assert prep.call_args.args[3] == 8
    op.assert_not_called()
    run.assert_called_once()
    run_args, run_kwargs = run.call_args
    assert run_args[0] is workspace
    assert run_args[1] is args["kv_cache"][0]
    assert run_args[2] is args["topk_indices"]
    assert run_args[3] is args["attn_metadata"].block_table
    assert run_args[4] is args["actual_seq_lengths_query"]
    assert run_args[5] is args["actual_seq_lengths_key"]
    assert run_kwargs == {
        "scale": 0.125,
        "dcp_size": 1,
        "dcp_rank": 0,
        "interleave": 1,
    }
    assert result.shape == (4, 8, 512)
    assert result.dtype == torch.bfloat16


def test_try_flashinfer_qsfa_local_head_major_path_for_h64(env, monkeypatch):
    with FakeTensorMode():
        impl, args = _make_case(heads=64)
        packed = _tensor((64, 4, 576), torch.bfloat16)
        prep, _ = _patch_head_major(monkeypatch, packed)
        send = _tensor((1, 4 * (64 * 256 + 64)), torch.int32)
        monkeypatch.setattr(sfa_v1, "get_flashinfer_qsfa_op", lambda: object())
        monkeypatch.setattr(sfa_v1, "run_flashinfer_qsfa", Mock(return_value=send))
        result = _call(impl, args)
    prep.assert_called_once()
    assert result.shape == (4, 64, 512)


def test_pcp_is_allowed_for_dcp1_and_rejected_for_dcp_gt1(env, monkeypatch):
    with FakeTensorMode():
        impl, args = _make_case()
        monkeypatch.setattr(glm54_sparse_decode, "get_pcp_group", lambda: SimpleNamespace(world_size=2))
        common = {
            "enable_sparse_sfa_turboquant": False,
            "enable_sparse_sfa_c8": True,
            "interleave": 1,
            "local_topk": False,
            "kv_gather_pending": False,
            "configured_topk": 2048,
            "kv_lora_rank": 512,
            "qk_rope_head_dim": 64,
            "tile_size": 128,
            "packed_kv_head_dim": 656,
        }
        assert glm54_sparse_decode.flashinfer_qsfa_environment_eligible(
            impl.vllm_config,
            args["attn_metadata"],
            dcp_size=1,
            dcp_rank=0,
            dcp_group=None,
            allow_pcp=True,
            **common,
        )
        assert not glm54_sparse_decode.flashinfer_qsfa_environment_eligible(
            impl.vllm_config,
            args["attn_metadata"],
            dcp_size=2,
            dcp_rank=0,
            dcp_group=SimpleNamespace(),
            allow_pcp=False,
            **common,
        )
        workspace = _tensor((1024, 32, 576), torch.bfloat16)
        _patch_token_major(monkeypatch, workspace)
        send = _tensor((1, 4 * (8 * 256 + 8)), torch.int32)
        monkeypatch.setattr(sfa_v1, "get_flashinfer_qsfa_op", lambda: object())
        monkeypatch.setattr(sfa_v1, "run_flashinfer_qsfa", Mock(return_value=send))
        result = _call(impl, args)
        assert result.shape == (4, 8, 512)
        assert result.dtype == torch.bfloat16


@pytest.mark.parametrize(
    "mode, capturing",
    [
        pytest.param(CUDAGraphMode.FULL, False, id="full-graph"),
        pytest.param(CUDAGraphMode.NONE, True, id="capturing"),
        pytest.param(CUDAGraphMode.FULL, True, id="full-graph-capturing"),
    ],
)
def test_try_flashinfer_qsfa_local_allows_graph_capture(env, monkeypatch, mode, capturing):
    monkeypatch.setattr(
        glm54_sparse_decode,
        "get_forward_context",
        lambda: SimpleNamespace(cudagraph_runtime_mode=mode),
    )
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: capturing)
    with FakeTensorMode():
        impl, args = _make_case()
        workspace = _tensor((1024, 32, 576), torch.bfloat16)
        _patch_token_major(monkeypatch, workspace)
        send = _tensor((1, 4 * (8 * 256 + 8)), torch.int32)
        run = Mock(return_value=send)
        monkeypatch.setattr(sfa_v1, "get_flashinfer_qsfa_op", lambda: object())
        monkeypatch.setattr(sfa_v1, "run_flashinfer_qsfa", run)
        result = _call(impl, args)
    run.assert_called_once()
    assert result.shape == (4, 8, 512)
    assert result.dtype == torch.bfloat16


@pytest.mark.parametrize("case", ["padded", "topk_config", "topk_tensor"])
def test_try_flashinfer_qsfa_local_rejects_before_prep(env, monkeypatch, case):
    with FakeTensorMode():
        impl, args = _make_case()
        if case == "padded":
            args["attn_metadata"].num_input_tokens = 5
        elif case == "topk_config":
            impl.vllm_config.model_config.hf_text_config.index_topk = 1024
        else:
            args["topk_indices"] = _tensor((4, 1024), torch.int32)
        module = _prep_module(monkeypatch)
        op = Mock(side_effect=AssertionError("rejected path must not load operator"))
        monkeypatch.setattr(sfa_v1, "get_flashinfer_qsfa_op", lambda: op)
        assert _call(impl, args) is None
    module.prep_query_padded_token_major.assert_not_called()
    module.prep_query_head_major.assert_not_called()
    op.assert_not_called()
