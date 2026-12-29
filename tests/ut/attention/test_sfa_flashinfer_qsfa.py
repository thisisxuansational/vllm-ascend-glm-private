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


def _patch_prep(monkeypatch, packed_query):
    prep = Mock(return_value=packed_query)
    module_name = "vllm_ascend.ops.triton.query_gather_prep"
    module = ModuleType(module_name)
    module.prep_query_head_major = prep
    monkeypatch.setitem(sys.modules, module_name, module)
    return prep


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
        packed = _tensor((8, 4, 576), torch.bfloat16)
        prep = _patch_prep(monkeypatch, packed)
        send = _tensor((1, 4 * (8 * 256 + 8)), torch.int32)
        op = Mock(return_value=send)
        monkeypatch.setattr(sfa_v1, "get_flashinfer_qsfa_op", lambda: op)
        result = _call(impl, args)

    prep.assert_called_once()
    prep_args = prep.call_args.args
    assert prep_args[0] is args["ql_nope"]
    assert prep_args[1] is args["q_pe"]
    op.assert_called_once()
    op_args, op_kwargs = op.call_args
    assert op_args[0] is packed
    assert op_args[1] is args["kv_cache"][0]
    assert op_args[2] is args["topk_indices"]
    assert op_args[3] is args["attn_metadata"].block_table
    assert op_args[4] is args["actual_seq_lengths_query"]
    assert op_args[5] is args["actual_seq_lengths_key"]
    assert op_kwargs == {
        "scale_value": 0.125,
        "dcp_size": 1,
        "dcp_rank": 0,
        "interleave": 1,
        "cumulative_q": True,
        "cumulative_kv": False,
        "backend": "catlass_dsl",
    }
    assert result.shape == (4, 8, 512)
    assert result.dtype == torch.bfloat16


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
        packed = _tensor((8, 4, 576), torch.bfloat16)
        _patch_prep(monkeypatch, packed)
        op = Mock(return_value=_tensor((1, 4 * (8 * 256 + 8)), torch.int32))
        monkeypatch.setattr(sfa_v1, "get_flashinfer_qsfa_op", lambda: op)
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
        packed = _tensor((8, 4, 576), torch.bfloat16)
        _patch_prep(monkeypatch, packed)
        send = _tensor((1, 4 * (8 * 256 + 8)), torch.int32)
        op = Mock(return_value=send)
        monkeypatch.setattr(sfa_v1, "get_flashinfer_qsfa_op", lambda: op)
        result = _call(impl, args)
    op.assert_called_once()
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
        prep = Mock(side_effect=AssertionError("rejected path must not prepare packed query"))
        module_name = "vllm_ascend.ops.triton.query_gather_prep"
        module = ModuleType(module_name)
        module.prep_query_head_major = prep
        monkeypatch.setitem(sys.modules, module_name, module)
        op = Mock(side_effect=AssertionError("rejected path must not load operator"))
        monkeypatch.setattr(sfa_v1, "get_flashinfer_qsfa_op", lambda: op)
        assert _call(impl, args) is None
    prep.assert_not_called()
    op.assert_not_called()


def test_try_flashinfer_qsfa_local_uses_split_q_path(env, monkeypatch):
    with FakeTensorMode():
        impl, args = _make_case(heads=64)
        args["attn_metadata"].query_start_loc = _tensor((2,), torch.int32)
        send = _tensor((1, 4 * (64 * 256 + 64)), torch.int32)
        split_op = Mock(return_value=send)
        op = Mock(side_effect=AssertionError("packed fallback must not run"))
        prep = Mock(side_effect=AssertionError("split path must not prepare packed query"))
        module_name = "vllm_ascend.ops.triton.query_gather_prep"
        module = ModuleType(module_name)
        module.prep_query_head_major = prep
        monkeypatch.setitem(sys.modules, module_name, module)
        monkeypatch.setattr(sfa_v1, "get_flashinfer_qsfa_op", lambda: op)
        monkeypatch.setattr(sfa_v1, "get_flashinfer_qsfa_split_op", lambda: split_op)
        result = _call(impl, args)

    split_op.assert_called_once()
    op_args, op_kwargs = split_op.call_args
    assert op_args[0] is args["ql_nope"]
    assert op_args[1] is args["q_pe"]
    assert op_args[2] is args["kv_cache"][0]
    assert op_args[3] is args["topk_indices"]
    assert op_args[4] is args["attn_metadata"].block_table
    assert op_args[5] is args["attn_metadata"].query_start_loc
    assert op_args[6] is args["actual_seq_lengths_key"]
    assert op_kwargs == {
        "scale_value": impl.scale,
        "cumulative_q": True,
        "cumulative_kv": False,
    }
    assert result.shape == (4, 64, 512)
    assert result.dtype == torch.bfloat16
    prep.assert_not_called()
