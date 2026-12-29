# SPDX-License-Identifier: Apache-2.0

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from vllm.config import CUDAGraphMode

from vllm_ascend.attention import glm54_sparse_decode
from vllm_ascend.attention.context_parallel import sfa_cp
from vllm_ascend.attention.context_parallel.sfa_cp import AscendSFADCPImpl, DCPGatherContext


def _tensor(shape, dtype, device="npu:0"):
    return torch.empty(shape, dtype=dtype, device=device)


def _make_case(
    *,
    tokens=4,
    heads=8,
    dcp_size=2,
    dcp_rank=0,
    pcp_size=1,
    pcp_rank=0,
    tp_size=1,
    tp_rank=0,
    dcp_ranks=None,
    device="npu:0",
):
    impl = AscendSFADCPImpl.__new__(AscendSFADCPImpl)
    impl.scale = 0.125
    impl.dcp_size = dcp_size
    impl.dcp_rank = dcp_rank
    impl._dcp_interleave_size = 1
    if dcp_ranks is None:
        dcp_ranks = tuple(range(dcp_size))
    impl.dcp_group = SimpleNamespace(
        unique_name="dcp",
        world_size=dcp_size,
        rank_in_group=dcp_rank,
        ranks=tuple(dcp_ranks),
    )
    impl.pcp_group = SimpleNamespace(world_size=pcp_size, rank_in_group=pcp_rank)
    impl.tp_group = SimpleNamespace(world_size=tp_size, rank_in_group=tp_rank)
    impl.is_pcp_decode_sharded = False
    impl._dcp_collective_rank_order = AscendSFADCPImpl._compute_dcp_collective_rank_order(impl.dcp_group)
    impl.enable_sparse_sfa_turboquant = False
    impl.enable_sparse_sfa_c8 = True
    impl._local_topk = False
    impl.kv_lora_rank = 512
    impl.qk_rope_head_dim = 64
    impl.sfa_qsfa_tile_size = 128
    impl.sfa_qsfa_packed_kv_head_dim = 656
    impl._dcp_index_topk = 2048
    impl.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="glm_loop_text"))
    )
    packed = _tensor((heads, tokens, 576), torch.bfloat16, device=device)
    gather_context = DCPGatherContext(gathered=packed, handle=None, restore_perm=None, split_sizes=())
    block_table = _tensor((1, 16), torch.int32, device=device)
    seq_lens = _tensor((1,), torch.int32, device=device)
    topk_indices = _tensor((tokens, 2048), torch.int32, device=device)
    actual_seq_lengths_query = _tensor((1,), torch.int32, device=device)
    dcp_context = SimpleNamespace(
        block_table=block_table,
        seq_lens=seq_lens,
        kv_gather_block_ids=None,
        gather_context=gather_context,
    )
    attn_metadata = SimpleNamespace(
        dcp_context=dcp_context,
        num_actual_tokens=tokens,
        num_input_tokens=tokens,
        block_size=128,
    )
    args = {
        "ql_nope": _tensor((tokens, heads, 512), torch.bfloat16, device=device),
        "q_pe": _tensor((tokens, heads, 64), torch.bfloat16, device=device),
        "kv_cache": (_tensor((1, 128, 1, 656), torch.float8_e4m3fn, device=device),),
        "gather_context": gather_context,
        "topk_indices": topk_indices,
        "attn_metadata": attn_metadata,
        "dcp_context": dcp_context,
        "actual_seq_lengths_query": actual_seq_lengths_query,
    }
    return impl, args


@pytest.fixture
def env(monkeypatch):
    config = SimpleNamespace(
        ascend_fusion_config=SimpleNamespace(fusion_ops_flashinfer_qsfa=True)
    )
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


def test_flashinfer_qsfa_eligible(env):
    with FakeTensorMode():
        impl, args = _make_case()
        assert impl._flashinfer_qsfa_eligible(**args)


@pytest.mark.parametrize(
    "dcp_size, pcp_size, tp_size, dcp_ranks",
    [
        pytest.param(2, 2, 2, (0, 1), id="dcp-equals-pcp"),
        pytest.param(4, 2, 2, (0, 2, 1, 3), id="tp-times-pcp-old-ranks"),
        pytest.param(4, 2, 2, (0, 1, 2, 3), id="tp-times-pcp-sorted-ranks"),
    ],
)
def test_flashinfer_qsfa_eligible_with_pcp(env, dcp_size, pcp_size, tp_size, dcp_ranks):
    with FakeTensorMode():
        impl, args = _make_case(
            dcp_size=dcp_size,
            pcp_size=pcp_size,
            tp_size=tp_size,
            dcp_ranks=dcp_ranks,
        )
        assert impl._flashinfer_qsfa_eligible(**args)


@pytest.mark.parametrize(
    "mode, capturing",
    [
        pytest.param(CUDAGraphMode.FULL, False, id="full-graph"),
        pytest.param(CUDAGraphMode.NONE, True, id="capturing"),
        pytest.param(CUDAGraphMode.FULL, True, id="full-graph-capturing"),
    ],
)
def test_flashinfer_qsfa_eligible_allows_graph_capture(env, monkeypatch, mode, capturing):
    monkeypatch.setattr(
        glm54_sparse_decode,
        "get_forward_context",
        lambda: SimpleNamespace(cudagraph_runtime_mode=mode),
    )
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: capturing)
    with FakeTensorMode():
        impl, args = _make_case()
        assert impl._flashinfer_qsfa_eligible(**args)


def test_flashinfer_qsfa_eligibility_rejects_each_condition(monkeypatch):
    def set_config_false():
        monkeypatch.setattr(
            glm54_sparse_decode,
            "get_ascend_config",
            lambda: SimpleNamespace(
                ascend_fusion_config=SimpleNamespace(fusion_ops_flashinfer_qsfa=False)
            ),
        )

    def set_not_950():
        monkeypatch.setattr(glm54_sparse_decode, "is_950", lambda: False)

    def set_model_type(impl, args):
        impl.vllm_config.model_config.hf_text_config.model_type = "other"

    def set_pcp_decode_sharded(impl, args):
        impl.pcp_group = SimpleNamespace(world_size=2, rank_in_group=0)
        impl.is_pcp_decode_sharded = True

    def set_pcp_indivisible(impl, args):
        impl.pcp_group = SimpleNamespace(world_size=2, rank_in_group=0)
        impl.tp_group = SimpleNamespace(world_size=1, rank_in_group=0)
        impl.dcp_size = 3
        impl.dcp_group.world_size = 3
        impl.dcp_group.ranks = (0, 1, 2)

    def set_pcp_head_group_mismatch(impl, args):
        impl.pcp_group = SimpleNamespace(world_size=2, rank_in_group=0)
        impl.tp_group = SimpleNamespace(world_size=1, rank_in_group=0)
        impl.dcp_size = 4
        impl.dcp_group.world_size = 4
        impl.dcp_group.ranks = (0, 1, 2, 3)

    def set_pcp_expanded_layout(impl, args):
        impl.pcp_group = SimpleNamespace(world_size=2, rank_in_group=0)
        impl.tp_group = SimpleNamespace(world_size=2, rank_in_group=0)
        impl.dcp_size = 4
        impl.dcp_group.world_size = 4
        impl.dcp_group.ranks = (0, 1, 2, 3)
        args["gather_context"] = args["gather_context"]._replace(
            gathered=_tensor((7, 4, 576), torch.bfloat16)
        )

    def set_pcp_expanded_heads(impl, args):
        impl.pcp_group = SimpleNamespace(world_size=2, rank_in_group=0)
        impl.tp_group = SimpleNamespace(world_size=1, rank_in_group=0)
        args["gather_context"] = args["gather_context"]._replace(
            gathered=_tensor((512, 4, 576), torch.bfloat16)
        )

    def set_turboquant(impl, args):
        impl.enable_sparse_sfa_turboquant = True

    def clear_c8(impl, args):
        impl.enable_sparse_sfa_c8 = False

    def set_dcp_size(impl, args):
        impl.dcp_size = 0

    def clear_dcp_group(impl, args):
        impl.dcp_group = None

    def set_local_topk(impl, args):
        impl._local_topk = True

    def set_kv_gather(impl, args):
        args["dcp_context"].kv_gather_block_ids = _tensor((1,), torch.int32)

    def set_kv_lora_rank(impl, args):
        impl.kv_lora_rank = 256

    def set_rope_dim(impl, args):
        impl.qk_rope_head_dim = 32

    def set_tile_size(impl, args):
        impl.sfa_qsfa_tile_size = 256

    def set_packed_dim(impl, args):
        impl.sfa_qsfa_packed_kv_head_dim = 512

    def set_index_topk(impl, args):
        impl._dcp_index_topk = 1024

    def set_ql_dtype(impl, args):
        args["ql_nope"] = _tensor(args["ql_nope"].shape, torch.float16)

    def clear_q_pe(impl, args):
        args["q_pe"] = None

    def set_ql_device(impl, args):
        args["ql_nope"] = _tensor(args["ql_nope"].shape, torch.bfloat16, device="cpu")

    def set_ql_ndim(impl, args):
        args["ql_nope"] = _tensor((4, 8 * 512), torch.bfloat16)

    def set_ql_shape(impl, args):
        args["ql_nope"] = _tensor((4, 8, 256), torch.bfloat16)

    def set_q_pe_shape(impl, args):
        args["q_pe"] = _tensor((5, 8, 64), torch.bfloat16)

    def clear_gather(impl, args):
        args["gather_context"] = None

    def clear_gathered(impl, args):
        args["gather_context"] = args["gather_context"]._replace(gathered=None)

    def set_packed_dtype(impl, args):
        args["gather_context"] = args["gather_context"]._replace(
            gathered=_tensor((8, 4, 576), torch.float16)
        )

    def set_packed_ndim(impl, args):
        args["gather_context"] = args["gather_context"]._replace(
            gathered=_tensor((32, 576), torch.bfloat16)
        )

    def set_gathered_dim(impl, args):
        args["gather_context"] = args["gather_context"]._replace(
            gathered=_tensor((8, 4, 512), torch.bfloat16)
        )

    def set_packed_noncontiguous(impl, args):
        args["gather_context"] = args["gather_context"]._replace(
            gathered=_tensor((8, 576, 4), torch.bfloat16).transpose(1, 2)
        )

    def set_heads(impl, args):
        args["gather_context"] = args["gather_context"]._replace(
            gathered=_tensor((6, 4, 576), torch.bfloat16)
        )

    def set_tokens_high(impl, args):
        args["gather_context"] = args["gather_context"]._replace(
            gathered=_tensor((8, 1025, 576), torch.bfloat16)
        )
        args["ql_nope"] = _tensor((1025, 8, 512), torch.bfloat16)
        args["q_pe"] = _tensor((1025, 8, 64), torch.bfloat16)
        args["topk_indices"] = _tensor((1025, 2048), torch.int32)

    def set_heads_indivisible(impl, args):
        impl.dcp_size = 3
        impl.dcp_rank = 0

    def set_q_pe_device(impl, args):
        args["q_pe"] = _tensor((4, 8, 64), torch.bfloat16, device="cpu")

    def set_token_mismatch(impl, args):
        args["attn_metadata"].num_input_tokens = 5

    def set_block_size(impl, args):
        args["attn_metadata"].block_size = 64

    def clear_kv(impl, args):
        args["kv_cache"] = ()

    def set_kv_device(impl, args):
        args["kv_cache"] = (_tensor((1, 128, 1, 656), torch.float8_e4m3fn, device="cpu"),)

    def set_kv_dtype(impl, args):
        args["kv_cache"] = (_tensor((1, 128, 1, 656), torch.bfloat16),)

    def set_kv_ndim(impl, args):
        args["kv_cache"] = (_tensor((128, 1, 656), torch.float8_e4m3fn),)

    def set_kv_shape(impl, args):
        args["kv_cache"] = (_tensor((1, 64, 1, 656), torch.float8_e4m3fn),)

    def set_kv_noncontiguous(impl, args):
        kv = _tensor((1, 128, 1, 1312), torch.float8_e4m3fn)[..., ::2]
        args["kv_cache"] = (kv,)

    def set_topk_device(impl, args):
        args["topk_indices"] = _tensor((4, 2048), torch.int32, device="cpu")

    def set_topk_dtype(impl, args):
        args["topk_indices"] = _tensor((4, 2048), torch.int64)

    def set_topk_shape(impl, args):
        args["topk_indices"] = _tensor((4, 1024), torch.int32)

    def set_topk_noncontiguous(impl, args):
        args["topk_indices"] = _tensor((2048, 4), torch.int32).transpose(0, 1)

    def clear_block_table(impl, args):
        args["dcp_context"].block_table = None

    def set_block_table_dtype(impl, args):
        args["dcp_context"].block_table = _tensor((1, 16), torch.int64)

    def set_block_table_ndim(impl, args):
        args["dcp_context"].block_table = _tensor((16,), torch.int32)

    def set_block_table_device(impl, args):
        args["dcp_context"].block_table = _tensor((1, 16), torch.int32, device="cpu")

    def set_block_table_empty(impl, args):
        args["dcp_context"].block_table = _tensor((0, 16), torch.int32)
        args["dcp_context"].seq_lens = _tensor((0,), torch.int32)
        args["actual_seq_lengths_query"] = _tensor((0,), torch.int32)

    def clear_seq_lens(impl, args):
        args["dcp_context"].seq_lens = None

    def set_seq_lens_dtype(impl, args):
        args["dcp_context"].seq_lens = _tensor((1,), torch.int64)

    def set_seq_lens_ndim(impl, args):
        args["dcp_context"].seq_lens = _tensor((1, 1), torch.int32)

    def set_seq_lens_device(impl, args):
        args["dcp_context"].seq_lens = _tensor((1,), torch.int32, device="cpu")

    def set_seq_lens_len(impl, args):
        args["dcp_context"].seq_lens = _tensor((2,), torch.int32)

    def set_seq_lens_noncontiguous(impl, args):
        args["dcp_context"].seq_lens = _tensor((2, 2), torch.int32)[:, 0]

    def clear_actual_query(impl, args):
        args["actual_seq_lengths_query"] = None

    def set_actual_query_dtype(impl, args):
        args["actual_seq_lengths_query"] = _tensor((1,), torch.int64)

    def set_actual_query_device(impl, args):
        args["actual_seq_lengths_query"] = _tensor((1,), torch.int32, device="cpu")

    def set_actual_query_ndim(impl, args):
        args["actual_seq_lengths_query"] = _tensor((1, 1), torch.int32)

    def set_actual_query_len(impl, args):
        args["actual_seq_lengths_query"] = _tensor((3,), torch.int32)

    cases = [
        ("config", lambda impl, args: set_config_false()),
        ("is_950", lambda impl, args: set_not_950()),
        ("model_type", set_model_type),
        ("pcp_decode_sharded", set_pcp_decode_sharded),
        ("pcp_indivisible", set_pcp_indivisible),
        ("pcp_head_group_mismatch", set_pcp_head_group_mismatch),
        ("pcp_expanded_layout", set_pcp_expanded_layout),
        ("pcp_expanded_heads", set_pcp_expanded_heads),
        ("turboquant", set_turboquant),
        ("c8", clear_c8),
        ("dcp_size", set_dcp_size),
        ("dcp_group", clear_dcp_group),
        ("local_topk", set_local_topk),
        ("kv_gather", set_kv_gather),
        ("kv_lora_rank", set_kv_lora_rank),
        ("rope_dim", set_rope_dim),
        ("tile_size", set_tile_size),
        ("packed_kv_dim", set_packed_dim),
        ("index_topk", set_index_topk),
        ("ql_dtype", set_ql_dtype),
        ("q_pe", clear_q_pe),
        ("ql_device", set_ql_device),
        ("ql_ndim", set_ql_ndim),
        ("ql_shape", set_ql_shape),
        ("q_pe_shape", set_q_pe_shape),
        ("gather_context", clear_gather),
        ("gathered", clear_gathered),
        ("packed_dtype", set_packed_dtype),
        ("packed_ndim", set_packed_ndim),
        ("packed_dim", set_gathered_dim),
        ("packed_noncontiguous", set_packed_noncontiguous),
        ("heads", set_heads),
        ("tokens_high", set_tokens_high),
        ("heads_indivisible", set_heads_indivisible),
        ("q_pe_device", set_q_pe_device),
        ("token_mismatch", set_token_mismatch),
        ("block_size", set_block_size),
        ("kv_cache", clear_kv),
        ("kv_device", set_kv_device),
        ("kv_dtype", set_kv_dtype),
        ("kv_ndim", set_kv_ndim),
        ("kv_shape", set_kv_shape),
        ("kv_noncontiguous", set_kv_noncontiguous),
        ("topk_device", set_topk_device),
        ("topk_dtype", set_topk_dtype),
        ("topk_shape", set_topk_shape),
        ("topk_noncontiguous", set_topk_noncontiguous),
        ("block_table", clear_block_table),
        ("block_table_dtype", set_block_table_dtype),
        ("block_table_ndim", set_block_table_ndim),
        ("block_table_device", set_block_table_device),
        ("block_table_empty", set_block_table_empty),
        ("seq_lens", clear_seq_lens),
        ("seq_lens_dtype", set_seq_lens_dtype),
        ("seq_lens_ndim", set_seq_lens_ndim),
        ("seq_lens_device", set_seq_lens_device),
        ("seq_lens_len", set_seq_lens_len),
        ("seq_lens_noncontiguous", set_seq_lens_noncontiguous),
        ("actual_query", clear_actual_query),
        ("actual_query_dtype", set_actual_query_dtype),
        ("actual_query_device", set_actual_query_device),
        ("actual_query_ndim", set_actual_query_ndim),
        ("actual_query_len", set_actual_query_len),
    ]
    config = SimpleNamespace(
        ascend_fusion_config=SimpleNamespace(fusion_ops_flashinfer_qsfa=True)
    )
    for name, mutate in cases:
        monkeypatch.setattr(glm54_sparse_decode, "get_ascend_config", lambda: config)
        monkeypatch.setattr(glm54_sparse_decode, "is_950", lambda: True)
        monkeypatch.setattr(
            glm54_sparse_decode,
            "get_forward_context",
            lambda: SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.NONE),
        )
        monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False)
        monkeypatch.setattr(glm54_sparse_decode, "get_pcp_group", lambda: SimpleNamespace(world_size=1))
        with FakeTensorMode():
            impl, args = _make_case()
            mutate(impl, args)
            assert not impl._flashinfer_qsfa_eligible(**args), name


def test_try_flashinfer_qsfa_maps_arguments_and_waits(env, monkeypatch):
    calls = []
    wait = Mock(side_effect=lambda: calls.append("wait"))
    op_result = None

    def op(*args, **kwargs):
        calls.append("op")
        return op_result

    def a2a(*args, **kwargs):
        calls.append("a2a")
        return merged

    with FakeTensorMode():
        impl, args = _make_case()
        args["gather_context"] = args["gather_context"]._replace(handle=SimpleNamespace(wait=wait))
        op_result = _tensor((2, 4 * (4 * 256 + 4)), torch.int32)
        merged = _tensor((4, 4, 512), torch.float32)
        op_mock = Mock(side_effect=op)
        a2a_mock = Mock(side_effect=a2a)
        monkeypatch.setattr(sfa_cp, "_get_flashinfer_qsfa_op", lambda: op_mock)
        monkeypatch.setattr(torch.ops.vllm, "dcp_a2a_packed_fused", a2a_mock, raising=False)
        result = impl._try_flashinfer_qsfa(**args, return_lse=False)
        assert calls == ["wait", "op", "a2a"]
        wait.assert_called_once_with()
        assert result.dtype == torch.bfloat16
        assert result.shape == (4, 4, 512)
        op_mock.assert_called_once()
        op_args, op_kwargs = op_mock.call_args
        assert op_args[0] is args["gather_context"].gathered
        assert op_args[1] is args["kv_cache"][0]
        assert op_args[2] is args["topk_indices"]
        assert op_args[3] is args["dcp_context"].block_table
        assert op_args[4] is args["actual_seq_lengths_query"]
        assert op_args[5] is args["dcp_context"].seq_lens
        assert op_kwargs == {
            "scale_value": impl.scale,
            "dcp_size": 2,
            "dcp_rank": 0,
            "interleave": 1,
            "cumulative_q": True,
            "cumulative_kv": False,
            "backend": "catlass_dsl",
        }
        a2a_mock.assert_called_once_with(
            op_result,
            4,
            4,
            2,
            "dcp",
            return_lse=False,
        )


def test_try_flashinfer_qsfa_returns_lse(env, monkeypatch):
    with FakeTensorMode():
        impl, args = _make_case()
        send = _tensor((2, 4 * (4 * 256 + 4)), torch.int32)
        merged = _tensor((4, 4, 513), torch.float32)
        monkeypatch.setattr(sfa_cp, "_get_flashinfer_qsfa_op", lambda: Mock(return_value=send))
        a2a = Mock(return_value=merged)
        monkeypatch.setattr(torch.ops.vllm, "dcp_a2a_packed_fused", a2a, raising=False)
        output, lse = impl._try_flashinfer_qsfa(**args, return_lse=True)
        assert output.shape == (4, 4, 512)
        assert lse.shape == (4, 4, 1)
        assert output.dtype == torch.float32
        assert lse.dtype == torch.float32
        assert a2a.call_args.kwargs == {"return_lse": True}


def test_try_flashinfer_qsfa_skips_when_disabled(env, monkeypatch):
    env.ascend_fusion_config.fusion_ops_flashinfer_qsfa = False
    with FakeTensorMode():
        impl, args = _make_case()
        op = Mock(side_effect=AssertionError("disabled path must not load operator"))
        monkeypatch.setattr(sfa_cp, "_get_flashinfer_qsfa_op", op)
        a2a = Mock(side_effect=AssertionError("disabled path must not exchange"))
        monkeypatch.setattr(torch.ops.vllm, "dcp_a2a_packed_fused", a2a, raising=False)
        assert impl._try_flashinfer_qsfa(**args, return_lse=False) is None
        op.assert_not_called()
        a2a.assert_not_called()


def test_try_flashinfer_qsfa_skips_when_operator_unavailable(env, monkeypatch):
    with FakeTensorMode():
        impl, args = _make_case()
        monkeypatch.setattr(sfa_cp, "_get_flashinfer_qsfa_op", lambda: None)
        a2a = Mock(side_effect=AssertionError("unavailable operator must not exchange"))
        monkeypatch.setattr(torch.ops.vllm, "dcp_a2a_packed_fused", a2a, raising=False)
        assert impl._try_flashinfer_qsfa(**args, return_lse=False) is None
        a2a.assert_not_called()


@pytest.mark.parametrize(
    "dcp_ranks, expected_groups",
    [
        pytest.param(
            (0, 4, 1, 5, 2, 6, 3, 7),
            (0, 0, 1, 1, 2, 2, 3, 3),
            id="old-logical-pcp-first-ranks",
        ),
        pytest.param(
            (0, 1, 2, 3, 4, 5, 6, 7),
            (0, 1, 2, 3, 0, 1, 2, 3),
            id="sorted-collective-ranks",
        ),
    ],
)
def test_try_flashinfer_qsfa_expands_pcp_query_head_order(env, monkeypatch, dcp_ranks, expected_groups):
    tokens = 3
    dcp_size, pcp_size, tp_size = 8, 2, 4
    head_groups = dcp_size // pcp_size
    local_heads = 2
    gathered_heads = head_groups * local_heads
    expanded_heads = local_heads * dcp_size
    impl, args = _make_case(
        tokens=tokens,
        heads=local_heads,
        dcp_size=dcp_size,
        pcp_size=pcp_size,
        tp_size=tp_size,
        dcp_ranks=dcp_ranks,
        device="cpu",
    )
    packed = (
        torch.arange(gathered_heads, dtype=torch.float32)
        .view(gathered_heads, 1, 1)
        .expand(gathered_heads, tokens, 576)
        .contiguous()
        .to(torch.bfloat16)
    )
    args["gather_context"] = args["gather_context"]._replace(gathered=packed)
    args["dcp_context"].gather_context = args["gather_context"]
    captured = {}

    def op(packed_query, *rest, **kwargs):
        captured["packed_query"] = packed_query
        peer_words = tokens * (local_heads * 256 + local_heads)
        return torch.zeros((dcp_size, peer_words), dtype=torch.int32)

    def a2a(send, tokens_arg, local_heads_arg, dcp_size_arg, group_name, *, return_lse=False):
        captured["a2a"] = (send, tokens_arg, local_heads_arg, dcp_size_arg, group_name, return_lse)
        return torch.zeros((tokens_arg, local_heads_arg, 512), dtype=torch.float32)

    monkeypatch.setattr(impl, "_flashinfer_qsfa_eligible", lambda *a, **kw: True)
    monkeypatch.setattr(sfa_cp, "_get_flashinfer_qsfa_op", lambda: op)
    monkeypatch.setattr(torch.ops.vllm, "dcp_a2a_packed_fused", a2a, raising=False)
    result = impl._try_flashinfer_qsfa(**args, return_lse=False)
    expanded = captured["packed_query"]
    assert expanded.shape == (expanded_heads, tokens, 576)
    expected_heads = [
        group * local_heads + head
        for group in expected_groups
        for head in range(local_heads)
    ]
    assert expanded[:, 0, 0].to(torch.float32).tolist() == expected_heads
    assert captured["a2a"][1:4] == (tokens, local_heads, dcp_size)
    assert result.shape == (tokens, local_heads, 512)
    assert result.dtype == torch.bfloat16


def test_try_flashinfer_qsfa_reorders_dcp_send_rows(env, monkeypatch):
    tokens = 3
    dcp_size, pcp_size, tp_size = 8, 2, 4
    local_heads = 1
    head_groups = dcp_size // pcp_size
    gathered_heads = head_groups * local_heads
    dcp_ranks = (0, 4, 1, 5, 2, 6, 3, 7)
    impl, args = _make_case(
        tokens=tokens,
        heads=local_heads,
        dcp_size=dcp_size,
        pcp_size=pcp_size,
        tp_size=tp_size,
        dcp_ranks=dcp_ranks,
        device="cpu",
    )
    args["gather_context"] = args["gather_context"]._replace(
        gathered=_tensor((gathered_heads, tokens, 576), torch.bfloat16, device="cpu")
    )
    args["dcp_context"].gather_context = args["gather_context"]
    peer_words = tokens * (local_heads * 256 + local_heads)
    send = torch.arange(dcp_size * peer_words, dtype=torch.int32).reshape(dcp_size, peer_words)
    captured = {}

    def op(*args_op, **kwargs):
        return send

    def a2a(send_arg, tokens_arg, local_heads_arg, dcp_size_arg, group_name, *, return_lse=False):
        captured["send"] = send_arg
        captured["args"] = (tokens_arg, local_heads_arg, dcp_size_arg, group_name)
        return torch.zeros((tokens_arg, local_heads_arg, 512), dtype=torch.float32)

    monkeypatch.setattr(impl, "_flashinfer_qsfa_eligible", lambda *a, **kw: True)
    monkeypatch.setattr(sfa_cp, "_get_flashinfer_qsfa_op", lambda: op)
    monkeypatch.setattr(torch.ops.vllm, "dcp_a2a_packed_fused", a2a, raising=False)
    result = impl._try_flashinfer_qsfa(**args, return_lse=False)
    inverse = torch.tensor([0, 2, 4, 6, 1, 3, 5, 7], dtype=torch.long)
    assert torch.equal(captured["send"], send.index_select(0, inverse))
    assert captured["args"] == (tokens, local_heads, dcp_size, "dcp")
    assert result.shape == (tokens, local_heads, 512)


def test_get_flashinfer_qsfa_op_warns_once_on_import_failure(monkeypatch):
    warning = Mock()
    monkeypatch.setattr(glm54_sparse_decode, "_FLASHINFER_QSFA_OP", None)
    monkeypatch.setattr(glm54_sparse_decode, "_FLASHINFER_QSFA_UNAVAILABLE", False)
    monkeypatch.setattr(glm54_sparse_decode, "_FLASHINFER_QSFA_WARNED", False)
    monkeypatch.setattr(glm54_sparse_decode.logger, "warning", warning)
    monkeypatch.setitem(sys.modules, "flashinfer.glm_v5", None)
    assert glm54_sparse_decode.get_flashinfer_qsfa_op() is None
    assert glm54_sparse_decode.get_flashinfer_qsfa_op() is None
    warning.assert_called_once()
    assert warning.call_args.args[0] == (
        "flashinfer.glm_v5.glm54_qsfa is unavailable; using the existing attention path: %s"
    )
    assert glm54_sparse_decode._FLASHINFER_QSFA_UNAVAILABLE is True
    assert glm54_sparse_decode._FLASHINFER_QSFA_WARNED is True
