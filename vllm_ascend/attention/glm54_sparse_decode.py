# SPDX-License-Identifier: Apache-2.0

from functools import lru_cache
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import get_pcp_group
from vllm.forward_context import get_forward_context
from vllm.logger import logger

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.device.device_config import is_950

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from vllm_ascend.attention.utils import AscendCommonAttentionMetadata
    from vllm_ascend.ops.tilelang.qli import Indexer
    from vllm_ascend.ops.tilelang.qsfa import QSFA


PAGE_SIZE = 128
TOPK = 2048
QSFA_QUERY_TOKENS = 6
QSFA_MAX_BATCH = 50
QSFA_TABLE_WIDTH = 1024
CATLASS_QSFA_TABLE_WIDTH = 1280
QSFA_SCALE = 0.0625
QLI_QUERY_TOKENS = 5
QLI_MAX_BATCH = 64
QLI_KV_LENGTHS = (16384, 921600)

FLASHINFER_QSFA_SUPPORTED_HEADS = (8, 16, 32, 64, 128, 256, 512)

_FLASHINFER_QSFA_OP = None
_FLASHINFER_QSFA_SPLIT_OP = None
_FLASHINFER_QSFA_UNAVAILABLE = False
_FLASHINFER_QSFA_SPLIT_UNAVAILABLE = False
_FLASHINFER_QSFA_WARNED = False


def get_flashinfer_qsfa_op():
    global _FLASHINFER_QSFA_OP, _FLASHINFER_QSFA_UNAVAILABLE, _FLASHINFER_QSFA_WARNED
    if _FLASHINFER_QSFA_UNAVAILABLE:
        return None
    if _FLASHINFER_QSFA_OP is not None:
        return _FLASHINFER_QSFA_OP
    try:
        from flashinfer.glm_v5 import glm54_qsfa
    except Exception as exc:
        _FLASHINFER_QSFA_UNAVAILABLE = True
        if not _FLASHINFER_QSFA_WARNED:
            _FLASHINFER_QSFA_WARNED = True
            logger.warning(
                "flashinfer.glm_v5.glm54_qsfa is unavailable; using the existing attention path: %s",
                exc,
            )
        return None
    _FLASHINFER_QSFA_OP = glm54_qsfa
    return glm54_qsfa


def get_flashinfer_qsfa_split_op():
    global _FLASHINFER_QSFA_SPLIT_OP, _FLASHINFER_QSFA_SPLIT_UNAVAILABLE
    if _FLASHINFER_QSFA_SPLIT_UNAVAILABLE:
        return None
    if _FLASHINFER_QSFA_SPLIT_OP is not None:
        return _FLASHINFER_QSFA_SPLIT_OP
    try:
        from flashinfer.catlass_dsl.models.glm_v5.glm54_qsfa import pipeline

        op = getattr(pipeline, "run_packed_split_q", None)
        if op is None:
            _FLASHINFER_QSFA_SPLIT_UNAVAILABLE = True
            return None
    except Exception:
        _FLASHINFER_QSFA_SPLIT_UNAVAILABLE = True
        return None
    _FLASHINFER_QSFA_SPLIT_OP = op
    return op


def glm54_configured_index_topk(vllm_config) -> int:
    model_config = getattr(vllm_config, "model_config", None)
    for config in (
        getattr(model_config, "hf_text_config", None),
        getattr(model_config, "hf_config", None),
    ):
        index_topk = getattr(config, "index_topk", None)
        if isinstance(index_topk, int) and index_topk > 0:
            return index_topk
    return 0


def flashinfer_qsfa_environment_eligible(
    vllm_config,
    attn_metadata,
    *,
    enable_sparse_sfa_turboquant: bool,
    enable_sparse_sfa_c8: bool,
    dcp_size: int,
    dcp_rank: int,
    interleave: int,
    dcp_group,
    allow_pcp: bool,
    local_topk: bool,
    kv_gather_pending: bool,
    configured_topk: int | None,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    tile_size: int,
    packed_kv_head_dim: int,
) -> bool:
    if not get_ascend_config().ascend_fusion_config.fusion_ops_flashinfer_qsfa:
        return False
    if not is_950():
        return False
    model_config = getattr(vllm_config, "model_config", None)
    hf_text_config = getattr(model_config, "hf_text_config", None)
    if getattr(hf_text_config, "model_type", None) != "glm_loop_text":
        return False
    # The fused operator is capture-safe: its launcher submits through the
    # active TorchNPU stream and requires a prior warmup for each specialization.
    if enable_sparse_sfa_turboquant or not enable_sparse_sfa_c8:
        return False
    if not allow_pcp and get_pcp_group().world_size != 1:
        return False
    if not (1 <= dcp_size <= 8):
        return False
    if dcp_size > 1 and dcp_group is None:
        return False
    if not (0 <= dcp_rank < dcp_size) or interleave < 1:
        return False
    if local_topk or kv_gather_pending:
        return False
    if kv_lora_rank != 512 or qk_rope_head_dim != 64:
        return False
    if tile_size != 128 or packed_kv_head_dim != 656:
        return False
    if configured_topk is None:
        configured_topk = glm54_configured_index_topk(vllm_config)
    if configured_topk != 2048:
        return False
    if getattr(attn_metadata, "num_actual_tokens", -1) != getattr(attn_metadata, "num_input_tokens", -2):
        return False
    if getattr(attn_metadata, "block_size", 0) != 128:
        return False
    if (
        getattr(attn_metadata, "num_prefills", 0) != 0
        or getattr(attn_metadata, "pcp_has_global_prefill", False)
    ):
        return False
    return True


def _flashinfer_qsfa_shared_tensor_eligible(
    device,
    tokens,
    kv_cache,
    topk_indices,
    block_table,
    kv_lengths,
    query_lengths,
) -> bool:
    if kv_cache is None or len(kv_cache) == 0:
        return False
    kv = kv_cache[0]
    if kv.device != device or kv.dtype != torch.float8_e4m3fn:
        return False
    if kv.ndim != 4 or tuple(kv.shape[1:]) != (128, 1, 656) or not kv.is_contiguous():
        return False
    if topk_indices.device != device:
        return False
    if topk_indices.dtype != torch.int32 or not topk_indices.is_contiguous():
        return False
    if tuple(topk_indices.shape) not in ((tokens, 2048), (tokens, 1, 2048)):
        return False
    if block_table is None or block_table.dtype not in (torch.int32, torch.uint16):
        return False
    if block_table.ndim != 2 or not block_table.is_contiguous() or block_table.device != device:
        return False
    batch = block_table.shape[0]
    if batch <= 0:
        return False
    if kv_lengths is None or kv_lengths.dtype != torch.int32 or kv_lengths.ndim != 1:
        return False
    if kv_lengths.device != device:
        return False
    if kv_lengths.numel() != batch or not kv_lengths.is_contiguous():
        return False
    if query_lengths is None or query_lengths.dtype != torch.int32:
        return False
    if query_lengths.device != device:
        return False
    if query_lengths.ndim != 1 or query_lengths.numel() not in (batch, batch + 1):
        return False
    if not query_lengths.is_contiguous():
        return False
    return True


def flashinfer_qsfa_tensor_eligible(
    ql_nope,
    q_pe,
    packed_query,
    kv_cache,
    topk_indices,
    block_table,
    kv_lengths,
    query_lengths,
    attn_metadata,
    *,
    dcp_size: int,
    packed_query_heads: int | None = None,
) -> bool:
    if ql_nope.dtype != torch.bfloat16 or q_pe is None or q_pe.dtype != torch.bfloat16:
        return False
    if ql_nope.device.type != "npu":
        return False
    if ql_nope.ndim != 3 or q_pe.ndim != 3 or ql_nope.shape[:2] != q_pe.shape[:2]:
        return False
    if ql_nope.shape[-1] != 512 or q_pe.shape[-1] != 64:
        return False
    if packed_query is None or packed_query.dtype != torch.bfloat16:
        return False
    if packed_query.ndim != 3 or packed_query.shape[2] != 576 or not packed_query.is_contiguous():
        return False
    heads, tokens, _ = packed_query.shape
    effective_heads = heads if packed_query_heads is None else packed_query_heads
    if effective_heads not in FLASHINFER_QSFA_SUPPORTED_HEADS or not (1 <= tokens <= 1024):
        return False
    if effective_heads % dcp_size:
        return False
    if q_pe.device != ql_nope.device or packed_query.device != ql_nope.device:
        return False
    if tokens != ql_nope.shape[0]:
        return False
    return _flashinfer_qsfa_shared_tensor_eligible(
        ql_nope.device,
        tokens,
        kv_cache,
        topk_indices,
        block_table,
        kv_lengths,
        query_lengths,
    )


def flashinfer_qsfa_split_tensor_eligible(
    ql_nope,
    q_pe,
    kv_cache,
    topk_indices,
    block_table,
    kv_lengths,
    query_lengths,
) -> bool:
    if ql_nope.dtype != torch.bfloat16 or q_pe is None or q_pe.dtype != torch.bfloat16:
        return False
    if ql_nope.device.type != "npu":
        return False
    if ql_nope.ndim != 3 or q_pe.ndim != 3 or ql_nope.shape[:2] != q_pe.shape[:2]:
        return False
    if ql_nope.shape[-1] != 512 or q_pe.shape[-1] != 64:
        return False
    if q_pe.device != ql_nope.device:
        return False
    tokens, heads, _ = ql_nope.shape
    if heads != 64 or not (1 <= tokens <= 1024):
        return False
    if not ql_nope.is_contiguous() or not q_pe.is_contiguous():
        return False
    return _flashinfer_qsfa_shared_tensor_eligible(
        ql_nope.device,
        tokens,
        kv_cache,
        topk_indices,
        block_table,
        kv_lengths,
        query_lengths,
    )


def run_flashinfer_qsfa(
    op,
    packed_query,
    kv,
    topk_indices,
    block_table,
    query_lengths,
    kv_lengths,
    *,
    scale,
    dcp_size,
    dcp_rank,
    interleave,
):
    return op(
        packed_query,
        kv,
        topk_indices,
        block_table,
        query_lengths,
        kv_lengths,
        scale_value=scale,
        dcp_size=dcp_size,
        dcp_rank=dcp_rank,
        interleave=interleave,
        cumulative_q=True,
        cumulative_kv=False,
        backend="catlass_dsl",
    )


def run_flashinfer_qsfa_split(
    op,
    q_nope,
    q_rope,
    kv,
    topk_indices,
    block_table,
    query_lengths,
    kv_lengths,
    *,
    scale,
):
    return op(
        q_nope,
        q_rope,
        kv,
        topk_indices,
        block_table,
        query_lengths,
        kv_lengths,
        scale_value=scale,
        cumulative_q=True,
        cumulative_kv=False,
    )


def unpack_flashinfer_qsfa_single_rank(send, tokens, heads):
    return send[0, : tokens * heads * 256].view(torch.bfloat16).view(tokens, heads, 512)


def supports_glm54_sparse_decode(vllm_config: "VllmConfig", *, allow_pcp: bool = False) -> bool:
    parallel = vllm_config.parallel_config
    return (
        getattr(vllm_config.model_config.hf_text_config, "model_type", None) == "glm_loop_text"
        and parallel.tensor_parallel_size == 1
        and (allow_pcp or parallel.prefill_context_parallel_size == 1)
        and parallel.decode_context_parallel_size == 1
        and is_950()
    )


def _is_unpadded_causal_decode(metadata: "AscendCommonAttentionMetadata") -> bool:
    batch = metadata.num_reqs
    return (
        batch > 0
        and metadata.attn_state in (AscendAttentionState.DecodeOnly, AscendAttentionState.SpecDecoding)
        and metadata.causal is True
        and metadata.num_input_tokens == metadata.num_actual_tokens
        and (metadata.is_prefilling is None or not metadata.is_prefilling[:batch].any())
    )


def is_uniform_decode(metadata: "AscendCommonAttentionMetadata", query_tokens: int, max_batch: int) -> bool:
    batch = metadata.num_reqs
    if (
        batch > max_batch
        or metadata.num_actual_tokens != batch * query_tokens
        or not _is_unpadded_causal_decode(metadata)
    ):
        return False
    starts = metadata.query_start_loc_cpu[: batch + 1]
    return bool((starts.diff() == query_tokens).all())


def qsfa_fits_page_table(
    metadata: "AscendCommonAttentionMetadata", table_width: int, *, max_table_width: int = QSFA_TABLE_WIDTH
) -> bool:
    lengths = metadata.seq_lens_cpu_upper_bound
    max_length = min(table_width, max_table_width) * PAGE_SIZE
    return lengths is not None and bool((lengths[: metadata.num_reqs] <= max_length).all())


def get_catlass_qsfa_query_offsets(
    metadata: "AscendCommonAttentionMetadata", table_width: int
) -> tuple[int, ...] | None:
    if not (
        table_width > 0
        and _is_unpadded_causal_decode(metadata)
        and qsfa_fits_page_table(metadata, table_width, max_table_width=CATLASS_QSFA_TABLE_WIDTH)
    ):
        return None
    num_offsets = metadata.num_reqs + 1
    offsets = tuple(metadata.query_start_loc_cpu[:num_offsets].tolist())
    if (
        len(offsets) == num_offsets
        and offsets[0] == 0
        and offsets[-1] == metadata.num_actual_tokens
        and all(start < end for start, end in zip(offsets, offsets[1:]))
    ):
        return offsets
    return None


def get_fixed_qli_length(metadata: "AscendCommonAttentionMetadata") -> int | None:
    if not (
        metadata.seq_lens_cpu_is_exact
        and metadata.seq_lens_cpu is not None
        and is_uniform_decode(metadata, QLI_QUERY_TOKENS, QLI_MAX_BATCH)
    ):
        return None
    lengths = metadata.seq_lens_cpu[: metadata.num_reqs]
    length = int(lengths[0])
    if length in QLI_KV_LENGTHS and bool((lengths == length).all()):
        return length
    return None


class _SparseDecodeWorkspace:
    def __init__(self) -> None:
        self.qsfa: QSFA | None = None
        self.qli: Indexer | None = None
        self.qli_shape: tuple[int, int] | None = None


@lru_cache(maxsize=1)
def _workspace(stream: torch.npu.Stream) -> _SparseDecodeWorkspace:
    # Sequential layers on a worker stream reuse one workspace per operator.
    # Each call site consumes its result on that stream before reuse.
    return _SparseDecodeWorkspace()


def _is_npu(query: torch.Tensor) -> bool:
    return query.device.type == "npu"


def _is_eager_npu(query: torch.Tensor) -> bool:
    return (
        _is_npu(query)
        and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.NONE
        and not torch.npu.is_current_stream_capturing()
    )


def qsfa_enabled(metadata):
    return (
        getattr(metadata, "use_tilelang_qsfa", False) is True
        or getattr(metadata, "catlass_qsfa_query_offsets", None) is not None
    )


def _compact_qsfa_pages(slots, offsets, width):
    tables = []
    indices = torch.empty_like(slots)
    for start, end in zip(offsets, offsets[1:]):
        rows = slots[start:end]
        pages = rows // PAGE_SIZE
        # Padding must not consume a page-table column at the page-table width limit.
        pages = torch.where(rows >= 0, pages, pages.max().clamp_min(0))
        table, columns = torch.unique(pages, return_inverse=True)
        if table.numel() > width:
            return None
        tables.append(table)
        indices[start:end] = torch.where(rows >= 0, columns.int() * PAGE_SIZE + rows % PAGE_SIZE, -1)
    return indices, torch.nn.utils.rnn.pad_sequence(tables, batch_first=True)


def try_qsfa(
    q_latent: torch.Tensor,
    q_rope: torch.Tensor | None,
    cache: torch.Tensor,
    indices: torch.Tensor,
    table: torch.Tensor | None,
    lengths: torch.Tensor,
    scale: float,
    metadata,
) -> torch.Tensor | None:
    physical = table is None
    catlass_query_offsets = getattr(metadata, "catlass_qsfa_query_offsets", None)
    use_tilelang = getattr(metadata, "use_tilelang_qsfa", False) is True
    query_start_loc = metadata.query_start_loc
    if physical:
        if query_start_loc is None or cache.shape[0] == 0:
            return None
        batch = query_start_loc.numel() - 1
        lengths = lengths.expand(batch)
    else:
        batch = table.shape[0]
    rows = q_latent.shape[0]
    if (
        q_latent.shape != (rows, 64, 512)
        or q_latent.dtype != torch.bfloat16
        or q_rope is None
        or q_rope.shape != (rows, 64, 64)
        or q_rope.dtype != torch.bfloat16
        or indices.shape != (rows, 1, TOPK)
        or indices.dtype != torch.int32
        or cache.shape[1:] != (PAGE_SIZE, 1, 656)
        or cache.dtype != torch.float8_e4m3fn
        or not cache.is_contiguous()
        or (table is not None and table.dtype != torch.int32)
        or lengths.shape != (batch,)
        or lengths.dtype != torch.int32
        or not _is_npu(q_latent)
    ):
        return None
    catlass = (
        catlass_query_offsets is not None
        and len(catlass_query_offsets) == batch + 1
        and catlass_query_offsets[-1] == rows
        and query_start_loc is not None
        and query_start_loc.shape == (batch + 1,)
        and query_start_loc.dtype == torch.int32
        and query_start_loc.device == q_latent.device
    )
    if not catlass and (
        not use_tilelang or not _is_eager_npu(q_latent) or rows != batch * QSFA_QUERY_TOKENS or scale != QSFA_SCALE
    ):
        return None
    if physical:
        width = CATLASS_QSFA_TABLE_WIDTH if catlass else QSFA_TABLE_WIDTH
        if cache.shape[0] <= width:
            table = torch.arange(cache.shape[0], dtype=torch.int32, device=cache.device).expand(batch, -1)
        else:
            # The referenced page count can change on every replay.
            if not _is_eager_npu(q_latent):
                return None
            offsets = catlass_query_offsets if catlass else range(0, rows + 1, QSFA_QUERY_TOKENS)
            compact = _compact_qsfa_pages(indices, offsets, width)
            if compact is None:
                return None
            indices, table = compact
        if not catlass:
            # Resolver slots are causal already. Keep every slot and TopK column visible to all six queries.
            lengths = indices.new_full((batch,), max(table.shape[1] * PAGE_SIZE, TOPK) + QSFA_QUERY_TOKENS - 1)
    if catlass:
        from vllm_ascend.ops.cutlass.mixed_quant_sparse_flash_mla_quant_mode2 import run

        output, _ = run(
            torch.cat((q_latent, q_rope), dim=-1),
            2,
            ori_kv=cache,
            ori_sparse_indices=indices.contiguous(),
            ori_block_table=table[:, :CATLASS_QSFA_TABLE_WIDTH].contiguous(),
            cu_seqlens_q=query_start_loc.contiguous(),
            seqused_ori_kv=lengths.contiguous(),
            softmax_scale=scale,
            ori_mask_mode=0 if physical else 3,
            layout_q="TND",
            layout_kv="PA_BSND",
            query_offsets_cpu=catlass_query_offsets,
        )
        return output
    query = torch.cat((q_latent, q_rope), dim=-1)
    table = table[:, :QSFA_TABLE_WIDTH]
    if table.shape[1] < QSFA_TABLE_WIDTH:
        table = F.pad(table, (0, QSFA_TABLE_WIDTH - table.shape[1]))
    workspace = _workspace(torch.npu.current_stream(query.device))
    if workspace.qsfa is None or workspace.qsfa.batch != batch:
        from vllm_ascend.ops.tilelang.qsfa import QSFA

        workspace.qsfa = QSFA(query, indices)
    return workspace.qsfa(query, cache, indices.contiguous(), table.contiguous(), lengths.contiguous())


def try_qli(
    query: torch.Tensor,
    query_scale: torch.Tensor | None,
    query_shape: torch.Size | tuple[int, ...] | None,
    weights: torch.Tensor,
    key: torch.Tensor,
    key_scale: torch.Tensor,
    table: torch.Tensor,
    length: int,
    topk: int,
) -> torch.Tensor | None:
    batch = table.shape[0]
    rows = batch * QLI_QUERY_TOKENS
    width = length // PAGE_SIZE
    if (
        topk != TOPK
        or query_shape != (rows, 32, 128)
        or query.dtype != torch.float8_e4m3fn
        or query_scale is None
        or query_scale.dtype != torch.float32
        or weights.shape != (rows, 32)
        or key.shape[1:] != (PAGE_SIZE, 1, 128)
        or key.dtype != torch.float8_e4m3fn
        or not key.is_contiguous()
        or key_scale.shape != (*key.shape[:-1], 1)
        or key_scale.dtype != torch.float32
        or not key_scale.is_contiguous()
        or table.shape[1] < width
        or table.dtype != torch.int32
        or not _is_eager_npu(query)
    ):
        return None
    workspace = _workspace(torch.npu.current_stream(query.device))
    if workspace.qli is None or workspace.qli_shape != (batch, length):
        from vllm_ascend.ops.tilelang.qli import Indexer

        workspace.qli = None
        workspace.qli = Indexer(batch, length)
        workspace.qli_shape = (batch, length)
    return workspace.qli(
        query.reshape(rows, 32, 128).contiguous(),
        key,
        query_scale.reshape(rows, 32).contiguous(),
        weights.to(torch.float32).contiguous(),
        key_scale.squeeze(-1),
        table[:, :width].contiguous(),
    )
