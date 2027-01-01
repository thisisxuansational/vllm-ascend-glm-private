# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
"""Precompile flashinfer GLM-5.4 QSFA specializations before serving."""

from time import perf_counter

from vllm.logger import logger


def warmup_flashinfer_qsfa(worker) -> None:
    """Precompile the finite QSFA schedule variants for every layout.

    Runs once per worker before ACL graph capture. Only the consumer/D side
    compiles (P-side workers with ``kv_role == "kv_producer"`` skip it), and
    each distinct (device, heads, dcp_size) layout is warmed once. Layouts
    cover the trimmed ``num_attention_heads // tp_size`` (DCP1) or full head
    count (DCP>1) used by the sparse decode layers.
    """
    config = getattr(getattr(worker, "model_runner", None), "ascend_config", None)
    fusion = getattr(config, "ascend_fusion_config", None)
    if not getattr(fusion, "fusion_ops_flashinfer_qsfa", False):
        return

    from flashinfer.catlass_dsl.models.glm_v5.glm54_qsfa import pipeline

    vllm_config = worker.vllm_config
    transfer = getattr(vllm_config, "kv_transfer_config", None)
    if transfer is not None and getattr(transfer, "kv_role", None) == "kv_producer":
        return
    parallel = vllm_config.parallel_config
    text_config = vllm_config.model_config.hf_text_config
    model_heads = int(getattr(text_config, "num_attention_heads", 64))
    tp_size = max(1, int(getattr(parallel, "tensor_parallel_size", 1)))
    spec = getattr(vllm_config, "speculative_config", None)
    query_len = 1 + (getattr(spec, "num_speculative_tokens", 0) or 0) if spec is not None else 1
    max_batches = int(getattr(vllm_config.scheduler_config, "max_num_seqs", 1))
    layers = vllm_config.compilation_config.static_forward_context
    device = worker.device
    seen = set()
    start = perf_counter()
    for layer in layers.values():
        impl = getattr(layer, "impl", None)
        if impl is None or not hasattr(impl, "sfa_qsfa_tile_size"):
            continue
        dcp_size = max(1, int(getattr(impl, "dcp_size", 1)))
        if dcp_size > 1:
            heads = model_heads
        else:
            heads = max(1, model_heads // tp_size)
        key = (str(device), heads, dcp_size)
        if key in seen:
            continue
        seen.add(key)
        pipeline.warmup_compiled_variants(
            device, heads, dcp_size, query_len=query_len, max_batches=max_batches
        )
    if seen:
        logger.info(
            "flashinfer GLM54 QSFA warmup prepared %d layout(s) in %.3fs",
            len(seen),
            perf_counter() - start,
        )
