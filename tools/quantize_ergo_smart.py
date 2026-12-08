#!/usr/bin/env python3
import argparse
import json
import math
import os
import shutil
import struct
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

QUANT_MXFP4 = 0
QUANT_Q3_G32 = 1
QUANT_Q2_G32 = 2
QUANT_Q2_G64 = 3

QUANT_NAME_TO_ID = {
    "mxfp4": QUANT_MXFP4,
    "q3_g32": QUANT_Q3_G32,
    "q2_g32": QUANT_Q2_G32,
    "q2_g64": QUANT_Q2_G64,
}

E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)

DTYPE_TO_NP = {
    "F32": np.float32,
    "F16": np.float16,
    "BF16": np.uint16,
    "U8": np.uint8,
    "I8": np.int8,
    "I32": np.int32,
    "I64": np.int64,
}


def align64(x: int) -> int:
    return (x + 63) & ~63


def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def f32_to_bf16(arr: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    rounding = ((u32 >> 16) & 1) + np.uint32(0x7FFF)
    return ((u32 + rounding) >> 16).astype(np.uint16)


def ue8m0_to_f32(scales_u8: np.ndarray) -> np.ndarray:
    e = scales_u8.astype(np.uint32)
    out = np.empty_like(e, dtype=np.float32)
    normal = (e > 0) & (e < 255)
    out[normal] = (e[normal] << 23).view(np.float32)
    out[e == 0] = np.float32(2.0 ** -127)
    out[e == 255] = np.nan
    return out


def dequant_mxfp4(packed_u8: np.ndarray, scales_u8: np.ndarray) -> np.ndarray:
    rows, half_cols = packed_u8.shape
    cols = half_cols * 2
    lo = packed_u8 & 0x0F
    hi = (packed_u8 >> 4) & 0x0F
    vals = np.empty((rows, cols), dtype=np.float32)
    vals[:, 0::2] = E2M1_LUT[lo]
    vals[:, 1::2] = E2M1_LUT[hi]
    sc = ue8m0_to_f32(scales_u8)
    vals = vals.reshape(rows, cols // 32, 32) * sc[:, :, None]
    return vals.reshape(rows, cols)


def quant_mxfp4(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    rows, cols = w.shape
    assert cols % 32 == 0
    g = w.astype(np.float32).reshape(rows, cols // 32, 32)
    amax = np.max(np.abs(g), axis=-1)
    exp = np.ceil(np.log2(np.maximum(amax / 6.0, 2.0 ** -127))).astype(np.int32) + 127
    exp = np.clip(exp, 1, 254).astype(np.uint8)
    sc = ue8m0_to_f32(exp)
    scaled = g / np.maximum(sc[:, :, None], 1e-38)
    sign = (scaled < 0).astype(np.uint8) << 3
    ax = np.abs(scaled)
    mag = np.zeros_like(sign)
    mag = np.where(ax >= 0.25, 1, mag)
    mag = np.where(ax >= 0.75, 2, mag)
    mag = np.where(ax >= 1.25, 3, mag)
    mag = np.where(ax >= 1.75, 4, mag)
    mag = np.where(ax >= 2.50, 5, mag)
    mag = np.where(ax >= 3.50, 6, mag)
    mag = np.where(ax >= 5.00, 7, mag)
    nib = (sign | mag).reshape(rows, cols)
    packed = (nib[:, 0::2] | (nib[:, 1::2] << 4)).astype(np.uint8)
    return packed, exp


def float_to_fp8_e4m3_rowwise(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    w32 = np.ascontiguousarray(w, dtype=np.float32)
    amax = np.max(np.abs(w32), axis=-1)
    scale = np.where(amax > 0.0, amax / 448.0, 1.0).astype(np.float32)
    x = np.clip(w32 / scale[:, None], -448.0, 448.0)

    sign = (x < 0).astype(np.uint8) << 7
    ax = np.abs(x)
    out = np.zeros_like(sign)

    sub = ax < (2.0 ** -6)
    if np.any(sub):
        m_sub = np.round(ax[sub] / (2.0 ** -9)).astype(np.int32)
        m_sub = np.clip(m_sub, 0, 7)
        out[sub] = m_sub.astype(np.uint8)

    norm = ~sub
    if np.any(norm):
        an = ax[norm]
        e_unbiased = np.floor(np.log2(np.maximum(an, 2.0 ** -6))).astype(np.int32)
        e_biased = e_unbiased + 7
        mant = np.round((an / (2.0 ** e_unbiased) - 1.0) * 8.0).astype(np.int32)
        carry = mant >= 8
        mant = np.where(carry, 0, mant)
        e_biased = np.where(carry, e_biased + 1, e_biased)
        overflow = (e_biased > 15) | ((e_biased == 15) & (mant > 6))
        e_biased = np.where(overflow, 15, e_biased)
        mant = np.where(overflow, 6, mant)
        out[norm] = ((e_biased.astype(np.uint8) << 3) | mant.astype(np.uint8))

    fp8 = (sign | out).astype(np.uint8)
    return fp8, scale


def dequant_fp8_e4m3_rowwise(fp8: np.ndarray, scale: np.ndarray) -> np.ndarray:
    sign = np.where((fp8 & 0x80) != 0, -1.0, 1.0).astype(np.float32)
    exp = ((fp8 >> 3) & 0x0F).astype(np.int32)
    mant = (fp8 & 0x07).astype(np.float32)
    val = np.where(
        exp == 0,
        mant * (2.0 ** -9),
        (1.0 + mant / 8.0) * np.ldexp(np.ones_like(mant), exp - 7),
    )
    return (sign * val * scale[:, None]).astype(np.float32)


def quant_q3_g32(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows, cols = w.shape
    assert cols % 32 == 0
    g = w.astype(np.float32).reshape(rows, cols // 32, 32)
    rms = np.sqrt(np.mean(g * g, axis=-1))
    scale = (rms * 0.5860).astype(np.float16)
    sc32 = scale.astype(np.float32)
    inv = np.where(sc32 > 0.0, 1.0 / sc32, 0.0)
    q = np.clip(np.floor(g * inv[:, :, None] + 4.0), 0.0, 7.0).astype(np.uint8)
    q = q.reshape(rows, cols)

    q_lo = q & 0x03
    lo = (
        q_lo[:, 0::4]
        | (q_lo[:, 1::4] << 2)
        | (q_lo[:, 2::4] << 4)
        | (q_lo[:, 3::4] << 6)
    ).astype(np.uint8)

    q_hi = (q >> 2) & 0x01
    hi = np.zeros((rows, cols // 8), dtype=np.uint8)
    for bit in range(8):
        hi |= q_hi[:, bit::8] << bit
    return lo, hi, scale


def dequant_q3_g32(lo: np.ndarray, hi: np.ndarray, scale_f16: np.ndarray) -> np.ndarray:
    rows = lo.shape[0]
    cols = lo.shape[1] * 4
    q = np.empty((rows, cols), dtype=np.uint8)
    q[:, 0::4] = lo & 0x03
    q[:, 1::4] = (lo >> 2) & 0x03
    q[:, 2::4] = (lo >> 4) & 0x03
    q[:, 3::4] = (lo >> 6) & 0x03
    for bit in range(8):
        q[:, bit::8] |= ((hi >> bit) & 0x01) << 2
    qf = q.astype(np.float32) - 3.5
    sc = scale_f16.astype(np.float32)
    return (qf.reshape(rows, cols // 32, 32) * sc[:, :, None]).reshape(rows, cols)


def quant_q2_g(w: np.ndarray, group_size: int) -> Tuple[np.ndarray, np.ndarray]:
    rows, cols = w.shape
    assert cols % group_size == 0
    g = w.astype(np.float32).reshape(rows, cols // group_size, group_size)
    rms = np.sqrt(np.mean(g * g, axis=-1))
    scale = (rms * 0.9957).astype(np.float16)
    sc32 = scale.astype(np.float32)
    inv = np.where(sc32 > 0.0, 1.0 / sc32, 0.0)
    q = np.clip(np.floor(g * inv[:, :, None] + 2.0), 0.0, 3.0).astype(np.uint8)
    q = q.reshape(rows, cols)
    lo = (
        q[:, 0::4]
        | (q[:, 1::4] << 2)
        | (q[:, 2::4] << 4)
        | (q[:, 3::4] << 6)
    ).astype(np.uint8)
    return lo, scale


def dequant_q2_g(lo: np.ndarray, scale_f16: np.ndarray, group_size: int) -> np.ndarray:
    rows = lo.shape[0]
    cols = lo.shape[1] * 4
    q = np.empty((rows, cols), dtype=np.uint8)
    q[:, 0::4] = lo & 0x03
    q[:, 1::4] = (lo >> 2) & 0x03
    q[:, 2::4] = (lo >> 4) & 0x03
    q[:, 3::4] = (lo >> 6) & 0x03
    qf = q.astype(np.float32) - 1.5
    sc = scale_f16.astype(np.float32)
    return (qf.reshape(rows, cols // group_size, group_size) * sc[:, :, None]).reshape(rows, cols)


def pack_expert_blob(
    up_w: np.ndarray,
    down_w: np.ndarray,
    quant_id: int,
    up_raw: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    down_raw: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> bytes:
    parts: List[bytes] = []

    def append_aligned(arr: np.ndarray) -> None:
        raw = np.ascontiguousarray(arr).tobytes()
        parts.append(raw)
        pad = align64(len(raw)) - len(raw)
        if pad:
            parts.append(b"\x00" * pad)

    if quant_id == QUANT_MXFP4:
        up_p, up_s = up_raw if up_raw is not None else quant_mxfp4(up_w)
        dn_p, dn_s = down_raw if down_raw is not None else quant_mxfp4(down_w)
        append_aligned(up_p)
        append_aligned(up_s)
        append_aligned(dn_p)
        append_aligned(dn_s)
    elif quant_id == QUANT_Q3_G32:
        up_lo, up_hi, up_sc = quant_q3_g32(up_w)
        dn_lo, dn_hi, dn_sc = quant_q3_g32(down_w)
        append_aligned(up_lo)
        append_aligned(up_hi)
        append_aligned(up_sc)
        append_aligned(dn_lo)
        append_aligned(dn_hi)
        append_aligned(dn_sc)
    elif quant_id == QUANT_Q2_G32:
        up_lo, up_sc = quant_q2_g(up_w, 32)
        dn_lo, dn_sc = quant_q2_g(down_w, 32)
        append_aligned(up_lo)
        append_aligned(up_sc)
        append_aligned(dn_lo)
        append_aligned(dn_sc)
    elif quant_id == QUANT_Q2_G64:
        up_lo, up_sc = quant_q2_g(up_w, 64)
        dn_lo, dn_sc = quant_q2_g(down_w, 64)
        append_aligned(up_lo)
        append_aligned(up_sc)
        append_aligned(dn_lo)
        append_aligned(dn_sc)
    else:
        raise ValueError(f"Unsupported quant_id: {quant_id}")
    return b"".join(parts)


def unpack_expert_blob(
    blob: bytes, quant_id: int, hidden_size: int, moe_inter: int
) -> Tuple[np.ndarray, np.ndarray]:
    D = hidden_size
    I = moe_inter
    cur = 0

    def take(shape: Tuple[int, ...], dtype) -> np.ndarray:
        nonlocal cur
        nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
        arr = np.frombuffer(blob, dtype=dtype, count=int(np.prod(shape)), offset=cur).reshape(shape)
        cur = align64(cur + nbytes)
        return arr

    if quant_id == QUANT_MXFP4:
        up_p = take((I, D // 2), np.uint8)
        up_s = take((I, D // 32), np.uint8)
        dn_p = take((D, I // 2), np.uint8)
        dn_s = take((D, I // 32), np.uint8)
        return dequant_mxfp4(up_p, up_s), dequant_mxfp4(dn_p, dn_s)
    if quant_id == QUANT_Q3_G32:
        up_lo = take((I, D // 4), np.uint8)
        up_hi = take((I, D // 8), np.uint8)
        up_sc = take((I, D // 32), np.float16)
        dn_lo = take((D, I // 4), np.uint8)
        dn_hi = take((D, I // 8), np.uint8)
        dn_sc = take((D, I // 32), np.float16)
        return dequant_q3_g32(up_lo, up_hi, up_sc), dequant_q3_g32(dn_lo, dn_hi, dn_sc)
    if quant_id == QUANT_Q2_G32:
        up_lo = take((I, D // 4), np.uint8)
        up_sc = take((I, D // 32), np.float16)
        dn_lo = take((D, I // 4), np.uint8)
        dn_sc = take((D, I // 32), np.float16)
        return dequant_q2_g(up_lo, up_sc, 32), dequant_q2_g(dn_lo, dn_sc, 32)
    if quant_id == QUANT_Q2_G64:
        up_lo = take((I, D // 4), np.uint8)
        up_sc = take((I, D // 64), np.float16)
        dn_lo = take((D, I // 4), np.uint8)
        dn_sc = take((D, I // 64), np.float16)
        return dequant_q2_g(up_lo, up_sc, 64), dequant_q2_g(dn_lo, dn_sc, 64)
    raise ValueError(f"Unsupported quant_id: {quant_id}")


def read_safetensors(path: Path) -> Dict[str, Tuple[str, Tuple[int, ...], bytes]]:
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        data_base = 8 + hdr_len
        out: Dict[str, Tuple[str, Tuple[int, ...], bytes]] = {}
        for name, meta in hdr.items():
            if name == "__metadata__":
                continue
            s, e = meta["data_offsets"]
            f.seek(data_base + s)
            out[name] = (meta["dtype"], tuple(meta["shape"]), f.read(e - s))
        return out


def write_safetensors(path: Path, tensors: Dict[str, Tuple[str, Tuple[int, ...], bytes]]) -> int:
    header: Dict[str, dict] = {}
    offset = 0
    ordered = sorted(tensors.keys())
    for k in ordered:
        dtype, shape, raw = tensors[k]
        header[k] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for k in ordered:
            f.write(tensors[k][2])
    return 8 + len(hdr_bytes) + offset


def rank_hot_experts(
    num_experts: int,
    hot_ratio: float,
    router_bias: Optional[np.ndarray],
    expert_norms: np.ndarray,
    hot_override: Optional[List[int]] = None,
) -> np.ndarray:
    n_hot = int(round(num_experts * max(0.0, min(1.0, hot_ratio))))
    is_hot = np.zeros(num_experts, dtype=bool)
    if n_hot <= 0:
        return is_hot
    if n_hot >= num_experts:
        is_hot[:] = True
        return is_hot
    if hot_override is not None:
        for idx in hot_override[:n_hot]:
            if 0 <= idx < num_experts:
                is_hot[idx] = True
        return is_hot
    score = expert_norms.astype(np.float64)
    if router_bias is not None and router_bias.shape[0] == num_experts:
        b = router_bias.astype(np.float64)
        b_norm = (b - np.mean(b)) / (np.std(b) + 1e-6)
        s_norm = (score - np.mean(score)) / (np.std(score) + 1e-6)
        score = 0.6 * b_norm + 0.4 * s_norm
    top_idx = np.argsort(-score, kind="stable")[:n_hot]
    is_hot[top_idx] = True
    return is_hot


def read_single_tensor(
    input_dir: Path,
    weight_map: Dict[str, str],
    current_shard: str,
    current_tensors: Dict[str, Tuple[str, Tuple[int, ...], bytes]],
    key: str,
) -> Tuple[str, Tuple[int, ...], bytes]:
    if key in current_tensors:
        return current_tensors[key]
    shard_name = weight_map[key]
    with open(input_dir / shard_name, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        meta = hdr[key]
        s, e = meta["data_offsets"]
        f.seek(8 + hdr_len + s)
        return (meta["dtype"], tuple(meta["shape"]), f.read(e - s))


def quantize_ergo_checkpoint(
    input_dir: Path,
    output_dir: Path,
    hot_quant: str = "q3_g32",
    cold_quant: str = "q2_g64",
    hot_ratio: float = 0.10,
    dense_dtype: str = "fp8",
    hot_experts_map: Optional[Dict[str, List[int]]] = None,
) -> Dict[str, int]:
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = input_dir / "config.json"
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    idx_path = input_dir / "model.safetensors.index.json"
    with open(idx_path, "r", encoding="utf-8") as f:
        idx = json.load(f)

    hot_q = QUANT_NAME_TO_ID[hot_quant]
    cold_q = QUANT_NAME_TO_ID[cold_quant]

    weight_map: Dict[str, str] = idx["weight_map"]
    shards = sorted(set(weight_map.values()))
    new_weight_map: Dict[str, str] = {}
    total_out_bytes = 0
    total_experts_quantized = 0
    total_hot = 0
    total_cold = 0

    global_moe_handled = set()
    for k in weight_map:
        if k.endswith(".feed_forward.up_proj"):
            prefix = k[: -len(".feed_forward.up_proj")]
            global_moe_handled.update([
                f"{prefix}.feed_forward.up_proj",
                f"{prefix}.feed_forward.up_proj_scale",
                f"{prefix}.feed_forward.down_proj",
                f"{prefix}.feed_forward.down_proj_scale",
            ])

    dense_fp8_suffixes = (
        ".attention.wqkv.weight",
        ".attention.wo.weight",
        ".feed_forward.up.weight",
        ".feed_forward.down.weight",
        ".feed_forward.shared_up_proj",
        ".feed_forward.shared_down_proj",
    )

    for shard_name in shards:
        shard_tensors = read_safetensors(input_dir / shard_name)
        out_tensors: Dict[str, Tuple[str, Tuple[int, ...], bytes]] = {}

        moe_prefixes = set()
        for k in shard_tensors:
            if k.endswith(".feed_forward.up_proj"):
                moe_prefixes.add(k[: -len(".feed_forward.up_proj")])

        for prefix in sorted(moe_prefixes):
            layer_id = prefix.split(".")[-1]
            up_k = f"{prefix}.feed_forward.up_proj"
            up_sc_k = f"{prefix}.feed_forward.up_proj_scale"
            dn_k = f"{prefix}.feed_forward.down_proj"
            dn_sc_k = f"{prefix}.feed_forward.down_proj_scale"
            rb_k = f"{prefix}.feed_forward.router_bias"

            _, up_shape, up_raw = read_single_tensor(input_dir, weight_map, shard_name, shard_tensors, up_k)
            _, up_sc_shape, up_sc_raw = read_single_tensor(input_dir, weight_map, shard_name, shard_tensors, up_sc_k)
            _, dn_shape, dn_raw = read_single_tensor(input_dir, weight_map, shard_name, shard_tensors, dn_k)
            _, dn_sc_shape, dn_sc_raw = read_single_tensor(input_dir, weight_map, shard_name, shard_tensors, dn_sc_k)

            up_u8 = np.frombuffer(up_raw, dtype=np.uint8).reshape(up_shape)
            up_sc = np.frombuffer(up_sc_raw, dtype=np.uint8).reshape(up_sc_shape)
            dn_u8 = np.frombuffer(dn_raw, dtype=np.uint8).reshape(dn_shape)
            dn_sc = np.frombuffer(dn_sc_raw, dtype=np.uint8).reshape(dn_sc_shape)
            num_e = up_shape[0]

            rb = None
            if rb_k in weight_map:
                _, rb_shape, rb_raw = read_single_tensor(input_dir, weight_map, shard_name, shard_tensors, rb_k)
                rb = np.frombuffer(rb_raw, dtype=np.float32).reshape(rb_shape)

            expert_norms = np.empty(num_e, dtype=np.float32)
            for e in range(num_e):
                expert_norms[e] = float(np.mean(ue8m0_to_f32(up_sc[e]))) + float(np.mean(ue8m0_to_f32(dn_sc[e])))

            override = hot_experts_map.get(layer_id) if hot_experts_map else None
            is_hot = rank_hot_experts(num_e, hot_ratio, rb, expert_norms, override)

            qmap = np.empty(num_e, dtype=np.uint8)
            offsets = np.zeros(num_e + 1, dtype=np.int64)
            blobs: List[bytes] = []
            cur_off = 0
            for e in range(num_e):
                qid = hot_q if is_hot[e] else cold_q
                qmap[e] = qid
                if is_hot[e]:
                    total_hot += 1
                else:
                    total_cold += 1
                total_experts_quantized += 1
                if qid == QUANT_MXFP4:
                    blob = pack_expert_blob(
                        np.empty(0), np.empty(0), QUANT_MXFP4,
                        up_raw=(up_u8[e], up_sc[e]),
                        down_raw=(dn_u8[e], dn_sc[e]),
                    )
                else:
                    up_f32 = dequant_mxfp4(up_u8[e], up_sc[e])
                    dn_f32 = dequant_mxfp4(dn_u8[e], dn_sc[e])
                    blob = pack_expert_blob(up_f32, dn_f32, qid)
                blobs.append(blob)
                cur_off += len(blob)
                offsets[e + 1] = cur_off

            packed_bytes = b"".join(blobs)
            out_tensors[f"{prefix}.feed_forward.expert_quant_map"] = ("U8", (num_e,), qmap.tobytes())
            out_tensors[f"{prefix}.feed_forward.expert_offsets"] = ("I64", (num_e + 1,), offsets.tobytes())
            out_tensors[f"{prefix}.feed_forward.experts_packed"] = ("U8", (len(packed_bytes),), packed_bytes)

        for k, (dtype, shape, raw) in shard_tensors.items():
            if k in global_moe_handled:
                continue
            if k == "tok_embeddings.weight" and dtype == "F32":
                arr = np.frombuffer(raw, dtype=np.float32).reshape(shape)
                bf = f32_to_bf16(arr)
                out_tensors[k] = ("BF16", shape, bf.tobytes())
            elif dense_dtype == "fp8" and (k.endswith(dense_fp8_suffixes) or k == "output.weight"):
                if dtype == "BF16":
                    arr = bf16_to_f32(np.frombuffer(raw, dtype=np.uint16).reshape(shape))
                elif dtype == "F32":
                    arr = np.frombuffer(raw, dtype=np.float32).reshape(shape)
                else:
                    out_tensors[k] = (dtype, shape, raw)
                    continue
                fp8, sc = float_to_fp8_e4m3_rowwise(arr)
                out_tensors[f"{k}_fp8"] = ("U8", shape, fp8.tobytes())
                out_tensors[f"{k}_scale"] = ("F32", (shape[0],), sc.tobytes())
            else:
                out_tensors[k] = (dtype, shape, raw)

        shard_bytes = write_safetensors(output_dir / shard_name, out_tensors)
        total_out_bytes += shard_bytes
        for k in out_tensors:
            new_weight_map[k] = shard_name

    new_idx = {
        "metadata": {"total_size": total_out_bytes},
        "weight_map": new_weight_map,
    }
    with open(output_dir / "model.safetensors.index.json", "w", encoding="utf-8") as f:
        json.dump(new_idx, f, indent=2)

    cfg["warpgrid_smart_quant"] = {
        "dense_quant": dense_dtype,
        "hot_expert_quant": hot_quant,
        "cold_expert_quant": cold_quant,
        "hot_expert_ratio": hot_ratio,
    }
    with open(output_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    for aux in ("tokenizer.json", "tokenizer.model", "tokenizer_config.json",
                "generation_config.json", "chat_template.jinja"):
        src = input_dir / aux
        if src.exists():
            shutil.copy2(src, output_dir / aux)

    return {
        "total_out_bytes": total_out_bytes,
        "total_experts": total_experts_quantized,
        "hot_experts": total_hot,
        "cold_experts": total_cold,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Streaming layer-by-layer smart quantizer for Amazon-FMR/Ergo")
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--hot-quant", choices=list(QUANT_NAME_TO_ID.keys()), default="q3_g32")
    ap.add_argument("--cold-quant", choices=list(QUANT_NAME_TO_ID.keys()), default="q2_g64")
    ap.add_argument("--hot-ratio", type=float, default=0.10)
    ap.add_argument("--dense-dtype", choices=["fp8", "bf16"], default="fp8")
    ap.add_argument("--hot-experts-json", type=Path, default=None)
    args = ap.parse_args()

    hot_map = None
    if args.hot_experts_json is not None:
        with open(args.hot_experts_json, "r", encoding="utf-8") as f:
            hot_map = json.load(f)

    stats = quantize_ergo_checkpoint(
        args.input,
        args.output,
        hot_quant=args.hot_quant,
        cold_quant=args.cold_quant,
        hot_ratio=args.hot_ratio,
        dense_dtype=args.dense_dtype,
        hot_experts_map=hot_map,
    )
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
