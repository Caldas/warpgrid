#!/usr/bin/env python3
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import quantize_ergo_smart as q


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = np.linalg.norm(af) * np.linalg.norm(bf)
    if denom == 0.0:
        return 1.0
    return float(np.dot(af, bf) / denom)


def test_quant_primitives_roundtrip_and_cosine() -> None:
    rng = np.random.default_rng(42)
    w = rng.normal(0.0, 0.05, size=(64, 256)).astype(np.float32)

    fp8, sc = q.float_to_fp8_e4m3_rowwise(w)
    w_fp8 = q.dequant_fp8_e4m3_rowwise(fp8, sc)
    cos_fp8 = cosine_sim(w, w_fp8)
    assert cos_fp8 > 0.999, f"FP8 cosine too low: {cos_fp8}"

    p4, s4 = q.quant_mxfp4(w)
    w_mxfp4 = q.dequant_mxfp4(p4, s4)
    cos_mxfp4 = cosine_sim(w, w_mxfp4)
    assert cos_mxfp4 > 0.985, f"MXFP4 cosine too low: {cos_mxfp4}"

    lo3, hi3, sc3 = q.quant_q3_g32(w_mxfp4)
    w_q3 = q.dequant_q3_g32(lo3, hi3, sc3)
    cos_q3 = cosine_sim(w_mxfp4, w_q3)
    assert cos_q3 > 0.975, f"Q3_G32 cosine too low: {cos_q3}"

    lo2_32, sc2_32 = q.quant_q2_g(w_mxfp4, 32)
    w_q2_32 = q.dequant_q2_g(lo2_32, sc2_32, 32)
    cos_q2_32 = cosine_sim(w_mxfp4, w_q2_32)
    assert cos_q2_32 > 0.92, f"Q2_G32 cosine too low: {cos_q2_32}"

    lo2_64, sc2_64 = q.quant_q2_g(w_mxfp4, 64)
    w_q2_64 = q.dequant_q2_g(lo2_64, sc2_64, 64)
    cos_q2_64 = cosine_sim(w_mxfp4, w_q2_64)
    assert cos_q2_64 > 0.92, f"Q2_G64 cosine too low: {cos_q2_64}"

    print(
        f"[PASS] primitives cosine: fp8={cos_fp8:.5f} mxfp4={cos_mxfp4:.5f} "
        f"q3_g32={cos_q3:.5f} q2_g32={cos_q2_32:.5f} q2_g64={cos_q2_64:.5f}"
    )


def test_blob_sizes_match_full_ergo_layout() -> None:
    D, I = 128, 64
    rng = np.random.default_rng(7)
    up = rng.normal(0.0, 0.04, size=(I, D)).astype(np.float32)
    dn = rng.normal(0.0, 0.04, size=(D, I)).astype(np.float32)

    for qid, expected in [
        (q.QUANT_MXFP4, q.align64(I * D // 2) + q.align64(I * D // 32) + q.align64(D * I // 2) + q.align64(D * I // 32)),
        (q.QUANT_Q3_G32, q.align64(I * D // 4) + q.align64(I * D // 8) + q.align64(I * D // 32 * 2) +
                         q.align64(D * I // 4) + q.align64(D * I // 8) + q.align64(D * I // 32 * 2)),
        (q.QUANT_Q2_G32, q.align64(I * D // 4) + q.align64(I * D // 32 * 2) +
                         q.align64(D * I // 4) + q.align64(D * I // 32 * 2)),
        (q.QUANT_Q2_G64, q.align64(I * D // 4) + q.align64(I * D // 64 * 2) +
                         q.align64(D * I // 4) + q.align64(D * I // 64 * 2)),
    ]:
        blob = q.pack_expert_blob(up, dn, qid)
        assert len(blob) == expected, f"qid={qid} len={len(blob)} != {expected}"
        up_r, dn_r = q.unpack_expert_blob(blob, qid, D, I)
        assert up_r.shape == (I, D) and dn_r.shape == (D, I)
        assert cosine_sim(up, up_r) > 0.91
        assert cosine_sim(dn, dn_r) > 0.91

    print("[PASS] expert blob sizes & unpack round-trip")


def test_streaming_checkpoint_e2e() -> None:
    rng = np.random.default_rng(123)
    V, D, I_dense, I_moe, I_shared, E = 64, 128, 256, 64, 128, 8
    QKV = (4 + 2 * 1) * 32

    with tempfile.TemporaryDirectory() as td:
        in_dir = Path(td) / "ergo_in"
        out_dir = Path(td) / "ergo_out"
        in_dir.mkdir()

        cfg = {
            "architectures": ["ErgoForCausalLM"],
            "model_type": "ergo",
            "vocab_size": V,
            "hidden_size": D,
            "num_hidden_layers": 2,
            "num_dense_blocks": 1,
            "first_dense_intermediate_size": I_dense,
            "moe_intermediate_size": I_moe,
            "shared_intermediate_size": I_shared,
            "num_attention_heads": 4,
            "num_key_value_heads": 1,
            "head_dim": 32,
            "num_experts": E,
            "num_experts_per_tok": 2,
            "global_attention_every_n_layers": 2,
            "local_attention_window": 512,
            "moe_expert_output_rms_norm": True,
            "moe_routed_scaling_factor": 2.8284271247461903,
            "rms_norm_eps": 1e-12,
            "quantization_config": {"quant_method": "mxfp4"},
        }
        (in_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

        tok_emb = rng.normal(0.0, 0.05, size=(V, D)).astype(np.float32)
        out_w = rng.normal(0.0, 0.05, size=(V, D)).astype(np.float32)
        norm_w = np.ones((D,), dtype=np.float32)

        s1 = {
            "tok_embeddings.weight": ("F32", (V, D), tok_emb.tobytes()),
            "output.weight": ("BF16", (V, D), q.f32_to_bf16(out_w).tobytes()),
            "norm.weight": ("F32", (D,), norm_w.tobytes()),
        }
        q.write_safetensors(in_dir / "model-00001-of-00003.safetensors", s1)

        l0_wqkv = rng.normal(0.0, 0.04, size=(QKV, D)).astype(np.float32)
        l0_wo = rng.normal(0.0, 0.04, size=(D, D)).astype(np.float32)
        l0_up = rng.normal(0.0, 0.04, size=(I_dense, D)).astype(np.float32)
        l0_dn = rng.normal(0.0, 0.04, size=(D, I_dense)).astype(np.float32)
        s2 = {
            "layers.0.attention.wqkv.weight": ("BF16", (QKV, D), q.f32_to_bf16(l0_wqkv).tobytes()),
            "layers.0.attention.wo.weight": ("BF16", (D, D), q.f32_to_bf16(l0_wo).tobytes()),
            "layers.0.feed_forward.up.weight": ("BF16", (I_dense, D), q.f32_to_bf16(l0_up).tobytes()),
            "layers.0.feed_forward.down.weight": ("BF16", (D, I_dense), q.f32_to_bf16(l0_dn).tobytes()),
            "layers.0.attention_norm.weight": ("F32", (D,), norm_w.tobytes()),
        }
        q.write_safetensors(in_dir / "model-00002-of-00003.safetensors", s2)

        up_all = np.empty((E, I_moe, D // 2), dtype=np.uint8)
        up_sc_all = np.empty((E, I_moe, D // 32), dtype=np.uint8)
        dn_all = np.empty((E, D, I_moe // 2), dtype=np.uint8)
        dn_sc_all = np.empty((E, D, I_moe // 32), dtype=np.uint8)
        ref_up = []
        ref_dn = []
        for e in range(E):
            uw = rng.normal(0.0, 0.04, size=(I_moe, D)).astype(np.float32)
            dw = rng.normal(0.0, 0.04, size=(D, I_moe)).astype(np.float32)
            up_all[e], up_sc_all[e] = q.quant_mxfp4(uw)
            dn_all[e], dn_sc_all[e] = q.quant_mxfp4(dw)
            ref_up.append(q.dequant_mxfp4(up_all[e], up_sc_all[e]))
            ref_dn.append(q.dequant_mxfp4(dn_all[e], dn_sc_all[e]))

        rb = np.linspace(-1.0, 1.0, E, dtype=np.float32)
        s3 = {
            "layers.1.attention.wqkv.weight": ("BF16", (QKV, D), q.f32_to_bf16(l0_wqkv).tobytes()),
            "layers.1.attention.wo.weight": ("BF16", (D, D), q.f32_to_bf16(l0_wo).tobytes()),
            "layers.1.feed_forward.shared_up_proj": ("BF16", (I_shared, D), q.f32_to_bf16(l0_wo).tobytes()),
            "layers.1.feed_forward.shared_down_proj": ("BF16", (D, I_shared), q.f32_to_bf16(l0_wo).tobytes()),
            "layers.1.feed_forward.gate_kernel": ("BF16", (D, E), q.f32_to_bf16(rng.normal(0.0, 0.04, size=(D, E)).astype(np.float32)).tobytes()),
            "layers.1.feed_forward.router_bias": ("F32", (E,), rb.tobytes()),
            "layers.1.feed_forward.up_proj": ("U8", up_all.shape, up_all.tobytes()),
            "layers.1.feed_forward.up_proj_scale": ("U8", up_sc_all.shape, up_sc_all.tobytes()),
            "layers.1.feed_forward.down_proj": ("U8", dn_all.shape, dn_all.tobytes()),
            "layers.1.feed_forward.down_proj_scale": ("U8", dn_sc_all.shape, dn_sc_all.tobytes()),
            "layers.1.feed_forward.expert_output_norm.scale": ("F32", (E, D), np.ones((E, D), dtype=np.float32).tobytes()),
            "layers.1.feed_forward.shared_expert_output_norm.scale": ("F32", (D,), norm_w.tobytes()),
        }
        q.write_safetensors(in_dir / "model-00003-of-00003.safetensors", s3)

        wm = {}
        for k in s1:
            wm[k] = "model-00001-of-00003.safetensors"
        for k in s2:
            wm[k] = "model-00002-of-00003.safetensors"
        for k in s3:
            wm[k] = "model-00003-of-00003.safetensors"
        (in_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": 0}, "weight_map": wm}), encoding="utf-8"
        )

        stats = q.quantize_ergo_checkpoint(
            in_dir, out_dir, hot_quant="q3_g32", cold_quant="q2_g64", hot_ratio=0.25, dense_dtype="fp8"
        )
        assert stats["total_experts"] == E
        assert stats["hot_experts"] == 2
        assert stats["cold_experts"] == 6

        out_cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
        assert out_cfg["warpgrid_smart_quant"]["hot_expert_quant"] == "q3_g32"
        assert out_cfg["warpgrid_smart_quant"]["cold_expert_quant"] == "q2_g64"
        assert out_cfg["warpgrid_smart_quant"]["dense_quant"] == "fp8"

        os1 = q.read_safetensors(out_dir / "model-00001-of-00003.safetensors")
        assert os1["tok_embeddings.weight"][0] == "BF16"
        assert "output.weight_fp8" in os1 and "output.weight_scale" in os1

        os3 = q.read_safetensors(out_dir / "model-00003-of-00003.safetensors")
        qmap = np.frombuffer(os3["layers.1.feed_forward.expert_quant_map"][2], dtype=np.uint8)
        offsets = np.frombuffer(os3["layers.1.feed_forward.expert_offsets"][2], dtype=np.int64)
        packed = os3["layers.1.feed_forward.experts_packed"][2]
        assert int(np.sum(qmap == q.QUANT_Q3_G32)) == 2
        assert int(np.sum(qmap == q.QUANT_Q2_G64)) == 6

        x = rng.normal(0.0, 1.0, size=(D,)).astype(np.float32)
        for e in range(E):
            blob = packed[offsets[e] : offsets[e + 1]]
            up_q, dn_q = q.unpack_expert_blob(blob, int(qmap[e]), D, I_moe)
            assert cosine_sim(ref_up[e], up_q) > (0.975 if qmap[e] == q.QUANT_Q3_G32 else 0.92)
            assert cosine_sim(ref_dn[e], dn_q) > (0.975 if qmap[e] == q.QUANT_Q3_G32 else 0.92)
            h_ref = np.maximum(ref_up[e] @ x, 0.0) ** 2
            y_ref = ref_dn[e] @ h_ref
            h_q = np.maximum(up_q @ x, 0.0) ** 2
            y_q = dn_q @ h_q
            cos_y = cosine_sim(y_ref, y_q)
            min_cos = 0.90 if qmap[e] == q.QUANT_Q3_G32 else 0.78
            assert cos_y > min_cos, f"expert {e} q={qmap[e]} output cosine={cos_y}"

        print("[PASS] streaming Ergo checkpoint e2e round-trip & ReLU^2 MoE forward parity")


def test_cross_shard_expert_tensors() -> None:
    rng = np.random.default_rng(99)
    D, I_moe, E = 128, 64, 4
    with tempfile.TemporaryDirectory() as td:
        in_dir = Path(td) / "cross_in"
        out_dir = Path(td) / "cross_out"
        in_dir.mkdir()
        (in_dir / "config.json").write_text(json.dumps({"model_type": "ergo", "hidden_size": D, "moe_intermediate_size": I_moe, "num_experts": E}), encoding="utf-8")

        up_all = np.empty((E, I_moe, D // 2), dtype=np.uint8)
        up_sc_all = np.empty((E, I_moe, D // 32), dtype=np.uint8)
        dn_all = np.empty((E, D, I_moe // 2), dtype=np.uint8)
        dn_sc_all = np.empty((E, D, I_moe // 32), dtype=np.uint8)
        for e in range(E):
            up_all[e], up_sc_all[e] = q.quant_mxfp4(rng.normal(0.0, 0.04, size=(I_moe, D)).astype(np.float32))
            dn_all[e], dn_sc_all[e] = q.quant_mxfp4(rng.normal(0.0, 0.04, size=(D, I_moe)).astype(np.float32))

        s1 = {
            "layers.1.feed_forward.up_proj": ("U8", up_all.shape, up_all.tobytes()),
            "layers.1.feed_forward.up_proj_scale": ("U8", up_sc_all.shape, up_sc_all.tobytes()),
        }
        s2 = {
            "layers.1.feed_forward.down_proj": ("U8", dn_all.shape, dn_all.tobytes()),
            "layers.1.feed_forward.down_proj_scale": ("U8", dn_sc_all.shape, dn_sc_all.tobytes()),
            "layers.1.feed_forward.router_bias": ("F32", (E,), np.zeros((E,), dtype=np.float32).tobytes()),
        }
        q.write_safetensors(in_dir / "shard1.safetensors", s1)
        q.write_safetensors(in_dir / "shard2.safetensors", s2)
        wm = {k: "shard1.safetensors" for k in s1}
        wm.update({k: "shard2.safetensors" for k in s2})
        (in_dir / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}), encoding="utf-8")

        stats = q.quantize_ergo_checkpoint(in_dir, out_dir, hot_quant="q3_g32", cold_quant="q2_g64", hot_ratio=0.5)
        assert stats["total_experts"] == E
        out_idx = json.loads((out_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
        assert "layers.1.feed_forward.experts_packed" in out_idx["weight_map"]
        assert "layers.1.feed_forward.down_proj" not in out_idx["weight_map"]
        assert "layers.1.feed_forward.down_proj_scale" not in out_idx["weight_map"]
        print("[PASS] cross-shard expert tensor resolution & deduplication")


if __name__ == "__main__":
    test_quant_primitives_roundtrip_and_cosine()
    test_blob_sizes_match_full_ergo_layout()
    test_streaming_checkpoint_e2e()
    test_cross_shard_expert_tensors()
    print("All Ergo quantizer tests PASSED")
