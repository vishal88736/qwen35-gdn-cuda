"""Build Stage 30 candidates on top of stage29_w5_k512_dn_fp12 (does NOT touch my_submission/).

Production candidate:
- stage30_splitt_bt32: gates exact associative Split-T (BT=32) on num_sms >= 48 and T >= 4096,
  with adaptive P = min(4, max(1, num_sms // (B * H))) (L4 58 SMs: B=1 -> P=3 [48 CTAs, 1 wave!],
  B=2 -> P=1 [1pass_bt32_w8s3, avoids over-split]; L40S 142 SMs: B=1/2 -> P=4, B=4 -> P=2).

Local validation candidates (force the wide-GPU codepaths on 20-SM RTX 4050 to audit KL/miss margins):
- stage30_splitt_p3_test: forces P=3, BT=32 for B=1, T>=512 (exact L4 reduction order)
- stage30_splitt_p4_test: forces P=4, BT=32 for B=1, T>=512 (exact L40S reduction order)
- stage30_fla_bt64_test:  forces FLA 3-pass BT=64, BV_h=32 for B=1, T>=512
"""
import shutil
from pathlib import Path

SRC = Path("experiments/.build/stage29_w5_k512_dn_fp12")

EXTRA_KERNELS = '''

@triton.jit
def _splitt_p1_single_kernel(
    qkv_ptr, M_ptr, gc_ptr, beta_ptr,
    A_seg_ptr, B_seg_ptr,
    T, NT, SEG_CHUNKS, P,
    stride_qkv_b, stride_qkv_t,
    H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr,
):
    pbh = tl.program_id(0)
    col_tile = tl.program_id(1)
    is_a = tl.program_id(2)
    bh = pbh // P
    seg = pbh - bh * P
    if is_a == 1 and seg == 0:
        return
    b = bh // H
    h = bh - b * H
    t_idx = tl.arange(0, BT)
    offs_d = tl.arange(0, D)
    offs_c = col_tile * BV + tl.arange(0, BV)
    c_start = seg * SEG_CHUNKS
    c_end = tl.minimum(c_start + SEG_CHUNKS, NT)
    k_base = b * stride_qkv_b + H * D + h * D
    v_base = b * stride_qkv_b + 2 * H * D + h * D + offs_c[None, :]
    if is_a == 1:
        S = tl.where(offs_d[:, None] == offs_c[None, :], 1.0, 0.0).to(tl.float32)
    else:
        S = tl.zeros([D, BV], dtype=tl.float32)
    for cid_t in range(c_start, c_end):
        cid = bh * NT + cid_t
        offs_t = cid_t * BT + t_idx
        mask_t = offs_t < T
        row_t = offs_t[:, None] * stride_qkv_t
        gc = tl.load(gc_ptr + cid * BT + t_idx)
        beta = tl.load(beta_ptr + cid * BT + t_idx)
        gc_last = tl.load(gc_ptr + cid * BT + (BT - 1))
        M = tl.load(M_ptr + cid * (BT * BT) + t_idx[:, None] * BT + t_idx[None, :])
        e_gc = tl.math.exp2(gc)
        e_kd = tl.math.exp2(gc_last - gc)
        cd = tl.math.exp2(gc_last)
        kf = tl.load(qkv_ptr + k_base + row_t + offs_d[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
        k_bf = (kf * tl.rsqrt(tl.sum(kf * kf, axis=1, keep_dims=True) + 1e-6)).to(tl.bfloat16)
        kb_d = k_bf * (beta * e_gc).to(tl.bfloat16)[:, None]
        w = tl.dot(M, kb_d, out_dtype=tl.float32).to(tl.bfloat16)
        kd_t = tl.trans(k_bf * e_kd.to(tl.bfloat16)[:, None])
        if is_a == 1:
            wa_bf = (-tl.dot(w, S.to(tl.bfloat16), out_dtype=tl.float32)).to(tl.bfloat16)
            S = tl.dot(kd_t, wa_bf, acc=S * cd, out_dtype=tl.float32)
        else:
            v = tl.load(qkv_ptr + v_base + row_t, mask=mask_t[:, None], other=0.0)
            u = tl.dot(M, v * beta.to(tl.bfloat16)[:, None], out_dtype=tl.float32)
            vn_bf = (u - tl.dot(w, S.to(tl.bfloat16), out_dtype=tl.float32)).to(tl.bfloat16)
            S = tl.dot(kd_t, vn_bf, acc=S * cd, out_dtype=tl.float32)
    out_off = pbh * (D * D) + offs_d[:, None] * D + offs_c[None, :]
    if is_a == 1:
        tl.store(A_seg_ptr + out_off, S)
    else:
        tl.store(B_seg_ptr + out_off, S)


@triton.jit
def _gdn_splitt_pass2_gated_q8_kernel(
    qkv_ptr, M_ptr, gc_ptr, beta_ptr,
    packed_ptr, norm_w_ptr, h64_ptr,
    S_seg_ptr, oq_ptr, osc_ptr,
    T, NT, SEG_CHUNKS, P,
    stride_qkv_b, stride_qkv_t,
    stride_pk_b, stride_pk_t,
    stride_oq_b, stride_oq_t,
    stride_os_b, stride_os_t,
    z_off: tl.constexpr, eps,
    H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr,
):
    pbh = tl.program_id(0)
    bh = pbh // P
    seg = pbh - bh * P
    b = bh // H
    h = bh - b * H
    t_idx = tl.arange(0, BT)
    offs_d = tl.arange(0, D)
    offs_v0 = tl.arange(0, BV)
    offs_v1 = BV + tl.arange(0, BV)
    lower = t_idx[:, None] >= t_idx[None, :]
    INV_SQRT_D: tl.constexpr = 0.08838834764831845
    q_base = b * stride_qkv_b + h * D
    k_base = q_base + H * D
    v0_base = q_base + 2 * H * D + offs_v0[None, :]
    v1_base = q_base + 2 * H * D + offs_v1[None, :]
    z0_base = b * stride_pk_b + z_off + h * D + offs_v0[None, :]
    z1_base = b * stride_pk_b + z_off + h * D + offs_v1[None, :]
    oq0_base = b * stride_oq_b + h * D + offs_v0[None, :]
    oq1_base = b * stride_oq_b + h * D + offs_v1[None, :]
    os_base = b * stride_os_b + h
    w0 = tl.load(norm_w_ptr + offs_v0)
    w1 = tl.load(norm_w_ptr + offs_v1)
    h64 = tl.load(h64_ptr + offs_v0[:, None] * BV + offs_v0[None, :])
    if seg == 0:
        S0 = tl.zeros([D, BV], dtype=tl.float32)
        S1 = tl.zeros([D, BV], dtype=tl.float32)
    else:
        sb = S_seg_ptr + pbh * (D * D)
        S0 = tl.load(sb + offs_d[:, None] * D + offs_v0[None, :])
        S1 = tl.load(sb + offs_d[:, None] * D + offs_v1[None, :])
    c_start = seg * SEG_CHUNKS
    c_end = tl.minimum(c_start + SEG_CHUNKS, NT)
    for cid_t in range(c_start, c_end):
        cid = bh * NT + cid_t
        offs_t = cid_t * BT + t_idx
        mask_t = offs_t < T
        row_t = offs_t[:, None] * stride_qkv_t
        row_pk = offs_t[:, None] * stride_pk_t
        gc = tl.load(gc_ptr + cid * BT + t_idx)
        beta = tl.load(beta_ptr + cid * BT + t_idx)
        gc_last = tl.load(gc_ptr + cid * BT + (BT - 1))
        M = tl.load(M_ptr + cid * (BT * BT) + t_idx[:, None] * BT + t_idx[None, :])
        e_gc = tl.math.exp2(gc)
        e_kd = tl.math.exp2(gc_last - gc)
        cd = tl.math.exp2(gc_last)
        beta_bf = beta.to(tl.bfloat16)
        e_gc_bf = e_gc.to(tl.bfloat16)
        kf = tl.load(qkv_ptr + k_base + row_t + offs_d[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
        k_bf = (kf * tl.rsqrt(tl.sum(kf * kf, axis=1, keep_dims=True) + 1e-6)).to(tl.bfloat16)
        kb_d = k_bf * (beta * e_gc).to(tl.bfloat16)[:, None]
        w = tl.dot(M, kb_d, out_dtype=tl.float32).to(tl.bfloat16)
        S0_bf = S0.to(tl.bfloat16)
        v0 = tl.load(qkv_ptr + v0_base + row_t, mask=mask_t[:, None], other=0.0)
        u0 = tl.dot(M, v0 * beta_bf[:, None], out_dtype=tl.float32)
        vn0_bf = (u0 - tl.dot(w, S0_bf, out_dtype=tl.float32)).to(tl.bfloat16)
        S1_bf = S1.to(tl.bfloat16)
        v1 = tl.load(qkv_ptr + v1_base + row_t, mask=mask_t[:, None], other=0.0)
        u1 = tl.dot(M, v1 * beta_bf[:, None], out_dtype=tl.float32)
        vn1_bf = (u1 - tl.dot(w, S1_bf, out_dtype=tl.float32)).to(tl.bfloat16)
        qf = tl.load(qkv_ptr + q_base + row_t + offs_d[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
        q_bf = (qf * (tl.rsqrt(tl.sum(qf * qf, axis=1, keep_dims=True) + 1e-6) * INV_SQRT_D)).to(tl.bfloat16)
        qk = tl.dot(q_bf, tl.trans(k_bf), out_dtype=tl.float32)
        diff = tl.where(lower, gc[:, None] - gc[None, :], -float("inf"))
        attn = tl.where(lower, qk * tl.math.exp2(diff), 0.0).to(tl.bfloat16)
        qd = q_bf * e_gc_bf[:, None]
        kd_t = tl.trans(k_bf * e_kd.to(tl.bfloat16)[:, None])
        S0 = tl.dot(kd_t, vn0_bf, acc=S0 * cd, out_dtype=tl.float32)
        S1 = tl.dot(kd_t, vn1_bf, acc=S1 * cd, out_dtype=tl.float32)
        o0 = tl.dot(qd, S0_bf, out_dtype=tl.float32)
        o0f = tl.dot(attn, vn0_bf, acc=o0, out_dtype=tl.float32).to(tl.bfloat16).to(tl.float32)
        o1 = tl.dot(qd, S1_bf, out_dtype=tl.float32)
        o1f = tl.dot(attn, vn1_bf, acc=o1, out_dtype=tl.float32).to(tl.bfloat16).to(tl.float32)
        ss = tl.sum(o0f * o0f + o1f * o1f, axis=1, keep_dims=True)
        inv_rms = tl.rsqrt(ss * (1.0 / 128.0) + eps)
        z0 = tl.load(packed_ptr + z0_base + row_pk, mask=mask_t[:, None], other=0.0).to(tl.float32)
        y0 = o0f * inv_rms * w0[None, :] * (z0 * tl.sigmoid(z0))
        z1 = tl.load(packed_ptr + z1_base + row_pk, mask=mask_t[:, None], other=0.0).to(tl.float32)
        y1 = o1f * inv_rms * w1[None, :] * (z1 * tl.sigmoid(z1))
        t0 = tl.dot(y0.to(tl.bfloat16), h64, out_dtype=tl.float32)
        t1 = tl.dot(y1.to(tl.bfloat16), h64, out_dtype=tl.float32)
        r0 = t0 + t1
        r1 = t0 - t1
        amax = tl.maximum(tl.max(tl.maximum(tl.abs(r0), tl.abs(r1)), axis=1), 1e-12)
        sc = amax * (INV_SQRT_D / 127.0)
        inv_sc = (127.0 / amax)[:, None]
        q0 = tl.clamp(tl.extra.cuda.libdevice.rint(r0 * inv_sc), -127.0, 127.0).to(tl.int8)
        q1 = tl.clamp(tl.extra.cuda.libdevice.rint(r1 * inv_sc), -127.0, 127.0).to(tl.int8)
        tl.store(oq_ptr + oq0_base + offs_t[:, None] * stride_oq_t, q0, mask=mask_t[:, None])
        tl.store(oq_ptr + oq1_base + offs_t[:, None] * stride_oq_t, q1, mask=mask_t[:, None])
        tl.store(osc_ptr + os_base + offs_t * stride_os_t, sc, mask=mask_t)


@triton.jit
def _fla_wu_kernel(
    qkv_ptr, M_ptr, gc_ptr, beta_ptr, w_ptr, u_ptr, k_norm_ptr,
    T, NT, stride_qkv_b, stride_qkv_t,
    H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr,
):
    cid_t = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh - b * H
    cid = bh * NT + cid_t
    t_idx = tl.arange(0, BT)
    offs_d = tl.arange(0, D)
    offs_t = cid_t * BT + t_idx
    mask_t = offs_t < T
    row_t = offs_t[:, None] * stride_qkv_t
    gc = tl.load(gc_ptr + cid * BT + t_idx)
    beta = tl.load(beta_ptr + cid * BT + t_idx)
    M = tl.load(M_ptr + cid * (BT * BT) + t_idx[:, None] * BT + t_idx[None, :])
    e_gc = tl.math.exp2(gc)
    k_base = b * stride_qkv_b + H * D + h * D
    v_base = b * stride_qkv_b + 2 * H * D + h * D
    kf = tl.load(qkv_ptr + k_base + row_t + offs_d[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
    k_bf = (kf * tl.rsqrt(tl.sum(kf * kf, axis=1, keep_dims=True) + 1e-6)).to(tl.bfloat16)
    v = tl.load(qkv_ptr + v_base + row_t + offs_d[None, :], mask=mask_t[:, None], other=0.0)
    w = tl.dot(M, k_bf * (beta * e_gc).to(tl.bfloat16)[:, None], out_dtype=tl.float32).to(tl.bfloat16)
    u = tl.dot(M, v * beta.to(tl.bfloat16)[:, None], out_dtype=tl.float32).to(tl.bfloat16)
    base = cid * (BT * D) + t_idx[:, None] * D + offs_d[None, :]
    tl.store(k_norm_ptr + base, k_bf)
    tl.store(w_ptr + base, w)
    tl.store(u_ptr + base, u)


@triton.jit
def _fla_h_kernel(
    k_norm_ptr, w_ptr, u_ptr, gc_ptr, h_out_ptr, S_out_ptr, NT,
    D: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr,
):
    bh = tl.program_id(0)
    vt = tl.program_id(1)
    t_idx = tl.arange(0, BT)
    offs_d = tl.arange(0, D)
    offs_v = vt * BV + tl.arange(0, BV)
    S = tl.zeros([D, BV], dtype=tl.float32)
    for cid_t in range(0, NT):
        cid = bh * NT + cid_t
        S_bf = S.to(tl.bfloat16)
        tl.store(h_out_ptr + cid * (D * D) + offs_d[:, None] * D + offs_v[None, :], S_bf)
        gc = tl.load(gc_ptr + cid * BT + t_idx)
        gc_last = tl.load(gc_ptr + cid * BT + (BT - 1))
        e_kd = tl.math.exp2(gc_last - gc)
        cd = tl.math.exp2(gc_last)
        base_k = cid * (BT * D) + t_idx[:, None] * D + offs_d[None, :]
        base_v = cid * (BT * D) + t_idx[:, None] * D + offs_v[None, :]
        k_bf = tl.load(k_norm_ptr + base_k)
        w = tl.load(w_ptr + base_k)
        u = tl.load(u_ptr + base_v).to(tl.float32)
        vn_bf = (u - tl.dot(w, S_bf, out_dtype=tl.float32)).to(tl.bfloat16)
        kd_t = tl.trans(k_bf * e_kd.to(tl.bfloat16)[:, None])
        S = tl.dot(kd_t, vn_bf, acc=S * cd, out_dtype=tl.float32)
    tl.store(S_out_ptr + bh * (D * D) + offs_d[:, None] * D + offs_v[None, :], S.to(S_out_ptr.dtype.element_ty))


@triton.jit
def _fla_o_gated_q8_kernel(
    qkv_ptr, k_norm_ptr, w_ptr, u_ptr, h_ptr, gc_ptr,
    packed_ptr, norm_w_ptr, h64_ptr, oq_ptr, osc_ptr,
    T, NT,
    stride_qkv_b, stride_qkv_t, stride_pk_b, stride_pk_t,
    stride_oq_b, stride_oq_t, stride_os_b, stride_os_t,
    z_off: tl.constexpr, eps,
    H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr,
):
    cid_t = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh - b * H
    cid = bh * NT + cid_t
    t_idx = tl.arange(0, BT)
    offs_d = tl.arange(0, D)
    offs_v0 = tl.arange(0, BV)
    offs_v1 = BV + tl.arange(0, BV)
    offs_t = cid_t * BT + t_idx
    mask_t = offs_t < T
    row_t = offs_t[:, None] * stride_qkv_t
    row_pk = offs_t[:, None] * stride_pk_t
    lower = t_idx[:, None] >= t_idx[None, :]
    INV_SQRT_D: tl.constexpr = 0.08838834764831845
    gc = tl.load(gc_ptr + cid * BT + t_idx)
    e_gc_bf = tl.math.exp2(gc).to(tl.bfloat16)
    q_base = b * stride_qkv_b + h * D
    qf = tl.load(qkv_ptr + q_base + row_t + offs_d[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
    q_bf = (qf * (tl.rsqrt(tl.sum(qf * qf, axis=1, keep_dims=True) + 1e-6) * INV_SQRT_D)).to(tl.bfloat16)
    qd = q_bf * e_gc_bf[:, None]
    base_k = cid * (BT * D) + t_idx[:, None] * D + offs_d[None, :]
    k_bf = tl.load(k_norm_ptr + base_k)
    w = tl.load(w_ptr + base_k)
    qk = tl.dot(q_bf, tl.trans(k_bf), out_dtype=tl.float32)
    diff = tl.where(lower, gc[:, None] - gc[None, :], -float("inf"))
    attn = tl.where(lower, qk * tl.math.exp2(diff), 0.0).to(tl.bfloat16)
    hb = h_ptr + cid * (D * D)
    S0_bf = tl.load(hb + offs_d[:, None] * D + offs_v0[None, :])
    u0 = tl.load(u_ptr + cid * (BT * D) + t_idx[:, None] * D + offs_v0[None, :]).to(tl.float32)
    vn0_bf = (u0 - tl.dot(w, S0_bf, out_dtype=tl.float32)).to(tl.bfloat16)
    o0 = tl.dot(qd, S0_bf, out_dtype=tl.float32)
    o0f = tl.dot(attn, vn0_bf, acc=o0, out_dtype=tl.float32).to(tl.bfloat16).to(tl.float32)
    S1_bf = tl.load(hb + offs_d[:, None] * D + offs_v1[None, :])
    u1 = tl.load(u_ptr + cid * (BT * D) + t_idx[:, None] * D + offs_v1[None, :]).to(tl.float32)
    vn1_bf = (u1 - tl.dot(w, S1_bf, out_dtype=tl.float32)).to(tl.bfloat16)
    o1 = tl.dot(qd, S1_bf, out_dtype=tl.float32)
    o1f = tl.dot(attn, vn1_bf, acc=o1, out_dtype=tl.float32).to(tl.bfloat16).to(tl.float32)
    ss = tl.sum(o0f * o0f + o1f * o1f, axis=1, keep_dims=True)
    inv_rms = tl.rsqrt(ss * (1.0 / 128.0) + eps)
    w0 = tl.load(norm_w_ptr + offs_v0)
    w1 = tl.load(norm_w_ptr + offs_v1)
    z0 = tl.load(packed_ptr + b * stride_pk_b + z_off + h * D + offs_v0[None, :] + row_pk, mask=mask_t[:, None], other=0.0).to(tl.float32)
    y0 = o0f * inv_rms * w0[None, :] * (z0 * tl.sigmoid(z0))
    z1 = tl.load(packed_ptr + b * stride_pk_b + z_off + h * D + offs_v1[None, :] + row_pk, mask=mask_t[:, None], other=0.0).to(tl.float32)
    y1 = o1f * inv_rms * w1[None, :] * (z1 * tl.sigmoid(z1))
    h64 = tl.load(h64_ptr + offs_v0[:, None] * BV + offs_v0[None, :])
    t0 = tl.dot(y0.to(tl.bfloat16), h64, out_dtype=tl.float32)
    t1 = tl.dot(y1.to(tl.bfloat16), h64, out_dtype=tl.float32)
    r0 = t0 + t1
    r1 = t0 - t1
    amax = tl.maximum(tl.max(tl.maximum(tl.abs(r0), tl.abs(r1)), axis=1), 1e-12)
    sc = amax * (INV_SQRT_D / 127.0)
    inv_sc = (127.0 / amax)[:, None]
    q0 = tl.clamp(tl.extra.cuda.libdevice.rint(r0 * inv_sc), -127.0, 127.0).to(tl.int8)
    q1 = tl.clamp(tl.extra.cuda.libdevice.rint(r1 * inv_sc), -127.0, 127.0).to(tl.int8)
    tl.store(oq_ptr + b * stride_oq_b + h * D + offs_v0[None, :] + offs_t[:, None] * stride_oq_t, q0, mask=mask_t[:, None])
    tl.store(oq_ptr + b * stride_oq_b + h * D + offs_v1[None, :] + offs_t[:, None] * stride_oq_t, q1, mask=mask_t[:, None])
    tl.store(osc_ptr + b * stride_os_b + h + offs_t * stride_os_t, sc, mask=mask_t)
'''

OLD_DISPATCH = """    # When B*H <= num_sms (1 CTA/SM regardless), BT=32 w8 s3 (93.3 KB smem, 4 spills)
    # cuts sequential chunk steps in half and beats BT=16 w4 s2 by ~1.20x on B=1,T=4096.
    if B * H <= _get_num_sms(qkv.device):
        BT, kkt_nw, scan_nw, scan_ns = 32, 2, 8, 3
    else:
        BT, kkt_nw, scan_nw, scan_ns = 16, 1, 4, 2
    NT = triton.cdiv(T, BT)
    n_chunks = B * H * NT

    A = torch.empty((n_chunks, BT, BT), device=qkv.device, dtype=torch.bfloat16)
    gc = torch.empty((n_chunks, BT), device=qkv.device, dtype=torch.float32)
    beta = torch.empty((n_chunks, BT), device=qkv.device, dtype=torch.float32)

    _gdn_kkt_kernel[(NT, B * H)](
        qkv, a, b, A_log, dt_bias,
        A, gc, beta,
        T, NT,
        qkv.stride(0), qkv.stride(1),
        a.stride(0), a.stride(1),
        H=H, D=D, BT=BT,
        num_warps=kkt_nw, num_stages=2,
    )

    if BT == 32:
        err = _solve_lib.solve_tril_32_bf16_launch(ptr(A), ctypes.c_int64(n_chunks), stream())
        if err != 0:
            raise RuntimeError(f"solve_tril_32_bf16_launch failed with CUDA error {err}")
    else:
        err = _solve_lib.solve_tril_16_bf16_launch(ptr(A), ctypes.c_int64(n_chunks), stream())
        if err != 0:
            raise RuntimeError(f"solve_tril_16_bf16_launch failed with CUDA error {err}")

    pk_stride_t = gdn_packed.stride(0)
    oq_stride_t = out_q.stride(0)
    os_stride_t = out_sc.stride(0)
    _gdn_scan_gated_q8_bt16_kernel[(B * H,)](
        qkv, A, gc, beta,
        gdn_packed, norm_w, h64_sign_bf,
        out_q, out_sc, S_out,
        T, NT,
        qkv.stride(0), qkv.stride(1),
        T * pk_stride_t, pk_stride_t,
        T * oq_stride_t, oq_stride_t,
        T * os_stride_t, os_stride_t,
        z_off=z_off, eps=eps,
        H=H, D=D, BT=BT, BV=64,
        num_warps=scan_nw, num_stages=scan_ns,
    )"""


def make_dispatch(mode: str) -> str:
    if mode == "prod_splitt":
        cond = """    num_sms = _get_num_sms(qkv.device)
    split_p = min(4, max(1, num_sms // (B * H))) if (num_sms >= 48 and T >= 4096) else 1
    use_fla = False"""
    elif mode == "force_p3":
        cond = """    num_sms = _get_num_sms(qkv.device)
    split_p = 3 if (B * H <= num_sms and T >= 512) else 1
    use_fla = False"""
    elif mode == "force_p4":
        cond = """    num_sms = _get_num_sms(qkv.device)
    split_p = 4 if (B * H <= num_sms and T >= 512) else 1
    use_fla = False"""
    elif mode == "force_fla64":
        cond = """    num_sms = _get_num_sms(qkv.device)
    split_p = 1
    use_fla = (B * H <= num_sms and T >= 512)"""
    else:
        raise ValueError(mode)

    return f"""{cond}
    pk_stride_t = gdn_packed.stride(0)
    oq_stride_t = out_q.stride(0)
    os_stride_t = out_sc.stride(0)

    if use_fla:
        BT = 64
        NT = triton.cdiv(T, BT)
        n_chunks = B * H * NT
        A = torch.empty((n_chunks, BT, BT), device=qkv.device, dtype=torch.bfloat16)
        gc = torch.empty((n_chunks, BT), device=qkv.device, dtype=torch.float32)
        beta = torch.empty((n_chunks, BT), device=qkv.device, dtype=torch.float32)
        _gdn_kkt_kernel[(NT, B * H)](
            qkv, a, b, A_log, dt_bias, A, gc, beta, T, NT,
            qkv.stride(0), qkv.stride(1), a.stride(0), a.stride(1),
            H=H, D=D, BT=BT, num_warps=2, num_stages=2,
        )
        err = _solve_lib.solve_tril_64_bf16_launch(ptr(A), ctypes.c_int64(n_chunks), stream())
        if err != 0:
            raise RuntimeError(f"solve_tril_64_bf16_launch failed with CUDA error {{err}}")
        kn = torch.empty((n_chunks, BT, D), device=qkv.device, dtype=torch.bfloat16)
        wb = torch.empty((n_chunks, BT, D), device=qkv.device, dtype=torch.bfloat16)
        ub = torch.empty((n_chunks, BT, D), device=qkv.device, dtype=torch.bfloat16)
        hb = torch.empty((n_chunks, D, D), device=qkv.device, dtype=torch.bfloat16)
        _fla_wu_kernel[(NT, B * H)](
            qkv, A, gc, beta, wb, ub, kn, T, NT,
            qkv.stride(0), qkv.stride(1), H=H, D=D, BT=BT, num_warps=4, num_stages=2,
        )
        _fla_h_kernel[(B * H, D // 32)](
            kn, wb, ub, gc, hb, S_out, NT, D=D, BT=BT, BV=32, num_warps=4, num_stages=1,
        )
        _fla_o_gated_q8_kernel[(NT, B * H)](
            qkv, kn, wb, ub, hb, gc, gdn_packed, norm_w, h64_sign_bf, out_q, out_sc,
            T, NT, qkv.stride(0), qkv.stride(1), T * pk_stride_t, pk_stride_t,
            T * oq_stride_t, oq_stride_t, T * os_stride_t, os_stride_t,
            z_off=z_off, eps=eps, H=H, D=D, BT=BT, BV=64, num_warps=4, num_stages=1,
        )
        return

    if split_p >= 2:
        BT = 32
        NT = triton.cdiv(T, BT)
        seg_chunks = triton.cdiv(NT, split_p)
        n_chunks = B * H * NT
        A = torch.empty((n_chunks, BT, BT), device=qkv.device, dtype=torch.bfloat16)
        gc = torch.empty((n_chunks, BT), device=qkv.device, dtype=torch.float32)
        beta = torch.empty((n_chunks, BT), device=qkv.device, dtype=torch.float32)
        _gdn_kkt_kernel[(NT, B * H)](
            qkv, a, b, A_log, dt_bias, A, gc, beta, T, NT,
            qkv.stride(0), qkv.stride(1), a.stride(0), a.stride(1),
            H=H, D=D, BT=BT, num_warps=2, num_stages=2,
        )
        err = _solve_lib.solve_tril_32_bf16_launch(ptr(A), ctypes.c_int64(n_chunks), stream())
        if err != 0:
            raise RuntimeError(f"solve_tril_32_bf16_launch failed with CUDA error {{err}}")
        As = torch.empty((B * H, split_p, D, D), device=qkv.device, dtype=torch.float32)
        Bs = torch.empty((B * H, split_p, D, D), device=qkv.device, dtype=torch.float32)
        Ss = torch.zeros((B * H, split_p, D, D), device=qkv.device, dtype=torch.float32)
        _splitt_p1_single_kernel[(B * H * split_p, 4, 2)](
            qkv, A, gc, beta, As, Bs, T, NT, seg_chunks, split_p,
            qkv.stride(0), qkv.stride(1), H=H, D=D, BT=BT, BV=32, num_warps=4, num_stages=2,
        )
        S_cur = Bs[:, 0]
        Ss[:, 1].copy_(S_cur)
        for seg in range(1, split_p - 1):
            S_cur = torch.bmm(As[:, seg], S_cur) + Bs[:, seg]
            Ss[:, seg + 1].copy_(S_cur)
        S_out.view(B * H, D, D).copy_((torch.bmm(As[:, split_p - 1], S_cur) + Bs[:, split_p - 1]).to(S_out.dtype))
        _gdn_splitt_pass2_gated_q8_kernel[(B * H * split_p,)](
            qkv, A, gc, beta, gdn_packed, norm_w, h64_sign_bf, Ss, out_q, out_sc,
            T, NT, seg_chunks, split_p, qkv.stride(0), qkv.stride(1),
            T * pk_stride_t, pk_stride_t, T * oq_stride_t, oq_stride_t,
            T * os_stride_t, os_stride_t, z_off=z_off, eps=eps,
            H=H, D=D, BT=BT, BV=64, num_warps=8, num_stages=2,
        )
        return

    # 1-pass: BT=32 w8 s3 when B*H <= num_sms (1 CTA/SM regardless); BT=16 w4 s2 otherwise.
    if B * H <= num_sms:
        BT, kkt_nw, scan_nw, scan_ns = 32, 2, 8, 3
    else:
        BT, kkt_nw, scan_nw, scan_ns = 16, 1, 4, 2
    NT = triton.cdiv(T, BT)
    n_chunks = B * H * NT
    A = torch.empty((n_chunks, BT, BT), device=qkv.device, dtype=torch.bfloat16)
    gc = torch.empty((n_chunks, BT), device=qkv.device, dtype=torch.float32)
    beta = torch.empty((n_chunks, BT), device=qkv.device, dtype=torch.float32)
    _gdn_kkt_kernel[(NT, B * H)](
        qkv, a, b, A_log, dt_bias, A, gc, beta, T, NT,
        qkv.stride(0), qkv.stride(1), a.stride(0), a.stride(1),
        H=H, D=D, BT=BT, num_warps=kkt_nw, num_stages=2,
    )
    if BT == 32:
        err = _solve_lib.solve_tril_32_bf16_launch(ptr(A), ctypes.c_int64(n_chunks), stream())
        if err != 0:
            raise RuntimeError(f"solve_tril_32_bf16_launch failed with CUDA error {{err}}")
    else:
        err = _solve_lib.solve_tril_16_bf16_launch(ptr(A), ctypes.c_int64(n_chunks), stream())
        if err != 0:
            raise RuntimeError(f"solve_tril_16_bf16_launch failed with CUDA error {{err}}")
    _gdn_scan_gated_q8_bt16_kernel[(B * H,)](
        qkv, A, gc, beta, gdn_packed, norm_w, h64_sign_bf, out_q, out_sc, S_out,
        T, NT, qkv.stride(0), qkv.stride(1),
        T * pk_stride_t, pk_stride_t, T * oq_stride_t, oq_stride_t,
        T * os_stride_t, os_stride_t, z_off=z_off, eps=eps,
        H=H, D=D, BT=BT, BV=64, num_warps=scan_nw, num_stages=scan_ns,
    )"""


def build(name: str, mode: str):
    dst = Path("experiments/.build") / name
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for f in SRC.iterdir():
        if f.is_file() and f.suffix in (".py", ".cu"):
            shutil.copy2(f, dst / f.name)
    gf_path = dst / "gdn_fused_epilogue.py"
    src = gf_path.read_text()
    anchor = "def gdn_prefill_fused_gated_q8("
    assert src.count(anchor) == 1
    src = src.replace(anchor, EXTRA_KERNELS + "\n\n" + anchor, 1)
    assert src.count(OLD_DISPATCH) == 1
    src = src.replace(OLD_DISPATCH, make_dispatch(mode), 1)
    gf_path.write_text(src)
    print(f"Built {dst}", flush=True)


if __name__ == "__main__":
    build("stage30_splitt_bt32", "prod_splitt")
    build("stage30_splitt_p3_test", "force_p3")
    build("stage30_splitt_p4_test", "force_p4")
    build("stage30_fla_bt64_test", "force_fla64")
