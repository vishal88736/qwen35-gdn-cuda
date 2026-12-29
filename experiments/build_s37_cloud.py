"""Build Stage 37 2x2 ablation variants from experiments/.build/s35_cloud/s35_gemm128.

Exclusive output directory: experiments/.build/s37_cloud/
Never modifies experiments/.build/s35_cloud/s35_gemm128 or any existing files.

Variants (2x2 factorial):
  - s37_base    : exact copy of s35_gemm128 (17 .cu/.py files)
  - s37_decode  : conditional rescale in splitkv stage1 (FlashAttention-4, arXiv:2603.05451)
                  + adaptive graph-safe _choose_num_splits(B, num_sms, max_len) cap 96 for B<=2 long context
  - s37_prefill : SageAttention2 prefill folds 2 adjacent Q heads sharing KV into BM=128 (2x64 time rows)
  - s37_comb    : both decode and prefill patches combined
"""
import difflib
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # ada-lab
SRC_DIR = ROOT / "experiments" / ".build" / "s35_cloud" / "s35_gemm128"
OUT_ROOT = ROOT / "experiments" / ".build" / "s37_cloud"

SPECS = {
    "s37_base": {"decode": False, "prefill": False},
    "s37_decode": {"decode": True, "prefill": False},
    "s37_prefill": {"decode": False, "prefill": True},
    "s37_comb": {"decode": True, "prefill": True},
}

OLD_SPLITKV_FULL = (
    "        const float m_new = fmaxf(m, m_blk);\n"
    "        const float alpha = (t == t_start) ? 0.0f : exp2f(m - m_new);\n"
    "        float pv[TILE];\n"
    "        float l_add = 0.0f;\n"
    "        #pragma unroll\n"
    "        for (int u = 0; u < TILE; ++u) {\n"
    "            const float p = exp2f(sc[u] - m_new);\n"
    "            l_add += p;\n"
    "            pv[u] = p * s_vs[u][grp];\n"
    "        }\n"
    "        l = fmaf(l, alpha, l_add);\n"
    "        m = m_new;\n"
    "\n"
    "        #pragma unroll\n"
    "        for (int i = 0; i < 8; ++i) acc[i] *= alpha;\n"
)

NEW_SPLITKV_FULL = (
    "        // Conditional rescale (FlashAttention-4, arXiv:2603.05451):\n"
    "        // sc[u], m, m_new, t, t_start are warp-uniform; skip exp2f and acc rescale when m_new == m (non-first).\n"
    "        const float m_new = fmaxf(m, m_blk);\n"
    "        float pv[TILE];\n"
    "        float l_add = 0.0f;\n"
    "        #pragma unroll\n"
    "        for (int u = 0; u < TILE; ++u) {\n"
    "            const float p = exp2f(sc[u] - m_new);\n"
    "            l_add += p;\n"
    "            pv[u] = p * s_vs[u][grp];\n"
    "        }\n"
    "        if (t != t_start && m_new == m) {\n"
    "            l += l_add;\n"
    "        } else {\n"
    "            const float alpha = (t == t_start) ? 0.0f : exp2f(m - m_new);\n"
    "            l = fmaf(l, alpha, l_add);\n"
    "            m = m_new;\n"
    "            #pragma unroll\n"
    "            for (int i = 0; i < 8; ++i) acc[i] *= alpha;\n"
    "        }\n"
)

OLD_SPLITKV_TAIL = (
    "        const float m_new = fmaxf(m, score);\n"
    "        const float alpha = (t == t_start) ? 0.0f : exp2f(m - m_new);\n"
    "        const float p = exp2f(score - m_new);\n"
    "        l = fmaf(l, alpha, p);\n"
    "        m = m_new;\n"
    "\n"
    "        #pragma unroll\n"
    "        for (int i = 0; i < 8; ++i) acc[i] *= alpha;\n"
)

NEW_SPLITKV_TAIL = (
    "        // Conditional rescale (FlashAttention-4, arXiv:2603.05451); warp-uniform check.\n"
    "        const float m_new = fmaxf(m, score);\n"
    "        const float p = exp2f(score - m_new);\n"
    "        if (t != t_start && m_new == m) {\n"
    "            l += p;\n"
    "        } else {\n"
    "            const float alpha = (t == t_start) ? 0.0f : exp2f(m - m_new);\n"
    "            l = fmaf(l, alpha, p);\n"
    "            m = m_new;\n"
    "            #pragma unroll\n"
    "            for (int i = 0; i < 8; ++i) acc[i] *= alpha;\n"
    "        }\n"
)

OLD_CHOOSE_SPLITS = (
    "def _choose_num_splits(B: int, num_sms: int) -> int:\n"
    "    # Target ~24x SM blocks (capped at 32, and at 8 for B>=32 to keep partial_o <= 4 MB).\n"
    "    kv_blocks = B * 2\n"
    "    cap = 8 if B >= 32 else 32\n"
    "    return max(1, min(cap, (num_sms * 24 + kv_blocks - 1) // kv_blocks))\n"
)

NEW_CHOOSE_SPLITS = (
    "def _choose_num_splits(B: int, num_sms: int, max_len: int = 0) -> int:\n"
    "    # Target ~24x SM blocks (graph-safe static max_len: cap up to 96 for B<=2 long context,\n"
    "    # 32 for short context / 2<B<32, and 8 for B>=32 to keep partial_o <= 4 MB).\n"
    "    kv_blocks = B * 2\n"
    "    if B >= 32:\n"
    "        cap = 8\n"
    "    elif B <= 2 and max_len >= 4096:\n"
    "        cap = min(96, max(32, max_len // 64))\n"
    "    else:\n"
    "        cap = 32\n"
    "    return max(1, min(cap, (num_sms * 24 + kv_blocks - 1) // kv_blocks))\n"
)

OLD_CHOOSE_CALL = "        ns = _choose_num_splits(B, self.num_sms)\n"
NEW_CHOOSE_CALL = "        ns = _choose_num_splits(B, self.num_sms, max_len)\n"

SAGE_FOLD2_KERNEL = '''

@triton.jit
def _sage2_attn_prefill_gqa_fold2_kernel(
    Q_i8, Q_sc,
    K_i8, K_sc,
    V_fp8_t, V_sc,
    Out,
    T, num_m_blocks,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    GROUP: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    EVEN_T: tl.constexpr,
    V_IS_AMAX: tl.constexpr = False,
):
    """Fold 2 adjacent Q heads sharing a KV head into BM=128 (two groups of 64 time rows)."""
    pid_m = (num_m_blocks - 1) - tl.program_id(0)
    pid_pair = tl.program_id(1).to(tl.int64)
    b = pid_pair // (H_Q // 2)
    qh_pair = pid_pair - b * (H_Q // 2)
    qh0 = qh_pair * 2
    pid_bkv = b * H_KV + (qh0 // GROUP)

    start_m = pid_m * 64
    offs_m = start_m + tl.arange(0, BM) % 64
    q_row = (tl.arange(0, BM) // 64) * T + offs_m
    offs_n0 = tl.arange(0, BN)
    offs_d0 = tl.arange(0, 128)
    offs_d1 = 128 + offs_d0

    q_base = (b * H_Q + qh0) * T * 256
    kv_base = pid_bkv * T * 256
    qs_base = (b * H_Q + qh0) * T
    ks_base = pid_bkv * T

    mm = offs_m < T
    if EVEN_T:
        q0 = tl.load(Q_i8 + q_base + q_row[:, None].to(tl.int64) * 256 + offs_d0[None, :])
        q1 = tl.load(Q_i8 + q_base + q_row[:, None].to(tl.int64) * 256 + offs_d1[None, :])
        q_sc = tl.load(Q_sc + qs_base + q_row)
    else:
        q0 = tl.load(Q_i8 + q_base + q_row[:, None].to(tl.int64) * 256 + offs_d0[None, :], mask=mm[:, None], other=0)
        q1 = tl.load(Q_i8 + q_base + q_row[:, None].to(tl.int64) * 256 + offs_d1[None, :], mask=mm[:, None], other=0)
        q_sc = tl.load(Q_sc + qs_base + q_row, mask=mm, other=0.0)

    m_i = tl.full([BM], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BM], dtype=tl.float32)
    acc0 = tl.zeros([BM, 128], dtype=tl.float32)
    acc1 = tl.zeros([BM, 128], dtype=tl.float32)

    hi_diag = tl.minimum(start_m + 64, T)

    # Full unmasked causal KV blocks.
    for start_n in range(0, start_m, BN):
        offs_n = start_n + offs_n0
        off_n64 = offs_n[:, None].to(tl.int64) * 256
        k0 = tl.load(K_i8 + kv_base + off_n64 + offs_d0[None, :])
        qk = tl.dot(q0, tl.trans(k0), out_dtype=tl.int32)
        k1 = tl.load(K_i8 + kv_base + off_n64 + offs_d1[None, :])
        qk = tl.dot(q1, tl.trans(k1), acc=qk, out_dtype=tl.int32)

        k_sc = tl.load(K_sc + ks_base + offs_n)
        s = qk.to(tl.float32) * (q_sc[:, None] * k_sc[None, :])

        m_ij = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.math.exp2(m_i - m_ij)
        p = tl.math.exp2(s - m_ij[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc0 *= alpha[:, None]
        acc1 *= alpha[:, None]
        p_fp8 = (p * 448.0).to(tl.float8e4nv)

        vt0 = tl.load(V_fp8_t + kv_base + offs_d0[:, None].to(tl.int64) * T + offs_n[None, :])
        acc0 = tl.dot(p_fp8, tl.trans(vt0), acc=acc0, out_dtype=tl.float32)
        vt1 = tl.load(V_fp8_t + kv_base + offs_d1[:, None].to(tl.int64) * T + offs_n[None, :])
        acc1 = tl.dot(p_fp8, tl.trans(vt1), acc=acc1, out_dtype=tl.float32)
        m_i = m_ij

    # Diagonal causal KV blocks (exact mask on true time offs_m).
    for start_n in range(start_m, hi_diag, BN):
        offs_n = start_n + offs_n0
        off_n64 = offs_n[:, None].to(tl.int64) * 256
        if EVEN_T:
            k0 = tl.load(K_i8 + kv_base + off_n64 + offs_d0[None, :])
            qk = tl.dot(q0, tl.trans(k0), out_dtype=tl.int32)
            k1 = tl.load(K_i8 + kv_base + off_n64 + offs_d1[None, :])
            qk = tl.dot(q1, tl.trans(k1), acc=qk, out_dtype=tl.int32)
            k_sc = tl.load(K_sc + ks_base + offs_n)
            s = qk.to(tl.float32) * (q_sc[:, None] * k_sc[None, :])
            s = tl.where(offs_m[:, None] >= offs_n[None, :], s, -float("inf"))
        else:
            mn = offs_n < T
            k0 = tl.load(K_i8 + kv_base + off_n64 + offs_d0[None, :], mask=mn[:, None], other=0)
            qk = tl.dot(q0, tl.trans(k0), out_dtype=tl.int32)
            k1 = tl.load(K_i8 + kv_base + off_n64 + offs_d1[None, :], mask=mn[:, None], other=0)
            qk = tl.dot(q1, tl.trans(k1), acc=qk, out_dtype=tl.int32)
            k_sc = tl.load(K_sc + ks_base + offs_n, mask=mn, other=0.0)
            s = qk.to(tl.float32) * (q_sc[:, None] * k_sc[None, :])
            s = tl.where((offs_m[:, None] >= offs_n[None, :]) & mn[None, :], s, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.math.exp2(m_i - m_ij)
        p = tl.math.exp2(s - m_ij[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc0 *= alpha[:, None]
        acc1 *= alpha[:, None]
        p_fp8 = (p * 448.0).to(tl.float8e4nv)

        if EVEN_T:
            vt0 = tl.load(V_fp8_t + kv_base + offs_d0[:, None].to(tl.int64) * T + offs_n[None, :])
            vt1 = tl.load(V_fp8_t + kv_base + offs_d1[:, None].to(tl.int64) * T + offs_n[None, :])
        else:
            mn = offs_n < T
            vt0 = tl.load(V_fp8_t + kv_base + offs_d0[:, None].to(tl.int64) * T + offs_n[None, :], mask=mn[None, :], other=0.0)
            vt1 = tl.load(V_fp8_t + kv_base + offs_d1[:, None].to(tl.int64) * T + offs_n[None, :], mask=mn[None, :], other=0.0)
        acc0 = tl.dot(p_fp8, tl.trans(vt0), acc=acc0, out_dtype=tl.float32)
        acc1 = tl.dot(p_fp8, tl.trans(vt1), acc=acc1, out_dtype=tl.float32)
        m_i = m_ij

    vs0 = tl.load(V_sc + pid_bkv * 256 + offs_d0)
    vs1 = tl.load(V_sc + pid_bkv * 256 + offs_d1)
    if V_IS_AMAX:
        vs0 = tl.maximum(vs0, 1e-12)
        vs1 = tl.maximum(vs1, 1e-12)
        inv_l = tl.where(l_i > 0.0, (1.0 / (448.0 * 448.0)) / l_i, 0.0)
    else:
        inv_l = tl.where(l_i > 0.0, (1.0 / 448.0) / l_i, 0.0)
    acc0 = (acc0 * (inv_l[:, None] * vs0[None, :])).to(tl.bfloat16)
    acc1 = (acc1 * (inv_l[:, None] * vs1[None, :])).to(tl.bfloat16)
    if EVEN_T:
        tl.store(Out + q_base + q_row[:, None].to(tl.int64) * 256 + offs_d0[None, :], acc0)
        tl.store(Out + q_base + q_row[:, None].to(tl.int64) * 256 + offs_d1[None, :], acc1)
    else:
        tl.store(Out + q_base + q_row[:, None].to(tl.int64) * 256 + offs_d0[None, :], acc0, mask=mm[:, None])
        tl.store(Out + q_base + q_row[:, None].to(tl.int64) * 256 + offs_d1[None, :], acc1, mask=mm[:, None])
'''

OLD_SAGE_DISPATCH = (
    "    bm, bn = 128, 64\n"
    "    num_m = triton.cdiv(T, bm)\n"
    "    _sage2_attn_prefill_gqa_kernel[(num_m, B * H_Q)](\n"
    "        q_i8, q_sc, k_i8, k_sc, v_fp8_t, v_sc, out,\n"
    "        T, num_m,\n"
    "        H_Q=H_Q, H_KV=H_KV, GROUP=H_Q // H_KV,\n"
    "        BM=bm, BN=bn, EVEN_T=(T % bm == 0 and T % bn == 0),\n"
    "        V_IS_AMAX=v_is_amax,\n"
    "        num_warps=8, num_stages=2,\n"
    "    )\n"
)

NEW_SAGE_DISPATCH = (
    "    bm, bn = 128, 64\n"
    "    group = H_Q // H_KV\n"
    "    use_fold2 = (\n"
    "        (H_Q % 2 == 0) and (group % 2 == 0)\n"
    "        and q_i8.is_contiguous() and q_sc.is_contiguous() and out.is_contiguous()\n"
    "        and k_i8.is_contiguous() and k_sc.is_contiguous() and v_fp8_t.is_contiguous()\n"
    "    )\n"
    "    if use_fold2:\n"
    "        num_m = triton.cdiv(T, 64)\n"
    "        _sage2_attn_prefill_gqa_fold2_kernel[(num_m, B * (H_Q // 2))](\n"
    "            q_i8, q_sc, k_i8, k_sc, v_fp8_t, v_sc, out,\n"
    "            T, num_m,\n"
    "            H_Q=H_Q, H_KV=H_KV, GROUP=group,\n"
    "            BM=bm, BN=bn, EVEN_T=(T % 64 == 0),\n"
    "            V_IS_AMAX=v_is_amax,\n"
    "            num_warps=8, num_stages=2,\n"
    "        )\n"
    "    else:\n"
    "        num_m = triton.cdiv(T, bm)\n"
    "        _sage2_attn_prefill_gqa_kernel[(num_m, B * H_Q)](\n"
    "            q_i8, q_sc, k_i8, k_sc, v_fp8_t, v_sc, out,\n"
    "            T, num_m,\n"
    "            H_Q=H_Q, H_KV=H_KV, GROUP=group,\n"
    "            BM=bm, BN=bn, EVEN_T=(T % bm == 0 and T % bn == 0),\n"
    "            V_IS_AMAX=v_is_amax,\n"
    "            num_warps=8, num_stages=2,\n"
    "        )\n"
)

SAGE_FN_ANCHOR = "\n\ndef sage_attn_prefill_gqa(\n"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def replace_once(text: str, old: str, new: str, label: str) -> str:
    cnt = text.count(old)
    assert cnt == 1, f"{label}: expected 1 match, got {cnt}"
    return text.replace(old, new, 1)


def collect_sources(src_dir: Path) -> list[Path]:
    files = sorted(p for p in src_dir.iterdir() if p.is_file() and p.suffix in (".py", ".cu"))
    assert len(files) == 17, f"Expected 17 .py/.cu files in {src_dir}, got {len(files)}"
    return files


def build_variant(name: str, spec: dict, src_files: list[Path]) -> dict:
    dst = OUT_ROOT / name
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for f in src_files:
        shutil.copyfile(f, dst / f.name)

    if spec["decode"]:
        bk_cu = dst / "backbone_kernels.cu"
        ct = bk_cu.read_text(encoding="utf-8")
        ct = replace_once(ct, OLD_SPLITKV_FULL, NEW_SPLITKV_FULL, f"{name}:splitkv_full")
        ct = replace_once(ct, OLD_SPLITKV_TAIL, NEW_SPLITKV_TAIL, f"{name}:splitkv_tail")
        bk_cu.write_text(ct, encoding="utf-8")

        bk_py = dst / "backbone.py"
        bt = bk_py.read_text(encoding="utf-8")
        bt = replace_once(bt, OLD_CHOOSE_SPLITS, NEW_CHOOSE_SPLITS, f"{name}:choose_num_splits")
        bt = replace_once(bt, OLD_CHOOSE_CALL, NEW_CHOOSE_CALL, f"{name}:choose_num_splits_call")
        bk_py.write_text(bt, encoding="utf-8")

    if spec["prefill"]:
        sp = dst / "sage_attn.py"
        st = sp.read_text(encoding="utf-8")
        st = replace_once(st, SAGE_FN_ANCHOR, SAGE_FOLD2_KERNEL + SAGE_FN_ANCHOR, f"{name}:sage_fold2_kernel")
        st = replace_once(st, OLD_SAGE_DISPATCH, NEW_SAGE_DISPATCH, f"{name}:sage_dispatch")
        sp.write_text(st, encoding="utf-8")

    hashes = {f.name: sha256_bytes((dst / f.name).read_bytes()) for f in src_files}
    return {"spec": spec, "files": hashes}


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    src_files = collect_sources(SRC_DIR)
    base_hashes = {f.name: sha256_bytes(f.read_bytes()) for f in src_files}
    manifest = {"source_dir": str(SRC_DIR), "variants": {}}

    for name, spec in SPECS.items():
        manifest["variants"][name] = build_variant(name, spec, src_files)

    assert manifest["variants"]["s37_base"]["files"] == base_hashes
    expected_changed = {
        "s37_base": set(),
        "s37_decode": {"backbone_kernels.cu", "backbone.py"},
        "s37_prefill": {"sage_attn.py"},
        "s37_comb": {"backbone_kernels.cu", "backbone.py", "sage_attn.py"},
    }
    for name, exp in expected_changed.items():
        got = {fn for fn, h in manifest["variants"][name]["files"].items() if h != base_hashes[fn]}
        assert got == exp, f"{name}: changed files {got} != expected {exp}"
        print(f"[build] {name:12s} spec={SPECS[name]} files=17 changed={sorted(got)}")

    base_dir = OUT_ROOT / "s37_base"
    for name in ("s37_decode", "s37_prefill"):
        for fn in sorted(expected_changed[name]):
            diff = list(difflib.unified_diff(
                (base_dir / fn).read_text(encoding="utf-8").splitlines(True),
                (OUT_ROOT / name / fn).read_text(encoding="utf-8").splitlines(True),
                fromfile=f"s37_base/{fn}",
                tofile=f"{name}/{fn}",
                n=2,
            ))
            print(f"\n--- diff {name}/{fn} ---")
            print("".join(diff), end="")

    mp = OUT_ROOT / "manifest.json"
    mp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[build] wrote {mp}")


if __name__ == "__main__":
    main()
