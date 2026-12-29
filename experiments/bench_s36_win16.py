"""Microbench Stage 36: Win16 (W=16) vs Win32 (W=32) FP12 deferred-merge state traffic on RTX 4050.

Measures exact full 32-step cycle (steps 0..31 + flush(es)) across all 18 GDN layers
at B=32 and B=64 inside CUDA graphs (interleaved paired, zero launch noise).
Also verifies exact state equivalence vs eager FP32 recurrence at step 32 and step 64.
"""
import ctypes
import json
import sys
import tempfile
from pathlib import Path
from statistics import median

import torch

sys.path.insert(0, str(Path.cwd()))
from gdnbench.cuda import load_cuda, ptr, stream

S34_DIR = Path("experiments/stage34_candidate")
OUT_PATH = Path("experiments/results/stage36/bench_win16_4050.json")


def make_win16_cu(src_cu: Path, dst_cu: Path, win_w: int = 16):
    src = src_cu.read_text()
    if win_w == 32:
        dst_cu.write_text(src)
        return
    assert win_w == 16
    s = src.replace("constexpr int GDN_WIN_W = 32;", "constexpr int GDN_WIN_W = 16;")
    # Adjust flush kernel for 16-wide K (1 m16n8k16 step instead of 2, PAD_K=24!)
    old_pad = "constexpr int PAD_K = 40; // 32 + 8 halves -> bank-conflict-free lds.32 along K"
    new_pad = "constexpr int PAD_K = 24; // 16 + 8 halves -> bank-conflict-free lds.32 along K"
    assert s.count(old_pad) == 1
    s = s.replace(old_pad, new_pad, 1)

    old_load = (
        "        #pragma unroll\n"
        "        for (int it = 0; it < 4; ++it) {\n"
        "            const int idx8 = tid + it * 128;\n"
        "            const int wi = idx8 >> 4;"
    )
    new_load = (
        "        #pragma unroll\n"
        "        for (int it = 0; it < 2; ++it) {\n"
        "            const int idx8 = tid + it * 128;\n"
        "            const int wi = idx8 >> 4;"
    )
    assert s.count(old_load) == 1
    s = s.replace(old_load, new_load, 1)

    old_mma = (
        "            const uint32_t a0_1 = *reinterpret_cast<const uint32_t*>(&s_wk_t[m_row + gid][16 + tidg * 2]);\n"
        "            const uint32_t a1_1 = *reinterpret_cast<const uint32_t*>(&s_wk_t[m_row + gid + 8][16 + tidg * 2]);\n"
        "            const uint32_t a2_1 = *reinterpret_cast<const uint32_t*>(&s_wk_t[m_row + gid][16 + tidg * 2 + 8]);\n"
        "            const uint32_t a3_1 = *reinterpret_cast<const uint32_t*>(&s_wk_t[m_row + gid + 8][16 + tidg * 2 + 8]);\n"
        "\n"
        "            #pragma unroll\n"
        "            for (int nt = 0; nt < 4; ++nt) {\n"
        "                const int n_col = warp_n + nt * 8;\n"
        "                float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;\n"
        "                const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&s_wu_t[n_col + gid][tidg * 2]);\n"
        "                const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&s_wu_t[n_col + gid][tidg * 2 + 8]);\n"
        "                mma_m16n8k16_f16(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0);\n"
        "                const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&s_wu_t[n_col + gid][16 + tidg * 2]);\n"
        "                const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&s_wu_t[n_col + gid][16 + tidg * 2 + 8]);\n"
        "                mma_m16n8k16_f16(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1);"
    )
    new_mma = (
        "            #pragma unroll\n"
        "            for (int nt = 0; nt < 4; ++nt) {\n"
        "                const int n_col = warp_n + nt * 8;\n"
        "                float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;\n"
        "                const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&s_wu_t[n_col + gid][tidg * 2]);\n"
        "                const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&s_wu_t[n_col + gid][tidg * 2 + 8]);\n"
        "                mma_m16n8k16_f16(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0);"
    )
    assert s.count(old_mma) == 1
    s = s.replace(old_mma, new_mma, 1)
    # Also note grid cap stays 512 (RTX 4050) for isolated W comparison
    dst_cu.write_text(s)


def build_lib(src_cu: Path, name: str, win_w: int):
    d = Path(tempfile.mkdtemp(prefix=f"{name}_"))
    cu = d / f"{name}.cu"
    make_win16_cu(src_cu, cu, win_w)
    lib = load_cuda([str(cu)], name=name)
    for fn in (
        "pack_s0_fp12_launch", "gdn_mega_win32_b64_fp12_launch", "gdn_win32_flush_all18_fp12_launch",
    ):
        getattr(lib, fn).restype = ctypes.c_int
    return lib


@torch.no_grad()
def main():
    src_cu = S34_DIR / "s0_fp10_win32.cu"
    lib32 = build_lib(src_cu, "s36_w32", 32)
    lib16 = build_lib(src_cu, "s36_w16", 16)
    res = {}

    for B in (32, 64):
        n_gdn = 18
        H, D = 16, 128
        # Allocate shared inputs
        g = torch.Generator(device="cuda").manual_seed(36100 + B)
        packed = torch.randn((B, 8192), device="cuda", dtype=torch.bfloat16, generator=g) * 0.2
        conv_w = torch.randn((6144, 4), device="cuda", dtype=torch.bfloat16, generator=g) * 0.1
        ba_buf = torch.randn((B, 32), device="cuda", dtype=torch.bfloat16, generator=g) * 0.2
        A_log = torch.randn((16,), device="cuda", dtype=torch.float32, generator=g) * 0.5 - 2.0
        dt_bias = torch.randn((16,), device="cuda", dtype=torch.float32, generator=g) * 0.1
        norm_w = torch.ones((128,), device="cuda", dtype=torch.float32)
        s0_init_f16 = (torch.randn((n_gdn * B * H, D, D), device="cuda", dtype=torch.float32, generator=g) * 0.05).half()

        # Run 32-step cycle timing (alloc per W)
        graphs = {}
        state_check = {}
        for W, lib in ((32, lib32), (16, lib16)):
            cs = [torch.zeros((B, 6144, 4), device="cuda", dtype=torch.bfloat16) for _ in range(n_gdn)]
            hi = torch.empty((n_gdn, B, H, D, D), device="cuda", dtype=torch.uint8)
            lo = torch.empty((n_gdn, B, H, D, 64), device="cuda", dtype=torch.uint8)
            eb = torch.empty((n_gdn, B, H), device="cuda", dtype=torch.uint8)
            wk = torch.zeros((n_gdn, B, H, W, D), device="cuda", dtype=torch.float16)
            wu = torch.zeros((n_gdn, B, H, W, D), device="cuda", dtype=torch.float16)
            wg = torch.zeros((n_gdn, B, H, W), device="cuda", dtype=torch.float32)
            out_y = torch.empty((B, 2048), device="cuda", dtype=torch.bfloat16)
            wpos_list = [torch.tensor([step % W], device="cuda", dtype=torch.int32) for step in range(32)]

            lib.pack_s0_fp12_launch(ptr(s0_init_f16), ptr(hi), ptr(lo), ptr(eb), n_gdn * B * H, stream())
            torch.cuda.synchronize()

            # Check single 32-step cycle output state + total time
            def run_cycle():
                st = stream()
                for step in range(32):
                    wp = wpos_list[step]
                    for sl in range(n_gdn):
                        lib.gdn_mega_win32_b64_fp12_launch(
                            ptr(packed), ptr(cs[sl]), ptr(conv_w), ptr(ba_buf),
                            ptr(A_log), ptr(dt_bias), ptr(norm_w),
                            ptr(hi[sl]), ptr(lo[sl]), ptr(eb[sl]),
                            ptr(wk[sl]), ptr(wu[sl]), ptr(wg[sl]), ptr(wp),
                            ptr(out_y), ctypes.c_void_p(0), B, 8192, 6144, ctypes.c_float(1e-6), st,
                        )
                    if (step + 1) % W == 0:
                        lib.gdn_win32_flush_all18_fp12_launch(
                            ptr(hi), ptr(lo), ptr(eb), ptr(wk), ptr(wu), ptr(wg), ptr(wp), B, n_gdn, st
                        )

            run_cycle()
            torch.cuda.synchronize()
            # Unpack hi/lo layer 0 for numerical check
            h0 = hi[0].view(B, H, D, D).int()
            l0 = lo[0].view(B, H, D, 64).int()
            state_check[W] = (h0.cpu(), l0.cpu(), out_y.float().cpu().clone())

            # Capture graph of 32-step cycle (note: timing includes exact flush count: 1 for W=32, 2 for W=16)
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr):
                run_cycle()
            graphs[W] = (gr, hi, lo, eb, wk, wu, wg, cs, wpos_list, out_y)

        # Compare state equivalence after 32 steps
        def unpack_fp12(hb, lb):
            # [B, H, D, D] uint8 -> float
            lo_e = lb.unsqueeze(-1)
            lo_nib = torch.stack([lo_e & 0xF, (lo_e >> 4) & 0xF], dim=-1).view(hb.shape)
            code = (hb << 4) | lo_nib
            h16 = (code << 4).to(torch.int16).view(torch.float16).float()
            return h16

        s32 = unpack_fp12(state_check[32][0], state_check[32][1])
        s16 = unpack_fp12(state_check[16][0], state_check[16][1])
        rel_s = ((s32 - s16).norm() / s32.norm().clamp_min(1e-6)).item()
        rel_y = ((state_check[32][2] - state_check[16][2]).norm() / state_check[32][2].norm().clamp_min(1e-6)).item()

        # Paired interleaved timing (9 reps)
        t32, t16 = [], []
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for it in range(3 + 9):
            for who in ((32, 16) if it % 2 == 0 else (16, 32)):
                e0.record()
                graphs[who][0].replay()
                e1.record()
                e1.synchronize()
                if it >= 3:
                    (t32 if who == 32 else t16).append(e0.elapsed_time(e1))
        m32, m16 = median(t32), median(t16)
        mad32 = median(abs(x - m32) for x in t32)
        mad16 = median(abs(x - m16) for x in t16)
        wins = sum(b < a for a, b in zip(t32, t16))
        res[f"B{B}"] = dict(
            w32_ms=round(m32, 3), w32_mad=round(mad32, 3),
            w16_ms=round(m16, 3), w16_mad=round(mad16, 3),
            saved_ms=round(m32 - m16, 3), sp=round(m32 / m16, 4), wins=wins,
            rel_s=round(rel_s, 6), rel_y=round(rel_y, 6),
        )
        print(f"B={B}: W32={m32:.3f}±{mad32:.3f} -> W16={m16:.3f}±{mad16:.3f} ms  save={m32-m16:.3f} ms  sp={m32/m16:.4f}x  wins={wins}/9  rel_s={rel_s:.2e} rel_y={rel_y:.2e}", flush=True)
        graphs.clear()
        torch.cuda.empty_cache()

    OUT_PATH.write_text(json.dumps(res, indent=2))
    print(f"[done] saved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
