"""Independent DeltaLog-style deferred state merge scheduling test (Stage 35).

Inspired by Lin, Sun, and Sun (2026), "DeltaLog: Deferred Materialization of
Recurrent States for Linear Attention Decoding", arXiv:2608.15533.
Stage 34 already uses Win32 deferred materialization (s0_fp10_win32.cu) with
FP12 checkpoints and all-18-layer batched flush using grid cap 512 (Stage 33
used 256). This script independently:
1. Generates isolated grid-256 and grid-512 copies of s0_fp10_win32.cu, builds
   both .so libraries, inspects source diff, compiled binary SHA-256, PTX/SASS
   info (register/smem/occupancy), and host launcher disassembly to prove the
   generated launch code genuinely differs (0x100 vs 0x200).
2. Verifies exact FP12 state equivalence between grid-256 and grid-512 AND
   accuracy vs eager FP32 GDN recurrence BEYOND 32 steps (70 steps = 2 full
   Win32 flushes + partial 3rd window) at B=32 (and 40 steps at B=64 if VRAM OK).
3. Runs paired interleaved L2-flushed timings of FP12 all-18 flush at B=32 and
   B=64 comparing grid cap 256 vs 512 (plus informational 60 and 120 caps for
   the 20-SM RTX 4050).
"""
import ctypes
import difflib
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path.cwd()))
from gdnbench.cuda import load_cuda, ptr, stream

SRC_ORIG = Path("experiments/stage34_candidate/s0_fp10_win32.cu")
BUILD_DIR = Path("experiments/.build/s35/deltalog_micro")
OUT_PATH = Path("experiments/results/stage35/deltalog_micro_4050.json")
BUILD_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def mad(xs):
    m = median(xs)
    return median(abs(x - m) for x in xs)


def make_variant_cu(grid_cap: int) -> Path:
    txt = SRC_ORIG.read_text()
    old = "const int grid = (total_bh < 512) ? total_bh : 512;"
    assert txt.count(old) == 2, f"Expected 2 occurrences of grid cap 512, got {txt.count(old)}"
    new = f"const int grid = (total_bh < {grid_cap}) ? total_bh : {grid_cap};"
    dst = BUILD_DIR / f"s0_fp10_win32_g{grid_cap}.cu"
    dst.write_text(txt.replace(old, new))
    return dst


def find_so_for_lib(name: str) -> Path:
    hits = sorted(Path(".").rglob(f"*{name}*.so"))
    if not hits:
        # gdnbench.cuda puts builds inside .build or torch cache / tmp
        hits = sorted(Path("/tmp").rglob(f"*{name}*.so"))
    return hits[-1] if hits else None


def inspect_compiled_code(cu256: Path, cu512: Path, lib256, lib512):
    info = {}
    diff = list(difflib.unified_diff(
        cu512.read_text().splitlines(),
        cu256.read_text().splitlines(),
        fromfile="s0_fp10_win32_g512.cu",
        tofile="s0_fp10_win32_g256.cu",
        n=2,
        lineterm="",
    ))
    info["source_diff"] = diff
    info["cu_sha256"] = {"g256": sha256_file(cu256), "g512": sha256_file(cu512)}

    # Compile standalone object + PTX via nvcc -Xptxas=-v to prove real codegen difference
    # and report register/smem usage on sm_89.
    nvcc_out = {}
    disasm = {}
    for tag, cu in [("g256", cu256), ("g512", cu512)]:
        obj = BUILD_DIR / f"{tag}.o"
        ptx = BUILD_DIR / f"{tag}.ptx"
        cmd_obj = ["nvcc", "-O3", "-std=c++17", "-arch=sm_89", "--compiler-options", "-fPIC", "-Xptxas=-v", "-c", str(cu), "-o", str(obj)]
        r = subprocess.run(cmd_obj, capture_output=True, text=True, check=True)
        cmd_ptx = ["nvcc", "-O3", "-std=c++17", "-arch=sm_89", "-ptx", str(cu), "-o", str(ptx)]
        subprocess.run(cmd_ptx, capture_output=True, text=True, check=True)
        nvcc_out[tag] = dict(
            obj_sha256=sha256_file(obj),
            ptx_sha256=sha256_file(ptx),
            ptxas_stderr=r.stderr.strip(),
        )
        # Disassemble host launch function gdn_win32_flush_all18_fp12_launch in .o
        od = subprocess.run(
            ["objdump", "-d", "--disassemble=gdn_win32_flush_all18_fp12_launch", str(obj)],
            capture_output=True, text=True, check=True,
        )
        disasm[tag] = od.stdout.strip()

    info["nvcc_sm89"] = nvcc_out
    info["obj_differs"] = nvcc_out["g256"]["obj_sha256"] != nvcc_out["g512"]["obj_sha256"]
    # Check PTX ignoring mangled anonymous-namespace filename (confirms kernel uses runtime %nctaid.x / gridDim.x)
    import re
    def strip_ns(s):
        return re.sub(r"_GLOBAL__N__[0-9a-f]+_\d+_s0_fp10_win32_g\d+_cu_[0-9a-f]+", "ANON_NS", s)
    p256_txt = (BUILD_DIR / "g256.ptx").read_text()
    p512_txt = (BUILD_DIR / "g512.ptx").read_text()
    info["ptx_body_identical_ignoring_filename"] = strip_ns(p256_txt) == strip_ns(p512_txt)
    info["ptx_uses_nctaid_x"] = "%nctaid.x" in p256_txt
    info["ptx_identical_raw"] = nvcc_out["g256"]["ptx_sha256"] == nvcc_out["g512"]["ptx_sha256"]
    # Also find loaded .so paths from ctypes lib._name
    so256 = Path(lib256._name)
    so512 = Path(lib512._name)
    info["loaded_so"] = {
        "g256_path": str(so256),
        "g256_sha256": sha256_file(so256),
        "g512_path": str(so512),
        "g512_sha256": sha256_file(so512),
        "so_differs": sha256_file(so256) != sha256_file(so512),
    }
    so_disasm_256 = subprocess.run(
        ["objdump", "-d", "--disassemble=gdn_win32_flush_all18_fp12_launch", str(so256)],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    so_disasm_512 = subprocess.run(
        ["objdump", "-d", "--disassemble=gdn_win32_flush_all18_fp12_launch", str(so512)],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    info["so_launcher_diff"] = list(difflib.unified_diff(
        so_disasm_512.splitlines(),
        so_disasm_256.splitlines(),
        fromfile="g512.so:gdn_win32_flush_all18_fp12_launch",
        tofile="g256.so:gdn_win32_flush_all18_fp12_launch",
        n=3,
        lineterm="",
    ))
    info["so_launcher_has_0x100_in_g256"] = ("0x100" in so_disasm_256 or "$0x100" in so_disasm_256)
    info["so_launcher_has_0x200_in_g512"] = ("0x200" in so_disasm_512 or "$0x200" in so_disasm_512)
    info["obj_launcher_g256"] = disasm["g256"]
    info["obj_launcher_g512"] = disasm["g512"]
    return info


def unpack_fp12(hi: torch.Tensor, lo: torch.Tensor) -> torch.Tensor:
    # Matches load_fpn8<12>: c = (hi << 4) | lo_nibble; h16 = c << 4.
    # hi: [..., 128, 128] uint8, lo: [..., 128, 64] uint8
    lo_i = lo.to(torch.int32)
    lo_even = lo_i & 0x0F
    lo_odd = (lo_i >> 4) & 0x0F
    lo_full = torch.stack([lo_even, lo_odd], dim=-1).reshape_as(hi)
    c = (hi.to(torch.int32) << 4) | lo_full
    h16 = (c << 4).to(torch.int16)
    return h16.view(torch.float16).float()


def eager_flush_step(s_fp32: torch.Tensor, wk: torch.Tensor, wu: torch.Tensor, wg: torch.Tensor):
    # Matches gdn_win32_flush_all18_fpn_mma_kernel algebra:
    # S_new = S * exp(g_last) + sum_{i=0..31} (k_i * exp(g_last - g_i))^T * u_i
    g_last = wg[..., 31]
    decay = torch.exp(g_last)[..., None, None]
    dec_i = torch.exp(g_last[..., None] - wg)[..., None]
    k_dec = wk.float() * dec_i
    delta = torch.einsum("...ik,...iv->...kv", k_dec, wu.float())
    return s_fp32 * decay + delta


@torch.no_grad()
def check_equivalence_beyond_32(lib256, lib512, B: int, n_windows: int, extra_steps: int, n_gdn: int = 18):
    H, D = 16, 128
    g = torch.Generator(device="cuda").manual_seed(35100 + B + n_windows)
    s0_init = torch.randn((n_gdn, B, H, D, D), device="cuda", dtype=torch.float16, generator=g) * 0.05
    hi256 = torch.empty((n_gdn, B, H, D, D), device="cuda", dtype=torch.uint8)
    lo256 = torch.empty((n_gdn, B, H, D, 64), device="cuda", dtype=torch.uint8)
    eb256 = torch.zeros((n_gdn, B, H), device="cuda", dtype=torch.uint8)
    lib256.pack_s0_fp12_launch(ptr(s0_init), ptr(hi256), ptr(lo256), ptr(eb256), n_gdn * B * H, stream())
    hi512, lo512, eb512 = hi256.clone(), lo256.clone(), eb256.clone()

    # Verify full 18-layer kernel bitwise equality between g256 and g512,
    # and compare FP12 state vs eager FP32 recurrence on layer 0 & layer 17
    # (saves ~3 GB of int32/fp32 temp memory at B=64 while still launching all 18 layers).
    chk_layers = [0, n_gdn - 1] if B >= 64 else list(range(n_gdn))
    s_ref = {li: unpack_fp12(hi256[li], lo256[li]) for li in chk_layers}
    wp = torch.zeros((1,), device="cuda", dtype=torch.int32)

    total_steps = n_windows * 32 + extra_steps
    # Simulate sequential Win32 steps across multiple flush boundaries (>32 steps)
    step_reports = []
    # Keep track of an actual partial window after the final flush
    wk = torch.zeros((n_gdn, B, H, 32, D), device="cuda", dtype=torch.float16)
    wu = torch.zeros((n_gdn, B, H, 32, D), device="cuda", dtype=torch.float16)
    wg = torch.zeros((n_gdn, B, H, 32), device="cuda", dtype=torch.float32)

    for w_idx in range(n_windows):
        wk.copy_(torch.randn((n_gdn, B, H, 32, D), device="cuda", dtype=torch.float16, generator=g) * 0.08)
        wu.copy_(torch.randn((n_gdn, B, H, 32, D), device="cuda", dtype=torch.float16, generator=g) * 0.08)
        wg_step = -torch.rand((n_gdn, B, H, 32), device="cuda", dtype=torch.float32, generator=g) * 0.03
        wg.copy_(wg_step.cumsum(-1))

        # Test that wp != 31 is a strict no-op
        wp.fill_(30)
        hi256_chk = hi256[0].clone()
        lib256.gdn_win32_flush_all18_fp12_launch(ptr(hi256), ptr(lo256), ptr(eb256), ptr(wk), ptr(wu), ptr(wg), ptr(wp), B, n_gdn, stream())
        lib512.gdn_win32_flush_all18_fp12_launch(ptr(hi512), ptr(lo512), ptr(eb512), ptr(wk), ptr(wu), ptr(wg), ptr(wp), B, n_gdn, stream())
        assert torch.equal(hi256[0], hi256_chk) and torch.equal(hi256, hi512)

        # Now trigger actual deferred merge at wp = 31 (step 31, 63, ...)
        wp.fill_(31)
        assert lib256.gdn_win32_flush_all18_fp12_launch(ptr(hi256), ptr(lo256), ptr(eb256), ptr(wk), ptr(wu), ptr(wg), ptr(wp), B, n_gdn, stream()) == 0
        assert lib512.gdn_win32_flush_all18_fp12_launch(ptr(hi512), ptr(lo512), ptr(eb512), ptr(wk), ptr(wu), ptr(wg), ptr(wp), B, n_gdn, stream()) == 0
        torch.cuda.synchronize()
        hi_eq = bool(torch.equal(hi256, hi512))
        lo_eq = bool(torch.equal(lo256, lo512))
        eb_eq = bool(torch.equal(eb256, eb512))
        num_sq = 0.0
        den_sq = 0.0
        max_abs = 0.0
        for li in chk_layers:
            s_ref[li] = eager_flush_step(s_ref[li], wk[li], wu[li], wg[li])
            s_got = unpack_fp12(hi256[li], lo256[li])
            diff = s_got - s_ref[li]
            num_sq += float(diff.square().sum().item())
            den_sq += float(s_ref[li].square().sum().item())
            max_abs = max(max_abs, float(diff.abs().max().item()))
            del s_got, diff
        rel_l2 = (num_sq ** 0.5) / max(den_sq ** 0.5, 1e-12)
        step_reports.append(dict(
            step=(w_idx + 1) * 32,
            hi_bitwise_eq=hi_eq, lo_bitwise_eq=lo_eq, eb_bitwise_eq=eb_eq,
            fp12_vs_fp32_rel_l2=round(rel_l2, 6),
            fp12_vs_fp32_max_abs=round(max_abs, 6),
            fp32_layers_checked=len(chk_layers),
        ))
        assert hi_eq and lo_eq and eb_eq, f"Bitwise mismatch between g256 and g512 at window {w_idx + 1}"

    # Verify post-flush partial window (total_steps > 32, e.g. 70 steps = 2 flushes + 6 deferred steps)
    max_read_rel = 0.0
    if extra_steps > 0:
        r_num = 0.0
        r_den = 0.0
        for li in chk_layers:
            wk_ext = torch.randn((B, H, extra_steps, D), device="cuda", dtype=torch.float16, generator=g) * 0.08
            wu_ext = torch.randn((B, H, extra_steps, D), device="cuda", dtype=torch.float16, generator=g) * 0.08
            wg_ext = (-torch.rand((B, H, extra_steps), device="cuda", dtype=torch.float32, generator=g) * 0.03).cumsum(-1)
            sr = s_ref[li]
            for t in range(extra_steps):
                dg = wg_ext[..., t] - (wg_ext[..., t - 1] if t > 0 else 0.0)
                sr.mul_(torch.exp(dg)[..., None, None])
                sr.add_(torch.einsum("...k,...v->...kv", wk_ext[..., t, :].float(), wu_ext[..., t, :].float()))
            q = F.normalize(torch.randn((B, H, D), device="cuda", dtype=torch.float32, generator=g), dim=-1)
            g_l = wg_ext[..., -1]
            dec_l = torch.exp(g_l[..., None] - wg_ext)[..., None]

            def read_deferred(hi, lo):
                s0 = unpack_fp12(hi, lo)
                base = torch.einsum("...k,...kv->...v", q, s0) * torch.exp(g_l)[..., None]
                del s0
                ck = torch.einsum("...k,...ik->...i", q, wk_ext.float()) * dec_l.squeeze(-1)
                corr = torch.einsum("...i,...iv->...v", ck, wu_ext.float())
                return base + corr

            y256 = read_deferred(hi256[li], lo256[li])
            y512 = read_deferred(hi512[li], lo512[li])
            yref = torch.einsum("...k,...kv->...v", q, sr)
            assert torch.equal(y256, y512)
            r_num += float((y256 - yref).square().sum().item())
            r_den += float(yref.square().sum().item())
        max_read_rel = (r_num ** 0.5) / max(r_den ** 0.5, 1e-12)
    del s_ref, hi256, lo256, eb256, hi512, lo512, eb512, wk, wu, wg
    torch.cuda.empty_cache()

    return dict(
        B=B, n_gdn=n_gdn, total_bh=n_gdn * B * H,
        total_steps_checked=total_steps,
        n_full_flushes=n_windows, extra_deferred_steps=extra_steps,
        flushes=step_reports,
        post_flush_deferred_readout_rel_l2=round(max_read_rel, 6),
        g256_vs_g512_exact_bitwise=True,
    )


@torch.no_grad()
def bench_flush_paired(libs: dict, B: int, n_gdn: int = 18, warmup=4, reps=19):
    H, D = 16, 128
    g = torch.Generator(device="cuda").manual_seed(35200 + B)
    s0 = torch.randn((n_gdn, B, H, D, D), device="cuda", dtype=torch.float16, generator=g) * 0.05
    wk = torch.randn((n_gdn, B, H, 32, D), device="cuda", dtype=torch.float16, generator=g) * 0.08
    wu = torch.randn((n_gdn, B, H, 32, D), device="cuda", dtype=torch.float16, generator=g) * 0.08
    wg = (-torch.rand((n_gdn, B, H, 32), device="cuda", dtype=torch.float32, generator=g) * 0.03).cumsum(-1)
    wp = torch.tensor([31], device="cuda", dtype=torch.int32)
    hi = torch.empty((n_gdn, B, H, D, D), device="cuda", dtype=torch.uint8)
    lo = torch.empty((n_gdn, B, H, D, 64), device="cuda", dtype=torch.uint8)
    eb = torch.zeros((n_gdn, B, H), device="cuda", dtype=torch.uint8)
    libs[256].pack_s0_fp12_launch(ptr(s0), ptr(hi), ptr(lo), ptr(eb), n_gdn * B * H, stream())
    hi_init, lo_init = hi.clone(), lo.clone()
    flush = torch.empty((32 * 1024 * 1024,), device="cuda", dtype=torch.int8)  # 32 MB > RTX 4050 24 MB L2

    # Primary paired interleaved test: grid 512 (Stage 34) vs grid 256 (DeltaLog candidate)
    t512, t256 = [], []
    for it in range(warmup + reps):
        order = (512, 256) if it % 2 == 0 else (256, 512)
        for cap in order:
            hi.copy_(hi_init)
            lo.copy_(lo_init)
            flush.zero_()
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            libs[cap].gdn_win32_flush_all18_fp12_launch(
                ptr(hi), ptr(lo), ptr(eb), ptr(wk), ptr(wu), ptr(wg), ptr(wp), B, n_gdn, stream()
            )
            e1.record()
            e1.synchronize()
            if it >= warmup:
                (t512 if cap == 512 else t256).append(e0.elapsed_time(e1))

    # Informational sweep across {60, 120, 256, 512}
    sweep = {}
    for cap in (60, 120, 256, 512):
        ts = []
        for it in range(3 + 12):
            hi.copy_(hi_init)
            lo.copy_(lo_init)
            flush.zero_()
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            libs[cap].gdn_win32_flush_all18_fp12_launch(
                ptr(hi), ptr(lo), ptr(eb), ptr(wk), ptr(wu), ptr(wg), ptr(wp), B, n_gdn, stream()
            )
            e1.record()
            e1.synchronize()
            if it >= 3:
                ts.append(e0.elapsed_time(e1))
        sweep[f"g{cap}"] = dict(med_ms=round(median(ts), 4), mad_ms=round(mad(ts), 4))

    m512, m256 = median(t512), median(t256)
    wins = sum(a < b for a, b in zip(t256, t512))
    out = dict(
        B=B, total_bh=n_gdn * B * H,
        g512_med_ms=round(m512, 4), g512_mad_ms=round(mad(t512), 4),
        g256_med_ms=round(m256, 4), g256_mad_ms=round(mad(t256), 4),
        sp_256_vs_512=round(m512 / m256, 4),
        wins_256_vs_512=wins, reps=reps,
        g512_times_ms=[round(x, 4) for x in t512],
        g256_times_ms=[round(x, 4) for x in t256],
        informational_sweep=sweep,
    )
    del s0, wk, wu, wg, hi, lo, hi_init, lo_init, eb, flush
    torch.cuda.empty_cache()
    return out


def main():
    t0 = time.time()
    p = torch.cuda.get_device_properties(0)
    env = dict(
        gpu=p.name,
        sms=p.multi_processor_count,
        vram_mb=round(p.total_memory / 1048576, 1),
        l2_mb=round(p.L2_cache_size / 1048576, 1),
        cc=f"{p.major}.{p.minor}",
        torch=torch.__version__,
        cuda=torch.version.cuda,
    )

    cu_map = {cap: make_variant_cu(cap) for cap in (60, 120, 256, 512)}
    libs = {}
    for cap, cu in cu_map.items():
        lib = load_cuda([str(cu)], name=f"s35_dl_g{cap}")
        lib.pack_s0_fp12_launch.restype = ctypes.c_int
        lib.gdn_win32_flush_all18_fp12_launch.restype = ctypes.c_int
        libs[cap] = lib

    print("[1/3] Checking generated code differences (source, .o, .ptx, loaded .so, disassembly)...", flush=True)
    codegen = inspect_compiled_code(cu_map[256], cu_map[512], libs[256], libs[512])
    print(f"  obj_differs={codegen['obj_differs']} so_differs={codegen['loaded_so']['so_differs']} "
          f"ptx_body_identical={codegen['ptx_body_identical_ignoring_filename']} "
          f"ptx_uses_nctaid_x={codegen['ptx_uses_nctaid_x']} "
          f"has_0x100={codegen['so_launcher_has_0x100_in_g256']} has_0x200={codegen['so_launcher_has_0x200_in_g512']}", flush=True)
    print(f"  ptxas g256: {codegen['nvcc_sm89']['g256']['ptxas_stderr']}", flush=True)

    print("[2/3] Checking FP12 state equivalence beyond 32 steps...", flush=True)
    eq_b32 = check_equivalence_beyond_32(libs[256], libs[512], B=32, n_windows=2, extra_steps=6)
    print(f"  B=32 ({eq_b32['total_steps_checked']} steps): exact={eq_b32['g256_vs_g512_exact_bitwise']} "
          f"flushes={eq_b32['flushes']} post_read_rel={eq_b32['post_flush_deferred_readout_rel_l2']}", flush=True)
    # B=64 fits in 6 GB easily for standalone kernel test (18*64*16*128*192 = 432 MiB)
    eq_b64 = check_equivalence_beyond_32(libs[256], libs[512], B=64, n_windows=2, extra_steps=6)
    print(f"  B=64 ({eq_b64['total_steps_checked']} steps): exact={eq_b64['g256_vs_g512_exact_bitwise']} "
          f"flushes={eq_b64['flushes']} post_read_rel={eq_b64['post_flush_deferred_readout_rel_l2']}", flush=True)

    print("[3/3] Paired interleaved L2-flushed flush timings (grid 512 vs 256)...", flush=True)
    timings = {}
    for B in (32, 64):
        res = bench_flush_paired(libs, B=B)
        timings[f"B{B}"] = res
        print(f"  B={B}: g512={res['g512_med_ms']:.4f}±{res['g512_mad_ms']:.4f} -> "
              f"g256={res['g256_med_ms']:.4f}±{res['g256_mad_ms']:.4f}  "
              f"sp={res['sp_256_vs_512']:.4f}x  wins={res['wins_256_vs_512']}/{res['reps']}  "
              f"sweep={res['informational_sweep']}", flush=True)

    payload = dict(
        paper_credit=(
            "Lin, Sun, and Sun (2026), arXiv:2608.15533 (DeltaLog) — "
            "deferred state merge scheduling experiment only; no code copied; "
            "Win32 deferred buffer already exists in Stage 34."
        ),
        env=env,
        codegen=codegen,
        state_equivalence_beyond_32=dict(B32=eq_b32, B64=eq_b64),
        timings=timings,
        wall_seconds=round(time.time() - t0, 1),
    )
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"[done] saved {OUT_PATH} in {payload['wall_seconds']} s", flush=True)


if __name__ == "__main__":
    main()
