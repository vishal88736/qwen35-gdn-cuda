"""Profile exact Stage 34 candidate on local RTX 4050.

Measures:
1) Achievable RTX 4050 HBM/DRAM read-only & copy streaming bandwidth (GB/s).
2) torch.profiler CUDA kernel time breakdown for:
   - prefill 1x4096
   - prefill 8x512
   - decode B=1 (ctx=512 and ctx=4096)
   - decode B=32 (ctx=256, non-flush step and flush step 31)
3) Logical weight-byte accounting & achieved GB/s per B1 kernel family.
"""
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from statistics import median

import torch

sys.path.insert(0, str(Path.cwd()))
from gdnbench import load_dims, load_submission
from gdnbench.weights import load_weights

S34_DIR = Path("experiments/stage34_candidate")
OUT_PATH = Path("experiments/results/stage36/profile_s34_4050.json")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)


def measure_peak_bw():
    # 256 MiB tensor >> 24 MiB L2
    n_bytes = 256 * 1024 * 1024
    x = torch.empty(n_bytes // 4, device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)
    x.fill_(1.0)
    # Warmup
    for _ in range(5):
        y.copy_(x)
    torch.cuda.synchronize()
    times = []
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(15):
        e0.record()
        y.copy_(x)
        e1.record()
        e1.synchronize()
        times.append(e0.elapsed_time(e1))
    ms = median(times)
    copy_gbps = (2 * n_bytes / 1e9) / (ms / 1e3)
    # Read-only reduction (256 MiB read)
    for _ in range(5):
        s = x.sum()
    torch.cuda.synchronize()
    times_r = []
    for _ in range(15):
        e0.record()
        s = x.sum()
        e1.record()
        e1.synchronize()
        times_r.append(e0.elapsed_time(e1))
    ms_r = median(times_r)
    read_gbps = (n_bytes / 1e9) / (ms_r / 1e3)
    del x, y, s
    torch.cuda.empty_cache()
    return dict(copy_ms=round(ms, 4), copy_gbps=round(copy_gbps, 2), read_ms=round(ms_r, 4), read_gbps=round(read_gbps, 2))


def summarize_prof(prof, top_k=25):
    agg = defaultdict(lambda: [0.0, 0])  # [device_us, count]
    total_us = 0.0
    for evt in prof.key_averages():
        if evt.device_time_total > 0 and evt.key != "Memset (Device)":
            k = evt.key
            agg[k][0] += float(evt.device_time_total)
            agg[k][1] += int(evt.count)
            total_us += float(evt.device_time_total)
    # Also include Memset in total if present
    for evt in prof.key_averages():
        if evt.key == "Memset (Device)" and evt.device_time_total > 0:
            agg[evt.key][0] += float(evt.device_time_total)
            agg[evt.key][1] += int(evt.count)
            total_us += float(evt.device_time_total)
    rows = sorted(agg.items(), key=lambda kv: -kv[1][0])
    out = []
    for name, (us, cnt) in rows[:top_k]:
        out.append(dict(name=name[:110], ms=round(us / 1000.0, 4), count=cnt, pct=round(100.0 * us / max(total_us, 1e-9), 2)))
    return dict(total_ms=round(total_us / 1000.0, 4), kernels=out)


def prof_prefill(m, B, T, label):
    m._release_workspace()
    g = torch.Generator(device="cuda").manual_seed(36001)
    prompt = torch.randint(1000, 150000, (B, T), device="cuda", generator=g)
    # Warmup
    for _ in range(3):
        m.prefill(prompt, T)
    torch.cuda.synchronize()
    # Clean wall timing (5 reps)
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(5):
        e0.record()
        m.prefill(prompt, T)
        e1.record()
        e1.synchronize()
        ts.append(e0.elapsed_time(e1))
    # Profiler pass
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA], record_shapes=False) as prof:
        m.prefill(prompt, T)
        torch.cuda.synchronize()
    res = summarize_prof(prof, top_k=30)
    res["wall_med_ms"] = round(median(ts), 4)
    print(f"\n=== {label} (wall={res['wall_med_ms']:.3f} ms, prof_sum={res['total_ms']:.3f} ms) ===", flush=True)
    for r in res["kernels"][:18]:
        print(f"  {r['ms']:8.4f} ms ({r['pct']:5.2f}%)  x{r['count']:<4d} {r['name']}", flush=True)
    m._release_workspace()
    return res


def prof_decode_b1(m, T, label):
    m._release_workspace()
    g = torch.Generator(device="cuda").manual_seed(36002)
    prompt = torch.randint(1000, 150000, (1, T), device="cuda", generator=g)
    ids = torch.randint(1000, 150000, (32, 1), device="cuda", generator=g).unbind()
    max_len = T + 36
    # Warmup graph
    m.prefill(prompt, max_len)
    m.decode(ids[0])
    m.decode(ids[1])
    m.prefill(prompt, max_len)
    torch.cuda.synchronize()
    # Measure 32-step graph replay
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(3):
        m.prefill(prompt, max_len)
        torch.cuda.synchronize()
        e0.record()
        for tok in ids:
            m.decode(tok)
        e1.record()
        e1.synchronize()
        ts.append(e0.elapsed_time(e1) / 32.0)
    # Profile single ungraphed step body for exact per-kernel attribution (same kernels as graph!)
    m.prefill(prompt, max_len)
    m.decode_ids_buf.copy_(ids[0])
    m._decode_step_body()  # warm
    torch.cuda.synchronize()
    m.prefill(prompt, max_len)
    m.decode_ids_buf.copy_(ids[0])
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        m._decode_step_body()
        torch.cuda.synchronize()
    # Also profile 1 graph replay total
    e0.record()
    m.decode(ids[1])
    e1.record()
    e1.synchronize()
    g_step_ms = e0.elapsed_time(e1)

    res = summarize_prof(prof, top_k=30)
    res["graph_step_med_ms"] = round(median(ts), 4)
    res["graph_1step_ms"] = round(g_step_ms, 4)
    print(f"\n=== {label} (graph_med={res['graph_step_med_ms']:.4f} ms/step, body_prof={res['total_ms']:.4f} ms) ===", flush=True)
    for r in res["kernels"][:20]:
        print(f"  {r['ms']:8.4f} ms ({r['pct']:5.2f}%)  x{r['count']:<4d} {r['name']}", flush=True)
    m._release_workspace()
    return res


def prof_decode_b32(m, T, label):
    m._release_workspace()
    g = torch.Generator(device="cuda").manual_seed(36003)
    prompt = torch.randint(1000, 150000, (32, T), device="cuda", generator=g)
    ids = torch.randint(1000, 150000, (32, 32), device="cuda", generator=g).unbind()
    max_len = T + 36
    m.prefill(prompt, max_len)
    m.decode(ids[0])
    m.decode(ids[1])
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(3):
        m.prefill(prompt, max_len)
        torch.cuda.synchronize()
        e0.record()
        for tok in ids:
            m.decode(tok)
        e1.record()
        e1.synchronize()
        ts.append(e0.elapsed_time(e1) / 32.0)

    # Profile non-flush step (w=15) and flush step (w=31)
    m.prefill(prompt, max_len)
    for k in range(15):
        m.decode_ids_buf.copy_(ids[k])
        m._decode_step_body()
    torch.cuda.synchronize()
    m.decode_ids_buf.copy_(ids[15])
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof_mid:
        m._decode_step_body()
        torch.cuda.synchronize()
    for k in range(16, 31):
        m.decode_ids_buf.copy_(ids[k])
        m._decode_step_body()
    torch.cuda.synchronize()
    m.decode_ids_buf.copy_(ids[31])
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof_fl:
        m._decode_step_body()
        torch.cuda.synchronize()

    res_mid = summarize_prof(prof_mid, top_k=30)
    res_fl = summarize_prof(prof_fl, top_k=30)
    res = dict(graph_step_med_ms=round(median(ts), 4), step15_nonflush=res_mid, step31_flush=res_fl)
    print(f"\n=== {label} (graph_med={res['graph_step_med_ms']:.4f} ms/step) ===", flush=True)
    print(f"  -- step 15 (non-flush) prof_sum={res_mid['total_ms']:.4f} ms --", flush=True)
    for r in res_mid["kernels"][:18]:
        print(f"  {r['ms']:8.4f} ms ({r['pct']:5.2f}%)  x{r['count']:<4d} {r['name']}", flush=True)
    print(f"  -- step 31 (flush) prof_sum={res_fl['total_ms']:.4f} ms --", flush=True)
    for r in res_fl["kernels"][:12]:
        print(f"  {r['ms']:8.4f} ms ({r['pct']:5.2f}%)  x{r['count']:<4d} {r['name']}", flush=True)
    m._release_workspace()
    return res


def main():
    t0 = time.time()
    p = torch.cuda.get_device_properties(0)
    bw = measure_peak_bw()
    print(f"[env] {p.name} sms={p.multi_processor_count} vram={p.total_memory//1048576}MB l2={p.L2_cache_size//1048576}MB bw={bw}", flush=True)
    dims = load_dims()
    weights = load_weights()
    m = load_submission(str(S34_DIR)).backbone(weights, dims)
    del weights
    torch.cuda.empty_cache()

    out = dict(
        env=dict(gpu=p.name, sms=p.multi_processor_count, vram_mb=p.total_memory // 1048576, l2_mb=p.L2_cache_size // 1048576, torch=torch.__version__, cuda=torch.version.cuda),
        peak_bw=bw,
        prefill_1x4096=prof_prefill(m, 1, 4096, "prefill_1x4096"),
        prefill_8x512=prof_prefill(m, 8, 512, "prefill_8x512"),
        decode_b1_ctx512=prof_decode_b1(m, 512, "decode_b1_ctx512"),
        decode_b1_ctx4096=prof_decode_b1(m, 4096, "decode_b1_ctx4096"),
        decode_b32_ctx256=prof_decode_b32(m, 256, "decode_b32_ctx256"),
    )
    out["wall_s"] = round(time.time() - t0, 1)
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\n[done] saved {OUT_PATH} in {out['wall_s']} s", flush=True)


if __name__ == "__main__":
    main()
