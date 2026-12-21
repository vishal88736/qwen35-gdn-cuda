#!/usr/bin/env python3
"""Generate all 6 mandatory one-page PDFs in my_submission/docs/.

Usage:
    # Current provisional RTX 4050 measurements (reads my_submission/score.json
    # and local_4050_probe_final.json when present):
    python build_docs.py

    # Swap in Modal NVIDIA L4 results in one command:
    python build_docs.py --eval-json score_modal.json --probe-json l4_probe_modal.json

Requires Tectonic (auto-discovered in PATH or Codex runtime cache) and pdfinfo.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.join(HERE, "my_submission", "docs")
FALLBACK_TECTONIC = (
    "/home/vishal/.cache/codex-runtimes/codex-primary-runtime/dependencies/native/tectonic/tectonic"
)


def find_tectonic() -> str:
    exe = shutil.which("tectonic")
    if exe:
        return exe
    if os.path.isfile(FALLBACK_TECTONIC) and os.access(FALLBACK_TECTONIC, os.X_OK):
        return FALLBACK_TECTONIC
    raise FileNotFoundError("tectonic binary not found in PATH or runtime cache")


def tex_esc(s: str) -> str:
    rep = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(rep.get(ch, ch) for ch in str(s))


def load_metrics(eval_path: str | None, probe_path: str | None) -> dict:
    """Build normalized metrics dict from evaluate.py JSON and optional probe JSON."""
    ev_file = eval_path or os.path.join(HERE, "my_submission", "score.json")
    pr_file = probe_path or os.path.join(HERE, "local_4050_probe_final.json")
    ev = json.load(open(ev_file, encoding="utf-8"))
    pr = json.load(open(pr_file, encoding="utf-8")) if os.path.exists(pr_file) else {}

    gpu = ev.get("gpu") or pr.get("gpu") or "NVIDIA GPU"
    is_l4 = "L4" in gpu.upper() and eval_path is not None
    short_gpu = "NVIDIA L4" if is_l4 else "RTX 4050 Laptop, 20 SMs"
    status_label = f"NVIDIA L4" if is_l4 else "Provisional: RTX 4050"

    # Normalize kernel timings from evaluate.py
    kern_summary = {}
    for slot, r in ev.get("kernels", {}).items():
        rows = []
        for t in r.get("timing", []):
            rows.append(
                dict(
                    shape=t["shape"],
                    base_ms=f"{t['baseline_ms']:.4f}",
                    sub_ms=f"{t['submission_ms']:.4f}",
                    speedup=f"{t['speedup']:.2f}x",
                )
            )
        n_pass = sum(1 for c in r.get("correctness", []) if c.get("ok"))
        n_tot = len(r.get("correctness", []))
        kern_summary[slot] = dict(
            speedup=f"{r['speedup']:.2f}x",
            passed=bool(r.get("passed")),
            cases=f"{n_pass}/{n_tot}",
            rows=rows,
        )

    # Probe Part 1 extra shapes (final scoring shapes)
    probe_p1 = {}
    for slot, srows in pr.get("part1_kernels", {}).items():
        out_r = []
        for row in srows:
            if row.get("submission_ms") is not None:
                bw = f"{row['eff_bw_gbs']:.1f} GB/s" if row.get("eff_bw_gbs") is not None else "compute-bound"
                out_r.append(
                    dict(
                        shape=row["shape"],
                        sub_ms=f"{row['submission_ms']:.4f}",
                        base_ms=f"{row['baseline_ms']:.4f}" if row.get("baseline_ms") is not None else "--",
                        speedup=f"{row['speedup']:.2f}x" if row.get("speedup") is not None else "--",
                        bw=bw,
                    )
                )
        probe_p1[slot] = out_r

    # E2E from evaluate.py
    e2e = ev.get("e2e", {})
    e2e_chk = e2e.get("correctness", {})
    e2e_rows = [
        dict(
            scenario=t["scenario"],
            base_ms=f"{t['baseline_ms']:.2f}",
            sub_ms=f"{t['submission_ms']:.2f}",
            speedup=f"{t['speedup']:.2f}x",
        )
        for t in e2e.get("timing", [])
    ]

    # Probe Part 2 final scenarios
    probe_p2 = []
    for row in pr.get("part2_e2e", []):
        if row.get("passed"):
            sub_v = row.get("submission_ms", row.get("latency_ms"))
            base_v = row.get("baseline_ms")
            sp_v = row.get("speedup")
            step_v = row.get("per_step_submission_ms", row.get("per_step_ms"))
            alloc_v = row.get("sub_peak_alloc_mb", row.get("peak_alloc_mb"))
            probe_p2.append(
                dict(
                    scenario=row["scenario"],
                    base_ms=f"{base_v:.2f}" if base_v is not None else "--",
                    sub_ms=f"{sub_v:.2f}" + (f" ({step_v:.2f}/step)" if step_v is not None else ""),
                    speedup=f"{sp_v:.2f}x" if sp_v is not None else "--",
                    vram=f"{alloc_v:.0f} MB" if alloc_v is not None else "--",
                )
            )

    # Probe Part 3 long context
    long_rows = []
    p3 = pr.get("part3_long_ctx") or pr.get("part3_accuracy", {}).get("long_context", {})
    for name, r in p3.items():
        if "top1" in r:
            long_rows.append(
                dict(
                    name=name,
                    top1=f"{r['top1']:.4f}",
                    miss=f"{r['mismatches']}/{r['positions']}",
                    kl=f"{r['kl_mean']:.2e}",
                )
            )

    return dict(
        is_l4=is_l4,
        status_label=status_label,
        short_gpu=short_gpu,
        kern=kern_summary,
        probe_p1=probe_p1,
        e2e_speedup=f"{e2e.get('speedup', 0.0):.2f}x",
        e2e_top1=f"{e2e_chk.get('top1', 0.0):.4f}",
        e2e_strict=f"{e2e_chk.get('top1_strict', 0.0):.4f}",
        e2e_miss=f"{e2e_chk.get('mismatches', 0)}/{e2e_chk.get('positions', 0)}",
        e2e_kl=f"{e2e_chk.get('kl_mean', 0.0):.2e}",
        e2e_rows=e2e_rows,
        probe_p2=probe_p2,
        long_rows=long_rows,
        note_bw="192 GB/s LPDDR5/GDDR6 laptop peak" if not is_l4 else "300 GB/s GDDR6 L4 peak",
        gdn_pf_64x512_ms="9.09 ms (cold-L2, BT=32)" if not is_l4 else "--",
        gdn_pf_64x512_err="o: 4.78e-3 rel L2 / 8.30e-3 max rel, S: 3.86e-3 rel L2 / 7.49e-3 max rel",
        oos_summary="top-1 0.9902 (15/1,536 miss), KL mean 1.74e-3; combined 3,248 pos: 0.9886 (37 miss), KL 1.73e-3; B=64 (2,048 pos): 0.9888 (23 miss), KL 1.98e-3"
        if not is_l4
        else "see Modal L4 probe JSON",
    )


PREAMBLE = r"""\documentclass[10pt,letterpaper]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage[letterpaper,top=0.34in,bottom=0.32in,left=0.40in,right=0.40in]{geometry}
\usepackage{xcolor}
\usepackage{booktabs}
\usepackage{tabularx}
\usepackage{array}
\usepackage{amsmath,amssymb}
\usepackage{enumitem}

\definecolor{ink}{HTML}{0F172A}
\definecolor{slate}{HTML}{334155}
\definecolor{muted}{HTML}{64748B}
\definecolor{teal}{HTML}{0F766E}
\definecolor{teallight}{HTML}{F0FDFA}
\definecolor{rulegray}{HTML}{CBD5E1}
\definecolor{bgsoft}{HTML}{F8FAFC}

\pagestyle{empty}
\sloppy
\AtBeginDocument{%
  \fontsize{8.7}{10.8}\selectfont
  \setlength{\abovedisplayskip}{3.5pt}%
  \setlength{\belowdisplayskip}{3.5pt}%
  \setlength{\abovedisplayshortskip}{2pt}%
  \setlength{\belowdisplayshortskip}{2pt}%
}
\setlength{\parindent}{0pt}
\setlength{\parskip}{2.2pt}
\renewcommand{\arraystretch}{1.10}
\setlength{\tabcolsep}{4.5pt}

\setlist[itemize]{leftmargin=1.15em,topsep=1.0pt,itemsep=1.2pt,parsep=0pt}

\newcommand{\hdr}[4]{%
  \noindent{\color{teal}\rule{\textwidth}{2.2pt}}\par\vspace{3pt}%
  \noindent\begin{minipage}[b]{0.67\textwidth}\raggedright
    {\fontsize{14.5}{16}\selectfont\bfseries\color{ink}#1}\par\vspace{1.5pt}
    {\fontsize{8.2}{9.8}\selectfont\color{slate}#3}
  \end{minipage}\hfill
  \begin{minipage}[b]{0.31\textwidth}\raggedleft
    {\fontsize{7.4}{9}\selectfont\bfseries\color{teal}\fcolorbox{teal}{teallight}{\strut\,#2\,}}\par\vspace{2.5pt}
    {\fontsize{7.2}{8.6}\selectfont\color{muted}#4}
  \end{minipage}\par
  \vspace{2.5pt}\noindent{\color{rulegray}\rule{\textwidth}{0.6pt}}\par\vspace{3pt}%
}

\newcommand{\sect}[1]{%
  \vspace{4.2pt}%
  {\fontsize{8.6}{10}\selectfont\bfseries\color{teal}\MakeUppercase{#1}}\par\vspace{1pt}
  {\color{teal!45}\hrule height 0.5pt}\vspace{2.5pt}%
}

\newcommand{\kpi}[2]{%
  \begin{tabular}{@{}l@{}}
    {\fontsize{6.4}{7.5}\selectfont\color{muted}\MakeUppercase{#1}}\\[-0.5pt]
    {\fontsize{9.6}{11}\selectfont\bfseries\color{ink}#2}
  \end{tabular}%
}

\newcommand{\kpibar}[1]{%
  \noindent\colorbox{bgsoft}{\parbox{\dimexpr\textwidth-2\fboxsep\relax}{%
    \vspace{2.5pt}\hfill #1 \hfill\vspace{2.5pt}%
  }}\par\vspace{2pt}
}

\newcommand{\code}[1]{{\ttfamily\fontsize{8.1}{9.6}\selectfont #1}}
\newcommand{\attr}[1]{%
  \vfill
  \noindent{\color{rulegray}\rule{\textwidth}{0.5pt}}\par\vspace{2pt}
  {\fontsize{7.4}{9}\selectfont\color{muted}\textbf{Attribution (Rule 1):} #1}
}
"""


def _table_rows(rows, keys):
    lines = []
    for r in rows:
        lines.append(" & ".join(tex_esc(r[k]) for k in keys) + r" \\")
    return "\n".join(lines)


def doc_conv1d_prefill(m: dict) -> str:
    k = m["kern"]["conv1d_prefill"]
    rows = _table_rows(k["rows"], ["shape", "base_ms", "sub_ms", "speedup"])
    bw_rows = [
        ("1x4096", "100.8 MB", f"{float(k['rows'][0]['sub_ms']):.4f} ms", f"{100.76 / float(k['rows'][0]['sub_ms']):.1f} GB/s"),
        ("4x2048", "201.6 MB", f"{float(k['rows'][1]['sub_ms']):.4f} ms", f"{201.57 / float(k['rows'][1]['sub_ms']):.1f} GB/s"),
        ("1x16384", "402.8 MB", f"{float(k['rows'][2]['sub_ms']):.4f} ms", f"{402.75 / float(k['rows'][2]['sub_ms']):.1f} GB/s"),
    ]
    bw_tex = "\n".join(f"{a} & {b} & {c} & {d} \\\\" for a, b, c, d in bw_rows)
    return PREAMBLE + r"""\begin{document}
\hdr{conv1d\_prefill}{""" + tex_esc(m["status_label"]) + r"""}{Causal Depthwise Conv1D + SiLU (Prefill, $K{=}4$) --- \code{my\_submission/elem\_conv\_kernels.cu}}{GDN Kernel Challenge $\cdot$ Part 1 Kernel Sheet}

\kpibar{
  \kpi{Geomean Speedup}{""" + tex_esc(k["speedup"]) + r"""} \hfill
  \kpi{Correctness}{""" + tex_esc(k["cases"]) + r""" cases PASS} \hfill
  \kpi{Registers / Spill}{54 regs / 0 spills} \hfill
  \kpi{Shared Memory}{0 B} \hfill
  \kpi{State Error}{0.0 (bit-exact)}
}

\sect{1. Computation \& Specialization}
Given \code{x} $[B, T, C]$ bf16 and \code{weight} $[C, K]$ bf16, computes causal depthwise convolution fused with SiLU and emits the final 4-tap convolution state:
\[
y_{b,t,c} = \mathrm{SiLU}\!\left(\sum_{j=0}^{3} w_{c,j}\, x_{b,t-3+j,c}\right),\quad x_{b,\tau,c}=0 \text{ for } \tau < 0,
\qquad
\text{conv\_state}_{b,c,j} = x_{b,T-4+j,c}.
\]
\textbf{Specialization \& Fallback:} Specialized in CUDA C++ for $K{=}4$, $C \bmod 4 = 0$, bf16 inputs (\code{solution.py} dispatches to \code{reference.conv1d\_prefill} otherwise). Works for arbitrary $B \ge 1$, $T \ge 1$ (including $T{<}4$ zero-padded edge cases), and any $C$ divisible by 4 (model uses $C{=}6144$). Returns newly allocated \code{y} $[B,T,C]$ bf16 and \code{conv\_state} $[B,C,4]$ bf16; never mutates inputs.

\sect{2. Parallelism \& Fusion}
Single-pass kernel \code{conv1d\_prefill\_kernel<BT=64>} launched on \code{torch.cuda.current\_stream()}:
\begin{itemize}
  \item \textbf{Grid:} $\bigl(\lceil (C/4)/128 \rceil,\; \lceil T/64 \rceil,\; B\bigr)$ --- for $C{=}6144$, $\text{grid.x}=12$ channel blocks, tiling sequence length in chunks of $BT{=}64$ tokens.
  \item \textbf{Block:} 128 threads (4 warps). Each thread owns 4 contiguous channels (\code{c = (blockIdx.x * 128 + threadIdx.x) * 4}), yielding 512 channels/CTA and full 128-thread coalesced transactions across the $[B,T,C]$ channel dimension.
  \item \textbf{Fusion:} Fuses (i) zero-padded causal windowing, (ii) 4-tap depthwise FIR convolution, (iii) $\mathrm{SiLU}(a)=a/(1+e^{-a})$ activation, and (iv) \code{conv\_state} extraction from the final $T$ slice inside the tile with \code{t\_end == T} --- eliminating separate \code{F.pad}, \code{F.conv1d}, transposes, \code{F.silu}, and state-slice launches.
\end{itemize}

\sect{3. Data Movement, Reuse \& Precision}
\begin{itemize}
  \item \textbf{Native Layout (Zero Transpose):} Operates directly on token-major $[B, T, C]$ bf16 without transposing to $[B, C, T]$ as PyTorch \code{F.conv1d} requires, cutting HBM traffic and temporary allocations to zero.
  \item \textbf{Vectorized Loads/Stores:} Uses 64-bit aligned \code{bf16x4} loads/stores along $C$ for activations and 128-bit \code{bf16x8} loads for \code{weight} ($4 \times 4 = 16$ bf16s/thread), transposing taps into four \code{float4} registers \code{wt[0..3]} once before the loop.
  \item \textbf{Register Sliding Window:} Primes the 3-step causal halo \code{f0, f1, f2} in \code{float4} registers at \code{t\_start}. Each iteration issues one \code{bf16x4} load (\code{f3}), computes 4 FMAs + SiLU per channel in FP32, writes one \code{bf16x4} output, and shifts \code{f0=f1; f1=f2; f2=f3}. Every input token is read once per tile (only 3 halo rows overlap across tile boundaries).
  \item \textbf{Bit-Exact State Write:} The tail tile (\code{t\_end == T}) reads \code{T-4..T-1} (still hot in L1) directly as bf16, packs the $4\times 4$ transpose in registers, and writes \code{conv\_state} $[B,C,4]$ via four \code{bf16x4} stores with zero FP32 round-trip.
  \item \textbf{Precision \& Verification:} Weights and sliding window accumulate in FP32 (\code{fmaf}) with IEEE \code{expf} in SiLU; final outputs round to bf16 via \code{\_\_floats2bfloat162\_rn}. Measured \code{conv\_state} error is exact $0.0$; \code{y} stays orders of magnitude below the $(10^{-2}, 2\times 10^{-2})$ limit. Resource usage (\code{sm\_89}): 54 regs/thread, 0 B smem, 0 B stack, 0 spills.
\end{itemize}

\sect{4. Performance \& Bottleneck Analysis}
\noindent\begin{tabularx}{\textwidth}{@{}lrrr|X@{}}
\toprule
\textbf{Benchmark Shape} & \textbf{Baseline (ms)} & \textbf{Submission (ms)} & \textbf{Speedup} & \textbf{Eff. Bandwidth (""" + tex_esc(m["short_gpu"]) + r""")} \\
\midrule
""" + "\n".join(
        f"{tex_esc(r['shape'])} & {r['base_ms']} & {r['sub_ms']} & {r['speedup']} & {bw_rows[i][3]} ({bw_rows[i][1]} logical I/O) \\\\"
        for i, r in enumerate(k["rows"])
    ) + r"""
\midrule
\textbf{Geomean} & --- & --- & \textbf{""" + tex_esc(k["speedup"]) + r"""} & \textbf{""" + tex_esc(m["note_bw"]) + r"""} \\
\bottomrule
\end{tabularx}

\vspace{3pt}
\textbf{Why It Is Fast \& What Limits It:} The arithmetic intensity is $\approx 4$ FMAs + 1 SiLU per 4 bytes of I/O ($\approx 2$ FLOPs/byte), making the kernel strictly \textbf{HBM bandwidth-bound}. Eliminating PyTorch's layout transposes and intermediate buffers reduces traffic to the theoretical minimum (read \code{x} once + write \code{y} once + tiny \code{conv\_state}), sustaining $\sim$160--166 GB/s ($\sim$85\% of RTX 4050 peak DRAM bandwidth). Because every byte is read/written once with zero spills and zero barriers, remaining latency is bounded by raw HBM bandwidth and minor 3-row halo overlap across $BT{=}64$ tiles (1.5--4.7\% overhead; negligible at $T \ge 512$).

\vspace{2pt}
\textbf{Part 2 Integration Note:} The companion \code{conv1d\_prefill\_strided} kernel in \code{backbone\_kernels.cu} (52 regs, 0 spills) reads directly from the packed GDN projection buffer (row stride 8192) and writes \code{conv\_state} in place into the static workspace, avoiding an extra copy.

\attr{All CUDA C++ kernels (\code{elem\_conv\_kernels.cu}) and dispatch logic (\code{solution.py}) are original work. Uses PyTorch for tensor allocation/stream access and \code{gdnbench.cuda} (\code{load\_cuda}, \code{ptr}, \code{stream}) for compilation and launch.}
\end{document}
"""


def doc_conv1d_decode(m: dict) -> str:
    k = m["kern"]["conv1d_decode"]
    io_map = {"1": 0.123, "32": 3.932, "256": 31.457}  # MB
    rows_tex = "\n".join(
        f"{tex_esc(r['shape'])} & {r['base_ms']} & {r['sub_ms']} & {r['speedup']} & "
        f"{(io_map.get(r['shape'], 0) * 1000 / float(r['sub_ms']) / 1000):.1f} GB/s ({io_map.get(r['shape'], 0):.2f} MB) \\\\"
        if r["shape"] in io_map else f"{tex_esc(r['shape'])} & {r['base_ms']} & {r['sub_ms']} & {r['speedup']} & -- \\\\"
        for r in k["rows"]
    )
    p1_extra = "; ".join(
        f"\\code{{B={tex_esc(row['shape'])}}}: {row['sub_ms']} ms ({row['speedup']}, {row['bw']})"
        for row in m["probe_p1"].get("conv1d_decode", [])
    )
    return PREAMBLE + r"""\begin{document}
\hdr{conv1d\_decode}{""" + tex_esc(m["status_label"]) + r"""}{Causal Depthwise Conv1D + SiLU (Single-Token Decode, $K{=}4$) --- \code{my\_submission/elem\_conv\_kernels.cu}}{GDN Kernel Challenge $\cdot$ Part 1 Kernel Sheet}

\kpibar{
  \kpi{Geomean Speedup}{""" + tex_esc(k["speedup"]) + r"""} \hfill
  \kpi{Correctness}{""" + tex_esc(k["cases"]) + r""" cases PASS} \hfill
  \kpi{Registers / Spill}{22 regs / 0 spills} \hfill
  \kpi{Shared Memory}{0 B} \hfill
  \kpi{State Error}{0.0 (bit-exact)}
}

\sect{1. Computation \& Specialization}
For one decode step per sequence, given \code{x} $[B, C]$ bf16, in-place \code{conv\_state} $[B, C, 4]$ bf16, and \code{weight} $[C, 4]$ bf16:
\[
s'_{b,c,[0:3]} = s_{b,c,[1:4]}, \quad s'_{b,c,3} = x_{b,c}, \qquad
y_{b,c} = \mathrm{SiLU}\!\left(\sum_{j=0}^{3} w_{c,j}\, s'_{b,c,j}\right).
\]
Updates \code{conv\_state} in place and returns \code{y} $[B, C]$ bf16. Specialized for $K{=}4$, $C \bmod 2 = 0$, bf16 tensors (\code{solution.py} falls back to \code{reference.conv1d\_decode} otherwise). Handles arbitrary $B \ge 1$ and even $C$ (model uses $C{=}6144$).

\sect{2. Parallelism \& Fusion}
Single kernel launch \code{conv1d\_decode\_kernel} on \code{torch.cuda.current\_stream()}:
\begin{itemize}
  \item \textbf{Adaptive Block Size:} $\text{threads} = 64$ when $B \le 4$ (doubling block count to improve SM spread at tiny batch), else $128$ threads/block.
  \item \textbf{Grid:} $\bigl(\lceil (C/2)/\text{threads} \rceil,\; B\bigr)$. For $C{=}6144$ ($3072$ channel pairs): $48$ blocks at $B{=}1$ (2.4 blocks/SM on 20-SM 4050) and $24 \times B$ blocks for $B > 4$ ($768$ at $B{=}32$, $6144$ at $B{=}256$).
  \item \textbf{Thread Mapping \& Fusion:} Each thread processes 2 adjacent channels (\code{c = (blockIdx.x * blockDim.x + threadIdx.x) * 2}), fusing the in-place state shift-left, append of \code{x}, 4-tap dot product, and SiLU into a single kernel launch. No inter-thread communication or barriers are required.
\end{itemize}

\sect{3. Data Movement, Reuse \& Precision}
\begin{itemize}
  \item \textbf{Vectorized Transactions:} Each thread issues one 32-bit \code{\_\_nv\_bfloat162} load for \code{x}, one 128-bit \code{bf16x8} load and store for \code{conv\_state} (two 4-tap rows per thread), one 128-bit \code{bf16x8} load for \code{weight}, and one 32-bit \code{\_\_nv\_bfloat162} store for \code{y}. Because the last dimension of \code{conv\_state} is 4 bf16s (8 B), processing 2 channels/thread aligns every thread's state access to a full 16-byte sector.
  \item \textbf{Zero-Round-Trip State Shift:} Shifts \code{st.v[0..7]} directly as bf16 registers (\code{st[0..2]=st[1..3]; st[3]=low(x2); st[4..6]=st[5..7]; st[7]=high(x2)}) and writes back the packed \code{bf16x8}. This guarantees bit-exact \code{conv\_state} equality ($0.0$ error) against the reference with zero FP32 conversion overhead.
  \item \textbf{Precision \& Verification:} Converts \code{st} and \code{wt} via \code{\_\_bfloat1622float2}, computes the 4-tap dot products in FP32 with \code{fmaf}, applies FP32 \code{silu\_f}, and rounds back with \code{\_\_floats2bfloat162\_rn}. All 11/11 correctness cases pass; \code{y} error is $\le 3.6\times 10^{-6}$ rel L2 / $9.2\times 10^{-5}$ max rel on $B{=}64$ (limit $10^{-2}/2\times 10^{-2}$).
  \item \textbf{Resource Footprint (\code{sm\_89}):} 22 regs/thread, 0 B smem, 0 B stack, 0 spills, 0 barriers --- enabling maximum SM warp occupancy.
\end{itemize}

\sect{4. Performance \& Bottleneck Analysis}
\noindent\begin{tabularx}{\textwidth}{@{}lrrr|X@{}}
\toprule
\textbf{Batch Size $B$} & \textbf{Baseline (ms)} & \textbf{Submission (ms)} & \textbf{Speedup} & \textbf{Eff. Bandwidth (""" + tex_esc(m["short_gpu"]) + r""")} \\
\midrule
""" + rows_tex + r"""
\midrule
\textbf{Geomean} & --- & --- & \textbf{""" + tex_esc(k["speedup"]) + r"""} & \textbf{""" + tex_esc(m["note_bw"]) + r"""} \\
\bottomrule
\end{tabularx}

\vspace{2.5pt}
\textbf{Final-Shape Probe Notes:} """ + (p1_extra if p1_extra else "Pending L4 run.") + r"""

\vspace{2.5pt}
\textbf{Why It Is Fast \& What Limits It:} Total logical traffic per call is $B \cdot C \cdot (2 \cdot 1 + 2 \cdot 4) \cdot 2 + C \cdot 4 \cdot 2 \approx 20\,BC + 49\text{ KB}$ bytes ($\approx 123\text{ KB}$ at $B{=}1$, $31.5\text{ MB}$ at $B{=}256$). For $B \ge 64$, the kernel is purely \textbf{HBM bandwidth-bound}, hitting 165--176 GB/s ($\sim$86--91\% of RTX 4050 peak DRAM bandwidth). At $B{=}1$ ($\sim 4.9\text{ }\mu\text{s}$), execution time is bounded by \textbf{GPU kernel-launch/dispatch floor} ($\sim 4\text{ }\mu\text{s}$); PyTorch's baseline pays multiple launches for slicing, \code{cat}, elementwise multiply, sum, and SiLU.

\vspace{2pt}
\textbf{Part 2 Integration Note:} Inside \code{Backbone}, \code{conv1d\_decode\_strided\_kernel} (22 regs, 0 spills) runs for $5{\le}B{<}64$ inside the captured CUDA Graph, reading \code{x} straight from \code{gdn\_packed} (stride 8192); for $B{\le}4$ it fuses into \code{gdn\_mega\_fp16\_b1\_kernel}, and for $B{\ge}64$ into \code{gdn\_mega\_win32\_b64\_kernel} with streaming \code{\_\_ldcs}/\code{\_\_stcs} state hints.

\attr{All CUDA C++ kernels (\code{elem\_conv\_kernels.cu}) and dispatch logic (\code{solution.py}) are original work. Uses PyTorch for tensor allocation/stream access and \code{gdnbench.cuda} (\code{load\_cuda}, \code{ptr}, \code{stream}) for compilation and launch.}
\end{document}
"""


def doc_gated_rmsnorm(m: dict) -> str:
    k = m["kern"]["gated_rmsnorm"]
    io_mb = {16: 0.0017, 4096: 3.146, 65536: 50.332, 262144: 201.327}
    rows_tex = []
    for r in k["rows"]:
        n = int(r["shape"])
        mb = (3 * n * 128 * 2 + 128 * 4) / 1e6
        bw = mb / float(r["sub_ms"])
        rows_tex.append(
            f"{n:,} & {r['base_ms']} & {r['sub_ms']} & {r['speedup']} & {bw:.1f} GB/s ({mb:.2f} MB) \\\\"
        )
    p1_extra = "; ".join(
        f"\\code{{N={int(row['shape']):,}}}: {row['sub_ms']} ms ({row['speedup']}, {row['bw']})"
        for row in m["probe_p1"].get("gated_rmsnorm", [])
    )
    return PREAMBLE + r"""\begin{document}
\hdr{gated\_rmsnorm}{""" + tex_esc(m["status_label"]) + r"""}{Fused RMSNorm + SiLU Output Gate ($D{=}128$) --- \code{my\_submission/elem\_conv\_kernels.cu}}{GDN Kernel Challenge $\cdot$ Part 1 Kernel Sheet}

\kpibar{
  \kpi{Geomean Speedup}{""" + tex_esc(k["speedup"]) + r"""} \hfill
  \kpi{Correctness}{""" + tex_esc(k["cases"]) + r""" cases PASS} \hfill
  \kpi{Registers / Spill}{39 regs / 0 spills} \hfill
  \kpi{Shared Memory}{0 B} \hfill
  \kpi{Thread Layout}{16 lanes $\times$ 8 elems}
}

\sect{1. Computation \& Specialization}
Given \code{x}, \code{z} $[N, D]$ bf16, \code{weight} $[D]$ fp32, and scalar $\varepsilon$, computes per-row RMSNorm (direct weight $w$, \emph{not} zero-centered $1+w$) gated by $\mathrm{SiLU}(z)$:
\[
y_{n,d} = \frac{x_{n,d}}{\sqrt{\frac{1}{D}\sum_{j=0}^{D-1} x_{n,j}^2 + \varepsilon}}\; w_d\; \mathrm{SiLU}(z_{n,d}).
\]
Specialized for $D{=}128$, bf16 \code{x, z}, fp32 \code{weight} (\code{solution.py} dispatches to \code{reference.gated\_rmsnorm} for other shapes/dtypes). Supports arbitrary $N \ge 1$ including non-multiples of 8 ($N{=}1, 7, 1000$). Returns newly allocated \code{y} $[N, 128]$ bf16 without mutating inputs.

\sect{2. Parallelism \& Fusion}
Single-pass kernel \code{gated\_rmsnorm\_kernel} launched on \code{torch.cuda.current\_stream()}:
\begin{itemize}
  \item \textbf{Grid / Block:} $\text{grid} = \lceil N / 8 \rceil$, $\text{block} = 128$ threads (4 warps $= 8$ half-warps $= 8$ rows/block).
  \item \textbf{Half-Warp Row Mapping:} \code{lane\_in\_row = threadIdx.x \& 15} ($0..15$), \code{row\_in\_blk = threadIdx.x >> 4} ($0..7$). Each lane owns 8 contiguous elements (\code{col = lane\_in\_row * 8}), so 16 lanes cover one entire $D{=}128$ row with zero shared memory and zero \code{\_\_syncthreads()}.
  \item \textbf{Unconditional Shuffle Safety:} Out-of-range rows (\code{row >= N}) skip memory loads/stores via \code{valid} predicates but still participate in \code{\_\_shfl\_xor\_sync(0xffffffffu, ss, off)} for \code{off} $\in \{8, 4, 2, 1\}$ (bits 0--3 keep every butterfly exchange strictly inside its 16-lane half-warp, avoiding divergent warp masks).
  \item \textbf{Fusion:} Fuses square-sum reduction, \code{rsqrtf}, weight scaling, $\mathrm{SiLU}(z)$, and gating in one kernel --- replacing PyTorch's $\ge 6$ separate global-memory passes.
\end{itemize}

\sect{3. Data Movement, Reuse \& Precision}
\begin{itemize}
  \item \textbf{128-bit Vectorized Access:} Every lane issues one aligned 128-bit \code{bf16x8} load for \code{x} and one for \code{z} (so each half-warp loads one full 256-byte row in two coalesced 128-byte sectors), two 128-bit \code{float4} loads for \code{w} (broadcast from L1 cache across all rows in the block), and one 128-bit \code{bf16x8} store for \code{y}.
  \item \textbf{Zero Intermediate HBM Traffic:} Both \code{xf[0..7]} and \code{zf[0..7]} stay live in FP32 registers across the 4-instruction warp reduction, so \code{x} and \code{z} are each read from HBM exactly once and \code{y} is written once ($3 \cdot 2D = 768$ bytes/row).
  \item \textbf{Precision \& Verification:} All arithmetic (dot product, \code{rsqrtf}, weight multiply, and $\mathrm{SiLU}(z)=z/(1+e^{-z})$) executes in FP32 using \code{\_\_bfloat1622float2} and \code{fmaf}; only the final output rounds to bf16 via \code{\_\_floats2bfloat162\_rn}. Measured error at $N{=}1024$: $1.0\times 10^{-5}$ rel L2 / $2.4\times 10^{-4}$ max rel (limit $10^{-2}/2\times 10^{-2}$). All 16/16 correctness cases pass.
  \item \textbf{Resource Footprint (\code{sm\_89}):} 39 regs/thread, 0 B smem, 0 B stack, 0 spills, 0 barriers.
\end{itemize}

\sect{4. Performance \& Bottleneck Analysis}
\noindent\begin{tabularx}{\textwidth}{@{}lrrr|X@{}}
\toprule
\textbf{Rows $N$} & \textbf{Baseline (ms)} & \textbf{Submission (ms)} & \textbf{Speedup} & \textbf{Eff. Bandwidth (""" + tex_esc(m["short_gpu"]) + r""")} \\
\midrule
""" + "\n".join(rows_tex) + r"""
\midrule
\textbf{Geomean} & --- & --- & \textbf{""" + tex_esc(k["speedup"]) + r"""} & \textbf{""" + tex_esc(m["note_bw"]) + r"""} \\
\bottomrule
\end{tabularx}

\vspace{2.5pt}
\textbf{Final-Shape Probe Notes:} """ + (p1_extra if p1_extra else "Pending L4 run.") + r"""

\vspace{2.5pt}
\textbf{Why It Is Fast \& What Limits It:} Large shapes ($N \ge 65536$) are strictly \textbf{HBM bandwidth-bound}: each row moves $768$ bytes for only $\sim 40$ FP32 FLOPs + 16 \code{expf}. At $N{=}262144$, the kernel reaches $\sim$172 GB/s ($\sim$90\% of RTX 4050 peak DRAM bandwidth), yielding nearly $11\times$ over PyTorch's unfused eager graph. At $N{=}4096$ ($3.15$ MB, fits inside the 24 MB L2 cache), cold-cache timing pays DRAM latency ramp-up plus a compact grid (512 blocks). At $N{=}16$ ($4.1\text{ }\mu\text{s}$), execution is bounded by the GPU \textbf{launch-latency floor}.

\vspace{2pt}
\textbf{Part 2 Integration Note:} \code{Backbone} uses \code{gated\_rmsnorm\_strided\_kernel} ($5{\le}B{<}64$ decode, 39 regs) and \code{gated\_rmsnorm\_strided\_q8\_g128\_kernel} (small-$B$/$T{<}64$ prefill, 39 regs, 0 spills). For $B{\ge}3$ ($B{\cdot}16{\ge}2{\cdot}\text{SMs}, T{\ge}64$) prefill, GatedRMSNorm+FWHT-128+INT8 g128 fuses directly into \code{gdn\_fused\_epilogue.py} ($BT{=}16$); for $B{\le}4$ decode into \code{gdn\_mega\_fp16\_b1\_kernel}; and for $B{\ge}64$ decode into \code{gdn\_mega\_win32\_b64\_kernel}.

\attr{All CUDA C++ kernels (\code{elem\_conv\_kernels.cu}) and dispatch logic (\code{solution.py}) are original work. Uses PyTorch for tensor allocation/stream access and \code{gdnbench.cuda} (\code{load\_cuda}, \code{ptr}, \code{stream}) for compilation and launch.}
\end{document}
"""


def doc_gdn_decode(m: dict) -> str:
    k = m["kern"]["gdn_decode"]
    rows_tex = []
    for r in k["rows"]:
        b = int(r["shape"])
        mb = (b * 6144 * 2 + 2 * b * 16 * 2 + 2 * 16 * 4 + b * 16 * 128 * 2 + 2 * b * 16 * 128 * 128 * 4) / 1e6
        bw = mb / float(r["sub_ms"])
        rows_tex.append(
            f"{b} & {r['base_ms']} & {r['sub_ms']} & {r['speedup']} & {bw:.1f} GB/s ({mb:.2f} MB) \\\\"
        )
    p1_extra = "; ".join(
        f"\\code{{B={tex_esc(row['shape'])}}}: {row['sub_ms']} ms ({row['speedup']}, {row['bw']})"
        for row in m["probe_p1"].get("gdn_decode", [])
    )
    return PREAMBLE + r"""\begin{document}
\hdr{gdn\_decode}{""" + tex_esc(m["status_label"]) + r"""}{Single-Step Gated DeltaNet Recurrence ($H{=}16, D{=}128$) --- \code{my\_submission/gdn\_decode.cu}}{GDN Kernel Challenge $\cdot$ Part 1 Kernel Sheet}

\kpibar{
  \kpi{Geomean Speedup}{""" + tex_esc(k["speedup"]) + r"""} \hfill
  \kpi{Correctness}{""" + tex_esc(k["cases"]) + r""" cases PASS} \hfill
  \kpi{Registers / Spill}{65 regs / 0 spills} \hfill
  \kpi{Shared Memory}{1,584 B} \hfill
  \kpi{State Error}{3.6e-8 rel L2}
}

\sect{1. Computation \& Specialization}
Executes one recurrent Gated DeltaNet step per sequence, updating FP32 \code{state} $[B, 16, 128, 128]$ in place (layout $[b, h, d_k, d_v]$, contiguous along $d_v$) and returning \code{o} $[B, 16, 128]$ bf16. Per head $h$:
\[
\hat{k} = \frac{k}{\|k\|_2+\varepsilon},\;
\hat{q} = \frac{q}{\sqrt{D}(\|q\|_2+\varepsilon)},\;
\alpha = \exp\!\bigl(-e^{A_{\log,h}}\,\mathrm{softplus}(a_h+\Delta_h)\bigr),\;
\beta = \sigma(b_h),
\]
\[
S \leftarrow \alpha S,\qquad
\delta = \beta\,(v - S^\top \hat{k}),\qquad
S \leftarrow S + \hat{k}\delta^\top,\qquad
o = S^\top \hat{q}.
\]
Specialized for $H{=}16$, $C{=}6144$, $D_k{=}D_v{=}128$, bf16 \code{qkv}, and FP32 \code{state} (\code{solution.py} falls back to \code{reference.gdn\_decode} otherwise). Handles arbitrary $B \ge 1$ including odd batches ($B{=}3, 7, 512$).

\sect{2. Parallelism \& Fusion}
Single fused CUDA kernel \code{gdn\_decode\_kernel} on \code{torch.cuda.current\_stream()}:
\begin{itemize}
  \item \textbf{Grid / Block:} $\text{grid} = (B \cdot 16 \cdot 4)$, $\text{block} = 128$ threads (4 warps). Splitting each $(b, h)$ head into \code{v\_tile} $\in \{0,1,2,3\}$ (32 value columns/block) launches 64 blocks at $B{=}1$ (3.2 blocks/SM on 20-SM 4050; 1.1 wave on 58-SM L4), keeping latency hidden across all batch sizes without atomic reductions.
  \item \textbf{2D Thread Tile:} Inside a 32-column tile, 128 threads map to \code{ky = tid >> 3} (16 row groups) $\times$ \code{vx = lane \& 7} (8 \code{float4} lanes $= 32$ contiguous columns). Each thread owns 8 rows of 4 columns (\code{k\_idx = ky + r*16}, $r=0..7$), so the entire $[128, 32]$ state sub-matrix ($16\text{ KB}$) lives in registers (\code{float4 rS[8]}).
  \item \textbf{Fusion:} Fuses L2-norm of \code{q} and \code{k}, softplus/decay $\alpha$ and sigmoid $\beta$ scalars (thread 0), state decay, $S^\top\hat{k}$, delta update, state write-back, and output projection $S^\top\hat{q}$ in a single launch.
\end{itemize}

\sect{3. Data Movement, Reuse \& Precision}
\begin{itemize}
  \item \textbf{Single State Read + Write:} Because \code{S} is $D_v$-contiguous, every \code{float4} load/store is 128-bit aligned and coalesced across the 8 \code{vx} lanes ($32\text{ floats} = 128\text{ B}$ exact cache line!). \code{rS[0..7]} stays completely resident in registers between Pass 1 ($S^\top\hat{k}$) and Pass 2 ($S + \hat{k}\delta^\top$, $S^\top\hat{q}$), cutting state HBM traffic from $4\times$ to the theoretical minimum $2\times$ (read once, write once).
  \item \textbf{Shared Memory (1,584 B):} Holds \code{s\_q[128]}, \code{s\_k[128]}, warp norm sums \code{s\_q\_ws[4]/s\_k\_ws[4]}, scalar \code{s\_decay/s\_beta}, and \code{s\_red[4][8]} (\code{float4}) for the 4-warp cross-\code{ky} reduction. Within each warp, \code{shfl\_xor4} masks 16 and 8 reduce 4 rows before writing \code{s\_red}.
  \item \textbf{Vectorized QKV/Out:} \code{v} uses one 64-bit \code{uint2} load (4 bf16s); \code{o} is written by threads \code{tid < 8} via one 64-bit \code{uint2} store after reducing \code{o\_part}.
  \item \textbf{Precision \& Verification:} Entire recurrence and state update stay exact FP32 (\code{fmaf}, \code{expf}, \code{log1pf}, \code{rsqrtf}), with \code{qkv} upcast once on load and \code{o} rounded via \code{\_\_floats2bfloat162\_rn}. Measured error at $B{=}64$: \code{o} $1.5\times 10^{-5}/5.2\times 10^{-4}$, \code{state} $3.6\times 10^{-8}/1.1\times 10^{-7}$ (tight limit $10^{-3}/2\times 10^{-3}$). Uses 65 regs/thread, 1,584 B smem, 1 barrier, 0 spills.
\end{itemize}

\sect{4. Performance \& Bottleneck Analysis}
\noindent\begin{tabularx}{\textwidth}{@{}lrrr|X@{}}
\toprule
\textbf{Batch Size $B$} & \textbf{Baseline (ms)} & \textbf{Submission (ms)} & \textbf{Speedup} & \textbf{Eff. Bandwidth (""" + tex_esc(m["short_gpu"]) + r""")} \\
\midrule
""" + "\n".join(rows_tex) + r"""
\midrule
\textbf{Geomean} & --- & --- & \textbf{""" + tex_esc(k["speedup"]) + r"""} & \textbf{""" + tex_esc(m["note_bw"]) + r"""} \\
\bottomrule
\end{tabularx}

\vspace{2.5pt}
\textbf{Final-Shape Probe Notes:} """ + (p1_extra if p1_extra else "Pending L4 run.") + r"""

\vspace{2.5pt}
\textbf{Why It Is Fast \& What Limits It:} For $B \ge 32$, each sequence reads+writes $2 \times 16 \times 128^2 \times 4 = 2.10\text{ MB}$ of FP32 state ($\sim 160\text{--}172\text{ GB/s}$ sustained, $\approx 89\%$ of RTX 4050 peak DRAM bandwidth). Because each state element undergoes only 3 FMAs per 8 bytes transferred ($0.75$ FLOPs/byte), the kernel is strictly \textbf{state-bandwidth bound}. At $B{=}1$, the 2.10 MB state fits inside the 24 MB L2 cache, leaving latency bound by block scheduling and L2 round-trip.

\vspace{2pt}
\textbf{Part 2 Integration Note:} Inside \code{Backbone}, \code{gdn\_mega\_fp16\_b1\_kernel} (165 regs, 5,928 B smem, 0 spills) fuses Conv1D+SiLU, FP16 GDN, GatedRMSNorm, and FWHT-128 for $B{\le}4$; \code{gdn\_decode\_strided\_fp16\_kernel} (64 regs, 1,584 B smem, 0 spills) runs at $5{\le}B{<}64$; and \code{gdn\_mega\_win32\_b64\_kernel} (72 regs, 10,428 B smem, 0 spills; $W{=}32$ RO FP16 $S_0$, \code{\_\_ldcs}/\code{\_\_stcs} hints, INT8 g128 output) runs at $B{\ge}64$.

\attr{All CUDA C++ kernels (\code{gdn\_decode.cu}) and dispatch logic (\code{solution.py}) are original work. Uses PyTorch for tensor allocation/stream access and \code{gdnbench.cuda} (\code{load\_cuda}, \code{ptr}, \code{stream}) for compilation and launch.}
\end{document}
"""


def doc_gdn_prefill(m: dict) -> str:
    k = m["kern"]["gdn_prefill"]
    notes_map = {
        "1x4096": "32 blocks ($BV{=}64$); $NT{=}64$ chunks",
        "4x2048": "128 blocks ($BV{=}64$); $NT{=}32$ chunks",
        "1x16384": "64 blocks ($BV{=}32$)" if m["is_l4"] else "32 blocks ($BV{=}64$); 64 w/ $BV{=}32$ on L4",
    }
    rows_tex = "\n".join(
        f"{tex_esc(r['shape'])} & {r['base_ms']} & {r['sub_ms']} & {r['speedup']} & {notes_map.get(r['shape'], '')} \\\\"
        for r in k["rows"]
    )
    p1_64 = m["gdn_pf_64x512_ms"]
    return PREAMBLE + r"""\begin{document}
\hdr{gdn\_prefill}{""" + tex_esc(m["status_label"]) + r"""}{Adaptive Chunkwise WY Gated DeltaNet ($BT{=}32/64, H{=}16, D{=}128$) --- \code{gdn\_prefill.py} + \code{solve\_tril.cu}}{GDN Kernel Challenge $\cdot$ Part 1 Kernel Sheet}

\kpibar{
  \kpi{Geomean Speedup}{""" + tex_esc(k["speedup"]) + r"""} \hfill
  \kpi{Correctness}{""" + tex_esc(k["cases"]) + r""" cases PASS} \hfill
  \kpi{64$\times$512 Check}{8/8 slices PASS} \hfill
  \kpi{solve\_tril\_64/32}{40 regs / 20.9 KB} \hfill
  \kpi{Dispatch}{BT=32/64, BV=32/64}
}

\sect{1. Computation \& Specialization}
Computes the exact causal Gated DeltaNet recurrence from $S_0{=}0$ over sequence length $T$ using adaptive chunkwise WY chunks ($BT{=}32, ns{=}2$ when $BV{=}64, T{\ge}512, B{\cdot}16{\cdot}2{\ge}2{\cdot}\text{SMs}$; else $BT{=}64, ns{=}1$). Inputs: \code{qkv} $[B,T,6144]$ bf16, \code{a, b} $[B,T,16]$ bf16, \code{A\_log, dt\_bias} $[16]$ fp32. Outputs: \code{o} $[B,T,16,128]$ bf16 and final \code{state} $[B,16,128,128]$ fp32 (optional \code{S\_out} buffer in \code{gdn\_prefill\_fast} for direct static workspace writes in Part 2). Specialized for $H{=}16, D{=}128, C{=}6144$ (\code{solution.py} dispatches to \code{reference.gdn\_prefill} otherwise); handles arbitrary $B \ge 1, T \ge 1$ (including $T{=}1, 37, 64, 1000, 16384$).

\sect{2. Three-Stage Pipeline, Parallelism \& Fusion}
Launched sequentially on \code{torch.cuda.current\_stream()} with zero host-device syncs:
\begin{enumerate}[leftmargin=1.4em,topsep=1pt,itemsep=1.2pt,parsep=0pt]
  \item \textbf{Stage 1 --- \code{\_gdn\_kkt\_kernel} (Triton, \code{nw=2, ns=2}):} Grid $(NT, B\cdot H)$ where $NT=\lceil T/BT \rceil$. Fuses per-chunk gate $g$, $\beta=\sigma(b)$, prefix sum \code{gc = cumsum(g) * log2(e)} (base-2 log units for single-instruction \code{exp2}), L2-normalized $\hat{k}$, and strictly-lower KKT matrix $A_{ij} = \beta_i (\hat{k}_i^\top \hat{k}_j) 2^{gc_i - gc_j}$ ($i>j$).
  \item \textbf{Stage 2 --- \code{solve\_tril\_64/32\_bf16\_launch} (CUDA C++, \code{solve\_tril.cu}):} Grid $(B\cdot H\cdot NT)$, block 128 (4 warps). Inverts $(I + \mathrm{tril}(A,-1))$ in place in exact FP32 inside shared memory (\code{sL[64][65]} + \code{sT[32][33]} = 20,864 B, padded to avoid bank conflicts): parallel $16{\times}16$ diagonal block inversions followed by $16{\times}16 \to 32{\times}32$ (and $32{\times}32 \to 64{\times}64$ for $BT{=}64$) register-tiled merges, storing back to bf16 via 128-bit \code{bf16x8}.
  \item \textbf{Stage 3 --- \code{\_gdn\_scan\_out\_kernel} (Triton, \code{nw=4}):} Grid $(B\cdot H, D/BV)$ with \textbf{SM-aware dynamic dispatch}: $BV{=}32$ when $B\cdot 16\cdot 2 < \text{num\_sms}$ (doubles $1{\times}16384$ from 32 to 64 blocks on the 58-SM L4), else $BV{=}64$; and $BT{=}32, ns{=}2$ (47.7 KB smem = 2 CTAs/SM, 86 spills vs 128) when $BV{=}64, T{\ge}512, B{\cdot}16{\cdot}2{\ge}2{\cdot}\text{SMs}$ (e.g. $4{\times}2048$ and $64{\times}512$ on both 4050 and L4). Each block loops over $cid_t=0..NT{-}1$, keeping $S\;[128,BV]$ FP32 resident in registers and fusing WY rhs $(w,u)$, $v_n = u - w S$, output $o_c$, and state update via \code{acc=} dot fusion.
\end{enumerate}

\sect{3. Data Movement, Reuse \& Precision}
\begin{itemize}
  \item \textbf{Zero Intermediate $u, w, S_{\text{chunks}}$ HBM Traffic:} Only the compact per-chunk $[64,64]$ bf16 $A/M$ matrix and $[64]$ fp32 \code{gc, beta} vectors touch HBM between stages. Large $u, w$ tensors and per-chunk $[128,128]$ states never leave registers/shared memory.
  \item \textbf{Base-2 Log Domain:} Pre-multiplying \code{gc} by $\log_2 e$ converts every decay factor inside Stage 1 and Stage 3 into hardware single-instruction \code{tl.math.exp2}.
  \item \textbf{Tensor Cores + Exact FP32 Accumulators:} All chunkwise matmuls (\code{kk}, \code{w}, \code{u}, \code{wS}, \code{qk}, \code{qS}, \code{attn\,vn}, \code{kd\^{}T vn}) run on BF16 Tensor Cores (\code{tl.dot(..., out\_dtype=tl.float32)}); recurrent state $S$, prefix decay \code{gc}, and \code{solve\_tril} run in FP32. Stage 2 uses 40 regs, 20,864 B smem, 64 B stack, 0 spills.
  \item \textbf{Correctness Margins:} Standard 10/10 cases pass. Standalone $64{\times}512$ (checked against 8-batch reference chunks): """ + tex_esc(m["gdn_pf_64x512_err"]) + r""" (limits $1.5\times 10^{-2}/3.0\times 10^{-2}$ for $o$, $1.5\times 10^{-2}/2.5\times 10^{-2}$ for $S$). Forced $BV{=}32$ test passes all \code{CHECK\_SHAPES}, $1{\times}16384$ ($4.83\times 10^{-3}/7.25\times 10^{-3}$), and real activations.
\end{itemize}

\sect{4. Performance \& Bottleneck Analysis}
\noindent\begin{tabularx}{\textwidth}{@{}lrrr|X@{}}
\toprule
\textbf{Shape ($B\times T$)} & \textbf{Baseline (ms)} & \textbf{Submission (ms)} & \textbf{Speedup} & \textbf{Notes / SM Utilization} \\
\midrule
""" + rows_tex + r"""
\midrule
$64\times 512$ (probe) & --- & """ + tex_esc(p1_64) + r""" & --- & 2,048 blocks ($BV{=}64$); 8/8 slices PASS \\
\textbf{Geomean} & --- & --- & \textbf{""" + tex_esc(k["speedup"]) + r"""} & """ + tex_esc(m["short_gpu"]) + r""" \\
\bottomrule
\end{tabularx}

\vspace{2.5pt}
\textbf{Why It Is Fast \& What Limits It:} Replacing the sequential token-by-token Python recurrence with $BT{=}64$ BF16 Tensor Core chunking plus fused state scan eliminates $64\times$ sequential dependency depth and intermediate state writes, delivering $\sim 15\times$ speedup. Current latency is dominated by Stage 3's sequential $NT$-step loop over \code{cid\_t}, which is bounded by BF16 Tensor Core throughput, FP32 \code{exp2}/\code{rsqrt} SFU ops on $q/k$ renormalization, and live register pressure from keeping $S$ resident across 7 \code{tl.dot} calls per chunk.

\attr{All Triton kernels (\code{gdn\_prefill.py}) and CUDA C++ triangular-inversion kernels (\code{solve\_tril.cu}) are original work. Implements the standard chunkwise WY DeltaNet formulation using PyTorch, Triton, and \code{gdnbench.cuda} (\code{load\_cuda}, \code{ptr}, \code{stream}).}
\end{document}
"""


def doc_backbone(m: dict) -> str:
    e2e_tex = _table_rows(m["e2e_rows"], ["scenario", "base_ms", "sub_ms", "speedup"])
    p2_tex = _table_rows(m["probe_p2"], ["scenario", "base_ms", "sub_ms", "speedup", "vram"])
    long_tex = _table_rows(m["long_rows"], ["name", "top1", "miss", "kl"])
    return PREAMBLE + r"""\begin{document}
\fontsize{7.25}{8.55}\selectfont
\renewcommand{\arraystretch}{1.01}
\setlength{\parskip}{0.9pt}
\sloppy
\hdr{Backbone}{""" + tex_esc(m["status_label"]) + r"""}{End-to-End Qwen3.5-0.8B (\code{H\_128 + W8g128 + FusedGDN + SageAttn2 + W6-LM + dp4a-KV + MegaGDN}) --- \code{my\_submission/backbone.py}}{GDN Kernel Challenge $\cdot$ Part 2 Pipeline Sheet}

\kpibar{
  \kpi{E2E Geomean}{""" + tex_esc(m["e2e_speedup"]) + r"""} \hfill
  \kpi{Dev Top-1 (1,712)}{""" + tex_esc(m["e2e_top1"]) + r""" (""" + tex_esc(m["e2e_miss"]) + r""")} \hfill
  \kpi{Dev KL Mean}{""" + tex_esc(m["e2e_kl"]) + r"""} \hfill
  \kpi{Init $\Delta$VRAM}{+937 MiB (no embed clone)} \hfill
  \kpi{Graph Capture}{Decode (0 syncs)}
}

\sect{1. Model, Rotation \& Precision Design}
Executes the full 24-layer \code{Qwen/Qwen3.5-0.8B} text model (18 Gated DeltaNet + 6 full-attention layers at $\{3,7,11,15,19,23\}$; hidden $1024$, MLP $3584$, vocab $248{,}320$, NeoX partial RoPE on 64/256 head dims, zero-centered RMSNorm $1{+}w$ except GDN \code{gated\_rmsnorm} which uses $w$).
\begin{itemize}
  \item \textbf{Block-128 Hadamard Rotation ($H_{128}$) + Quantized Weights (Non-Mutating):} In \code{\_\_init\_\_}, constructs normalized Sylvester Walsh-Hadamard $H_{128}$ ($H_{128}^\top{=}H_{128}$, $H_{128}^2{=}I$), right-multiplies packed body weights (\code{qkv+z} $8192{\times}1024$, attn \code{q+k+v} $5120{\times}1024$, MLP \code{gate+up} $7168{\times}1024$, \code{out}/\code{o}/\code{down}) blockwise in FP32, and quantizes to symmetric INT8 group-128 + FP32 scales (\code{\_rotate\_and\_quantize\_i8\_g128}, 16{,}384 rows/chunk). Producers fuse zero-smem/zero-HBM register butterfly FWHT-128 (\code{fwht\_128\_warp} / \code{fwht\_128\_halfwarp}); final pre-\code{lm\_head} norm stays unrotated. Incoming \code{weights} are never mutated; \code{embed\_tokens.weight} ($509\text{ MB}$) is referenced directly (never cloned).
  \item \textbf{Protected Components \& W6g128 LM Head:} Rotated GDN scalar gates \code{in\_proj\_b/a} stay exact BF16 (\code{w\_ba} $[32,1024]$). LM head uses coarse-to-fine exact BF16 reranking against unrotated \code{self.embed} (\code{lm\_rerank\_bf16\_1pass\_launch} for $B{\ge}8$: 1-pass smem-cached 15.5 KB/chunk, $-50\%$ logits HBM reads; 2-pass \code{lm\_rerank\_bf16\_launch} for $B{<}8$): for $B{\le}2$, \code{fwht\_1024\_copy\_launch} feeds a rotated 4+2 split symmetric W6g128 LM copy (\code{lo4} $[V,512]$, \code{hi2} $[V,256]$, biased $+31$, FP16 scale; 194.7 MB) with \code{margin=2.5}; for $B{>}2$, W8g128 LM runs with \code{margin=1.0}.
  \item \textbf{State Compression:} For $B{<}64$, SSM state is FP16 ($[B,16,128,128]$, read+write FP32 math). For $B{\ge}64$, SSM state uses \textbf{$W{=}32$ window-unrolled read-only FP16 $S_0$} in contiguous $[18,B,\dots]$ allocations (\code{\_win\_s0/k/u\_all} fp16 + \code{\_win\_g\_all} fp32 + \code{win\_pos} int32), cutting $S_0$ traffic by $33.3\%$ ($906{\to}604\text{ MB/step}$ zero-write on steps $0..30$). KV cache uses group-64 symmetric INT8 ($[B,2,\text{max\_len},256]$ int8 + $[B,2,\text{max\_len},4]$ bf16 scales). Supports $B{\in}[1,64]$, $T{\in}[1,4096]$, decode ${\le}256$, and clean workspace switching.
\end{itemize}

\sect{2. Prefill \& Decode Execution Architecture}
All work executes on \code{torch.cuda.current\_stream()} with zero host-device syncs inside \code{prefill()} or \code{decode()}:
\begin{itemize}
  \item \textbf{Prefill (\code{quant\_gemm.py} + \code{gdn\_fused\_epilogue.py} + \code{sage\_attn.py}):} Aliases scratch (\code{packed\_flat}, \code{act\_q\_flat}, \code{act\_sc\_flat}); chunks when $B{\cdot}T{>}32768$. When $T{\ge}64$ and $B{\cdot}16{\ge}2{\cdot}\text{SMs}$, Backbone-only \code{gdn\_prefill\_fused\_gated\_q8} ($BT{=}16, BV{=}64$ 2-half head CTA, \code{nw=4, ns=2}, 33.6 KB smem = 2 CTAs/SM on \code{sm\_89}) fuses GDN scan, BF16-rounded GatedRMSNorm, Sylvester $H_{64}$ decomposition of $H_{128}$ (8 KB \code{h64\_sign\_bf}), and INT8 g128 quant --- eliminating the 134 MB \code{o\_gdn} round-trip and shrinking $A$ from 67 to 16.8 MB ($-304$ MB peak VRAM at $8{\times}4096$, $1.62\times$ faster vs unfused $BT{=}64$). Norms/gates (\code{rmsnorm\_1024\_q8\_g128}, \code{attn\_gate\_epilogue\_q8\_g128}, small-$B$ \code{gated\_rmsnorm\_strided\_q8\_g128}) fuse op+FWHT-128+INT8 g128 for Triton \code{w8a8\_g128\_gemm} ($BK{=}128$; $64{\times}128$/$128{\times}64$ prefill; $64{\times}64$/$32{\times}32$ $M{\le}64$; $64{\times}32$ LM); \code{w\_out}/\code{w\_o}/\code{w\_down} set \code{ADD\_RES=True} to fold bit-exact BF16-rounded residual add into \code{h} ($-64$ MB VRAM, 47 read-only norms). MLP uses \code{w8a8\_g128\_mlp\_swiglu\_h128\_q8} ($32{\times}128$ $M{\le}64$; $64{\times}128$ prefill) with \code{h128\_sign\_bf}. For $T{\ge}128$, \code{attn\_prep\_prefill\_sage\_kernel<16>} (64 regs, 0 spills, 0 smem) + \code{attn\_sage\_reduce\_kv\_stats} (46 regs, 0 spills) feed \textbf{SageAttention2} ($128{\times}64,nw{=}8,ns{=}2$; $T{<}128$ falls back to BF16 SDPA). LM head runs on last token only.
  \item \textbf{Decode (Static Workspace + CUDA Graph):} Warms step 1, captures \code{CUDAGraph} on step 2, replays via GPU \code{pos\_buf}. For $B{\le}4$, \code{w8g128\_qkvz\_ba\_a16\_kernel} (0 spills; 48/56 regs, extra 1-row/warp BF16 blocks) fuses \code{w\_qkvz} (INT8 g128) + \code{w\_ba} (exact BF16) into 1 launch ($-18$ launches/step, bit-exact 0.0, $1.04$--$1.16\times$); remaining body GEMMs use streaming-\code{\_\_ldcs} per-group-scaled \code{w8g128\_gemm\_a16} (8 warps/48 regs at $B{=}1$, 4 warps at $B{=}2..4$, 0 spills, 180.1 GB/s), Triton \code{w8a16} ($5{\le}B{<}64$), or \code{w8a8\_g128} + fused MLP ($B{\ge}64$). LM head uses \code{w6a16\_g128\_lm\_gemv} ($B{\le}2$, 185.5 GB/s), W8g128 ($3{\le}B{<}64$), or \code{w8a8} ($B{\ge}64$). At $B{\le}4$, the 3-stage \code{gdn\_mega\_fp16\_b1\_kernel} (128 threads, 165 regs, 5,928 B smem, 0 spills) fuses Conv1D+SiLU, in-place FP16 GDN, BF16-rounded GatedRMSNorm, and FWHT-128 ($-36$ launches/step, $1.15\times$ cold-L2 at $B{=}1$); $5{\le}B{<}64$ uses the 3 separate kernels; $B{\ge}64$ uses the 4-stage \code{gdn\_mega\_win32\_b64\_kernel} (72 regs, 10,428 B smem, 0 spills, \code{\_\_ldcs}/\code{\_\_stcs} hints, INT8 g128) + persistent-256 \code{gdn\_win32\_flush\_all18}. Attention runs \code{attn\_prep\_decode\_q8} + Split-KV \code{attn\_decode\_gqa\_gated\_q8} (\code{\_\_dp4a} $Q{\cdot}K$, \code{\_\_byte\_perm} \code{V}, \code{\_\_ldcs} KV, \code{TILE=16/8}, 0 spills, SM-aware \code{num\_splits}).
\end{itemize}

\sect{3. Accuracy Verification \& Measured Speedups (""" + tex_esc(m["short_gpu"]) + r""")}
\noindent\begin{minipage}[t]{0.49\textwidth}
\textbf{\small Standard \code{evaluate.py} Scenarios} (geomean \textbf{""" + tex_esc(m["e2e_speedup"]) + r"""})\\
\begin{tabular}{@{}lrrr@{}}
\toprule
\textbf{Scenario} & \textbf{Base ms} & \textbf{Sub ms} & \textbf{Speedup} \\
\midrule
""" + e2e_tex + r"""
\bottomrule
\end{tabular}
\end{minipage}\hfill
\begin{minipage}[t]{0.49\textwidth}
\textbf{\small Long-Context Drift Check} (FP16 SSM + INT8 KV)\\
\begin{tabular}{@{}lrrr@{}}
\toprule
\textbf{Config} & \textbf{Top-1} & \textbf{Miss} & \textbf{KL mean} \\
\midrule
""" + long_tex + r"""
\bottomrule
\end{tabular}
\end{minipage}

\vspace{2.5pt}
\textbf{\small Final Scoring Shape Probe} (standalone \code{Backbone}, 32 decode steps timed together)\\
\noindent\begin{tabularx}{\textwidth}{@{}lrrr|X@{}}
\toprule
\textbf{Scenario} & \textbf{Base ms} & \textbf{Sub ms} & \textbf{Speedup} & \textbf{Peak Alloc VRAM} \\
\midrule
""" + p2_tex + r"""
\bottomrule
\end{tabularx}
{\scriptsize\color{muted}Dev (\code{dev\_test\_set.json}): tie-aware top-1 \textbf{""" + tex_esc(m["e2e_top1"]) + r"""} (strict """ + tex_esc(m["e2e_strict"]) + r""", """ + tex_esc(m["e2e_miss"]) + r"""), KL mean """ + tex_esc(m["e2e_kl"]) + r""". OOS check: """ + tex_esc(m["oos_summary"]) + r""".}

\sect{4. Current Bottlenecks}
\begin{itemize}
  \item \textbf{Prefill (\code{prefill\_b8\_t4096}, 1147.6 ms probe / 1124.8 ms gate):} Body \code{w8a8\_g128\_gemm} w/ fused \code{ADD\_RES} (452.3 ms non-MLP) plus fused MLP SwiGLU+$H_{128}$ ($\sim$303 ms) and \code{sage2\_attn\_kernel} ($\sim$73.5 ms), fused $BT{=}16$ \code{gdn\_prefill\_fused\_gated\_q8} ($\sim$124 ms, $-77$ ms vs unfused $BT{=}64$), \code{conv1d\_prefill\_strided} (85.2 ms, 197.2 GB/s phys), \code{rmsnorm\_1024\_q8\_g128} (33.6 ms), and fused \code{attn\_prep\_prefill\_sage} (13.7 ms \code{misc}).
  \item \textbf{Small-Batch Decode (\code{decode\_b1\_ctx4096}, 4.43 ms/step):} GEMV DRAM weight-bandwidth bound: \code{\_\_ldcs} \code{w8g128\_gemm\_a16} (78 calls, 2.35 ms) + \code{misc} (2.65 ms: 18 fused \code{w8g128\_qkvz\_ba\_a16} + W6g128 LM head at 185.5 GB/s + 3-stage \code{gdn\_mega\_fp16\_b1} + \code{TILE=8} \code{\_\_dp4a}/\code{\_\_byte\_perm} INT8 KV attention), norms/SwiGLU (0.68 ms eager), \code{lm\_rerank} (0.014 ms).
  \item \textbf{Large-Batch Decode (\code{decode\_b64\_ctx1024}, 12.99 ms/step):} \code{misc} (6.61 ms: 4-stage \code{gdn\_mega\_win32\_b64} + persistent-256 \code{flush\_all18} + 56-CTA fused MLP + \code{TILE=16} \code{\_\_dp4a}/\code{\_\_byte\_perm} \code{\_\_ldcs} KV attention + 1-pass rerank), \code{w8a8} body (2.40 ms + 0.16 ms \code{w\_o}), W8A8 LM head (1.61 ms), norms (0.26 ms), \code{w\_ba} (0.22 ms).
\end{itemize}

\attr{All CUDA C++ kernels (\code{backbone\_kernels.cu}), Triton GEMMs (\code{quant\_gemm.py}), fused GDN prefill epilogue (\code{gdn\_fused\_epilogue.py}), SageAttention2 (\code{sage\_attn.py}), and orchestration (\code{backbone.py}) are original work. Implements standard Walsh-Hadamard rotation and SageAttention2 smoothing concepts using PyTorch (\code{F.embedding}, BF16 SDPA fallback, \code{torch.mm}, \code{CUDAGraph}), Triton, and \code{gdnbench.cuda}.}
\end{document}
"""


DOCS = {
    "conv1d_prefill": doc_conv1d_prefill,
    "conv1d_decode": doc_conv1d_decode,
    "gated_rmsnorm": doc_gated_rmsnorm,
    "gdn_decode": doc_gdn_decode,
    "gdn_prefill": doc_gdn_prefill,
    "backbone": doc_backbone,
}


def check_page_count(pdf_path: str) -> int:
    out = subprocess.check_output(["pdfinfo", pdf_path], text=True)
    m = re.search(r"^Pages:\s+(\d+)", out, flags=re.MULTILINE)
    if not m:
        raise RuntimeError(f"Could not read page count from pdfinfo {pdf_path}")
    return int(m.group(1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-json", default=None, help="Path to evaluate.py score JSON (default: my_submission/score.json)")
    ap.add_argument("--probe-json", default=None, help="Path to probe JSON (default: local_4050_probe_final.json)")
    ap.add_argument("--only", default=None, help="Comma-separated subset of doc names to build")
    a = ap.parse_args()

    tectonic = find_tectonic()
    metrics = load_metrics(a.eval_json, a.probe_json)
    os.makedirs(DOCS_DIR, exist_ok=True)
    targets = [x.strip() for x in a.only.split(",")] if a.only else list(DOCS.keys())

    failed = []
    with tempfile.TemporaryDirectory(prefix="gdn_docs_") as tmp:
        for name in targets:
            tex_src = DOCS[name](metrics)
            tex_path = os.path.join(tmp, f"{name}.tex")
            with open(tex_path, "w", encoding="utf-8") as f:
                f.write(tex_src)
            cmd = [tectonic, "--outdir", DOCS_DIR, tex_path]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                print(f"FAIL compiling {name}.tex:\n{res.stdout}\n{res.stderr}", file=sys.stderr)
                sys.exit(res.returncode)
            pdf_path = os.path.join(DOCS_DIR, f"{name}.pdf")
            pages = check_page_count(pdf_path)
            size_kb = os.path.getsize(pdf_path) / 1024.0
            status = "OK" if pages == 1 else "OVERFLOW"
            print(f"[{status}] {name}.pdf  pages={pages}  size={size_kb:.1f} KB")
            if pages != 1:
                failed.append((name, pages))
    if failed:
        raise RuntimeError(f"Exceeded 1-page hard limit: {failed}")


if __name__ == "__main__":
    main()
