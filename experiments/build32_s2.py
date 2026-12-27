"""Build Stage 32 Step 2 candidates: batched W5g64 and W4g64 LM heads (B>=32) with cap."""
from pathlib import Path
import shutil
import sys

ROOT = Path("experiments/.build/s32")


def build(tag: str):
    # tag format: base_lm{5|4}[_c{512|256|128}][_m{val}]
    use_w4_b = "lm4b" in tag
    use_w5_b = "lm5b" in tag
    assert use_w4_b or use_w5_b
    cap = 256 if "_c256" in tag else (128 if "_c128" in tag else 512)
    if "_m75" in tag:
        margin = 7.5
    elif "_m95" in tag:
        margin = 9.5
    elif "_m12" in tag:
        margin = 12.0
    elif "_m16" in tag:
        margin = 16.0
    else:
        margin = 16.0 if use_w4_b else 12.0

    src_dir = ROOT / "w8qd_w4"
    dest = ROOT / tag
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    for f in src_dir.iterdir():
        if f.suffix in (".py", ".cu"):
            shutil.copyfile(f, dest / f.name)
    shutil.copyfile("experiments/batched_lm32.py", dest / "batched_lm32.py")

    p = dest / "backbone.py"
    s = p.read_text()

    def sub(x, y, n=1):
        nonlocal s
        assert s.count(x) == n, (tag, x, s.count(x))
        s = s.replace(x, y)

    sub(
        "from sage_attn import sage_attn_prefill_gqa",
        "from sage_attn import sage_attn_prefill_gqa\n"
        "from batched_lm32 import quantize_eo_i8_g64, w4g64_a8g64_gemm, w5g64_a8g64_gemm",
    )
    # Allocate histogram/counter and eo buffers for B >= 32 (and hist/gcnt for B <= 2).
    sub(
        "        self.lm_hist = torch.empty((B, 256), device=dev, dtype=torch.int32) if B <= 2 else None\n"
        "        self.lm_gcnt = torch.empty((B,), device=dev, dtype=torch.int32) if B <= 2 else None",
        "        use_cap = (B <= 2) or (B >= 32)\n"
        "        self.lm_hist = torch.empty((B, 256), device=dev, dtype=torch.int32) if use_cap else None\n"
        "        self.lm_gcnt = torch.empty((B,), device=dev, dtype=torch.int32) if use_cap else None\n"
        "        self.lm_qe = torch.empty((B, d.hidden // 2), device=dev, dtype=torch.int8) if B >= 32 else None\n"
        "        self.lm_qo = torch.empty((B, d.hidden // 2), device=dev, dtype=torch.int8) if B >= 32 else None\n"
        "        self.lm_a_sc = torch.empty((B, d.hidden // 64), device=dev, dtype=torch.float32) if B >= 32 else None\n"
        "        self.lm_a_sx = torch.empty((B, d.hidden // 64), device=dev, dtype=torch.int32) if B >= 32 else None",
    )
    sub(
        "        self.lm_hist = None\n        self.lm_gcnt = None",
        "        self.lm_hist = None\n        self.lm_gcnt = None\n"
        "        self.lm_qe = None\n        self.lm_qo = None\n        self.lm_a_sc = None\n        self.lm_a_sx = None",
        n=2,
    )

    if use_w4_b:
        batch_call = (
            "            _check(_bk_lib.fwht_1024_copy_launch(ptr({inp}), ptr(self.lm_x_rot), ctypes.c_int(B), s), \"fwht_1024_copy_launch\")\n"
            "            quantize_eo_i8_g64(self.lm_x_rot, self.lm_qe, self.lm_qo, self.lm_a_sc, self.lm_a_sx, True)\n"
            "            bm, bn, nw, ns = (64, 128, 4, 2) if B >= 64 else (32, 128, 8, 3)\n"
            "            w4g64_a8g64_gemm(self.lm_qe, self.lm_qo, self.lm_a_sc, self.lm_a_sx, self.lm4, self.sc4, {out}, bm, bn, nw, ns, True)\n"
            f"            lm_margin = {margin}\n"
        )
    else:
        batch_call = (
            "            _check(_bk_lib.fwht_1024_copy_launch(ptr({inp}), ptr(self.lm_x_rot), ctypes.c_int(B), s), \"fwht_1024_copy_launch\")\n"
            "            quantize_eo_i8_g64(self.lm_x_rot, self.lm_qe, self.lm_qo, self.lm_a_sc, self.lm_a_sx, True)\n"
            "            bm, bn, nw, ns = (64, 128, 4, 2) if B >= 64 else (32, 128, 8, 3)\n"
            "            w5g64_a8g64_gemm(self.lm_qe, self.lm_qo, self.lm_a_sc, self.lm_a_sx, self.lm_w5_lo4, self.lm_w5_hi1, self.lm_w5_sc, {out}, bm, bn, nw, ns, True)\n"
            f"            lm_margin = {margin}\n"
        )

    # Patch prefill LM head branch
    sub(
        "        if B >= 64:\n"
        "            w8a8_g128_gemm(self.lm_act_q, self.lm_act_sc, self.lm_q, self.lm_sc, logits)\n"
        "            lm_margin = 3.5",
        "        if B >= 32:\n" + batch_call.format(inp="norm_last", out="logits").rstrip("\n"),
    )
    sub(
        "        if B <= 2 and (d.vocab & 7) == 0:\n"
        "            _check(\n"
        "                _w5_lib.rerank_hist_cap_launch(\n"
        "                    ptr(norm_last), ptr(self.embed), ptr(self.lm_chunk_max), ptr(self.lm_hist),\n"
        "                    ptr(self.lm_gcnt), ptr(logits), ctypes.c_int(B), ctypes.c_int(d.vocab),\n"
        "                    ctypes.c_float(lm_margin), ctypes.c_int(512), s,\n"
        "                ),",
        "        if (B <= 2 or B >= 32) and (d.vocab & 7) == 0:\n"
        f"            _cap = 512 if B <= 2 else {cap}\n"
        "            _check(\n"
        "                _w5_lib.rerank_hist_cap_launch(\n"
        "                    ptr(norm_last), ptr(self.embed), ptr(self.lm_chunk_max), ptr(self.lm_hist),\n"
        "                    ptr(self.lm_gcnt), ptr(logits), ctypes.c_int(B), ctypes.c_int(d.vocab),\n"
        "                    ctypes.c_float(lm_margin), ctypes.c_int(_cap), s,\n"
        "                ),",
    )

    # Patch decode LM head branch
    sub(
        "        if B >= 64:\n"
        "            w8a8_g128_gemm(self.lm_act_q, self.lm_act_sc, self.lm_q, self.lm_sc, self.decode_logits_buf)\n"
        "            lm_margin = 3.5",
        "        if B >= 32:\n" + batch_call.format(inp="norm_buf", out="self.decode_logits_buf").rstrip("\n"),
    )
    sub(
        "        if B <= 2 and (d.vocab & 7) == 0:\n"
        "            _check(\n"
        "                _w5_lib.rerank_hist_cap_launch(\n"
        "                    ptr(norm_buf), ptr(self.embed), ptr(self.lm_chunk_max), ptr(self.lm_hist),\n"
        "                    ptr(self.lm_gcnt), ptr(self.decode_logits_buf), ctypes.c_int(B), ctypes.c_int(d.vocab),\n"
        "                    ctypes.c_float(lm_margin), ctypes.c_int(512), s,\n"
        "                ),",
        "        if (B <= 2 or B >= 32) and (d.vocab & 7) == 0:\n"
        f"            _cap = 512 if B <= 2 else {cap}\n"
        "            _check(\n"
        "                _w5_lib.rerank_hist_cap_launch(\n"
        "                    ptr(norm_buf), ptr(self.embed), ptr(self.lm_chunk_max), ptr(self.lm_hist),\n"
        "                    ptr(self.lm_gcnt), ptr(self.decode_logits_buf), ctypes.c_int(B), ctypes.c_int(d.vocab),\n"
        "                    ctypes.c_float(lm_margin), ctypes.c_int(_cap), s,\n"
        "                ),",
    )

    p.write_text(s)
    print(f"Built {dest} (w4={use_w4_b}, cap={cap}, margin={margin})")


for t in sys.argv[1:]:
    build(t)
