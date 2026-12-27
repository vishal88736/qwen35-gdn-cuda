"""Build Stage 32 Step 1+3 B1 candidates from frozen experiments/.build/s32/base."""
from pathlib import Path
import shutil
import sys

ROOT = Path("experiments/.build/s32")


def build_variant(tag: str):
    dest = ROOT / tag
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    for f in (ROOT / "base").iterdir():
        if f.suffix in (".py", ".cu"):
            shutil.copyfile(f, dest / f.name)

    p = dest / "backbone.py"
    s = p.read_text()

    def sub(x, y, n=1):
        nonlocal s
        assert s.count(x) == n, (tag, x, s.count(x))
        s = s.replace(x, y)

    # Always add W4g64 LM head for B=1 (cap 512 retained).
    sub(
        "        self.layers = []",
        "        self.lm4, self.sc4 = _rotate_and_quantize_w4_g64(embed, h128)\n        self.layers = []",
    )
    lm_old = (
        "        elif B <= 2:\n"
        "            _check(_bk_lib.fwht_1024_copy_launch(ptr(norm_buf), ptr(self.lm_x_rot), ctypes.c_int(B), s), \"fwht_1024_copy_launch\")\n"
    )
    lm_new = (
        "        elif B == 1:\n"
        "            _check(_bk_lib.fwht_1024_copy_launch(ptr(norm_buf), ptr(self.lm_x_rot), ctypes.c_int(B), s), \"fwht_1024_copy_launch\")\n"
        "            _check(_w4_lib.w4g64_lm_gemv_launch(ptr(self.lm_x_rot), ptr(self.lm4), ptr(self.sc4), ptr(self.decode_logits_buf), ctypes.c_int(B), ctypes.c_int(d.vocab), s), \"w4\")\n"
        "            lm_margin = 16.0\n"
        "        elif B <= 2:\n"
        "            _check(_bk_lib.fwht_1024_copy_launch(ptr(norm_buf), ptr(self.lm_x_rot), ctypes.c_int(B), s), \"fwht_1024_copy_launch\")\n"
    )
    sub(lm_old, lm_new)

    if tag in ("w8qd_w4", "w8qd_w4_u6m"):
        # Restore W8 B1 QKV (all 24L) and W8 B1 down (all 24L)
        sub(
            '            if 4 <= i < len(dims.layer_types) - 4:\n                L["dn6"] = _rotate_and_quantize_w6_g64_split(weights[p + "mlp.down_proj.weight"], h128)\n',
            "",
        )
        sub('                L["proj6"] = _rotate_and_quantize_w6_g128_split(w_qkvz_bf, h128)\n', "")
        sub('                L["proj6"] = _rotate_and_quantize_w6_g128_split(w_qkv_bf, h128)\n', "")
        sub('                elif B == 1:\n                    lo, hi, sc = L["proj6"]', '                elif B == 1 and "proj6" in L:\n                    lo, hi, sc = L["proj6"]', n=2)
    elif tag == "w8qe8_w4":
        # Restore W8 on outer 8 layers each side (0..7, 16..23), keep W6 on 8..15
        sub(
            "            if 4 <= i < len(dims.layer_types) - 4:",
            "            if 8 <= i < len(dims.layer_types) - 8:",
        )
        sub(
            '                L["proj6"] = _rotate_and_quantize_w6_g128_split(w_qkvz_bf, h128)\n',
            '                if 8 <= i < len(dims.layer_types) - 8:\n                    L["proj6"] = _rotate_and_quantize_w6_g128_split(w_qkvz_bf, h128)\n',
        )
        sub(
            '                L["proj6"] = _rotate_and_quantize_w6_g128_split(w_qkv_bf, h128)\n',
            '                if 8 <= i < len(dims.layer_types) - 8:\n                    L["proj6"] = _rotate_and_quantize_w6_g128_split(w_qkv_bf, h128)\n',
        )
        sub('                elif B == 1:\n                    lo, hi, sc = L["proj6"]', '                elif B == 1 and "proj6" in L:\n                    lo, hi, sc = L["proj6"]', n=2)
    elif tag == "w8q_e4dn_w4":
        # Restore W8 QKV (all 24L), retain W8 down edges 0..3 and 20..23
        sub('                L["proj6"] = _rotate_and_quantize_w6_g128_split(w_qkvz_bf, h128)\n', "")
        sub('                L["proj6"] = _rotate_and_quantize_w6_g128_split(w_qkv_bf, h128)\n', "")
        sub('                elif B == 1:\n                    lo, hi, sc = L["proj6"]', '                elif B == 1 and "proj6" in L:\n                    lo, hi, sc = L["proj6"]', n=2)
    else:
        raise ValueError(tag)

    if tag == "w8qd_w4_u6m":
        # Decode W6g64 up ONLY layers 4..19 preserving gate W8!
        sub(
            "            if t == \"linear_attention\":",
            '            if 4 <= i < len(dims.layer_types) - 4:\n'
            '                L["up6"] = _rotate_and_quantize_w6_g64_split(weights[p + "mlp.up_proj.weight"], h128)\n'
            '            if t == "linear_attention":',
        )
        sub(
            '                self._decode_lin(norm_buf, L["w_gu_q"], L["w_gu_sc"], self.mlp_gu, B, 2 * d.intermediate, H, s)',
            '                if B == 1 and "up6" in L:\n'
            '                    self._decode_lin(norm_buf, L["wg_q"], L["wg_sc"], self.mlp_gu[:, :d.intermediate], B, d.intermediate, H, s)\n'
            '                    ul, uh, us = L["up6"]\n'
            '                    _check(_w6b_lib.w6_up_g64_launch(ptr(norm_buf), ptr(ul), ptr(uh), ptr(us), ptr(self.mlp_gu[:, d.intermediate:]), s), "w6_up")\n'
            '                else:\n'
            '                    self._decode_lin(norm_buf, L["w_gu_q"], L["w_gu_sc"], self.mlp_gu, B, 2 * d.intermediate, H, s)',
        )

    p.write_text(s)
    print(f"Built {dest}")


for t in sys.argv[1:]:
    build_variant(t)
