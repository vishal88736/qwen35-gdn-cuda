"""Build isolated Stage 33 candidates in experiments/.build/s32/s33_*.

Starts from Stage 32 experimental builds (s32_cand_e8_nt or s32_cand_nt) without touching
my_submission/, old results, or Stage 32 builds.
"""
import shutil
import sys
from pathlib import Path

ROOT = Path("experiments/.build/s32")


def build(tag: str, src_tag: str, gdn_mode: str, fp16_s0: bool = True, d32_evict_bn16: bool = True, force_local: bool = False):
    src = ROOT / src_tag
    dst = ROOT / tag
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for f in src.iterdir():
        if f.is_file() and f.suffix in (".py", ".cu"):
            shutil.copyfile(f, dst / f.name)

    # 1) gdn_fused_epilogue.py: Stage 33 FLA vn-in-place / Split-T P<=8
    gdn_src = Path("experiments/gdn_fe_s33.py").read_text()
    gdn_src = gdn_src.replace('_S33_MODE = "fla_vn_bv16"', f'_S33_MODE = "{gdn_mode}"', 1)
    if force_local:
        gdn_src = gdn_src.replace("_S33_FORCE_LOCAL = False", "_S33_FORCE_LOCAL = True", 1)
    (dst / "gdn_fused_epilogue.py").write_text(gdn_src)

    # 2) fp16_mma_win32_s33.cu + backbone.py exact FP16 S0 with Tensor-Core MMA flush
    if fp16_s0:
        shutil.copyfile("experiments/fp16_mma_win32_s33.cu", dst / "fp16_mma_win32_s33.cu")
        bp = dst / "backbone.py"
        bs = bp.read_text()

        def sub(old, new, n=1):
            nonlocal bs
            assert bs.count(old) == n, (tag, old[:80], bs.count(old))
            bs = bs.replace(old, new)

        sub(
            '_sf_lib = load_cuda([os.path.join(_DIR, "s0_fp10_win32.cu")], name="s0_fp10_win32_k")',
            '_sf_lib = load_cuda([os.path.join(_DIR, "s0_fp10_win32.cu")], name="s0_fp10_win32_k")\n'
            '_f16m_lib = load_cuda([os.path.join(_DIR, "fp16_mma_win32_s33.cu")], name="fp16_mma_win32_s33_k")\n'
            '_f16m_lib.gdn_win32_flush_all18_fp16_mma_launch.restype = ctypes.c_int',
        )
        # Allocate contiguous FP16 S0 for B >= 32 (zero FP12 truncation, zero pack_s0_fp12_launch)
        sub(
            '        if B >= 32:\n'
            '            self._win_s0_all = None\n'
            '            self._s0_hi_all = torch.empty((n_gdn, B, d.lin_heads, d.lin_dk, d.lin_dv), device=dev, dtype=torch.uint8)\n'
            '            self._s0_lo_all = torch.empty((n_gdn, B, d.lin_heads, d.lin_dk, 64), device=dev, dtype=torch.uint8)\n'
            '            self._s0_eb_all = torch.empty((n_gdn, B, d.lin_heads), device=dev, dtype=torch.uint8)\n'
            '            self._win_k_all = torch.empty((n_gdn, B, d.lin_heads, 32, d.lin_dk), device=dev, dtype=torch.float16)\n'
            '            self._win_u_all = torch.empty((n_gdn, B, d.lin_heads, 32, d.lin_dv), device=dev, dtype=torch.float16)\n'
            '            self._win_g_all = torch.empty((n_gdn, B, d.lin_heads, 32), device=dev, dtype=torch.float32)\n'
            '            self.ssm_states = None',
            '        if B >= 32:\n'
            '            self._win_s0_all = torch.empty((n_gdn, B, d.lin_heads, d.lin_dk, d.lin_dv), device=dev, dtype=torch.float16)\n'
            '            self._s0_hi_all = None\n'
            '            self._s0_lo_all = None\n'
            '            self._s0_eb_all = None\n'
            '            self._win_k_all = torch.empty((n_gdn, B, d.lin_heads, 32, d.lin_dk), device=dev, dtype=torch.float16)\n'
            '            self._win_u_all = torch.empty((n_gdn, B, d.lin_heads, 32, d.lin_dv), device=dev, dtype=torch.float16)\n'
            '            self._win_g_all = torch.empty((n_gdn, B, d.lin_heads, 32), device=dev, dtype=torch.float32)\n'
            '            self.ssm_states = [self._win_s0_all[g] for g in range(n_gdn)]',
        )
        # Swap win32 mega step & flush to exact FP16 kernels (MMA flush!)
        sub(
            '                        _sf_lib.gdn_mega_win32_b64_fp12_launch(\n'
            '                            ptr(self.gdn_packed), ptr(self.conv_states[slot]), ptr(L["conv_w"]),\n'
            '                            ptr(self.ba_buf), ptr(L["A_log"]), ptr(L["dt_bias"]), ptr(L["norm_w"]),\n'
            '                            ptr(self._s0_hi_all[slot]), ptr(self._s0_lo_all[slot]), ptr(self._s0_eb_all[slot]),\n'
            '                            ptr(self.win_k[slot]), ptr(self.win_u[slot]),\n'
            '                            ptr(self.win_g[slot]), ptr(self.win_pos),\n'
            '                            ptr(yq) if use_w8a8 else ptr(self.gdn_y), ptr(ysc) if use_w8a8 else _NULL,\n'
            '                            ctypes.c_int(B), ctypes.c_int(_GDN_QKVZ_STRIDE),\n'
            '                            ctypes.c_int(_GDN_Z_OFF), ctypes.c_float(eps), s,\n'
            '                        ),\n'
            '                        "gdn_mega_win32_b64_fp12_launch",',
            '                        _bk_lib.gdn_mega_win32_b64_launch(\n'
            '                            ptr(self.gdn_packed), ptr(self.conv_states[slot]), ptr(L["conv_w"]),\n'
            '                            ptr(self.ba_buf), ptr(L["A_log"]), ptr(L["dt_bias"]), ptr(L["norm_w"]),\n'
            '                            ptr(self._win_s0_all[slot]),\n'
            '                            ptr(self.win_k[slot]), ptr(self.win_u[slot]),\n'
            '                            ptr(self.win_g[slot]), ptr(self.win_pos),\n'
            '                            ptr(yq) if use_w8a8 else ptr(self.gdn_y), ptr(ysc) if use_w8a8 else _NULL,\n'
            '                            ctypes.c_int(B), ctypes.c_int(_GDN_QKVZ_STRIDE),\n'
            '                            ctypes.c_int(_GDN_Z_OFF), ctypes.c_float(eps), s,\n'
            '                        ),\n'
            '                        "gdn_mega_win32_b64_launch",',
        )
        sub(
            '                _sf_lib.gdn_win32_flush_all18_fp12_launch(\n'
            '                    ptr(self._s0_hi_all), ptr(self._s0_lo_all), ptr(self._s0_eb_all),\n'
            '                    ptr(self._win_k_all), ptr(self._win_u_all), ptr(self._win_g_all),\n'
            '                    ptr(self.win_pos), ctypes.c_int(B), ctypes.c_int(len(self._gdn_layer_ids)), s,\n'
            '                ),\n'
            '                "gdn_win32_flush_all18_fp12_launch",',
            '                _f16m_lib.gdn_win32_flush_all18_fp16_mma_launch(\n'
            '                    ptr(self._win_s0_all),\n'
            '                    ptr(self._win_k_all), ptr(self._win_u_all), ptr(self._win_g_all),\n'
            '                    ptr(self.win_pos), ctypes.c_int(B), ctypes.c_int(len(self._gdn_layer_ids)), s,\n'
            '                ),\n'
            '                "gdn_win32_flush_all18_fp16_mma_launch",',
        )
        bp.write_text(bs)

    # 3) quant_gemm.py: evict_first on streaming weights for M<=64 w8a16 + BN=16 nw=2 for N<=1024 (64 CTAs vs 16 CTAs on 142-SM L40S!)
    if d32_evict_bn16:
        qp = dst / "quant_gemm.py"
        qs = qp.read_text()

        def qsub(old, new):
            nonlocal qs
            assert qs.count(old) == 1, (tag, "qg", old[:80], qs.count(old))
            qs = qs.replace(old, new)

        qsub(
            '        w = tl.load(w_ptr + offs_n[:, None] * stride_wn + k_offs[None, :] * stride_wk, mask=mask_n[:, None], other=0)\n'
            '        ws = tl.load(ws_ptr + offs_n * stride_wsn + kg * stride_wsk, mask=mask_n, other=0.0)',
            '        w = tl.load(w_ptr + offs_n[:, None] * stride_wn + k_offs[None, :] * stride_wk, mask=mask_n[:, None], other=0, eviction_policy="evict_first")\n'
            '        ws = tl.load(ws_ptr + offs_n * stride_wsn + kg * stride_wsk, mask=mask_n, other=0.0, eviction_policy="evict_first")',
        )
        qsub(
            '    if 16 < M <= 32 and (K % 128 == 0):\n'
            '        BM, BN, nw, ns = 32, 64, 4, 3',
            '    if 16 < M <= 32 and (K % 128 == 0):\n'
            '        BM, BN, nw, ns = (32, 16, 2, 3) if N <= 1024 else (32, 64, 4, 3)',
        )
        qp.write_text(qs)

    print(f"Built {dst} (src={src_tag}, gdn={gdn_mode}, fp16_s0={fp16_s0}, d32_ev_bn16={d32_evict_bn16}, force={force_local})", flush=True)


if __name__ == "__main__":
    # Main L40S candidates (auto-triggered cleanly by GPU SM count + L2 size)
    build("s33_fla16_e8_fp16", "s32_cand_e8_nt", "hybrid_fla16_splitt8", fp16_s0=True, d32_evict_bn16=True, force_local=False)
    build("s33_fla16_nt_fp16", "s32_cand_nt", "hybrid_fla16_splitt8", fp16_s0=True, d32_evict_bn16=True, force_local=False)
    build("s33_splitt8_e8_fp16", "s32_cand_e8_nt", "splitt_p8", fp16_s0=True, d32_evict_bn16=True, force_local=False)
    # Local forced parity/gate verification build for FLA vn-in-place BV=16 on 20-SM RTX 4050
    if "--with-local-force" in sys.argv:
        build("s33_fla16_force_local", "s32_cand_e8_nt", "fla_vn_bv16", fp16_s0=True, d32_evict_bn16=True, force_local=True)
