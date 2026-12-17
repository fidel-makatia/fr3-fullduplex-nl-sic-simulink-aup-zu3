"""
Stage 6B (Project #3 / Repo #7) — Low-RAM RTX 4070 OptiX Chunk Render Driver,
6-Act Dual-Domain Scientific Telemetry HUD Compositor, & Multi-Target Video Encoder:
  1. Master CRF-16 1080p MP4 -> `C:/Users/fidel/Downloads/fullduplex_8p4g_nonlinear_sic_aup_zu3_60s_1080p.mp4`
  2. GitHub Repo CRF-24 1080p MP4 (<40 MB) -> `docs/video/fullduplex_8p4g_nonlinear_sic_aup_zu3_60s_1080p.mp4`
  3. Inline README Animated Showcase GIF (<9.5 MB) -> `docs/video/fullduplex_60s_showcase.gif`
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE     = Path(__file__).resolve().parent
ROOT     = HERE.parent
HFSS_EXP = ROOT / "01_hfss_fullduplex" / "export"
SIO_EXP  = ROOT / "02_sionna_fullduplex" / "export"
SIM_EXP  = ROOT / "03_simulink_rtl" / "export"
HIL_EXP  = ROOT / "04_fpga_hil" / "export"
VID_DIR  = ROOT / "docs" / "video"

BLENDER_EXE = Path(r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe")
if not BLENDER_EXE.exists():
    cands = sorted(Path(r"C:\Program Files\Blender Foundation").glob("Blender*/blender.exe"))
    if cands:
        BLENDER_EXE = cands[-1]

DOWNLOADS_MP4 = Path(r"C:\Users\fidel\Downloads\fullduplex_8p4g_nonlinear_sic_aup_zu3_60s_1080p.mp4")


def find_ffmpeg() -> str:
    if shutil.which("ffmpeg"):
        return "ffmpeg"
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    raise RuntimeError("ffmpeg executable not found")


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    names = ["consolab.ttf", "segoeuib.ttf", "arialbd.ttf"] if bold else ["consola.ttf", "segoeui.ttf", "arial.ttf"]
    for nm in names:
        p = Path(r"C:\Windows\Fonts") / nm
        if p.exists():
            return ImageFont.truetype(str(p), size=size)
    return ImageFont.load_default()


def draw_hud_on_frame(
    img: Image.Image,
    fr: int,
    hfss: dict,
    sio: dict,
    sim: dict,
    hil: dict,
    traj: list[dict],
    const_pts: list[dict],
) -> Image.Image:
    rgba = img.convert("RGBA")
    ov = Image.new("RGBA", rgba.size, (0, 0, 0, 0))
    drw = ImageDraw.Draw(ov)

    f_title = load_font(21, bold=True)
    f_sub   = load_font(16, bold=True)
    f_mono  = load_font(15, bold=False)
    f_small = load_font(13, bold=False)

    sec = (fr - 1) / 24.0
    act_idx = min((fr - 1) // 240, 5)
    act_titles = [
        "ACT I (0-10s): ANSYS HFSS 2025 R2 8.40 GHz 8-PORT (4TX+4RX) VIA-FENCED ORTHO-POL FULL-DUPLEX ARRAY",
        "ACT II (10-20s): SIONNA RT 2.2 CUDA AD (`dr.backward()`) SPATIAL CLUTTER-BOUNCE NULLING IN AUSTIN",
        "ACT III (20-30s): 7TH-ORDER GaN PA (+26 dBm) & 56-BASIS GENERALIZED MEMORY POLYNOMIAL (`GMP-56`) SIC",
        "ACT IV (30-40s): SIMULTANEOUS SAME-FREQUENCY 8.40 GHz DOWNLINK + DESIRED UPLINK 64-QAM RECOVERY",
        "ACT V (40-50s): LIVE PHYSICAL AUP-ZU3 (XCZU3EG) — 312/360 DSP48E2s (238 MULTS), 128b AXI-DMA & 100 CHANNELS",
        "ACT VI (50-60s): HONEST 122.88 Msps REAL-TIME ACCOUNTING & CACHED ARMv8 NEON SIMD SHOWDOWN",
    ]

    drw.rounded_rectangle([24, 18, 1896, 92], radius=10, fill=(8, 14, 24, 204), outline=(45, 220, 145, 215), width=2)
    drw.text((42, 26), "8.40 GHz FR3 IN-BAND FULL-DUPLEX NONLINEAR SIC: 56-BASIS VOLTERRA ACCELERATOR ON LIVE AUP-ZU3", font=f_title, fill=(238, 248, 255, 255))
    drw.text((42, 56), act_titles[act_idx], font=f_sub, fill=(255, 186, 78, 255))
    drw.text((1685, 56), f"T = {sec:05.2f} / 60.00 s", font=f_sub, fill=(115, 250, 175, 255))

    p26 = sio["tx_26dbm_benchmark"]
    s22 = sio["snr_22db_benchmark"]

    drw.rounded_rectangle([24, 835, 1020, 1058], radius=10, fill=(8, 14, 24, 200), outline=(70, 140, 185, 190), width=2)
    drw.text((42, 845), "[SIMULATED EM + SIONNA CUDA AD + 7TH-ORDER GaN PA DOMAIN]", font=f_sub, fill=(95, 215, 255, 255))
    drw.text(
        (42, 870),
        f"Ansys HFSS 8-Port 8.40G : |S22|={hfss['s22_tx_return_loss_8p4ghz_db']:.2f} dB, |S66|={hfss['s66_rx_return_loss_8p4ghz_db']:.2f} dB, Passive SI={hfss['broadside_array_passive_si_isolation_db']:.2f} dB, smax={hfss['passivity_max_sigma_across_7p8_to_9p0ghz']:.4f}<1",
        font=f_mono, fill=(225, 235, 245, 255),
    )
    drw.text(
        (42, 893),
        f"3-Stage Isolation (+26dBm): Passive={sio['passive_hfss_isolation_db']:.1f} dB + CUDA AD=+{sio['cuda_ad_spatial_clutter_gain_db']:.2f} dB + GMP-56={p26['sic_gmp56_fpga_q13_db']:.2f} dB -> Total={sio['total_combined_isolation_26dbm_db']:.1f} dB",
        font=f_mono, fill=(225, 235, 245, 255),
    )
    drw.text(
        (42, 916),
        f"Uplink 64-QAM BER (22dB)  : Lin-12={s22['ber_lin12_fir']:.4f} | MP-40={s22['ber_mp40_aligned']:.5f} -> Q2.13 GMP-56={s22['ber_gmp56_fpga_q13']:.6f} (EVM {s22['evm_gmp56_fpga_pct']:.2f}%)",
        font=f_mono, fill=(255, 216, 120, 255),
    )

    drw.text((42, 948), "[MEASURED PHYSICAL ZYNQ ULTRASCALE+ SILICON DOMAIN — LIVE AUP-ZU3]", font=f_sub, fill=(115, 255, 158, 255))
    drw.text(
        (42, 973),
        f"Silicon ID & Utilization : CSU_IDCODE={hil['csu_idcode']} | DSP48E2={hil['post_impl_dsp48e2_used']}/360 ({hil['post_impl_dsp48e2_pct']:.1f}%) | Fclk={hil['pl_clock_mhz']:.2f} MHz (WNS {hil['wns_ns']:+.3f} ns)",
        font=f_mono, fill=(225, 245, 230, 255),
    )
    drw.text(
        (42, 996),
        f"100 Independent Channels : 100 / 100 Wireless Channel CRCs (819,200 Verified Words) | Frame0 CRC={hil['frame0_fpga_crc32']}",
        font=f_mono, fill=(225, 245, 230, 255),
    )
    drw.text(
        (42, 1019),
        f"Fair Silicon Throughput  : A53 NEON (Cached)={hil['arm_cached_neon_simd_us']:.1f} us vs FPGA DMA={hil['fpga_dma_latency_us']:.2f} us ({hil['speedup_vs_cached_neon']}x | {hil['sustained_realtime_msps']:.1f} Msps / ~{hil['sustained_realtime_bw_mhz']:.0f} MHz)",
        font=f_mono, fill=(130, 255, 170, 255),
    )

    bx0, by0, bx1, by1 = 1500, 785, 1896, 1058
    drw.rounded_rectangle([bx0, by0, bx1, by1], radius=10, fill=(8, 14, 24, 206), outline=(255, 165, 60, 195), width=2)

    if act_idx == 1:
        step_k = min(max((fr - 245) // 9, 0), len(traj) - 1)
        cur_t = traj[step_k]
        drw.text((bx0 + 16, by0 + 12), f"CUDA AD STEP {step_k:02d}/23 (`dr.backward()`)", font=f_sub, fill=(255, 190, 85, 255))
        drw.text((bx0 + 16, by0 + 36), f"Yaw={cur_t['yaw_deg']} deg | Pitch={cur_t['pitch_deg']} deg", font=f_small, fill=(220, 235, 250, 255))
        drw.text((bx0 + 16, by0 + 55), f"Spatial SIR Metric = {float(cur_t['spatial_sir_metric_db']):.2f} dB", font=f_small, fill=(120, 255, 165, 255))

        uts = [float(r["spatial_sir_metric_db"]) for r in traj]
        u_min, u_max = min(uts) - 0.3, max(uts) + 0.3
        px0, py0, pw, ph = bx0 + 24, by0 + 86, 345, 155
        drw.rectangle([px0, py0, px0 + pw, py0 + ph], outline=(90, 120, 150, 180), width=1)
        pts_xy = []
        for ii in range(step_k + 1):
            xx = px0 + int((ii / max(len(traj) - 1, 1)) * pw)
            yy = py0 + ph - int(((uts[ii] - u_min) / max(u_max - u_min, 1e-6)) * ph)
            pts_xy.append((xx, yy))
        if len(pts_xy) >= 2:
            drw.line(pts_xy, fill=(45, 225, 165, 255), width=3)
        cx, cy = pts_xy[-1]
        drw.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=(255, 165, 50, 255))
    elif act_idx in (4, 5):
        drw.text((bx0 + 16, by0 + 12), "4,096-SAMPLE IBFD LATENCY (us)", font=f_sub, fill=(115, 255, 158, 255))
        neon_u = float(hil["arm_cached_neon_simd_us"])
        budg_u = float(hil["realtime_subslot_budget_us"])
        fpga_u = float(hil["fpga_dma_latency_us"])
        max_u = max(neon_u, budg_u, fpga_u)
        bars = [
            (f"A53 NEON (L1/L2$) : {neon_u:.1f} us", neon_u, (225, 85, 85, 240)),
            (f"122.88M Sub-Slot  : {budg_u:.2f} us", budg_u, (245, 185, 75, 235)),
            (f"{hil['post_impl_dsp48e2_used']}-DSP AXI-DMA   : {fpga_u:.2f} us ({hil['speedup_vs_cached_neon']}x)", fpga_u, (55, 225, 165, 255)),
        ]
        for bi, (blbl, val, bcol) in enumerate(bars):
            yy = by0 + 50 + bi * 66
            drw.text((bx0 + 18, yy), blbl, font=f_small, fill=(235, 242, 250, 255))
            bw = max(int((min(val, max_u) / max_u) * 350), 8)
            drw.rectangle([bx0 + 18, yy + 22, bx0 + 18 + bw, yy + 44], fill=bcol)
    else:
        if act_idx == 2 and ((fr - 481) / 240.0) < 0.45:
            mode_lbl = f"LINEAR 12-TAP FIR SIC (EVM {s22['evm_lin12_pct']:.1f}%)"
            k_i, k_q, p_col = "lin12_I", "lin12_Q", (255, 110, 85, 220)
        elif act_idx == 3 and ((fr - 721) / 240.0) < 0.35:
            mode_lbl = f"ALIGNED MP-40 SIC (EVM {s22['evm_mp40_pct']:.1f}%)"
            k_i, k_q, p_col = "mp40_I", "mp40_Q", (85, 185, 255, 225)
        else:
            mode_lbl = f"Q2.13 GMP-56 SILICON (EVM {s22['evm_gmp56_fpga_pct']:.2f}%)"
            k_i, k_q, p_col = "gmp56_fpga_I", "gmp56_fpga_Q", (95, 245, 155, 235)

        drw.text((bx0 + 14, by0 + 12), "UPLINK 64-QAM (+26 dBm SI)", font=f_sub, fill=(255, 195, 90, 255))
        drw.text((bx0 + 14, by0 + 34), mode_lbl, font=f_small, fill=p_col)
        cx0, cy0, rad = (bx0 + bx1) // 2, by0 + 156, 86
        drw.rectangle([cx0 - rad - 12, cy0 - rad - 12, cx0 + rad + 12, cy0 + rad + 12], outline=(80, 110, 140, 180), width=1)
        for row in const_pts[:500]:
            px = cx0 + int((float(row[k_i]) / 1.48) * rad)
            py = cy0 - int((float(row[k_q]) / 1.48) * rad)
            if (cx0 - rad - 10) <= px <= (cx0 + rad + 10) and (cy0 - rad - 10) <= py <= (cy0 + rad + 10):
                drw.ellipse([px - 1, py - 1, px + 2, py + 2], fill=p_col)

    return Image.alpha_composite(rgba, ov).convert("RGB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--diag-only", action="store_true")
    ap.add_argument("--samples", type=int, default=14)
    ap.add_argument("--chunk-size", type=int, default=180)
    ap.add_argument("--out-mp4", type=str, default=str(DOWNLOADS_MP4))
    args = ap.parse_args()
    out_mp4 = Path(args.out_mp4)

    render_script = HERE / "render_ibfd_60s_cycles.py"
    tmp_root = Path(tempfile.gettempdir()) / "ibfd_60s_film_work"
    optix_cache = tmp_root / "optix_cache"
    optix_cache.mkdir(parents=True, exist_ok=True)
    os.environ["OPTIX_CACHE_PATH"] = str(optix_cache)
    raw_dir  = tmp_root / "raw_frames"
    hud_dir  = tmp_root / "hud_frames"
    diag_dir = tmp_root / "diag_stills"
    raw_dir.mkdir(parents=True, exist_ok=True)
    hud_dir.mkdir(parents=True, exist_ok=True)
    diag_dir.mkdir(parents=True, exist_ok=True)

    if args.diag_only:
        for d_fr in (80, 360, 620, 1020):
            subprocess.run([
                str(BLENDER_EXE), "-b", "-P", str(render_script),
                "--", "--out-dir", str(diag_dir), "--samples", str(args.samples), "--single", str(d_fr),
            ], check=True)
        print(f"[IBFD-Film] Diagnostic stills saved in {diag_dir}", flush=True)
        return

    t0 = time.time()
    total_frames = 1440
    for s_fr in range(1, total_frames + 1, args.chunk_size):
        e_fr = min(s_fr + args.chunk_size - 1, total_frames)
        if all((raw_dir / f"frame_{k:04d}.png").exists() for k in range(s_fr, e_fr + 1)):
            print(f"[IBFD-Film] Chunk {s_fr}..{e_fr} already rendered, skipping...", flush=True)
            continue
        print(f"[IBFD-Film] Launching RTX 4070 OptiX chunk {s_fr}..{e_fr} ({args.samples} samples + OptiX Denoiser)...", flush=True)
        subprocess.run([
            str(BLENDER_EXE), "-b", "-P", str(render_script),
            "--", "--out-dir", str(raw_dir), "--start", str(s_fr), "--end", str(e_fr), "--samples", str(args.samples),
        ], check=True)

    hfss = json.loads((HFSS_EXP / "hfss_fullduplex_summary.json").read_text(encoding="utf-8"))
    sio  = json.loads((SIO_EXP / "sionna_fullduplex_summary.json").read_text(encoding="utf-8"))
    sim  = json.loads((SIM_EXP / "simulink_ibfd_summary.json").read_text(encoding="utf-8"))
    hil  = json.loads((HIL_EXP / "hil_fullduplex_silicon_summary.json").read_text(encoding="utf-8"))
    with (SIO_EXP / "differentiable_clutter_nulling_trajectory.csv").open("r", encoding="utf-8") as fp:
        traj = list(csv.DictReader(fp))
    with (SIO_EXP / "ibfd_constellation_26dbm_22db.csv").open("r", encoding="utf-8") as fp:
        const_pts = list(csv.DictReader(fp))

    print("[IBFD-Film] Compositing 1,440 6-Act Dual-Domain Telemetry HUD frames...", flush=True)
    for fr in range(1, total_frames + 1):
        with Image.open(raw_dir / f"frame_{fr:04d}.png") as im:
            out_im = draw_hud_on_frame(im, fr, hfss, sio, sim, hil, traj, const_pts)
            out_im.save(hud_dir / f"hud_{fr:04d}.png", compress_level=1)
            if fr in (360, 620, 1020):
                out_im.save(tmp_root / f"verify_ibfd_hud_{fr:04d}.png")

    ffmpeg_exe = find_ffmpeg()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        ffmpeg_exe, "-y",
        "-framerate", "24",
        "-i", str(hud_dir / "hud_%04d.png"),
        "-c:v", "libx264",
        "-preset", "slow",
        "-crf", "16",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(out_mp4),
    ], check=True)

    # Also encode GitHub Repository 1080p MP4 (<40 MB) & Inline README Showcase GIF (<9.5 MB)!
    VID_DIR.mkdir(parents=True, exist_ok=True)
    repo_mp4 = VID_DIR / "fullduplex_8p4g_nonlinear_sic_aup_zu3_60s_1080p.mp4"
    repo_gif = VID_DIR / "fullduplex_60s_showcase.gif"
    subprocess.run([
        ffmpeg_exe, "-y",
        "-i", str(out_mp4),
        "-c:v", "libx264",
        "-preset", "slow",
        "-crf", "24",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(repo_mp4),
    ], check=True)
    subprocess.run([
        ffmpeg_exe, "-y",
        "-i", str(out_mp4),
        "-vf", "setpts=0.18*PTS,fps=8,scale=680:-2:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=96:stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=4",
        "-loop", "0",
        str(repo_gif),
    ], check=True)

    shutil.rmtree(raw_dir, ignore_errors=True)
    shutil.rmtree(hud_dir, ignore_errors=True)
    print(
        f"[IBFD-Film] COMPLETE in {time.time() - t0:.1f}s -> Master: {out_mp4} ({out_mp4.stat().st_size / 1e6:.1f} MB) | "
        f"Repo MP4: {repo_mp4.stat().st_size / 1e6:.2f} MB | Repo GIF: {repo_gif.stat().st_size / 1e6:.2f} MB",
        flush=True,
    )


if __name__ == "__main__":
    main()
