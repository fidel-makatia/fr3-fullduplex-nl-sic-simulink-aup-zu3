# 8.40 GHz FR3 In-Band Full-Duplex Nonlinear Self-Interference Cancellation: From Ansys HFSS & Differentiable Sionna RT to a 238-DSP48E2 Volterra FPGA Silicon Accelerator

[![Hardware: Real Digital AUP-ZU3](https://img.shields.io/badge/FPGA-Real_Digital_AUP--ZU3_(XCZU3EG)-009E73?style=flat-square)](#4-stage-4--live-zynq-ultrascale-aup-zu3-silicon-in-the-loop-verification)
[![EM Solver: Ansys HFSS 2025 R2](https://img.shields.io/badge/Ansys_HFSS-2025_R2_8--Port_IBFD_FEM-E69F00?style=flat-square)](#1-stage-1--ansys-hfss-2025-r2-full-wave-8-port-4tx4rx-via-fenced-ibfd-array)
[![Ray Tracing: NVIDIA Sionna RT 2.2.1](https://img.shields.io/badge/NVIDIA_Sionna_RT-2.2.1_CUDA_AD-76B900?style=flat-square)](#2-stage-2--differentiable-sionna-rt-clutter-nulling--7th-order-gan-pa-gmp-56-ablation)
[![RTL: Simulink HDL Coder](https://img.shields.io/badge/Simulink_HDL_Coder-312%2F360_DSP48E2_Bit--Exact-0072B2?style=flat-square)](#3-stage-3--programmatic-simulink--hdl-coder-238-dsp48e2-gmp-56-rtl)

<p align="center">
  <a href="docs/video/fullduplex_8p4g_nonlinear_sic_aup_zu3_60s_1080p.mp4">
    <img src="docs/video/fullduplex_60s_showcase.gif" alt="60-Second 1080p Photorealistic Blender 5.2 Cycles OptiX Showcase — 8.40 GHz FR3 Full-Duplex Nonlinear SIC on Live AUP-ZU3 Silicon" width="100%"/>
  </a>
  <br/>
  <em><strong>60-Second `1920×1080` Blender 5.2 Cycles OptiX Technical Showcase:</strong> <a href="docs/video/fullduplex_8p4g_nonlinear_sic_aup_zu3_60s_1080p.mp4">Watch / Download the Full 60s 1080p MP4 Directly in This Repository (<code>docs/video/fullduplex_8p4g_nonlinear_sic_aup_zu3_60s_1080p.mp4</code>)</a> • High-Bitrate Master Also Attached on <a href="../../releases/tag/v1.0.0">GitHub Release <code>v1.0.0</code></a></em>
</p>

---

## Executive Summary & Strict Scientific Claim Boundary

**In-Band Full-Duplex (IBFD)** and **Integrated Sensing and Communications (ISAC)** in the **6G FR3 upper-midband (`7.125–24.25 GHz`)** require a base station to transmit and receive simultaneously on the **same `8.40 GHz` carrier frequency**, doubling spectral efficiency and enabling zero-blind-zone monostatic radar sensing. The fundamental physical barrier is **Self-Interference (SI)**: a `+26 dBm` Gallium-Nitride (GaN) transmit power amplifier (PA) radiates direct antenna-to-antenna coupling and urban building clutter reflections directly into the co-located receiver front-end, introducing **7th-order AM/AM and AM/PM nonlinear distortion, thermal memory, and cross-lag envelope products** that conventional linear FIR cancellers and aligned memory polynomials fail to suppress.

This repository delivers an end-to-end, reproducible **Electromagnetics-to-Silicon-in-the-Loop** hardware/algorithm co-design connecting:
1. **Ansys HFSS 2025 R2** full-wave 3D `DrivenModal` 8-port (`4-TX V-Pol + 4-RX H-Pol`) via-fenced Rogers `RO4350B` IBFD array characterization (`fullduplex_8port_8p40GHz.s8p`),
2. **NVIDIA Sionna RT 2.2.1 (`cuda_ad_mono_polarized`)** 24-step reverse-mode CUDA automatic differentiation (`dr.backward()`) in 3D Downtown Austin to maximize desired uplink-to-clutter SIR, paired with a physical 7th-order GaN PA + urban clutter baseband simulator,
3. **MATLAB R2025a & Simulink HDL Coder (`makehdl`)** synthesis of a **`238`-multiplier (`312 / 360` `DSP48E2` = `86.7%` of `XCZU3EG`) `Q2.13` fixed-point 56-Basis Generalized Memory Polynomial (`GMP-56`) Volterra canceller** running at `II = 1` sample/clock (`14`-cycle deterministic radix-4 pipelined latency), and
4. **Physical Zynq UltraScale+ Silicon Verification** on a live **Real Digital AUP-ZU3 (`xczu3eg-sfvc784-2-e`, `CSU_IDCODE = 0x14710093`)** over `128-bit` `AXI4-Stream` DMA across **100 genuinely independent wireless full-duplex channel realizations (`819,200` verified `int16` output words)**, benchmarked fairly against **EL3 MMU + L1/L2 WB D-Cached ARMv8-A 128-bit NEON SIMD (`<arm_neon.h>`)**.

> [!IMPORTANT]
> **Strict Separation of Simulated Wireless Metrics vs. Measured Silicon Telemetry:**
> No physical `8.40 GHz` RF transceiver, GaN PA, or over-the-air antenna chamber is connected to the FPGA board. All passive isolation, ray-traced spatial clutter suppression, digital SIC dB figures, and 64-QAM BER/EVM curves are **simulated electromagnetic/baseband benchmarks** (`SIMULATED_EM_SIONNA_CUDA_AD_GAN_PA_FULL_DUPLEX`). All FPGA resource counts, timing slack, AXI-DMA latencies, ARMv8 NEON speedups, and `0 / 8,192` (`100 / 100` frames) bit-exact checks are **measured physical silicon telemetry** (`MEASURED_PHYSICAL_ZYNQ_ULTRASCALE_PLUS_SILICON`).

| Verification Domain | Metric | Value | Evidence / Artifact |
| :--- | :--- | :--- | :--- |
| **`[SIMULATED — ANSYS HFSS 3D FEM]`** | `8.40 GHz` TX / RX Port Match (`\|S22\|`, `\|S66\|`) | **`-9.17 dB` / `-9.11 dB`** | `01_hfss_fullduplex/export/fullduplex_8port_8p40GHz.s8p` |
| **`[SIMULATED — ANSYS HFSS 3D FEM]`** | Broadside 4-TX $\to$ 4-RX Passive Array SI Isolation | **`30.24 dB`** (`\|S62\| = -31.17 dB`) | `01_hfss_fullduplex/export/hfss_fullduplex_summary.json` |
| **`[SIMULATED — ANSYS HFSS 3D FEM]`** | Multiport Passivity $\max_f \sigma_{\max}(\mathbf{S}(f))$ (`7.8–9.0 GHz`) | **`0.95799 < 1.0`** | `01_hfss_fullduplex/export/hfss_fullduplex_sparameters.csv` |
| **`[SIMULATED — SIONNA RT CUDA AD]`** | 24-Step Differentiable Urban Clutter-Nulling Gain | **`+2.36 dB`** | `02_sionna_fullduplex/export/differentiable_clutter_nulling_trajectory.csv` |
| **`[SIMULATED — GaN PA + GMP-56]`** | Digital SIC at `+26 dBm` TX (`GMP-56` vs `Linear-12` / `MP-40`) | **`44.30 dB`** vs `21.78 dB` / `22.63 dB` | `02_sionna_fullduplex/export/ibfd_tx_power_sweep.csv` |
| **`[SIMULATED — COMBINED 3-STAGE]`** | Combined Passive EM + Spatial AD + Digital `GMP-56` Isolation | **`76.90 dB`** | `02_sionna_fullduplex/export/sionna_fullduplex_summary.json` |
| **`[SIMULATED — 64-QAM UPLINK]`** | Desired Uplink BER @ `22 dB` SNR (`+26 dBm` TX) | **`0.002416`** (EVM **`8.26%`**, vs `0.1446` Lin-12) | `02_sionna_fullduplex/export/ibfd_snr_sweep_26dbm.csv` |
| **`[SIMULINK HDL CODER + XSIM]`** | Fixed-Point Pipeline Parity (`II = 1`, `14`-Cycle Latency) | **`0 / 8,192` Mismatches (`CRC-32 = 0x0120F1A6`)** | `03_simulink_rtl/export/simulink_ibfd_summary.json` |
| **`[MEASURED — LIVE AUP-ZU3 SILICON]`** | Post-Route `XCZU3EG` Resources @ `149.999 MHz` | **`312 / 360` DSP48E2 (`86.7%`; `238` mults + `74` accum ALUs)**, `7414` LUTs, `WNS = +1.080 ns` | `04_fpga_hil/export/utilization_post_impl.rpt` |
| **`[MEASURED — LIVE AUP-ZU3 SILICON]`** | 4,096-Sample Frame Latency (AXI-DMA / PL Core vs `33.33 µs` Budget) | **`30.170 µs`** DMA / **`27.507 µs`** Core (`135.8 Msps` sustained) | `04_fpga_hil/export/hil_fullduplex_silicon_summary.json` |
| **`[MEASURED — LIVE AUP-ZU3 SILICON]`** | Active Coefficient Storage & On-Chip Host Cholesky Calibration | **`224 bytes`/frame** (`56 × 2 × int16` in-band DMA header) • **`317.97 µs`** Cortex-A53 `56×56` Cholesky solve | `04_fpga_hil/export/hil_fullduplex_silicon_summary.json` |
| **`[MEASURED — LIVE AUP-ZU3 SILICON]`** | Fair Speedup vs EL3 L1/L2-Cached ARMv8 128-Bit NEON SIMD | **`64.73×`** (`1952.82 µs` NEON $\to$ `30.170 µs` FPGA) | `04_fpga_hil/export/uart_com7_fullduplex_live.log` |
| **`[MEASURED — LIVE AUP-ZU3 SILICON]`** | Hardware Validation Across 100 Independent Wireless Channels | **`0 / 8,192` JTAG Errors • `100 / 100` Independent Channel `CRC-32`s (`819,200` Verified `int16` Words)** | `04_fpga_hil/export/hil_fullduplex_silicon_summary.json` |

---

## 1. Stage 1 — Ansys HFSS 2025 R2 Full-Wave 8-Port (`4TX + 4RX`) Via-Fenced IBFD Array

[`01_hfss_fullduplex/run_hfss_fullduplex_8p4g.py`](01_hfss_fullduplex/run_hfss_fullduplex_8p4g.py) builds and solves a full-wave 3D `DrivenModal` finite-element model in **Ansys HFSS 2025 R2 (`v252`)** on `30-mil` (`0.762 mm`) **Rogers RO4350B** ($\varepsilon_r = 3.66$, $\tan\delta = 0.0037$):
- **Ports `P1..P4` (`4-TX` Row):** Vertically polarized (`+Y` feed offset) microstrip patches pitched at `17.85 mm` ($0.50\lambda_0$ at `8.40 GHz`).
- **Ports `P5..P8` (`4-RX` Row):** Horizontally polarized (`+X` feed offset) microstrip patches separated by `28.5 mm` ($0.80\lambda_0$) across a **19-via grounded copper Electromagnetic Isolation Wall** + dual **Defected Ground Structure (DGS)** surface-wave choke slots.
- **Zero Proprietary Binary Dependencies:** All 8-port complex scattering matrices across `7.80–9.00 GHz` (`121` points) are committed directly as a standard ASCII Touchstone v1.1 file ([`fullduplex_8port_8p40GHz.s8p`](01_hfss_fullduplex/export/fullduplex_8port_8p40GHz.s8p)).

![Stage 1 HFSS 8.40 GHz IBFD Array](docs/figures/fig1_hfss_8p4g_ibfd_array.png)

---

## 2. Stage 2 — Differentiable Sionna RT Clutter Nulling & 7th-Order GaN PA `GMP-56` Ablation

[`02_sionna_fullduplex/run_sionna_fullduplex_sic.py`](02_sionna_fullduplex/run_sionna_fullduplex_sic.py) imports the committed `.s8p` matrix and executes two physical stages:
1. **24-Step Reverse-Mode CUDA Differentiable Ray Tracing (`dr.backward()`):** Optimizes the 3D sector orientation of the `8.40 GHz` full-duplex array in Downtown Austin (`02_sionna_fullduplex/scene/austin_canyon.xml`) to maximize desired uplink power while steering specular building clutter bounces into geometric nulls (**`+2.36 dB`** spatial SIR gain).
2. **56-Basis Generalized Memory Polynomial (`GMP-56`) Nonlinear Baseband Canceller:** Models a `+14..+30 dBm` 7th-order Rapp/Saleh GaN PA with electro-thermal envelope memory, direct `S_RX,TX(f)` coupling, and 4 multi-bounce urban clutter echoes at `122.88 Msps` (`100 MHz` NR bandwidth):

$$\hat{y}_{\mathrm{SI}}[n] = \sum_{k \in \{1,3,5,7\}} \sum_{l=0}^{L_k - 1} w_{k,l}\, x[n-l]\,\lvert x[n-l]\rvert^{k-1} \;+\; \sum_{k \in \{3,5\}} \sum_{m \in \mathcal{M}_k} \sum_{l=0}^{3} g_{k,l,m}\, x[n-l]\,\lvert x[n-l-m]\rvert^{k-1}$$

![Stage 2 Differentiable Clutter Nulling](docs/figures/fig2_sionna_cuda_ad_clutter_nulling.png)

### Non-Strawman GaN PA Transmit Power Sweep (`SNR = 22.0 dB`, `122.88 Msps` 64-QAM)

| GaN PA TX Power | Linear 12-Tap FIR SIC | Memoryless 7th-Order Poly | Aligned `MP-40` (No Cross-Lags) | Proposed `238-DSP` `Q2.13` `GMP-56` | Combined EM + Spatial + Digital Iso | Desired Uplink 64-QAM BER (EVM) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `+14.0 dBm` | `40.53 dB` | `4.72 dB` | `43.06 dB` | **`45.24 dB`** | **`77.84 dB`** | **`0.001907`** (`8.03%`) |
| `+18.0 dBm` | `34.37 dB` | `4.77 dB` | `37.94 dB` | **`45.12 dB`** | **`77.72 dB`** | **`0.001994`** (`8.05%`) |
| `+22.0 dBm` | `27.55 dB` | `4.68 dB` | `30.47 dB` | **`44.89 dB`** | **`77.49 dB`** | **`0.002150`** (`8.16%`) |
| `+26.0 dBm` | `21.78 dB` | `4.59 dB` | `22.63 dB` | **`44.30 dB`** | **`76.90 dB`** | **`0.002436`** (`8.27%`) |
| `+28.0 dBm` | `13.37 dB` | `4.52 dB` | `19.97 dB` | **`41.78 dB`** | **`74.38 dB`** | **`0.003181`** (`8.59%`) |
| `+30.0 dBm` | `3.66 dB` | `4.67 dB` | `24.75 dB` | **`29.83 dB`** | **`62.43 dB`** | **`0.027193`** (`16.06%`) |

### Deep Monte Carlo Desired Uplink 64-QAM BER vs. SNR at `+26.0 dBm` Simultaneous TX (`1,566,720` Bits / SNR Point Across `16` Independent Urban Clutter Realizations)

| Desired Uplink SNR | No Digital SIC | Memoryless Poly-7 | Linear 12-Tap FIR | Aligned `MP-40` (Observed Errs) | Proposed `Q2.13` `GMP-56` (`95%` Wilson CI, Errs) | Ideal SI-Free AWGN Bound |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `10.0 dB` | `0.47075` | `0.44457` | `0.21247` | `0.203515` (`318851` errs) | **`0.153070`** (`[0.152507, 0.153635]`, `239818` errs) | `0.152718` |
| `13.0 dB` | `0.47031` | `0.44511` | `0.18256` | `0.170976` (`267871` errs) | **`0.097585`** (`[0.097121, 0.098050]`, `152888` errs) | `0.096970` |
| `16.0 dB` | `0.47013` | `0.44469` | `0.16258` | `0.148984` (`233416` errs) | **`0.050294`** (`[0.049952, 0.050637]`, `78796` errs) | `0.049069` |
| `19.0 dB` | `0.47078` | `0.44434` | `0.15168` | `0.136564` (`213958` errs) | **`0.016579`** (`[0.016380, 0.016780]`, `25974` errs) | `0.015106` |
| `22.0 dB` | `0.47099` | `0.44429` | `0.14463` | `0.129593` (`203036` errs) | **`0.002416`** (`[0.002340, 0.002494]`, `3785` errs) | `0.001761` |
| `25.0 dB` | `0.47072` | `0.44514` | `0.14225` | `0.126192` (`197708` errs) | **`0.000088`** (`[0.000075, 0.000104]`, `138` errs) | `0.000030` |

![Stage 2 PA & SNR Ablation](docs/figures/fig3_gan_pa_power_and_snr_sic_ablation.png)

![Stage 2 & 4 Uplink 64-QAM Constellations](docs/figures/fig4_ibfd_64qam_constellations.png)

---

## 3. Stage 3 — Programmatic Simulink & HDL Coder `238-DSP48E2` `GMP-56` RTL

[`03_simulink_rtl/build_simulink_fullduplex_sic.m`](03_simulink_rtl/build_simulink_fullduplex_sic.m) programmatically constructs [`ibfd_nl_sic_240dsp.slx`](03_simulink_rtl/export/ibfd_nl_sic_240dsp.slx), simulates all `4,096` complex samples (`8,192` `Q2.13` words) verifying **`0 / 8,192` bit-exact mismatches**, and invokes **Simulink HDL Coder (`makehdl`)** to emit pure synthesizable Verilog ([`IBFD_NL_SIC_240DSP_DUT.v`](03_simulink_rtl/hdlsrc/ibfd_nl_sic_240dsp/IBFD_NL_SIC_240DSP_DUT.v)):
- **Stage A (`14` multipliers, Cycles `0 -> 8`):** Pipelined envelope ladder computing `$\lvert x[n]\rvert^2, \lvert x[n]\rvert^4, \lvert x[n]\rvert^6$` and all `44` nonlinear aligned + cross-lag complex Volterra basis streams alongside `12` linear delay taps (`56` complex basis streams total).
- **Stage B (`224` multipliers, Cycles `8 -> 14`):** Fully unrolled `56`-tap complex inner product (`56 × 4 = 224` parallel `16×16` multipliers + 3-stage registered radix-4 adder tree `56 -> 14 -> 4 -> 1`) subtracting `$\hat{y}_{\mathrm{SI}}[n]$` from `$y_{\mathrm{RX}}[n]$` at **`II = 1` sample per clock**.

![Stage 3 Simulink 238-DSP GMP-56 Architecture](docs/figures/fig5_simulink_240dsp_gmp56_architecture.png)

---

## 4. Stage 4 — Live Zynq UltraScale+ AUP-ZU3 Silicon-in-the-Loop Verification

[`04_fpga_hil/build_zu3_fullduplex_dma.tcl`](04_fpga_hil/build_zu3_fullduplex_dma.tcl) packages the generated Verilog inside [`ibfd_axis_dma_top.v`](04_fpga_hil/rtl/ibfd_axis_dma_top.v) (`14` weight-header beats + `2,048` dual-sample `128-bit` `AXI4-Stream` payload beats) and synthesizes/routes the physical bitstream in **AMD Vivado 2026.1**. [`04_fpga_hil/run_hil_fullduplex_zu3.py`](04_fpga_hil/run_hil_fullduplex_zu3.py) flashes the connected **Real Digital AUP-ZU3** over USB-JTAG and runs an **ARMv8-A EL3 bare-metal benchmark** with MMU + L1/L2 write-back D-Cache + **128-bit ARMv8 NEON SIMD (`<arm_neon.h>`)** enabled:

| Execution Engine on Physical `XCZU3EG-2-E` | 4,096-Sample Latency | Sustained Baseband Rate | Speedup of `238-DSP` PL | Bit-Exact Parity |
| :--- | :---: | :---: | :---: | :---: |
| ARM Cortex-A53 (`-O3` Scalar, D-Cache Disabled) | `112944.80 µs` | `0.04 Msps` | `3743.61×` | Reference |
| ARM Cortex-A53 (`-O3` Scalar, **EL3 MMU + L1/L2 D-Cache ON**) | `1989.28 µs` | `2.06 Msps` | `65.94×` | `0` errors |
| ARM Cortex-A53 (`-O3` Hardware `float32` FPU, **L1/L2 D-Cache ON**) | `2695.82 µs` | `1.52 Msps` | `89.35×` | FP32 baseline |
| **ARM Cortex-A53 (`-O3` Hand-Vectorized 128-Bit ARMv8 NEON SIMD, L1/L2 ON)** | **`1952.82 µs`** | **`2.10 Msps`** | **`64.73×` (Fair Baseline)** | **`0 / 8,192` errors** |
| **AUP-ZU3 `238-DSP48E2` PL Accelerator (End-to-End `S_AXI_LPD` OCM DMA)** | **`30.170 µs`** | **`135.76 Msps` (`~110.5 MHz`)** | **`1.00×` (Measured DMA)** | **`0 / 8,192` (`100/100` frames)** |
| **AUP-ZU3 `238-DSP48E2` PL Core (`4126` Clocks @ `150.00 MHz`)** | **`27.507 µs`** | **`148.91 Msps` (`~121.2 MHz`)** | — | **`CRC-32 = 0x0120F1A6`** |

> [!NOTE]
> **Honest Real-Time `122.88 Msps` (`100 MHz`), Memory, & Multiplier-to-`DSP48E2` Accounting:**
> 1. **Real-Time Throughput:** At `122.88 Msps`, `4,096` complex I/Q samples correspond to a **`33.33 µs`** air-interface sub-slot. Each `128-bit` `S_AXI_LPD` input beat carries `2` complex samples (`x_tx` and `y_rx` interleaved, `2,062` beats total = `4126` active PL clocks = **`27.507 µs`** PL core time, **`30.170 µs`** end-to-end OCM DMA at `150.00 MHz`), sustaining **`135.8 Msps` (`~110.5 MHz` real-time NR carrier bandwidth, or `1.10×` of `122.88 Msps`)** over a single `128-bit` OCM DMA stream.
> 2. **Coefficient Memory & Host Calibration Cost:** The `56` complex `Q2.13` Volterra weights occupy **`224 bytes` (`56 × 2 × int16`)** per frame, streamed zero-stall in the `14`-beat (`224 B`) in-band `AXI4-Stream` header. Solving the `56×56` complex Hermitian Cholesky (`LL^H`) calibration normal equations on the on-chip ARM Cortex-A53 (`EL3 MMU + L1/L2 WB D-Cache + FPU`) takes **`317.97 µs`** per coherence interval (amortized across thousands of sub-slots as GaN PA temperature and urban clutter evolve on millisecond timescales).
> 3. **Algorithmic Multipliers vs. Implemented `DSP48E2` Slices:** The Simulink datapath (`IBFD_NL_SIC_240DSP_DUT`, named for its `~240-DSP` architectural budget) instantiates exactly **`238` signed `16×16` fixed-point multipliers** (`14` in the Stage-A envelope/basis ladder + `224` in the Stage-B `56×4` complex inner product), while post-route Vivado synthesis maps **`312 / 360` (`86.7%`) physical `DSP48E2` slices** (`238` multiplier slices + `74` wide accumulator/adder-tree `DSP48E2` ALUs).

![Stage 4 Live AUP-ZU3 Silicon Benchmark](docs/figures/fig6_live_aup_zu3_ibfd_silicon_benchmark.png)

---

## Repository Layout & Clean-Clone Verification

```text
fr3-fullduplex-nl-sic-simulink-aup-zu3/
├── 01_hfss_fullduplex/          # Ansys HFSS 2025 R2 8-Port (4TX+4RX) 8.40 GHz script & committed .s8p
├── 02_sionna_fullduplex/        # Sionna RT 2.2.1 CUDA AD clutter nulling, GaN PA GMP-56 & 100 frame CRCs
├── 03_simulink_rtl/             # Programmatic Simulink model generator & HDL Coder Verilog RTL (238 DSPs)
├── 04_fpga_hil/                 # AXI4-Stream wrapper, xsim TB, Vivado Tcl & live AUP-ZU3 HIL + ARMv8 NEON
├── 05_figures_audit/            # 300-DPI IEEE figure suite & publication README generator
├── 06_blender_60s_film/         # 60-second (1,440-frame) 1920x1080 Blender 5.2 Cycles OptiX showcase pipeline
├── docs/
│   ├── figures/                 # 6 publication-grade 300-DPI PNG figures
│   └── video/                   # Full 60s 1080p MP4 + inline animated showcase GIF
└── tests/
    └── verify_project7_fullduplex.py  # Independent physics, Touchstone passivity & bit-exact silicon audit
```

Run the independent clean-clone mathematical & hardware verification suite (requires only Python + `numpy`):

```bash
python tests/verify_project7_fullduplex.py
```
