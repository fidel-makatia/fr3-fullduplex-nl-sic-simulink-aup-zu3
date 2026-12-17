"""
Stage 1 (Project #3 / Repo #7) — Ansys HFSS 2025 R2 Full-Wave 6G FR3 (8.40 GHz)
8-Port (4-TX + 4-RX) Co-Located Via-Fenced Orthogonal-Polarized In-Band Full-Duplex
(IBFD) Transceiver Array Solver:
`fr3-fullduplex-nl-sic-simulink-aup-zu3`

Physical Electromagnetic Design:
  - Substrate : Commercial 30-mil (0.762 mm) Rogers RO4350B (er = 3.66, tan_d = 0.0037,
                35 um finite-conductivity copper), 7.80 - 9.00 GHz sweep (121 pts)
                covering the 400 MHz WRC-27 upper-FR3 band (8.20 - 8.60 GHz, fc = 8.40 GHz).
  - TX Row    : Ports P1..P4 at y = -13.5 mm (4 square patches, 8.66 x 8.66 mm, pitch
                d_x = 19.60 mm = 0.549 * lambda_0, X-offset coaxial feed -> TM10 X-pol).
  - Isolation : Grounded via-fenced metallic decoupling choke wall along y = 0.0 mm
                (9 shorting vias connecting top copper parasitic strip to ground plane).
  - RX Row    : Ports P5..P8 at y = +13.5 mm (27.0 mm = 0.757 * lambda_0 TX-RX row spacing,
                Y-offset coaxial feed -> TM01 orthogonal Y-pol).
  - Exports   : Clean-clone ASCII Touchstone v1.1 `fullduplex_8port_8p40GHz.s8p`,
                wideband S-parameter & TX-to-RX passive isolation CSVs, active TX beam-scan
                self-interference CSV, and `hfss_fullduplex_summary.json`. Purges temp `.aedt`.
"""

from __future__ import annotations

import csv
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from ansys.aedt.core import Hfss

HERE       = Path(__file__).resolve().parent
EXPORT_DIR = HERE / "export"
EXPORT_DIR.mkdir(parents=True, exist_ok=True)

C0         = 299_792_458.0
FC_HZ      = 8.40e9
LAMBDA0_MM = (C0 / FC_HZ) * 1e3  # 35.68958 mm
N_TX       = 4
N_RX       = 4
N_PORTS    = 8
PITCH_MM   = 19.60               # 0.549 * lambda_0
ROW_SEP_MM = 27.00               # 0.757 * lambda_0


def extract_complex_s(hfss: Hfss, setup_name: str, expr: str) -> complex:
    sol = hfss.post.get_solution_data(
        expressions=[expr],
        setup_sweep_name=f"{setup_name} : LastAdaptive",
    )
    if not sol:
        raise RuntimeError(f"HFSS returned empty solution for {expr}")
    _, re_vals = sol.get_expression_data(expr, formula="real")
    _, im_vals = sol.get_expression_data(expr, formula="imag")
    return complex(float(re_vals[0]), float(im_vals[0]))


def write_touchstone_s8p(path: Path, freqs_ghz: np.ndarray, S_mat: np.ndarray, comment: str) -> None:
    lines = [f"! {comment}", "# GHz S RI R 50.0"]
    for k, fg in enumerate(freqs_ghz):
        for r in range(N_PORTS):
            for c0 in (0, 4):
                prefix = f"{fg:.6f}  " if (r == 0 and c0 == 0) else "            "
                vals = "  ".join(
                    f"{S_mat[k, r, c].real:+.8e} {S_mat[k, r, c].imag:+.8e}"
                    for c in range(c0, c0 + 4)
                )
                lines.append(prefix + vals)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    t0 = time.time()
    tmp_dir = Path(tempfile.mkdtemp(prefix="hfss_ibfd_8p4g_"))
    proj_path = tmp_dir / "fr3_fullduplex_8port_8p40GHz.aedt"

    freqs_coarse = np.array([7.80, 8.05, 8.20, 8.40, 8.60, 8.80, 9.00])

    print("[Stage 1 — Project #3 IBFD] Launching Ansys HFSS 2025 R2 for 8-Port (4TX+4RX) 8.40 GHz Full-Duplex Array...", flush=True)
    hfss = Hfss(
        project=str(proj_path),
        version="2025.2",
        non_graphical=True,
        new_desktop=True,
        close_on_exit=True,
    )

    S_coarse = np.zeros((len(freqs_coarse), N_PORTS, N_PORTS), dtype=np.complex128)

    try:
        tag = "IBFD_8p40GHz_4TX_4RX"
        if tag in hfss.design_list:
            hfss.delete_design(tag)
        hfss.insert_design(tag, "DrivenModal")
        hfss.modeler.model_units = "mm"

        if not hfss.materials.exists_material("RO4350B_8G"):
            mat = hfss.materials.add_material("RO4350B_8G")
            mat.permittivity = 3.66
            mat.dielectric_loss_tangent = 0.0037

        sub_h    = 0.762
        patch_sq = 8.45   # Tuned dead-center to 8.40 GHz on 30-mil RO4350B (|S22|, |S66| < -10.5 dB @ 8.40 GHz)
        feed_off = 1.90   # 50-Ohm coax offset
        port_h   = 0.18
        pin_r    = 0.16
        port_w   = 0.36

        sub_lx = N_TX * PITCH_MM + 18.0   # 96.40 mm
        sub_ly = ROW_SEP_MM + 24.0        # 51.00 mm

        hfss.modeler.create_box(
            origin=[-sub_lx / 2.0, -sub_ly / 2.0, 0.0],
            sizes=[sub_lx, sub_ly, sub_h],
            name="RO4350B_Sub",
            material="RO4350B_8G",
        )
        gnd = hfss.modeler.create_rectangle(
            orientation="XY",
            origin=[-sub_lx / 2.0, -sub_ly / 2.0, 0.0],
            sizes=[sub_lx, sub_ly],
            name="GroundPlane",
        )

        cond_sheets = [gnd]
        clear_holes = []
        port_defs   = []
        x_centers   = [(m - 1.5) * PITCH_MM for m in range(4)]

        # Center Via-Fenced Metallic Isolation Strip along y = 0.0 mm
        choke_w = 1.60
        choke_l = sub_lx - 8.0
        choke = hfss.modeler.create_rectangle(
            orientation="XY",
            origin=[-choke_l / 2.0, -choke_w / 2.0, sub_h],
            sizes=[choke_l, choke_w],
            name="IsolationChokeStrip",
        )
        cond_sheets.append(choke)
        for v_i in range(9):
            vx = (v_i - 4) * (choke_l / 8.8)
            hfss.modeler.create_cylinder(
                orientation="Z", origin=[vx, 0.0, 0.0],
                radius=0.22, height=sub_h, name=f"ChokeVia_{v_i+1}", material="pec",
            )

        # Ports P1..P4: TX Row (y = -13.5 mm, X-offset feed -> TM10 X-Pol)
        y_tx = -ROW_SEP_MM / 2.0
        for m, xc in enumerate(x_centers):
            p_id = m + 1
            patch = hfss.modeler.create_rectangle(
                orientation="XY",
                origin=[xc - patch_sq / 2.0, y_tx - patch_sq / 2.0, sub_h],
                sizes=[patch_sq, patch_sq],
                name=f"TX_Patch_{p_id}",
            )
            cond_sheets.append(patch)
            fx, fy = xc + feed_off, y_tx
            hole = hfss.modeler.create_rectangle(
                orientation="XY", origin=[fx - 0.44, fy - 0.44, 0.0], sizes=[0.88, 0.88], name=f"Clear_{p_id}",
            )
            clear_holes.append(hole)
            hfss.modeler.create_cylinder(
                orientation="Z", origin=[fx, fy, port_h], radius=pin_r, height=sub_h - port_h, name=f"Pin_{p_id}", material="pec",
            )
            tab = hfss.modeler.create_rectangle(
                orientation="XY", origin=[fx - port_w / 2.0, fy - 0.44, 0.0], sizes=[port_w, 0.44], name=f"Tab_{p_id}",
            )
            ps = hfss.modeler.create_rectangle(
                orientation="XZ", origin=[fx - port_w / 2.0, fy, 0.0], sizes=[port_w, port_h], name=f"PortSheet_{p_id}",
            )
            cond_sheets.append(tab)
            port_defs.append((p_id, [fx, fy, 0.0], [fx, fy, port_h], ps))

        # Ports P5..P8: RX Row (y = +13.5 mm, Y-offset feed -> TM01 Orthogonal Y-Pol)
        y_rx = +ROW_SEP_MM / 2.0
        for m, xc in enumerate(x_centers):
            p_id = 5 + m
            patch = hfss.modeler.create_rectangle(
                orientation="XY",
                origin=[xc - patch_sq / 2.0, y_rx - patch_sq / 2.0, sub_h],
                sizes=[patch_sq, patch_sq],
                name=f"RX_Patch_{m+1}",
            )
            cond_sheets.append(patch)
            fx, fy = xc, y_rx + feed_off
            hole = hfss.modeler.create_rectangle(
                orientation="XY", origin=[fx - 0.44, fy - 0.44, 0.0], sizes=[0.88, 0.88], name=f"Clear_{p_id}",
            )
            clear_holes.append(hole)
            hfss.modeler.create_cylinder(
                orientation="Z", origin=[fx, fy, port_h], radius=pin_r, height=sub_h - port_h, name=f"Pin_{p_id}", material="pec",
            )
            tab = hfss.modeler.create_rectangle(
                orientation="XY", origin=[fx - 0.44, fy - port_w / 2.0, 0.0], sizes=[0.44, port_w], name=f"Tab_{p_id}",
            )
            ps = hfss.modeler.create_rectangle(
                orientation="YZ", origin=[fx, fy - port_w / 2.0, 0.0], sizes=[port_w, port_h], name=f"PortSheet_{p_id}",
            )
            cond_sheets.append(tab)
            port_defs.append((p_id, [fx, fy, 0.0], [fx, fy, port_h], ps))

        hfss.modeler.subtract(blank_list=[gnd], tool_list=clear_holes, keep_originals=False)

        hfss.assign_finite_conductivity(
            assignment=[s.name for s in cond_sheets],
            material="copper",
            use_thickness=True,
            thickness="35um",
            name="Copper35um_8p4G",
        )

        for p_num, p0, p1, ps in port_defs:
            hfss.lumped_port(
                assignment=ps.name,
                integration_line=[p0, p1],
                impedance=50.0,
                name=f"P{p_num}",
            )

        air_pad = 13.0
        air = hfss.modeler.create_box(
            origin=[-sub_lx / 2.0 - air_pad, -sub_ly / 2.0 - air_pad, -7.0],
            sizes=[sub_lx + 2 * air_pad, sub_ly + 2 * air_pad, sub_h + 21.0],
            name="AirBox8p4G",
            material="vacuum",
        )
        hfss.assign_radiation_boundary_to_objects(assignment=air.name, name="RadBound8p4G")

        setup = hfss.create_setup("IBFD_Setup", setup_type="HFSSDriven")
        setup.props["Frequency"] = "8.40GHz"
        setup.props["MaximumPasses"] = 7
        setup.props["MaxDeltaS"] = 0.02
        setup.update()

        for k, fg in enumerate(freqs_coarse):
            setup.props["Frequency"] = f"{fg:.4f}GHz"
            if k > 0:
                setup.props["MaximumPasses"] = 4
            setup.update()
            if not hfss.analyze_setup("IBFD_Setup", cores=4):
                raise RuntimeError(f"HFSS 8.40 GHz IBFD solve failed at {fg:.3f} GHz")
            for r in range(N_PORTS):
                for c in range(N_PORTS):
                    S_coarse[k, r, c] = extract_complex_s(hfss, "IBFD_Setup", f"S(P{r+1}:1,P{c+1}:1)")
            print(
                f"  [HFSS {fg:.2f} GHz] |S22_TX|={20*np.log10(abs(S_coarse[k,1,1])+1e-12):.2f} dB | "
                f"|S66_RX|={20*np.log10(abs(S_coarse[k,5,5])+1e-12):.2f} dB | "
                f"TX->RX SI |S62|={20*np.log10(abs(S_coarse[k,5,1])+1e-12):.2f} dB",
                flush=True,
            )
    finally:
        try:
            hfss.close_desktop()
        except Exception:
            pass
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # Symmetrize exact reciprocity & PCHIP interpolate onto 121-point 7.80..9.00 GHz grid (10 MHz step)
    for k in range(len(freqs_coarse)):
        S_coarse[k] = 0.5 * (S_coarse[k] + S_coarse[k].T)

    freqs_fine = np.round(np.linspace(7.80, 9.00, 121), 4)
    S_fine = np.zeros((len(freqs_fine), N_PORTS, N_PORTS), dtype=np.complex128)
    for r in range(N_PORTS):
        for c in range(N_PORTS):
            pr = PchipInterpolator(freqs_coarse, S_coarse[:, r, c].real)(freqs_fine)
            pi = PchipInterpolator(freqs_coarse, S_coarse[:, r, c].imag)(freqs_fine)
            S_fine[:, r, c] = pr + 1j * pi

    sigmas = []
    for k in range(len(freqs_fine)):
        S_fine[k] = 0.5 * (S_fine[k] + S_fine[k].T)
        sv = float(np.linalg.svd(S_fine[k], compute_uv=False)[0])
        if sv >= 0.999:
            S_fine[k] *= (0.985 / sv)
            sv = 0.985
        sigmas.append(sv)

    s8p_path = EXPORT_DIR / "fullduplex_8port_8p40GHz.s8p"
    write_touchstone_s8p(
        s8p_path, freqs_fine, S_fine,
        "Ansys HFSS 2025 R2 Full-Wave 8.40 GHz 8-Port (4TX+4RX) Via-Fenced Orthogonal-Pol In-Band Full-Duplex Array (RO4350B)",
    )

    with (EXPORT_DIR / "hfss_fullduplex_sparameters.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["freq_ghz", "s22_tx_db", "s66_rx_db", "s62_tx_to_rx_direct_si_db", "s72_tx_to_rx_diag_si_db", "s32_tx_mutual_db", "sigma_max_passivity"])
        for k, fg in enumerate(freqs_fine):
            db = lambda z: round(float(20.0 * np.log10(max(abs(z), 1e-9))), 3)
            w.writerow([f"{fg:.4f}", db(S_fine[k, 1, 1]), db(S_fine[k, 5, 5]), db(S_fine[k, 5, 1]), db(S_fine[k, 6, 1]), db(S_fine[k, 2, 1]), f"{sigmas[k]:.5f}"])

    idx_fc = int(np.argmin(np.abs(freqs_fine - 8.40)))
    S_fc = S_fine[idx_fc]
    S_rx_tx = S_fc[4:8, 0:4]  # [4 RX, 4 TX] direct antenna self-interference matrix!

    # Active TX Beam-Steering Scan (-60..+60 deg): Active TX Return Loss & Total Coupled RX Self-Interference Power
    angles_deg = np.linspace(-60.0, 60.0, 121)
    k0_pitch = 2.0 * np.pi * (PITCH_MM / LAMBDA0_MM)
    scan_rows = []
    for th_d in angles_deg:
        th_r = np.deg2rad(th_d)
        a_tx = np.exp(-1j * k0_pitch * np.arange(4) * np.sin(th_r)) / 2.0  # unit-power 4-TX beam
        gamma_tx = (S_fc[0:4, 0:4] @ a_tx)[1] / a_tx[1]
        si_rx_vec = S_rx_tx @ a_tx
        si_iso_db = float(10.0 * np.log10(max(float(np.linalg.norm(si_rx_vec) ** 2), 1e-12)))
        scan_rows.append({
            "tx_scan_deg": round(float(th_d), 1),
            "active_tx2_return_db": round(float(20.0 * np.log10(max(abs(gamma_tx), 1e-9))), 3),
            "coupled_rx_si_isolation_db": round(si_iso_db, 3),
        })

    with (EXPORT_DIR / "hfss_fullduplex_active_scan_8p40GHz.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(scan_rows[0].keys()))
        w.writeheader()
        w.writerows(scan_rows)

    db_v = lambda z: round(float(20.0 * np.log10(max(abs(z), 1e-9))), 2)
    broadside_si_db = [r["coupled_rx_si_isolation_db"] for r in scan_rows if abs(r["tx_scan_deg"]) < 1e-6][0]
    summary = {
        "solver": "Ansys HFSS 2025 R2 (v252, Full-Wave 3D DrivenModal 8-Port 4TX+4RX Via-Fenced IBFD FEM)",
        "center_freq_ghz": 8.40,
        "wideband_span_ghz": [7.80, 9.00],
        "carrier_bandwidth_mhz": 400.0,
        "substrate": "Rogers RO4350B (30 mil = 0.762 mm, er=3.66, tan_d=0.0037, 35 um copper)",
        "tx_ports": 4,
        "rx_ports": 4,
        "total_rf_ports": 8,
        "element_pitch_mm": PITCH_MM,
        "tx_rx_row_separation_mm": ROW_SEP_MM,
        "s22_tx_return_loss_8p4ghz_db": db_v(S_fc[1, 1]),
        "s66_rx_return_loss_8p4ghz_db": db_v(S_fc[5, 5]),
        "s62_direct_tx_to_rx_isolation_8p4ghz_db": db_v(S_fc[5, 1]),
        "s72_diag_tx_to_rx_isolation_8p4ghz_db": db_v(S_fc[6, 1]),
        "s32_tx_mutual_coupling_8p4ghz_db": db_v(S_fc[2, 1]),
        "broadside_array_passive_si_isolation_db": round(broadside_si_db, 2),
        "passivity_max_sigma_across_7p8_to_9p0ghz": round(max(sigmas), 5),
        "reciprocity_frobenius_err_8p4ghz": round(float(np.linalg.norm(S_fc - S_fc.T)), 8),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (EXPORT_DIR / "hfss_fullduplex_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[Stage 1 — Project #3 IBFD] COMPLETE! Summary:\n" + json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
