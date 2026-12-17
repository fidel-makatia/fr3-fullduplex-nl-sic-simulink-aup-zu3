"""
Stage 6A (Project #3 / Repo #7) — Photorealistic 60.0-Second (1,440-Frame @ 24 fps)
Native 1920x1080 Blender 5.2 Cycles OptiX 3D Digital Twin Renderer:
`fr3-fullduplex-nl-sic-simulink-aup-zu3`

Pure NVIDIA GeForce RTX 4070 Laptop GPU VRAM Execution (`OPTIX`, `use_auto_tile = False`):
  - Downtown Austin Congress Ave Illuminated Glass Towers, Concrete Facades, & Wet Asphalt.
  - Ansys HFSS 2025 R2 8.40 GHz 8-Port (4-TX V-Pol + 4-RX H-Pol) Rogers RO4350B In-Band
    Full-Duplex Array featuring the 19-via copper Electromagnetic Isolation Fence & DGS slots,
    with keyframed 24-step Sionna RT CUDA AD (`dr.backward()`) clutter-nulling orientation.
  - Simultaneous Same-Frequency (`8.40 GHz`) Full-Duplex Scene: Downlink 6G Sedan receiving
    `+26 dBm` GaN PA TX beam (amber-gold), Uplink Autonomous Rover transmitting weak 64-QAM
    desired signal (emerald-green), and nulled specular urban building clutter bounces (crimson).
  - Floating 3D Volumetric 56-Basis Generalized Memory Polynomial (`GMP-56`) Volterra Weight
    Spectrum (`k=1` Linear, `k=3,5,7` Aligned Memory, and `16` Cross-Lag Envelope Taps).
  - Photorealistic Real Digital AUP-ZU3 (`XCZU3EG`) PCB Digital Twin with `bmesh`-batched
    `238 / 360` active `DSP48E2` silicon tiles (`66.1%`), `128-bit` `AXI_DMA` buses, and 4 LEDs.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
import mathutils

HERE     = Path(__file__).resolve().parent
ROOT     = HERE.parent
SIO_DIR  = ROOT / "02_sionna_fullduplex"
HIL_EXP  = ROOT / "04_fpga_hil" / "export"
MESH_DIR = SIO_DIR / "scene" / "meshes"


def parse_cli_args() -> argparse.Namespace:
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--end", type=int, default=1440)
    ap.add_argument("--samples", type=int, default=14)
    ap.add_argument("--single", type=int, default=0)
    return ap.parse_args(argv)


def configure_rtx_optix_only(samples: int) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"

    prefs = bpy.context.preferences
    prefs.system.memory_cache_limit = 512
    cprefs = prefs.addons["cycles"].preferences
    cprefs.compute_device_type = "OPTIX"
    cprefs.get_devices()

    optix_found = False
    for dev in cprefs.devices:
        if dev.type == "OPTIX" and ("NVIDIA" in dev.name.upper() or "RTX" in dev.name.upper()):
            dev.use = True
            optix_found = True
            print(f"[Cycles-OptiX] ENABLED GPU ONLY: {dev.name} ({dev.type})", flush=True)
        else:
            dev.use = False

    if not optix_found:
        raise RuntimeError("NVIDIA OptiX GPU not found! Refusing CPU fallback.")

    scene.cycles.device = "GPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.05
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPTIX"
    scene.cycles.max_bounces = 3
    scene.cycles.diffuse_bounces = 1
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 2
    scene.cycles.transparent_max_bounces = 2
    scene.cycles.use_auto_tile = False

    scene.render.resolution_x = 1920
    scene.render.resolution_y = 1080
    scene.render.resolution_percentage = 100
    scene.render.fps = 24
    scene.render.use_persistent_data = True
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 2
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"

    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        scene.view_settings.view_transform = "Filmic"
    scene.view_settings.exposure = -0.06


def smooth_and_bevel(obj: bpy.types.Object, bevel_width: float = 0.0, segments: int = 2) -> None:
    if obj.type == "MESH":
        for poly in obj.data.polygons:
            poly.use_smooth = True
        if bevel_width > 0.0:
            bev = obj.modifiers.new(name="Bevel", type="BEVEL")
            bev.width = bevel_width
            bev.segments = segments
            bev.limit_method = "ANGLE"


def make_pbr_mat(
    name: str,
    base_color: tuple[float, float, float, float],
    roughness: float = 0.45,
    metallic: float = 0.0,
    emission_color: tuple[float, float, float, float] | None = None,
    emission_strength: float = 0.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = base_color
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if emission_color is not None and emission_strength > 0.0:
        bsdf.inputs["Emission Color"].default_value = emission_color
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def make_asphalt_mat() -> bpy.types.Material:
    mat = bpy.data.materials.new(name="AustinWetAsphalt_IBFD")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    tc = nt.nodes.new("ShaderNodeTexCoord")

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 1.65
    noise.inputs["Detail"].default_value = 10.0

    grain = nt.nodes.new("ShaderNodeTexNoise")
    grain.inputs["Scale"].default_value = 32.0
    grain.inputs["Detail"].default_value = 6.0

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.36
    ramp.color_ramp.elements[0].color = (0.08, 0.08, 0.09, 1.0)
    ramp.color_ramp.elements[1].position = 0.70
    ramp.color_ramp.elements[1].color = (0.45, 0.45, 0.47, 1.0)

    c_ramp = nt.nodes.new("ShaderNodeValToRGB")
    c_ramp.color_ramp.elements[0].color = (0.024, 0.027, 0.033, 1.0)
    c_ramp.color_ramp.elements[1].color = (0.056, 0.060, 0.068, 1.0)

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.11

    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(tc.outputs["Object"], grain.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(noise.outputs["Fac"], c_ramp.inputs["Fac"])
    nt.links.new(grain.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(c_ramp.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Roughness"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def make_lit_building_concrete_mat() -> bpy.types.Material:
    mat = bpy.data.materials.new(name="AustinLitConcrete_IBFD")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (0.28, 0.28, 0.32)

    wave_xy = nt.nodes.new("ShaderNodeTexWave")
    wave_xy.wave_type = "BANDS"
    wave_xy.bands_direction = "DIAGONAL"
    wave_xy.inputs["Scale"].default_value = 2.2

    wave_z = nt.nodes.new("ShaderNodeTexWave")
    wave_z.wave_type = "BANDS"
    wave_z.bands_direction = "Z"
    wave_z.inputs["Scale"].default_value = 1.65

    win_mul = nt.nodes.new("ShaderNodeMath")
    win_mul.operation = "MULTIPLY"

    col_ramp = nt.nodes.new("ShaderNodeValToRGB")
    col_ramp.color_ramp.elements[0].position = 0.30
    col_ramp.color_ramp.elements[0].color = (0.20, 0.20, 0.19, 1.0)
    col_ramp.color_ramp.elements[1].position = 0.62
    col_ramp.color_ramp.elements[1].color = (1.0, 0.78, 0.45, 1.0)

    em_ramp = nt.nodes.new("ShaderNodeValToRGB")
    em_ramp.color_ramp.elements[0].position = 0.48
    em_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    em_ramp.color_ramp.elements[1].position = 0.72
    em_ramp.color_ramp.elements[1].color = (1.0, 0.76, 0.43, 1.0)

    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], wave_xy.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], wave_z.inputs["Vector"])
    nt.links.new(wave_xy.outputs["Fac"], win_mul.inputs[0])
    nt.links.new(wave_z.outputs["Fac"],  win_mul.inputs[1])
    nt.links.new(win_mul.outputs["Value"], col_ramp.inputs["Fac"])
    nt.links.new(win_mul.outputs["Value"], em_ramp.inputs["Fac"])
    nt.links.new(col_ramp.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(em_ramp.outputs["Color"],  bsdf.inputs["Emission Color"])
    bsdf.inputs["Roughness"].default_value = 0.34
    bsdf.inputs["Emission Strength"].default_value = 1.20
    return mat


def make_glass_tower_mat() -> bpy.types.Material:
    mat = bpy.data.materials.new(name="AustinCurtainGlass_IBFD")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (0.34, 0.34, 0.30)

    w_xy = nt.nodes.new("ShaderNodeTexWave")
    w_xy.wave_type = "BANDS"
    w_xy.bands_direction = "DIAGONAL"
    w_xy.inputs["Scale"].default_value = 2.6

    w_z = nt.nodes.new("ShaderNodeTexWave")
    w_z.wave_type = "BANDS"
    w_z.bands_direction = "Z"
    w_z.inputs["Scale"].default_value = 1.8

    g_mul = nt.nodes.new("ShaderNodeMath")
    g_mul.operation = "MULTIPLY"

    g_ramp = nt.nodes.new("ShaderNodeValToRGB")
    g_ramp.color_ramp.elements[0].position = 0.25
    g_ramp.color_ramp.elements[0].color = (0.05, 0.13, 0.22, 1.0)
    g_ramp.color_ramp.elements[1].position = 0.72
    g_ramp.color_ramp.elements[1].color = (0.45, 0.80, 0.96, 1.0)

    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], w_xy.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], w_z.inputs["Vector"])
    nt.links.new(w_xy.outputs["Fac"], g_mul.inputs[0])
    nt.links.new(w_z.outputs["Fac"],  g_mul.inputs[1])
    nt.links.new(g_mul.outputs["Value"], g_ramp.inputs["Fac"])
    nt.links.new(g_ramp.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(g_ramp.outputs["Color"], bsdf.inputs["Emission Color"])
    bsdf.inputs["Metallic"].default_value = 0.82
    bsdf.inputs["Roughness"].default_value = 0.06
    bsdf.inputs["Emission Strength"].default_value = 0.68
    return mat


def setup_golden_dusk_world() -> None:
    world = bpy.data.worlds.new("AustinIBFDDusk")
    bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    bg = nt.nodes.new("ShaderNodeBackground")
    sky = nt.nodes.new("ShaderNodeTexSky")
    try:
        sky.sky_type = "MULTIPLE_SCATTERING"
    except Exception:
        sky.sky_type = "SINGLE_SCATTERING"
    sky.sun_elevation = math.radians(7.2)
    sky.sun_rotation = math.radians(142.0)
    bg.inputs["Strength"].default_value = 0.62

    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    bpy.ops.object.light_add(type="SUN", location=(22.0, 88.0, 62.0))
    sun = bpy.context.active_object
    sun.data.energy = 2.9
    sun.data.color = (1.0, 0.84, 0.66)
    sun.data.angle = math.radians(1.4)
    sun.rotation_euler = (math.radians(76.0), math.radians(11.0), math.radians(142.0))


def import_ply_mesh(ply_path: Path, name: str, mat: bpy.types.Material) -> bpy.types.Object:
    bpy.ops.wm.ply_import(filepath=str(ply_path))
    obj = bpy.context.active_object
    obj.name = name
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    return obj


def add_streetlamps_and_corridor() -> None:
    mat_pole = make_pbr_mat("LampPoleSteel", (0.14, 0.15, 0.17, 1.0), roughness=0.30, metallic=0.90)
    mat_bulb = make_pbr_mat("WarmLEDLamp", (1.0, 0.88, 0.68, 1.0), roughness=0.2, emission_color=(1.0, 0.84, 0.58, 1.0), emission_strength=10.0)
    mat_line = make_pbr_mat("RoadStripePaint", (0.86, 0.70, 0.16, 1.0), roughness=0.50)
    mat_curb = make_pbr_mat("SidewalkCurb", (0.24, 0.24, 0.25, 1.0), roughness=0.68)

    u_bore = mathutils.Vector((-0.2980, -0.9546, 0.0)).normalized()
    u_perp = mathutils.Vector((0.9546, -0.2980, 0.0)).normalized()
    yaw_z = math.atan2(u_bore.y, u_bore.x) - math.pi / 2.0
    origin = mathutils.Vector((-6.6, 76.0, 0.02))

    for side in (-1.0, 1.0):
        sw_c = origin + u_bore * 18.0 + u_perp * (side * 8.4)
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(sw_c.x, sw_c.y, 0.07))
        sw = bpy.context.active_object
        sw.scale = (3.2, 46.0, 0.14)
        sw.rotation_euler = (0.0, 0.0, yaw_z)
        sw.data.materials.append(mat_curb)
        smooth_and_bevel(sw, 0.02, 2)

    for d_idx in range(15):
        c_pt = origin + u_bore * (d_idx * 3.0)
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(c_pt.x, c_pt.y, 0.015))
        stripe = bpy.context.active_object
        stripe.scale = (0.13, 1.30, 0.012)
        stripe.rotation_euler = (0.0, 0.0, yaw_z)
        stripe.data.materials.append(mat_line)

    for k in range(5):
        for side in (-1.0, 1.0):
            base = origin + u_bore * (k * 9.2 + 2.5) + u_perp * (side * 6.9)
            bpy.ops.mesh.primitive_cylinder_add(vertices=28, radius=0.075, depth=5.2, location=(base.x, base.y, 2.6))
            pole = bpy.context.active_object
            pole.data.materials.append(mat_pole)
            smooth_and_bevel(pole)

            arm_tip = base + u_perp * (-side * 1.05)
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(arm_tip.x, arm_tip.y, 5.12))
            lum = bpy.context.active_object
            lum.scale = (0.36, 0.18, 0.06)
            lum.rotation_euler = (0.0, 0.0, yaw_z)
            lum.data.materials.append(mat_bulb)

            bpy.ops.object.light_add(type="POINT", location=(arm_tip.x, arm_tip.y, 4.92))
            pt = bpy.context.active_object
            pt.data.energy = 210.0
            pt.data.color = (1.0, 0.83, 0.60)
            pt.data.shadow_soft_size = 0.35


def build_ibfd_bs_gmp56_spectrum_and_aup_zu3(
    bs_pos: list[float], traj_rows: list[dict], gmp_weights: list[dict], dsp_used: int
) -> None:
    bx, by, bz = bs_pos
    mat_mast   = make_pbr_mat("IBFD_SteelMast", (0.15, 0.17, 0.20, 1.0), roughness=0.28, metallic=0.92)
    mat_rogers = make_pbr_mat("Rogers_RO4350B_8p4G", (0.84, 0.81, 0.72, 1.0), roughness=0.36, metallic=0.0)
    mat_copper = make_pbr_mat("Copper35um_8p4G", (0.87, 0.50, 0.23, 1.0), roughness=0.19, metallic=0.96)
    mat_gold   = make_pbr_mat("ViaWall_Gold", (0.96, 0.77, 0.25, 1.0), roughness=0.16, metallic=0.98)
    mat_frame  = make_pbr_mat("IBFD_Housing", (0.08, 0.10, 0.13, 1.0), roughness=0.32, metallic=0.84)

    bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.13, depth=bz + 0.5, location=(bx + 0.30, by + 0.30, (bz + 0.5) / 2.0))
    mast = bpy.context.active_object
    mast.data.materials.append(mat_mast)
    smooth_and_bevel(mast)

    bpy.ops.object.empty_add(type="PLAIN_AXES", location=(bx, by, bz))
    gimbal = bpy.context.active_object
    gimbal.name = "IBFD_8p4G_8Port_Gimbal"

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.0))
    chassis = bpy.context.active_object
    chassis.scale = (0.13, 1.16, 0.68)
    chassis.data.materials.append(mat_frame)
    smooth_and_bevel(chassis, 0.015, 3)
    chassis.parent = gimbal

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.072, 0.0, 0.0))
    sub = bpy.context.active_object
    sub.scale = (0.018, 1.02, 0.56)
    sub.data.materials.append(mat_rogers)
    smooth_and_bevel(sub, 0.004, 2)
    sub.parent = gimbal

    # Central 19-Via Copper Electromagnetic Isolation Wall + Dual DGS Choke Slots
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.084, 0.0, 0.0))
    fence = bpy.context.active_object
    fence.scale = (0.010, 0.96, 0.024)
    fence.data.materials.append(mat_gold)
    fence.parent = gimbal

    for v_idx in range(19):
        vy = (v_idx - 9.0) * 0.050
        bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.008, depth=0.028, location=(0.084, vy, 0.0))
        via = bpy.context.active_object
        via.rotation_euler = (0.0, math.radians(90.0), 0.0)
        via.data.materials.append(mat_gold)
        via.parent = gimbal

    mat_tx_glow = make_pbr_mat("TX_GaN_AmberGlow", (1.0, 0.48, 0.06, 1.0), roughness=0.18, emission_color=(1.0, 0.46, 0.05, 1.0), emission_strength=3.6)
    mat_rx_glow = make_pbr_mat("RX_UL_EmeraldGlow", (0.06, 0.95, 0.52, 1.0), roughness=0.18, emission_color=(0.06, 0.95, 0.52, 1.0), emission_strength=3.6)

    # Top Row: 4-TX V-Pol Patches (z = +0.155); Bottom Row: 4-RX H-Pol Patches (z = -0.155)
    for m in range(4):
        yc = (m - 1.5) * 0.23
        # TX Patch (V-Pol: +Z feed offset)
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.084, yc, 0.155))
        ptx = bpy.context.active_object
        ptx.scale = (0.006, 0.145, 0.125)
        ptx.data.materials.append(mat_copper)
        ptx.parent = gimbal
        bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10, radius=0.013, location=(0.092, yc, 0.155 + 0.036))
        ftx = bpy.context.active_object
        ftx.data.materials.append(mat_tx_glow)
        ftx.parent = gimbal

        # RX Patch (H-Pol: +Y feed offset, rotated 90 deg!)
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.084, yc, -0.155))
        prx = bpy.context.active_object
        prx.scale = (0.006, 0.125, 0.145)
        prx.data.materials.append(mat_copper)
        prx.parent = gimbal
        bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10, radius=0.013, location=(0.092, yc + 0.036, -0.155))
        frx = bpy.context.active_object
        frx.data.materials.append(mat_rx_glow)
        frx.parent = gimbal

    r0 = traj_rows[0]
    best_r = max(traj_rows, key=lambda r: float(r["spatial_sir_metric_db"]))

    def set_kf(fr_i: int, y_d: float, p_d: float, r_d: float) -> None:
        gimbal.rotation_euler = (math.radians(r_d), math.radians(p_d), math.radians(y_d))
        gimbal.keyframe_insert(data_path="rotation_euler", frame=fr_i)

    set_kf(1,   float(r0["yaw_deg"]), float(r0["pitch_deg"]), float(r0["roll_deg"]))
    set_kf(245, float(r0["yaw_deg"]), float(r0["pitch_deg"]), float(r0["roll_deg"]))
    for idx, row in enumerate(traj_rows):
        set_kf(250 + idx * 8, float(row["yaw_deg"]), float(row["pitch_deg"]), float(row["roll_deg"]))
    set_kf(465,  float(best_r["yaw_deg"]), float(best_r["pitch_deg"]), float(best_r["roll_deg"]))
    set_kf(1440, float(best_r["yaw_deg"]), float(best_r["pitch_deg"]), float(best_r["roll_deg"]))

    # ---- Floating 3D Holographic 56-Basis GMP Volterra Weight Spectrum (Act III Showcase!) ----
    lat_loc = mathutils.Vector((-7.2, 60.2, 2.85))
    bpy.ops.object.empty_add(type="PLAIN_AXES", location=lat_loc)
    lat_anc = bpy.context.active_object
    lat_anc.name = "GMP56_Volterra_3DSpectrum"

    mat_lin = make_pbr_mat("GMP_Linear12_Blue", (0.06, 0.72, 1.0, 1.0), roughness=0.18, emission_color=(0.06, 0.72, 1.0, 1.0), emission_strength=3.4)
    mat_alg = make_pbr_mat("GMP_Aligned28_Amber", (1.0, 0.48, 0.06, 1.0), roughness=0.18, emission_color=(1.0, 0.46, 0.05, 1.0), emission_strength=3.4)
    mat_xlg = make_pbr_mat("GMP_CrossLag16_Emerald", (0.06, 0.96, 0.54, 1.0), roughness=0.16, emission_color=(0.06, 0.96, 0.54, 1.0), emission_strength=4.2)

    bm_lin, bm_alg, bm_xlg = bmesh.new(), bmesh.new(), bmesh.new()
    for row in gmp_weights:
        bi = int(row["basis_idx"])
        wr = float(row["w_re_q13"]) / 8192.0
        wi = float(row["w_im_q13"]) / 8192.0
        mag_db = 20.0 * math.log10(max(math.sqrt(wr * wr + wi * wi), 1e-4))
        h_val = max((mag_db + 68.0) / 68.0, 0.08) * 1.25
        c_row = bi // 8
        c_col = bi % 8
        gx = (c_col - 3.5) * 0.28
        gy = (c_row - 3.0) * 0.30
        sm = mathutils.Matrix.Diagonal((0.15, 0.15, h_val, 1.0))
        xf = mathutils.Matrix.Translation((gx, gy, h_val * 0.5)) @ sm
        dst = bm_lin if bi < 12 else (bm_alg if bi < 40 else bm_xlg)
        bmesh.ops.create_cube(dst, size=1.0, matrix=xf)

    for bm_s, nm, mt in [
        (bm_lin, "GMP_Linear_Taps", mat_lin),
        (bm_alg, "GMP_Aligned_Taps", mat_alg),
        (bm_xlg, "GMP_CrossLag_Taps", mat_xlg),
    ]:
        md = bpy.data.meshes.new(nm)
        bm_s.to_mesh(md)
        bm_s.free()
        ob = bpy.data.objects.new(nm, md)
        bpy.context.collection.objects.link(ob)
        ob.data.materials.append(mt)
        ob.parent = lat_anc

    # ---- Photorealistic Real Digital AUP-ZU3 PCB (`dsp_used / 360` Active `DSP48E2`s!) ----
    cab_loc = mathutils.Vector((bx - 0.18, by - 0.55, 1.32))
    bpy.ops.object.empty_add(type="PLAIN_AXES", location=cab_loc)
    zu3 = bpy.context.active_object
    zu3.rotation_euler = (math.radians(26.0), 0.0, math.radians(-18.0))

    mat_pcb     = make_pbr_mat("ZU3_PCB", (0.010, 0.032, 0.020, 1.0), roughness=0.42, metallic=0.10)
    mat_ic_blk  = make_pbr_mat("ZU3_DDR4", (0.025, 0.027, 0.030, 1.0), roughness=0.36, metallic=0.12)
    mat_pkg     = make_pbr_mat("XCZU3EG_Pkg", (0.14, 0.17, 0.20, 1.0), roughness=0.28, metallic=0.85)
    mat_dsp_on  = make_pbr_mat("DSP48E2_IBFD_On", (0.06, 0.94, 0.52, 1.0), roughness=0.20, emission_color=(0.05, 0.92, 0.50, 1.0), emission_strength=2.8)
    mat_dsp_off = make_pbr_mat("DSP48E2_IBFD_Off", (0.05, 0.11, 0.18, 1.0), roughness=0.32, metallic=0.65)
    mat_dma_bus = make_pbr_mat("AXI_DMA_128b", (1.0, 0.50, 0.08, 1.0), roughness=0.18, emission_color=(1.0, 0.48, 0.06, 1.0), emission_strength=3.0)
    mat_led_grn = make_pbr_mat("ZU3_LED_Grn", (0.08, 1.0, 0.22, 1.0), roughness=0.18, emission_color=(0.08, 1.0, 0.22, 1.0), emission_strength=4.5)

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(cab_loc.x, cab_loc.y, 0.60))
    ped = bpy.context.active_object
    ped.scale = (0.74, 0.58, 1.20)
    ped.data.materials.append(mat_frame)
    smooth_and_bevel(ped, 0.018, 3)

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.0))
    pcb = bpy.context.active_object
    pcb.scale = (0.60, 0.44, 0.020)
    pcb.data.materials.append(mat_pcb)
    smooth_and_bevel(pcb, 0.004, 2)
    pcb.parent = zu3

    for dy in (-0.065, +0.065):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-0.19, dy, 0.016))
        ddr = bpy.context.active_object
        ddr.scale = (0.065, 0.092, 0.012)
        ddr.data.materials.append(mat_ic_blk)
        ddr.parent = zu3

    for ux in (-0.14, -0.05, +0.05):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(ux, 0.19, 0.024))
        usb = bpy.context.active_object
        usb.scale = (0.052, 0.055, 0.026)
        usb.data.materials.append(mat_mast)
        usb.parent = zu3

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.02, 0.0, 0.018))
    bga = bpy.context.active_object
    bga.scale = (0.21, 0.21, 0.014)
    bga.data.materials.append(mat_pkg)
    bga.parent = zu3

    bm_on, bm_off = bmesh.new(), bmesh.new()
    s_mat = mathutils.Matrix.Diagonal((0.0050, 0.0072, 0.0045, 1.0))
    dsp_k = 0
    for c_i in range(24):
        for r_i in range(15):
            gx = 0.02 - 0.084 + c_i * 0.0073
            gy = -0.072 + r_i * 0.0102
            xf = mathutils.Matrix.Translation((gx, gy, 0.028)) @ s_mat
            bmesh.ops.create_cube(bm_on if dsp_k < dsp_used else bm_off, size=1.0, matrix=xf)
            dsp_k += 1

    for bm_src, m_name, m_mat in [(bm_on, "DSP48E2_IBFD_OnGrid", mat_dsp_on), (bm_off, "DSP48E2_IBFD_OffGrid", mat_dsp_off)]:
        md = bpy.data.meshes.new(m_name)
        bm_src.to_mesh(md)
        bm_src.free()
        mo = bpy.data.objects.new(m_name, md)
        bpy.context.collection.objects.link(mo)
        mo.data.materials.append(m_mat)
        mo.parent = zu3

    for x_bus in (-0.11, +0.16):
        for lane in range(4):
            ly = -0.036 + lane * 0.024
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(x_bus, ly, 0.013))
            tr = bpy.context.active_object
            tr.scale = (0.085, 0.0055, 0.003)
            tr.data.materials.append(mat_dma_bus)
            tr.parent = zu3

    for led_i in range(4):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.17 + led_i * 0.024, -0.155, 0.015))
        ld = bpy.context.active_object
        ld.scale = (0.012, 0.009, 0.007)
        ld.data.materials.append(mat_led_grn)
        ld.parent = zu3


def build_simultaneous_dl_ul_users_and_clutter_rays(bs_pos: list[float]) -> None:
    bx, by, bz = bs_pos
    bs_v = mathutils.Vector((bx, by, bz))

    mat_dl_car = make_pbr_mat("DL_Sedan_Paint", (0.18, 0.14, 0.10, 1.0), roughness=0.18, metallic=0.88)
    mat_ul_rov = make_pbr_mat("UL_Rover_Paint", (0.09, 0.18, 0.16, 1.0), roughness=0.20, metallic=0.86)
    mat_glass  = make_pbr_mat("VehGlass", (0.03, 0.05, 0.08, 1.0), roughness=0.05, metallic=0.75)
    mat_tire   = make_pbr_mat("VehTire", (0.03, 0.03, 0.035, 1.0), roughness=0.72)

    mat_dl_ray = make_pbr_mat("TX_DL_Beam_8p4G", (1.0, 0.52, 0.06, 1.0), roughness=0.15, emission_color=(1.0, 0.50, 0.05, 1.0), emission_strength=4.2)
    mat_ul_ray = make_pbr_mat("RX_UL_Beam_8p4G", (0.06, 0.96, 0.54, 1.0), roughness=0.15, emission_color=(0.06, 0.96, 0.54, 1.0), emission_strength=4.4)
    mat_si_ray = make_pbr_mat("Clutter_SI_Bounce", (0.98, 0.14, 0.20, 1.0), roughness=0.18, emission_color=(0.98, 0.12, 0.18, 1.0), emission_strength=3.5)

    u_bore = mathutils.Vector((-0.2980, -0.9546, 0.0)).normalized()
    yaw_rd = math.atan2(-u_bore.y, -u_bore.x)

    # 1. Downlink User Sedan (+26 dBm TX Beam Target on East Lane)
    dl_p0 = mathutils.Vector((-4.8, 63.0, 0.0))
    dl_p1 = mathutils.Vector((-4.8, 56.0, 0.0))
    bpy.ops.object.empty_add(type="PLAIN_AXES", location=dl_p0)
    dl_car = bpy.context.active_object
    dl_car.rotation_euler = (0.0, 0.0, yaw_rd + math.pi)

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.56))
    h1 = bpy.context.active_object
    h1.scale = (3.70, 1.62, 0.64)
    h1.data.materials.append(mat_dl_car)
    smooth_and_bevel(h1, 0.15, 4)
    h1.parent = dl_car

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-0.10, 0.0, 1.12))
    c1 = bpy.context.active_object
    c1.scale = (2.30, 1.42, 0.52)
    c1.data.materials.append(mat_glass)
    smooth_and_bevel(c1, 0.13, 4)
    c1.parent = dl_car

    for wx in (-1.18, +1.18):
        for wy in (-0.78, +0.78):
            bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.32, depth=0.22, location=(wx, wy, 0.32))
            wh = bpy.context.active_object
            wh.rotation_euler = (math.radians(90.0), 0.0, 0.0)
            wh.data.materials.append(mat_tire)
            wh.parent = dl_car

    dl_car.location = dl_p0
    dl_car.keyframe_insert(data_path="location", frame=1)
    dl_car.location = dl_p1
    dl_car.keyframe_insert(data_path="location", frame=1440)

    # 2. Desired Uplink Autonomous Sensing Rover (Weak 64-QAM Uplink on West Lane!)
    ul_p0 = mathutils.Vector((-7.6, 53.5, 0.0))
    ul_p1 = mathutils.Vector((-7.6, 61.5, 0.0))
    bpy.ops.object.empty_add(type="PLAIN_AXES", location=ul_p0)
    ul_rov = bpy.context.active_object
    ul_rov.rotation_euler = (0.0, 0.0, yaw_rd)

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.52))
    h2 = bpy.context.active_object
    h2.scale = (2.90, 1.46, 0.58)
    h2.data.materials.append(mat_ul_rov)
    smooth_and_bevel(h2, 0.14, 4)
    h2.parent = ul_rov

    bpy.ops.mesh.primitive_cylinder_add(vertices=28, radius=0.22, depth=0.20, location=(0.20, 0.0, 0.96))
    lid = bpy.context.active_object
    lid.data.materials.append(mat_ul_ray)
    lid.parent = ul_rov

    for wx in (-0.96, +0.96):
        for wy in (-0.72, +0.72):
            bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.29, depth=0.20, location=(wx, wy, 0.29))
            wh = bpy.context.active_object
            wh.rotation_euler = (math.radians(90.0), 0.0, 0.0)
            wh.data.materials.append(mat_tire)
            wh.parent = ul_rov

    ul_rov.location = ul_p0
    ul_rov.keyframe_insert(data_path="location", frame=1)
    ul_rov.location = ul_p1
    ul_rov.keyframe_insert(data_path="location", frame=1440)

    def add_ray_curve(pts: list[mathutils.Vector], nm: str, mat: bpy.types.Material, rad: float = 0.019) -> None:
        crv = bpy.data.curves.new(nm, type="CURVE")
        crv.dimensions = "3D"
        crv.bevel_depth = rad
        sp = crv.splines.new("POLY")
        sp.points.add(len(pts) - 1)
        for ii, p in enumerate(pts):
            sp.points[ii].co = (p.x, p.y, p.z, 1.0)
        ob = bpy.data.objects.new(nm, crv)
        bpy.context.collection.objects.link(ob)
        ob.data.materials.append(mat)

    # Simultaneous Same-Frequency 8.40 GHz Downlink (Amber), Desired Uplink (Emerald), & Building Clutter SI Bounces (Crimson)
    add_ray_curve([bs_v + mathutils.Vector((0, 0, 0.15)), mathutils.Vector((-4.8, 59.5, 1.35))], "DL_8p4G_Beam", mat_dl_ray, 0.022)
    add_ray_curve([mathutils.Vector((-7.6, 57.5, 1.10)), bs_v + mathutils.Vector((0, 0, -0.15))], "UL_8p4G_DesiredBeam", mat_ul_ray, 0.022)
    add_ray_curve([bs_v + mathutils.Vector((0, 0, 0.15)), mathutils.Vector((-13.9, 64.5, 4.4)), bs_v + mathutils.Vector((0, 0, -0.15))], "SI_WestTower_ClutterBounce", mat_si_ray, 0.015)
    add_ray_curve([bs_v + mathutils.Vector((0, 0, 0.15)), mathutils.Vector((-0.9, 66.0, 4.8)), bs_v + mathutils.Vector((0, 0, -0.15))], "SI_EastFacade_ClutterBounce", mat_si_ray, 0.015)


def setup_6act_camera(bs_pos: list[float]) -> None:
    bx, by, bz = bs_pos

    bpy.ops.object.empty_add(type="PLAIN_AXES", location=(-6.4, 60.0, 2.5))
    target = bpy.context.active_object

    bpy.ops.object.camera_add(location=(bx - 1.50, by - 1.85, bz - 0.15))
    cam = bpy.context.active_object
    cam.data.lens = 44.0
    cam.data.clip_start = 0.05
    cam.data.clip_end = 900.0
    bpy.context.scene.camera = cam

    trk = cam.constraints.new(type="TRACK_TO")
    trk.target = target
    trk.track_axis = "TRACK_NEGATIVE_Z"
    trk.up_axis = "UP_Y"

    kf_plan = [
        # Act I (1..240): Macro close-up of 8.40 GHz 8-port Via-Fenced 4TX+4RX Full-Duplex Array
        (1,    (bx - 1.50, by - 1.85, bz - 0.15), (bx, by, bz), 45.0),
        (120,  (bx - 1.80, by - 1.10, bz + 0.18), (bx, by, bz), 47.0),
        (235,  (bx - 2.25, by - 2.55, bz + 0.28), (bx, by, bz - 0.15), 38.0),

        # Act II (241..480): CUDA AD Spatial Clutter Nulling & Simultaneous DL+UL+Clutter Rays
        (250,  (-11.4, 43.0, 9.2),  (-6.2, 59.0, 2.5), 26.0),
        (360,  (-12.2, 52.0, 4.4),  (-6.2, 59.0, 2.0), 30.0),
        (475,  ( -3.0, 53.0, 4.0),  (-6.2, 60.5, 2.2), 30.0),

        # Act III (481..720): 3D Holographic 56-Basis GMP Volterra Weight Spectrum Showcase
        (490,  (-11.4, 56.2, 4.1),  (-7.2, 60.2, 3.10), 30.0),
        (620,  ( -3.4, 56.0, 4.2),  (-7.2, 60.2, 3.10), 31.0),
        (715,  (-10.0, 64.3, 4.2),  (-7.2, 60.2, 3.05), 30.0),

        # Act IV (721..960): Street-Level Simultaneous Full-Duplex DL Sedan + UL Sensing Rover
        (730,  (-11.8, 54.0, 2.2),  (-6.2, 58.8, 1.25), 35.0),
        (845,  ( -2.2, 57.0, 2.3),  (-6.2, 59.5, 1.25), 36.0),
        (955,  ( -8.6, 65.8, 2.6),  (-6.2, 60.0, 1.35), 34.0),

        # Act V (961..1200): Macro Showcase of Physical Real Digital AUP-ZU3 & 238/360 Active DSP48E2 Die
        (970,  (bx - 0.68, by - 1.38, 1.80), (bx - 0.18, by - 0.55, 1.33), 50.0),
        (1085, (bx + 0.32, by - 1.32, 1.84), (bx - 0.18, by - 0.55, 1.33), 52.0),
        (1195, (bx - 0.42, by - 1.50, 1.90), (bx - 0.18, by - 0.55, 1.33), 46.0),

        # Act VI (1201..1440): Majestic Crane Pullback Over Illuminated Downtown Austin Full-Duplex Sector
        (1215, ( -7.8, 53.0,  6.8), (-6.2, 62.5, 3.4), 28.0),
        (1330, ( -9.8, 42.0, 12.2), (-6.2, 64.0, 4.3), 25.0),
        (1440, (-11.2, 33.5, 16.8), (-6.2, 65.5, 5.1), 24.0),
    ]

    for fr, c_pos, t_pos, flen in kf_plan:
        cam.location = c_pos
        cam.keyframe_insert(data_path="location", frame=fr)
        target.location = t_pos
        target.keyframe_insert(data_path="location", frame=fr)
        cam.data.lens = flen
        cam.data.keyframe_insert(data_path="lens", frame=fr)


def main() -> None:
    args = parse_cli_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with (SIO_DIR / "export" / "differentiable_clutter_nulling_trajectory.csv").open("r", encoding="utf-8") as fp:
        traj_rows = list(csv.DictReader(fp))
    with (SIO_DIR / "export" / "ibfd_gmp56_weights_q13.csv").open("r", encoding="utf-8") as fp:
        gmp_weights = list(csv.DictReader(fp))

    dsp_used = 238
    hil_json = HIL_EXP / "hil_fullduplex_silicon_summary.json"
    if hil_json.exists():
        dsp_used = int(json.loads(hil_json.read_text(encoding="utf-8")).get("post_impl_dsp48e2_used", 238))

    bs_pos = [-3.2, 75.5, 6.2]

    bpy.ops.wm.read_factory_settings(use_empty=True)
    configure_rtx_optix_only(args.samples)
    setup_golden_dusk_world()

    import_ply_mesh(MESH_DIR / "ground.ply",             "AustinGround",    make_asphalt_mat())
    import_ply_mesh(MESH_DIR / "buildings_concrete.ply", "AustinBuildings", make_lit_building_concrete_mat())
    import_ply_mesh(MESH_DIR / "towers_glass.ply",       "AustinTowers",    make_glass_tower_mat())

    add_streetlamps_and_corridor()
    build_ibfd_bs_gmp56_spectrum_and_aup_zu3(bs_pos, traj_rows, gmp_weights, dsp_used)
    build_simultaneous_dl_ul_users_and_clutter_rays(bs_pos)
    setup_6act_camera(bs_pos)

    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = 1440

    if args.single > 0:
        scene.frame_set(args.single)
        scene.render.filepath = str(out_dir / f"diag_frame_{args.single:04d}.png")
        bpy.ops.render.render(write_still=True)
    else:
        scene.frame_start = args.start
        scene.frame_end = args.end
        scene.render.filepath = str(out_dir / "frame_")
        scene.render.use_overwrite = False
        scene.render.use_placeholder = False
        bpy.ops.render.render(animation=True)


if __name__ == "__main__":
    main()
