#!/usr/bin/env python3
"""Export portable MyoFullBody MuJoCo XML + lightweight metadata JSON
for client-side WebAssembly inverse dynamics (mj_inverse + actuator_moment + static optimization).

Output:
  - web_proto/browser/models/myosuite/myofullbody_physics.xml
  - web_proto/browser/models/myosuite/myofullbody_meta.json
"""
from __future__ import annotations

import json
import pathlib
import numpy as np
import mujoco
import myo_sim

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "browser/models/myosuite"
XML_PATH = OUT_DIR / "myofullbody_physics.xml"
META_PATH = OUT_DIR / "myofullbody_meta.json"

# 3D ISB joint -> MuJoCo joint names (flexion, abduction, axial) — 21 DoFs across trunk, hips, knees, ankles, shoulders, elbows
ISB_TO_MUJOCO_JOINTS = {
    "torso":     {"flexion": "flex_extension", "abduction": "lat_bending", "axial": "axial_rotation"},
    "femur_r":   {"flexion": "hip_flexion_r", "abduction": "hip_adduction_r", "axial": "hip_rotation_r"},
    "femur_l":   {"flexion": "hip_flexion_l", "abduction": "hip_adduction_l", "axial": "hip_rotation_l"},
    "tibia_r":   {"flexion": "knee_angle_r"},
    "tibia_l":   {"flexion": "knee_angle_l"},
    "talus_r":   {"flexion": "ankle_angle_r"},
    "talus_l":   {"flexion": "ankle_angle_l"},
    "humerus_r": {"flexion": "elv_angle_r", "abduction": "shoulder_elv_r", "axial": "shoulder_rot_r"},
    "humerus_l": {"flexion": "elv_angle_l", "abduction": "shoulder_elv_l", "axial": "shoulder_rot_l"},
    "ulna_r":    {"flexion": "elbow_flexion_r"},
    "ulna_l":    {"flexion": "elbow_flexion_l"},
}

LOAD_BODY_NAMES = [
    "pelvis", "torso", "femur_r", "tibia_r", "talus_r",
    "femur_l", "tibia_l", "talus_l", "humerus_r", "ulna_r", "humerus_l", "ulna_l",
]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    spec = myo_sim.load_spec("myofullbody")
    m = spec.compile()
    # Export portable physics-only XML (strip STL mesh assets & mesh geoms so WASM loads <250KB instantaneously
    # with identical kinematics, inertias, tendons, wrapping, and all 416 Hill-type muscle actuators).
    import xml.etree.ElementTree as ET
    root = ET.fromstring(spec.to_xml())
    top_default = root.find("default")
    seen_classes: set[str] = set()
    anon_idx = 0
    for el in root.iter("default"):
        if el is top_default:
            continue
        cls = el.get("class")
        if not cls or cls in seen_classes:
            anon_idx += 1
            cls = f"{cls or '_anon'}_{anon_idx}"
            el.set("class", cls)
        seen_classes.add(cls)
    for asset in root.findall("asset"):
        for mesh in list(asset.findall("mesh")):
            asset.remove(mesh)
    for geom in root.iter("geom"):
        if geom.get("type") == "mesh" or "mesh" in geom.attrib:
            geom.attrib.pop("mesh", None)
            geom.set("type", "sphere")
            geom.set("size", "0.01")
            geom.set("contype", "0")
            geom.set("conaffinity", "0")
    ET.ElementTree(root).write(XML_PATH, encoding="utf-8", xml_declaration=True)
    # Remove old heavy .mjb if present
    old_mjb = OUT_DIR / "myofullbody.mjb"
    if old_mjb.exists():
        old_mjb.unlink()

    actuators = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
    # Preserve the source model's Fmax metadata; never invent a fallback force.
    f_max = [float(m.actuator_gainprm[i, 2]) for i in range(m.nu)]
    if not np.all(np.isfinite(f_max)) or np.any(np.asarray(f_max) <= 0):
        raise ValueError("MyoFullBody actuators must have finite positive Fmax values")

    joints_meta: dict[str, dict[str, dict[str, int]]] = {}
    for isb_name, dof_map in ISB_TO_MUJOCO_JOINTS.items():
        joints_meta[isb_name] = {}
        for dof, jname in dof_map.items():
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid >= 0:
                joints_meta[isb_name][dof] = {
                    "qposadr": int(m.jnt_qposadr[jid]),
                    "dofadr": int(m.jnt_dofadr[jid]),
                }

    load_bodies: dict[str, int] = {}
    for bname in LOAD_BODY_NAMES:
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bname)
        if bid >= 0:
            load_bodies[bname] = int(bid)

    meta = {
        "model": "myofullbody",
        "nq": int(m.nq),
        "nv": int(m.nv),
        "nu": int(m.nu),
        "na": int(m.na),
        "total_mass_kg": float(np.sum(m.body_mass)),
        "actuators": actuators,
        "f_max": f_max,
        "joints": joints_meta,
        "load_bodies": load_bodies,
        "foot_bodies": {
            "right": int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "calcn_r")),
            "left": int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "calcn_l")),
        },
    }
    META_PATH.write_text(json.dumps(meta), encoding="utf-8")
    print(
        f"Exported {XML_PATH.name} ({XML_PATH.stat().st_size / 1e3:.1f} KB), "
        f"{META_PATH.name}: nq={m.nq}, nv={m.nv}, nu={m.nu}, "
        f"mapped_dofs={sum(len(v) for v in joints_meta.values())}"
    )


if __name__ == "__main__":
    main()
