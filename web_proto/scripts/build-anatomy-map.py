#!/usr/bin/env python3
"""Generate deterministic 1:1 anatomy map between MuJoCo MyoFullBody (416 actuators, 62 joints)
and BodyParts3D GLB meshes (fullbody_muscles_skin.glb + fullbody_bones.glb).

Eliminates partial runtime regex matching in web_proto/src/avatar.ts.
Output: web_proto/browser/models/myosuite/anatomy_map.json
"""
from __future__ import annotations

import json
import pathlib
import re
import struct
import mujoco
import myo_sim

ROOT = pathlib.Path(__file__).resolve().parent.parent
GLB_MUSCLES = ROOT / "browser/models/myosuite/fullbody_muscles_skin.glb"
GLB_BONES = ROOT / "browser/models/myosuite/fullbody_bones.glb"
OUT_JSON = ROOT / "browser/models/myosuite/anatomy_map.json"

# Comprehensive anatomical prefix -> BodyParts3D mesh name pattern (used ONLY offline at build time
# to produce the exact static JSON lookup table actuator_id -> [exact_glb_mesh_names]).
ANATOMY_RULES: list[tuple[str, str]] = [
    # Shoulder / Arm / Forearm / Hand (MyoArm + MyoHand)
    (r"^delt", r"deltoid"),
    (r"^bic", r"biceps brachii"),
    (r"^tri", r"triceps brachii"),
    (r"^bra(?!chiorad)", r"brachialis"),
    (r"^brd", r"brachioradialis"),
    (r"^pecm", r"pectoralis major"),
    (r"^lat", r"latissimus dorsi"),
    (r"^trap", r"trapezius"),
    (r"^supsp", r"supraspinatus"),
    (r"^infsp", r"infraspinatus"),
    (r"^subsc", r"subscapularis"),
    (r"^tmaj", r"teres major"),
    (r"^tmin", r"teres minor"),
    (r"^corb", r"coracobrachialis"),
    (r"^anc", r"anconeus"),
    (r"^sup", r"supinator"),
    (r"^pt$|^pt_|^pron", r"pronator teres"),
    (r"^pq$|^pq_", r"pronator quadratus"),
    (r"^ecrl", r"extensor carpi radialis longus"),
    (r"^ecrb", r"extensor carpi radialis brevis"),
    (r"^ecu", r"extensor carpi ulnaris"),
    (r"^fcr", r"flexor carpi radialis"),
    (r"^fcu", r"flexor carpi ulnaris"),
    (r"^pl$|^pl_", r"palmaris longus"),
    (r"^fds", r"flexor digitorum superficialis"),
    (r"^fdp", r"flexor digitorum profundus"),
    (r"^edc", r"extensor digitorum"),
    (r"^eip", r"extensor indicis"),
    (r"^edm", r"extensor digiti minimi"),
    (r"^apl", r"abductor pollicis longus"),
    (r"^apb", r"abductor pollicis brevis"),
    (r"^epl", r"extensor pollicis longus"),
    (r"^epb", r"extensor pollicis brevis"),
    (r"^fpl", r"flexor pollicis longus"),
    (r"^fpb", r"flexor pollicis brevis"),
    (r"^op$|^op_|^opp", r"opponens pollicis"),
    (r"^addp|^adp", r"adductor pollicis"),
    (r"^lum|^lu\d|^ri\d|^ui\d|^pi\d|^di\d", r"lumbrical|interosseous"),
    (r"^serr", r"serratus anterior"),
    # Trunk / Core / Spine
    (r"^ps_", r"psoas"),
    (r"^il_", r"iliocostalis"),
    (r"^lt_|^ltpt|^ltpl", r"longissimus"),
    (r"^mf_", r"multifidus"),
    (r"^ql_", r"quadratus lumborum"),
    (r"^eo_|^eo\d", r"external oblique"),
    (r"^io_|^io\d", r"internal oblique"),
    (r"^ra_|^rect_abd", r"rectus abdominis"),
    # Hip / Thigh / Leg / Foot
    (r"^rect_fem|^recfem", r"rectus femoris"),
    (r"^vas_lat|^vaslat", r"vastus lateralis"),
    (r"^vas_med|^vasmed", r"vastus medialis"),
    (r"^vas_int|^vasint", r"vastus intermedius"),
    (r"^bflh|^bfsh", r"biceps femoris"),
    (r"^semimem", r"semimembranosus"),
    (r"^semiten", r"semitendinosus"),
    (r"^glmax", r"gluteus maximus"),
    (r"^glmed", r"gluteus medius"),
    (r"^glmin", r"gluteus minimus"),
    (r"^add_?brev|^addbrev", r"adductor brevis"),
    (r"^add_?long|^addlong", r"adductor longus"),
    (r"^add_?mag|^addmag", r"adductor magnus"),
    (r"^grac", r"gracilis"),
    (r"^pect", r"pectineus"),
    (r"^sart", r"sartorius"),
    (r"^tfl", r"tensor fasciae latae"),
    (r"^iliacus", r"iliacus"),
    (r"^psoas", r"psoas"),
    (r"^piri", r"piriformis"),
    (r"^gem", r"gemellus"),
    (r"^quad_fem", r"quadratus femoris"),
    (r"^gas|^med_gas|^lat_gas", r"gastrocnemius"),
    (r"^soleus", r"soleus"),
    (r"^tib_ant|^tibant", r"tibialis anterior"),
    (r"^tib_post|^tibpost", r"tibialis posterior"),
    (r"^per_brev|^perbrev", r"fibularis brevis|peroneus brevis"),
    (r"^per_long|^perlong", r"fibularis longus|peroneus longus"),
    (r"^per_tert|^pertert", r"fibularis tertius|peroneus tertius"),
    (r"^edl", r"extensor digitorum longus"),
    (r"^ehl", r"extensor hallucis longus"),
    (r"^fdl", r"flexor digitorum longus"),
    (r"^fhl", r"flexor hallucis longus"),
]


def read_glb_mesh_names(glb_path: pathlib.Path) -> list[str]:
    data = glb_path.read_bytes()
    chunk_len = struct.unpack("<I", data[12:16])[0]
    gltf = json.loads(data[20 : 20 + chunk_len])
    names = []
    for node in gltf.get("nodes", []):
        if "mesh" in node:
            name = node.get("extras", {}).get("name") or node.get("name", "")
            if name and name != "Skin":
                names.append(name)
    return sorted(set(names))


def main() -> None:
    m, _ = myo_sim.load("myofullbody")
    actuators = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
    muscle_meshes = read_glb_mesh_names(GLB_MUSCLES)
    bone_groups = read_glb_mesh_names(GLB_BONES) if GLB_BONES.exists() else []

    actuator_to_meshes: dict[str, list[str]] = {}
    unmatched: list[str] = []

    for act in actuators:
        is_left = bool(re.search(r"_l$", act, re.I))
        side_re = re.compile(r"\bleft\b" if is_left else r"\bright\b", re.I)
        matched: list[str] = []
        for act_pat, mesh_pat in ANATOMY_RULES:
            if re.search(act_pat, act, re.I):
                m_re = re.compile(mesh_pat, re.I)
                matched = [
                    mn for mn in muscle_meshes
                    if m_re.search(mn.replace("_", " ")) and side_re.search(mn.replace("_", " "))
                ]
                if matched:
                    break
        if matched:
            actuator_to_meshes[act] = matched
        else:
            unmatched.append(act)

    payload = {
        "model": "myofullbody",
        "total_actuators": len(actuators),
        "mapped_actuators": len(actuator_to_meshes),
        "unmatched_actuators": unmatched,
        "total_muscle_meshes": len(muscle_meshes),
        "bone_groups": bone_groups,
        "actuator_to_meshes": actuator_to_meshes,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"Wrote {OUT_JSON}: {len(actuator_to_meshes)}/{len(actuators)} actuators mapped "
        f"({100.0 * len(actuator_to_meshes) / len(actuators):.1f}%), "
        f"{len(bone_groups)} bone groups, {len(unmatched)} unmatched"
    )
    if unmatched:
        print("Unmatched sample:", unmatched[:20])


if __name__ == "__main__":
    main()
