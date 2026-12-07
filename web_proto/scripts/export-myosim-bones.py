#!/usr/bin/env python3
"""Export the anatomical bone meshes of myo_sim's myofullbody as a compact GLB.

Each bone mesh is transformed into the local frame of its nearest ancestor body
that matches one of the 62 skeleton joints in fullbody_muscles_skin.glb, so the
Three.js viewer can attach each bone mesh directly to the corresponding joint.
"""
from __future__ import annotations

import json
import pathlib
import struct
import numpy as np
import mujoco
import myo_sim

ROOT = pathlib.Path(__file__).resolve().parent.parent
SKIN_GLB = ROOT / "browser/models/myosuite/fullbody_muscles_skin.glb"
OUT_GLB = ROOT / "browser/models/myosuite/fullbody_bones.glb"


def read_glb_joint_names(glb_path: pathlib.Path) -> set[str]:
    data = glb_path.read_bytes()
    json_len = struct.unpack_from("<I", data, 12)[0]
    gltf = json.loads(data[20 : 20 + json_len].decode("utf-8"))
    joints = gltf["skins"][0]["joints"]
    return {gltf["nodes"][i]["name"] for i in joints}


def nearest_joint_body(m: mujoco.MjModel, body_id: int, joint_names: set[str]) -> tuple[int, str]:
    cur = body_id
    while cur > 0:
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, cur) or ""
        if name in joint_names:
            return cur, name
        # Map known MuJoCo aliases to the GLB joint name
        if name in ("sacrum", "Full Body"):
            return cur, "pelvis"
        cur = int(m.body_parentid[cur])
    return 0, "pelvis"


def write_glb(meshes_by_joint: dict[str, tuple[np.ndarray, np.ndarray]], out_path: pathlib.Path) -> None:
    bin_chunks: list[bytes] = []
    buffer_views: list[dict] = []
    accessors: list[dict] = []
    meshes: list[dict] = []
    nodes: list[dict] = []

    offset = 0

    def append_bytes(b: bytes, target: int) -> int:
        nonlocal offset
        pad = (4 - (len(b) % 4)) % 4
        chunk = b + b"\x00" * pad
        bv_idx = len(buffer_views)
        buffer_views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(b), "target": target})
        bin_chunks.append(chunk)
        offset += len(chunk)
        return bv_idx

    for joint_name, (verts, faces) in sorted(meshes_by_joint.items()):
        v = np.ascontiguousarray(verts, dtype=np.float32)
        f = np.ascontiguousarray(faces.reshape(-1), dtype=np.uint32)
        bv_v = append_bytes(v.tobytes(), 34962)  # ARRAY_BUFFER
        bv_f = append_bytes(f.tobytes(), 34963)  # ELEMENT_ARRAY_BUFFER

        acc_v = len(accessors)
        accessors.append({
            "bufferView": bv_v,
            "componentType": 5126,  # FLOAT
            "count": int(v.shape[0]),
            "type": "VEC3",
            "min": v.min(axis=0).tolist(),
            "max": v.max(axis=0).tolist(),
        })
        acc_f = len(accessors)
        accessors.append({
            "bufferView": bv_f,
            "componentType": 5125,  # UNSIGNED_INT
            "count": int(f.shape[0]),
            "type": "SCALAR",
        })
        mesh_idx = len(meshes)
        meshes.append({
            "name": f"bone_{joint_name}",
            "primitives": [{"attributes": {"POSITION": acc_v}, "indices": acc_f, "material": 0}],
        })
        nodes.append({"name": joint_name, "mesh": mesh_idx})

    gltf = {
        "asset": {"version": "2.0", "generator": "nevergear export-myosim-bones.py"},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": [{
            "name": "Bone",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.90, 0.87, 0.80, 1.0],
                "metallicFactor": 0.05,
                "roughnessFactor": 0.65,
            },
        }],
        "buffers": [{"byteLength": offset}],
        "bufferViews": buffer_views,
        "accessors": accessors,
    }

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_pad = (4 - (len(json_bytes) % 4)) % 4
    json_chunk = json_bytes + b" " * json_pad
    bin_bytes = b"".join(bin_chunks)
    total_len = 12 + 8 + len(json_chunk) + 8 + len(bin_bytes)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as fp:
        fp.write(struct.pack("<III", 0x46546C67, 2, total_len))
        fp.write(struct.pack("<II", len(json_chunk), 0x4E4F534A))
        fp.write(json_chunk)
        fp.write(struct.pack("<II", len(bin_bytes), 0x004E4942))
        fp.write(bin_bytes)


def main() -> None:
    if not SKIN_GLB.exists():
        raise SystemExit(
            f"Skin GLB not found: {SKIN_GLB}\n"
            "Run 'npm run models:myosuite' in web_proto/ to download it, then re-run this export."
        )
    joint_names = read_glb_joint_names(SKIN_GLB)
    m, d = myo_sim.load("myofullbody")
    mujoco.mj_forward(m, d)

    # Map body name -> body id for the 62 GLB joints
    body_id_by_name = {
        mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b): b
        for b in range(1, m.nbody)
    }

    grouped_verts: dict[str, list[np.ndarray]] = {}
    grouped_faces: dict[str, list[np.ndarray]] = {}
    vert_counts: dict[str, int] = {}

    mesh_geom_count = 0
    for g in range(m.ngeom):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mesh_id = int(m.geom_dataid[g])
        body_id = int(m.geom_bodyid[g])
        target_body_id, joint_name = nearest_joint_body(m, body_id, joint_names)
        if joint_name in body_id_by_name:
            target_body_id = body_id_by_name[joint_name]

        v_adr = int(m.mesh_vertadr[mesh_id])
        v_num = int(m.mesh_vertnum[mesh_id])
        f_adr = int(m.mesh_faceadr[mesh_id])
        f_num = int(m.mesh_facenum[mesh_id])
        if v_num == 0 or f_num == 0:  # empty geom: nothing to draw, and v.min/v.max would fail on it
            continue
        verts_local = m.mesh_vert[v_adr : v_adr + v_num].copy()
        faces = m.mesh_face[f_adr : f_adr + f_num].copy()

        # Transform mesh vertices: geom local -> world -> target joint body local (Z-up, metres)
        g_pos = d.geom_xpos[g]
        g_mat = d.geom_xmat[g].reshape(3, 3)
        verts_world = verts_local @ g_mat.T + g_pos

        if target_body_id > 0:
            b_pos = d.xpos[target_body_id]
            b_mat = d.xmat[target_body_id].reshape(3, 3)
            verts_joint = (verts_world - b_pos) @ b_mat
        else:
            verts_joint = verts_world

        # Convert from MuJoCo Z-up to glTF Y-up? Wait: fullbody_muscles_skin.glb is Z-up per README,
        # and glTF loaders keep coordinates as-is; keep exact MuJoCo body-local coordinates.
        base_v = vert_counts.get(joint_name, 0)
        grouped_verts.setdefault(joint_name, []).append(verts_joint)
        grouped_faces.setdefault(joint_name, []).append(faces + base_v)
        vert_counts[joint_name] = base_v + v_num
        mesh_geom_count += 1

    meshes_by_joint = {
        k: (np.vstack(grouped_verts[k]), np.vstack(grouped_faces[k]))
        for k in grouped_verts
    }
    write_glb(meshes_by_joint, OUT_GLB)
    size_mb = OUT_GLB.stat().st_size / 1e6
    print(f"Exported {mesh_geom_count} bone geoms into {len(meshes_by_joint)} joint groups -> {OUT_GLB} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
