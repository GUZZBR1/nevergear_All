#!/usr/bin/env python3
"""Export the anatomical bone meshes of myo_sim's myofullbody as a compact GLB.

Each bone mesh is assigned to its nearest ancestor body that matches one of the 62
skeleton joints in fullbody_muscles_skin.glb. Vertices go from MuJoCo (Z-up) world
coordinates into the skin's glTF (Y-up) world frame, fitted on the joint origins, and
then into that joint's local frame, so the Three.js viewer can attach each bone mesh
with an identity transform.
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


def read_glb_joint_world(glb_path: pathlib.Path) -> dict[str, np.ndarray]:
    """Rest-pose world matrix (4x4) of every skin joint, in the GLB's glTF (Y-up) frame."""
    data = glb_path.read_bytes()
    json_len = struct.unpack_from("<I", data, 12)[0]
    gltf = json.loads(data[20 : 20 + json_len].decode("utf-8"))
    nodes = gltf["nodes"]
    parent = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}

    def local(n: dict) -> np.ndarray:
        if "matrix" in n:
            return np.array(n["matrix"], dtype=float).reshape(4, 4).T
        x, y, z, w = n.get("rotation", [0.0, 0.0, 0.0, 1.0])
        rot = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ])
        m = np.eye(4)
        m[:3, :3] = rot @ np.diag(n.get("scale", [1.0, 1.0, 1.0]))
        m[:3, 3] = n.get("translation", [0.0, 0.0, 0.0])
        return m

    cache: dict[int, np.ndarray] = {}

    def world(i: int) -> np.ndarray:
        if i not in cache:
            cache[i] = (world(parent[i]) @ local(nodes[i])) if i in parent else local(nodes[i])
        return cache[i]

    return {nodes[i]["name"]: world(i) for i in gltf["skins"][0]["joints"]}


def fit_rigid(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Least-squares rotation R and translation t with dst ~= src @ R.T + t (Kabsch). Returns RMS residual."""
    src_c, dst_c = src.mean(0), dst.mean(0)
    h = (src - src_c).T @ (dst - dst_c)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    t = dst_c - r @ src_c
    resid = np.linalg.norm(src @ r.T + t - dst, axis=1)
    return r, t, float(np.sqrt(np.mean(resid ** 2)))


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


MAX_FIT_RMS_M = 0.02  # reject the frame conversion if MuJoCo body origins do not line up with the skin joints


def main() -> None:
    if not SKIN_GLB.exists():
        raise SystemExit(
            f"Skin GLB not found: {SKIN_GLB}\n"
            "Run 'npm run models:myosuite' in web_proto/ to download it, then re-run this export."
        )
    joint_world = read_glb_joint_world(SKIN_GLB)
    joint_names = set(joint_world)
    m, d = myo_sim.load("myofullbody")
    mujoco.mj_forward(m, d)

    # Map body name -> body id for the 62 GLB joints
    body_id_by_name = {
        mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b): b
        for b in range(1, m.nbody)
    }

    # The skin is glTF Y-up while MuJoCo is Z-up. Both describe the same rest pose, so one rigid
    # transform maps MuJoCo world coordinates into the skin's world frame. Fit it on the joint origins.
    pairs = [(name, body_id_by_name[name]) for name in joint_names if name in body_id_by_name]
    src = np.array([d.xpos[b] for _, b in pairs])
    dst = np.array([joint_world[name][:3, 3] for name, _ in pairs])
    rot, trans, rms = fit_rigid(src, dst)
    print(f"MuJoCo -> skin frame fit on {len(pairs)} joint origins: RMS {rms * 1000:.2f} mm")
    if rms > MAX_FIT_RMS_M:
        raise SystemExit(f"Frame fit RMS {rms:.4f} m exceeds {MAX_FIT_RMS_M} m; joint names or poses do not match.")
    joint_world_inv = {name: np.linalg.inv(mat) for name, mat in joint_world.items()}

    grouped_verts: dict[str, list[np.ndarray]] = {}
    grouped_faces: dict[str, list[np.ndarray]] = {}
    vert_counts: dict[str, int] = {}

    mesh_geom_count = 0
    for g in range(m.ngeom):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mesh_id = int(m.geom_dataid[g])
        body_id = int(m.geom_bodyid[g])
        _, joint_name = nearest_joint_body(m, body_id, joint_names)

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

        # MuJoCo world -> skin world (Y-up), then -> the skin joint's local frame, where the GLB
        # attaches the mesh with an identity transform.
        verts_skin = verts_world @ rot.T + trans
        inv = joint_world_inv[joint_name]
        verts_joint = verts_skin @ inv[:3, :3].T + inv[:3, 3]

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
