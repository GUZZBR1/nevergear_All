/*
 * Pure-TypeScript 3D ISB kinematic solver (tinygrad philosophy: zero dependencies).
 *
 * Converts 3D landmarks (22 Sports2D keypoints in metric Y-up coordinates) into:
 *  - Orthonormal ISB anatomical frames per segment (pelvis, torso, head, femur, tibia, foot, humerus, forearm)
 *  - Relative joint rotations as quaternions [qx, qy, qz, qw] aligned to MyoFullBody local axes
 *    (+X anterior, +Y lateral, +Z longitudinal)
 *  - Anatomical angles in degrees (flexion/extension, abduction/adduction, axial rotation)
 *  - Physiological ROM clamping
 *  - Explicit epistemic observability ('observed' | 'estimated' | 'indeterminate') per DoF
 */

import type { Point3D } from './lift3d';

export type Vec3 = [number, number, number];
export type Quat = [number, number, number, number]; // [x, y, z, w]
/** 3x3 rotation matrix with columns [X, Y, Z] (each column is a unit basis vector). */
export type Mat3 = [Vec3, Vec3, Vec3];

export type Observability = 'observed' | 'estimated' | 'indeterminate';

export interface JointKinematics3D {
  /** Relative local quaternion [qx, qy, qz, qw] ready for MyoFullBody joint.quaternion = rest * q. */
  quaternion: Quat;
  /** Anatomical angles in degrees (clamped to physiological ROM). */
  anglesDeg: {
    flexion: number;
    abduction: number;
    axial: number;
  };
  /** Epistemic observability per degree of freedom. */
  observability: {
    flexion: Observability;
    abduction: Observability;
    axial: Observability;
  };
}

export interface Kinematics3DResult {
  joints: Record<string, JointKinematics3D>;
}

export interface Kinematics3DOptions {
  /** Keypoint confidence scores (0..1); keypoints below minScore are treated as occluded. */
  scores?: Array<number | null>;
  minScore?: number;
  /** Epistemic provenance of the 3D points ('observed' for direct 3D / multi-cam, 'estimated' for monocular lifter). */
  provenance?: 'observed' | 'estimated';
}

const RAD2DEG = 180 / Math.PI;
const DEG2RAD = Math.PI / 180;
const EPS = 1e-6;
/** Minimum sin(bendAngle) (~10 deg) required to resolve axial rotation from a 3-point limb plane. */
const AXIAL_SINGULARITY_SIN = 0.1736;

// Physiological ROM limits in degrees: [min, max] for [flexion, abduction, axial]
const JOINT_ROM: Record<string, { flex: [number, number]; abd: [number, number]; axial: [number, number] }> = {
  pelvis:    { flex: [-90, 90],   abd: [-60, 60],   axial: [-180, 180] },
  torso:     { flex: [-50, 95],   abd: [-45, 45],   axial: [-75, 75] },
  head:      { flex: [-60, 70],   abd: [-45, 45],   axial: [-80, 80] },
  femur_r:   { flex: [-35, 135],  abd: [-35, 65],   axial: [-50, 50] },
  femur_l:   { flex: [-35, 135],  abd: [-35, 65],   axial: [-50, 50] },
  tibia_r:   { flex: [0, 155],    abd: [-10, 10],   axial: [-30, 30] },
  tibia_l:   { flex: [0, 155],    abd: [-10, 10],   axial: [-30, 30] },
  talus_r:   { flex: [-55, 35],   abd: [-30, 30],   axial: [-25, 25] },
  talus_l:   { flex: [-55, 35],   abd: [-30, 30],   axial: [-25, 25] },
  humerus_r: { flex: [-65, 180],  abd: [-45, 180],  axial: [-95, 95] },
  humerus_l: { flex: [-65, 180],  abd: [-45, 180],  axial: [-95, 95] },
  ulna_r:    { flex: [0, 155],    abd: [-10, 10],   axial: [-90, 90] },
  ulna_l:    { flex: [0, 155],    abd: [-10, 10],   axial: [-90, 90] },
};

// ---------------------------------------------------------------- Vector / Matrix / Quaternion math

function sub(a: Vec3, b: Vec3): Vec3 { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function dot(a: Vec3, b: Vec3): number { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
function cross(a: Vec3, b: Vec3): Vec3 {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}
function norm(a: Vec3): number { return Math.hypot(a[0], a[1], a[2]); }
function normalize(a: Vec3): Vec3 | null {
  const n = norm(a);
  return n > EPS ? [a[0] / n, a[1] / n, a[2] / n] : null;
}
function neg(a: Vec3): Vec3 { return [-a[0], -a[1], -a[2]]; }
function clamp(v: number, lo: number, hi: number): number { return Math.max(lo, Math.min(hi, v)); }

/** Multiply transpose(A) * B where columns of A and B are orthonormal basis vectors. */
function mat3MulT(a: Mat3, b: Mat3): Mat3 {
  const col = (j: number): Vec3 => [dot(a[0], b[j]), dot(a[1], b[j]), dot(a[2], b[j])];
  return [col(0), col(1), col(2)];
}

/** Build right-handed orthonormal frame [X, Y, Z] from primary Z and hint X (or Y). */
function frameFromZAndHintX(zVec: Vec3, xHint: Vec3): Mat3 | null {
  const z = normalize(zVec);
  if (!z) return null;
  const y = normalize(cross(z, xHint));
  if (!y) return null;
  const x = cross(y, z);
  return [x, y, z];
}

function frameFromZAndHintY(zVec: Vec3, yHint: Vec3): Mat3 | null {
  const z = normalize(zVec);
  if (!z) return null;
  const x = normalize(cross(yHint, z));
  if (!x) return null;
  const y = cross(z, x);
  return [x, y, z];
}

/** Convert intrinsic Y-X-Z Euler angles (radians) -> unit quaternion [x, y, z, w]. */
export function eulerYXZToQuat(rx: number, ry: number, rz: number): Quat {
  const cx = Math.cos(rx * 0.5), sx = Math.sin(rx * 0.5);
  const cy = Math.cos(ry * 0.5), sy = Math.sin(ry * 0.5);
  const cz = Math.cos(rz * 0.5), sz = Math.sin(rz * 0.5);
  // q = qy * qx * qz
  return [
    cy * sx * cz + sy * cx * sz,
    sy * cx * cz - cy * sx * sz,
    cy * cx * sz - sy * sx * cz,
    cy * cx * cz + sy * sx * sz,
  ];
}

/** Convert 3x3 orthonormal rotation matrix (columns [c0, c1, c2]) -> unit quaternion [x, y, z, w]. */
export function mat3ToQuat(m: Mat3): Quat {
  const m00 = m[0][0], m11 = m[1][1], m22 = m[2][2];
  const tr = m00 + m11 + m22;
  let x: number, y: number, z: number, w: number;
  if (tr > 0) {
    const s = Math.sqrt(tr + 1.0) * 2;
    w = 0.25 * s;
    x = (m[1][2] - m[2][1]) / s;
    y = (m[2][0] - m[0][2]) / s;
    z = (m[0][1] - m[1][0]) / s;
  } else if (m00 > m11 && m00 > m22) {
    const s = Math.sqrt(1.0 + m00 - m11 - m22) * 2;
    w = (m[1][2] - m[2][1]) / s;
    x = 0.25 * s;
    y = (m[1][0] + m[0][1]) / s;
    z = (m[2][0] + m[0][2]) / s;
  } else if (m11 > m22) {
    const s = Math.sqrt(1.0 + m11 - m00 - m22) * 2;
    w = (m[2][0] - m[0][2]) / s;
    x = (m[1][0] + m[0][1]) / s;
    y = 0.25 * s;
    z = (m[2][1] + m[1][2]) / s;
  } else {
    const s = Math.sqrt(1.0 + m22 - m00 - m11) * 2;
    w = (m[0][1] - m[1][0]) / s;
    x = (m[2][0] + m[0][2]) / s;
    y = (m[2][1] + m[1][2]) / s;
    z = 0.25 * s;
  }
  const n = Math.hypot(x, y, z, w) || 1;
  return [x / n, y / n, z / n, w / n];
}

/** Extract twist angle (radians) around local +Z from unit quaternion [x, y, z, w] via Swing-Twist decomposition. */
function quatTwistZ(q: Quat): number {
  return 2 * Math.atan2(q[2], q[3]);
}

/** Extract clinical flexion, abduction, and axial twist (degrees) from relative rotation matrix without 90-deg gimbal cap. */
function decomposeClinicalDeg(m: Mat3, abdSign: 1 | -1, axialSign: 1 | -1): [number, number, number] {
  const zx = m[2][0], zy = m[2][1], zz = m[2][2];
  let flexRad: number;
  let abdRad: number;
  if (Math.abs(zy) >= Math.abs(zx)) {
    abdRad = Math.atan2(zy * abdSign, zz);
    flexRad = Math.asin(clamp(zx, -1, 1));
  } else {
    flexRad = Math.atan2(zx, zz);
    abdRad = Math.asin(clamp(zy * abdSign, -1, 1));
  }
  const twistRad = quatTwistZ(mat3ToQuat(m)) * axialSign;
  return [flexRad * RAD2DEG, abdRad * RAD2DEG, twistRad * RAD2DEG];
}

function makeJointFromMat3(
  jointName: string,
  m: Mat3,
  obsFlex: Observability,
  obsAbd: Observability,
  obsAxial: Observability,
  abdSign: 1 | -1,
  axialSign: 1 | -1,
): JointKinematics3D {
  const [flexDeg, abdDeg, axialDeg] = decomposeClinicalDeg(m, abdSign, axialSign);
  const rom = JOINT_ROM[jointName] ?? { flex: [-180, 180], abd: [-180, 180], axial: [-180, 180] };
  const f = obsFlex === 'indeterminate' ? 0 : clamp(flexDeg, rom.flex[0], rom.flex[1]);
  const a = obsAbd === 'indeterminate' ? 0 : clamp(abdDeg, rom.abd[0], rom.abd[1]);
  const z = obsAxial === 'indeterminate' ? 0 : clamp(axialDeg, rom.axial[0], rom.axial[1]);
  // Use exact matrix quaternion when within ROM and axial is observable; otherwise reconstruct clamped quaternion.
  const inRom = Math.abs(f - flexDeg) < 1e-3 && Math.abs(a - abdDeg) < 1e-3 && Math.abs(z - axialDeg) < 1e-3;
  const q = inRom && obsAxial !== 'indeterminate'
    ? mat3ToQuat(m)
    : eulerYXZToQuat(-a * abdSign * DEG2RAD, f * DEG2RAD, z * axialSign * DEG2RAD);
  return {
    quaternion: q,
    anglesDeg: { flexion: f, abduction: a, axial: z },
    observability: { flexion: obsFlex, abduction: obsAbd, axial: obsAxial },
  };
}

function getPt(pts: Point3D[], idx: number, scores?: Array<number | null>, minScore = 0.2): Vec3 | null {
  const p = pts[idx];
  if (!p || !Number.isFinite(p[0]) || !Number.isFinite(p[1]) || !Number.isFinite(p[2])) return null;
  if (scores && idx < scores.length) {
    const s = scores[idx];
    if (s !== null && s !== undefined && s < minScore) return null;
  }
  return p;
}

function makeJoint(
  jointName: string,
  flexDeg: number,
  abdDeg: number,
  axialDeg: number,
  obsFlex: Observability,
  obsAbd: Observability,
  obsAxial: Observability,
  signMap: { flex: 1 | -1; abd: 1 | -1; axial: 1 | -1 },
): JointKinematics3D {
  const rom = JOINT_ROM[jointName] ?? { flex: [-180, 180], abd: [-180, 180], axial: [-180, 180] };
  const f = obsFlex === 'indeterminate' ? 0 : clamp(flexDeg, rom.flex[0], rom.flex[1]);
  const a = obsAbd === 'indeterminate' ? 0 : clamp(abdDeg, rom.abd[0], rom.abd[1]);
  const z = obsAxial === 'indeterminate' ? 0 : clamp(axialDeg, rom.axial[0], rom.axial[1]);
  const q = eulerYXZToQuat(a * signMap.abd * DEG2RAD, f * signMap.flex * DEG2RAD, z * signMap.axial * DEG2RAD);
  return {
    quaternion: q,
    anglesDeg: { flexion: f, abduction: a, axial: z },
    observability: { flexion: obsFlex, abduction: obsAbd, axial: obsAxial },
  };
}

/**
 * Solve 3D ISB joint kinematics from 22 Sports2D 3D keypoints (meters, Y-up).
 *
 * Keypoint indices (Sports2D / Halpe26 mapped):
 *   0:Hip, 1:RHip, 2:RKnee, 3:RAnkle, 4:RBigToe, 5:RSmallToe, 6:RHeel,
 *   7:LHip, 8:LKnee, 9:LAnkle, 10:LBigToe, 11:LSmallToe, 12:LHeel,
 *   13:Neck, 14:Head, 15:Nose, 16:RShoulder, 17:RElbow, 18:RWrist,
 *   19:LShoulder, 20:LElbow, 21:LWrist
 */
export function solveKinematics3D(
  keypoints3D: Point3D[],
  options: Kinematics3DOptions = {},
): Kinematics3DResult {
  const joints: Record<string, JointKinematics3D> = {};
  const baseObs: Observability = options.provenance ?? 'estimated';
  const minScore = options.minScore ?? 0.2;
  const pt = (i: number) => getPt(keypoints3D, i, options.scores, minScore);

  const hip = pt(0), rHip = pt(1), rKnee = pt(2), rAnkle = pt(3), rToe = pt(4), rHeel = pt(6);
  const lHip = pt(7), lKnee = pt(8), lAnkle = pt(9), lToe = pt(10), lHeel = pt(12);
  const neck = pt(13), head = pt(14), nose = pt(15);
  const rSh = pt(16), rElb = pt(17), rWri = pt(18);
  const lSh = pt(19), lElb = pt(20), lWri = pt(21);

  // World reference frame aligned with MyoSuite rest pose (standing facing +Z world, +Y up, -X right):
  // For inferior-pointing limb frames: X_ant = +Z_w, Y_lat = -X_w (right-to-left? wait: X_ant x Y_lat = Z_inf -> (0,0,1) x (-1,0,0) = (0,-1,0))
  // For superior-pointing trunk/pelvis frames: X_ant = +Z_w, Y_lat = +X_w, Z_sup = +Y_w.
  const worldSup: Mat3 = [[0, 0, 1], [1, 0, 0], [0, 1, 0]];
  const worldInf: Mat3 = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]];

  // 1. Pelvis frame (superior +Z = Hip->Neck, lateral +Y = RHip->LHip)
  let pelvisSup: Mat3 | null = null;
  let pelvisInf: Mat3 | null = null;
  if (hip && rHip && lHip && neck) {
    pelvisSup = frameFromZAndHintY(sub(neck, hip), sub(lHip, rHip));
    if (pelvisSup) {
      // Inferior-pointing pelvis frame for hips: same X_ant, flipped Y and Z
      pelvisInf = [pelvisSup[0], neg(pelvisSup[1]), neg(pelvisSup[2])];
      const rPelvis = mat3MulT(worldSup, pelvisSup);
      joints.pelvis = makeJointFromMat3('pelvis', rPelvis, baseObs, baseObs, baseObs, 1, 1);
    }
  }

  // 2. Torso / Thorax frame (superior +Z = Hip->Neck, lateral +Y = RShoulder->LShoulder)
  let torsoSup: Mat3 | null = null;
  let torsoInf: Mat3 | null = null;
  if (hip && neck && rSh && lSh) {
    torsoSup = frameFromZAndHintY(sub(neck, hip), sub(lSh, rSh));
    if (torsoSup) {
      torsoInf = [torsoSup[0], neg(torsoSup[1]), neg(torsoSup[2])];
      const ref = pelvisSup ?? worldSup;
      const rTorso = mat3MulT(ref, torsoSup);
      joints.torso = makeJointFromMat3('torso', rTorso, baseObs, baseObs, baseObs, 1, 1);
    }
  }

  // 3. Head frame (superior +Z = Neck->Head, anterior +X hint = Neck->Nose)
  if (neck && head && nose) {
    const headSup = frameFromZAndHintX(sub(head, neck), sub(nose, neck));
    if (headSup) {
      const ref = torsoSup ?? worldSup;
      const rHead = mat3MulT(ref, headSup);
      joints.head = makeJointFromMat3('head', rHead, baseObs, baseObs, baseObs, 1, 1);
    }
  }

  // Helper for 2-segment limbs (hip+knee+ankle or shoulder+elbow+wrist)
  const solveLimb = (
    side: 'r' | 'l',
    proxJoint: string,
    distJoint: string,
    p0: Vec3 | null,
    p1: Vec3 | null,
    p2: Vec3 | null,
    parentInf: Mat3,
    isLeg: boolean,
  ): Mat3 | null => {
    if (!p0 || !p1) return null;
    const uVec = normalize(sub(p1, p0)); // proximal bone (femur / humerus) along +Z_inf
    if (!uVec) return null;

    let axialObs: Observability = 'indeterminate';
    let proxFrame: Mat3 | null = null;
    let distFlexDeg = 0;
    let distObs: Observability = 'indeterminate';

    if (p2) {
      const lVec = normalize(sub(p2, p1)); // distal bone (tibia / forearm)
      if (lVec) {
        const cosBend = clamp(dot(uVec, lVec), -1, 1);
        distFlexDeg = Math.acos(cosBend) * RAD2DEG;
        distObs = baseObs;

        // Hinge lateral axis from the bend plane:
        // For knee flexion (tibia bends posteriorly, -X), cross(uVec, lVec) points along -Y (left-to-right),
        // so Y_lat = normalize(cross(lVec, uVec)) for leg; for elbow flexion (forearm bends anteriorly, +X),
        // Y_lat = normalize(cross(uVec, lVec)).
        const hingeRaw = isLeg ? cross(lVec, uVec) : cross(uVec, lVec);
        const sinBend = norm(hingeRaw);
        if (sinBend >= AXIAL_SINGULARITY_SIN) {
          proxFrame = frameFromZAndHintY(uVec, hingeRaw);
          axialObs = baseObs;
        }
      }
    }

    if (!proxFrame) {
      // Straight limb or missing distal point: axial rotation is geometrically indeterminate!
      // Project parent lateral axis to build a zero-twist swing-only frame.
      proxFrame = frameFromZAndHintY(uVec, parentInf[1]) ?? frameFromZAndHintX(uVec, parentInf[0]);
      axialObs = 'indeterminate';
    }
    if (!proxFrame) return null;

    const rProx = mat3MulT(parentInf, proxFrame);
    const abdSign: 1 | -1 = side === 'r' ? 1 : -1;
    const axialSign: 1 | -1 = side === 'r' ? 1 : -1;

    joints[proxJoint] = makeJointFromMat3(
      proxJoint, rProx, baseObs, baseObs, axialObs, abdSign, axialSign,
    );

    if (distObs !== 'indeterminate') {
      // Knee flexes backward (-Y in MyoSuite), elbow flexes forward (+Y in MyoSuite)
      const distFlexSign: 1 | -1 = isLeg ? -1 : 1;
      joints[distJoint] = makeJoint(
        distJoint,
        distFlexDeg,
        0,
        0,
        distObs,
        'indeterminate',
        'indeterminate',
        { flex: distFlexSign, abd: 1, axial: 1 },
      );
    }

    return proxFrame;
  };

  const lowerParent = pelvisInf ?? worldInf;
  const upperParent = torsoInf ?? worldInf;

  // 4. Lower limbs (hips + knees)
  const rFemur = solveLimb('r', 'femur_r', 'tibia_r', rHip, rKnee, rAnkle, lowerParent, true);
  const lFemur = solveLimb('l', 'femur_l', 'tibia_l', lHip, lKnee, lAnkle, lowerParent, true);

  // 5. Ankles (preserving Halpe26 Heel/BigToe landmarks)
  const solveAnkle = (
    jointName: string,
    knee: Vec3 | null,
    ankle: Vec3 | null,
    heel: Vec3 | null,
    toe: Vec3 | null,
    femurFrame: Mat3 | null,
  ) => {
    if (!knee || !ankle || !toe) return;
    const tibiaZ = normalize(sub(ankle, knee));
    const footFwd = normalize(sub(toe, heel ?? ankle));
    if (!tibiaZ || !footFwd) return;
    // Neutral standing: footFwd is perpendicular to tibiaZ (90 deg). Dorsiflexion < 90 deg -> positive angle.
    const angleDeg = 90 - Math.acos(clamp(dot(neg(tibiaZ), footFwd), -1, 1)) * RAD2DEG;
    const obsAbd: Observability = femurFrame ? baseObs : 'indeterminate';
    joints[jointName] = makeJoint(
      jointName, angleDeg, 0, 0,
      baseObs, obsAbd, 'indeterminate', { flex: 1, abd: 1, axial: 1 },
    );
  };
  solveAnkle('talus_r', rKnee, rAnkle, rHeel, rToe, rFemur);
  solveAnkle('talus_l', lKnee, lAnkle, lHeel, lToe, lFemur);

  // 6. Upper limbs (shoulders + elbows)
  solveLimb('r', 'humerus_r', 'ulna_r', rSh, rElb, rWri, upperParent, false);
  solveLimb('l', 'humerus_l', 'ulna_l', lSh, lElb, lWri, upperParent, false);

  return { joints };
}
