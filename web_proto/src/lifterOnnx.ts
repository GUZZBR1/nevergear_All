/*
 * Causal 2D -> 3D ONNX pose lifter runtime (tinygrad philosophy: minimal, model-agnostic).
 *
 * Works with any standard H36M-17 sequence lifter exported to ONNX:
 *   - MotionAGFormer-XS: input [1, 27, 17, 2] or [1, 27, 17, 3] -> output [1, 27, 17, 3]
 *   - MotionBERT-lite:   input [1, 81, 17, 3] -> output [1, 81, 17, 3]
 *   - VideoPose3D:       input [1, T, 17, 2]  -> output [1, 1, 17, 3] or [1, T, 17, 3]
 *
 * Strictly causal: maintains a ring buffer of past frames [t-T+1 ... t] (padded with the
 * oldest available frame during warmup) and reads ONLY the latest frame output (index T-1).
 * Never uses future frames. Preserves Halpe26 foot landmarks (Heel, BigToe, SmallToe) by
 * anchoring their 2D offsets relative to the lifted 3D ankles.
 */

import type { Point2D, Point3D } from './lift3d';
import { estimatePxPerMeter } from './lift3d';

/**
 * Mapping from H36M-17 joint index -> Sports2D 22-keypoint index.
 * H36M-17:
 *  0:Hip, 1:RHip, 2:RKnee, 3:RAnkle, 4:LHip, 5:LKnee, 6:LAnkle,
 *  7:Spine (mid Hip-Neck), 8:Thorax(Neck), 9:Nose, 10:Head,
 *  11:LShoulder, 12:LElbow, 13:LWrist, 14:RShoulder, 15:RElbow, 16:RWrist
 */
export const H36M_TO_SPORTS2D: ReadonlyArray<number> = [
  0,  // 0: Hip
  1,  // 1: RHip
  2,  // 2: RKnee
  3,  // 3: RAnkle
  7,  // 4: LHip
  8,  // 5: LKnee
  9,  // 6: LAnkle
  -1, // 7: Spine (synthesized as midpoint of Hip[0] and Neck[13])
  13, // 8: Thorax / Neck
  15, // 9: Nose
  14, // 10: Head
  19, // 11: LShoulder
  20, // 12: LElbow
  21, // 13: LWrist
  16, // 14: RShoulder
  17, // 15: RElbow
  18, // 16: RWrist
];

export interface LifterSpec {
  windowSize: number;     // e.g. 27 (MotionAGFormer-XS) or 81 (MotionBERT)
  channels: 2 | 3;        // 2 = (x, y), 3 = (x, y, score)
  inputName: string;
  outputName: string;
}

/**
 * Normalize 22 Sports2D 2D keypoints into H36M-17 [-1, 1] screen coordinates
 * (standard MotionAGFormer / MotionBERT convention: x = (2*u - W)/W, y = (2*v - H)/W).
 */
export function sports2DToH36MFrame(
  keypoints: Point2D[],
  scores: Array<number | null> | undefined,
  imgW: number,
  imgH: number,
  channels: 2 | 3,
): Float32Array {
  const out = new Float32Array(17 * channels);
  const scale = Math.max(imgW, 1);
  for (let j = 0; j < 17; j++) {
    let pt: Point2D = null;
    let sc = 0;
    if (j === 7) {
      // Spine = midpoint(Hip, Neck)
      const hip = keypoints[0], neck = keypoints[13];
      if (hip && neck) {
        pt = [(hip[0] + neck[0]) * 0.5, (hip[1] + neck[1]) * 0.5];
        sc = Math.min(scores?.[0] ?? 1, scores?.[13] ?? 1);
      }
    } else {
      const sIdx = H36M_TO_SPORTS2D[j];
      pt = keypoints[sIdx] ?? null;
      sc = pt ? (scores?.[sIdx] ?? 1) : 0;
    }
    const base = j * channels;
    if (pt && Number.isFinite(pt[0]) && Number.isFinite(pt[1])) {
      out[base] = (pt[0] - imgW * 0.5) / (scale * 0.5);
      out[base + 1] = (pt[1] - imgH * 0.5) / (scale * 0.5);
      if (channels === 3) out[base + 2] = sc;
    }
  }
  return out;
}

/**
 * Map a single H36M-17 3D frame (root-relative, Y-up meters) back to 22 Sports2D 3D keypoints,
 * preserving Halpe26 foot landmarks (RBigToe[4], RSmallToe[5], RHeel[6], LBigToe[10], LSmallToe[11], LHeel[12])
 * by projecting their 2D offsets relative to the ankles at the estimated metric scale.
 */
export function h36MToSports2D3D(
  h36m3d: Float32Array,
  keypoints2d: Point2D[],
  heightMeters = 1.75,
): Point3D[] {
  const out: Point3D[] = new Array(22).fill(null);
  for (let j = 0; j < 17; j++) {
    const sIdx = H36M_TO_SPORTS2D[j];
    if (sIdx < 0) continue;
    const x = h36m3d[j * 3], y = h36m3d[j * 3 + 1], z = h36m3d[j * 3 + 2];
    if (Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z)) {
      // H36M camera coords (+X right, +Y down, +Z away) -> right-handed Y-up (+X right, +Y up, +Z toward camera):
      // 180-deg rotation around X: (x, -y, -z), det = +1 (preserves handedness & cross products).
      out[sIdx] = [x, -y, -z];
    }
  }

  // Preserve Halpe26 foot landmarks relative to the lifted 3D ankles
  const pxPerM = estimatePxPerMeter(keypoints2d, heightMeters);
  if (pxPerM > 1e-6) {
    const attachFoot = (ankleIdx: number, footIndices: number[]) => {
      const a3 = out[ankleIdx];
      const a2 = keypoints2d[ankleIdx];
      if (!a3 || !a2) return;
      for (const fIdx of footIndices) {
        const f2 = keypoints2d[fIdx];
        if (!f2) continue;
        out[fIdx] = [
          a3[0] + (f2[0] - a2[0]) / pxPerM,
          a3[1] - (f2[1] - a2[1]) / pxPerM,
          a3[2],
        ];
      }
    };
    attachFoot(3, [4, 5, 6]);    // Right foot
    attachFoot(9, [10, 11, 12]); // Left foot
  }

  return out;
}

// Kinematic tree for Sports2D 22-keypoint skeleton: [parent, child, Winter2009 stature fraction]
const S2D_BONE_TREE: ReadonlyArray<[number, number, number]> = [
  [0, 1, 0.053],   // Hip -> RHip
  [1, 2, 0.245],   // RHip -> RKnee
  [2, 3, 0.246],   // RKnee -> RAnkle
  [0, 7, 0.053],   // Hip -> LHip
  [7, 8, 0.245],   // LHip -> LKnee
  [8, 9, 0.246],   // LKnee -> LAnkle
  [0, 13, 0.288],  // Hip -> Neck
  [13, 14, 0.130], // Neck -> Head
  [13, 16, 0.129], // Neck -> RShoulder
  [16, 17, 0.186], // RShoulder -> RElbow
  [17, 18, 0.146], // RElbow -> RWrist
  [13, 19, 0.129], // Neck -> LShoulder
  [19, 20, 0.186], // LShoulder -> LElbow
  [20, 21, 0.146], // LElbow -> LWrist
];

/**
 * Scale and stabilize neural 3D keypoints (from MotionAGFormer-XS) into metric meters
 * WITHOUT inventing fake out-of-plane depth dz = sqrt(L^2 - dx^2 - dy^2).
 *
 * Why: forcing L^2 - dx^2 - dy^2 on a standing-still person whose observed 2D bones differ
 * from Winter 2009 proportions (up to 18.3% on real subjects) hallucinates large fake Z offsets
 * and bends stationary limbs. Instead, we preserve the neural 3D geometry directly, normalize
 * its global scale to metric meters using the observed trunk/thigh length, and mask occluded
 * keypoints (score < minScore).
 */
export function refineLifted3DWith2DRays(
  neural3d: Point3D[],
  keypoints2d: Point2D[],
  scores?: Array<number | null>,
  heightMeters = 1.75,
  minScore = 0.2,
): Point3D[] {
  if (!neural3d[0]) return neural3d;
  const root = neural3d[0];

  // Compute global metric scale from neural trunk (Hip[0]->Neck[13]) vs expected stature fraction (0.288 * H)
  let scale = 1.0;
  const neck = neural3d[13];
  if (neck) {
    const trunkLen = Math.hypot(neck[0] - root[0], neck[1] - root[1], neck[2] - root[2]);
    if (trunkLen > 1e-4) scale = (0.288 * heightMeters) / trunkLen;
  }

  const out: Point3D[] = new Array(22).fill(null);
  for (let i = 0; i < 22; i++) {
    const p = neural3d[i];
    const k2 = keypoints2d[i];
    // Never invent 3D positions for out-of-frame or low-confidence keypoints
    if (!p || !k2) continue;
    const sc = scores?.[i];
    if (sc !== null && sc !== undefined && sc < minScore) continue;
    out[i] = [(p[0] - root[0]) * scale, (p[1] - root[1]) * scale, (p[2] - root[2]) * scale];
  }

  // Re-anchor preserved Halpe26 foot landmarks relative to 3D ankles
  const pxPerM = estimatePxPerMeter(keypoints2d, heightMeters);
  if (pxPerM > 1e-6) {
    const reanchorFoot = (ankleIdx: number, footIndices: number[]) => {
      const a3 = out[ankleIdx], a2 = keypoints2d[ankleIdx];
      if (!a3 || !a2) return;
      for (const fIdx of footIndices) {
        const f2 = keypoints2d[fIdx];
        if (!f2) continue;
        out[fIdx] = [a3[0] + (f2[0] - a2[0]) / pxPerM, a3[1] - (f2[1] - a2[1]) / pxPerM, a3[2]];
      }
    };
    reanchorFoot(3, [4, 5, 6]);
    reanchorFoot(9, [10, 11, 12]);
  }

  return out;
}

/**
 * Strictly causal sliding-window buffer for 2D -> 3D sequence lifters.
 * Never accesses future frames: on frame t, feeds [t-T+1 ... t] (repeating frame 0 during warmup)
 * and extracts ONLY output index T-1.
 */
export class CausalWindowBuffer {
  private history: Float32Array[] = [];

  constructor(readonly windowSize: number, readonly channels: 2 | 3) {}

  reset(): void {
    this.history = [];
  }

  push(frame: Float32Array): Float32Array {
    this.history.push(frame);
    if (this.history.length > this.windowSize) this.history.shift();

    const stride = 17 * this.channels;
    const packed = new Float32Array(this.windowSize * stride);
    const padCount = this.windowSize - this.history.length;
    const oldest = this.history[0];
    for (let t = 0; t < this.windowSize; t++) {
      const src = t < padCount ? oldest : this.history[t - padCount];
      packed.set(src, t * stride);
    }
    return packed;
  }
}
