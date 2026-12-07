/*
 * Lightweight anthropometric 2D -> 3D monocular pose lifter (Taylor / weak-perspective).
 * Zero external model weights: uses standard anthropometric segment proportions (Winter 2009)
 * to recover out-of-plane depth |dz| = sqrt(max(0, L^2 - dx^2 - dy^2)) along the kinematic tree.
 */

export type Point2D = [number, number] | null;
export type Point3D = [number, number, number] | null;

// Standard segment length fractions of stature H (Winter 2009, Biomechanics and Motor Control)
const SEGMENTS: Array<[parent: number, child: number, frac: number]> = [
  [0, 1, 0.053],   // Hip -> RHip
  [1, 2, 0.245],   // RHip -> RKnee (femur)
  [2, 3, 0.246],   // RKnee -> RAnkle (tibia)
  [0, 7, 0.053],   // Hip -> LHip
  [7, 8, 0.245],   // LHip -> LKnee (femur)
  [8, 9, 0.246],   // LKnee -> LAnkle (tibia)
  [0, 13, 0.288],  // Hip -> Neck (trunk)
  [13, 14, 0.130], // Neck -> Head
  [13, 16, 0.129], // Neck -> RShoulder
  [16, 17, 0.186], // RShoulder -> RElbow (humerus)
  [17, 18, 0.146], // RElbow -> RWrist (forearm)
  [13, 19, 0.129], // Neck -> LShoulder
  [19, 20, 0.186], // LShoulder -> LElbow (humerus)
  [20, 21, 0.146], // LElbow -> LWrist (forearm)
];

/** Estimate pixels-per-meter from the maximum projected ratio across visible segments. */
export function estimatePxPerMeter(keypoints: Point2D[], heightMeters = 1.75): number {
  let maxScale = 0;
  for (const [p, c, frac] of SEGMENTS) {
    const a = keypoints[p], b = keypoints[c];
    if (!a || !b) continue;
    const lenPx = Math.hypot(b[0] - a[0], b[1] - a[1]);
    const scale = lenPx / (frac * heightMeters);
    if (scale > maxScale) maxScale = scale;
  }
  return maxScale;
}

/**
 * Lift 22 Sports2D keypoints (pixels, Y-down) into metric 3D coordinates (meters, Y-up, origin at Hip).
 * Optional prevZ preserves out-of-plane sign continuity across frames.
 */
export function liftPose2Dto3D(
  keypoints: Point2D[],
  heightMeters = 1.75,
  prevZ?: Array<number | null>,
): Point3D[] {
  const out: Point3D[] = new Array(keypoints.length).fill(null);
  const root = keypoints[0];
  if (!root) return out;
  const pxPerM = estimatePxPerMeter(keypoints, heightMeters);
  if (pxPerM <= 1e-6) return out;

  out[0] = [0, 0, 0];
  for (const [p, c, frac] of SEGMENTS) {
    const p3 = out[p];
    const a = keypoints[p], b = keypoints[c];
    if (!p3 || !a || !b) continue;
    const dx = (b[0] - a[0]) / pxPerM;
    const dy = -(b[1] - a[1]) / pxPerM; // flip image Y-down to metric Y-up
    const L = frac * heightMeters;
    const rem = L * L - dx * dx - dy * dy;
    const dzAbs = rem > 0 ? Math.sqrt(rem) : 0;
    const sign = prevZ && typeof prevZ[c] === 'number' && (prevZ[c] as number) < 0 ? -1 : 1;
    out[c] = [p3[0] + dx, p3[1] + dy, p3[2] + sign * dzAbs];
  }
  return out;
}
