/*
 * Port of the Sports2D / Pose2Sim maths used per frame:
 * - angle conventions (Pose2Sim common.py: points_to_angles, fixed_angles, angle_dict)
 * - compute_angle and compute_angles_for_person (Sports2D/process.py)
 * - add_shoulder_neck_hip_coords (Pose2Sim common.py)
 * - sort_people_sports2d without predict_displacement (Pose2Sim common.py), Hungarian assignment
 * - threshold of low-likelihood keypoints (process_fun / realtime.py)
 * - One Euro filter, frame by frame (realtime.py)
 *
 * NaN is used for missing values, as in numpy. Where numpy's NaN handling changes a result
 * (nansum in the keypoint distance, IoU with NaN boxes), the same rule is applied here.
 */

export type Point = [number, number];
/** [keypoint names, type, offset, scaling], as in Pose2Sim angle_dict */
export type AngleDef = [string[], string, number, number];
export type AngleDict = Record<string, AngleDef>;

export interface PoseParams {
  keypoint_likelihood_threshold: number;
  average_likelihood_threshold: number;
  keypoint_number_threshold: number;
}

// ---------------------------------------------------------------- numeric helpers
/** Python-style modulo: the result has the sign of the divisor. */
export function pyMod(a: number, b: number): number {
  return ((a % b) + b) % b;
}

const RAD2DEG = 180 / Math.PI;

// ---------------------------------------------------------------- angles
/**
 * Pose2Sim points_to_angles, 2D only.
 * 2 points: angle of the vector w.r.t. horizontal (atan2).
 * 3 points: angle between a-b and c-b. 4 points: angle between b-a and d-c.
 */
export function pointsToAngles(points: Point[]): number {
  if (points.length < 2) return NaN;
  if (points.length === 2) {
    const ux = points[0][0] - points[1][0];
    const uy = points[0][1] - points[1][1];
    return Math.atan2(uy, ux) * RAD2DEG;
  }
  let u: Point, v: Point;
  if (points.length === 3) {
    u = [points[0][0] - points[1][0], points[0][1] - points[1][1]];
    v = [points[2][0] - points[1][0], points[2][1] - points[1][1]];
  } else if (points.length === 4) {
    u = [points[1][0] - points[0][0], points[1][1] - points[0][1]];
    v = [points[3][0] - points[2][0], points[3][1] - points[2][1]];
  } else {
    return NaN;
  }
  const cross = u[0] * v[1] - u[1] * v[0];
  const dot = u[0] * v[0] + u[1] * v[1];
  return -Math.atan2(cross, dot) * RAD2DEG;
}

/** Pose2Sim fixed_angles: apply offset and scaling, then wrap to (-180, 180], or (-90, 90] for pelvis and shoulders. */
export function fixedAngles(points: Point[], name: string, angleDict: AngleDict): number {
  const [, , offset, scaling] = angleDict[name];
  let ang = pointsToAngles(points);
  ang = (ang + offset) * scaling;
  if (name === 'pelvis' || name === 'shoulders') {
    return pyMod(ang + 90, 180) - 90;
  }
  return pyMod(ang + 180, 360) - 180;
}

/** Sports2D compute_angle: coordinates of the named keypoints, NaN when a keypoint is missing. */
export function computeAngle(
  name: string, X: number[], Y: number[], angleDict: AngleDict,
  keypointsIds: number[], keypointsNames: string[],
): number {
  const params = angleDict[name];
  if (!params) return NaN;
  const idxOf = (kpt: string) => keypointsIds[keypointsNames.indexOf(kpt)];
  const coords: Point[] = [];
  for (const kpt of params[0]) {
    const i = keypointsNames.indexOf(kpt);
    if (i < 0) return NaN;
    coords.push([X[idxOf(kpt)], Y[idxOf(kpt)]]);
  }
  return fixedAngles(coords, name, angleDict);
}

export interface AnglesForPerson {
  Xflipped: number[];
  angles: number[];
  visibleSideFrame: string;
}

/**
 * Sports2D compute_angles_for_person. visibleSide: 'auto', 'right', 'left', 'front', 'back' or 'none'.
 * LRdirection: [LBigToe, LHeel, RBigToe, RHeel] as indices into X, or null when the feet are missing.
 */
export function computeAnglesForPerson(
  X: number[], Y: number[], visibleSide: string, hasToeHeel: boolean,
  keypointsIds: number[], keypointsNames: string[], angleNames: string[], angleDict: AngleDict,
  LRdirection: [number, number, number, number] | null,
): AnglesForPerson {
  let frameSide: string;
  if (visibleSide === 'auto') {
    if (hasToeHeel && LRdirection !== null) {
      const [ltoe, lheel, rtoe, rheel] = LRdirection;
      const right = X[rtoe] - X[rheel];
      const left = X[ltoe] - X[lheel];
      const global = right + left;
      // NaN >= 0 is false, as with numpy
      frameSide = global >= 0 ? 'right' : 'left';
    } else {
      frameSide = 'right';
    }
  } else {
    frameSide = visibleSide;
  }

  let Xflipped: number[];
  if (frameSide === 'right' || frameSide === 'none') {
    Xflipped = X.slice();
  } else if (frameSide === 'left') {
    Xflipped = X.map((v) => -v);
  } else if (frameSide === 'front' || frameSide === 'back') {
    const prefix = frameSide === 'front' ? 'R' : 'L';
    Xflipped = X.slice();
    for (const k of keypointsNames) {
      if (k.startsWith(prefix)) {
        const idx = keypointsIds[keypointsNames.indexOf(k)];
        Xflipped[idx] = -Xflipped[idx];
      }
    }
  } else {
    Xflipped = X.slice();
  }

  const angles = angleNames.map((name) => {
    const params = angleDict[name];
    if (!params) return NaN;
    const missing = params[0].some((kpt) => !keypointsNames.includes(kpt));
    return missing ? NaN : computeAngle(name, Xflipped, Y, angleDict, keypointsIds, keypointsNames);
  });
  return { Xflipped, angles, visibleSideFrame: frameSide };
}

// ---------------------------------------------------------------- missing shoulder, neck, hip
function euclid(a: Point, b: Point): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1]);
}

export interface PersonArrays {
  X: number[];
  Y: number[];
  S: number[];
}

/**
 * Pose2Sim add_shoulder_neck_hip_coords: appends one keypoint (RShoulder, LShoulder, Hip or Neck)
 * computed from the others. The caller appends the name and the id.
 */
export function addShoulderNeckHipCoords(
  kpt: string, person: PersonArrays, ids: number[], names: string[],
): PersonArrays {
  const nameIds = [...names, kpt];
  const idsFull = [...ids, person.X.length];
  const at = (n: string) => idsFull[nameIds.indexOf(n)];
  const pt = (n: string): Point => [person.X[at(n)], person.Y[at(n)]];
  const sc = (n: string) => person.S[at(n)];
  let x: number, y: number, s: number;
  if (kpt === 'RShoulder' || kpt === 'LShoulder') {
    const rknee = pt('RKnee'), rhip = pt('RHip'), lhip = pt('LHip'), lknee = pt('LKnee');
    const kneeHipDist = (euclid(rknee, rhip) + euclid(lknee, lhip)) / 2;
    if (kpt === 'LShoulder') {
      x = lhip[0];
      y = lhip[1] - 1.4 * kneeHipDist;
      s = (sc('LKnee') + sc('LHip')) / 2;
    } else {
      x = rhip[0];
      y = rhip[1] - 1.4 * kneeHipDist;
      s = (sc('RKnee') + sc('LHip')) / 2;
    }
  } else if (kpt === 'Neck') {
    x = (Math.abs(person.X[at('LShoulder')]) + Math.abs(person.X[at('RShoulder')])) / 2;
    y = (person.Y[at('LShoulder')] + person.Y[at('RShoulder')]) / 2;
    s = (sc('LShoulder') + sc('RShoulder')) / 2;
  } else if (kpt === 'Hip') {
    x = (Math.abs(person.X[at('LHip')]) + Math.abs(person.X[at('RHip')])) / 2;
    y = (person.Y[at('LHip')] + person.Y[at('RHip')]) / 2;
    s = (sc('LHip') + sc('RHip')) / 2;
  } else {
    throw new Error(`kpt must be RShoulder, LShoulder, Neck or Hip: ${kpt}`);
  }
  return { X: [...person.X, x], Y: [...person.Y, y], S: [...person.S, s] };
}

// ---------------------------------------------------------------- likelihood thresholds
/** process_fun / realtime.py: drop keypoints below the threshold; drop the whole person if too few remain. */
export function thresholdPerson(kpts: Point[], scores: number[], pose: PoseParams): PersonArrays {
  const thr = pose.keypoint_likelihood_threshold;
  const X = kpts.map((p, i) => (scores[i] < thr ? NaN : p[0]));
  const Y = kpts.map((p, i) => (scores[i] < thr ? NaN : p[1]));
  const S = scores.map((s) => (s < thr ? NaN : s));
  const good = S.filter((s) => !Number.isNaN(s));
  const enoughGood = good.length >= S.length * pose.keypoint_number_threshold;
  const mean = good.length > 0 ? good.reduce((a, b) => a + b, 0) / good.length : 0;
  const averageEnough = mean >= pose.average_likelihood_threshold;
  if (!enoughGood || !averageEnough) {
    return { X: X.map(() => NaN), Y: Y.map(() => NaN), S: S.map(() => NaN) };
  }
  return { X, Y, S };
}

// ---------------------------------------------------------------- assignment (Hungarian)
/**
 * Min-cost assignment on a rectangular matrix, same result as scipy linear_sum_assignment
 * up to ties. Returns [row, col] pairs, min(n, m) of them.
 */
export function linearSumAssignment(cost: number[][]): Array<[number, number]> {
  const n0 = cost.length;
  const m0 = n0 > 0 ? cost[0].length : 0;
  if (n0 === 0 || m0 === 0) return [];
  const transpose = n0 > m0;
  const C = transpose
    ? Array.from({ length: m0 }, (_, j) => Array.from({ length: n0 }, (_, i) => cost[i][j]))
    : cost;
  const n = C.length, m = C[0].length;
  const u = new Float64Array(n + 1), v = new Float64Array(m + 1);
  const p = new Int32Array(m + 1), way = new Int32Array(m + 1);
  for (let i = 1; i <= n; i++) {
    p[0] = i;
    let j0 = 0;
    const minv = new Float64Array(m + 1).fill(Infinity);
    const used = new Uint8Array(m + 1);
    do {
      used[j0] = 1;
      const i0 = p[j0];
      let delta = Infinity, j1 = 0;
      for (let j = 1; j <= m; j++) {
        if (!used[j]) {
          const cur = C[i0 - 1][j - 1] - u[i0] - v[j];
          if (cur < minv[j]) { minv[j] = cur; way[j] = j0; }
          if (minv[j] < delta) { delta = minv[j]; j1 = j; }
        }
      }
      for (let j = 0; j <= m; j++) {
        if (used[j]) { u[p[j]] += delta; v[j] -= delta; } else { minv[j] -= delta; }
      }
      j0 = j1;
    } while (p[j0] !== 0);
    do {
      const j1 = way[j0];
      p[j0] = p[j1];
      j0 = j1;
    } while (j0 !== 0);
  }
  const pairs: Array<[number, number]> = [];
  for (let j = 1; j <= m; j++) {
    if (p[j] !== 0) pairs.push([p[j] - 1, j - 1]);
  }
  pairs.sort((a, b) => a[0] - b[0]);
  return transpose ? pairs.map(([r, c]) => [c, r] as [number, number]) : pairs;
}

// ---------------------------------------------------------------- tracking
export interface SortOptions {
  matchBy: 'keypoints' | 'bbox';
  maxDist: number | null;
  maxUnseenFrames: number | null;
  framesSinceLastSeen: number[] | null;
}

export interface SortResult {
  tracked: Point[][];   // previous-frame memory for the next call
  sorted: Point[][];    // detections re-ordered like the previous frame, NaN in empty slots
  scores: number[][];
  framesSinceLastSeen: number[];
}

function nanBbox(kpts: Point[]): [number, number, number, number] {
  let x1 = Infinity, y1 = Infinity, x2 = -Infinity, y2 = -Infinity;
  for (const [x, y] of kpts) {
    if (!Number.isNaN(x)) { x1 = Math.min(x1, x); x2 = Math.max(x2, x); }
    if (!Number.isNaN(y)) { y1 = Math.min(y1, y); y2 = Math.max(y2, y); }
  }
  if (x1 === Infinity || y1 === Infinity) return [NaN, NaN, NaN, NaN]; // numpy nanmin of all-NaN gives NaN
  return [x1, y1, x2, y2];
}

/** Pose2Sim sort_people_sports2d (keypoints or bbox matching, staleness, no displacement prediction). */
export function sortPeopleSports2d(
  prev: Point[][], curr: Point[][], currScores: number[][], opts: SortOptions,
): SortResult {
  const nPrev = prev.length, nCurr = curr.length;
  if (nPrev === 0 && nCurr === 0) {
    return { tracked: [], sorted: [], scores: [], framesSinceLastSeen: [] };
  }
  if (nPrev === 0) {
    return {
      tracked: curr.map((k) => k.slice()), sorted: curr, scores: currScores,
      framesSinceLastSeen: new Array(nCurr).fill(0),
    };
  }
  const useStaleness = opts.maxUnseenFrames !== null;
  const fsls = opts.framesSinceLastSeen ?? new Array(nPrev).fill(0);
  const L = prev[0].length;

  // distance matrix (nPrev x nCurr)
  const dist: number[][] = [];
  if (opts.matchBy === 'bbox') {
    const boxPrev = prev.map(nanBbox);
    const boxCurr = curr.map(nanBbox);
    for (let i = 0; i < nPrev; i++) {
      const row: number[] = [];
      for (let j = 0; j < nCurr; j++) {
        const a = boxPrev[i], b = boxCurr[j];
        const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
        const iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
        const inter = ix * iy;
        const areaA = (a[2] - a[0]) * (a[3] - a[1]);
        const areaB = (b[2] - b[0]) * (b[3] - b[1]);
        const union = areaA + areaB - inter;
        const iou = union > 0 ? inter / union : 0; // NaN > 0 is false: NaN boxes get IoU 0
        row.push(1 - iou);
      }
      dist.push(row);
    }
  } else {
    for (let i = 0; i < nPrev; i++) {
      const row: number[] = [];
      for (let j = 0; j < nCurr; j++) {
        // np.nansum of squared differences per keypoint, then nanmean over keypoints
        let total = 0;
        for (let l = 0; l < L; l++) {
          let sq = 0;
          for (let c = 0; c < 2; c++) {
            const d = curr[j][l][c] - prev[i][l][c];
            if (!Number.isNaN(d)) sq += d * d;
          }
          total += Math.sqrt(sq);
        }
        row.push(total / L);
      }
      dist.push(row);
    }
  }

  if (useStaleness) {
    for (let i = 0; i < nPrev; i++) {
      if (fsls[i] >= (opts.maxUnseenFrames as number)) dist[i] = dist[i].map(() => 1e10);
    }
  }

  const assignment = opts.maxDist !== null
    ? dist.map((row) => row.map((d) => (d > (opts.maxDist as number) ? 1e10 : d)))
    : dist;
  const pairs = linearSumAssignment(assignment);
  const valid = opts.maxDist !== null
    ? pairs.filter(([i, j]) => dist[i][j] <= (opts.maxDist as number))
    : pairs;

  const associatedCurr = new Set(valid.map(([, j]) => j));
  const unassociated: number[] = [];
  for (let j = 0; j < nCurr; j++) if (!associatedCurr.has(j)) unassociated.push(j);
  const nTotal = nPrev + unassociated.length;

  const nanKpts = (): Point[] => Array.from({ length: L }, () => [NaN, NaN] as Point);
  const sorted: Point[][] = Array.from({ length: nTotal }, nanKpts);
  const scores: number[][] = Array.from({ length: nTotal }, () => new Array(L).fill(NaN));
  for (const [i, j] of valid) {
    sorted[i] = curr[j].map((p) => [p[0], p[1]] as Point);
    scores[i] = currScores[j].slice();
  }
  unassociated.forEach((j, k) => {
    sorted[nPrev + k] = curr[j].map((p) => [p[0], p[1]] as Point);
    scores[nPrev + k] = currScores[j].slice();
  });

  // keep previous coordinates where the new frame has none
  const tracked: Point[][] = sorted.map((kpts, i) => kpts.map((p, l) => {
    const pp: Point = i < nPrev ? prev[i][l] : [NaN, NaN];
    return [
      Number.isNaN(p[0]) && !Number.isNaN(pp[0]) ? pp[0] : p[0],
      Number.isNaN(p[1]) && !Number.isNaN(pp[1]) ? pp[1] : p[1],
    ] as Point;
  }));

  const newFsls = new Array(nTotal).fill(0);
  for (let i = 0; i < nPrev; i++) newFsls[i] = fsls[i] + 1;
  for (const [i] of valid) newFsls[i] = 0;

  return { tracked, sorted, scores, framesSinceLastSeen: newFsls };
}

// ---------------------------------------------------------------- One Euro filter
/**
 * One Euro filter (Casiez et al., 2012) on flat arrays of x, y values. NaN stays NaN and
 * resets the state of that value.
 */
export class OneEuroArray {
  private xPrev: Float64Array | null = null;
  private dxPrev: Float64Array | null = null;
  private tPrev = 0;

  constructor(
    private readonly minCutoff = 1.0,
    private readonly beta = 0.01,
    private readonly dCutoff = 1.0,
  ) {}

  private static alpha(cutoff: number, dt: number): number {
    const tau = 1 / (2 * Math.PI * cutoff);
    return 1 / (1 + tau / dt);
  }

  apply(x: number[], t: number): number[] {
    if (this.xPrev === null || this.dxPrev === null) {
      this.xPrev = Float64Array.from(x);
      this.dxPrev = new Float64Array(x.length);
      this.tPrev = t;
      return x.slice();
    }
    const dt = Math.max(t - this.tPrev, 1e-3);
    this.tPrev = t;
    const n = x.length;
    const out = new Array<number>(n);
    const xPrevNew = new Float64Array(n);
    const dxPrevNew = new Float64Array(n);
    const aD = OneEuroArray.alpha(this.dCutoff, dt);
    for (let k = 0; k < n; k++) {
      const hasX = !Number.isNaN(x[k]);
      const both = hasX && !Number.isNaN(this.xPrev[k]);
      if (!hasX) {
        out[k] = NaN;
        xPrevNew[k] = NaN;
        dxPrevNew[k] = 0;
        continue;
      }
      if (!both) {
        out[k] = x[k];
        xPrevNew[k] = x[k];
        dxPrevNew[k] = 0;
        continue;
      }
      const dx = (x[k] - this.xPrev[k]) / dt;
      const dxHat = aD * dx + (1 - aD) * this.dxPrev[k];
      const cutoff = this.minCutoff + this.beta * Math.abs(dxHat);
      const a = OneEuroArray.alpha(cutoff, dt);
      const xHat = a * x[k] + (1 - a) * this.xPrev[k];
      out[k] = xHat;
      xPrevNew[k] = xHat;
      dxPrevNew[k] = dxHat;
    }
    this.xPrev = xPrevNew;
    this.dxPrev = dxPrevNew;
    return out;
  }
}
