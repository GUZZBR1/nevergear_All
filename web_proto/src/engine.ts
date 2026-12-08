/*
 * Per-frame pipeline in the browser, same steps and output contract as Sports2D/realtime.py
 * (process_frame): detection and pose (rtmlib port), non-maximum suppression, tracking,
 * likelihood thresholds, One Euro smoothing, missing shoulder/neck/hip, angles.
 */

import {
  ADAPTIVE_BBOX_MARGIN, ImageBgr, Box, POSE_TO_BBOX_EXPANSION, Point, PoseTracker, RuntimeLike, SessionLike,
  createDetector, createPoseModel,
} from './rtmlib';
import {
  AngleDict, OneEuroArray, PersonArrays, SortOptions, addShoulderNeckHipCoords, computeAnglesForPerson,
  sortPeopleSports2d, thresholdPerson,
} from './poseMath';

export const CONTRACT_VERSION = 1;
export const SHOULDER_NECK_HIP = ['RShoulder', 'LShoulder', 'Hip', 'Neck'];

// Left/right swap fix, same constants and rules as Sports2D/realtime.py (LR_*).
export const LR_SWAP_RATIO = 0.5;
// Off by default: not proven to improve accuracy (see the PR description). Enable only for experiments.
export const LR_FIX_ENABLED = false;
export const LR_MIN_COMPARED = 4;
export const LR_MIN_JUMP = 0.3;
/** Body parts decided on their own: only the arms (see realtime.py LR_GROUPS). */
export const LR_GROUPS: string[][] = [['Shoulder', 'Elbow', 'Wrist']];

/** Left/right pairs of tracker indices per group (realtime.py _lr_pairs); empty groups are dropped. */
export function leftRightPairs(names: string[], ids: number[], groups: string[][]): Array<Array<[number, number]>> {
  const out: Array<Array<[number, number]>> = [];
  for (const parts of groups) {
    const group: Array<[number, number]> = [];
    for (const name of names) {
      const right = 'R' + name.slice(1);
      if (name.startsWith('L') && names.includes(right) && parts.some((p) => name.endsWith(p))) {
        group.push([ids[names.indexOf(name)], ids[names.indexOf(right)]]);
      }
    }
    if (group.length > 0) out.push(group);
  }
  return out;
}

/**
 * Per group, swap left and right keypoints when the swap brings them closer to the previous frame of the slot
 * (realtime.py _fix_left_right). The distance uses the group's keypoints above the likelihood threshold.
 */
export function fixLeftRight(
  kpts: Point[], scores: number[], prev: Point[] | null, groups: Array<Array<[number, number]>>, threshold: number,
): { keypoints: Point[]; scores: number[] } {
  if (prev === null) return { keypoints: kpts, scores };
  let k = kpts, s = scores;
  let yMin = Infinity, yMax = -Infinity;
  for (const [, y] of prev) if (!Number.isNaN(y)) { yMin = Math.min(yMin, y); yMax = Math.max(yMax, y); }
  const height = yMin === Infinity ? 0 : yMax - yMin;
  for (const pairs of groups) {
    const members = pairs.flat();
    const perm = k.map((_, i) => i);
    for (const [a, b] of pairs) { perm[a] = b; perm[b] = a; }
    const meanDistance = (cand: Point[], cs: number[]): { mean: number; n: number } => {
      let sum = 0, n = 0;
      for (const i of members) {
        const d = Math.hypot(cand[i][0] - prev[i][0], cand[i][1] - prev[i][1]);
        if (cs[i] >= threshold && !Number.isNaN(d)) { sum += d; n += 1; }
      }
      return { mean: n > 0 ? sum / n : NaN, n };
    };
    const keep = meanDistance(k, s);
    const swap = meanDistance(perm.map((i) => k[i]), perm.map((i) => s[i]));
    if (Math.min(keep.n, swap.n) >= LR_MIN_COMPARED && keep.mean > LR_MIN_JUMP * height
        && swap.mean < LR_SWAP_RATIO * keep.mean) {
      k = perm.map((i) => k[i]);
      s = perm.map((i) => s[i]);
    }
  }
  return { keypoints: k, scores: s };
}

/** Content of browser/data/config.json, written by web_proto/export_fixtures.py */
export interface BrowserConfig {
  skeleton: {
    keypoint_names: string[];
    edges: number[][];
    named_ids: number[];
    named_names: string[];
    shoulder_neck_hip: string[];
    has_toe_heel: boolean;
    L_R_direction_idx: number[] | null;
  };
  angle_dict: AngleDict;
  angle_names: string[];
  pose: {
    pose_model: string;
    mode: string;
    det_frequency: number;
    keypoint_likelihood_threshold: number;
    average_likelihood_threshold: number;
    keypoint_number_threshold: number;
    match_by: 'keypoints' | 'bbox';
    min_iou: number;
    max_distance: number;
    max_unseen_time: number;
    predict_displacement: boolean;
  };
  visible_side: string | string[];
  models: {
    detector: { file: string; input_size: number[]; score_thr: number };
    pose: { file: string; input_size: number[] };
  };
  realtime: {
    fps: number;
    smoothing: { enabled: boolean; min_cutoff: number; beta: number; d_cutoff: number };
  };
}

/**
 * Per-person contract read by the app (drawing, poseMath angles, rules). A pose provider only has to
 * return this shape, so a lighter backend can replace the rtmlib port without touching the rest.
 */
export interface PersonPose {
  keypoints: Array<[number, number] | null>;
  scores: Array<number | null>;
  angles: Record<string, number | null>;
  visible_side: string;
}

export interface PersonOut extends PersonPose {
  id: number;
}

export interface FrameOut {
  contract: number;
  frame_shape: [number, number];
  processing_ms: number;
  persons: PersonOut[];
}

export interface MetaOut {
  contract: number;
  keypoint_names: string[];
  edges: number[][];
  angle_names: string[];
}

/** Per-stream state (tracking memory and smoothing filters), as FrameSession in realtime.py. */
export class FrameSession {
  prev: Point[][] | null = null;
  framesSinceLastSeen: number[] | null = null;
  smoothers = new Map<number, OneEuroArray>();
  /** slot -> keypoints of the previous frame after the left/right fix (realtime.py FrameSession.lr_prev). */
  lrPrev = new Map<number, Point[]>();
}

export interface Runtimes {
  rt: RuntimeLike;
  detectorSession: SessionLike;
  poseSession: SessionLike;
}

/** Options the app can change while running. Defaults are the config values and rtmlib's behaviour. */
export interface EngineOptions {
  /** Detector runs every N frames (pose runs on every frame). */
  detFrequency: number;
  /** Process only the main person: one detector box, one pose crop. */
  singlePerson: boolean;
  /** Bbox between detector runs from the valid keypoints with a ~20 % margin; detector fallback on low confidence. */
  adaptive: boolean;
  /** Side per person index, as the `visible_side` config: ['auto'], ['right'], ... */
  visibleSide: string[];
  /**
   * Explicit side from the UI, applied to every person whatever their track slot. null keeps the
   * per-index `visibleSide`. Chosen per slot, a returning person (new slot) would silently fall back to 'auto'.
   */
  fixedSide: string | null;
}

export function defaultEngineOptions(cfg: BrowserConfig): EngineOptions {
  return {
    detFrequency: cfg.pose.det_frequency,
    singlePerson: false,
    adaptive: false,
    visibleSide: Array.isArray(cfg.visible_side) ? cfg.visible_side.slice() : [cfg.visible_side],
    fixedSide: null,
  };
}

export class PoseEngine {
  readonly tracker: PoseTracker;
  readonly namedIds: number[];
  readonly namedNames: string[];
  readonly keypointNames: string[];
  readonly edges: number[][];
  readonly lrIdx: [number, number, number, number] | null;
  readonly lrGroups: Array<Array<[number, number]>>;
  private opts: EngineOptions;

  constructor(readonly cfg: BrowserConfig, runtimes: Runtimes, options: Partial<EngineOptions> = {}) {
    if (cfg.pose.predict_displacement) {
      throw new Error('predict_displacement is not ported to the browser yet');
    }
    if (cfg.pose.match_by !== 'keypoints' && cfg.pose.match_by !== 'bbox') {
      throw new Error(`match_by ${cfg.pose.match_by} is not ported to the browser yet`);
    }
    this.opts = { ...defaultEngineOptions(cfg), ...options };
    this.tracker = new PoseTracker(
      createDetector(runtimes.detectorSession, runtimes.rt),
      createPoseModel(runtimes.poseSession, runtimes.rt),
      this.opts.detFrequency,
      false,
    );
    this.applyTracking();
    this.namedIds = cfg.skeleton.named_ids;
    this.namedNames = cfg.skeleton.named_names;
    this.keypointNames = cfg.skeleton.keypoint_names;
    this.edges = cfg.skeleton.edges;
    const lr = cfg.skeleton.L_R_direction_idx;
    this.lrIdx = cfg.skeleton.has_toe_heel && lr ? [lr[0], lr[1], lr[2], lr[3]] : null;
    this.lrGroups = leftRightPairs(cfg.skeleton.named_names, cfg.skeleton.named_ids, LR_GROUPS);
  }

  /** Partial update, effective from the next frame. */
  configure(options: Partial<EngineOptions>): void {
    this.opts = { ...this.opts, ...options };
    if (options.visibleSide) this.cfg.visible_side = options.visibleSide.slice();
    this.applyTracking();
  }

  private applyTracking(): void {
    const pose = this.cfg.pose;
    this.tracker.detFrequency = Math.max(1, Math.trunc(this.opts.detFrequency));
    this.tracker.options = {
      singlePerson: this.opts.singlePerson,
      adaptive: this.opts.adaptive,
      margin: this.opts.adaptive ? ADAPTIVE_BBOX_MARGIN : POSE_TO_BBOX_EXPANSION,
      minKeypointScore: pose.keypoint_likelihood_threshold,
      minKeypointFraction: pose.keypoint_number_threshold,
      minMeanScore: pose.average_likelihood_threshold,
    };
  }

  meta(): MetaOut {
    return {
      contract: CONTRACT_VERSION,
      keypoint_names: this.keypointNames,
      edges: this.edges,
      angle_names: this.cfg.angle_names,
    };
  }

  /** Tracker output after rtmlib pose estimation, then rtmlib-style NMS over persons. */
  async detect(img: ImageBgr): Promise<{ keypoints: Point[][]; scores: number[][] }> {
    const raw = await this.tracker.call(img);
    const meanScore = raw.scores.map((s) => s.reduce((a, b) => a + b, 0) / s.length);
    const mask = meanScore.map((m) => m > 0.2);
    const likelyKpts = raw.keypoints.map((k, p) => (mask[p] ? k : k.map(() => [NaN, NaN] as Point)));
    const likelyScores = raw.scores.map((s, p) => (mask[p] ? s : s.map(() => NaN)));
    const bboxes = bboxXyxyCompute(img.width, img.height, likelyKpts);
    const meanLikely = likelyScores.map((s) => nanMean(s));
    const valid: number[] = [];
    meanLikely.forEach((m, i) => { if (!Number.isNaN(m)) valid.push(i); });
    let keep: number[] = [];
    if (valid.length > 0) {
      const keepValid = nms(valid.map((i) => bboxes[i]), valid.map((i) => meanLikely[i]), 0.45);
      keep = keepValid.map((k) => valid[k]);
    }
    return {
      keypoints: keep.map((i) => likelyKpts[i]),
      scores: keep.map((i) => likelyScores[i]),
    };
  }

  /**
   * Sports2D tracking: associate the persons with the previous frame (realtime.py _track).
   * Empty frames go through the same sorter, so every remembered track is aged; a track unseen for more
   * than max_unseen_time is never matched again and its smoothing state is dropped.
   */
  track(keypoints: Point[][], scores: number[][], session: FrameSession): { keypoints: Point[][]; scores: number[][] } {
    const pose = this.cfg.pose;
    const maxUnseenFrames = Math.trunc(pose.max_unseen_time * this.cfg.realtime.fps);
    const opts: SortOptions = {
      matchBy: pose.match_by,
      maxDist: pose.match_by === 'bbox' ? 1 - pose.min_iou : pose.max_distance,
      maxUnseenFrames,
      framesSinceLastSeen: session.framesSinceLastSeen,
    };
    if (session.prev === null) session.prev = keypoints;
    const ret = sortPeopleSports2d(session.prev, keypoints, scores, opts);
    session.prev = ret.tracked;
    session.framesSinceLastSeen = ret.framesSinceLastSeen;
    ret.framesSinceLastSeen.forEach((unseen, slot) => {
      if (unseen >= maxUnseenFrames) {
        session.smoothers.delete(slot);
        session.lrPrev.delete(slot);
      }
    });
    if (keypoints.length === 0) return { keypoints: [], scores: [] };
    return { keypoints: ret.sorted, scores: ret.scores };
  }

  async processFrame(img: ImageBgr, session: FrameSession, timestamp: number): Promise<FrameOut> {
    const t0 = performance.now();
    const pose = this.cfg.pose;
    const smoothing = this.cfg.realtime.smoothing;
    const sides = Array.isArray(this.cfg.visible_side) ? this.cfg.visible_side : [this.cfg.visible_side];
    const angleNames = this.cfg.angle_names;

    const detected = await this.detect(img);
    const tracked = this.track(detected.keypoints, detected.scores, session);

    const persons: PersonOut[] = [];
    tracked.keypoints.forEach((rawKpts, p) => {
      const fixed = LR_FIX_ENABLED
        ? fixLeftRight(rawKpts, tracked.scores[p], session.lrPrev.get(p) ?? null, this.lrGroups,
          pose.keypoint_likelihood_threshold)
        : { keypoints: rawKpts, scores: tracked.scores[p] };
      if (LR_FIX_ENABLED) session.lrPrev.set(p, fixed.keypoints);
      let person: PersonArrays = thresholdPerson(fixed.keypoints, fixed.scores, pose);

      if (smoothing.enabled) {
        let filter = session.smoothers.get(p);
        if (!filter) {
          filter = new OneEuroArray(smoothing.min_cutoff, smoothing.beta, smoothing.d_cutoff);
          session.smoothers.set(p, filter);
        }
        const flat = filter.apply([...person.X, ...person.Y], timestamp);
        const n = person.X.length;
        person = { X: flat.slice(0, n), Y: flat.slice(n), S: person.S };
      }

      // shoulder, neck and hip when the model does not provide them, as in process_fun
      const names = this.namedNames.slice();
      const ids = this.namedIds.slice();
      for (const kpt of SHOULDER_NECK_HIP) {
        if (!names.includes(kpt)) {
          person = addShoulderNeckHipCoords(kpt, person, ids, names);
          names.push(kpt);
          ids.push(person.X.length - 1);
        }
      }

      const side = this.opts.fixedSide ?? (sides.length > p ? sides[p] : 'auto');
      const res = computeAnglesForPerson(
        person.X, person.Y, side, this.cfg.skeleton.has_toe_heel, ids, names,
        angleNames, this.cfg.angle_dict, this.lrIdx,
      );

      // output keeps the named keypoints in keypoint_names order
      const idx = ids;
      const angles: Record<string, number | null> = {};
      angleNames.forEach((name, a) => { angles[name] = num(res.angles[a], 1); });
      persons.push({
        id: p,
        keypoints: idx.map((i) => (Number.isNaN(person.X[i]) || Number.isNaN(person.Y[i])
          ? null : [round(person.X[i], 1), round(person.Y[i], 1)])),
        scores: idx.map((i) => num(person.S[i], 3)),
        angles,
        visible_side: res.visibleSideFrame,
      });
    });

    return {
      contract: CONTRACT_VERSION,
      frame_shape: [img.height, img.width],
      processing_ms: Math.round((performance.now() - t0) * 10) / 10,
      persons,
    };
  }
}

// ---------------------------------------------------------------- helpers (realtime.py / rtmlib / numpy)
function round(v: number, nd: number): number {
  const f = Math.pow(10, nd);
  return Math.round(v * f) / f;
}

function num(v: number | undefined, nd: number): number | null {
  if (v === undefined || Number.isNaN(v)) return null;
  return round(v, nd);
}

function nanMean(values: number[]): number {
  const good = values.filter((v) => !Number.isNaN(v));
  return good.length > 0 ? good.reduce((a, b) => a + b, 0) / good.length : NaN;
}

/** Sports2D bbox_xyxy_compute with padding 0: per-person bbox of the keypoints, clipped to the frame. */
export function bboxXyxyCompute(width: number, height: number, keypoints: Point[][]): Box[] {
  return keypoints.map((kpts) => {
    let x1 = Infinity, y1 = Infinity, x2 = -Infinity, y2 = -Infinity;
    for (const [x, y] of kpts) {
      if (!Number.isNaN(x)) { x1 = Math.min(x1, x); x2 = Math.max(x2, x); }
      if (!Number.isNaN(y)) { y1 = Math.min(y1, y); y2 = Math.max(y2, y); }
    }
    if (x1 === Infinity || y1 === Infinity) return [NaN, NaN, NaN, NaN];
    return [
      Math.min(Math.max(x1, 0), width), Math.min(Math.max(y1, 0), height),
      Math.min(Math.max(x2, 0), width), Math.min(Math.max(y2, 0), height),
    ];
  });
}

/** rtmlib nms: greedy, IoU with the +1 pixel convention, threshold on IoU <= nmsThr to keep. */
export function nms(boxes: Box[], scores: number[], nmsThr: number): number[] {
  const n = boxes.length;
  const areas = boxes.map((b) => (b[2] - b[0] + 1) * (b[3] - b[1] + 1));
  let order = Array.from({ length: n }, (_, i) => i).sort((a, b) => scores[b] - scores[a]);
  const keep: number[] = [];
  while (order.length > 0) {
    const i = order[0];
    keep.push(i);
    const rest = order.slice(1);
    order = rest.filter((j) => {
      const xx1 = Math.max(boxes[i][0], boxes[j][0]);
      const yy1 = Math.max(boxes[i][1], boxes[j][1]);
      const xx2 = Math.min(boxes[i][2], boxes[j][2]);
      const yy2 = Math.min(boxes[i][3], boxes[j][3]);
      const w = Math.max(0, xx2 - xx1 + 1);
      const h = Math.max(0, yy2 - yy1 + 1);
      const inter = w * h;
      const ovr = inter / (areas[i] + areas[j] - inter);
      return ovr <= nmsThr;
    });
  }
  return keep;
}
