/*
 * Port of the RTMLib pieces used by Sports2D's 'lightweight' mode (BodyWithFeet, Halpe26):
 * - YOLOX person detector (its ONNX graph already contains NMS)
 * - RTMPose top-down pose estimator (affine crop + SimCC decode)
 * - PoseTracker with detection every N frames, bbox reuse in between, and IoU track ids
 *
 * Images are interleaved BGR uint8, row major, the same layout as OpenCV frames in Python.
 * The ONNX runtime is injected (onnxruntime-web in the browser, onnxruntime-node in tests),
 * so this file has no runtime dependency of its own.
 *
 * Reference: rtmlib/tools/{object_detection/yolox.py, pose_estimation/rtmpose.py,
 * pose_estimation/pre_processings.py, pose_estimation/post_processings.py, solution/pose_tracker.py}
 */

export interface ImageBgr {
  data: Uint8Array; // length = width * height * 3, BGR
  width: number;
  height: number;
}

export type Box = [number, number, number, number]; // x1, y1, x2, y2
export type Point = [number, number];

export interface TensorLike {
  readonly data: ArrayLike<number>;
  readonly dims: readonly number[];
}

export interface SessionLike {
  readonly inputNames: readonly string[];
  readonly outputNames: readonly string[];
  run(feeds: Record<string, unknown>): Promise<Record<string, TensorLike>>;
}

export interface RuntimeLike {
  // onnxruntime-web and onnxruntime-node both expose new Tensor(type, data, dims)
  readonly Tensor: new (type: 'float32', data: Float32Array, dims: number[]) => unknown;
}

// ---------------------------------------------------------------- constants (rtmlib defaults)
export const DETECTOR_INPUT = 416;        // yolox_tiny, lightweight mode
export const DETECTOR_PAD_VALUE = 114;
export const DETECTOR_SCORE_THR = 0.3;    // threshold applied in YOLOX.postprocess to the model's score
export const POSE_INPUT_W = 192;
export const POSE_INPUT_H = 256;
export const POSE_MEAN: [number, number, number] = [123.675, 116.28, 103.53];
export const POSE_STD: [number, number, number] = [58.395, 57.12, 57.375];
export const SIMCC_SPLIT_RATIO = 2.0;
export const BBOX_PADDING = 1.25;         // rtmlib bbox_xyxy2cs padding for the pose crop
export const POSE_TO_BBOX_EXPANSION = 1.25;
export const TRACKER_MIN_AREA = 1000;
export const TRACKER_THR = 0.3;
/** Adaptive tracking (browser-only option): bbox from the valid keypoints with ~20 % margin. */
export const ADAPTIVE_BBOX_MARGIN = 1.2;
/** Single-person mode: minimum IoU for a detector box to be the main person of the previous frame. */
export const MAIN_PERSON_MIN_IOU = 0.1;

// ---------------------------------------------------------------- image helpers
/**
 * cv2.resize with INTER_LINEAR for 8-bit images, using OpenCV's fixed-point arithmetic:
 * float32 source coordinates, weights rounded to 1/2048, and a final (sum + 2^21) >> 22.
 */
export function resizeBilinear(src: ImageBgr, dstW: number, dstH: number): Uint8Array {
  const COEF = 2048; // INTER_RESIZE_COEF_SCALE
  const scaleX = src.width / dstW; // double in OpenCV
  const scaleY = src.height / dstH;
  // per destination column/row: source index and integer weights (alpha0, alpha1)
  const axis = (dst: number, srcSize: number, scale: number) => {
    const idx0 = new Int32Array(dst), idx1 = new Int32Array(dst);
    const w0 = new Int32Array(dst), w1 = new Int32Array(dst);
    for (let d = 0; d < dst; d++) {
      let f = Math.fround((d + 0.5) * scale - 0.5); // (float)((dx + 0.5) * scale - 0.5)
      let s = Math.floor(f);
      f = Math.fround(f - s);
      if (s < 0) { f = 0; s = 0; }
      if (s >= srcSize - 1) { f = 0; s = srcSize - 1; }
      idx0[d] = s;
      idx1[d] = Math.min(s + 1, srcSize - 1);
      w0[d] = Math.round((1 - f) * COEF);
      w1[d] = Math.round(f * COEF);
    }
    return { idx0, idx1, w0, w1 };
  };
  const ax = axis(dstW, src.width, scaleX);
  const ay = axis(dstH, src.height, scaleY);
  const out = new Uint8Array(dstW * dstH * 3);
  const row = new Float64Array(dstW * 3);
  for (let dy = 0; dy < dstH; dy++) {
    const r0 = ay.idx0[dy] * src.width * 3, r1 = ay.idx1[dy] * src.width * 3;
    // horizontal pass for the two source rows
    for (let dx = 0; dx < dstW; dx++) {
      const a = ax.idx0[dx] * 3, b = ax.idx1[dx] * 3;
      for (let c = 0; c < 3; c++) {
        const h0 = src.data[r0 + a + c] * ax.w0[dx] + src.data[r0 + b + c] * ax.w1[dx];
        const h1 = src.data[r1 + a + c] * ax.w0[dx] + src.data[r1 + b + c] * ax.w1[dx];
        row[dx * 3 + c] = h0 * ay.w0[dy] + h1 * ay.w1[dy]; // scaled by 2^22 before the shift
      }
    }
    for (let i = 0; i < dstW * 3; i++) {
      const v = Math.floor((row[i] + (1 << 21)) / (1 << 22));
      out[dy * dstW * 3 + i] = Math.min(255, Math.max(0, v));
    }
  }
  return out;
}

/** cv2.warpAffine with INTER_LINEAR and BORDER_CONSTANT 0, uint8 output. M is 2x3 row-major, forward map src->dst. */
export function warpAffineBilinear(src: ImageBgr, M: number[], dstW: number, dstH: number): Uint8Array {
  // dst(x, y) = src(Minv * (x, y)); the inverse is computed here like cv2 does without WARP_INVERSE_MAP
  const [a, b, c, d, e, f] = M;
  const det = a * e - b * d;
  if (Math.abs(det) < 1e-12) return new Uint8Array(dstW * dstH * 3);
  const ia = e / det, ib = -b / det, ic = (b * f - c * e) / det;
  const id = -d / det, ie = a / det, iF = (c * d - a * f) / det;
  const out = new Uint8Array(dstW * dstH * 3);
  for (let y = 0; y < dstH; y++) {
    for (let x = 0; x < dstW; x++) {
      const sx = ia * x + ib * y + ic;
      const sy = id * x + ie * y + iF;
      const x0 = Math.floor(sx), y0 = Math.floor(sy);
      const wx = sx - x0, wy = sy - y0;
      for (let ch = 0; ch < 3; ch++) {
        const px = (xx: number, yy: number) =>
          xx >= 0 && xx < src.width && yy >= 0 && yy < src.height ? src.data[(yy * src.width + xx) * 3 + ch] : 0;
        const v = (1 - wy) * ((1 - wx) * px(x0, y0) + wx * px(x0 + 1, y0)) +
                  wy * ((1 - wx) * px(x0, y0 + 1) + wx * px(x0 + 1, y0 + 1));
        out[(y * dstW + x) * 3 + ch] = Math.min(255, Math.max(0, Math.round(v)));
      }
    }
  }
  return out;
}

// ---------------------------------------------------------------- YOLOX detector
/** rtmlib YOLOX.preprocess: letterbox into 416x416 (top-left), pad 114, CHW float32, BGR, no normalisation. */
export function letterboxYolox(img: ImageBgr, size = DETECTOR_INPUT): { chw: Float32Array; ratio: number } {
  let ratio = 1;
  let padded: Uint8Array;
  if (img.width === size && img.height === size) {
    padded = img.data.slice();
  } else {
    ratio = Math.min(size / img.height, size / img.width);
    const rw = Math.trunc(img.width * ratio);
    const rh = Math.trunc(img.height * ratio);
    const resized = resizeBilinear(img, rw, rh);
    padded = new Uint8Array(size * size * 3).fill(DETECTOR_PAD_VALUE);
    for (let y = 0; y < rh; y++) {
      padded.set(resized.subarray(y * rw * 3, (y + 1) * rw * 3), y * size * 3);
    }
  }
  const chw = new Float32Array(3 * size * size);
  for (let i = 0; i < size * size; i++) {
    chw[i] = padded[i * 3];
    chw[size * size + i] = padded[i * 3 + 1];
    chw[2 * size * size + i] = padded[i * 3 + 2];
  }
  return { chw, ratio };
}

/** rtmlib YOLOX.postprocess for ONNX graphs with NMS inside: dets (1, N, 5) = x1, y1, x2, y2, score. */
export function yoloxBoxes(dets: ArrayLike<number>, dims: readonly number[], ratio: number): Box[] {
  const n = dims[1];
  const boxes: Box[] = [];
  for (let i = 0; i < n; i++) {
    const score = dets[i * 5 + 4];
    if (score > DETECTOR_SCORE_THR) {
      boxes.push([
        dets[i * 5] / ratio, dets[i * 5 + 1] / ratio,
        dets[i * 5 + 2] / ratio, dets[i * 5 + 3] / ratio,
      ]);
    }
  }
  return boxes;
}

export interface DetectorModel {
  detect(img: ImageBgr): Promise<Box[]>;
}

export function createDetector(session: SessionLike, rt: RuntimeLike): DetectorModel {
  return {
    async detect(img: ImageBgr): Promise<Box[]> {
      const { chw, ratio } = letterboxYolox(img);
      const feeds = { [session.inputNames[0]]: new rt.Tensor('float32', chw, [1, 3, DETECTOR_INPUT, DETECTOR_INPUT]) };
      const out = await session.run(feeds);
      const dets = out[session.outputNames[0]];
      return yoloxBoxes(dets.data, dets.dims, ratio);
    },
  };
}

// ---------------------------------------------------------------- RTMPose
/** rtmlib bbox_xyxy2cs with padding: center and (w, h) scale. */
export function bboxToCenterScale(bbox: Box, padding = BBOX_PADDING): { center: Point; scale: Point } {
  const [x1, y1, x2, y2] = bbox;
  return {
    center: [(x1 + x2) * 0.5, (y1 + y2) * 0.5],
    scale: [(x2 - x1) * padding, (y2 - y1) * padding],
  };
}

/** Solve the affine matrix (2x3, row-major) mapping three src points onto three dst points. */
export function getAffineTransform(src: Point[], dst: Point[]): number[] {
  // [x y 1] * [a d]^T = [X] ... solve for the 3x3 system with Cramer's rule, one column per output
  const [[x0, y0], [x1, y1], [x2, y2]] = src;
  const det = x0 * (y1 - y2) - y0 * (x1 - x2) + (x1 * y2 - x2 * y1);
  if (det === 0) throw new Error('getAffineTransform: degenerate points');
  const solve = (v0: number, v1: number, v2: number): [number, number, number] => [
    (v0 * (y1 - y2) - y0 * (v1 - v2) + (v1 * y2 - v2 * y1)) / det,
    (x0 * (v1 - v2) - v0 * (x1 - x2) + (x1 * v2 - x2 * v1)) / det,
    (x0 * (y1 * v2 - y2 * v1) - y0 * (x1 * v2 - x2 * v1) + v0 * (x1 * y2 - x2 * y1)) / det,
  ];
  const [a, b, c] = solve(dst[0][0], dst[1][0], dst[2][0]);
  const [d, e, f] = solve(dst[0][1], dst[1][1], dst[2][1]);
  return [a, b, c, d, e, f];
}

function thirdPoint(a: Point, b: Point): Point {
  const dx = a[0] - b[0], dy = a[1] - b[1];
  return [b[0] - dy, b[1] + dx];
}

/** rtmlib get_warp_matrix with rot = 0 and no shift: crop of `scale` around `center`, to outW x outH. */
export function warpMatrix(center: Point, scale: Point, outW: number, outH: number): number[] {
  const srcDir: Point = [0, scale[0] * -0.5];
  const src0: Point = [center[0], center[1]];
  const src1: Point = [center[0] + srcDir[0], center[1] + srcDir[1]];
  const src2 = thirdPoint(src0, src1);
  const dst0: Point = [outW * 0.5, outH * 0.5];
  const dst1: Point = [outW * 0.5, outH * 0.5 - outW * 0.5];
  const dst2 = thirdPoint(dst0, dst1);
  return getAffineTransform([src0, src1, src2], [dst0, dst1, dst2]);
}

/** rtmlib top_down_affine + normalisation, CHW float32 (BGR channel order, as rtmlib does). */
export function prepareCrop(img: ImageBgr, bbox: Box): { chw: Float32Array; center: Point; scale: Point } {
  const { center, scale: rawScale } = bboxToCenterScale(bbox);
  const aspect = POSE_INPUT_W / POSE_INPUT_H;
  // reshape the bbox to the model's aspect ratio
  const scale: Point = rawScale[0] > rawScale[1] * aspect
    ? [rawScale[0], rawScale[0] / aspect]
    : [rawScale[1] * aspect, rawScale[1]];
  const plane = POSE_INPUT_W * POSE_INPUT_H;
  // zero-area (or non-finite) bbox: no crop to take, and warpMatrix would throw; return a zero tensor
  // with center and a zero scale, so decodeSimcc collapses the keypoints onto the centre
  if (!(scale[0] > 0 && scale[1] > 0) || !Number.isFinite(center[0]) || !Number.isFinite(center[1])) {
    return { chw: new Float32Array(3 * plane), center, scale: [0, 0] };
  }
  const M = warpMatrix(center, scale, POSE_INPUT_W, POSE_INPUT_H);
  const warped = warpAffineBilinear(img, M, POSE_INPUT_W, POSE_INPUT_H);
  const chw = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    for (let c = 0; c < 3; c++) {
      chw[c * plane + i] = (warped[i * 3 + c] - POSE_MEAN[c]) / POSE_STD[c];
    }
  }
  return { chw, center, scale };
}

/** rtmlib get_simcc_maximum + RTMPose.postprocess: keypoints in pixels of the original image. */
export function decodeSimcc(
  simccX: ArrayLike<number>, dimsX: readonly number[],
  simccY: ArrayLike<number>, dimsY: readonly number[],
  center: Point, scale: Point,
): { keypoints: Point[]; scores: number[] } {
  const K = dimsX[1], Wx = dimsX[2], Wy = dimsY[2];
  const keypoints: Point[] = [];
  const scores: number[] = [];
  for (let k = 0; k < K; k++) {
    let ix = 0, maxX = -Infinity;
    for (let i = 0; i < Wx; i++) {
      const v = simccX[k * Wx + i];
      if (v > maxX) { maxX = v; ix = i; }
    }
    let iy = 0, maxY = -Infinity;
    for (let i = 0; i < Wy; i++) {
      const v = simccY[k * Wy + i];
      if (v > maxY) { maxY = v; iy = i; }
    }
    const val = 0.5 * (maxX + maxY);
    let lx = ix, ly = iy;
    if (val <= 0) { lx = -1; ly = -1; }
    // keypoints = locs / split_ratio; / model_input_size * scale; + center - scale / 2
    const x = (lx / SIMCC_SPLIT_RATIO) / POSE_INPUT_W * scale[0] + center[0] - scale[0] / 2;
    const y = (ly / SIMCC_SPLIT_RATIO) / POSE_INPUT_H * scale[1] + center[1] - scale[1] / 2;
    keypoints.push([x, y]);
    scores.push(val);
  }
  return { keypoints, scores };
}

export interface PoseModel {
  estimate(img: ImageBgr, bboxes: Box[]): Promise<{ keypoints: Point[][]; scores: number[][] }>;
}

export function createPoseModel(session: SessionLike, rt: RuntimeLike): PoseModel {
  return {
    async estimate(img: ImageBgr, bboxes: Box[]) {
      // rtmlib: no box -> whole image
      const boxes: Box[] = bboxes.length === 0 ? [[0, 0, img.width, img.height]] : bboxes;
      const keypoints: Point[][] = [];
      const scores: number[][] = [];
      for (const bbox of boxes) {
        const { chw, center, scale } = prepareCrop(img, bbox);
        const feeds = { [session.inputNames[0]]: new rt.Tensor('float32', chw, [1, 3, POSE_INPUT_H, POSE_INPUT_W]) };
        const out = await session.run(feeds);
        const sx = out[session.outputNames[0]], sy = out[session.outputNames[1]];
        const decoded = decodeSimcc(sx.data, sx.dims, sy.data, sy.dims, center, scale);
        keypoints.push(decoded.keypoints);
        scores.push(decoded.scores);
      }
      return { keypoints, scores };
    },
  };
}

// ---------------------------------------------------------------- PoseTracker (tracking=False, as Pose2Sim uses)
/** rtmlib pose_to_bbox: bbox of the keypoints, expanded by 1.25 around their centre. */
export function poseToBbox(keypoints: Point[], expansion = POSE_TO_BBOX_EXPANSION): Box {
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const [x, y] of keypoints) {
    minX = Math.min(minX, x); minY = Math.min(minY, y);
    maxX = Math.max(maxX, x); maxY = Math.max(maxY, y);
  }
  const cx = (minX + maxX) / 2, cy = (minY + maxY) / 2;
  return [
    cx - (cx - minX) * expansion, cy - (cy - minY) * expansion,
    cx + (maxX - cx) * expansion, cy + (maxY - cy) * expansion,
  ];
}

/** rtmlib compute_iou. */
export function computeIou(a: Box, b: Box): number {
  const x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1]);
  const x2 = Math.min(a[2], b[2]), y2 = Math.min(a[3], b[3]);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const areaA = (a[2] - a[0]) * (a[3] - a[1]);
  const areaB = (b[2] - b[0]) * (b[3] - b[1]);
  let union = areaA + areaB - inter;
  if (union === 0) union = 1e-5;
  return inter / union;
}

/**
 * Tracking behaviour beyond rtmlib, for weak PCs. RTMLIB_TRACKING is what rtmlib does (the parity tests
 * depend on it): every option below is off in it.
 */
export interface TrackingOptions {
  /** Keep only the main subject: one detector box is chosen before pose estimation. */
  singlePerson: boolean;
  /**
   * Between detector runs, the next bbox comes from the valid keypoints (score >= minKeypointScore) with
   * `margin`. When no person is confident any more, the detector runs on the next frame (fallback).
   */
  adaptive: boolean;
  /** Bbox expansion around the keypoints (rtmlib pose_to_bbox: 1.25). */
  margin: number;
  minKeypointScore: number;   // config pose.keypoint_likelihood_threshold
  minKeypointFraction: number; // config pose.keypoint_number_threshold
  minMeanScore: number;       // config pose.average_likelihood_threshold
}

export const RTMLIB_TRACKING: TrackingOptions = {
  singlePerson: false,
  adaptive: false,
  margin: POSE_TO_BBOX_EXPANSION,
  minKeypointScore: 0.3,
  minKeypointFraction: 0.3,
  minMeanScore: 0.5,
};

export class PoseTracker {
  frameCnt = 0;
  nextId = 0;
  bboxesLastFrame: Box[] = [];
  trackIdsLastFrame: number[] = [];
  options: TrackingOptions = RTMLIB_TRACKING;
  private needDetection = false;

  constructor(
    private readonly detector: DetectorModel,
    private readonly pose: PoseModel,
    public detFrequency: number,
    public readonly tracking = false,
    private readonly trackingThr = TRACKER_THR,
  ) {}

  reset(): void {
    this.frameCnt = 0;
    this.nextId = 0;
    this.bboxesLastFrame = [];
    this.trackIdsLastFrame = [];
    this.needDetection = false;
  }

  private trackByIou(bbox: Box, bboxesLast: Box[], idsLast: number[]): number {
    const area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]);
    let maxIou = -1, maxIndex = -1;
    bboxesLast.forEach((each, index) => {
      const iou = computeIou(bbox, each);
      if (iou > maxIou) { maxIou = iou; maxIndex = index; }
    });
    if (maxIou > this.trackingThr) {
      // matched: consume the previous box and id, as rtmlib pops them
      const trackId = idsLast.splice(maxIndex, 1)[0];
      bboxesLast.splice(maxIndex, 1);
      return trackId;
    }
    if (area >= TRACKER_MIN_AREA) {
      return this.nextId++;
    }
    return -1;
  }

  /** Bbox for the next frame from one person's keypoints; null when adaptive mode has too few valid ones. */
  private bboxOf(kpts: Point[], scores: number[]): Box | null {
    const o = this.options;
    if (!o.adaptive) return poseToBbox(kpts, o.margin);
    const valid = kpts.filter((p, k) => scores[k] >= o.minKeypointScore && Number.isFinite(p[0]) && Number.isFinite(p[1]));
    if (valid.length < 3) return null;
    const box = poseToBbox(valid, o.margin);
    return box[2] - box[0] >= 2 && box[3] - box[1] >= 2 ? box : null;
  }

  /** Same test as thresholdPerson (poseMath.ts): enough keypoints above the threshold, and a good mean. */
  private isConfident(scores: number[]): boolean {
    const o = this.options;
    const good = scores.filter((s) => s >= o.minKeypointScore);
    const mean = good.length > 0 ? good.reduce((a, b) => a + b, 0) / good.length : 0;
    return good.length >= scores.length * o.minKeypointFraction && mean >= o.minMeanScore;
  }

  /**
   * Single-person mode: the detector box that overlaps the main person of the last frame (same identity,
   * so background people do not take over); without one, the largest box, weighted towards the centre.
   */
  private selectMainBox(boxes: Box[], width: number, height: number, fromDetector: boolean): Box[] {
    if (boxes.length <= 1) return boxes;
    // identity only exists for a fresh detection: cached boxes are the previous frame's own list
    const previous = fromDetector ? this.bboxesLastFrame[0] : undefined;
    if (previous) {
      let best = -1, bestIou = MAIN_PERSON_MIN_IOU;
      boxes.forEach((b, i) => {
        const iou = computeIou(b, previous);
        if (iou > bestIou) { bestIou = iou; best = i; }
      });
      if (best >= 0) return [boxes[best]];
    }
    const halfDiagonal = Math.hypot(width / 2, height / 2);
    let best = 0, bestScore = -Infinity;
    boxes.forEach((b, i) => {
      const area = (b[2] - b[0]) * (b[3] - b[1]);
      const offCentre = Math.hypot((b[0] + b[2]) / 2 - width / 2, (b[1] + b[3]) / 2 - height / 2) / halfDiagonal;
      const score = area / (1 + offCentre);
      if (score > bestScore) { bestScore = score; best = i; }
    });
    return [boxes[best]];
  }

  /** Changes take effect from the next frame; use reset() too when the stream or resolution changes. */
  setOptions(partial: Partial<TrackingOptions>): void {
    this.options = { ...this.options, ...partial };
  }

  async call(img: ImageBgr): Promise<{ keypoints: Point[][]; scores: number[][] }> {
    const o = this.options;
    let bboxes: Box[];
    let fromDetector = false;
    if (this.needDetection || this.frameCnt % this.detFrequency === 0) {
      bboxes = await this.detector.detect(img);
      this.needDetection = false;
      fromDetector = true;
    } else {
      bboxes = this.bboxesLastFrame;
    }
    // applied on every frame, also to cached boxes, so turning singlePerson on between detections takes effect at once
    if (o.singlePerson) bboxes = this.selectMainBox(bboxes, img.width, img.height, fromDetector);
    if (bboxes.length === 0 && (o.adaptive || o.singlePerson)) {
      // nothing to crop: skip the pose model (rtmlib would crop the whole image) and look again next frame
      this.bboxesLastFrame = [];
      this.needDetection = true;
      this.frameCnt += 1;
      return { keypoints: [], scores: [] };
    }
    let { keypoints, scores } = await this.pose.estimate(img, bboxes);
    if (o.adaptive) this.needDetection = !keypoints.some((_, p) => this.isConfident(scores[p]));

    if (!this.tracking && this.detFrequency !== 1) {
      this.bboxesLastFrame = [];
      keypoints.forEach((kpts, p) => {
        const bbox = this.bboxOf(kpts, scores[p]);
        if (bbox) this.bboxesLastFrame.push(bbox);
      });
    } else {
      if (this.trackIdsLastFrame.length === 0) {
        this.nextId = this.bboxesLastFrame.length;
        this.trackIdsLastFrame = Array.from({ length: this.nextId }, (_, i) => i);
      }
      const bboxesLast = this.bboxesLastFrame.slice();
      const idsLast = this.trackIdsLastFrame.slice();
      const bboxesCurrent: Box[] = [];
      const idsCurrent: number[] = [];
      for (let p = 0; p < keypoints.length; p++) {
        const bbox = this.bboxOf(keypoints[p], scores[p]) ?? poseToBbox(keypoints[p], o.margin);
        const trackId = this.trackByIou(bbox, bboxesLast, idsLast);
        if (trackId > -1) {
          idsCurrent.push(trackId);
          bboxesCurrent.push(bbox);
        }
      }
      this.trackIdsLastFrame = idsCurrent;
      // rtmlib reorders keypoints and scores by track id (index into the current detections)
      if (idsCurrent.every((i) => i < keypoints.length)) {
        keypoints = idsCurrent.map((i) => keypoints[i]);
        scores = idsCurrent.map((i) => scores[i]);
      } else {
        // rtmlib returns the unordered arrays here, without updating bboxes or frame_cnt
        return { keypoints, scores };
      }
      this.bboxesLastFrame = bboxesCurrent;
    }
    if (o.adaptive && this.bboxesLastFrame.length === 0) this.needDetection = true;
    this.frameCnt += 1;
    return { keypoints, scores };
  }
}
