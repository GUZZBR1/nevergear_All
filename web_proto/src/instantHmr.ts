/*
 * InstantHMR (fit1) + MHR-70 browser runtime (tinygrad philosophy: pure TS, zero deps).
 *
 * Replaces the 2-stage RTMPose 2D + MotionAGFormer-XS 2D->3D lifter with a single
 * InstantHMR ONNX graph (uint8 RGB 288x288 + built-in Levenberg-Marquardt kinematic fit)
 * plus mhr-body.onnx (12 MB) for exact 70-joint metric 3D coordinates (body + hands + feet).
 *
 * Adapted from GOH23/rtmlib-ts (MIT) and Naturalpad-studio/InstantHMR.
 */

import type { ImageBgr } from './rtmlib';
import type { Point2D, Point3D } from './lift3d';

export const HMR_INPUT_SIZE = 288;
const CROP_EXPAND = 1.2;

export interface HmrCropBox {
  x0: number;
  y0: number;
  size: number;
}

/** Square 1.2x crop around [x1, y1, x2, y2] detector bbox. */
export function hmrCropBox(bbox: [number, number, number, number]): HmrCropBox {
  const w = Math.max(1, bbox[2] - bbox[0]);
  const h = Math.max(1, bbox[3] - bbox[1]);
  const cx = bbox[0] + w * 0.5;
  const cy = bbox[1] + h * 0.5;
  const size = Math.max(w, h) * CROP_EXPAND;
  return { x0: cx - size * 0.5, y0: cy - size * 0.5, size };
}

/** CLIFF conditioning [2*(cx/W)-1, 2*(cy/H)-1, max(w,h)/max(W,H)]. */
export function hmrCliffCond(bbox: [number, number, number, number], imgW: number, imgH: number): Float32Array {
  const w = Math.max(1, bbox[2] - bbox[0]);
  const h = Math.max(1, bbox[3] - bbox[1]);
  const cx = bbox[0] + w * 0.5;
  const cy = bbox[1] + h * 0.5;
  return new Float32Array([
    (2 * cx) / Math.max(imgW, 1) - 1,
    (2 * cy) / Math.max(imgH, 1) - 1,
    Math.max(w, h) / Math.max(imgW, imgH, 1),
  ]);
}

/** Crop & bilinear-resize BGR image into uint8 RGB [1, 288, 288, 3] for InstantHMR *-fit1.onnx. */
export function cropBgrToRgb288(img: ImageBgr, crop: HmrCropBox, out: Uint8Array): void {
  const W = img.width;
  const H = img.height;
  const src = img.data;
  const step = crop.size / HMR_INPUT_SIZE;
  let dst = 0;
  for (let y = 0; y < HMR_INPUT_SIZE; y++) {
    const sy = Math.round(crop.y0 + (y + 0.5) * step);
    const inY = sy >= 0 && sy < H;
    const rowOff = sy * W * 3;
    for (let x = 0; x < HMR_INPUT_SIZE; x++) {
      const sx = Math.round(crop.x0 + (x + 0.5) * step);
      if (inY && sx >= 0 && sx < W) {
        const off = rowOff + sx * 3;
        out[dst++] = src[off + 2]; // R
        out[dst++] = src[off + 1]; // G
        out[dst++] = src[off];     // B
      } else {
        out[dst++] = 0;
        out[dst++] = 0;
        out[dst++] = 0;
      }
    }
  }
}

/**
 * MHR-70 -> Sports2D 22-keypoint index mapping:
 *   Sports2D: 0:Hip(mid 9,10), 1:RHip(10), 2:RKnee(12), 3:RAnkle(14), 4:RBigToe(18), 5:RSmallToe(19), 6:RHeel(20),
 *             7:LHip(9), 8:LKnee(11), 9:LAnkle(13), 10:LBigToe(15), 11:LSmallToe(16), 12:LHeel(17),
 *             13:Neck(69), 14:Head(mid 3,4), 15:Nose(0),
 *             16:RShoulder(6), 17:RElbow(8), 18:RWrist(41), 19:LShoulder(5), 20:LElbow(7), 21:LWrist(62)
 */
const S2D_FROM_MHR70: ReadonlyArray<number> = [
  -1, 10, 12, 14, 18, 19, 20,
   9, 11, 13, 15, 16, 17,
  69, -2,  0,
   6,  8, 41,  5,  7, 62,
];

/** Map MHR-70 normalized 2D keypoints [-1, 1] -> 22 Sports2D 2D pixel coordinates. */
export function mhr70ToSports2D2D(joints2dNorm: Float32Array, crop: HmrCropBox): Point2D[] {
  const px = (idx: number): [number, number] => [
    crop.x0 + (joints2dNorm[idx * 2] + 1) * 0.5 * crop.size,
    crop.y0 + (joints2dNorm[idx * 2 + 1] + 1) * 0.5 * crop.size,
  ];
  const out: Point2D[] = new Array(22).fill(null);
  for (let i = 0; i < 22; i++) {
    const m = S2D_FROM_MHR70[i];
    if (m === -1) {
      const l = px(9), r = px(10);
      out[i] = [(l[0] + r[0]) * 0.5, (l[1] + r[1]) * 0.5];
    } else if (m === -2) {
      const l = px(3), r = px(4);
      out[i] = [(l[0] + r[0]) * 0.5, (l[1] + r[1]) * 0.5];
    } else {
      out[i] = px(m);
    }
  }
  return out;
}

/**
 * Map MHR-70 metric 3D joints (meters, camera Y-down) -> 22 Sports2D 3D keypoints
 * (right-handed Y-up, root-centered at Hip, det = +1 via 180-deg X rotation [x, -y, -z]).
 */
export function mhr70ToSports2D3D(joints3d: Float32Array): Point3D[] {
  const pt = (idx: number): [number, number, number] => [
    joints3d[idx * 3],
    -joints3d[idx * 3 + 1],
    -joints3d[idx * 3 + 2],
  ];
  const lHip = pt(9), rHip = pt(10);
  const hip: [number, number, number] = [
    (lHip[0] + rHip[0]) * 0.5,
    (lHip[1] + rHip[1]) * 0.5,
    (lHip[2] + rHip[2]) * 0.5,
  ];
  const rel = (p: [number, number, number]): [number, number, number] => [
    p[0] - hip[0], p[1] - hip[1], p[2] - hip[2],
  ];

  const out: Point3D[] = new Array(22).fill(null);
  for (let i = 0; i < 22; i++) {
    const m = S2D_FROM_MHR70[i];
    if (m === -1) {
      out[i] = [0, 0, 0];
    } else if (m === -2) {
      const l = pt(3), r = pt(4);
      out[i] = rel([(l[0] + r[0]) * 0.5, (l[1] + r[1]) * 0.5, (l[2] + r[2]) * 0.5]);
    } else {
      out[i] = rel(pt(m));
    }
  }
  return out;
}
