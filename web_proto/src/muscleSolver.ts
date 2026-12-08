/*
 * Pure-TypeScript real-time musculoskeletal static optimization solver (tinygrad philosophy).
 *
 * Given:
 *   - Effective capacity matrix A = moment * (MuJoCo force at activation 1 - activation 0)
 *   - Active torque target tau = inverse-dynamics torque - passive torque at activation 0
 *
 * Solves bounded static optimization:
 *   min_{0 <= a <= 1}  0.5 * || A * a - tau ||_2^2 + 0.5 * reg * || a ||_2^2
 *
 * Uses Projected Gradient Descent (PGD) with warm-start from the previous frame and
 * pre-allocated Float32Array scratch buffers (zero GC allocations per frame).
 */

import type { Kinematics3DResult } from './kinematics3d';

export interface JointDofMeta {
  qposadr: number;
  dofadr: number;
}

export interface MyoFullBodyMeta {
  model: string;
  nq: number;
  nv: number;
  nu: number;
  na?: number;
  total_mass_kg?: number;
  actuators: string[];
  f_max: number[];
  joints: Record<string, Record<string, JointDofMeta>>;
  /** Optional body name -> MuJoCo body id for estimated inter-segmental reaction forces (cfrc_int). */
  load_bodies?: Record<string, number>;
  foot_bodies?: { right: number; left: number };
}

const DEG2RAD = Math.PI / 180;

/**
 * Causal finite-difference state tracker converting Kinematics3DResult -> (qpos, qvel, qacc).
 * Zero allocations after construction.
 */
export class KinematicStateTracker {
  readonly qpos: Float64Array;
  readonly qvel: Float64Array;
  readonly qacc: Float64Array;
  private readonly prevQpos: Float64Array;
  private readonly prevQvel: Float64Array;
  private initialized = false;

  constructor(private readonly meta: MyoFullBodyMeta, qpos0?: Float64Array) {
    this.qpos = new Float64Array(meta.nq);
    this.qvel = new Float64Array(meta.nv);
    this.qacc = new Float64Array(meta.nv);
    this.prevQpos = new Float64Array(meta.nq);
    this.prevQvel = new Float64Array(meta.nv);
    if (qpos0 && qpos0.length === meta.nq) this.qpos.set(qpos0);
  }

  reset(qpos0?: Float64Array): void {
    this.qpos.fill(0);
    if (qpos0 && qpos0.length === this.meta.nq) this.qpos.set(qpos0);
    this.qvel.fill(0);
    this.qacc.fill(0);
    this.prevQpos.set(this.qpos);
    this.prevQvel.fill(0);
    this.initialized = false;
  }

  /** Update qpos, qvel, qacc causally from 3D ISB kinematics with low-pass derivative filtering
   * (prevents differentiated pixel jitter from injecting spurious inertial torques into mj_inverse). */
  step(kin: Kinematics3DResult, dt: number): void {
    const safeDt = Math.max(dt, 1e-3);
    for (const [isbJoint, dofMap] of Object.entries(this.meta.joints)) {
      const j = kin.joints[isbJoint];
      if (!j) continue;
      for (const [dofName, addr] of Object.entries(dofMap)) {
        const obs = j.observability[dofName as 'flexion' | 'abduction' | 'axial'];
        if (obs === 'indeterminate') continue;
        const valRad = j.anglesDeg[dofName as 'flexion' | 'abduction' | 'axial'] * DEG2RAD;
        const signed = dofName === 'abduction' && isbJoint.startsWith('femur_') ? -valRad : valRad;
        this.qpos[addr.qposadr] = signed;
      }
    }

    if (!this.initialized) {
      this.prevQpos.set(this.qpos);
      this.qvel.fill(0);
      this.qacc.fill(0);
      this.prevQvel.fill(0);
      this.initialized = true;
      return;
    }

    // Causal first-order low-pass on velocity (fc ~ 8 Hz) and acceleration (fc ~ 6 Hz)
    const alphaV = safeDt / (safeDt + 0.02);
    const alphaA = safeDt / (safeDt + 0.03);
    for (const dofMap of Object.values(this.meta.joints)) {
      for (const addr of Object.values(dofMap)) {
        const rawV = Math.max(-15, Math.min(15, (this.qpos[addr.qposadr] - this.prevQpos[addr.qposadr]) / safeDt));
        const v = this.prevQvel[addr.dofadr] + alphaV * (rawV - this.prevQvel[addr.dofadr]);
        const rawA = Math.max(-100, Math.min(100, (v - this.prevQvel[addr.dofadr]) / safeDt));
        const a = this.qacc[addr.dofadr] + alphaA * (rawA - this.qacc[addr.dofadr]);
        this.qvel[addr.dofadr] = v;
        this.qacc[addr.dofadr] = a;
        this.prevQvel[addr.dofadr] = v;
        this.prevQpos[addr.qposadr] = this.qpos[addr.qposadr];
      }
    }
  }
}

/**
 * Zero-allocation Causal Temporal Musculoskeletal Solver (Box-Constrained Coordinate Descent
 * + Zajac/Millard physiological activation-deactivation dynamics):
 *
 *   min_{0 <= u <= 1}  0.5 * || A * u - tau ||_2^2 + 0.5 * reg * || u ||_2^2 + 0.5 * regTemp * || u - a_prev ||_2^2
 *
 * Followed by first-order physiological activation dynamics (tau_act = 15 ms, tau_deact = 45 ms):
 *   da/dt = (u - a) / tau(u, a)
 *
 * Eliminates non-physiological frame-to-frame muscle flickering at the physics level while
 * preserving fast physiological rise time and zero GC allocations per frame.
 */
export class StaticOptimizationSolver {
  readonly activations: Float32Array;
  private readonly excitation: Float32Array;
  private readonly residual: Float32Array;
  private readonly colNormSq: Float32Array;

  constructor(readonly nDofs: number, readonly nAct: number) {
    this.activations = new Float32Array(nAct);
    this.excitation = new Float32Array(nAct);
    this.residual = new Float32Array(nDofs);
    this.colNormSq = new Float32Array(nAct);
  }

  reset(): void {
    this.activations.fill(0);
    this.excitation.fill(0);
  }

  /**
 * Solve a diagnostic candidate in-place with warm-start + temporal regularization + activation ODE.
   * Returns relative torque residual ||A*u - tau|| / (||tau|| + 1e-6).
   */
  solve(A: Float32Array, tau: Float32Array, reg = 1.0, maxSweeps = 20, dt = 0, regTemp = 0.25): number {
    const m = this.nDofs;
    const n = this.nAct;
    const u = this.excitation;
    const aPrev = this.activations;
    const r = this.residual;
    const L = this.colNormSq;
    const useTemp = dt > 0 ? regTemp : 0;

    // Precompute per-column curvature L[j] = sum_i A[i,j]^2 + reg + useTemp
    for (let j = 0; j < n; j++) L[j] = reg + useTemp;
    for (let i = 0; i < m; i++) {
      const row = i * n;
      for (let j = 0; j < n; j++) {
        const v = A[row + j];
        if (v !== 0) L[j] += v * v;
      }
    }

    // Initialize residual r = A * u - tau
    for (let i = 0; i < m; i++) {
      let sum = -tau[i];
      const row = i * n;
      for (let j = 0; j < n; j++) sum += A[row + j] * u[j];
      r[i] = sum;
    }

    // Coordinate descent sweeps with incremental residual update
    for (let sweep = 0; sweep < maxSweeps; sweep++) {
      for (let j = 0; j < n; j++) {
        const denom = L[j];
        if (denom <= reg + useTemp + 1e-12) {
          u[j] = 0;
          continue;
        }
        let grad = reg * u[j] + useTemp * (u[j] - aPrev[j]);
        for (let i = 0; i < m; i++) {
          const aij = A[i * n + j];
          if (aij !== 0) grad += aij * r[i];
        }
        const oldVal = u[j];
        const next = oldVal - grad / denom;
        const clamped = next <= 0 ? 0 : next >= 1 ? 1 : next;
        const delta = clamped - oldVal;
        if (delta !== 0) {
          u[j] = clamped;
          for (let i = 0; i < m; i++) {
            const aij = A[i * n + j];
            if (aij !== 0) r[i] += aij * delta;
          }
        }
      }
    }

    // Apply Zajac/Millard asymmetric activation-deactivation ODE when dt > 0
    if (dt > 0) {
      const tauAct = 0.015;
      const tauDeact = 0.045;
      for (let j = 0; j < n; j++) {
        const aj = aPrev[j];
        const uj = u[j];
        const tauEff = uj > aj ? tauAct * (0.5 + 1.5 * aj) : tauDeact / (0.5 + 1.5 * aj);
        const alpha = Math.min(1, dt / Math.max(tauEff, 1e-4));
        aPrev[j] = aj + alpha * (uj - aj);
      }
    } else {
      aPrev.set(u);
    }

    // Compute honest post-ODE torque residual ||A * a_post - tau|| / (||tau|| + 1e-6)
    let rNormSq = 0;
    let tNormSq = 0;
    for (let i = 0; i < m; i++) {
      let sum = -tau[i];
      const row = i * n;
      for (let j = 0; j < n; j++) sum += A[row + j] * aPrev[j];
      rNormSq += sum * sum;
      tNormSq += tau[i] * tau[i];
    }
    return Math.sqrt(rNormSq) / (Math.sqrt(tNormSq) + 1e-6);
  }
}
