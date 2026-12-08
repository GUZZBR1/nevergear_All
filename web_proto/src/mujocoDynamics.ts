/*
 * MuJoCo browser force-law diagnostics. The force-aware fit is deliberately not exposed as a
 * muscle estimate: pose-only torques do not identify 416 individual actuator activations.
 */

import type { Kinematics3DResult } from './kinematics3d';
import { KinematicStateTracker, type MyoFullBodyMeta, StaticOptimizationSolver } from './muscleSolver';

export interface MuscleDynamicsRealtime {
  estimability: {
    status: 'unavailable';
    reasons: string[];
    activation_estimates_available: false;
    force_estimates_available: false;
    external_forces_supplied: false;
  };
  diagnostics: {
    relative_torque_residual: number | null;
    mujoco_force_map_check: number | null;
    hill_affine_response_check: number | null;
    active_map_rank_upper_bound: number;
    nullity_lower_bound: number;
  };
  dynamics_ms: number;
}

interface MujocoModule {
  FS: { mkdir(path: string): void; writeFile(path: string, data: string | Uint8Array): void };
  MjModel: { mj_loadXML(path: string): MujocoModel };
  MjData: new (model: MujocoModel) => MujocoData;
  mj_forward(model: MujocoModel, data: MujocoData): void;
  mj_inverse(model: MujocoModel, data: MujocoData): void;
}
interface MujocoModel { nq: number; nv: number; nu: number; delete(): void }
interface MujocoData {
  qpos: Float64Array;
  qvel: Float64Array;
  qacc: Float64Array;
  act?: Float64Array;
  ctrl?: Float64Array;
  qfrc_inverse: Float64Array;
  qfrc_actuator: Float64Array;
  actuator_force: Float64Array;
  moment_rownnz: Int32Array;
  moment_rowadr: Int32Array;
  moment_colind: Int32Array;
  actuator_moment: Float64Array;
  delete(): void;
}

export class MujocoMuscleEngine {
  private readonly tracker: KinematicStateTracker;
  private readonly solver: StaticOptimizationSolver;
  private readonly dofList: number[] = [];
  private readonly dofToRow = new Map<number, number>();
  private readonly momentMap: Float64Array;
  private readonly capacityMap: Float32Array;
  private readonly passiveTorque: Float32Array;
  private readonly torqueTarget: Float32Array;
  private readonly activeTarget: Float32Array;
  private readonly forceAtZero: Float64Array;
  private readonly forceCapacity: Float64Array;
  private lastTimestamp: number | null = null;

  private constructor(
    private readonly mujoco: MujocoModule,
    private readonly model: MujocoModel,
    private readonly data: MujocoData,
    private readonly meta: MyoFullBodyMeta,
  ) {
    for (const dofMap of Object.values(meta.joints)) {
      for (const addr of Object.values(dofMap)) {
        this.dofToRow.set(addr.dofadr, this.dofList.length);
        this.dofList.push(addr.dofadr);
      }
    }
    const n = this.dofList.length;
    this.tracker = new KinematicStateTracker(meta, data.qpos);
    this.solver = new StaticOptimizationSolver(n, meta.nu);
    this.momentMap = new Float64Array(n * meta.nu);
    this.capacityMap = new Float32Array(n * meta.nu);
    this.passiveTorque = new Float32Array(n);
    this.torqueTarget = new Float32Array(n);
    this.activeTarget = new Float32Array(n);
    this.forceAtZero = new Float64Array(meta.nu);
    this.forceCapacity = new Float64Array(meta.nu);
  }

  static async load(baseUrl: URL): Promise<MujocoMuscleEngine | null> {
    try {
      const [xmlRes, metaRes] = await Promise.all([
        fetch(new URL('./models/myosuite/myofullbody_physics.xml', baseUrl).href),
        fetch(new URL('./models/myosuite/myofullbody_meta.json', baseUrl).href),
      ]);
      if (!xmlRes.ok || !metaRes.ok) return null;
      const [xmlText, meta] = await Promise.all([xmlRes.text(), metaRes.json() as Promise<MyoFullBodyMeta>]);
      const mod = await import('@mujoco/mujoco');
      const loadMujoco = (mod.default ?? mod) as unknown as () => Promise<MujocoModule>;
      const mujoco = await loadMujoco();
      try { mujoco.FS.mkdir('/myo'); } catch { /* already mounted */ }
      mujoco.FS.writeFile('/myo/myofullbody_physics.xml', xmlText);
      const model = mujoco.MjModel.mj_loadXML('/myo/myofullbody_physics.xml');
      return new MujocoMuscleEngine(mujoco, model, new mujoco.MjData(model), meta);
    } catch {
      return null;
    }
  }

  reset(): void {
    this.lastTimestamp = null;
    this.tracker.reset();
    this.solver.reset();
  }

  step(kin: Kinematics3DResult, timestamp: number): MuscleDynamicsRealtime {
    const t0 = performance.now();
    const dt = this.lastTimestamp === null ? 1 / 30 : Math.max(1 / 120, Math.min(0.2, timestamp - this.lastTimestamp));
    this.lastTimestamp = timestamp;
    this.tracker.step(kin, dt);
    this.data.qpos.set(this.tracker.qpos);
    this.data.qvel.set(this.tracker.qvel);
    this.data.qacc.set(this.tracker.qacc);
    this.data.act?.fill(0);
    this.data.ctrl?.fill(0);

    this.mujoco.mj_forward(this.model, this.data);
    // mj_forward updates qacc. Inverse dynamics must use the tracked acceleration instead.
    this.data.qacc.set(this.tracker.qacc);
    this.mujoco.mj_inverse(this.model, this.data);
    for (let i = 0; i < this.dofList.length; i++) {
      this.torqueTarget[i] = this.data.qfrc_inverse[this.dofList[i]];
    }

    const nDofs = this.dofList.length;
    const nAct = this.meta.nu;
    const rankUpperBound = Math.min(nDofs, nAct);
    const nullityLowerBound = Math.max(0, nAct - nDofs);
    const unavailable = (reason: string, residual: number | null = null, mapCheck: number | null = null, affineCheck: number | null = null): MuscleDynamicsRealtime => ({
      estimability: {
        status: 'unavailable',
        reasons: [reason, `${nAct} actuators are constrained by at most ${nDofs} observed torque directions.`, 'External forces are not supplied.'],
        activation_estimates_available: false,
        force_estimates_available: false,
        external_forces_supplied: false,
      },
      diagnostics: {
        relative_torque_residual: residual,
        mujoco_force_map_check: mapCheck,
        hill_affine_response_check: affineCheck,
        active_map_rank_upper_bound: rankUpperBound,
        nullity_lower_bound: nullityLowerBound,
      },
      dynamics_ms: performance.now() - t0,
    });

    if (!this.data.act || this.data.act.length < nAct) {
      return unavailable('MuJoCo does not expose an activation state for every muscle actuator.');
    }

    // Sample MuJoCo's Hill force at activation 0 and 1 for this length and velocity.
    // The difference contains active length-velocity capacity; the zero-activation force
    // carries passive tension. Both come from MuJoCo, not activation * f_max.
    this.data.act.fill(0);
    this.data.ctrl?.fill(0);
    this.mujoco.mj_forward(this.model, this.data);
    this.forceAtZero.set(this.data.actuator_force.subarray(0, nAct));
    this.data.act.fill(1);
    this.mujoco.mj_forward(this.model, this.data);
    for (let j = 0; j < nAct; j++) this.forceCapacity[j] = this.data.actuator_force[j] - this.forceAtZero[j];

    this.momentMap.fill(0);
    this.capacityMap.fill(0);
    this.passiveTorque.fill(0);
    const rownnz = this.data.moment_rownnz;
    const rowadr = this.data.moment_rowadr;
    const colind = this.data.moment_colind;
    const moment = this.data.actuator_moment;
    for (let act = 0; act < nAct; act++) {
      for (let k = 0; k < rownnz[act]; k++) {
        const row = this.dofToRow.get(colind[rowadr[act] + k]);
        if (row === undefined) continue;
        const arm = moment[rowadr[act] + k];
        this.momentMap[row * nAct + act] = arm;
        this.capacityMap[row * nAct + act] = arm * this.forceCapacity[act];
        this.passiveTorque[row] += arm * this.forceAtZero[act];
      }
    }
    for (let i = 0; i < nDofs; i++) this.activeTarget[i] = this.torqueTarget[i] - this.passiveTorque[i];

    // This is only a regularized candidate fit. It is not a point estimate because the
    // underdetermined muscle map and unmeasured external forces admit many solutions.
    const residual = this.solver.solve(this.capacityMap, this.activeTarget, 1, 20, dt, 0.25);
    this.data.act.set(this.solver.activations);
    this.data.ctrl?.fill(0);
    this.mujoco.mj_forward(this.model, this.data);

    let forceMapErr = 0, forceMapNorm = 0, affineErr = 0, forceNorm = 0;
    for (let i = 0; i < nDofs; i++) {
      let actualFromMap = 0;
      for (let act = 0; act < nAct; act++) {
        actualFromMap += this.momentMap[i * nAct + act] * this.data.actuator_force[act];
      }
      const qfrc = this.data.qfrc_actuator[this.dofList[i]];
      forceMapErr += (actualFromMap - qfrc) ** 2;
      forceMapNorm += qfrc ** 2;
    }
    for (let act = 0; act < nAct; act++) {
      const predicted = this.forceAtZero[act] + this.forceCapacity[act] * this.solver.activations[act];
      const error = predicted - this.data.actuator_force[act];
      affineErr += error * error;
      forceNorm += this.data.actuator_force[act] ** 2;
    }
    this.data.act.fill(0);
    return unavailable(
      'Pose-only muscle recruitment has not been independently validated; the fit is diagnostic only.',
      residual,
      Math.sqrt(forceMapErr) / Math.max(1, Math.sqrt(forceMapNorm)),
      Math.sqrt(affineErr) / Math.max(1, Math.sqrt(forceNorm)),
    );
  }
}
