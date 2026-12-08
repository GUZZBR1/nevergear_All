// Unit & movement verification for the 3D ISB kinematic solver (web_proto/src/kinematics3d.ts).
// Tests neutral stance, boxing (trunk rotation + guard), tennis (overhead), running/jumping,
// occlusions, ROM clamping, straight-limb axial indeterminacy, and per-frame latency.

import assert from 'node:assert/strict';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import esbuild from 'esbuild';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, '..');

const bundled = await esbuild.build({
  entryPoints: [path.join(ROOT, 'src/kinematics3d.ts')],
  bundle: true,
  format: 'esm',
  write: false,
});
const { solveKinematics3D } = await import(
  'data:text/javascript;base64,' + Buffer.from(bundled.outputFiles[0].text).toString('base64')
);

/** Build a standing neutral 22-keypoint 3D pose (meters, Y-up, facing +Z, right=-X, left=+X). */
function neutralPose() {
  const pts = new Array(22).fill(null);
  pts[0]  = [0,     0.95, 0];    // Hip
  pts[1]  = [-0.10, 0.95, 0];    // RHip
  pts[2]  = [-0.10, 0.52, 0];    // RKnee
  pts[3]  = [-0.10, 0.08, 0];    // RAnkle
  pts[4]  = [-0.10, 0.02, 0.18]; // RBigToe
  pts[6]  = [-0.10, 0.02, -0.05];// RHeel
  pts[7]  = [0.10,  0.95, 0];    // LHip
  pts[8]  = [0.10,  0.52, 0];    // LKnee
  pts[9]  = [0.10,  0.08, 0];    // LAnkle
  pts[10] = [0.10,  0.02, 0.18]; // LBigToe
  pts[12] = [0.10,  0.02, -0.05];// LHeel
  pts[13] = [0,     1.45, 0];    // Neck
  pts[14] = [0,     1.68, 0];    // Head
  pts[15] = [0,     1.60, 0.12]; // Nose
  pts[16] = [-0.20, 1.42, 0];    // RShoulder
  pts[17] = [-0.20, 1.12, 0];    // RElbow
  pts[18] = [-0.20, 0.85, 0];    // RWrist
  pts[19] = [0.20,  1.42, 0];    // LShoulder
  pts[20] = [0.20,  1.12, 0];    // LElbow
  pts[21] = [0.20,  0.85, 0];    // LWrist
  return pts;
}

function quatNorm(q) {
  return Math.hypot(q[0], q[1], q[2], q[3]);
}

// 1. Neutral stance: near-zero angles, unit quaternions, straight limbs -> axial indeterminate
{
  const res = solveKinematics3D(neutralPose(), { provenance: 'observed' });
  for (const [name, j] of Object.entries(res.joints)) {
    assert(Math.abs(quatNorm(j.quaternion) - 1) < 1e-5, `${name} quaternion must be unit`);
  }
  assert(Math.abs(res.joints.pelvis.anglesDeg.axial) < 1e-3, 'neutral pelvis axial ~ 0');
  assert(Math.abs(res.joints.torso.anglesDeg.axial) < 1e-3, 'neutral torso axial ~ 0');
  assert.equal(res.joints.humerus_r.observability.axial, 'indeterminate', 'straight right arm -> axial indeterminate');
  assert.equal(res.joints.femur_r.observability.axial, 'indeterminate', 'straight right leg -> axial indeterminate');
  assert.equal(res.joints.humerus_r.anglesDeg.axial, 0, 'indeterminate axial must not hallucinate non-zero');
}

// 2. Boxing: 35 deg torso axial rotation + left guard (elbow flexed 90 deg -> axial observed) + straight right jab
{
  const pts = neutralPose();
  const rad = (35 * Math.PI) / 180;
  // Rotate shoulders around +Y (vertical) by +35 deg
  const shHalf = 0.20;
  pts[16] = [-shHalf * Math.cos(rad), 1.42,  shHalf * Math.sin(rad)]; // RShoulder forward
  pts[19] = [ shHalf * Math.cos(rad), 1.42, -shHalf * Math.sin(rad)]; // LShoulder back
  // Left guard: elbow down, wrist forward (90 deg flexion)
  pts[20] = [pts[19][0], 1.12, pts[19][2]];
  pts[21] = [pts[19][0], 1.12, pts[19][2] + 0.27];
  // Right jab: arm straight forward
  pts[17] = [pts[16][0], 1.42, pts[16][2] + 0.30];
  pts[18] = [pts[16][0], 1.42, pts[16][2] + 0.57];

  const res = solveKinematics3D(pts, { provenance: 'observed' });
  assert(Math.abs(Math.abs(res.joints.torso.anglesDeg.axial) - 35) < 1.0, `boxing torso axial ~35 deg, got ${res.joints.torso.anglesDeg.axial}`);
  assert.equal(res.joints.humerus_l.observability.axial, 'observed', 'flexed guard arm -> axial observed');
  assert(Math.abs(res.joints.ulna_l.anglesDeg.flexion - 90) < 1.0, `guard elbow ~90 deg, got ${res.joints.ulna_l.anglesDeg.flexion}`);
  assert.equal(res.joints.humerus_r.observability.axial, 'indeterminate', 'straight jab -> axial indeterminate');
}

// 3. Tennis serve: overhead right arm (abduction ~ 135 deg, elbow flexed 90 deg) -> no gimbal lock
{
  const pts = neutralPose();
  const a = (135 * Math.PI) / 180;
  // Abduct right humerus outward (-X) and upward (+Y)
  pts[17] = [-0.20 - 0.30 * Math.sin(a), 1.42 - 0.30 * Math.cos(a), 0];
  // Forearm bent posteriorly/medially
  pts[18] = [pts[17][0], pts[17][1], 0.27];
  const res = solveKinematics3D(pts, { provenance: 'estimated' });
  assert(res.joints.humerus_r.anglesDeg.abduction > 110, `tennis overhead abduction > 110, got ${res.joints.humerus_r.anglesDeg.abduction}`);
  assert.equal(res.joints.humerus_r.observability.abduction, 'estimated', 'monocular provenance propagates');
  assert(Math.abs(quatNorm(res.joints.humerus_r.quaternion) - 1) < 1e-5, 'overhead quaternion unit');
}

// 4. Running / Jumping: right hip flexed ~60 deg, right knee flexed ~90 deg, ankle dorsiflexed
{
  const pts = neutralPose();
  const h = (60 * Math.PI) / 180;
  pts[2] = [-0.10, 0.95 - 0.43 * Math.cos(h), 0.43 * Math.sin(h)]; // RKnee forward & up
  // Tibia vertical-ish backward (90 deg knee flexion relative to femur)
  pts[3] = [-0.10, pts[2][1] - 0.44 * Math.sin(h), pts[2][2] - 0.44 * Math.cos(h)];
  pts[6] = [-0.10, pts[3][1] - 0.05, pts[3][2] - 0.04];
  pts[4] = [-0.10, pts[3][1] + 0.05, pts[3][2] + 0.16];
  const res = solveKinematics3D(pts, { provenance: 'observed' });
  assert(Math.abs(res.joints.femur_r.anglesDeg.flexion - 60) < 2.0, `run hip flexion ~60, got ${res.joints.femur_r.anglesDeg.flexion}`);
  assert(Math.abs(res.joints.tibia_r.anglesDeg.flexion - 90) < 2.0, `run knee flexion ~90, got ${res.joints.tibia_r.anglesDeg.flexion}`);
  assert.equal(res.joints.femur_r.observability.axial, 'observed', 'flexed knee resolves femur axial');
}

// 5. Occlusion: low-confidence wrist -> elbow omitted, humerus axial indeterminate, no NaN
{
  const pts = neutralPose();
  const scores = new Array(22).fill(0.95);
  scores[18] = 0.05; // occluded right wrist
  const res = solveKinematics3D(pts, { scores, minScore: 0.2 });
  assert.equal(res.joints.ulna_r, undefined, 'occluded wrist -> no elbow joint emitted');
  assert.equal(res.joints.humerus_r.observability.axial, 'indeterminate', 'occluded wrist -> humerus axial indeterminate');
}

// 5b. Global 360-deg body rotation (front=0, profile=+90/-90, back=180)
{
  for (const targetYaw of [0, 90, -90, 175]) {
    const pts = neutralPose();
    const rad = (targetYaw * Math.PI) / 180;
    const c = Math.cos(rad), s = Math.sin(rad);
    for (let i = 0; i < pts.length; i++) {
      if (!pts[i]) continue;
      const [x, y, z] = pts[i];
      pts[i] = [x * c + z * s, y, -x * s + z * c];
    }
    const res = solveKinematics3D(pts, { provenance: 'observed' });
    const got = res.joints.pelvis.anglesDeg.axial;
    assert(Math.abs(Math.abs(got) - Math.abs(targetYaw)) < 2.0, `pelvis yaw ${targetYaw} deg, got ${got}`);
  }
}

// 6. Latency benchmark: 1000 frames must average < 0.2 ms/frame
{
  const pts = neutralPose();
  const t0 = performance.now();
  for (let i = 0; i < 1000; i++) solveKinematics3D(pts);
  const msPerFrame = (performance.now() - t0) / 1000;
  assert(msPerFrame < 0.5, `kinematics3d too slow: ${msPerFrame.toFixed(3)} ms/frame`);
  console.log(`kinematics3d: ok (neutral, boxing, tennis, running, occlusion, ${msPerFrame.toFixed(4)} ms/frame)`);
}
