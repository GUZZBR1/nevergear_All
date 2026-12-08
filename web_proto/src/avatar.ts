/*
 * Three.js anatomical viewer for MyoSuite (fullbody_muscles_skin.glb + fullbody_bones.glb).
 * Pure math helpers (anglesToJointRotations, activationToColor, matchMuscleMesh) are exported
 * so Node parity/unit tests can verify them without WebGL.
 */

import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import type { Kinematics3DResult } from './kinematics3d';

const DEG = Math.PI / 180;

/**
 * Map Sports2D 2D joint angles (degrees) to local Euler deltas (radians) on the
 * MyoSuite GLB skeleton joints. Only joints with finite angles are emitted.
 */
export function anglesToJointRotations(
  angles: Record<string, number | null>,
): Record<string, [number, number, number]> {
  const out: Record<string, [number, number, number]> = {};
  const rad = (name: string): number | null => {
    const v = angles[name];
    return typeof v === 'number' && Number.isFinite(v) ? v * DEG : null;
  };

  // Sagittal-plane flexion/extension rotates about the joint's lateral axis, which is local +Y in
  // the MyoSuite composite skeleton (verified from the GLB rest pose: each limb's child joint sits
  // along local +Z, the bone axis, toes sit along +X (anterior), and local +Y maps to world -X, the
  // lateral direction on both sides). Rotation about +Y moves the distal segment toward +X (anterior),
  // so knee flexion (positive Sports2D angle) is the negative direction and the knee angle is negated.
  const rHip = rad('right hip');
  if (rHip !== null) out.femur_r = [0, rHip, 0];
  const lHip = rad('left hip');
  if (lHip !== null) out.femur_l = [0, lHip, 0];

  const rKnee = rad('right knee');
  if (rKnee !== null) out.tibia_r = [0, -Math.max(0, rKnee), 0];
  const lKnee = rad('left knee');
  if (lKnee !== null) out.tibia_l = [0, -Math.max(0, lKnee), 0];

  // Sports2D ankle is already 0 at neutral (its +90 offset is applied upstream). Positive rotation
  // about +Y lifts the toes (dorsiflexion), so no offset is applied here.
  const rAnkle = rad('right ankle');
  if (rAnkle !== null) out.talus_r = [0, rAnkle, 0];
  const lAnkle = rad('left ankle');
  if (lAnkle !== null) out.talus_l = [0, lAnkle, 0];

  const rShoulder = rad('right shoulder');
  if (rShoulder !== null) out.humerus_r = [0, rShoulder, 0];
  const lShoulder = rad('left shoulder');
  if (lShoulder !== null) out.humerus_l = [0, lShoulder, 0];

  const rElbow = rad('right elbow');
  if (rElbow !== null) out.ulna_r = [0, Math.max(0, rElbow), 0];
  const lElbow = rad('left elbow');
  if (lElbow !== null) out.ulna_l = [0, Math.max(0, lElbow), 0];

  // Sports2D trunk is measured from the horizontal: +90 deg when upright, so subtract 90 to make upright = 0.
  // Rotation about +Y leans the upper body backward, so a forward lean (trunk < 90) gives a negative angle.
  const trunk = rad('trunk');
  if (trunk !== null) out.torso = [0, trunk - 90 * DEG, 0];

  return out;
}

/**
 * Perceptual muscle-activation heatmap: 0 -> cool slate/muscle base, 0.5 -> amber, 1 -> bright red.
 * Returns normalized RGB in [0, 1].
 */
export function activationToColor(activation: number): [number, number, number] {
  const a = Math.max(0, Math.min(1, Number.isFinite(activation) ? activation : 0));
  if (a < 0.5) {
    const t = a * 2;
    return [0.45 + 0.50 * t, 0.22 + 0.58 * t, 0.25 - 0.15 * t];
  }
  const t = (a - 0.5) * 2;
  return [0.95 + 0.05 * t, 0.80 - 0.68 * t, 0.10 - 0.06 * t];
}

/**
 * Match a MuJoCo MyoFullBody actuator name (e.g. "DELT1_r", "BIClong_l", "rect_fem_r")
 * against BodyParts3D mesh names in fullbody_muscles_skin.glb.
 */
const MUSCLE_KEYWORDS: Array<[RegExp, RegExp]> = [
  [/^delt/i, /deltoid/i],
  [/^bic/i, /biceps brachii/i],
  [/^tri/i, /triceps brachii/i],
  [/^bra(?!chiorad)/i, /brachialis/i],
  [/^brd/i, /brachioradialis/i],
  [/^pecm/i, /pectoralis major/i],
  [/^lat/i, /latissimus dorsi/i],
  [/^trap/i, /trapezius/i],
  [/^supsp/i, /supraspinatus/i],
  [/^infsp/i, /infraspinatus/i],
  [/^subsc/i, /subscapularis/i],
  [/^tmaj/i, /teres major/i],
  [/^tmin/i, /teres minor/i],
  [/^serr/i, /serratus anterior/i],
  [/^rect_fem/i, /rectus femoris/i],
  [/^vas_lat/i, /vastus lateralis/i],
  [/^vas_med/i, /vastus medialis/i],
  [/^vas_int/i, /vastus intermedius/i],
  [/^bflh|^bfsh/i, /biceps femoris/i],
  [/^semimem/i, /semimembranosus/i],
  [/^semiten/i, /semitendinosus/i],
  [/^glmax/i, /gluteus maximus/i],
  [/^glmed/i, /gluteus medius/i],
  [/^glmin/i, /gluteus minimus/i],
  [/^gas/i, /gastrocnemius/i],
  [/^soleus/i, /soleus/i],
  [/^tib_ant/i, /tibialis anterior/i],
  [/^ps_/i, /psoas/i],
  [/^il_/i, /iliocostalis/i],
  [/^lt_/i, /longissimus/i],
  [/^eo_|^io_|^ra_/i, /oblique|rectus abdominis/i],
];

export function matchMuscleMeshes(actuatorName: string, meshNames: string[]): string[] {
  const isLeft = /_l$/i.test(actuatorName);
  // In MyoSim 0.2.5, right-arm actuators (e.g. DELT1, BIClong, TRIlong, PECM1) have no _r suffix,
  // while left-side actuators always end in _l; treat non-_l actuators as right-side by default.
  const sideRe = isLeft ? /\bleft\b/i : /\bright\b/i;
  for (const [actRe, meshRe] of MUSCLE_KEYWORDS) {
    if (actRe.test(actuatorName)) {
      return meshNames.filter((m) => {
        const norm = m.replace(/_/g, ' ');
        return meshRe.test(norm) && sideRe.test(norm);
      });
    }
  }
  return [];
}

export type BodyRegion = 'all' | 'upper' | 'core' | 'lower';

/** Classify a BodyParts3D muscle mesh name into upper, core, or lower body region. */
export function classifyMuscleRegion(meshName: string): Exclude<BodyRegion, 'all'> {
  const n = meshName.replace(/_/g, ' ');
  if (/deltoid|biceps brachii|triceps brachii|brachialis|brachioradialis|pectoralis|supraspinatus|infraspinatus|subscapularis|teres|coracobrachialis|pronator|supinator|flexor carpi|extensor carpi|hand|finger|thumb|pollicis|digitorum|lumbrical|interosse|anconeus|serratus/i.test(n)) {
    return 'upper';
  }
  if (/femur|femoris|vastus|gluteus|gastrocnemius|soleus|tibialis|fibularis|peroneus|gracilis|sartorius|adductor|pectineus|piriformis|obturator|gemellus|quadratus femoris|popliteus|plantaris|semimembranosus|semitendinosus|foot|hallucis|pedal|toe/i.test(n)) {
    return 'lower';
  }
  return 'core';
}

export interface AnatomyPick {
  kind: 'muscle' | 'bone';
  name: string;
  activation?: number;
  jointLoadN?: number;
}

export class MyoSuiteViewer {
  private renderer: THREE.WebGLRenderer | null = null;
  /** False when WebGL is unavailable: load() then refuses to download the GLB files. */
  readonly hasWebGL: boolean;
  private scene = new THREE.Scene();
  private camera: THREE.PerspectiveCamera;
  private controls: OrbitControls | null = null;
  private joints = new Map<string, THREE.Object3D>();
  private restQuats = new Map<string, THREE.Quaternion>();
  private muscleMeshes = new Map<string, THREE.Mesh>();
  private originalMuscleMaterials = new Map<string, THREE.Material | THREE.Material[]>();
  private meshActivations = new Map<string, number>();
  private exactAnatomyMap: Record<string, string[]> | null = null;
  private lastJointLoads: Record<string, number> = {};
  private regionFilter: BodyRegion = 'all';
  private showMusclesFlag = true;
  private skinMesh: THREE.Mesh | null = null;
  private rootGroup = new THREE.Group();
  private rafId: number | null = null;
  private ready = false;
  private pickCb: ((pick: AnatomyPick) => void) | null = null;

  constructor(private container: HTMLElement) {
    const w = Math.max(container.clientWidth, 320);
    const h = Math.max(container.clientHeight, 360);
    this.camera = new THREE.PerspectiveCamera(40, w / h, 0.05, 50);
    this.camera.position.set(0, 1.1, 2.7);
    this.scene.background = new THREE.Color(0x16181d);

    const hemi = new THREE.HemisphereLight(0xffffff, 0x333844, 1.1);
    const dir = new THREE.DirectionalLight(0xffffff, 1.2);
    dir.position.set(2, 4, 3);
    this.scene.add(hemi, dir);

    // The downloaded composite atlas is already in Three.js's Y-up coordinates.
    this.scene.add(this.rootGroup);

    try {
      this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
      this.renderer.setSize(w, h);
      this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
      container.innerHTML = '';
      container.appendChild(this.renderer.domElement);
      this.controls = new OrbitControls(this.camera, this.renderer.domElement);
      this.controls.target.set(0, 0.95, 0);
      this.controls.update();
      this.renderer.domElement.addEventListener('click', (ev) => this.handleClick(ev));
    } catch {
      this.renderer = null;
      container.textContent = 'WebGL indisponível neste ambiente.';
    }
    this.hasWebGL = this.renderer !== null;
  }

  async load(
    bodyUrl = './models/myosuite/fullbody_muscles_skin.glb',
    bonesUrl = './models/myosuite/fullbody_bones.glb',
  ): Promise<{ joints: number; muscles: number; bones: number }> {
    if (!this.hasWebGL) throw new Error('WebGL indisponível: modelo 3D não carregado.');
    const loader = new GLTFLoader();
    const bodyGltf = await loader.loadAsync(bodyUrl);
    this.rootGroup.add(bodyGltf.scene);

    bodyGltf.scene.traverse((obj) => {
      if ((obj as THREE.Bone).isBone) {
        this.joints.set(obj.name, obj);
        this.restQuats.set(obj.name, obj.quaternion.clone());
      }
      if ((obj as THREE.Mesh).isMesh) {
        const mesh = obj as THREE.Mesh;
        if (mesh.name === 'Skin') {
          this.skinMesh = mesh;
          const mat = (mesh.material as THREE.MeshStandardMaterial).clone();
          mat.transparent = true;
          mat.opacity = 0.28;
          mat.depthWrite = false;
          mesh.material = mat;
        } else {
          const origName = typeof mesh.userData?.name === 'string' && mesh.userData.name ? mesh.userData.name : mesh.name;
          this.muscleMeshes.set(origName, mesh);
          this.originalMuscleMaterials.set(origName, mesh.material);
        }
      }
    });

    let bonesAttached = 0;
    try {
      const bonesGltf = await loader.loadAsync(bonesUrl);
      bonesGltf.scene.traverse((obj) => {
        if ((obj as THREE.Mesh).isMesh) {
          const joint = this.joints.get(obj.name);
          if (joint) {
            const clone = obj.clone();
            clone.name = `bone_${obj.name}`;
            joint.add(clone);
            bonesAttached += 1;
          }
        }
      });
    } catch {
      // Optional bones GLB if not yet exported
    }

    try {
      const mapUrl = bodyUrl.replace(/[^/]+$/, 'anatomy_map.json');
      const res = await fetch(mapUrl);
      if (res.ok) {
        const data = (await res.json()) as { actuator_to_meshes?: Record<string, string[]> };
        if (data.actuator_to_meshes) this.exactAnatomyMap = data.actuator_to_meshes;
      }
    } catch {
      // Optional exact anatomy map; falls back to matchMuscleMeshes
    }

    this.ready = true;
    this.startRenderLoop();
    return { joints: this.joints.size, muscles: this.muscleMeshes.size, bones: bonesAttached };
  }

  private startRenderLoop(): void {
    if (!this.renderer || this.rafId !== null) return;
    const tick = () => {
      this.rafId = window.requestAnimationFrame(tick);
      this.controls?.update();
      this.renderer?.render(this.scene, this.camera);
    };
    tick();
  }

  onSelect(cb: (pick: AnatomyPick) => void): void {
    this.pickCb = cb;
  }

  private handleClick(ev: MouseEvent): void {
    if (!this.renderer || !this.pickCb || !this.ready) return;
    const rect = this.renderer.domElement.getBoundingClientRect();
    const ndc = new THREE.Vector2(
      ((ev.clientX - rect.left) / rect.width) * 2 - 1,
      -((ev.clientY - rect.top) / rect.height) * 2 + 1,
    );
    const ray = new THREE.Raycaster();
    ray.setFromCamera(ndc, this.camera);
    const targets: THREE.Object3D[] = [];
    for (const m of this.muscleMeshes.values()) if (m.visible) targets.push(m);
    for (const j of this.joints.values()) {
      for (const c of j.children) if (c.name.startsWith('bone_') && c.visible) targets.push(c);
    }
    const hits = ray.intersectObjects(targets, false);
    if (!hits.length) return;
    const obj = hits[0].object;
    if (obj.name.startsWith('bone_')) {
      const jointName = obj.name.slice(5);
      this.pickCb({ kind: 'bone', name: jointName, jointLoadN: this.lastJointLoads[jointName] });
    } else {
      const raw = (typeof obj.userData?.name === 'string' && obj.userData.name) ? obj.userData.name : obj.name;
      const clean = raw.replace(/\s*\[FJ[^\]]+\]/g, '').replace(/_/g, ' ').trim();
      this.pickCb({ kind: 'muscle', name: clean, activation: this.meshActivations.get(raw) });
    }
  }

  setRegionFilter(region: BodyRegion): void {
    this.regionFilter = region;
    for (const [name, m] of this.muscleMeshes.entries()) {
      m.visible = this.showMusclesFlag && (region === 'all' || classifyMuscleRegion(name) === region);
    }
  }

  setVisibility(opts: { skin?: boolean; muscles?: boolean; bones?: boolean }): void {
    if (opts.skin !== undefined && this.skinMesh) this.skinMesh.visible = opts.skin;
    if (opts.muscles !== undefined) {
      this.showMusclesFlag = opts.muscles;
      this.setRegionFilter(this.regionFilter);
    }
    if (opts.bones !== undefined) {
      for (const j of this.joints.values()) {
        for (const c of j.children) {
          if (c.name.startsWith('bone_')) c.visible = opts.bones;
        }
      }
    }
  }

  /** Return every joint and root orientation to neutral rest pose (used when no person is in frame). */
  resetPose(): void {
    if (!this.ready) return;
    this.rootGroup.quaternion.identity();
    for (const [jointName, joint] of this.joints) {
      const rest = this.restQuats.get(jointName);
      if (rest) joint.quaternion.copy(rest);
    }
  }

  updateFromAngles(angles: Record<string, number | null>): void {
    if (!this.ready) return;
    const deltas = anglesToJointRotations(angles);
    const euler = new THREE.Euler();
    const dq = new THREE.Quaternion();
    for (const [jointName, [rx, ry, rz]] of Object.entries(deltas)) {
      const joint = this.joints.get(jointName);
      const rest = this.restQuats.get(jointName);
      if (!joint || !rest) continue;
      euler.set(rx, ry, rz, 'XYZ');
      dq.setFromEuler(euler);
      joint.quaternion.copy(rest).multiply(dq);
    }
  }

  /** Apply full 3D ISB quaternions from solveKinematics3D directly to MyoFullBody joints.
   * Joints absent from kin.joints (out-of-frame or occluded) are returned to neutral rest pose
   * so unmeasured limbs never hold stale or invented bends. */
  updateFromKinematics3D(kin: Kinematics3DResult): void {
    if (!this.ready) return;
    const dq = new THREE.Quaternion();
    // Apply global body orientation (front, profile, back, 360-deg spin) to rootGroup via pelvis axial/pitch/roll
    const pelvis = kin.joints.pelvis;
    if (pelvis && pelvis.observability.axial !== 'indeterminate') {
      const yaw = (pelvis.anglesDeg.axial * Math.PI) / 180;
      this.rootGroup.quaternion.setFromAxisAngle(new THREE.Vector3(0, 1, 0), yaw);
    } else {
      this.rootGroup.quaternion.identity();
    }
    const controlled = [
      'torso', 'head', 'femur_r', 'femur_l', 'tibia_r', 'tibia_l',
      'talus_r', 'talus_l', 'humerus_r', 'humerus_l', 'ulna_r', 'ulna_l',
    ];
    for (const jointName of controlled) {
      const joint = this.joints.get(jointName);
      const rest = this.restQuats.get(jointName);
      if (!joint || !rest) continue;
      const data = kin.joints[jointName];
      if (!data) {
        joint.quaternion.copy(rest);
        continue;
      }
      const [qx, qy, qz, qw] = data.quaternion;
      dq.set(qx, qy, qz, qw);
      joint.quaternion.copy(rest).multiply(dq);
    }
  }

  /** Stops the render loop and frees GPU resources (geometries, materials, controls, renderer). */
  dispose(): void {
    this.clearMuscleHeatmap();
    if (this.rafId !== null) {
      window.cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    this.rootGroup.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (!mesh.isMesh) return;
      mesh.geometry?.dispose();
      const materials = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      for (const mat of materials) mat.dispose();
    });
    this.controls?.dispose();
    this.renderer?.domElement.remove();
    this.renderer?.dispose();
    this.controls = null;
    this.renderer = null;
    this.ready = false;
  }

  applyMuscleHeatmap(activations: Record<string, number>, jointLoadsN?: Record<string, number>): number {
    if (!this.ready) return 0;
    if (jointLoadsN) this.lastJointLoads = jointLoadsN;
    this.meshActivations.clear();
    const allMeshNames = Array.from(this.muscleMeshes.keys());
    const meshScores = new Map<string, number>();

    for (const [actName, val] of Object.entries(activations)) {
      const direct = this.exactAnatomyMap?.[actName]
        ?? (this.muscleMeshes.has(actName) ? [actName] : matchMuscleMeshes(actName, allMeshNames));
      for (const mName of direct) {
        const prev = meshScores.get(mName) ?? 0;
        if (val > prev) meshScores.set(mName, val);
      }
    }

    let colored = 0;
    for (const [mName, mesh] of this.muscleMeshes.entries()) {
      const score = meshScores.get(mName) ?? 0;
      const prev = this.meshActivations.get(mName) ?? -1;
      if (score > 0) colored += 1;
      // Dirty-flag: skip GPU material update if activation changed by < 1.5%
      if (Math.abs(score - prev) < 0.015) continue;
      this.meshActivations.set(mName, score);
      const [r, g, b] = activationToColor(score);
      if (!mesh.userData._heatmapMat) {
        const mat = new THREE.MeshStandardMaterial({ roughness: 0.55, metalness: 0.05 });
        mesh.material = mat;
        mesh.userData._heatmapMat = mat;
      }
      const mat = mesh.userData._heatmapMat as THREE.MeshStandardMaterial;
      mat.color.setRGB(r, g, b);
    }
    return colored;
  }

  clearMuscleHeatmap(): void {
    this.meshActivations.clear();
    this.lastJointLoads = {};
    for (const [name, mesh] of this.muscleMeshes) {
      const heatmapMaterial = mesh.userData._heatmapMat as THREE.Material | undefined;
      heatmapMaterial?.dispose();
      delete mesh.userData._heatmapMat;
      const original = this.originalMuscleMaterials.get(name);
      if (original) mesh.material = original;
    }
  }
}
