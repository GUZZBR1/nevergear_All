export interface MuscleEstimates {
  activations: Record<string, number>;
  forces_N: Record<string, number>;
  muscle_lengths_m: Record<string, number>;
  muscle_velocities_m_s: Record<string, number>;
  joint_loads_N?: Record<string, number>;
}

export interface MuscleDynamicsFrame {
  time: number;
  estimates: MuscleEstimates | null;
  diagnostics: Record<string, number>;
}

export interface MuscleDynamicsPayload {
  model: string;
  fps: number;
  estimability: {
    status: 'unavailable' | 'validated';
    reasons: string[];
    activation_estimates_available: boolean;
    force_estimates_available: boolean;
    external_forces_supplied: boolean;
  };
  frames: MuscleDynamicsFrame[];
}

function finiteRecord(value: unknown): value is Record<string, number> {
  return typeof value === 'object' && value !== null && !Array.isArray(value) &&
    Object.values(value).every((item) => typeof item === 'number' && Number.isFinite(item));
}

export function isMuscleDynamicsPayload(value: unknown): value is MuscleDynamicsPayload {
  if (typeof value !== 'object' || value === null) return false;
  const payload = value as Partial<MuscleDynamicsPayload>;
  const estimate = (item: unknown): item is MuscleEstimates => {
    if (typeof item !== 'object' || item === null) return false;
    const e = item as Partial<MuscleEstimates>;
    return finiteRecord(e.activations) && finiteRecord(e.forces_N) &&
      finiteRecord(e.muscle_lengths_m) && finiteRecord(e.muscle_velocities_m_s) &&
      (e.joint_loads_N === undefined || finiteRecord(e.joint_loads_N));
  };
  const state = payload.estimability;
  return typeof payload.model === 'string' && typeof payload.fps === 'number' && Number.isFinite(payload.fps) &&
    Array.isArray(payload.frames) && payload.frames.length > 0 &&
    typeof state === 'object' && state !== null &&
    (state.status === 'unavailable' || state.status === 'validated') &&
    Array.isArray(state.reasons) && state.reasons.every((reason) => typeof reason === 'string') &&
    typeof state.activation_estimates_available === 'boolean' &&
    typeof state.force_estimates_available === 'boolean' && typeof state.external_forces_supplied === 'boolean' &&
    payload.frames.every((frame) => typeof frame.time === 'number' && Number.isFinite(frame.time) &&
      finiteRecord(frame.diagnostics) && (frame.estimates === null || estimate(frame.estimates)));
}

export function hasValidatedMuscleEstimates(payload: MuscleDynamicsPayload): boolean {
  return payload.estimability.status === 'validated' && payload.estimability.activation_estimates_available &&
    payload.frames.every((frame) => frame.estimates !== null);
}
