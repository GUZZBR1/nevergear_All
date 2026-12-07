/*
 * Physiotherapy rules on top of the per-frame angles, all in the browser:
 * - ADM: minimum and maximum of each angle over the session
 * - repetition counter: state machine with hysteresis on one joint angle
 * - range alerts: an angle leaving its configured range (emitted once per exit)
 * - limb symmetry: right vs left, 100 % when equal
 *
 * Angles follow the Sports2D conventions (degrees, null when not measured).
 */

export type Angles = Record<string, number | null>;

export interface RepConfig {
  angle: string;  // e.g. 'right knee'
  low: number;    // flexed: angle at or below this value
  high: number;   // extended: angle at or above this value
}

export type RuleEvent =
  | { type: 'rep'; count: number; minAngle: number }
  | { type: 'out_of_range'; angle: string; value: number; range: [number, number] }
  | { type: 'back_in_range'; angle: string; value: number };

export class RepCounter {
  count = 0;
  private phase: 'unknown' | 'flexed' | 'extended' = 'unknown';
  private minInRep = Infinity;

  constructor(private cfg: RepConfig) {}

  reset(): void {
    this.count = 0;
    this.phase = 'unknown';
    this.minInRep = Infinity;
  }

  /** One repetition = flexed (<= low), then back to extended (>= high). Between low and high nothing changes. */
  update(value: number | null): RuleEvent[] {
    if (value === null) return [];
    const events: RuleEvent[] = [];
    if (value <= this.cfg.low) {
      this.phase = 'flexed';
      this.minInRep = Math.min(this.minInRep, value);
    } else if (value >= this.cfg.high) {
      if (this.phase === 'flexed') {
        this.count += 1;
        events.push({ type: 'rep', count: this.count, minAngle: this.minInRep });
        this.minInRep = Infinity;
      }
      this.phase = 'extended';
    }
    return events;
  }
}

export class RangeAlerts {
  private outside = new Map<string, boolean>();

  constructor(private ranges: Record<string, [number, number]>) {}

  reset(): void {
    this.outside.clear();
  }

  update(angles: Angles): RuleEvent[] {
    const events: RuleEvent[] = [];
    for (const [name, range] of Object.entries(this.ranges)) {
      const value = angles[name];
      if (value === null || value === undefined) continue;
      const isOut = value < range[0] || value > range[1];
      const wasOut = this.outside.get(name) === true;
      if (isOut && !wasOut) events.push({ type: 'out_of_range', angle: name, value, range });
      if (!isOut && wasOut) events.push({ type: 'back_in_range', angle: name, value });
      this.outside.set(name, isOut);
    }
    return events;
  }
}

/** Limb symmetry in %: 100 when both sides have the same magnitude, lower as they differ. */
export function limbSymmetry(right: number | null, left: number | null): number | null {
  if (right === null || left === null) return null;
  const a = Math.abs(right), b = Math.abs(left);
  const big = Math.max(a, b);
  if (big === 0) return 100;
  return (100 * Math.min(a, b)) / big;
}

export class MotionRules {
  private rom = new Map<string, { min: number; max: number }>();
  readonly reps: RepCounter;
  readonly alerts: RangeAlerts;
  private readonly repAngle: string;

  constructor(repConfig: RepConfig, ranges: Record<string, [number, number]> = {}) {
    this.repAngle = repConfig.angle;
    this.reps = new RepCounter(repConfig);
    this.alerts = new RangeAlerts(ranges);
  }

  reset(): void {
    this.rom.clear();
    this.reps.reset();
    this.alerts.reset();
  }

  /** ADM (range of motion) so far: min and max per angle. */
  romOf(name: string): { min: number; max: number } | null {
    return this.rom.get(name) ?? null;
  }

  update(angles: Angles): RuleEvent[] {
    for (const [name, value] of Object.entries(angles)) {
      if (value === null) continue;
      const r = this.rom.get(name);
      if (r) {
        r.min = Math.min(r.min, value);
        r.max = Math.max(r.max, value);
      } else {
        this.rom.set(name, { min: value, max: value });
      }
    }
    return [
      ...this.reps.update(angles[this.repAngle] ?? null),
      ...this.alerts.update(angles),
    ];
  }
}
