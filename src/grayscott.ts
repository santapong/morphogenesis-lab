import { createRandom, normalizeSeed } from './random';

export type GrayScottPresetId = 'coral' | 'labyrinth' | 'mitosis' | 'spots';

export type AnisotropyPresetId = 'none' | 'horizontal' | 'diagonal' | 'radial';

export interface GrayScottParams {
  F: number;
  k: number;
  Du: number;
  Dv: number;
  dt: number;
  dx: number;
}

export interface GrayScottPreset {
  id: GrayScottPresetId;
  name: string;
  subtitle: string;
  F: number;
  k: number;
  isoLevel: number;
  invertForCad: boolean;
  recommendedPrinter: 'fdm' | 'sla';
}

export const GRAY_SCOTT_PRESETS: Record<GrayScottPresetId, GrayScottPreset> = {
  coral: {
    id: 'coral',
    name: 'Coral / Bone Scaffold',
    subtitle: 'Trabecular porous bio-scaffold (F = 0.0545, k = 0.0620)',
    F: 0.0545,
    k: 0.062,
    isoLevel: 0.23,
    invertForCad: false,
    recommendedPrinter: 'sla',
  },
  labyrinth: {
    id: 'labyrinth',
    name: 'Microfluidic Cooling Labyrinth',
    subtitle: 'Interconnected tortuous thermal channels (F = 0.0290, k = 0.0570)',
    F: 0.029,
    k: 0.057,
    isoLevel: 0.22,
    invertForCad: false,
    recommendedPrinter: 'sla',
  },
  mitosis: {
    id: 'mitosis',
    name: 'Mitosis / Vesicle Splitting',
    subtitle: 'Self-replicating cellular droplets (F = 0.0367, k = 0.0649)',
    F: 0.0367,
    k: 0.0649,
    isoLevel: 0.22,
    invertForCad: false,
    recommendedPrinter: 'sla',
  },
  spots: {
    id: 'spots',
    name: 'Tactile Pillar Array (Spots)',
    subtitle: 'Uniform soft-robotic sensory pillars (F = 0.0350, k = 0.0650)',
    F: 0.035,
    k: 0.065,
    isoLevel: 0.22,
    invertForCad: false,
    recommendedPrinter: 'fdm',
  },
};

export const DEFAULT_GRAY_SCOTT_COLS = 180;
export const DEFAULT_GRAY_SCOTT_ROWS = 120;
export const DEFAULT_DU = 0.21;
export const DEFAULT_DV = 0.105;
export const DEFAULT_DT = 0.85;
export const DEFAULT_DX = 1.0;

// 9-point isotropic Laplacian weights scaled to h^2 * nabla^2
const W_ORTH = 2 / 3;
const W_DIAG = 1 / 6;
// Anisotropy strength scaling (yields eigenvalue ratio (1 + 0.30*s) : (1 - 0.30*s) while keeping all weights >= 0.10)
const ANISO_ALPHA = 0.45;
const ANISO_EIGEN_GAIN = 0.3;
const CFL_LIMIT = 0.245;
const CFL_TARGET = 0.22;

export interface GrayScottState {
  cols: number;
  rows: number;
  u: Float32Array;
  v: Float32Array;
  uNext: Float32Array;
  vNext: Float32Array;
  anisoX: Float32Array;
  anisoY: Float32Array;
  mE: Float32Array;
  mN: Float32Array;
  mD1: Float32Array;
  mD2: Float32Array;
  params: GrayScottParams;
  stepCount: number;
  seed: number;
  lastSubsteps: number;
  lastCfl: number;
}

export function createGrayScottState(options: {
  cols?: number;
  rows?: number;
  presetId?: GrayScottPresetId;
  params?: Partial<GrayScottParams>;
  seed?: number;
} = {}): GrayScottState {
  const cols = options.cols ?? DEFAULT_GRAY_SCOTT_COLS;
  const rows = options.rows ?? DEFAULT_GRAY_SCOTT_ROWS;
  const preset = GRAY_SCOTT_PRESETS[options.presetId ?? 'coral'];
  const seed = normalizeSeed(options.seed ?? 1207);
  const size = cols * rows;

  const state: GrayScottState = {
    cols,
    rows,
    u: new Float32Array(size),
    v: new Float32Array(size),
    uNext: new Float32Array(size),
    vNext: new Float32Array(size),
    anisoX: new Float32Array(size),
    anisoY: new Float32Array(size),
    mE: new Float32Array(size),
    mN: new Float32Array(size),
    mD1: new Float32Array(size),
    mD2: new Float32Array(size),
    params: {
      F: options.params?.F ?? preset.F,
      k: options.params?.k ?? preset.k,
      Du: options.params?.Du ?? DEFAULT_DU,
      Dv: options.params?.Dv ?? DEFAULT_DV,
      dt: options.params?.dt ?? DEFAULT_DT,
      dx: options.params?.dx ?? DEFAULT_DX,
    },
    stepCount: 0,
    seed,
    lastSubsteps: 1,
    lastCfl: 0,
  };

  seedGrayScott(state, seed);
  return state;
}

export function seedGrayScott(
  state: GrayScottState,
  seed: number = state.seed,
  pattern: 'multi' | 'center' = 'multi',
): void {
  const { cols, rows, u, v } = state;
  state.seed = normalizeSeed(seed);
  state.stepCount = 0;
  const rng = createRandom(state.seed);

  u.fill(1.0);
  v.fill(0.0);

  const stampPatch = (cx: number, cy: number, halfSize: number) => {
    for (let dy = -halfSize; dy <= halfSize; dy++) {
      const r = cy + dy;
      if (r < 1 || r >= rows - 1) continue;
      for (let dx = -halfSize; dx <= halfSize; dx++) {
        const c = cx + dx;
        if (c < 1 || c >= cols - 1) continue;
        const idx = r * cols + c;
        u[idx] = clamp01(0.5 + 0.04 * (rng() * 2 - 1));
        v[idx] = clamp01(0.25 + 0.04 * (rng() * 2 - 1));
      }
    }
  };

  if (pattern === 'center') {
    stampPatch(Math.floor(cols / 2), Math.floor(rows / 2), 6);
    return;
  }

  // Multi-seed constellation across the interior + central ring for fast pattern growth
  const rowCount = 4;
  const colCount = 5;
  const marginX = Math.max(12, Math.floor(cols * 0.15));
  const marginY = Math.max(10, Math.floor(rows * 0.18));
  const spanX = Math.max(1, cols - 2 * marginX);
  const spanY = Math.max(1, rows - 2 * marginY);

  for (let ri = 0; ri < rowCount; ri++) {
    const baseY = marginY + (rowCount > 1 ? (ri / (rowCount - 1)) * spanY : spanY / 2);
    for (let ci = 0; ci < colCount; ci++) {
      const baseX = marginX + (colCount > 1 ? (ci / (colCount - 1)) * spanX : spanX / 2);
      const jitterX = Math.round((rng() * 2 - 1) * Math.min(5, cols * 0.03));
      const jitterY = Math.round((rng() * 2 - 1) * Math.min(4, rows * 0.035));
      stampPatch(Math.round(baseX) + jitterX, Math.round(baseY) + jitterY, 3);
    }
  }

  const cx = cols * 0.5;
  const cy = rows * 0.5;
  const rInner = Math.min(cols, rows) * 0.065;
  const rOuter = Math.min(cols, rows) * 0.11;
  for (let r = 1; r < rows - 1; r++) {
    for (let c = 1; c < cols - 1; c++) {
      const dist = Math.hypot(c - cx, r - cy);
      if (dist >= rInner && dist <= rOuter) {
        const idx = r * cols + c;
        u[idx] = clamp01(0.5 + 0.03 * (rng() * 2 - 1));
        v[idx] = clamp01(0.25 + 0.03 * (rng() * 2 - 1));
      }
    }
  }
}

export function clearAnisotropy(state: GrayScottState): void {
  state.anisoX.fill(0);
  state.anisoY.fill(0);
  state.mE.fill(1);
  state.mN.fill(1);
  state.mD1.fill(1);
  state.mD2.fill(1);
}

export function applyAnisotropyPreset(
  state: GrayScottState,
  preset: AnisotropyPresetId,
  strength = 0.9,
): void {
  const { cols, rows, anisoX, anisoY } = state;
  const s = clamp01(strength);
  if (preset === 'none' || s <= 1e-6) {
    clearAnisotropy(state);
    return;
  }

  const cx = (cols - 1) * 0.5;
  const cy = (rows - 1) * 0.5;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const idx = r * cols + c;
      if (preset === 'horizontal') {
        anisoX[idx] = s;
        anisoY[idx] = 0;
      } else if (preset === 'diagonal') {
        const inv = 1 / Math.SQRT2;
        anisoX[idx] = s * inv;
        anisoY[idx] = s * inv;
      } else if (preset === 'radial') {
        const dx = c - cx;
        const dy = r - cy;
        const len = Math.hypot(dx, dy);
        if (len > 1e-4) {
          anisoX[idx] = (s * dx) / len;
          anisoY[idx] = (s * dy) / len;
        } else {
          anisoX[idx] = 0;
          anisoY[idx] = 0;
        }
      }
    }
  }
}

export function paintMorphogen(
  state: GrayScottState,
  gx: number,
  gy: number,
  radius: number,
  mode: 'seed' | 'erase' = 'seed',
): void {
  const { cols, rows, u, v } = state;
  const rCeil = Math.ceil(radius);
  const c0 = Math.max(0, Math.floor(gx) - rCeil);
  const c1 = Math.min(cols - 1, Math.ceil(gx) + rCeil);
  const r0 = Math.max(0, Math.floor(gy) - rCeil);
  const r1 = Math.min(rows - 1, Math.ceil(gy) + rCeil);
  const rSq = radius * radius;

  for (let r = r0; r <= r1; r++) {
    const dy = r - gy;
    for (let c = c0; c <= c1; c++) {
      const dx = c - gx;
      if (dx * dx + dy * dy > rSq) continue;
      const idx = r * cols + c;
      if (mode === 'seed') {
        u[idx] = 0.5;
        v[idx] = 0.26;
      } else {
        u[idx] = 1.0;
        v[idx] = 0.0;
      }
    }
  }
}

export function paintAnisotropy(
  state: GrayScottState,
  gx: number,
  gy: number,
  vx: number,
  vy: number,
  radius: number,
  strength = 0.95,
): void {
  const len = Math.hypot(vx, vy);
  if (len < 1e-5) return;
  const ux = vx / len;
  const uy = vy / len;
  const targetMag = clamp01(strength);

  const { cols, rows, anisoX, anisoY } = state;
  const rCeil = Math.ceil(radius);
  const c0 = Math.max(0, Math.floor(gx) - rCeil);
  const c1 = Math.min(cols - 1, Math.ceil(gx) + rCeil);
  const r0 = Math.max(0, Math.floor(gy) - rCeil);
  const r1 = Math.min(rows - 1, Math.ceil(gy) + rCeil);
  const sigmaSq = Math.max(1, (radius * 0.6) ** 2);

  for (let r = r0; r <= r1; r++) {
    const dy = r - gy;
    for (let c = c0; c <= c1; c++) {
      const dx = c - gx;
      const d2 = dx * dx + dy * dy;
      if (d2 > radius * radius) continue;
      const w = 0.65 * Math.exp(-d2 / (2 * sigmaSq));
      const idx = r * cols + c;
      const nx = anisoX[idx] * (1 - w) + ux * targetMag * w;
      const ny = anisoY[idx] * (1 - w) + uy * targetMag * w;
      const nLen = Math.hypot(nx, ny);
      if (nLen > 1) {
        anisoX[idx] = nx / nLen;
        anisoY[idx] = ny / nLen;
      } else {
        anisoX[idx] = nx;
        anisoY[idx] = ny;
      }
    }
  }
}

export function maxAnisotropyStrength(state: GrayScottState): number {
  const { anisoX, anisoY } = state;
  let maxSq = 0;
  for (let i = 0; i < anisoX.length; i++) {
    const mSq = anisoX[i] * anisoX[i] + anisoY[i] * anisoY[i];
    if (mSq > maxSq) maxSq = mSq;
  }
  return Math.min(1, Math.sqrt(maxSq));
}

export function computeCflNumber(params: GrayScottParams, maxAniso = 0): number {
  const dMax = Math.max(params.Du, params.Dv) * (1 + ANISO_EIGEN_GAIN * clamp01(maxAniso));
  const dx = Math.max(1e-6, params.dx);
  return (dMax * Math.max(0, params.dt)) / (dx * dx);
}

export function computeSafeSubsteps(params: GrayScottParams, maxAniso = 0): {
  cfl: number;
  substeps: number;
  subDt: number;
  effectiveCfl: number;
} {
  const cfl = computeCflNumber(params, maxAniso);
  if (cfl <= CFL_LIMIT) {
    return { cfl, substeps: 1, subDt: params.dt, effectiveCfl: cfl };
  }
  const substeps = Math.max(2, Math.ceil(cfl / CFL_TARGET));
  const subDt = params.dt / substeps;
  return {
    cfl,
    substeps,
    subDt,
    effectiveCfl: cfl / substeps,
  };
}

function syncAnisotropyMultipliers(state: GrayScottState): number {
  const { anisoX, anisoY, mE, mN, mD1, mD2 } = state;
  let maxS = 0;
  for (let i = 0; i < anisoX.length; i++) {
    const ax = anisoX[i];
    const ay = anisoY[i];
    const sRaw = Math.hypot(ax, ay);
    if (sRaw <= 1e-6) {
      mE[i] = 1;
      mN[i] = 1;
      mD1[i] = 1;
      mD2[i] = 1;
      continue;
    }
    const s = sRaw > 1 ? 1 : sRaw;
    if (s > maxS) maxS = s;
    const dx = ax / sRaw;
    const dy = ay / sRaw;
    const cos2 = dx * dx - dy * dy;
    const sin2 = 2 * dx * dy;
    mE[i] = 1 + ANISO_ALPHA * s * cos2;
    mN[i] = 1 - ANISO_ALPHA * s * cos2;
    mD1[i] = 1 + 2 * ANISO_ALPHA * s * sin2;
    mD2[i] = 1 - 2 * ANISO_ALPHA * s * sin2;
  }
  return maxS;
}

export function stepGrayScott(state: GrayScottState, steps = 1): void {
  const { cols, rows, params, mE, mN, mD1, mD2 } = state;
  const maxAniso = syncAnisotropyMultipliers(state);
  const { cfl, substeps, subDt } = computeSafeSubsteps(params, maxAniso);
  state.lastSubsteps = substeps;
  state.lastCfl = cfl / substeps;

  const invDx2 = 1 / (Math.max(1e-6, params.dx) * Math.max(1e-6, params.dx));
  const F = params.F;
  const FPlusK = params.F + params.k;
  const Du = params.Du;
  const Dv = params.Dv;
  const totalSubsteps = Math.max(0, steps) * substeps;
  const hasAniso = maxAniso > 1e-6;

  for (let iter = 0; iter < totalSubsteps; iter++) {
    const u = state.u;
    const v = state.v;
    const uNext = state.uNext;
    const vNext = state.vNext;

    for (let r = 0; r < rows; r++) {
      const rm = r > 0 ? r - 1 : 0;
      const rp = r + 1 < rows ? r + 1 : rows - 1;
      const rowOff = r * cols;
      const rmOff = rm * cols;
      const rpOff = rp * cols;

      for (let c = 0; c < cols; c++) {
        const cm = c > 0 ? c - 1 : 0;
        const cp = c + 1 < cols ? c + 1 : cols - 1;

        const p = rowOff + c;
        const qW = rowOff + cm;
        const qE = rowOff + cp;
        const qN = rmOff + c;
        const qS = rpOff + c;
        const qNW = rmOff + cm;
        const qSE = rpOff + cp;
        const qNE = rmOff + cp;
        const qSW = rpOff + cm;

        const up = u[p];
        const vp = v[p];

        let lapU: number;
        let lapV: number;

        if (!hasAniso) {
          lapU =
            W_ORTH * (u[qW] + u[qE] + u[qN] + u[qS] - 4 * up) +
            W_DIAG * (u[qNW] + u[qSE] + u[qNE] + u[qSW] - 4 * up);
          lapV =
            W_ORTH * (v[qW] + v[qE] + v[qN] + v[qS] - 4 * vp) +
            W_DIAG * (v[qNW] + v[qSE] + v[qNE] + v[qSW] - 4 * vp);
        } else {
          const meP = mE[p];
          const mnP = mN[p];
          const md1P = mD1[p];
          const md2P = mD2[p];

          const gW = 0.5 * (meP + mE[qW]) * W_ORTH;
          const gE = 0.5 * (meP + mE[qE]) * W_ORTH;
          const gN = 0.5 * (mnP + mN[qN]) * W_ORTH;
          const gS = 0.5 * (mnP + mN[qS]) * W_ORTH;
          const gNW = 0.5 * (md1P + mD1[qNW]) * W_DIAG;
          const gSE = 0.5 * (md1P + mD1[qSE]) * W_DIAG;
          const gNE = 0.5 * (md2P + mD2[qNE]) * W_DIAG;
          const gSW = 0.5 * (md2P + mD2[qSW]) * W_DIAG;

          lapU =
            gW * (u[qW] - up) +
            gE * (u[qE] - up) +
            gN * (u[qN] - up) +
            gS * (u[qS] - up) +
            gNW * (u[qNW] - up) +
            gSE * (u[qSE] - up) +
            gNE * (u[qNE] - up) +
            gSW * (u[qSW] - up);

          lapV =
            gW * (v[qW] - vp) +
            gE * (v[qE] - vp) +
            gN * (v[qN] - vp) +
            gS * (v[qS] - vp) +
            gNW * (v[qNW] - vp) +
            gSE * (v[qSE] - vp) +
            gNE * (v[qNE] - vp) +
            gSW * (v[qSW] - vp);
        }

        const uvv = up * vp * vp;
        const du = Du * lapU * invDx2 - uvv + F * (1 - up);
        const dv = Dv * lapV * invDx2 + uvv - FPlusK * vp;

        uNext[p] = clamp01(up + subDt * du);
        vNext[p] = clamp01(vp + subDt * dv);
      }
    }

    state.u = uNext;
    state.v = vNext;
    state.uNext = u;
    state.vNext = v;
  }

  state.stepCount += Math.max(0, steps);
}

export function verifyGrayScottBounds(state: GrayScottState): {
  finite: boolean;
  inBounds: boolean;
  uMin: number;
  uMax: number;
  vMin: number;
  vMax: number;
} {
  let finite = true;
  let inBounds = true;
  let uMin = Number.POSITIVE_INFINITY;
  let uMax = Number.NEGATIVE_INFINITY;
  let vMin = Number.POSITIVE_INFINITY;
  let vMax = Number.NEGATIVE_INFINITY;

  for (let i = 0; i < state.u.length; i++) {
    const uVal = state.u[i];
    const vVal = state.v[i];
    if (!Number.isFinite(uVal) || !Number.isFinite(vVal)) {
      finite = false;
      continue;
    }
    if (uVal < 0 || uVal > 1 || vVal < 0 || vVal > 1) {
      inBounds = false;
    }
    if (uVal < uMin) uMin = uVal;
    if (uVal > uMax) uMax = uVal;
    if (vVal < vMin) vMin = vVal;
    if (vVal > vMax) vMax = vVal;
  }

  return { finite, inBounds, uMin, uMax, vMin, vMax };
}

function clamp01(x: number): number {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  return x;
}
