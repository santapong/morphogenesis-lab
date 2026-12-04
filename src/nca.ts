import { createRandom, normalizeSeed } from './random';
import targetRingJson from './weights/target-ring.json';
import softGripperJson from './weights/soft-gripper.json';
import porousPatchJson from './weights/porous-patch.json';

export type NcaPackId = 'target-ring' | 'soft-gripper' | 'porous-patch';

export interface NcaPackJson {
  id: string;
  name: string;
  description: string;
  gridSize: number;
  channels: number;
  hiddenDim: number;
  fireRate: number;
  aliveAlpha: number;
  seedPos: number[];
  w1: number[];
  b1: number[];
  w2: number[];
  b2: number[];
  targetRgbaBase64: string;
  trainingMeta: {
    seed: number;
    steps: number;
    preL2: number;
    cut35L2: number;
    rec120L2: number;
    cut35RecoveryPct: number;
  };
}

export interface NcaWeights {
  id: NcaPackId;
  name: string;
  description: string;
  gridSize: number;
  channels: number;
  hiddenDim: number;
  fireRate: number;
  aliveAlpha: number;
  seedPos: [number, number];
  w1: Float32Array;
  b1: Float32Array;
  w2: Float32Array;
  b2: Float32Array;
  targetRgba: Float32Array; // interleaved [H * W * 4] in [0, 1]
  targetAliveCount: number;
  trainingMeta: NcaPackJson['trainingMeta'];
}

export interface NcaCutInfo {
  cutTick: number;
  cutL2: number;
  erasedFraction: number;
  erasedCells: number;
}

export interface NcaState {
  packId: NcaPackId;
  gridSize: number;
  channels: number;
  cells: Float32Array; // interleaved [H * W * channels]
  nextCells: Float32Array;
  sobelMag: Float32Array; // [H * W] Sobel |grad alpha|
  fireRate: number;
  aliveAlpha: number;
  tick: number;
  seed: number;
  rng: () => number;
  lastCutInfo: NcaCutInfo | null;
  l2History: number[];
  // Pre-allocated zero-GC scratch buffers
  percBuf: Float32Array;
  hiddenBuf: Float32Array;
  preAliveBuf: Uint8Array;
  postAliveBuf: Uint8Array;
}

export interface NcaMetrics {
  l2Error: number;
  rmse: number;
  aliveCells: number;
  targetAliveCells: number;
  cutL2: number | null;
  recoveryPct: number | null;
  erasedFraction: number | null;
}

function decodeTargetRgba(base64: string, gridSize: number): {
  rgba: Float32Array;
  aliveCount: number;
} {
  const binary = atob(base64);
  const expected = gridSize * gridSize * 4;
  const rgba = new Float32Array(expected);
  const len = Math.min(expected, binary.length);
  let aliveCount = 0;

  for (let i = 0; i < len; i++) {
    const val = binary.charCodeAt(i) / 255.0;
    rgba[i] = val;
    if ((i & 3) === 3 && val > 0.1) {
      aliveCount++;
    }
  }
  return { rgba, aliveCount };
}

function compileWeights(pack: NcaPackJson, id: NcaPackId): NcaWeights {
  const { rgba, aliveCount } = decodeTargetRgba(pack.targetRgbaBase64, pack.gridSize);
  const sx = pack.seedPos?.[0] ?? Math.floor(pack.gridSize / 2);
  const sy = pack.seedPos?.[1] ?? Math.floor(pack.gridSize / 2);

  return {
    id,
    name: pack.name,
    description: pack.description,
    gridSize: pack.gridSize,
    channels: pack.channels,
    hiddenDim: pack.hiddenDim,
    fireRate: pack.fireRate,
    aliveAlpha: pack.aliveAlpha,
    seedPos: [sx, sy],
    w1: Float32Array.from(pack.w1),
    b1: Float32Array.from(pack.b1),
    w2: Float32Array.from(pack.w2),
    b2: Float32Array.from(pack.b2),
    targetRgba: rgba,
    targetAliveCount: aliveCount,
    trainingMeta: pack.trainingMeta,
  };
}

export const NCA_PACKS: Record<NcaPackId, NcaWeights> = {
  'target-ring': compileWeights(targetRingJson as NcaPackJson, 'target-ring'),
  'soft-gripper': compileWeights(softGripperJson as NcaPackJson, 'soft-gripper'),
  'porous-patch': compileWeights(porousPatchJson as NcaPackJson, 'porous-patch'),
};

export function createNcaState(
  packId: NcaPackId = 'target-ring',
  seed = 1207,
): NcaState {
  const weights = NCA_PACKS[packId];
  const n = weights.gridSize;
  const ch = weights.channels;
  const totalCells = n * n;

  const state: NcaState = {
    packId,
    gridSize: n,
    channels: ch,
    cells: new Float32Array(totalCells * ch),
    nextCells: new Float32Array(totalCells * ch),
    sobelMag: new Float32Array(totalCells),
    fireRate: weights.fireRate,
    aliveAlpha: weights.aliveAlpha,
    tick: 0,
    seed: normalizeSeed(seed),
    rng: createRandom(seed),
    lastCutInfo: null,
    l2History: [],
    percBuf: new Float32Array(ch * 3),
    hiddenBuf: new Float32Array(weights.hiddenDim),
    preAliveBuf: new Uint8Array(totalCells),
    postAliveBuf: new Uint8Array(totalCells),
  };

  resetNcaState(state, weights, seed);
  return state;
}

export function resetNcaState(
  state: NcaState,
  weights: NcaWeights = NCA_PACKS[state.packId],
  seed: number = state.seed,
): void {
  state.packId = weights.id;
  state.seed = normalizeSeed(seed);
  state.rng = createRandom(state.seed);
  state.tick = 0;
  state.lastCutInfo = null;
  state.l2History = [];
  state.cells.fill(0);
  state.nextCells.fill(0);
  state.sobelMag.fill(0);

  const n = weights.gridSize;
  const ch = weights.channels;
  const [sx, sy] = weights.seedPos;
  const cx = Math.max(0, Math.min(n - 1, Math.round(sx)));
  const cy = Math.max(0, Math.min(n - 1, Math.round(sy)));
  const base = (cy * n + cx) * ch;
  for (let c = 3; c < ch; c++) {
    state.cells[base + c] = 1.0;
  }

  state.l2History.push(computeNcaL2Error(state, weights));
}

function computeAliveMask(
  cells: Float32Array,
  n: number,
  ch: number,
  aliveAlpha: number,
  out: Uint8Array,
): void {
  for (let r = 0; r < n; r++) {
    const r0 = r > 0 ? r - 1 : 0;
    const r1 = r + 1 < n ? r + 1 : n - 1;
    for (let c = 0; c < n; c++) {
      const c0 = c > 0 ? c - 1 : 0;
      const c1 = c + 1 < n ? c + 1 : n - 1;
      let maxA = 0;
      for (let rr = r0; rr <= r1; rr++) {
        const rowOff = rr * n;
        for (let cc = c0; cc <= c1; cc++) {
          const a = cells[(rowOff + cc) * ch + 3];
          if (a > maxA) maxA = a;
        }
      }
      out[r * n + c] = maxA > aliveAlpha ? 1 : 0;
    }
  }
}

/**
 * Execute `steps` stochastic asynchronous NCA forward passes (48 -> 64 -> 16 MLP)
 * with Sobel-X/Sobel-Y local perception and 3x3 alive masking.
 */
export function stepNca(
  state: NcaState,
  weights: NcaWeights = NCA_PACKS[state.packId],
  steps = 1,
): void {
  const n = state.gridSize;
  const ch = state.channels;
  const hid = weights.hiddenDim;
  const percDim = ch * 3;

  const { w1, b1, w2, b2 } = weights;
  const { percBuf, hiddenBuf, preAliveBuf, postAliveBuf, sobelMag } = state;

  for (let iter = 0; iter < steps; iter++) {
    const cells = state.cells;
    const nextCells = state.nextCells;

    computeAliveMask(cells, n, ch, state.aliveAlpha, preAliveBuf);
    nextCells.fill(0);
    sobelMag.fill(0);

    for (let r = 0; r < n; r++) {
      const rm = r - 1;
      const rp = r + 1;

      for (let c = 0; c < n; c++) {
        const cellIdx = r * n + c;
        if (preAliveBuf[cellIdx] === 0) continue;

        const base = cellIdx * ch;
        const cm = c - 1;
        const cp = c + 1;

        const idxTL = rm >= 0 && cm >= 0 ? (rm * n + cm) * ch : -1;
        const idxT = rm >= 0 ? (rm * n + c) * ch : -1;
        const idxTR = rm >= 0 && cp < n ? (rm * n + cp) * ch : -1;
        const idxL = cm >= 0 ? (r * n + cm) * ch : -1;
        const idxR = cp < n ? (r * n + cp) * ch : -1;
        const idxBL = rp < n && cm >= 0 ? (rp * n + cm) * ch : -1;
        const idxB = rp < n ? (rp * n + c) * ch : -1;
        const idxBR = rp < n && cp < n ? (rp * n + cp) * ch : -1;

        // Alpha Sobel magnitude for live wound-edge visualization
        const aTL = idxTL >= 0 ? cells[idxTL + 3] : 0;
        const aT = idxT >= 0 ? cells[idxT + 3] : 0;
        const aTR = idxTR >= 0 ? cells[idxTR + 3] : 0;
        const aL = idxL >= 0 ? cells[idxL + 3] : 0;
        const aR = idxR >= 0 ? cells[idxR + 3] : 0;
        const aBL = idxBL >= 0 ? cells[idxBL + 3] : 0;
        const aB = idxB >= 0 ? cells[idxB + 3] : 0;
        const aBR = idxBR >= 0 ? cells[idxBR + 3] : 0;

        const sxAlpha = (-aTL + aTR - 2 * aL + 2 * aR - aBL + aBR) * 0.125;
        const syAlpha = (-aTL - 2 * aT - aTR + aBL + 2 * aB + aBR) * 0.125;
        sobelMag[cellIdx] = Math.hypot(sxAlpha, syAlpha);

        const fire = state.rng() < state.fireRate;
        if (!fire) {
          for (let k = 0; k < ch; k++) {
            nextCells[base + k] = cells[base + k];
          }
          continue;
        }

        // Build 48-dim perception vector [id(0..15), sx(0..15), sy(0..15)]
        for (let k = 0; k < ch; k++) {
          const vTL = idxTL >= 0 ? cells[idxTL + k] : 0;
          const vT = idxT >= 0 ? cells[idxT + k] : 0;
          const vTR = idxTR >= 0 ? cells[idxTR + k] : 0;
          const vL = idxL >= 0 ? cells[idxL + k] : 0;
          const vR = idxR >= 0 ? cells[idxR + k] : 0;
          const vBL = idxBL >= 0 ? cells[idxBL + k] : 0;
          const vB = idxB >= 0 ? cells[idxB + k] : 0;
          const vBR = idxBR >= 0 ? cells[idxBR + k] : 0;

          percBuf[k] = cells[base + k];
          percBuf[ch + k] = (-vTL + vTR - 2 * vL + 2 * vR - vBL + vBR) * 0.125;
          percBuf[2 * ch + k] = (-vTL - 2 * vT - vTR + vBL + 2 * vB + vBR) * 0.125;
        }

        // Hidden layer: h = ReLU(W1 * perc + b1)
        for (let j = 0; j < hid; j++) {
          let sum = b1[j];
          const rowOff = j * percDim;
          for (let k = 0; k < percDim; k++) {
            sum += w1[rowOff + k] * percBuf[k];
          }
          hiddenBuf[j] = sum > 0 ? sum : 0;
        }

        // Output layer: s_{t+1} = s_t + W2 * h + b2
        for (let outC = 0; outC < ch; outC++) {
          let delta = b2[outC];
          const rowOff = outC * hid;
          for (let j = 0; j < hid; j++) {
            delta += w2[rowOff + j] * hiddenBuf[j];
          }
          nextCells[base + outC] = cells[base + outC] + delta;
        }
      }
    }

    computeAliveMask(nextCells, n, ch, state.aliveAlpha, postAliveBuf);
    const total = n * n;
    for (let i = 0; i < total; i++) {
      if (preAliveBuf[i] === 0 || postAliveBuf[i] === 0) {
        const base = i * ch;
        for (let k = 0; k < ch; k++) {
          nextCells[base + k] = 0;
        }
      }
    }

    state.cells = nextCells;
    state.nextCells = cells;
    state.tick++;

    const l2 = computeNcaL2Error(state, weights);
    state.l2History.push(l2);
    if (state.l2History.length > 260) {
      state.l2History.shift();
    }
  }
}

export function computeNcaL2Error(
  state: NcaState,
  weights: NcaWeights = NCA_PACKS[state.packId],
): number {
  const n = state.gridSize;
  const ch = state.channels;
  const cells = state.cells;
  const target = weights.targetRgba;
  const total = n * n;
  let sumSq = 0;

  for (let i = 0; i < total; i++) {
    const cOff = i * ch;
    const tOff = i * 4;
    for (let c = 0; c < 4; c++) {
      const diff = cells[cOff + c] - target[tOff + c];
      sumSq += diff * diff;
    }
  }
  return Math.sqrt(sumSq);
}

export function computeNcaMetrics(
  state: NcaState,
  weights: NcaWeights = NCA_PACKS[state.packId],
): NcaMetrics {
  const n = state.gridSize;
  const ch = state.channels;
  const total = n * n;
  let aliveCells = 0;
  for (let i = 0; i < total; i++) {
    if (state.cells[i * ch + 3] > state.aliveAlpha) {
      aliveCells++;
    }
  }

  const l2Error = computeNcaL2Error(state, weights);
  const rmse = l2Error / Math.sqrt(total * 4);
  const cutL2 = state.lastCutInfo ? state.lastCutInfo.cutL2 : null;
  const recoveryPct =
    cutL2 !== null && cutL2 > 1e-8 ? (1 - l2Error / cutL2) * 100 : null;

  return {
    l2Error,
    rmse,
    aliveCells,
    targetAliveCells: weights.targetAliveCount,
    cutL2,
    recoveryPct,
    erasedFraction: state.lastCutInfo ? state.lastCutInfo.erasedFraction : null,
  };
}

export function applyScalpelCircle(
  state: NcaState,
  weights: NcaWeights,
  cxGrid: number,
  cyGrid: number,
  radiusGrid: number,
): number {
  const n = state.gridSize;
  const ch = state.channels;
  const rSq = radiusGrid * radiusGrid;

  let aliveBefore = 0;
  let erasedAlive = 0;

  for (let r = 0; r < n; r++) {
    const dy = r - cyGrid;
    for (let c = 0; c < n; c++) {
      const idx = r * n + c;
      const base = idx * ch;
      const wasAlive = state.cells[base + 3] > state.aliveAlpha;
      if (wasAlive) aliveBefore++;

      const dx = c - cxGrid;
      if (dx * dx + dy * dy <= rSq) {
        if (wasAlive) erasedAlive++;
        for (let k = 0; k < ch; k++) {
          state.cells[base + k] = 0;
        }
        state.sobelMag[idx] = 0;
      }
    }
  }

  if (erasedAlive > 0) {
    const cutL2 = computeNcaL2Error(state, weights);
    const erasedFraction = aliveBefore > 0 ? erasedAlive / aliveBefore : 0;
    state.lastCutInfo = {
      cutTick: state.tick,
      cutL2,
      erasedFraction,
      erasedCells: erasedAlive,
    };
    state.l2History.push(cutL2);
  }
  return erasedAlive;
}

export function applyScalpelFractionCut(
  state: NcaState,
  weights: NcaWeights = NCA_PACKS[state.packId],
  targetFraction = 0.35,
  mode: 'right-half' | 'left-half' | 'bottom-half' = 'right-half',
): NcaCutInfo {
  const n = state.gridSize;
  const ch = state.channels;
  const aliveCells: { idx: number; r: number; c: number }[] = [];

  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      const idx = r * n + c;
      if (state.cells[idx * ch + 3] > state.aliveAlpha) {
        aliveCells.push({ idx, r, c });
      }
    }
  }

  if (aliveCells.length === 0) {
    const cutL2 = computeNcaL2Error(state, weights);
    const info: NcaCutInfo = {
      cutTick: state.tick,
      cutL2,
      erasedFraction: 0,
      erasedCells: 0,
    };
    state.lastCutInfo = info;
    return info;
  }

  if (mode === 'right-half') {
    aliveCells.sort((a, b) => b.c - a.c || a.r - b.r);
  } else if (mode === 'left-half') {
    aliveCells.sort((a, b) => a.c - b.c || a.r - b.r);
  } else {
    aliveCells.sort((a, b) => b.r - a.r || a.c - b.c);
  }

  const cutCount = Math.max(
    1,
    Math.min(aliveCells.length - 1, Math.round(aliveCells.length * targetFraction)),
  );
  for (let i = 0; i < cutCount; i++) {
    const base = aliveCells[i].idx * ch;
    for (let k = 0; k < ch; k++) {
      state.cells[base + k] = 0;
    }
    state.sobelMag[aliveCells[i].idx] = 0;
  }

  const cutL2 = computeNcaL2Error(state, weights);
  const info: NcaCutInfo = {
    cutTick: state.tick,
    cutL2,
    erasedFraction: cutCount / aliveCells.length,
    erasedCells: cutCount,
  };
  state.lastCutInfo = info;
  state.l2History.push(cutL2);
  return info;
}

export function extractNcaAlphaField(state: NcaState): Float32Array {
  const total = state.gridSize * state.gridSize;
  const ch = state.channels;
  const out = new Float32Array(total);
  for (let i = 0; i < total; i++) {
    const a = state.cells[i * ch + 3];
    out[i] = a <= 0 ? 0 : a >= 1 ? 1 : a;
  }
  return out;
}

export function verifyNcaBounds(state: NcaState): { finite: boolean; maxAbs: number } {
  let finite = true;
  let maxAbs = 0;
  for (let i = 0; i < state.cells.length; i++) {
    const v = state.cells[i];
    if (!Number.isFinite(v)) {
      finite = false;
    } else {
      const a = Math.abs(v);
      if (a > maxAbs) maxAbs = a;
    }
  }
  return { finite, maxAbs };
}
