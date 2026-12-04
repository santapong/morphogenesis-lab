import type { GrayScottPreset, GrayScottState } from './grayscott';
import type { ContourLoop, FabricationMetrics } from './marching-squares';
import type { NcaState, NcaWeights } from './nca';
import type { SwarmGncaState } from './swarm-gnca';
import { computeSwarmEdges } from './swarm-gnca';

export type GrayScottPalette = 'bio' | 'thermal' | 'blueprint';

export interface GrayScottViewOptions {
  palette: GrayScottPalette;
  invert: boolean;
  showContours: boolean;
  showAnisotropy: boolean;
  showIslands: boolean;
  showThinWalls: boolean;
  printerMinWallMm: number;
  plateWidthMm: number;
  plateHeightMm: number;
  cursor?: { xPx: number; yPx: number; radiusPx: number; mode: string } | null;
}

export type NcaChannelView = 'rgba' | 'sobel' | 'hidden';

export interface NcaViewOptions {
  channelView: NcaChannelView;
  showContours: boolean;
  showTargetInset: boolean;
  plateWidthMm: number;
  plateHeightMm: number;
  cursor?: { xPx: number; yPx: number; radiusPx: number; active: boolean } | null;
}

export interface SwarmViewOptions {
  showCommGraph: boolean;
  showMorphogen: boolean;
  showGuides: boolean;
  hoverIndex: number | null;
  cursor?: { xPx: number; yPx: number; radiusPx: number; mode: string } | null;
}

export const PHASE_F_MIN = 0.01;
export const PHASE_F_MAX = 0.08;
export const PHASE_K_MIN = 0.045;
export const PHASE_K_MAX = 0.072;

let gsOffscreen: HTMLCanvasElement | null = null;
let gsImageData: ImageData | null = null;
let ncaOffscreen: HTMLCanvasElement | null = null;
let ncaImageData: ImageData | null = null;
let targetOffscreen: HTMLCanvasElement | null = null;
let targetImageData: ImageData | null = null;

function ensureScratchCanvas(
  existing: HTMLCanvasElement | null,
  w: number,
  h: number,
): HTMLCanvasElement {
  if (existing && existing.width === w && existing.height === h) return existing;
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  return c;
}

function clampByte(v: number): number {
  if (v <= 0) return 0;
  if (v >= 255) return 255;
  return Math.round(v);
}

function colorMapGrayScott(
  val: number,
  palette: GrayScottPalette,
): [number, number, number] {
  const t = Math.max(0, Math.min(1, val * 2.15));
  if (palette === 'bio') {
    // Obsidian background -> deep emerald -> glowing bio-lime bone scaffold
    if (t < 0.35) {
      const s = t / 0.35;
      return [
        clampByte(10 + s * 14),
        clampByte(14 + s * 46),
        clampByte(18 + s * 28),
      ];
    }
    const s = (t - 0.35) / 0.65;
    return [
      clampByte(24 + s * 146),
      clampByte(60 + s * 176),
      clampByte(46 + s * 74),
    ];
  }
  if (palette === 'thermal') {
    // Deep indigo -> teal -> amber -> incandescent ivory
    if (t < 0.4) {
      const s = t / 0.4;
      return [
        clampByte(10 + s * 28),
        clampByte(14 + s * 98),
        clampByte(26 + s * 124),
      ];
    }
    const s = (t - 0.4) / 0.6;
    return [
      clampByte(38 + s * 212),
      clampByte(112 + s * 124),
      clampByte(150 - s * 80),
    ];
  }
  // Blueprint CAD: dark navy -> sky cyan -> crisp white wall
  if (t < 0.45) {
    const s = t / 0.45;
    return [
      clampByte(9 + s * 18),
      clampByte(17 + s * 78),
      clampByte(34 + s * 116),
    ];
  }
  const s = (t - 0.45) / 0.55;
  return [
    clampByte(27 + s * 208),
    clampByte(95 + s * 150),
    clampByte(150 + s * 102),
  ];
}

export function renderGrayScott(
  ctx: CanvasRenderingContext2D,
  state: GrayScottState,
  contours: ContourLoop[],
  metrics: FabricationMetrics,
  opts: GrayScottViewOptions,
): void {
  const width = ctx.canvas.width;
  const height = ctx.canvas.height;
  const { cols, rows, v, anisoX, anisoY } = state;

  gsOffscreen = ensureScratchCanvas(gsOffscreen, cols, rows);
  const offCtx = gsOffscreen.getContext('2d');
  if (!offCtx) return;
  if (!gsImageData || gsImageData.width !== cols || gsImageData.height !== rows) {
    gsImageData = offCtx.createImageData(cols, rows);
  }
  const data = gsImageData.data;

  for (let i = 0; i < cols * rows; i++) {
    const raw = opts.invert ? 1 - v[i] : v[i];
    let [r, g, b] = colorMapGrayScott(raw, opts.palette);

    const compId = metrics.componentIds[i];
    if (opts.showIslands && compId > 0 && compId !== metrics.largestComponentId) {
      r = clampByte(r * 0.35 + 244 * 0.65);
      g = clampByte(g * 0.35 + 63 * 0.65);
      b = clampByte(b * 0.35 + 94 * 0.65);
    } else if (
      opts.showThinWalls &&
      metrics.skeletonMask[i] > 0 &&
      metrics.wallThicknessGridMm[i] < opts.printerMinWallMm
    ) {
      r = 245;
      g = 158;
      b = 11;
    }

    const p = i * 4;
    data[p] = r;
    data[p + 1] = g;
    data[p + 2] = b;
    data[p + 3] = 255;
  }

  offCtx.putImageData(gsImageData, 0, 0);

  ctx.save();
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(gsOffscreen, 0, 0, width, height);

  // Subtle mm engineering grid (every 10 mm)
  const pxPerMmX = width / opts.plateWidthMm;
  const pxPerMmY = height / opts.plateHeightMm;
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.05)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let mm = 10; mm < opts.plateWidthMm; mm += 10) {
    const x = Math.round(mm * pxPerMmX) + 0.5;
    ctx.moveTo(x, 0);
    ctx.lineTo(x, height);
  }
  for (let mm = 10; mm < opts.plateHeightMm; mm += 10) {
    const y = Math.round(mm * pxPerMmY) + 0.5;
    ctx.moveTo(0, y);
    ctx.lineTo(width, y);
  }
  ctx.stroke();

  // Marching Squares Bio-CAD iso-contours
  if (opts.showContours && contours.length > 0) {
    for (const loop of contours) {
      if (loop.points.length < 3) continue;
      ctx.beginPath();
      ctx.moveTo(loop.points[0].x * pxPerMmX, loop.points[0].y * pxPerMmY);
      for (let i = 1; i < loop.points.length; i++) {
        ctx.lineTo(loop.points[i].x * pxPerMmX, loop.points[i].y * pxPerMmY);
      }
      ctx.closePath();
      ctx.strokeStyle = loop.isHole
        ? 'rgba(245, 158, 11, 0.78)'
        : 'rgba(56, 189, 248, 0.85)';
      ctx.lineWidth = loop.isHole ? 1.15 : 1.45;
      ctx.stroke();
    }
  }

  // Directional Anisotropy Stress Tensor Quiver Field
  if (opts.showAnisotropy) {
    const stepC = 6;
    const stepR = 6;
    const cellPxW = width / cols;
    const cellPxH = height / rows;

    ctx.strokeStyle = 'rgba(56, 189, 248, 0.72)';
    ctx.fillStyle = 'rgba(56, 189, 248, 0.72)';
    ctx.lineWidth = 1.25;

    for (let r = 3; r < rows; r += stepR) {
      for (let c = 3; c < cols; c += stepC) {
        const idx = r * cols + c;
        const ax = anisoX[idx];
        const ay = anisoY[idx];
        const mag = Math.hypot(ax, ay);
        if (mag < 0.08) continue;

        const cx = (c + 0.5) * cellPxW;
        const cy = (r + 0.5) * cellPxH;
        const len = 7 + 8 * Math.min(1, mag);
        const ux = ax / mag;
        const uy = ay / mag;
        const x1 = cx - ux * len * 0.5;
        const y1 = cy - uy * len * 0.5;
        const x2 = cx + ux * len * 0.5;
        const y2 = cy + uy * len * 0.5;

        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        ctx.stroke();

        // Small arrowhead
        const head = 3.6;
        ctx.beginPath();
        ctx.moveTo(x2, y2);
        ctx.lineTo(x2 - ux * head + uy * head * 0.55, y2 - uy * head - ux * head * 0.55);
        ctx.lineTo(x2 - ux * head - uy * head * 0.55, y2 - uy * head + ux * head * 0.55);
        ctx.closePath();
        ctx.fill();
      }
    }
  }

  // Interactive brush cursor
  if (opts.cursor) {
    const { xPx, yPx, radiusPx, mode } = opts.cursor;
    ctx.beginPath();
    ctx.arc(xPx, yPx, radiusPx, 0, Math.PI * 2);
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle =
      mode === 'erase'
        ? '#f43f5e'
        : mode === 'anisotropy'
          ? '#38bdf8'
          : '#a3e66f';
    ctx.lineWidth = 1.5;
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // Scale bar (10 mm) bottom-left
  drawScaleBar(ctx, 18, height - 18, 10 * pxPerMmX, '10 mm');
  ctx.restore();
}

export function renderPhaseDiagram(
  ctx: CanvasRenderingContext2D,
  currentF: number,
  currentK: number,
  presets: Record<string, GrayScottPreset>,
): void {
  const w = ctx.canvas.width;
  const h = ctx.canvas.height;

  ctx.save();
  ctx.clearRect(0, 0, w, h);

  // Subtle morphospace landscape backdrop
  const grad = ctx.createLinearGradient(0, h, w, 0);
  grad.addColorStop(0, '#0b1017');
  grad.addColorStop(0.45, '#10201d');
  grad.addColorStop(0.75, '#17291b');
  grad.addColorStop(1, '#101418');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, w, h);

  // Approximate Pearson active morphogenesis stability corridor curve (k vs F)
  ctx.beginPath();
  for (let px = 0; px <= w; px += 4) {
    const f = PHASE_F_MIN + (px / w) * (PHASE_F_MAX - PHASE_F_MIN);
    const kMid = 0.044 + 0.52 * Math.sqrt(Math.max(0, f - 0.004)) - 0.45 * f;
    const py = h - ((kMid - PHASE_K_MIN) / (PHASE_K_MAX - PHASE_K_MIN)) * h;
    if (px === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.strokeStyle = 'rgba(163, 230, 111, 0.28)';
  ctx.lineWidth = 14;
  ctx.lineCap = 'round';
  ctx.stroke();
  ctx.strokeStyle = 'rgba(163, 230, 111, 0.55)';
  ctx.lineWidth = 1.4;
  ctx.stroke();

  // Grid lines
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.07)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let i = 1; i < 4; i++) {
    const gx = (w * i) / 4;
    const gy = (h * i) / 4;
    ctx.moveTo(gx, 0);
    ctx.lineTo(gx, h);
    ctx.moveTo(0, gy);
    ctx.lineTo(w, gy);
  }
  ctx.stroke();

  const toX = (f: number) => ((f - PHASE_F_MIN) / (PHASE_F_MAX - PHASE_F_MIN)) * w;
  const toY = (k: number) => h - ((k - PHASE_K_MIN) / (PHASE_K_MAX - PHASE_K_MIN)) * h;

  // Preset pins
  ctx.font = '10px ui-monospace, SFMono-Regular, Menlo, monospace';
  for (const preset of Object.values(presets)) {
    const x = toX(preset.F);
    const y = toY(preset.k);
    ctx.beginPath();
    ctx.arc(x, y, 4, 0, Math.PI * 2);
    ctx.fillStyle = '#38bdf8';
    ctx.fill();
    ctx.strokeStyle = '#07090c';
    ctx.lineWidth = 1.2;
    ctx.stroke();

    const shortLabel = preset.id.charAt(0).toUpperCase() + preset.id.slice(1);
    const tx = x > w - 58 ? x - 48 : x + 6;
    const ty = y < 14 ? y + 11 : y - 4;
    ctx.fillStyle = 'rgba(226, 232, 240, 0.85)';
    ctx.fillText(shortLabel, tx, ty);
  }

  // Current (F, k) crosshair
  const cx = Math.max(2, Math.min(w - 2, toX(currentF)));
  const cy = Math.max(2, Math.min(h - 2, toY(currentK)));
  ctx.strokeStyle = 'rgba(163, 230, 111, 0.55)';
  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.moveTo(cx, 0);
  ctx.lineTo(cx, h);
  ctx.moveTo(0, cy);
  ctx.lineTo(w, cy);
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.beginPath();
  ctx.arc(cx, cy, 5.5, 0, Math.PI * 2);
  ctx.fillStyle = '#a3e66f';
  ctx.fill();
  ctx.strokeStyle = '#07090c';
  ctx.lineWidth = 1.5;
  ctx.stroke();

  // Axis labels
  ctx.fillStyle = 'rgba(148, 163, 184, 0.85)';
  ctx.fillText('F (feed)', 6, h - 6);
  ctx.fillText('k (kill)', 6, 12);
  ctx.restore();
}

export function getNcaReticleRect(
  canvasW: number,
  canvasH: number,
): { x0: number; y0: number; size: number } {
  const size = Math.min(canvasW - 80, canvasH - 56);
  return {
    x0: Math.round((canvasW - size) * 0.5),
    y0: Math.round((canvasH - size) * 0.5),
    size: Math.round(size),
  };
}

export function renderNca(
  ctx: CanvasRenderingContext2D,
  state: NcaState,
  weights: NcaWeights,
  contours: ContourLoop[],
  opts: NcaViewOptions,
): void {
  const width = ctx.canvas.width;
  const height = ctx.canvas.height;
  const n = state.gridSize;
  const ch = state.channels;

  ctx.save();
  ctx.fillStyle = '#090d11';
  ctx.fillRect(0, 0, width, height);

  // Subtle lab reticle background
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.04)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let x = 30; x < width; x += 30) {
    ctx.moveTo(x, 0);
    ctx.lineTo(x, height);
  }
  for (let y = 30; y < height; y += 30) {
    ctx.moveTo(0, y);
    ctx.lineTo(width, y);
  }
  ctx.stroke();

  const rect = getNcaReticleRect(width, height);
  ctx.fillStyle = '#0d1318';
  ctx.fillRect(rect.x0, rect.y0, rect.size, rect.size);
  ctx.strokeStyle = '#25313a';
  ctx.lineWidth = 1.5;
  ctx.strokeRect(rect.x0 - 0.5, rect.y0 - 0.5, rect.size + 1, rect.size + 1);

  ncaOffscreen = ensureScratchCanvas(ncaOffscreen, n, n);
  const offCtx = ncaOffscreen.getContext('2d');
  if (!offCtx) {
    ctx.restore();
    return;
  }
  if (!ncaImageData || ncaImageData.width !== n || ncaImageData.height !== n) {
    ncaImageData = offCtx.createImageData(n, n);
  }
  const data = ncaImageData.data;

  for (let i = 0; i < n * n; i++) {
    const base = i * ch;
    const p = i * 4;
    const alpha = Math.max(0, Math.min(1, state.cells[base + 3]));

    if (opts.channelView === 'rgba') {
      // Composite RGBA over dark specimen well (#0d1318)
      const r = Math.max(0, Math.min(1, state.cells[base]));
      const g = Math.max(0, Math.min(1, state.cells[base + 1]));
      const b = Math.max(0, Math.min(1, state.cells[base + 2]));
      data[p] = clampByte((13 + (r * 255 - 13) * alpha));
      data[p + 1] = clampByte((19 + (g * 255 - 19) * alpha));
      data[p + 2] = clampByte((24 + (b * 255 - 24) * alpha));
      data[p + 3] = 255;
    } else if (opts.channelView === 'sobel') {
      const mag = Math.max(0, Math.min(1, state.sobelMag[i] * 2.8));
      data[p] = clampByte(13 + mag * 235);
      data[p + 1] = clampByte(19 + mag * 195 + alpha * 40);
      data[p + 2] = clampByte(24 + mag * 225);
      data[p + 3] = 255;
    } else {
      // Hidden channels 4, 5, 6 mapped via sigmoid-like 0.5 + 0.5*tanh
      const h0 = 0.5 + 0.5 * Math.tanh(state.cells[base + 4] ?? 0);
      const h1 = 0.5 + 0.5 * Math.tanh(state.cells[base + 5] ?? 0);
      const h2 = 0.5 + 0.5 * Math.tanh(state.cells[base + 6] ?? 0);
      const mask = alpha > 0.05 ? 1 : 0.12;
      data[p] = clampByte(h0 * 255 * mask);
      data[p + 1] = clampByte(h1 * 255 * mask);
      data[p + 2] = clampByte(h2 * 255 * mask);
      data[p + 3] = 255;
    }
  }
  offCtx.putImageData(ncaImageData, 0, 0);

  // Draw pixelated crisp cellular automata cells so individual cells & Sobel edges are legible
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(ncaOffscreen, rect.x0, rect.y0, rect.size, rect.size);
  ctx.imageSmoothingEnabled = true;

  // Faint cell lattice inside specimen reticle
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.04)';
  ctx.lineWidth = 0.6;
  const cellPx = rect.size / n;
  ctx.beginPath();
  for (let i = 1; i < n; i++) {
    const pos = Math.round(i * cellPx);
    ctx.moveTo(rect.x0 + pos, rect.y0);
    ctx.lineTo(rect.x0 + pos, rect.y0 + rect.size);
    ctx.moveTo(rect.x0, rect.y0 + pos);
    ctx.lineTo(rect.x0 + rect.size, rect.y0 + pos);
  }
  ctx.stroke();

  // Optional Marching Squares CAD contour overlay inside reticle
  if (opts.showContours && contours.length > 0) {
    const sx = rect.size / opts.plateWidthMm;
    const sy = rect.size / opts.plateHeightMm;
    for (const loop of contours) {
      if (loop.points.length < 3) continue;
      ctx.beginPath();
      ctx.moveTo(rect.x0 + loop.points[0].x * sx, rect.y0 + loop.points[0].y * sy);
      for (let i = 1; i < loop.points.length; i++) {
        ctx.lineTo(rect.x0 + loop.points[i].x * sx, rect.y0 + loop.points[i].y * sy);
      }
      ctx.closePath();
      ctx.strokeStyle = loop.isHole ? '#f59e0b' : '#38bdf8';
      ctx.lineWidth = 1.6;
      ctx.stroke();
    }
  }

  // Target reference thumbnail top-right
  if (opts.showTargetInset) {
    const boxSize = 96;
    const bx = width - boxSize - 18;
    const by = 18;
    ctx.fillStyle = '#0b1014';
    ctx.fillRect(bx - 4, by - 4, boxSize + 8, boxSize + 24);
    ctx.strokeStyle = '#2a343b';
    ctx.lineWidth = 1;
    ctx.strokeRect(bx - 4, by - 4, boxSize + 8, boxSize + 24);

    targetOffscreen = ensureScratchCanvas(targetOffscreen, n, n);
    const tCtx = targetOffscreen.getContext('2d');
    if (tCtx) {
      if (!targetImageData || targetImageData.width !== n || targetImageData.height !== n) {
        targetImageData = tCtx.createImageData(n, n);
      }
      const td = targetImageData.data;
      for (let i = 0; i < n * n; i++) {
        const p = i * 4;
        const a = weights.targetRgba[p + 3];
        td[p] = clampByte(11 + (weights.targetRgba[p] * 255 - 11) * a);
        td[p + 1] = clampByte(16 + (weights.targetRgba[p + 1] * 255 - 16) * a);
        td[p + 2] = clampByte(20 + (weights.targetRgba[p + 2] * 255 - 20) * a);
        td[p + 3] = 255;
      }
      tCtx.putImageData(targetImageData, 0, 0);
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(targetOffscreen, bx, by, boxSize, boxSize);
      ctx.imageSmoothingEnabled = true;
    }

    ctx.fillStyle = '#94a3b8';
    ctx.font = '10px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.fillText('TARGET MORPH', bx + 8, by + boxSize + 13);
  }

  // Red dashed Scalpel cursor
  if (opts.cursor) {
    const { xPx, yPx, radiusPx, active } = opts.cursor;
    ctx.beginPath();
    ctx.arc(xPx, yPx, radiusPx, 0, Math.PI * 2);
    ctx.fillStyle = active ? 'rgba(244, 63, 94, 0.22)' : 'rgba(244, 63, 94, 0.08)';
    ctx.fill();
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = '#f43f5e';
    ctx.lineWidth = 1.6;
    ctx.stroke();
    ctx.setLineDash([]);
  }

  ctx.fillStyle = '#94a3b8';
  ctx.font = '11px ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.fillText(
    `NCA ${n}x${n}x${ch} · Sobel(3x3) -> MLP(48->64->16) · p=${state.fireRate.toFixed(2)}`,
    18,
    height - 16,
  );
  ctx.restore();
}

export function renderSwarm(
  ctx: CanvasRenderingContext2D,
  state: SwarmGncaState,
  opts: SwarmViewOptions,
): void {
  const width = ctx.canvas.width;
  const height = ctx.canvas.height;

  ctx.save();
  ctx.fillStyle = '#090d11';
  ctx.fillRect(0, 0, width, height);

  // Lab grid (50 px = 5 mm)
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.045)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let x = 50; x < width; x += 50) {
    ctx.moveTo(x, 0);
    ctx.lineTo(x, height);
  }
  for (let y = 50; y < height; y += 50) {
    ctx.moveTo(0, y);
    ctx.lineTo(width, y);
  }
  ctx.stroke();

  // Morphology physical landmarks
  if (opts.showGuides) {
    if (state.morphology === 'ring') {
      ctx.beginPath();
      ctx.arc(width * 0.5, height * 0.5, 148, 0, Math.PI * 2);
      ctx.setLineDash([6, 6]);
      ctx.strokeStyle = 'rgba(163, 230, 111, 0.22)';
      ctx.lineWidth = 1.4;
      ctx.stroke();
      ctx.setLineDash([]);
    } else if (state.morphology === 'bridge') {
      // Canyon chasm & twin abutment banks
      ctx.fillStyle = 'rgba(15, 23, 34, 0.85)';
      ctx.fillRect(state.bankLeft.x + 22, 110, state.bankRight.x - state.bankLeft.x - 44, height - 220);
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.25)';
      ctx.strokeRect(state.bankLeft.x + 22, 110, state.bankRight.x - state.bankLeft.x - 44, height - 220);

      for (const [label, bank, color] of [
        ['LEFT BANK', state.bankLeft, '#a3e66f'],
        ['RIGHT BANK', state.bankRight, '#38bdf8'],
      ] as const) {
        ctx.fillStyle = 'rgba(30, 41, 59, 0.9)';
        ctx.fillRect(bank.x - 36, bank.y - 68, 56, 136);
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.6;
        ctx.strokeRect(bank.x - 36, bank.y - 68, 56, 136);
        ctx.fillStyle = color;
        ctx.font = '10px ui-monospace, SFMono-Regular, Menlo, monospace';
        ctx.fillText(label, bank.x - 32, bank.y - 75);
      }
    } else {
      // Wrist anchor + draggable circular payload
      ctx.fillStyle = 'rgba(30, 41, 59, 0.9)';
      ctx.strokeStyle = '#a3e66f';
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.arc(state.wrist.x, state.wrist.y, 18, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = '#a3e66f';
      ctx.font = '10px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillText('WRIST', state.wrist.x - 16, state.wrist.y - 24);

      const { x, y, radius } = state.payload;
      const pGrad = ctx.createRadialGradient(x - 14, y - 14, 8, x, y, radius);
      pGrad.addColorStop(0, 'rgba(245, 158, 11, 0.42)');
      pGrad.addColorStop(1, 'rgba(245, 158, 11, 0.14)');
      ctx.beginPath();
      ctx.arc(x, y, radius, 0, Math.PI * 2);
      ctx.fillStyle = pGrad;
      ctx.fill();
      ctx.strokeStyle = '#f59e0b';
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.fillStyle = '#fde68a';
      ctx.fillText('PAYLOAD (drag)', x - 44, y + 4);
    }
  }

  // Local radius R communication edges
  if (opts.showCommGraph) {
    const edges = computeSwarmEdges(state);
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.28)';
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    for (const [i, j] of edges) {
      const a = state.robots[i];
      const b = state.robots[j];
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
    }
    ctx.stroke();
  }

  // Fading damage ripples where robots were deleted
  for (const mk of state.deletedMarkers) {
    const t = Math.min(1, mk.age / 110);
    const alpha = Math.max(0, 1 - t);
    ctx.beginPath();
    ctx.arc(mk.x, mk.y, 10 + t * 28, 0, Math.PI * 2);
    ctx.strokeStyle = `rgba(244, 63, 94, ${(alpha * 0.75).toFixed(3)})`;
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }

  // Sensing radius halo around hovered robot
  if (
    opts.hoverIndex !== null &&
    opts.hoverIndex >= 0 &&
    opts.hoverIndex < state.robots.length
  ) {
    const hr = state.robots[opts.hoverIndex];
    ctx.beginPath();
    ctx.arc(hr.x, hr.y, state.commRadius, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(163, 230, 111, 0.06)';
    ctx.fill();
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = 'rgba(163, 230, 111, 0.65)';
    ctx.lineWidth = 1.3;
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // Robots
  for (let i = 0; i < state.robots.length; i++) {
    const r = state.robots[i];
    let fill = '#a3e66f';
    if (opts.showMorphogen) {
      if (state.morphology === 'ring') {
        fill = r.boundary > 0.68 ? '#f59e0b' : r.m1 > 0.45 ? '#38bdf8' : '#a3e66f';
      } else if (state.morphology === 'bridge') {
        const diff = r.m1 - r.m2;
        fill = diff > 0.12 ? '#a3e66f' : diff < -0.12 ? '#38bdf8' : '#f59e0b';
      } else {
        fill = r.polarity >= 0 ? '#a3e66f' : '#38bdf8';
      }
    }

    ctx.beginPath();
    ctx.arc(r.x, r.y, 7.5, 0, Math.PI * 2);
    ctx.fillStyle = fill;
    ctx.fill();
    ctx.strokeStyle = i === opts.hoverIndex ? '#ffffff' : '#090d11';
    ctx.lineWidth = i === opts.hoverIndex ? 2 : 1.5;
    ctx.stroke();

    // Small heading/velocity tick
    const spd = Math.hypot(r.vx, r.vy);
    if (spd > 0.2) {
      ctx.beginPath();
      ctx.moveTo(r.x, r.y);
      ctx.lineTo(r.x + (r.vx / spd) * 11, r.y + (r.vy / spd) * 11);
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.7)';
      ctx.lineWidth = 1.2;
      ctx.stroke();
    }
  }

  // Interactive cursor
  if (opts.cursor) {
    const { xPx, yPx, radiusPx, mode } = opts.cursor;
    ctx.beginPath();
    ctx.arc(xPx, yPx, radiusPx, 0, Math.PI * 2);
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = mode === 'delete' ? '#f43f5e' : '#a3e66f';
    ctx.lineWidth = 1.5;
    ctx.stroke();
    ctx.setLineDash([]);
  }

  drawScaleBar(ctx, 18, height - 18, 100, `R = ${state.commRadius} px`);
  ctx.restore();
}

export function renderSparkline(
  ctx: CanvasRenderingContext2D,
  primary: number[],
  secondary: number[] = [],
  opts: {
    primaryColor?: string;
    secondaryColor?: string;
    refLine?: number | null;
    refColor?: string;
    minVal?: number;
    maxVal?: number;
  } = {},
): void {
  const w = ctx.canvas.width;
  const h = ctx.canvas.height;
  ctx.clearRect(0, 0, w, h);

  ctx.fillStyle = '#0d1115';
  ctx.fillRect(0, 0, w, h);

  const all = [...primary, ...secondary];
  if (opts.refLine !== undefined && opts.refLine !== null) {
    all.push(opts.refLine);
  }
  if (all.length === 0) return;

  let lo = opts.minVal ?? Math.min(...all);
  let hi = opts.maxVal ?? Math.max(...all);
  if (Math.abs(hi - lo) < 1e-4) {
    lo -= 1;
    hi += 1;
  }

  const mapY = (val: number) => h - 5 - ((val - lo) / (hi - lo)) * (h - 10);

  if (opts.refLine !== undefined && opts.refLine !== null) {
    const ry = mapY(opts.refLine);
    ctx.save();
    ctx.setLineDash([4, 3]);
    ctx.strokeStyle = opts.refColor ?? 'rgba(245, 158, 11, 0.7)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, ry);
    ctx.lineTo(w, ry);
    ctx.stroke();
    ctx.restore();
  }

  const drawTrace = (arr: number[], color: string) => {
    if (arr.length < 2) return;
    ctx.beginPath();
    for (let i = 0; i < arr.length; i++) {
      const x = (i / Math.max(1, arr.length - 1)) * (w - 4) + 2;
      const y = mapY(arr[i]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.8;
    ctx.stroke();
  };

  drawTrace(secondary, opts.secondaryColor ?? '#38bdf8');
  drawTrace(primary, opts.primaryColor ?? '#a3e66f');
}

function drawScaleBar(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  lengthPx: number,
  label: string,
): void {
  ctx.save();
  ctx.strokeStyle = 'rgba(226, 232, 240, 0.8)';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(x, y);
  ctx.lineTo(x + lengthPx, y);
  ctx.moveTo(x, y - 4);
  ctx.lineTo(x, y + 2);
  ctx.moveTo(x + lengthPx, y - 4);
  ctx.lineTo(x + lengthPx, y + 2);
  ctx.stroke();

  ctx.fillStyle = 'rgba(226, 232, 240, 0.88)';
  ctx.font = '11px ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.fillText(label, x + 4, y - 6);
  ctx.restore();
}
