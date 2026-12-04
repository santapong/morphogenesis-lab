export const PLATE_WIDTH_MM = 90;
export const PLATE_HEIGHT_MM = 60;

export interface Point2D {
  x: number;
  y: number;
}

export interface ContourLoop {
  points: Point2D[];
  areaMm2: number;
  perimeterMm: number;
  isHole: boolean;
}

export type PrinterProfile = 'fdm' | 'sla';

export interface PrinterSpec {
  id: PrinterProfile;
  label: string;
  minWallMm: number;
  recommendedWallMm: number;
}

export const PRINTER_PROFILES: Record<PrinterProfile, PrinterSpec> = {
  fdm: {
    id: 'fdm',
    label: 'FDM (0.4 mm nozzle)',
    minWallMm: 0.4,
    recommendedWallMm: 0.8,
  },
  sla: {
    id: 'sla',
    label: 'SLA Resin (0.1 mm feature)',
    minWallMm: 0.1,
    recommendedWallMm: 0.3,
  },
};

export interface MarchingOptions {
  plateWidthMm?: number;
  plateHeightMm?: number;
  isoLevel?: number;
  invert?: boolean;
}

export interface FabricationOptions extends MarchingOptions {
  extrusionHeightMm?: number;
  printerProfile?: PrinterProfile;
}

export interface FabricationMetrics {
  porosityPct: number;
  solidFraction: number;
  solidAreaMm2: number;
  totalAreaMm2: number;
  totalPerimeterMm: number;
  contourCount: number;
  holeCount: number;
  specificSurfaceAreaPerMm: number;
  surfaceToVolume3dPerMm: number;
  connectedComponents: number;
  floatingIslands: number;
  largestComponentPct: number;
  minWallThicknessMm: number;
  meanWallThicknessMm: number;
  printerProfile: PrinterProfile;
  printabilityStatus: 'pass' | 'warn' | 'fail';
  warnings: string[];
  componentIds: Int32Array;
  largestComponentId: number;
  skeletonMask: Uint8Array;
  wallThicknessGridMm: Float32Array;
}

export interface MarchingCellPolygonData {
  c: number;
  r: number;
  x0: number;
  x1: number;
  y0: number;
  y1: number;
  solidPolys: Point2D[][];
  voidPolys: Point2D[][];
  segments: [Point2D, Point2D][];
}

function clamp(val: number, lo: number, hi: number): number {
  if (val <= lo) return lo;
  if (val >= hi) return hi;
  return val;
}

/**
 * Enumerate every dual cell on the 1-cell zero-padded plate grid [0, plateWidthMm] x [0, plateHeightMm].
 * Polygon vertex order (TL -> BL -> BR -> TR) is CCW in right-handed CAD coordinates (yCad = H - y).
 * Contour segments [A, B] keep solid material on the LEFT in CAD coordinates.
 */
export function forEachMarchingCell(
  field: Float32Array,
  cols: number,
  rows: number,
  options: MarchingOptions,
  visitor: (cell: MarchingCellPolygonData) => void,
): void {
  const plateWidthMm = options.plateWidthMm ?? PLATE_WIDTH_MM;
  const plateHeightMm = options.plateHeightMm ?? PLATE_HEIGHT_MM;
  const rawIso = options.isoLevel ?? 0.22;
  const invert = options.invert ?? false;
  const iso = invert ? 1 - rawIso : rawIso;
  const voidSentinel = iso - 1.0;

  const cellW = plateWidthMm / cols;
  const cellH = plateHeightMm / rows;
  const stride = cols + 2;

  const sampleVal = (c: number, r: number): number => {
    if (c < 0 || c >= cols || r < 0 || r >= rows) return voidSentinel;
    const raw = field[r * cols + c];
    if (!Number.isFinite(raw)) return voidSentinel;
    return invert ? 1 - raw : raw;
  };

  const xCoord = (c: number): number => {
    if (c < 0) return 0;
    if (c >= cols) return plateWidthMm;
    return (c + 0.5) * cellW;
  };

  const yCoord = (r: number): number => {
    if (r < 0) return 0;
    if (r >= rows) return plateHeightMm;
    return (r + 0.5) * cellH;
  };

  const gIndex = (c: number, r: number): number => (r + 1) * stride + (c + 1);

  const edgeCrossing = (
    cA: number,
    rA: number,
    xA: number,
    yA: number,
    vA: number,
    cB: number,
    rB: number,
    xB: number,
    yB: number,
    vB: number,
  ): Point2D => {
    const gA = gIndex(cA, rA);
    const gB = gIndex(cB, rB);
    if (gA <= gB) {
      const denom = vB - vA;
      const t = Math.abs(denom) > 1e-12 ? clamp((iso - vA) / denom, 0.002, 0.998) : 0.5;
      return { x: xA + t * (xB - xA), y: yA + t * (yB - yA) };
    }
    const denom = vA - vB;
    const t = Math.abs(denom) > 1e-12 ? clamp((iso - vB) / denom, 0.002, 0.998) : 0.5;
    return { x: xB + t * (xA - xB), y: yB + t * (yA - yB) };
  };

  for (let r = -1; r < rows; r++) {
    const y0 = yCoord(r);
    const y1 = yCoord(r + 1);
    for (let c = -1; c < cols; c++) {
      const x0 = xCoord(c);
      const x1 = xCoord(c + 1);

      const vTL = sampleVal(c, r);
      const vTR = sampleVal(c + 1, r);
      const vBR = sampleVal(c + 1, r + 1);
      const vBL = sampleVal(c, r + 1);

      const bTL = vTL >= iso ? 8 : 0;
      const bTR = vTR >= iso ? 4 : 0;
      const bBR = vBR >= iso ? 2 : 0;
      const bBL = vBL >= iso ? 1 : 0;
      const caseIdx = bTL | bTR | bBR | bBL;

      const TL: Point2D = { x: x0, y: y0 };
      const TR: Point2D = { x: x1, y: y0 };
      const BR: Point2D = { x: x1, y: y1 };
      const BL: Point2D = { x: x0, y: y1 };

      if (caseIdx === 0) {
        visitor({
          c,
          r,
          x0,
          x1,
          y0,
          y1,
          solidPolys: [],
          voidPolys: [[TL, BL, BR, TR]],
          segments: [],
        });
        continue;
      }

      if (caseIdx === 15) {
        visitor({
          c,
          r,
          x0,
          x1,
          y0,
          y1,
          solidPolys: [[TL, BL, BR, TR]],
          voidPolys: [],
          segments: [],
        });
        continue;
      }

      const eTop =
        (bTL !== 0) !== (bTR !== 0)
          ? edgeCrossing(c, r, x0, y0, vTL, c + 1, r, x1, y0, vTR)
          : null;
      const eRight =
        (bTR !== 0) !== (bBR !== 0)
          ? edgeCrossing(c + 1, r, x1, y0, vTR, c + 1, r + 1, x1, y1, vBR)
          : null;
      const eBottom =
        (bBR !== 0) !== (bBL !== 0)
          ? edgeCrossing(c + 1, r + 1, x1, y1, vBR, c, r + 1, x0, y1, vBL)
          : null;
      const eLeft =
        (bBL !== 0) !== (bTL !== 0)
          ? edgeCrossing(c, r + 1, x0, y1, vBL, c, r, x0, y0, vTL)
          : null;

      let solidPolys: Point2D[][] = [];
      let voidPolys: Point2D[][] = [];
      let segments: [Point2D, Point2D][] = [];

      switch (caseIdx) {
        case 8:
          solidPolys = [[TL, eLeft!, eTop!]];
          voidPolys = [[eTop!, eLeft!, BL, BR, TR]];
          segments = [[eLeft!, eTop!]];
          break;
        case 4:
          solidPolys = [[TR, eTop!, eRight!]];
          voidPolys = [[TL, BL, BR, eRight!, eTop!]];
          segments = [[eTop!, eRight!]];
          break;
        case 2:
          solidPolys = [[BR, eRight!, eBottom!]];
          voidPolys = [[TL, BL, eBottom!, eRight!, TR]];
          segments = [[eRight!, eBottom!]];
          break;
        case 1:
          solidPolys = [[BL, eBottom!, eLeft!]];
          voidPolys = [[TL, eLeft!, eBottom!, BR, TR]];
          segments = [[eBottom!, eLeft!]];
          break;
        case 12:
          solidPolys = [[TL, eLeft!, eRight!, TR]];
          voidPolys = [[eLeft!, BL, BR, eRight!]];
          segments = [[eLeft!, eRight!]];
          break;
        case 3:
          solidPolys = [[BL, BR, eRight!, eLeft!]];
          voidPolys = [[TL, eLeft!, eRight!, TR]];
          segments = [[eRight!, eLeft!]];
          break;
        case 9:
          solidPolys = [[TL, BL, eBottom!, eTop!]];
          voidPolys = [[eBottom!, BR, TR, eTop!]];
          segments = [[eBottom!, eTop!]];
          break;
        case 6:
          solidPolys = [[eTop!, eBottom!, BR, TR]];
          voidPolys = [[TL, BL, eBottom!, eTop!]];
          segments = [[eTop!, eBottom!]];
          break;
        case 14:
          solidPolys = [[TL, eLeft!, eBottom!, BR, TR]];
          voidPolys = [[BL, eBottom!, eLeft!]];
          segments = [[eLeft!, eBottom!]];
          break;
        case 13:
          solidPolys = [[TL, BL, eBottom!, eRight!, TR]];
          voidPolys = [[BR, eRight!, eBottom!]];
          segments = [[eBottom!, eRight!]];
          break;
        case 11:
          solidPolys = [[TL, BL, BR, eRight!, eTop!]];
          voidPolys = [[TR, eTop!, eRight!]];
          segments = [[eRight!, eTop!]];
          break;
        case 7:
          solidPolys = [[eTop!, eLeft!, BL, BR, TR]];
          voidPolys = [[TL, eLeft!, eTop!]];
          segments = [[eTop!, eLeft!]];
          break;
        case 5: {
          const vc = 0.25 * (vTL + vTR + vBR + vBL);
          if (vc >= iso) {
            solidPolys = [[TR, eTop!, eLeft!, BL, eBottom!, eRight!]];
            voidPolys = [
              [TL, eLeft!, eTop!],
              [BR, eRight!, eBottom!],
            ];
            segments = [
              [eTop!, eLeft!],
              [eBottom!, eRight!],
            ];
          } else {
            solidPolys = [
              [TR, eTop!, eRight!],
              [BL, eBottom!, eLeft!],
            ];
            voidPolys = [[TL, eLeft!, eBottom!, BR, eRight!, eTop!]];
            segments = [
              [eTop!, eRight!],
              [eBottom!, eLeft!],
            ];
          }
          break;
        }
        case 10: {
          const vc = 0.25 * (vTL + vTR + vBR + vBL);
          if (vc >= iso) {
            solidPolys = [[TL, eLeft!, eBottom!, BR, eRight!, eTop!]];
            voidPolys = [
              [TR, eTop!, eRight!],
              [BL, eBottom!, eLeft!],
            ];
            segments = [
              [eLeft!, eBottom!],
              [eRight!, eTop!],
            ];
          } else {
            solidPolys = [
              [TL, eLeft!, eTop!],
              [BR, eRight!, eBottom!],
            ];
            voidPolys = [[TR, eTop!, eLeft!, BL, eBottom!, eRight!]];
            segments = [
              [eLeft!, eTop!],
              [eRight!, eBottom!],
            ];
          }
          break;
        }
      }

      visitor({ c, r, x0, x1, y0, y1, solidPolys, voidPolys, segments });
    }
  }
}

function pointKey(p: Point2D): string {
  return `${Math.round(p.x * 1e5)}_${Math.round(p.y * 1e5)}`;
}

export function extractIsoContours(
  field: Float32Array,
  cols: number,
  rows: number,
  options: MarchingOptions = {},
): ContourLoop[] {
  const directedEdges: { a: Point2D; b: Point2D; keyA: string; keyB: string }[] = [];

  forEachMarchingCell(field, cols, rows, options, (cell) => {
    for (const [a, b] of cell.segments) {
      const keyA = pointKey(a);
      const keyB = pointKey(b);
      if (keyA !== keyB) {
        directedEdges.push({ a, b, keyA, keyB });
      }
    }
  });

  if (directedEdges.length === 0) return [];

  const outgoing = new Map<string, number[]>();
  for (let i = 0; i < directedEdges.length; i++) {
    const k = directedEdges[i].keyA;
    const bucket = outgoing.get(k);
    if (bucket) {
      bucket.push(i);
    } else {
      outgoing.set(k, [i]);
    }
  }

  const used = new Uint8Array(directedEdges.length);
  const loops: ContourLoop[] = [];

  for (let startIdx = 0; startIdx < directedEdges.length; startIdx++) {
    if (used[startIdx]) continue;
    used[startIdx] = 1;

    const first = directedEdges[startIdx];
    const points: Point2D[] = [first.a];
    let currKey = first.keyB;
    let currPt = first.b;
    const startKey = first.keyA;

    let guard = 0;
    while (currKey !== startKey && guard < directedEdges.length + 2) {
      guard++;
      points.push(currPt);
      const bucket = outgoing.get(currKey);
      let nextIdx = -1;
      if (bucket) {
        for (let bi = 0; bi < bucket.length; bi++) {
          const candidate = bucket[bi];
          if (!used[candidate]) {
            nextIdx = candidate;
            break;
          }
        }
      }
      if (nextIdx < 0) break;
      used[nextIdx] = 1;
      const edge = directedEdges[nextIdx];
      currKey = edge.keyB;
      currPt = edge.b;
    }

    if (points.length < 3) continue;

    let signedAreaScreen = 0;
    let perimeterMm = 0;
    for (let i = 0; i < points.length; i++) {
      const p0 = points[i];
      const p1 = points[(i + 1) % points.length];
      signedAreaScreen += p0.x * p1.y - p1.x * p0.y;
      perimeterMm += Math.hypot(p1.x - p0.x, p1.y - p0.y);
    }
    signedAreaScreen *= 0.5;
    const areaMm2 = Math.abs(signedAreaScreen);
    if (areaMm2 < 1e-6) continue;

    // In screen coords (y down), CAD CCW outer contours have negative signedArea
    loops.push({
      points,
      areaMm2,
      perimeterMm,
      isHole: signedAreaScreen > 0,
    });
  }

  return loops;
}

function edt1dPass(
  f: Float64Array,
  n: number,
  out: Float64Array,
  v: Int32Array,
  z: Float64Array,
): void {
  let k = 0;
  v[0] = 0;
  z[0] = -1e18;
  z[1] = 1e18;

  for (let q = 1; q < n; q++) {
    let s = 0;
    while (true) {
      const r = v[k];
      s = (f[q] + q * q - (f[r] + r * r)) / (2 * q - 2 * r);
      if (s <= z[k]) {
        k--;
      } else {
        break;
      }
    }
    k++;
    v[k] = q;
    z[k] = s;
    z[k + 1] = 1e18;
  }

  k = 0;
  for (let q = 0; q < n; q++) {
    while (z[k + 1] < q) {
      k++;
    }
    const r = v[k];
    const dq = q - r;
    out[q] = dq * dq + f[r];
  }
}

/**
 * Exact O(N) squared Euclidean Distance Transform (Felzenszwalb-Huttenlocher)
 * with 1-cell void padding around the grid boundary.
 */
export function edt2d(solidMask: Uint8Array, cols: number, rows: number): Float32Array {
  const pw = cols + 2;
  const ph = rows + 2;
  const INF = 1e9;

  const g = new Float64Array(pw * ph);
  const maxDim = Math.max(pw, ph);
  const fBuf = new Float64Array(maxDim);
  const outBuf = new Float64Array(maxDim);
  const vBuf = new Int32Array(maxDim);
  const zBuf = new Float64Array(maxDim + 1);

  for (let r = 0; r < ph; r++) {
    for (let c = 0; c < pw; c++) {
      const isSolid =
        r >= 1 && r <= rows && c >= 1 && c <= cols && solidMask[(r - 1) * cols + (c - 1)] > 0;
      fBuf[c] = isSolid ? INF : 0;
    }
    edt1dPass(fBuf, pw, outBuf, vBuf, zBuf);
    const rowOff = r * pw;
    for (let c = 0; c < pw; c++) {
      g[rowOff + c] = outBuf[c];
    }
  }

  const distSq = new Float32Array(cols * rows);
  for (let c = 1; c <= cols; c++) {
    for (let r = 0; r < ph; r++) {
      fBuf[r] = g[r * pw + c];
    }
    edt1dPass(fBuf, ph, outBuf, vBuf, zBuf);
    for (let r = 1; r <= rows; r++) {
      distSq[(r - 1) * cols + (c - 1)] = outBuf[r];
    }
  }

  return distSq;
}

/**
 * Zhang-Suen topological thinning skeleton on a 1-cell void-padded copy of solidMask.
 */
export function extractSkeleton(solidMask: Uint8Array, cols: number, rows: number): Uint8Array {
  const pw = cols + 2;
  const ph = rows + 2;
  const img = new Uint8Array(pw * ph);
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      img[(r + 1) * pw + (c + 1)] = solidMask[r * cols + c] > 0 ? 1 : 0;
    }
  }

  const toDel = new Int32Array(pw * ph);
  let changed = true;
  let guard = 0;
  const maxIter = Math.max(cols, rows);

  while (changed && guard < maxIter) {
    changed = false;
    guard++;

    for (let step = 0; step < 2; step++) {
      let delCount = 0;
      for (let r = 1; r <= rows; r++) {
        const rm = (r - 1) * pw;
        const r0 = r * pw;
        const rp = (r + 1) * pw;
        for (let c = 1; c <= cols; c++) {
          const idx = r0 + c;
          if (img[idx] === 0) continue;

          const p2 = img[rm + c];
          const p3 = img[rm + c + 1];
          const p4 = img[r0 + c + 1];
          const p5 = img[rp + c + 1];
          const p6 = img[rp + c];
          const p7 = img[rp + c - 1];
          const p8 = img[r0 + c - 1];
          const p9 = img[rm + c - 1];

          const b = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9;
          if (b < 2 || b > 6) continue;

          const a =
            (p2 === 0 && p3 === 1 ? 1 : 0) +
            (p3 === 0 && p4 === 1 ? 1 : 0) +
            (p4 === 0 && p5 === 1 ? 1 : 0) +
            (p5 === 0 && p6 === 1 ? 1 : 0) +
            (p6 === 0 && p7 === 1 ? 1 : 0) +
            (p7 === 0 && p8 === 1 ? 1 : 0) +
            (p8 === 0 && p9 === 1 ? 1 : 0) +
            (p9 === 0 && p2 === 1 ? 1 : 0);
          if (a !== 1) continue;

          if (step === 0) {
            if (p2 * p4 * p6 === 0 && p4 * p6 * p8 === 0) {
              toDel[delCount++] = idx;
            }
          } else {
            if (p2 * p4 * p8 === 0 && p2 * p6 * p8 === 0) {
              toDel[delCount++] = idx;
            }
          }
        }
      }

      if (delCount > 0) {
        changed = true;
        for (let i = 0; i < delCount; i++) {
          img[toDel[i]] = 0;
        }
      }
    }
  }

  const out = new Uint8Array(cols * rows);
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      out[r * cols + c] = img[(r + 1) * pw + (c + 1)];
    }
  }
  return out;
}

const ORTHO_DIRS: readonly [number, number][] = [
  [-1, 0],
  [1, 0],
  [0, -1],
  [0, 1],
];

export function computeFabricationMetrics(
  field: Float32Array,
  cols: number,
  rows: number,
  options: FabricationOptions = {},
): FabricationMetrics {
  const plateWidthMm = options.plateWidthMm ?? PLATE_WIDTH_MM;
  const plateHeightMm = options.plateHeightMm ?? PLATE_HEIGHT_MM;
  const isoLevel = options.isoLevel ?? 0.22;
  const invert = options.invert ?? false;
  const extrusionHeightMm = options.extrusionHeightMm ?? 2.5;
  const printerProfile: PrinterProfile = options.printerProfile ?? 'sla';

  const totalCells = cols * rows;
  const cellW = plateWidthMm / cols;
  const cellH = plateHeightMm / rows;
  const minCellMm = Math.min(cellW, cellH);
  const totalAreaMm2 = plateWidthMm * plateHeightMm;

  const solidMask = new Uint8Array(totalCells);
  let solidCount = 0;
  for (let i = 0; i < totalCells; i++) {
    const val = field[i];
    const isSolid = Number.isFinite(val) && (invert ? val <= isoLevel : val >= isoLevel);
    if (isSolid) {
      solidMask[i] = 1;
      solidCount++;
    }
  }

  const solidFraction = totalCells > 0 ? solidCount / totalCells : 0;
  const porosityPct = (1 - solidFraction) * 100;

  const contours = extractIsoContours(field, cols, rows, options);
  let totalPerimeterMm = 0;
  let contourAreaMm2 = 0;
  let holeCount = 0;

  for (const loop of contours) {
    totalPerimeterMm += loop.perimeterMm;
    if (loop.isHole) {
      contourAreaMm2 -= loop.areaMm2;
      holeCount++;
    } else {
      contourAreaMm2 += loop.areaMm2;
    }
  }
  const solidAreaMm2 =
    contourAreaMm2 > 1e-4 ? contourAreaMm2 : solidFraction * totalAreaMm2;

  const specificSurfaceAreaPerMm = solidAreaMm2 > 1e-6 ? totalPerimeterMm / solidAreaMm2 : 0;
  const surfaceToVolume3dPerMm =
    solidAreaMm2 > 1e-6 && extrusionHeightMm > 1e-6
      ? 2 / extrusionHeightMm + specificSurfaceAreaPerMm
      : 0;

  // 4-connected components BFS on solidMask
  const componentIds = new Int32Array(totalCells);
  const queue = new Int32Array(totalCells);
  let connectedComponents = 0;
  let largestSize = 0;
  let largestComponentId = 0;

  for (let i = 0; i < totalCells; i++) {
    if (solidMask[i] === 0 || componentIds[i] !== 0) continue;
    connectedComponents++;
    const compId = connectedComponents;
    let head = 0;
    let tail = 0;
    queue[tail++] = i;
    componentIds[i] = compId;

    while (head < tail) {
      const curr = queue[head++];
      const cr = Math.floor(curr / cols);
      const cc = curr - cr * cols;

      if (cr > 0) {
        const n = curr - cols;
        if (solidMask[n] && componentIds[n] === 0) {
          componentIds[n] = compId;
          queue[tail++] = n;
        }
      }
      if (cr + 1 < rows) {
        const n = curr + cols;
        if (solidMask[n] && componentIds[n] === 0) {
          componentIds[n] = compId;
          queue[tail++] = n;
        }
      }
      if (cc > 0) {
        const n = curr - 1;
        if (solidMask[n] && componentIds[n] === 0) {
          componentIds[n] = compId;
          queue[tail++] = n;
        }
      }
      if (cc + 1 < cols) {
        const n = curr + 1;
        if (solidMask[n] && componentIds[n] === 0) {
          componentIds[n] = compId;
          queue[tail++] = n;
        }
      }
    }

    if (tail > largestSize) {
      largestSize = tail;
      largestComponentId = compId;
    }
  }

  const floatingIslands = Math.max(0, connectedComponents - 1);
  const largestComponentPct = solidCount > 0 ? (largestSize / solidCount) * 100 : 0;

  // Exact EDT + topological skeleton for min/mean wall thickness
  const wallThicknessGridMm = new Float32Array(totalCells);
  let skeletonMask = new Uint8Array(totalCells);
  let minWallThicknessMm = 0;
  let meanWallThicknessMm = 0;

  if (solidCount > 0) {
    const distSq = edt2d(solidMask, cols, rows);
    const dist = new Float32Array(totalCells);
    for (let i = 0; i < totalCells; i++) {
      dist[i] = Math.sqrt(distSq[i]);
    }
    skeletonMask = extractSkeleton(solidMask, cols, rows);

    let minThick = Number.POSITIVE_INFINITY;
    let sumThick = 0;
    let skelCount = 0;

    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const idx = r * cols + c;
        if (solidMask[idx] === 0) continue;
        const dp = dist[idx];

        let hasEqualPairedNeighbor = false;
        for (const [dr, dc] of ORTHO_DIRS) {
          const rr = r + dr;
          const cc = c + dc;
          if (rr < 0 || rr >= rows || cc < 0 || cc >= cols) continue;
          const nIdx = rr * cols + cc;
          if (solidMask[nIdx] === 0) continue;

          const oppR = r - dr;
          const oppC = c - dc;
          const oppD =
            oppR >= 0 && oppR < rows && oppC >= 0 && oppC < cols
              ? dist[oppR * cols + oppC]
              : 0;

          const farR = r + 2 * dr;
          const farC = c + 2 * dc;
          const farD =
            farR >= 0 && farR < rows && farC >= 0 && farC < cols
              ? dist[farR * cols + farC]
              : 0;

          if (
            Math.abs(dist[nIdx] - dp) < 1e-4 &&
            oppD < dp - 1e-4 &&
            farD < dp - 1e-4
          ) {
            hasEqualPairedNeighbor = true;
            break;
          }
        }

        const localCells = hasEqualPairedNeighbor ? 2 * dp : Math.max(1, 2 * dp - 1);
        const localMm = localCells * minCellMm;
        wallThicknessGridMm[idx] = localMm;

        if (skeletonMask[idx]) {
          skelCount++;
          sumThick += localMm;
          if (localMm < minThick) minThick = localMm;
        }
      }
    }

    minWallThicknessMm = Number.isFinite(minThick) ? minThick : minCellMm;
    meanWallThicknessMm = skelCount > 0 ? sumThick / skelCount : minWallThicknessMm;
  }

  // Evaluate 3D printing manufacturability warnings
  const spec = PRINTER_PROFILES[printerProfile];
  const warnings: string[] = [];
  let printabilityStatus: 'pass' | 'warn' | 'fail' = 'pass';

  if (solidCount === 0) {
    printabilityStatus = 'fail';
    warnings.push('No solid geometry above iso-threshold.');
  } else {
    if (floatingIslands > 0) {
      printabilityStatus = 'fail';
      warnings.push(
        `${floatingIslands} floating island${floatingIslands > 1 ? 's' : ''} detected (unprintable without baseplate).`,
      );
    }
    if (minWallThicknessMm < spec.minWallMm - 1e-4) {
      printabilityStatus = 'fail';
      warnings.push(
        `Min wall ${minWallThicknessMm.toFixed(2)} mm < ${spec.label} limit (${spec.minWallMm.toFixed(2)} mm).`,
      );
    } else if (minWallThicknessMm < spec.recommendedWallMm - 1e-4) {
      if (printabilityStatus === 'pass') printabilityStatus = 'warn';
      warnings.push(
        `Thin struts ${minWallThicknessMm.toFixed(2)} mm < recommended ${spec.recommendedWallMm.toFixed(2)} mm.`,
      );
    }
  }

  return {
    porosityPct,
    solidFraction,
    solidAreaMm2,
    totalAreaMm2,
    totalPerimeterMm,
    contourCount: contours.length,
    holeCount,
    specificSurfaceAreaPerMm,
    surfaceToVolume3dPerMm,
    connectedComponents,
    floatingIslands,
    largestComponentPct,
    minWallThicknessMm,
    meanWallThicknessMm,
    printerProfile,
    printabilityStatus,
    warnings,
    componentIds,
    largestComponentId,
    skeletonMask,
    wallThicknessGridMm,
  };
}
