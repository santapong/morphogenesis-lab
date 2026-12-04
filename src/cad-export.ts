import type {
  ContourLoop,
  FabricationMetrics,
  MarchingOptions,
  Point2D,
} from './marching-squares';
import {
  forEachMarchingCell,
  PLATE_HEIGHT_MM,
  PLATE_WIDTH_MM,
} from './marching-squares';

export interface Vec3 {
  x: number;
  y: number;
  z: number;
}

export interface StlTriangle {
  normal: Vec3;
  v0: Vec3;
  v1: Vec3;
  v2: Vec3;
}

export interface BoundingBoxMm {
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
  minZ: number;
  maxZ: number;
}

export interface ExtrudedMesh {
  triangles: StlTriangle[];
  triangleCount: number;
  boundsMm: BoundingBoxMm;
  plateWidthMm: number;
  plateHeightMm: number;
  extrusionHeightMm: number;
  baseplateMm: number;
  includeBaseplate: boolean;
}

export interface ExtrudeOptions extends MarchingOptions {
  extrusionHeightMm?: number;
  baseplateMm?: number;
  includeBaseplate?: boolean;
}

export interface WatertightCheckResult {
  isWatertight: boolean;
  totalDirectedEdges: number;
  unpairedEdges: number;
  duplicateEdges: number;
  nonUnitNormals: number;
  nonFiniteValues: number;
}

function escapeXml(value: string): string {
  return value
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

export function exportCadSvg(
  contours: ContourLoop[],
  metrics: FabricationMetrics,
  options: {
    plateWidthMm?: number;
    plateHeightMm?: number;
    title?: string;
    seed?: number;
    stepCount?: number;
  } = {},
): string {
  const plateWidthMm = options.plateWidthMm ?? PLATE_WIDTH_MM;
  const plateHeightMm = options.plateHeightMm ?? PLATE_HEIGHT_MM;
  const title = options.title ?? 'Morphogenesis Lab Bio-CAD Plate';

  const pathCommands: string[] = [];
  for (const loop of contours) {
    if (loop.points.length < 3) continue;
    const parts: string[] = [
      `M${loop.points[0].x.toFixed(3)},${loop.points[0].y.toFixed(3)}`,
    ];
    for (let i = 1; i < loop.points.length; i++) {
      parts.push(`L${loop.points[i].x.toFixed(3)},${loop.points[i].y.toFixed(3)}`);
    }
    parts.push('Z');
    pathCommands.push(parts.join(' '));
  }

  const combinedPath = pathCommands.join(' ');
  const metaText = [
    `Porosity=${metrics.porosityPct.toFixed(1)}%`,
    `Components=${metrics.connectedComponents}`,
    `Islands=${metrics.floatingIslands}`,
    `SSA=${metrics.specificSurfaceAreaPerMm.toFixed(3)}/mm`,
    `MinWall=${metrics.minWallThicknessMm.toFixed(2)}mm`,
    `Status=${metrics.printabilityStatus}`,
    options.seed !== undefined ? `Seed=${options.seed}` : '',
    options.stepCount !== undefined ? `Ticks=${options.stepCount}` : '',
  ]
    .filter(Boolean)
    .join(' | ');

  const lines: string[] = [
    '<?xml version="1.0" encoding="UTF-8"?>',
    `<svg xmlns="http://www.w3.org/2000/svg" width="${plateWidthMm}mm" height="${plateHeightMm}mm" viewBox="0 0 ${plateWidthMm} ${plateHeightMm}">`,
    `  <title>${escapeXml(title)}</title>`,
    `  <desc>${escapeXml(metaText)}</desc>`,
    `  <rect id="plate-boundary" x="0" y="0" width="${plateWidthMm}" height="${plateHeightMm}" fill="#ffffff" stroke="#0f172a" stroke-width="0.25" />`,
  ];

  if (combinedPath.length > 0) {
    lines.push(
      `  <path id="scaffold-fill" d="${combinedPath}" fill="#0f766e" fill-opacity="0.25" fill-rule="evenodd" stroke="none" />`,
    );
    lines.push(
      `  <path id="cut-contours" d="${combinedPath}" fill="none" stroke="#111827" stroke-width="0.18" stroke-linejoin="round" />`,
    );
  }

  lines.push('</svg>');
  return lines.join('\n');
}

function makeTriangle(v0: Vec3, v1: Vec3, v2: Vec3): StlTriangle | null {
  const e1x = v1.x - v0.x;
  const e1y = v1.y - v0.y;
  const e1z = v1.z - v0.z;
  const e2x = v2.x - v0.x;
  const e2y = v2.y - v0.y;
  const e2z = v2.z - v0.z;

  const nx = e1y * e2z - e1z * e2y;
  const ny = e1z * e2x - e1x * e2z;
  const nz = e1x * e2y - e1y * e2x;
  const len = Math.hypot(nx, ny, nz);
  if (!Number.isFinite(len) || len <= 1e-12) return null;

  return {
    normal: { x: nx / len, y: ny / len, z: nz / len },
    v0,
    v1,
    v2,
  };
}

function pushTri(triangles: StlTriangle[], v0: Vec3, v1: Vec3, v2: Vec3): void {
  const tri = makeTriangle(v0, v1, v2);
  if (tri) triangles.push(tri);
}

/**
 * Extrude a 2D scalar field into a strictly watertight 2.5D manifold triangle mesh
 * in millimeter right-handed CAD coordinates (x in [0, W], y in [0, H], z up).
 */
export function buildExtrudedMesh(
  field: Float32Array,
  cols: number,
  rows: number,
  options: ExtrudeOptions = {},
): ExtrudedMesh {
  const plateWidthMm = options.plateWidthMm ?? PLATE_WIDTH_MM;
  const plateHeightMm = options.plateHeightMm ?? PLATE_HEIGHT_MM;
  const extrusionHeightMm = Math.max(0.2, options.extrusionHeightMm ?? 2.5);
  const includeBaseplate = options.includeBaseplate ?? false;
  const baseplateMm = includeBaseplate ? Math.max(0.2, options.baseplateMm ?? 1.0) : 0;

  const zBottom = 0;
  const zScaffoldBase = baseplateMm;
  const zTop = baseplateMm + extrusionHeightMm;

  const triangles: StlTriangle[] = [];
  const toCadY = (yScreen: number): number => plateHeightMm - yScreen;

  const emitHorizontalPoly = (poly: Point2D[], z: number, upward: boolean) => {
    if (poly.length < 3) return;
    const p0: Vec3 = { x: poly[0].x, y: toCadY(poly[0].y), z };
    for (let i = 1; i < poly.length - 1; i++) {
      const p1: Vec3 = { x: poly[i].x, y: toCadY(poly[i].y), z };
      const p2: Vec3 = { x: poly[i + 1].x, y: toCadY(poly[i + 1].y), z };
      if (upward) {
        pushTri(triangles, p0, p1, p2);
      } else {
        pushTri(triangles, p0, p2, p1);
      }
    }
  };

  const emitVerticalWall = (a: Point2D, b: Point2D, z0: number, z1: number) => {
    const aBot: Vec3 = { x: a.x, y: toCadY(a.y), z: z0 };
    const bBot: Vec3 = { x: b.x, y: toCadY(b.y), z: z0 };
    const bTop: Vec3 = { x: b.x, y: toCadY(b.y), z: z1 };
    const aTop: Vec3 = { x: a.x, y: toCadY(a.y), z: z1 };
    pushTri(triangles, aBot, bBot, bTop);
    pushTri(triangles, aBot, bTop, aTop);
  };

  forEachMarchingCell(field, cols, rows, options, (cell) => {
    for (const poly of cell.solidPolys) {
      emitHorizontalPoly(poly, zTop, true);
      if (!includeBaseplate) {
        emitHorizontalPoly(poly, zBottom, false);
      }
    }

    for (const [a, b] of cell.segments) {
      emitVerticalWall(a, b, zScaffoldBase, zTop);
    }

    if (includeBaseplate) {
      const tl: Point2D = { x: cell.x0, y: cell.y0 };
      const bl: Point2D = { x: cell.x0, y: cell.y1 };
      const br: Point2D = { x: cell.x1, y: cell.y1 };
      const tr: Point2D = { x: cell.x1, y: cell.y0 };

      // Full baseplate bottom at z = 0 (downward normal)
      emitHorizontalPoly([tl, bl, br, tr], zBottom, false);

      // Complementary void top of baseplate at z = baseplateMm (upward normal)
      for (const poly of cell.voidPolys) {
        emitHorizontalPoly(poly, zScaffoldBase, true);
      }

      // Outer perimeter walls of the baseplate from z = 0 to z = baseplateMm
      // Note: screen-border edges are strictly void, so segments along perimeter have baseplate interior on the LEFT
      if (cell.c === -1) {
        emitVerticalWall(tl, bl, zBottom, zScaffoldBase);
      }
      if (cell.r === rows - 1) {
        emitVerticalWall(bl, br, zBottom, zScaffoldBase);
      }
      if (cell.c === cols - 1) {
        emitVerticalWall(br, tr, zBottom, zScaffoldBase);
      }
      if (cell.r === -1) {
        emitVerticalWall(tr, tl, zBottom, zScaffoldBase);
      }
    }
  });

  const boundsMm = computeBounds(triangles);
  return {
    triangles,
    triangleCount: triangles.length,
    boundsMm,
    plateWidthMm,
    plateHeightMm,
    extrusionHeightMm,
    baseplateMm,
    includeBaseplate,
  };
}

function computeBounds(triangles: StlTriangle[]): BoundingBoxMm {
  if (triangles.length === 0) {
    return { minX: 0, maxX: 0, minY: 0, maxY: 0, minZ: 0, maxZ: 0 };
  }
  let minX = Number.POSITIVE_INFINITY;
  let maxX = Number.NEGATIVE_INFINITY;
  let minY = Number.POSITIVE_INFINITY;
  let maxY = Number.NEGATIVE_INFINITY;
  let minZ = Number.POSITIVE_INFINITY;
  let maxZ = Number.NEGATIVE_INFINITY;

  const visit = (v: Vec3) => {
    if (v.x < minX) minX = v.x;
    if (v.x > maxX) maxX = v.x;
    if (v.y < minY) minY = v.y;
    if (v.y > maxY) maxY = v.y;
    if (v.z < minZ) minZ = v.z;
    if (v.z > maxZ) maxZ = v.z;
  };

  for (const t of triangles) {
    visit(t.v0);
    visit(t.v1);
    visit(t.v2);
  }

  return { minX, maxX, minY, maxY, minZ, maxZ };
}

function vecKey(v: Vec3): string {
  return `${Math.round(v.x * 1e5)}_${Math.round(v.y * 1e5)}_${Math.round(v.z * 1e5)}`;
}

export function checkMeshWatertight(mesh: ExtrudedMesh): WatertightCheckResult {
  const directedCounts = new Map<string, number>();
  let totalDirectedEdges = 0;
  let nonUnitNormals = 0;
  let nonFiniteValues = 0;

  const checkVec = (v: Vec3) => {
    if (!Number.isFinite(v.x) || !Number.isFinite(v.y) || !Number.isFinite(v.z)) {
      nonFiniteValues++;
    }
  };

  for (const tri of mesh.triangles) {
    checkVec(tri.normal);
    checkVec(tri.v0);
    checkVec(tri.v1);
    checkVec(tri.v2);
    const nLen = Math.hypot(tri.normal.x, tri.normal.y, tri.normal.z);
    if (!Number.isFinite(nLen) || Math.abs(nLen - 1) > 1e-4) {
      nonUnitNormals++;
    }

    const k0 = vecKey(tri.v0);
    const k1 = vecKey(tri.v1);
    const k2 = vecKey(tri.v2);

    const edges: [string, string][] = [
      [k0, k1],
      [k1, k2],
      [k2, k0],
    ];
    for (const [a, b] of edges) {
      const key = `${a}->${b}`;
      directedCounts.set(key, (directedCounts.get(key) ?? 0) + 1);
      totalDirectedEdges++;
    }
  }

  let unpairedEdges = 0;
  let duplicateEdges = 0;

  for (const [key, count] of directedCounts.entries()) {
    if (count > 1) duplicateEdges += count - 1;
    const sep = key.indexOf('->');
    const a = key.slice(0, sep);
    const b = key.slice(sep + 2);
    const twin = `${b}->${a}`;
    if (directedCounts.get(twin) !== count) {
      unpairedEdges++;
    }
  }

  return {
    isWatertight:
      mesh.triangleCount > 0 &&
      unpairedEdges === 0 &&
      duplicateEdges === 0 &&
      nonUnitNormals === 0 &&
      nonFiniteValues === 0,
    totalDirectedEdges,
    unpairedEdges,
    duplicateEdges,
    nonUnitNormals,
    nonFiniteValues,
  };
}

export function exportStlBinary(
  mesh: ExtrudedMesh,
  headerLabel = 'Morphogenesis Lab 2.5D Bio-CAD STL',
): Uint8Array {
  const byteLength = 84 + mesh.triangleCount * 50;
  const buffer = new ArrayBuffer(byteLength);
  const view = new DataView(buffer);
  const bytes = new Uint8Array(buffer);

  const headerText = headerLabel.slice(0, 79);
  for (let i = 0; i < headerText.length; i++) {
    bytes[i] = headerText.charCodeAt(i) & 0x7f;
  }
  view.setUint32(80, mesh.triangleCount, true);

  let offset = 84;
  for (const tri of mesh.triangles) {
    view.setFloat32(offset, tri.normal.x, true);
    view.setFloat32(offset + 4, tri.normal.y, true);
    view.setFloat32(offset + 8, tri.normal.z, true);

    view.setFloat32(offset + 12, tri.v0.x, true);
    view.setFloat32(offset + 16, tri.v0.y, true);
    view.setFloat32(offset + 20, tri.v0.z, true);

    view.setFloat32(offset + 24, tri.v1.x, true);
    view.setFloat32(offset + 28, tri.v1.y, true);
    view.setFloat32(offset + 32, tri.v1.z, true);

    view.setFloat32(offset + 36, tri.v2.x, true);
    view.setFloat32(offset + 40, tri.v2.y, true);
    view.setFloat32(offset + 44, tri.v2.z, true);

    view.setUint16(offset + 48, 0, true);
    offset += 50;
  }

  return bytes;
}

export function exportStlAscii(
  mesh: ExtrudedMesh,
  solidName = 'morphogenesis_scaffold',
): string {
  const safeName = solidName.replace(/[^a-zA-Z0-9_-]/g, '_');
  const lines: string[] = [`solid ${safeName}`];
  const fmt = (n: number) => n.toFixed(6);

  for (const tri of mesh.triangles) {
    lines.push(
      `  facet normal ${fmt(tri.normal.x)} ${fmt(tri.normal.y)} ${fmt(tri.normal.z)}`,
    );
    lines.push('    outer loop');
    lines.push(`      vertex ${fmt(tri.v0.x)} ${fmt(tri.v0.y)} ${fmt(tri.v0.z)}`);
    lines.push(`      vertex ${fmt(tri.v1.x)} ${fmt(tri.v1.y)} ${fmt(tri.v1.z)}`);
    lines.push(`      vertex ${fmt(tri.v2.x)} ${fmt(tri.v2.y)} ${fmt(tri.v2.z)}`);
    lines.push('    endloop');
    lines.push('  endfacet');
  }

  lines.push(`endsolid ${safeName}`);
  return lines.join('\n');
}
