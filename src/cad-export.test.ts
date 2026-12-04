import { describe, expect, it } from 'vitest';
import {
  buildExtrudedMesh,
  checkMeshWatertight,
  exportCadSvg,
  exportStlAscii,
  exportStlBinary,
} from './cad-export';
import { createGrayScottState, stepGrayScott } from './grayscott';
import {
  computeFabricationMetrics,
  extractIsoContours,
  PLATE_HEIGHT_MM,
  PLATE_WIDTH_MM,
} from './marching-squares';

describe('1:1 mm SVG and watertight 2.5D STL CAD export', () => {
  it('exports watertight binary & ASCII STL and valid 1:1 mm SVG for a hollow ring', () => {
    const cols = 48;
    const rows = 48;
    const field = new Float32Array(cols * rows);
    const cx = (cols - 1) * 0.5;
    const cy = (rows - 1) * 0.5;

    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const d = Math.hypot(c - cx, r - cy);
        field[r * cols + c] = d >= 7 && d <= 16 ? 1.0 : 0.0;
      }
    }

    const contours = extractIsoContours(field, cols, rows, {
      plateWidthMm: 48,
      plateHeightMm: 48,
      isoLevel: 0.5,
    });
    const metrics = computeFabricationMetrics(field, cols, rows, {
      plateWidthMm: 48,
      plateHeightMm: 48,
      isoLevel: 0.5,
    });

    expect(contours.length).toBe(2);
    expect(contours.filter((c) => !c.isHole).length).toBe(1);
    expect(contours.filter((c) => c.isHole).length).toBe(1);

    const svg = exportCadSvg(contours, metrics, {
      plateWidthMm: 48,
      plateHeightMm: 48,
      title: 'Ring Test',
    });
    expect(svg).toContain('width="48mm"');
    expect(svg).toContain('height="48mm"');
    expect(svg).toContain('viewBox="0 0 48 48"');
    expect(svg).toContain('id="cut-contours"');

    // Without baseplate
    const meshNoBase = buildExtrudedMesh(field, cols, rows, {
      plateWidthMm: 48,
      plateHeightMm: 48,
      isoLevel: 0.5,
      extrusionHeightMm: 3.0,
      includeBaseplate: false,
    });
    const wtNoBase = checkMeshWatertight(meshNoBase);
    expect(meshNoBase.triangleCount).toBeGreaterThan(0);
    expect(wtNoBase.isWatertight).toBe(true);
    expect(wtNoBase.unpairedEdges).toBe(0);
    expect(wtNoBase.nonUnitNormals).toBe(0);
    expect(meshNoBase.boundsMm.minZ).toBeCloseTo(0, 5);
    expect(meshNoBase.boundsMm.maxZ).toBeCloseTo(3.0, 5);

    // With 1.0 mm baseplate -> exact 48 x 48 x 4.0 mm bounding box
    const meshBase = buildExtrudedMesh(field, cols, rows, {
      plateWidthMm: 48,
      plateHeightMm: 48,
      isoLevel: 0.5,
      extrusionHeightMm: 3.0,
      baseplateMm: 1.0,
      includeBaseplate: true,
    });
    const wtBase = checkMeshWatertight(meshBase);
    expect(meshBase.triangleCount).toBeGreaterThan(0);
    expect(wtBase.isWatertight).toBe(true);
    expect(wtBase.unpairedEdges).toBe(0);
    expect(wtBase.nonUnitNormals).toBe(0);
    expect(meshBase.boundsMm.minX).toBeCloseTo(0, 5);
    expect(meshBase.boundsMm.maxX).toBeCloseTo(48, 5);
    expect(meshBase.boundsMm.minY).toBeCloseTo(0, 5);
    expect(meshBase.boundsMm.maxY).toBeCloseTo(48, 5);
    expect(meshBase.boundsMm.minZ).toBeCloseTo(0, 5);
    expect(meshBase.boundsMm.maxZ).toBeCloseTo(4.0, 5);

    const bin = exportStlBinary(meshBase, 'RingSTL');
    expect(bin.byteLength).toBe(84 + meshBase.triangleCount * 50);
    const dv = new DataView(bin.buffer);
    expect(dv.getUint32(80, true)).toBe(meshBase.triangleCount);

    const ascii = exportStlAscii(meshBase, 'RingSTL');
    expect(ascii.startsWith('solid RingSTL')).toBe(true);
    expect(ascii.endsWith('endsolid RingSTL')).toBe(true);
    expect(ascii.match(/facet normal /g)?.length).toBe(meshBase.triangleCount);
  });

  it('exports watertight 90x60 mm STL and SVG from Gray-Scott coral scaffold', () => {
    const state = createGrayScottState({
      cols: 90,
      rows: 60,
      presetId: 'coral',
      seed: 1207,
    });
    stepGrayScott(state, 420);

    const opts = {
      plateWidthMm: PLATE_WIDTH_MM,
      plateHeightMm: PLATE_HEIGHT_MM,
      isoLevel: 0.23,
      extrusionHeightMm: 2.5,
      baseplateMm: 1.0,
      includeBaseplate: true,
    };

    const contours = extractIsoContours(state.v, state.cols, state.rows, opts);
    const metrics = computeFabricationMetrics(state.v, state.cols, state.rows, opts);
    const svg = exportCadSvg(contours, metrics, {
      plateWidthMm: PLATE_WIDTH_MM,
      plateHeightMm: PLATE_HEIGHT_MM,
    });

    expect(svg).toContain('width="90mm"');
    expect(svg).toContain('height="60mm"');
    expect(svg).toContain('viewBox="0 0 90 60"');

    const mesh = buildExtrudedMesh(state.v, state.cols, state.rows, opts);
    const wt = checkMeshWatertight(mesh);
    expect(mesh.triangleCount).toBeGreaterThan(100);
    expect(wt.isWatertight).toBe(true);
    expect(wt.unpairedEdges).toBe(0);
    expect(wt.nonUnitNormals).toBe(0);
    expect(wt.nonFiniteValues).toBe(0);
    expect(mesh.boundsMm.minX).toBeCloseTo(0, 5);
    expect(mesh.boundsMm.maxX).toBeCloseTo(90, 5);
    expect(mesh.boundsMm.minY).toBeCloseTo(0, 5);
    expect(mesh.boundsMm.maxY).toBeCloseTo(60, 5);
    expect(mesh.boundsMm.minZ).toBeCloseTo(0, 5);
    expect(mesh.boundsMm.maxZ).toBeCloseTo(3.5, 5);
  });
});
