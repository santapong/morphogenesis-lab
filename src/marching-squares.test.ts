import { describe, expect, it } from 'vitest';
import {
  computeFabricationMetrics,
  extractIsoContours,
} from './marching-squares';

describe('Marching Squares & Bio-CAD fabrication metrics', () => {
  it.each([1, 2, 3, 4, 8])(
    'measures exact wall thickness for synthetic vertical bar of width %i cells',
    (widthCells) => {
      const cols = 40;
      const rows = 40;
      const field = new Float32Array(cols * rows);
      for (let r = 5; r < 35; r++) {
        for (let c = 10; c < 10 + widthCells; c++) {
          field[r * cols + c] = 1.0;
        }
      }

      const metrics = computeFabricationMetrics(field, cols, rows, {
        plateWidthMm: 20, // 0.5 mm per cell
        plateHeightMm: 20,
        isoLevel: 0.5,
        printerProfile: 'sla',
      });

      expect(metrics.connectedComponents).toBe(1);
      expect(metrics.floatingIslands).toBe(0);
      expect(metrics.minWallThicknessMm).toBeCloseTo(widthCells * 0.5, 2);
    },
  );

  it('detects disconnected floating islands and flags unprintable SLA/FDM geometry', () => {
    const cols = 40;
    const rows = 40;
    const field = new Float32Array(cols * rows);

    // Main block (10x10)
    for (let r = 5; r < 15; r++) {
      for (let c = 5; c < 15; c++) {
        field[r * cols + c] = 1.0;
      }
    }
    // Floating island (6x6)
    for (let r = 24; r < 30; r++) {
      for (let c = 24; c < 30; c++) {
        field[r * cols + c] = 1.0;
      }
    }

    const metrics = computeFabricationMetrics(field, cols, rows, {
      plateWidthMm: 40,
      plateHeightMm: 40,
      isoLevel: 0.5,
      printerProfile: 'fdm',
    });

    expect(metrics.connectedComponents).toBe(2);
    expect(metrics.floatingIslands).toBe(1);
    expect(metrics.printabilityStatus).toBe('fail');
    expect(metrics.warnings.some((w) => w.includes('floating island'))).toBe(true);
  });

  it('enforces FDM 0.4 mm minimum wall threshold vs SLA 0.1 mm threshold', () => {
    const cols = 40;
    const rows = 40;
    const field = new Float32Array(cols * rows);
    // 1-cell bar on a 10x10 mm plate -> 0.25 mm/cell wall
    for (let r = 6; r < 34; r++) {
      field[r * cols + 20] = 1.0;
    }

    const slaMetrics = computeFabricationMetrics(field, cols, rows, {
      plateWidthMm: 10,
      plateHeightMm: 10,
      isoLevel: 0.5,
      printerProfile: 'sla',
    });
    const fdmMetrics = computeFabricationMetrics(field, cols, rows, {
      plateWidthMm: 10,
      plateHeightMm: 10,
      isoLevel: 0.5,
      printerProfile: 'fdm',
    });

    expect(slaMetrics.minWallThicknessMm).toBeCloseTo(0.25, 2);
    expect(slaMetrics.printabilityStatus).not.toBe('fail');
    expect(fdmMetrics.printabilityStatus).toBe('fail');
  });

  it('computes porosity, closed contours, and specific surface area accurately', () => {
    const cols = 40;
    const rows = 40;
    const field = new Float32Array(cols * rows);
    // 20x20 solid square inside 40x40 grid (1.0 mm/cell on 40x40 mm plate)
    for (let r = 10; r < 30; r++) {
      for (let c = 10; c < 30; c++) {
        field[r * cols + c] = 1.0;
      }
    }

    const contours = extractIsoContours(field, cols, rows, {
      plateWidthMm: 40,
      plateHeightMm: 40,
      isoLevel: 0.5,
    });
    const metrics = computeFabricationMetrics(field, cols, rows, {
      plateWidthMm: 40,
      plateHeightMm: 40,
      isoLevel: 0.5,
    });

    expect(contours.length).toBe(1);
    expect(contours[0].isHole).toBe(false);
    expect(metrics.porosityPct).toBeCloseTo(75.0, 1);
    expect(metrics.solidAreaMm2).toBeGreaterThan(380);
    expect(metrics.solidAreaMm2).toBeLessThan(420);
    expect(metrics.specificSurfaceAreaPerMm).toBeGreaterThan(0.18);
    expect(metrics.specificSurfaceAreaPerMm).toBeLessThan(0.23);
  });
});
