import { describe, expect, it } from 'vitest';
import {
  applyAnisotropyPreset,
  computeCflNumber,
  createGrayScottState,
  GRAY_SCOTT_PRESETS,
  paintAnisotropy,
  seedGrayScott,
  stepGrayScott,
  verifyGrayScottBounds,
  type GrayScottPresetId,
} from './grayscott';

describe('Gray-Scott anisotropic PDE solver', () => {
  it.each(Object.keys(GRAY_SCOTT_PRESETS) as GrayScottPresetId[])(
    'remains finite and bounded in [0, 1] over 2,000 ticks for preset %s',
    (presetId) => {
      const state = createGrayScottState({
        cols: 96,
        rows: 64,
        presetId,
        seed: 1207,
      });

      stepGrayScott(state, 2000);
      const bounds = verifyGrayScottBounds(state);

      expect(state.stepCount).toBe(2000);
      expect(bounds.finite).toBe(true);
      expect(bounds.inBounds).toBe(true);
      expect(bounds.uMin).toBeGreaterThanOrEqual(0);
      expect(bounds.uMax).toBeLessThanOrEqual(1);
      expect(bounds.vMin).toBeGreaterThanOrEqual(0);
      expect(bounds.vMax).toBeGreaterThan(0.2);
    },
  );

  it('enforces CFL stability via automatic substepping for oversized dt and full anisotropy', () => {
    const state = createGrayScottState({
      cols: 64,
      rows: 48,
      presetId: 'coral',
      params: { dt: 4.0 },
      seed: 42,
    });
    applyAnisotropyPreset(state, 'radial', 1.0);

    const rawCfl = computeCflNumber(state.params, 1.0);
    expect(rawCfl).toBeGreaterThan(0.25);

    stepGrayScott(state, 200);
    const bounds = verifyGrayScottBounds(state);

    expect(state.lastSubsteps).toBeGreaterThan(1);
    expect(state.lastCfl).toBeLessThan(0.25);
    expect(bounds.finite).toBe(true);
    expect(bounds.inBounds).toBe(true);
  });

  it('aligns pattern gradients along directional anisotropy tensor D(x)', () => {
    const measureGradRatio = (mode: 'horizontal' | 'vertical') => {
      const state = createGrayScottState({
        cols: 80,
        rows: 80,
        presetId: 'labyrinth',
        seed: 77,
      });
      seedGrayScott(state, 77, 'multi');

      if (mode === 'horizontal') {
        applyAnisotropyPreset(state, 'horizontal', 0.95);
      } else {
        for (let r = 0; r < state.rows; r++) {
          for (let c = 0; c < state.cols; c++) {
            paintAnisotropy(state, c, r, 0, 1, 2, 0.95);
          }
        }
        for (let i = 0; i < state.anisoX.length; i++) {
          state.anisoX[i] = 0;
          state.anisoY[i] = 0.95;
        }
      }

      stepGrayScott(state, 700);

      let sumGx = 0;
      let sumGy = 0;
      for (let r = 1; r < state.rows - 1; r++) {
        for (let c = 1; c < state.cols - 1; c++) {
          const i = r * state.cols + c;
          sumGx += Math.abs(state.v[i + 1] - state.v[i - 1]);
          sumGy += Math.abs(state.v[i + state.cols] - state.v[i - state.cols]);
        }
      }
      return sumGy / Math.max(1e-6, sumGx);
    };

    const horizRatio = measureGradRatio('horizontal');
    const vertRatio = measureGradRatio('vertical');

    // Horizontal diffusion produces horizontally oriented channels (larger |dv/dy| / |dv/dx|) than vertical
    expect(horizRatio).toBeGreaterThan(1.15);
    expect(vertRatio).toBeLessThan(0.85);
    expect(horizRatio).toBeGreaterThan(vertRatio);
  });
});
