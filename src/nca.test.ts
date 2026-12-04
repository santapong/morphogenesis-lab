import { describe, expect, it } from 'vitest';
import {
  applyScalpelFractionCut,
  computeNcaMetrics,
  createNcaState,
  NCA_PACKS,
  stepNca,
  verifyNcaBounds,
  type NcaPackId,
} from './nca';
import targetRingJson from './weights/target-ring.json';
import softGripperJson from './weights/soft-gripper.json';
import porousPatchJson from './weights/porous-patch.json';

const RAW_JSON_PACKS: Record<NcaPackId, unknown> = {
  'target-ring': targetRingJson,
  'soft-gripper': softGripperJson,
  'porous-patch': porousPatchJson,
};

describe('Self-Healing 16-channel Sobel Neural Cellular Automata', () => {
  const packIds: NcaPackId[] = ['target-ring', 'soft-gripper', 'porous-patch'];

  it.each(packIds)(
    'pack %s stays compact (<45 KB) and reduces L2 error >= 75% within 120 async ticks after a 35% cut',
    (packId) => {
      const jsonSize = new TextEncoder().encode(
        JSON.stringify(RAW_JSON_PACKS[packId]),
      ).length;
      expect(jsonSize).toBeLessThan(45 * 1024);

      const weights = NCA_PACKS[packId];
      expect(weights.w1.length).toBe(64 * 48);
      expect(weights.w2.length).toBe(16 * 64);

      const state = createNcaState(packId, 123);
      stepNca(state, weights, 96);

      const preBounds = verifyNcaBounds(state);
      const preMetrics = computeNcaMetrics(state, weights);
      expect(preBounds.finite).toBe(true);
      expect(preMetrics.aliveCells).toBeGreaterThan(50);

      // Erase 35% of living tissue with deterministic Scalpel Cut
      const cutInfo = applyScalpelFractionCut(state, weights, 0.35, 'right-half');
      expect(cutInfo.erasedFraction).toBeGreaterThanOrEqual(0.3);
      expect(cutInfo.erasedFraction).toBeLessThanOrEqual(0.4);
      expect(cutInfo.cutL2).toBeGreaterThan(preMetrics.l2Error);

      // Run 120 asynchronous updates (p = 0.5)
      stepNca(state, weights, 120);

      const postBounds = verifyNcaBounds(state);
      const postMetrics = computeNcaMetrics(state, weights);

      expect(postBounds.finite).toBe(true);
      expect(postMetrics.recoveryPct).not.toBeNull();
      expect(postMetrics.recoveryPct!).toBeGreaterThanOrEqual(75.0);
      expect(postMetrics.l2Error).toBeLessThanOrEqual(0.25 * cutInfo.cutL2);
    },
  );
});
