import { describe, expect, it } from 'vitest';
import {
  computeSwarmMetrics,
  createSwarmState,
  damageSwarmFraction,
  stepSwarmGnca,
  type SwarmMorphology,
} from './swarm-gnca';

describe('Decentralized Swarm Graph-NCA', () => {
  const morphologies: SwarmMorphology[] = ['ring', 'bridge', 'gripper'];

  it.each(morphologies)(
    'converges to coherent %s morphology and self-heals after 25%% robot deletion',
    (morph) => {
      const state = createSwarmState(morph, {
        robotCount: 36,
        commRadius: 122,
        seed: 1207,
      });

      stepSwarmGnca(state, 160);
      const converged = computeSwarmMetrics(state);
      expect(converged.activeCount).toBe(36);
      expect(converged.connectedComponents).toBe(1);
      expect(converged.morphologyScorePct).toBeGreaterThanOrEqual(70);

      // Delete 25% of robots
      const removed = damageSwarmFraction(state, 0.25);
      expect(removed).toBe(9);
      const damaged = computeSwarmMetrics(state);
      expect(damaged.activeCount).toBe(27);

      // Run decentralized local recovery ticks
      stepSwarmGnca(state, 200);
      const healed = computeSwarmMetrics(state);

      expect(healed.connectedComponents).toBe(1);
      expect(healed.morphologyScorePct).toBeGreaterThan(damaged.morphologyScorePct);
      expect(healed.morphologyScorePct).toBeGreaterThanOrEqual(70);
    },
  );
});
