import { createRandom, normalizeSeed } from './random';

export type SwarmMorphology = 'ring' | 'bridge' | 'gripper';

export const ARENA_WIDTH = 900;
export const ARENA_HEIGHT = 600;
export const DEFAULT_COMM_RADIUS = 122;
export const DEFAULT_ROBOT_COUNT = 36;

export interface RobotNode {
  id: number;
  x: number;
  y: number;
  vx: number;
  vy: number;
  m1: number;
  m2: number;
  cx: number;
  cy: number;
  polarity: number;
  boundary: number;
  degree: number;
}

export interface DeletedMarker {
  x: number;
  y: number;
  age: number;
}

export interface SwarmGncaState {
  morphology: SwarmMorphology;
  robots: RobotNode[];
  commRadius: number;
  initialCount: number;
  nextId: number;
  tick: number;
  seed: number;
  bankLeft: { x: number; y: number };
  bankRight: { x: number; y: number };
  wrist: { x: number; y: number };
  payload: { x: number; y: number; radius: number };
  deletedMarkers: DeletedMarker[];
  scoreHistory: number[];
  lastDamageScore: number | null;
}

export interface SwarmMetrics {
  activeCount: number;
  initialCount: number;
  meanDegree: number;
  connectedComponents: number;
  edgeCount: number;
  connectivityPct: number;
  morphologyScorePct: number;
  postDamageDeltaPct: number | null;
}

interface LocalNeighbor {
  idx: number;
  dx: number;
  dy: number;
  dist: number;
}

function clamp(v: number, lo: number, hi: number): number {
  if (v <= lo) return lo;
  if (v >= hi) return hi;
  return v;
}

export function createSwarmState(
  morphology: SwarmMorphology = 'ring',
  options: { robotCount?: number; commRadius?: number; seed?: number } = {},
): SwarmGncaState {
  const count = clamp(Math.round(options.robotCount ?? DEFAULT_ROBOT_COUNT), 25, 50);
  const commRadius = clamp(options.commRadius ?? DEFAULT_COMM_RADIUS, 70, 180);
  const seed = normalizeSeed(options.seed ?? 1207);
  const rng = createRandom(seed);

  const bankLeft = { x: 140, y: 300 };
  const bankRight = { x: 760, y: 300 };
  const wrist = { x: 205, y: 300 };
  const payload = { x: 585, y: 300, radius: 58 };

  const robots: RobotNode[] = [];

  for (let i = 0; i < count; i++) {
    let x: number;
    let y: number;
    let polarity = 1;

    if (morphology === 'ring') {
      const ang = (2 * Math.PI * i) / count + (rng() - 0.5) * 0.28;
      const rad = 60 + rng() * 65;
      x = ARENA_WIDTH * 0.5 + rad * Math.cos(ang);
      y = ARENA_HEIGHT * 0.5 + rad * Math.sin(ang);
    } else if (morphology === 'bridge') {
      const t = count > 1 ? i / (count - 1) : 0.5;
      x = bankLeft.x + 15 + t * (bankRight.x - bankLeft.x - 30) + (rng() - 0.5) * 32;
      y = 300 + (rng() - 0.5) * 140;
      polarity = y < 300 ? 1 : -1;
    } else {
      x = 205 + rng() * 340;
      y = 300 + (rng() - 0.5) * 200;
      polarity = i % 2 === 0 ? 1 : -1;
    }

    robots.push({
      id: i + 1,
      x: clamp(x, 30, ARENA_WIDTH - 30),
      y: clamp(y, 30, ARENA_HEIGHT - 30),
      vx: 0,
      vy: 0,
      m1: 0,
      m2: 0,
      cx: x,
      cy: y,
      polarity,
      boundary: 0,
      degree: 0,
    });
  }

  return {
    morphology,
    robots,
    commRadius,
    initialCount: count,
    nextId: count + 1,
    tick: 0,
    seed,
    bankLeft,
    bankRight,
    wrist,
    payload,
    deletedMarkers: [],
    scoreHistory: [],
    lastDamageScore: null,
  };
}

export function spawnRobot(state: SwarmGncaState, x: number, y: number): RobotNode {
  const rx = clamp(x, 25, ARENA_WIDTH - 25);
  const ry = clamp(y, 25, ARENA_HEIGHT - 25);
  const node: RobotNode = {
    id: state.nextId++,
    x: rx,
    y: ry,
    vx: 0,
    vy: 0,
    m1: 0.2,
    m2: 0.2,
    cx: rx,
    cy: ry,
    polarity: ry < 300 ? 1 : -1,
    boundary: 0.5,
    degree: 0,
  };
  state.robots.push(node);
  return node;
}

export function deleteRobotsInRadius(
  state: SwarmGncaState,
  x: number,
  y: number,
  radius: number,
): number {
  const before = state.robots.length;
  const rSq = radius * radius;
  const survivors: RobotNode[] = [];

  for (const robot of state.robots) {
    const dx = robot.x - x;
    const dy = robot.y - y;
    if (dx * dx + dy * dy <= rSq && survivors.length + (before - survivors.length) > 6) {
      state.deletedMarkers.push({ x: robot.x, y: robot.y, age: 0 });
    } else {
      survivors.push(robot);
    }
  }

  const removed = before - survivors.length;
  if (removed > 0) {
    state.robots = survivors;
    state.lastDamageScore = computeSwarmMetrics(state).morphologyScorePct;
  }
  return removed;
}

export function damageSwarmFraction(
  state: SwarmGncaState,
  fraction = 0.25,
  zone: 'right' | 'center' | 'upper' = state.morphology === 'bridge'
    ? 'center'
    : state.morphology === 'gripper'
      ? 'upper'
      : 'right',
): number {
  const n = state.robots.length;
  const removeCount = Math.min(n - 6, Math.max(1, Math.round(n * fraction)));
  if (removeCount <= 0) return 0;

  const ranked = state.robots.map((r, idx) => {
    let key = 0;
    if (zone === 'right') key = -r.x;
    else if (zone === 'center') key = Math.abs(r.x - ARENA_WIDTH * 0.5);
    else key = r.y; // 'upper' smallest y first
    return { idx, key };
  });
  ranked.sort((a, b) => a.key - b.key);

  const dropSet = new Set<number>();
  for (let i = 0; i < removeCount; i++) {
    dropSet.add(ranked[i].idx);
  }

  const survivors: RobotNode[] = [];
  for (let i = 0; i < n; i++) {
    const r = state.robots[i];
    if (dropSet.has(i)) {
      state.deletedMarkers.push({ x: r.x, y: r.y, age: 0 });
    } else {
      survivors.push(r);
    }
  }

  state.robots = survivors;
  state.lastDamageScore = computeSwarmMetrics(state).morphologyScorePct;
  return removeCount;
}

export function moveGripperPayload(state: SwarmGncaState, x: number, y: number): void {
  state.payload.x = clamp(x, 380, ARENA_WIDTH - 110);
  state.payload.y = clamp(y, 130, ARENA_HEIGHT - 130);
}

function buildLocalNeighborhoods(
  robots: RobotNode[],
  commRadius: number,
): LocalNeighbor[][] {
  const n = robots.length;
  const lists: LocalNeighbor[][] = Array.from({ length: n }, () => []);
  const rSq = commRadius * commRadius;

  for (let i = 0; i < n; i++) {
    const a = robots[i];
    for (let j = i + 1; j < n; j++) {
      const b = robots[j];
      const dx = b.x - a.x;
      const dy = b.y - a.y;
      const dSq = dx * dx + dy * dy;
      if (dSq <= rSq) {
        const dist = Math.sqrt(dSq);
        lists[i].push({ idx: j, dx, dy, dist });
        lists[j].push({ idx: i, dx: -dx, dy: -dy, dist });
      }
    }
  }

  for (let i = 0; i < n; i++) {
    lists[i].sort((u, v) => u.dist - v.dist);
  }
  return lists;
}

export function stepSwarmGnca(state: SwarmGncaState, steps = 1): void {
  const R = state.commRadius;

  for (let iter = 0; iter < steps; iter++) {
    const robots = state.robots;
    const n = robots.length;
    if (n === 0) break;

    const nbrLists = buildLocalNeighborhoods(robots, R);

    const nextM1 = new Float64Array(n);
    const nextM2 = new Float64Array(n);
    const nextCx = new Float64Array(n);
    const nextCy = new Float64Array(n);
    const nextPol = new Float64Array(n);
    const nextBoundary = new Float64Array(n);
    const nextFx = new Float64Array(n);
    const nextFy = new Float64Array(n);

    // Phase 1: Purely local message passing & morphogen diffusion on N_R(i)
    for (let i = 0; i < n; i++) {
      const r = robots[i];
      const nbrs = nbrLists[i];
      r.degree = nbrs.length;

      let uxSum = 0;
      let uySum = 0;
      for (const nb of nbrs) {
        if (nb.dist > 1e-5) {
          uxSum += nb.dx / nb.dist;
          uySum += nb.dy / nb.dist;
        }
      }
      nextBoundary[i] = nbrs.length > 0 ? Math.hypot(uxSum, uySum) / nbrs.length : 1;

      if (state.morphology === 'ring') {
        if (nbrs.length > 0) {
          let sumCx = 0;
          let sumCy = 0;
          let rho = 0;
          for (const nb of nbrs) {
            sumCx += robots[nb.idx].cx;
            sumCy += robots[nb.idx].cy;
            rho += Math.max(0, 1 - nb.dist / R);
          }
          const avgCx = sumCx / nbrs.length;
          const avgCy = sumCy / nbrs.length;
          // Distributed consensus center + slow anchor pull toward component COM
          nextCx[i] = r.cx + 0.48 * (avgCx - r.cx) + 0.006 * (r.x - r.cx);
          nextCy[i] = r.cy + 0.48 * (avgCy - r.cy) + 0.006 * (r.y - r.cy);
          nextM1[i] = 0.75 * r.m1 + 0.25 * clamp(rho / 4.5, 0, 1);
          nextM2[i] = nextBoundary[i];
        } else {
          nextCx[i] = 0.9 * r.cx + 0.1 * r.x;
          nextCy[i] = 0.9 * r.cy + 0.1 * r.y;
          nextM1[i] = 0;
          nextM2[i] = 1;
        }
      } else if (state.morphology === 'bridge') {
        const dL = Math.hypot(r.x - state.bankLeft.x, r.y - state.bankLeft.y);
        const dR = Math.hypot(r.x - state.bankRight.x, r.y - state.bankRight.y);
        const cueL = Math.max(0, 1 - dL / (R * 1.15));
        const cueR = Math.max(0, 1 - dR / (R * 1.15));

        let maxN1 = 0;
        let maxN2 = 0;
        let polSum = 0;
        for (const nb of nbrs) {
          const other = robots[nb.idx];
          if (other.m1 > maxN1) maxN1 = other.m1;
          if (other.m2 > maxN2) maxN2 = other.m2;
          polSum += other.polarity;
        }
        nextM1[i] = Math.max(cueL, 0.91 * maxN1);
        nextM2[i] = Math.max(cueR, 0.91 * maxN2);
        if (nbrs.length > 0) {
          const avgPol = polSum / nbrs.length;
          nextPol[i] = r.polarity - 0.55 * avgPol >= 0 ? 1 : -1;
        } else {
          nextPol[i] = r.polarity;
        }
      } else {
        // Gripper morphology: local wrist hop morphogen m1 + payload surface cue m2 + jaw polarity
        const dw = Math.hypot(r.x - state.wrist.x, r.y - state.wrist.y);
        const cueW = Math.max(0, 1 - dw / (R * 1.4));
        const dp = Math.hypot(r.x - state.payload.x, r.y - state.payload.y);
        const cueP = Math.max(0, 1 - Math.max(0, dp - state.payload.radius) / (R * 1.3));

        let maxN1 = 0;
        let maxN2 = 0;
        let polSum = 0;
        for (const nb of nbrs) {
          const other = robots[nb.idx];
          if (other.m1 > maxN1) maxN1 = other.m1;
          if (other.m2 > maxN2) maxN2 = other.m2;
          polSum += other.polarity;
        }
        nextM1[i] = Math.max(cueW, 0.9 * maxN1);
        nextM2[i] = Math.max(cueP, 0.9 * maxN2);

        if (nbrs.length > 0) {
          const avgP = polSum / nbrs.length;
          if (dw < 190 && r.polarity * avgP > 0.05 && (r.id + state.tick) % 6 === 0) {
            nextPol[i] = -r.polarity;
          } else {
            nextPol[i] = r.polarity;
          }
        } else {
          nextPol[i] = r.polarity;
        }
      }
    }

    // Phase 2: Purely local kinematic force laws
    for (let i = 0; i < n; i++) {
      const r = robots[i];
      const nbrs = nbrLists[i];
      let fx = 0;
      let fy = 0;

      if (state.morphology === 'ring') {
        const rx = r.x - nextCx[i];
        const ry = r.y - nextCy[i];
        const rad = Math.hypot(rx, ry);
        let urx: number;
        let ury: number;
        if (rad > 1e-3) {
          urx = rx / rad;
          ury = ry / rad;
        } else {
          const ang = (r.id * 2.399963) % (2 * Math.PI);
          urx = Math.cos(ang);
          ury = Math.sin(ang);
        }
        const tx = -ury;
        const ty = urx;

        const targetR = 148;
        fx += 0.22 * (targetR - rad) * urx;
        fy += 0.22 * (targetR - rad) * ury;

        const tangRadius = Math.min(92, R * 0.78);
        for (const nb of nbrs) {
          if (nb.dist < 1e-4) continue;
          if (nb.dist < tangRadius) {
            const tang = (nb.dx * tx + nb.dy * ty) / nb.dist;
            const trep = 0.32 * (tangRadius - nb.dist) * tang;
            fx -= trep * tx;
            fy -= trep * ty;
          }
          if (nb.dist < 22) {
            const core = 0.35 * (22 - nb.dist);
            fx -= core * (nb.dx / nb.dist);
            fy -= core * (nb.dy / nb.dist);
          }
        }

        if (nbrs.length === 0) {
          fx += 0.16 * (nextCx[i] - r.x);
          fy += 0.16 * (nextCy[i] - r.y);
        }
      } else if (state.morphology === 'bridge') {
        const dL = Math.hypot(r.x - state.bankLeft.x, r.y - state.bankLeft.y);
        const dR = Math.hypot(r.x - state.bankRight.x, r.y - state.bankRight.y);
        const cueSpan = R * 1.25;

        if (dL <= cueSpan) {
          const w = Math.max(0, 1 - dL / cueSpan);
          fx += 0.08 * (state.bankLeft.x + 20 - r.x) * w;
          fy += 0.14 * (state.bankLeft.y + 18 * nextPol[i] - r.y);
        }
        if (dR <= cueSpan) {
          const w = Math.max(0, 1 - dR / cueSpan);
          fx += 0.08 * (state.bankRight.x - 20 - r.x) * w;
          fy += 0.14 * (state.bankRight.y + 18 * nextPol[i] - r.y);
        }

        if (nbrs.length > 0) {
          let leftN: LocalNeighbor | null = null;
          let rightN: LocalNeighbor | null = null;
          let sumDy = 0;

          for (const nb of nbrs) {
            sumDy += nb.dy;
            if (nb.dx < -4 && (!leftN || nb.dist < leftN.dist)) leftN = nb;
            if (nb.dx > 4 && (!rightN || nb.dist < rightN.dist)) rightN = nb;
          }

          if (leftN && rightN) {
            fx += 0.36 * (0.5 * (leftN.dx + rightN.dx));
            fy += 0.36 * (0.5 * (leftN.dy + rightN.dy));
          } else if (leftN) {
            if (leftN.dist > 36) {
              const pull = 0.28 * (leftN.dist - 36);
              fx += pull * (leftN.dx / leftN.dist);
              fy += pull * (leftN.dy / leftN.dist);
            }
            let farRight: LocalNeighbor | null = null;
            for (const nb of nbrs) {
              if (nb.dx > 28 && (!farRight || nb.dist < farRight.dist)) farRight = nb;
            }
            if (farRight) {
              const pull = 0.32 * (farRight.dist - 36);
              fx += pull * (farRight.dx / farRight.dist);
              fy += pull * (farRight.dy / farRight.dist);
            }
          } else if (rightN && rightN.dist > 36) {
            const pull = 0.28 * (rightN.dist - 36);
            fx += pull * (rightN.dx / rightN.dist);
            fy += pull * (rightN.dy / rightN.dist);
          }

          fy += 0.1 * (sumDy / nbrs.length);

          for (const nb of nbrs) {
            if (nb.dist < 1e-4) continue;
            if (nb.dist < 36) {
              const rep = 0.48 * (36 - nb.dist);
              fx -= rep * (nb.dx / nb.dist);
              fy -= rep * (nb.dy / nb.dist);
            }
          }
        }
      } else {
        // Gripper elastic jaw chains spanning Wrist -> Payload with morphogen arch envelope
        let leftSame: LocalNeighbor | null = null;
        let rightSame: LocalNeighbor | null = null;
        for (const nb of nbrs) {
          if (nextPol[nb.idx] * nextPol[i] <= 0) continue;
          if (nb.dx < -4 && (!leftSame || nb.dist < leftSame.dist)) leftSame = nb;
          if (nb.dx > 4 && (!rightSame || nb.dist < rightSame.dist)) rightSame = nb;
        }

        if (leftSame && rightSame) {
          fx += 0.36 * 0.5 * (leftSame.dx + rightSame.dx);
          fy += 0.36 * 0.5 * (leftSame.dy + rightSame.dy);
        } else if (leftSame && leftSame.dist > 38) {
          const pull = 0.25 * (leftSame.dist - 38);
          fx += pull * (leftSame.dx / leftSame.dist);
        } else if (rightSame && rightSame.dist > 38) {
          const pull = 0.25 * (rightSame.dist - 38);
          fx += pull * (rightSame.dx / rightSame.dist);
        }

        const dw = Math.hypot(r.x - state.wrist.x, r.y - state.wrist.y);
        const dp = Math.hypot(r.x - state.payload.x, r.y - state.payload.y);
        if (!leftSame || dw < 110) {
          fx += 0.14 * (state.wrist.x + 10 - r.x);
          fy += 0.14 * (state.wrist.y - nextPol[i] * 18 - r.y);
        }
        if (!rightSame || dp < state.payload.radius + 65) {
          fx += 0.16 * (state.payload.x + 15 - r.x);
          fy += 0.16 * (state.payload.y - nextPol[i] * (state.payload.radius + 16) - r.y);
        }

        const s = nextM2[i] / (nextM1[i] + nextM2[i] + 1e-4);
        let arch =
          16 +
          (state.payload.radius + 28) *
            Math.sin(Math.min(1, s * 1.12) * Math.PI * 0.8);
        if (s > 0.72) {
          arch -= (s - 0.72) * 52;
        }
        fy += 0.1 * (state.payload.y - nextPol[i] * arch - r.y);

        for (const nb of nbrs) {
          if (nb.dist < 1e-4) continue;
          const sameJaw = nextPol[i] * nextPol[nb.idx] > 0;
          const rRep = sameJaw ? 36 : 26;
          if (nb.dist < rRep) {
            const rep = 0.5 * (rRep - nb.dist);
            fx -= rep * (nb.dx / nb.dist);
            fy -= rep * (nb.dy / nb.dist);
          }
        }

        const px = r.x - state.payload.x;
        const py = r.y - state.payload.y;
        const pd = Math.hypot(px, py);
        const minClear = state.payload.radius + 14;
        if (pd < minClear && pd > 1e-4) {
          const push = 0.85 * (minClear - pd);
          fx += push * (px / pd);
          fy += push * (py / pd);
        }
      }

      nextFx[i] = fx;
      nextFy[i] = fy;
    }

    // Apply synchronous Graph-NCA state + kinematic step
    for (let i = 0; i < n; i++) {
      const r = robots[i];
      r.m1 = nextM1[i];
      r.m2 = nextM2[i];
      r.boundary = nextBoundary[i];
      if (state.morphology === 'ring') {
        r.cx = nextCx[i];
        r.cy = nextCy[i];
      } else {
        r.polarity = nextPol[i];
      }

      r.vx = 0.55 * r.vx + 0.45 * nextFx[i];
      r.vy = 0.55 * r.vy + 0.45 * nextFy[i];
      const spd = Math.hypot(r.vx, r.vy);
      if (spd > 7.5) {
        r.vx *= 7.5 / spd;
        r.vy *= 7.5 / spd;
      }

      if (state.morphology === 'bridge') {
        r.x = clamp(r.x + r.vx, state.bankLeft.x - 10, state.bankRight.x + 10);
        r.y = clamp(r.y + r.vy, 130, ARENA_HEIGHT - 130);
      } else {
        r.x = clamp(r.x + r.vx, 25, ARENA_WIDTH - 25);
        r.y = clamp(r.y + r.vy, 25, ARENA_HEIGHT - 25);
      }
    }

    // Age damage visual ripples
    for (let k = state.deletedMarkers.length - 1; k >= 0; k--) {
      state.deletedMarkers[k].age += 1;
      if (state.deletedMarkers[k].age > 110) {
        state.deletedMarkers.splice(k, 1);
      }
    }

    state.tick++;
  }

  const m = computeSwarmMetrics(state);
  state.scoreHistory.push(m.morphologyScorePct);
  if (state.scoreHistory.length > 240) {
    state.scoreHistory.shift();
  }
}

export function computeSwarmEdges(state: SwarmGncaState): [number, number][] {
  const edges: [number, number][] = [];
  const rSq = state.commRadius * state.commRadius;
  const n = state.robots.length;

  for (let i = 0; i < n; i++) {
    const a = state.robots[i];
    for (let j = i + 1; j < n; j++) {
      const b = state.robots[j];
      const dx = b.x - a.x;
      const dy = b.y - a.y;
      if (dx * dx + dy * dy <= rSq) {
        edges.push([i, j]);
      }
    }
  }
  return edges;
}

export function computeSwarmMetrics(state: SwarmGncaState): SwarmMetrics {
  const n = state.robots.length;
  if (n === 0) {
    return {
      activeCount: 0,
      initialCount: state.initialCount,
      meanDegree: 0,
      connectedComponents: 0,
      edgeCount: 0,
      connectivityPct: 0,
      morphologyScorePct: 0,
      postDamageDeltaPct: null,
    };
  }

  const adj: number[][] = Array.from({ length: n }, () => []);
  const rSq = state.commRadius * state.commRadius;
  let edgeCount = 0;

  for (let i = 0; i < n; i++) {
    const a = state.robots[i];
    for (let j = i + 1; j < n; j++) {
      const b = state.robots[j];
      const dx = b.x - a.x;
      const dy = b.y - a.y;
      if (dx * dx + dy * dy <= rSq) {
        adj[i].push(j);
        adj[j].push(i);
        edgeCount++;
      }
    }
  }

  const meanDegree = (2 * edgeCount) / n;
  const visited = new Uint8Array(n);
  const queue = new Int32Array(n);
  let connectedComponents = 0;
  let largestComp = 0;

  for (let i = 0; i < n; i++) {
    if (visited[i]) continue;
    connectedComponents++;
    let head = 0;
    let tail = 0;
    queue[tail++] = i;
    visited[i] = 1;
    while (head < tail) {
      const u = queue[head++];
      for (const v of adj[u]) {
        if (!visited[v]) {
          visited[v] = 1;
          queue[tail++] = v;
        }
      }
    }
    if (tail > largestComp) largestComp = tail;
  }

  const connectivityPct = (largestComp / n) * 100;
  let morphologyScorePct = 0;

  if (state.morphology === 'ring') {
    let cx = 0;
    let cy = 0;
    for (const r of state.robots) {
      cx += r.x;
      cy += r.y;
    }
    cx /= n;
    cy /= n;

    const radii = state.robots.map((r) => Math.hypot(r.x - cx, r.y - cy));
    const meanR = radii.reduce((a, b) => a + b, 0) / n;
    const variance = radii.reduce((a, r) => a + (r - meanR) * (r - meanR), 0) / n;
    const cvR = meanR > 1e-4 ? Math.sqrt(variance) / meanR : 1;

    const angles = state.robots
      .map((r) => Math.atan2(r.y - cy, r.x - cx))
      .sort((a, b) => a - b);
    let maxGap = 0;
    for (let i = 0; i < angles.length; i++) {
      const nextA = i + 1 < angles.length ? angles[i + 1] : angles[0] + 2 * Math.PI;
      const gap = nextA - angles[i];
      if (gap > maxGap) maxGap = gap;
    }
    const idealGap = (2 * Math.PI) / n;
    const gapScore = Math.max(0, 1 - Math.max(0, maxGap - idealGap * 1.5) / Math.PI);
    const circScore = Math.max(0, 1 - cvR * 2.5);
    morphologyScorePct =
      (0.35 * (connectivityPct / 100) + 0.35 * circScore + 0.3 * gapScore) * 100;
  } else if (state.morphology === 'bridge') {
    const xs = state.robots.map((r) => r.x).sort((a, b) => a - b);
    const targetSpan = state.bankRight.x - state.bankLeft.x;
    const actualSpan = xs[xs.length - 1] - xs[0];
    const spanRatio = clamp(actualSpan / targetSpan, 0, 1);

    let maxDx = 0;
    for (let i = 1; i < xs.length; i++) {
      const dx = xs[i] - xs[i - 1];
      if (dx > maxDx) maxDx = dx;
    }
    const gapScore = Math.max(0, 1 - Math.max(0, maxDx - 55) / (state.commRadius * 1.4));
    const meanDevY =
      state.robots.reduce((acc, r) => acc + Math.abs(r.y - 300), 0) / n;
    const corridorScore = Math.max(0, 1 - Math.max(0, meanDevY - 28) / 80);

    morphologyScorePct =
      (0.3 * (connectivityPct / 100) +
        0.25 * spanRatio +
        0.3 * gapScore +
        0.15 * corridorScore) *
      100;
  } else {
    // Gripper: wrist-to-payload reach, bilateral jaw symmetry, dual-tip enclosure & connectivity
    let upCount = 0;
    let loCount = 0;
    let minUpTip = Number.POSITIVE_INFINITY;
    let minLoTip = Number.POSITIVE_INFINITY;
    let maxX = Number.NEGATIVE_INFINITY;
    let minX = Number.POSITIVE_INFINITY;

    const upTipX = state.payload.x + 15;
    const upTipY = state.payload.y - (state.payload.radius + 16);
    const loTipX = state.payload.x + 15;
    const loTipY = state.payload.y + (state.payload.radius + 16);

    for (const r of state.robots) {
      if (r.y < state.payload.y) {
        upCount++;
        const dUp = Math.hypot(r.x - upTipX, r.y - upTipY);
        if (dUp < minUpTip) minUpTip = dUp;
      } else {
        loCount++;
        const dLo = Math.hypot(r.x - loTipX, r.y - loTipY);
        if (dLo < minLoTip) minLoTip = dLo;
      }
      if (r.x > maxX) maxX = r.x;
      if (r.x < minX) minX = r.x;
    }

    const balScore = Math.min(upCount, loCount) / Math.max(1, Math.max(upCount, loCount));
    const targetReach = state.payload.x + state.payload.radius * 0.5 - state.wrist.x;
    const reachScore = clamp((maxX - minX) / Math.max(1, targetReach), 0, 1);
    const upTipScore = clamp(1 - Math.max(0, minUpTip - 28) / 140, 0, 1);
    const loTipScore = clamp(1 - Math.max(0, minLoTip - 28) / 140, 0, 1);
    const gripProximity = 0.5 * (upTipScore + loTipScore);

    morphologyScorePct =
      (0.25 * (connectivityPct / 100) +
        0.35 * balScore +
        0.2 * reachScore +
        0.2 * gripProximity) *
      100;
  }

  morphologyScorePct = clamp(morphologyScorePct, 0, 100);
  const postDamageDeltaPct =
    state.lastDamageScore !== null ? morphologyScorePct - state.lastDamageScore : null;

  return {
    activeCount: n,
    initialCount: state.initialCount,
    meanDegree,
    connectedComponents,
    edgeCount,
    connectivityPct,
    morphologyScorePct,
    postDamageDeltaPct,
  };
}
