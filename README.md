# Morphogenesis Lab

Interactive **Bio-CAD & Self-Healing Morphogenesis Workbench** built with Vite, TypeScript, Canvas 2D, and Vitest with zero external runtime dependencies.

## Live Demo

- **Live Workbench (GitHub Pages)**: [https://santapong.github.io/morphogenesis-lab/](https://santapong.github.io/morphogenesis-lab/)
- **Source Repository**: [https://github.com/santapong/morphogenesis-lab](https://github.com/santapong/morphogenesis-lab)

Automatically tested (`npm test`) and deployed to GitHub Pages on pushes to `main` via [`.github/workflows/deploy.yml`](.github/workflows/deploy.yml) (`BASE_PATH=/morphogenesis-lab/`).

## Modules

1. **Gray-Scott Reaction-Diffusion Bio-CAD (`src/grayscott.ts`)**
   - `Float32Array` ping-pong 2D PDE solver (`180 × 120` grid mapped 1:1 to a `90 × 60 mm` Bio-CAD build plate).
   - Conservative 9-point stencil with directional anisotropy tensor `D(x)` painted along stress or fluid-flow streamlines.
   - Automatic CFL stability substepping enforcing `D_max_eff * dt / dx^2 < 0.25`.
   - Interactive `(F, k)` bifurcation phase diagram picker and presets:
     - Coral / Bone Scaffold (`F = 0.0545, k = 0.0620`)
     - Microfluidic Cooling Labyrinth (`F = 0.0290, k = 0.0570`)
     - Mitosis / Vesicle Splitting (`F = 0.0367, k = 0.0649`)
     - Tactile Pillar Array (`F = 0.0350, k = 0.0650`)

2. **Marching Squares & 3D Printability Analysis (`src/marching-squares.ts`, `src/cad-export.ts`)**
   - Extracts closed iso-contours on a 1-cell zero-padded plate lattice.
   - Computes live fabrication metrics:
     - **Porosity %**
     - **Connected Components & Floating Island Count** (4-connected BFS)
     - **Specific Surface Area (`mm⁻¹`)** & 3D surface-to-volume ratio
     - **Minimum Wall Thickness (`mm`)** via exact O(N) 2D Euclidean Distance Transform + Zhang–Suen topological thinning skeleton against **SLA (0.1 mm)** and **FDM (0.4 mm)** nozzle limits.
   - Exports **1:1 mm SVG** masks and strictly **watertight 2.5D extruded STL** meshes (binary & ASCII, with optional `1.0 mm` baseplate).

3. **Self-Healing Neural Cellular Automata (`src/nca.ts`, `scripts/train_nca.py`)**
   - Real 60 fps TypeScript forward-pass inference of Mordvintsev et al. (2020) 16-channel NCA (`3 × 3` Identity + Sobel-X + Sobel-Y `48`-dim perception → `64` ReLU → `16` residual delta, stochastic `p = 0.5` update, `α > 0.1` alive mask).
   - Three compact offline-trained JSON weight packs (`src/weights/*.json`: `target-ring`, `soft-gripper`, `porous-patch`).
   - Interactive red **Scalpel Cut** tool excising 35–50% of living cells while tracking real-time L2 regrowth.

4. **Swarm Graph-NCA (`src/swarm-gnca.ts`)**
   - 25–50 decentralized 2D robots communicating strictly within local sensing radius `R` (no central controller).
   - Forms self-healing **Ring**, **Canyon Truss Bridge**, and **2-Jaw Soft Gripper + Draggable Payload** morphologies and reorganizes automatically after robot deletions.

## Offline NCA Training (PyTorch)

```bash
python3 scripts/train_nca.py --out-dir src/weights --seed 42
```

## Development & Verification

```bash
npm run dev
npm test
npm run build
```
