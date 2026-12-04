import './style.css';
import {
  buildExtrudedMesh,
  exportCadSvg,
  exportStlBinary,
} from './cad-export';
import {
  applyAnisotropyPreset,
  clearAnisotropy,
  computeCflNumber,
  createGrayScottState,
  GRAY_SCOTT_PRESETS,
  maxAnisotropyStrength,
  paintAnisotropy,
  paintMorphogen,
  seedGrayScott,
  stepGrayScott,
  type AnisotropyPresetId,
  type GrayScottPresetId,
  type GrayScottState,
} from './grayscott';
import {
  computeFabricationMetrics,
  extractIsoContours,
  PLATE_HEIGHT_MM,
  PLATE_WIDTH_MM,
  PRINTER_PROFILES,
  type ContourLoop,
  type FabricationMetrics,
  type PrinterProfile,
} from './marching-squares';
import {
  applyScalpelCircle,
  applyScalpelFractionCut,
  computeNcaMetrics,
  createNcaState,
  extractNcaAlphaField,
  NCA_PACKS,
  resetNcaState,
  stepNca,
  type NcaPackId,
  type NcaState,
} from './nca';
import { normalizeSeed } from './random';
import {
  getNcaReticleRect,
  PHASE_F_MAX,
  PHASE_F_MIN,
  PHASE_K_MAX,
  PHASE_K_MIN,
  renderGrayScott,
  renderNca,
  renderPhaseDiagram,
  renderSparkline,
  renderSwarm,
  type GrayScottPalette,
  type NcaChannelView,
} from './render';
import {
  ARENA_HEIGHT,
  ARENA_WIDTH,
  computeSwarmEdges,
  computeSwarmMetrics,
  createSwarmState,
  damageSwarmFraction,
  deleteRobotsInRadius,
  moveGripperPayload,
  spawnRobot,
  stepSwarmGnca,
  type SwarmGncaState,
  type SwarmMorphology,
} from './swarm-gnca';

type TabId = 'grayscott' | 'nca' | 'swarm';
type GsTool = 'anisotropy' | 'seed' | 'erase';
type SwarmTool = 'delete' | 'spawn' | 'drag';

function byId<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing DOM element #${id}`);
  return el as T;
}

function clamp(v: number, lo: number, hi: number): number {
  if (v <= lo) return lo;
  if (v >= hi) return hi;
  return v;
}

function triggerDownload(filename: string, content: BlobPart, mimeType: string): void {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

const stageCanvas = byId<HTMLCanvasElement>('stage-canvas');
const stageCtx = stageCanvas.getContext('2d')!;
const phaseCanvas = byId<HTMLCanvasElement>('phase-canvas');
const phaseCtx = phaseCanvas.getContext('2d')!;
const sparkCanvas = byId<HTMLCanvasElement>('sparkline');
const sparkCtx = sparkCanvas.getContext('2d')!;

const tabButtons = Array.from(
  document.querySelectorAll<HTMLButtonElement>('.domain-tabs button[role="tab"]'),
);
const gsToolButtons = Array.from(
  document.querySelectorAll<HTMLButtonElement>('[data-gs-tool]'),
);
const swarmToolButtons = Array.from(
  document.querySelectorAll<HTMLButtonElement>('[data-swarm-tool]'),
);
const demoButtons = Array.from(
  document.querySelectorAll<HTMLButtonElement>('[data-demo]'),
);

const statusTextEl = byId<HTMLSpanElement>('status-text');
const btnRun = byId<HTMLButtonElement>('btn-run');
const btnStep = byId<HTMLButtonElement>('btn-step');
const btnRestart = byId<HTMLButtonElement>('btn-restart');
const btnNcaCut35 = byId<HTMLButtonElement>('btn-nca-cut35');
const btnSwarmCut25 = byId<HTMLButtonElement>('btn-swarm-cut25');
const btnExportPng = byId<HTMLButtonElement>('btn-export-png');
const btnExportSvg = byId<HTMLButtonElement>('btn-export-svg');
const btnExportStl = byId<HTMLButtonElement>('btn-export-stl');
const btnExportJson = byId<HTMLButtonElement>('btn-export-json');

const m1Label = byId<HTMLSpanElement>('m1-label');
const m1Val = byId<HTMLElement>('m1-val');
const m2Label = byId<HTMLSpanElement>('m2-label');
const m2Val = byId<HTMLElement>('m2-val');
const m3Label = byId<HTMLSpanElement>('m3-label');
const m3Val = byId<HTMLElement>('m3-val');
const m4Label = byId<HTMLSpanElement>('m4-label');
const m4Val = byId<HTMLElement>('m4-val');
const sparkLegend = byId<HTMLSpanElement>('spark-legend');
const inspectorText = byId<HTMLParagraphElement>('inspector-text');
const cadStatusBadge = byId<HTMLSpanElement>('cad-status-badge');
const cadWarningBar = byId<HTMLParagraphElement>('cad-warning-bar');
const statsLine = byId<HTMLParagraphElement>('stats-line');

const panelGrayScott = byId<HTMLDivElement>('panel-grayscott');
const panelNca = byId<HTMLDivElement>('panel-nca');
const panelSwarm = byId<HTMLDivElement>('panel-swarm');

const gsPresetSelect = byId<HTMLSelectElement>('gs-preset');
const gsFSlider = byId<HTMLInputElement>('gs-f');
const gsFVal = byId<HTMLOutputElement>('gs-f-val');
const gsKSlider = byId<HTMLInputElement>('gs-k');
const gsKVal = byId<HTMLOutputElement>('gs-k-val');
const gsDtSlider = byId<HTMLInputElement>('gs-dt');
const gsDtVal = byId<HTMLOutputElement>('gs-dt-val');
const gsAnisoPresetSelect = byId<HTMLSelectElement>('gs-aniso-preset');
const gsClearAnisoBtn = byId<HTMLButtonElement>('gs-clear-aniso');
const gsPrinterSelect = byId<HTMLSelectElement>('gs-printer');
const gsIsoSlider = byId<HTMLInputElement>('gs-iso');
const gsIsoVal = byId<HTMLOutputElement>('gs-iso-val');
const gsHeightSlider = byId<HTMLInputElement>('gs-height');
const gsHeightVal = byId<HTMLOutputElement>('gs-height-val');
const gsPaletteSelect = byId<HTMLSelectElement>('gs-palette');
const gsShowContours = byId<HTMLInputElement>('gs-show-contours');
const gsShowAniso = byId<HTMLInputElement>('gs-show-aniso');
const gsShowIslands = byId<HTMLInputElement>('gs-show-islands');
const gsShowThin = byId<HTMLInputElement>('gs-show-thin');
const gsInvert = byId<HTMLInputElement>('gs-invert');
const gsBaseplate = byId<HTMLInputElement>('gs-baseplate');

const ncaPackSelect = byId<HTMLSelectElement>('nca-pack');
const ncaViewSelect = byId<HTMLSelectElement>('nca-view');
const ncaPackDesc = byId<HTMLParagraphElement>('nca-pack-desc');
const ncaCutRadiusSlider = byId<HTMLInputElement>('nca-cut-radius');
const ncaCutRadiusVal = byId<HTMLOutputElement>('nca-cut-radius-val');
const ncaQuick35Btn = byId<HTMLButtonElement>('nca-quick-35');
const ncaQuick45Btn = byId<HTMLButtonElement>('nca-quick-45');
const ncaGrow88Btn = byId<HTMLButtonElement>('nca-grow-88');
const ncaZeroSeedBtn = byId<HTMLButtonElement>('nca-zero-seed');
const ncaShowContours = byId<HTMLInputElement>('nca-show-contours');
const ncaShowTarget = byId<HTMLInputElement>('nca-show-target');
const ncaBaseplate = byId<HTMLInputElement>('nca-baseplate');

const swarmMorphSelect = byId<HTMLSelectElement>('swarm-morph');
const swarmCountSlider = byId<HTMLInputElement>('swarm-count');
const swarmCountVal = byId<HTMLOutputElement>('swarm-count-val');
const swarmRadiusSlider = byId<HTMLInputElement>('swarm-radius');
const swarmRadiusVal = byId<HTMLOutputElement>('swarm-radius-val');
const swarmQuickCutBtn = byId<HTMLButtonElement>('swarm-quick-cut');
const swarmShowEdges = byId<HTMLInputElement>('swarm-show-edges');
const swarmShowMorphogen = byId<HTMLInputElement>('swarm-show-morphogen');
const swarmShowGuides = byId<HTMLInputElement>('swarm-show-guides');

const simSpeedSlider = byId<HTMLInputElement>('sim-speed');
const simSpeedVal = byId<HTMLOutputElement>('sim-speed-val');
const simSeedInput = byId<HTMLInputElement>('sim-seed');
const btnNewSeed = byId<HTMLButtonElement>('btn-new-seed');

// Application State
let activeTab: TabId = 'grayscott';
let running = true;
let stepsPerFrame = 4;
let currentSeed = 1207;

let gsPresetId: GrayScottPresetId = 'coral';
let gsTool: GsTool = 'anisotropy';
let gsState: GrayScottState = createGrayScottState({
  presetId: gsPresetId,
  seed: currentSeed,
});
stepGrayScott(gsState, 380);

let gsPorosityHistory: number[] = [];
let gsSsaHistory: number[] = [];
let gsContours: ContourLoop[] = [];
let gsMetrics: FabricationMetrics = computeFabricationMetrics(
  gsState.v,
  gsState.cols,
  gsState.rows,
  { isoLevel: Number(gsIsoSlider.value) },
);

let ncaPackId: NcaPackId = 'target-ring';
let ncaState: NcaState = createNcaState(ncaPackId, currentSeed);
stepNca(ncaState, NCA_PACKS[ncaPackId], 96);
let ncaContours: ContourLoop[] = [];

let swarmMorph: SwarmMorphology = 'ring';
let swarmState: SwarmGncaState = createSwarmState(swarmMorph, {
  robotCount: 36,
  commRadius: 122,
  seed: currentSeed,
});
stepSwarmGnca(swarmState, 120);
let swarmTool: SwarmTool = 'delete';
let hoverRobotIndex: number | null = null;

// Pointer state
let pointerDown = false;
let lastPointerPx: { x: number; y: number } | null = null;
let hoverCanvasPx: { x: number; y: number } | null = null;
let draggingPayload = false;
let phaseDragging = false;

// FPS measurement
let lastFrameTime = performance.now();
let smoothedFps = 60;
let frameCounter = 0;

function syncSeed(): number {
  const parsed = normalizeSeed(Number(simSeedInput.value) || 1207);
  simSeedInput.value = String(parsed);
  currentSeed = parsed;
  return parsed;
}

function getGsFabricationOptions() {
  return {
    plateWidthMm: PLATE_WIDTH_MM,
    plateHeightMm: PLATE_HEIGHT_MM,
    isoLevel: Number(gsIsoSlider.value),
    invert: gsInvert.checked,
    extrusionHeightMm: Number(gsHeightSlider.value),
    printerProfile: gsPrinterSelect.value as PrinterProfile,
  };
}

function refreshGrayScottCad(recordHistory: boolean): void {
  const opts = getGsFabricationOptions();
  gsContours = extractIsoContours(gsState.v, gsState.cols, gsState.rows, opts);
  gsMetrics = computeFabricationMetrics(gsState.v, gsState.cols, gsState.rows, opts);
  if (recordHistory) {
    gsPorosityHistory.push(gsMetrics.porosityPct);
    gsSsaHistory.push(gsMetrics.specificSurfaceAreaPerMm);
    if (gsPorosityHistory.length > 180) gsPorosityHistory.shift();
    if (gsSsaHistory.length > 180) gsSsaHistory.shift();
  }
}

function refreshNcaCad(): void {
  if (!ncaShowContours.checked) {
    ncaContours = [];
    return;
  }
  const alphaField = extractNcaAlphaField(ncaState);
  ncaContours = extractIsoContours(alphaField, ncaState.gridSize, ncaState.gridSize, {
    plateWidthMm: 64,
    plateHeightMm: 64,
    isoLevel: 0.25,
    invert: false,
  });
}

function setBadge(
  status: 'pass' | 'warn' | 'fail',
  text: string,
): void {
  cadStatusBadge.className = `cad-badge is-${status}`;
  cadStatusBadge.textContent = text;
}

function updateUiReadouts(): void {
  statusTextEl.textContent = running ? 'Simulating' : 'Paused';
  btnRun.textContent = running ? 'Pause' : 'Run';
  btnRun.setAttribute('aria-pressed', String(running));

  if (activeTab === 'grayscott') {
    m1Label.textContent = 'Porosity';
    m1Val.textContent = `${gsMetrics.porosityPct.toFixed(1)}%`;

    m2Label.textContent = 'Connected / Islands';
    m2Val.textContent = `${gsMetrics.connectedComponents} (${gsMetrics.floatingIslands} isl)`;

    m3Label.textContent = 'Specific Surface';
    m3Val.textContent = `${gsMetrics.specificSurfaceAreaPerMm.toFixed(2)} mm⁻¹`;

    m4Label.textContent = 'Min Wall Thickness';
    m4Val.textContent = `${gsMetrics.minWallThicknessMm.toFixed(2)} mm`;

    sparkLegend.innerHTML =
      'History (<span class="legend-a">Porosity %</span> · <span class="legend-b">SSA</span>)';
    renderSparkline(sparkCtx, gsPorosityHistory, gsSsaHistory);

    const profile = PRINTER_PROFILES[gsMetrics.printerProfile];
    const badgeLabel =
      gsMetrics.printabilityStatus === 'pass'
        ? `${profile.id.toUpperCase()} Ready`
        : gsMetrics.printabilityStatus === 'warn'
          ? `${profile.id.toUpperCase()} Thin Struts`
          : `${profile.id.toUpperCase()} Unprintable`;
    setBadge(gsMetrics.printabilityStatus, badgeLabel);

    if (gsMetrics.warnings.length > 0) {
      cadWarningBar.hidden = false;
      cadWarningBar.textContent = `Fabrication advisory: ${gsMetrics.warnings.join(' · ')}`;
    } else {
      cadWarningBar.hidden = true;
    }

    const cfl = computeCflNumber(gsState.params, maxAnisotropyStrength(gsState));
    statsLine.textContent = `${gsState.stepCount} ticks · ${smoothedFps.toFixed(0)} fps · CFL=${cfl.toFixed(3)} (${gsState.lastSubsteps}× sub) · ${gsContours.length} contours`;
    renderPhaseDiagram(phaseCtx, gsState.params.F, gsState.params.k, GRAY_SCOTT_PRESETS);
  } else if (activeTab === 'nca') {
    const weights = NCA_PACKS[ncaPackId];
    const m = computeNcaMetrics(ncaState, weights);

    m1Label.textContent = 'L2 Error vs Target';
    m1Val.textContent = m.l2Error.toFixed(2);

    m2Label.textContent = 'L2 Recovery';
    m2Val.textContent =
      m.recoveryPct !== null ? `${Math.max(-99, m.recoveryPct).toFixed(1)}%` : 'Intact';

    m3Label.textContent = 'Alive Cells';
    m3Val.textContent = `${m.aliveCells} / ${m.targetAliveCells}`;

    m4Label.textContent = 'RMSE (RGBA)';
    m4Val.textContent = m.rmse.toFixed(4);

    sparkLegend.innerHTML =
      'Regrowth (<span class="legend-a">L2 Error</span> · <span class="legend-b">Target 25% Cut</span>)';
    const refLine = m.cutL2 !== null ? m.cutL2 * 0.25 : null;
    renderSparkline(sparkCtx, ncaState.l2History, [], {
      refLine,
      minVal: 0,
    });

    if (m.recoveryPct !== null) {
      if (m.recoveryPct >= 75) setBadge('pass', `Healed ${m.recoveryPct.toFixed(0)}%`);
      else if (m.recoveryPct >= 35) setBadge('warn', `Healing ${m.recoveryPct.toFixed(0)}%`);
      else setBadge('fail', `Damaged (${(m.erasedFraction! * 100).toFixed(0)}% cut)`);
    } else {
      setBadge('pass', m.l2Error < 3.5 ? 'Target Converged' : 'Growing');
    }

    cadWarningBar.hidden = true;
    statsLine.textContent = `${ncaState.tick} async ticks · ${smoothedFps.toFixed(0)} fps · pack=${weights.id} · offline trained ${weights.trainingMeta.cut35RecoveryPct.toFixed(1)}% @ 120t`;
  } else {
    const m = computeSwarmMetrics(swarmState);

    m1Label.textContent = 'Active Robots';
    m1Val.textContent = `${m.activeCount} / ${m.initialCount}`;

    m2Label.textContent = 'Components / Deg';
    m2Val.textContent = `${m.connectedComponents} (${m.meanDegree.toFixed(1)} deg)`;

    m3Label.textContent = 'Morphology Score';
    m3Val.textContent = `${m.morphologyScorePct.toFixed(1)}%`;

    m4Label.textContent = 'Post-Cut Delta';
    m4Val.textContent =
      m.postDamageDeltaPct !== null
        ? `${m.postDamageDeltaPct >= 0 ? '+' : ''}${m.postDamageDeltaPct.toFixed(1)}%`
        : `${m.edgeCount} links`;

    sparkLegend.innerHTML =
      'Swarm (<span class="legend-a">Morphology %</span> · <span class="legend-b">70% Gate</span>)';
    renderSparkline(sparkCtx, swarmState.scoreHistory, [], {
      refLine: 70,
      minVal: 0,
      maxVal: 100,
    });

    if (m.connectedComponents === 1 && m.morphologyScorePct >= 70) {
      setBadge('pass', 'Coherent Swarm');
    } else if (m.morphologyScorePct >= 45) {
      setBadge('warn', 'Reorganizing');
    } else {
      setBadge('fail', `${m.connectedComponents} Fragments`);
    }

    cadWarningBar.hidden = true;
    statsLine.textContent = `${swarmState.tick} ticks · ${smoothedFps.toFixed(0)} fps · ${m.edgeCount} local links (R=${swarmState.commRadius}px)`;
  }
}

function renderActiveStage(): void {
  if (activeTab === 'grayscott') {
    const opts = getGsFabricationOptions();
    const spec = PRINTER_PROFILES[opts.printerProfile];
    renderGrayScott(stageCtx, gsState, gsContours, gsMetrics, {
      palette: gsPaletteSelect.value as GrayScottPalette,
      invert: opts.invert,
      showContours: gsShowContours.checked,
      showAnisotropy: gsShowAniso.checked,
      showIslands: gsShowIslands.checked,
      showThinWalls: gsShowThin.checked,
      printerMinWallMm: spec.minWallMm,
      plateWidthMm: PLATE_WIDTH_MM,
      plateHeightMm: PLATE_HEIGHT_MM,
      cursor: hoverCanvasPx
        ? {
            xPx: hoverCanvasPx.x,
            yPx: hoverCanvasPx.y,
            radiusPx: gsTool === 'anisotropy' ? 52 : 28,
            mode: gsTool,
          }
        : null,
    });
  } else if (activeTab === 'nca') {
    const cutR = Number(ncaCutRadiusSlider.value);
    const rect = getNcaReticleRect(stageCanvas.width, stageCanvas.height);
    const radiusPx = (cutR / ncaState.gridSize) * rect.size;
    renderNca(stageCtx, ncaState, NCA_PACKS[ncaPackId], ncaContours, {
      channelView: ncaViewSelect.value as NcaChannelView,
      showContours: ncaShowContours.checked,
      showTargetInset: ncaShowTarget.checked,
      plateWidthMm: 64,
      plateHeightMm: 64,
      cursor: hoverCanvasPx
        ? {
            xPx: hoverCanvasPx.x,
            yPx: hoverCanvasPx.y,
            radiusPx,
            active: pointerDown,
          }
        : null,
    });
  } else {
    renderSwarm(stageCtx, swarmState, {
      showCommGraph: swarmShowEdges.checked,
      showMorphogen: swarmShowMorphogen.checked,
      showGuides: swarmShowGuides.checked,
      hoverIndex: hoverRobotIndex,
      cursor:
        hoverCanvasPx && swarmTool !== 'drag'
          ? {
              xPx: hoverCanvasPx.x,
              yPx: hoverCanvasPx.y,
              radiusPx: swarmTool === 'delete' ? 32 : 12,
              mode: swarmTool,
            }
          : null,
    });
  }
}

function selectTab(nextTab: TabId): void {
  activeTab = nextTab;
  for (const btn of tabButtons) {
    btn.setAttribute('aria-selected', String(btn.dataset.tab === nextTab));
  }

  panelGrayScott.hidden = nextTab !== 'grayscott';
  panelNca.hidden = nextTab !== 'nca';
  panelSwarm.hidden = nextTab !== 'swarm';

  btnNcaCut35.hidden = nextTab !== 'nca';
  btnSwarmCut25.hidden = nextTab !== 'swarm';
  btnExportSvg.hidden = nextTab === 'swarm';
  btnExportStl.hidden = nextTab === 'swarm';

  if (nextTab === 'grayscott') {
    refreshGrayScottCad(false);
    inspectorText.textContent =
      'Drag with Anisotropy Flow to orient diffusion D(x), or switch to Seed / Erase brushes.';
  } else if (nextTab === 'nca') {
    refreshNcaCad();
    inspectorText.textContent =
      `Drag the red Scalpel across the ${ncaState.gridSize}×${ncaState.gridSize} tissue to delete 35–50% and watch Sobel regrowth.`;
  } else {
    inspectorText.textContent =
      'Click robots to delete, Switch to Add Robot, or drag the Payload in Gripper mode.';
  }

  updateUiReadouts();
  renderActiveStage();
}

function applyGrayScottPreset(presetId: GrayScottPresetId): void {
  gsPresetId = presetId;
  const preset = GRAY_SCOTT_PRESETS[presetId];
  gsPresetSelect.value = presetId;
  gsState.params.F = preset.F;
  gsState.params.k = preset.k;
  gsFSlider.value = preset.F.toFixed(4);
  gsFVal.textContent = preset.F.toFixed(4);
  gsKSlider.value = preset.k.toFixed(4);
  gsKVal.textContent = preset.k.toFixed(4);
  gsIsoSlider.value = preset.isoLevel.toFixed(2);
  gsIsoVal.textContent = preset.isoLevel.toFixed(2);
  gsPrinterSelect.value = preset.recommendedPrinter;
  gsInvert.checked = preset.invertForCad;
  seedGrayScott(gsState, syncSeed());
  stepGrayScott(gsState, 380);
  gsPorosityHistory = [];
  gsSsaHistory = [];
  refreshGrayScottCad(true);
  updateUiReadouts();
  renderActiveStage();
}

function setGsTool(tool: GsTool): void {
  gsTool = tool;
  for (const btn of gsToolButtons) {
    btn.setAttribute('aria-pressed', String(btn.dataset.gsTool === tool));
  }
}

function setSwarmTool(tool: SwarmTool): void {
  swarmTool = tool;
  for (const btn of swarmToolButtons) {
    btn.setAttribute('aria-pressed', String(btn.dataset.swarmTool === tool));
  }
}

function resetActiveLab(seed = syncSeed()): void {
  if (activeTab === 'grayscott') {
    seedGrayScott(gsState, seed);
    stepGrayScott(gsState, 360);
    gsPorosityHistory = [];
    gsSsaHistory = [];
    refreshGrayScottCad(true);
  } else if (activeTab === 'nca') {
    const weights = NCA_PACKS[ncaPackId];
    resetNcaState(ncaState, weights, seed);
    stepNca(ncaState, weights, 96);
    refreshNcaCad();
  } else {
    swarmState = createSwarmState(swarmMorph, {
      robotCount: Number(swarmCountSlider.value),
      commRadius: Number(swarmRadiusSlider.value),
      seed,
    });
    stepSwarmGnca(swarmState, 120);
  }
  updateUiReadouts();
  renderActiveStage();
}

function stepActiveLab(count = 1): void {
  if (activeTab === 'grayscott') {
    stepGrayScott(gsState, count);
    refreshGrayScottCad(true);
  } else if (activeTab === 'nca') {
    stepNca(ncaState, NCA_PACKS[ncaPackId], count);
    refreshNcaCad();
  } else {
    stepSwarmGnca(swarmState, count);
  }
}

// Event Listeners — Tabs & Toolbar
for (const btn of tabButtons) {
  btn.addEventListener('click', () => {
    const tab = btn.dataset.tab as TabId | undefined;
    if (tab) selectTab(tab);
  });
}

btnRun.addEventListener('click', () => {
  running = !running;
  updateUiReadouts();
});

btnStep.addEventListener('click', () => {
  running = false;
  stepActiveLab(1);
  updateUiReadouts();
  renderActiveStage();
});

btnRestart.addEventListener('click', () => {
  resetActiveLab(syncSeed());
});

btnNcaCut35.addEventListener('click', () => {
  const cut = applyScalpelFractionCut(ncaState, NCA_PACKS[ncaPackId], 0.35, 'right-half');
  inspectorText.textContent = `Scalpel erased ${(cut.erasedFraction * 100).toFixed(1)}% (${cut.erasedCells} cells). Watch L2 regrowth over 120 async ticks!`;
  refreshNcaCad();
  updateUiReadouts();
  renderActiveStage();
});

btnSwarmCut25.addEventListener('click', () => {
  const removed = damageSwarmFraction(swarmState, 0.25);
  inspectorText.textContent = `Deleted ${removed} robots (25%). Neighbors sense the break within radius R = ${swarmState.commRadius} px and self-heal.`;
  updateUiReadouts();
  renderActiveStage();
});

// Exports
btnExportPng.addEventListener('click', () => {
  renderActiveStage();
  stageCanvas.toBlob((blob) => {
    if (blob) triggerDownload(`morphogenesis-${activeTab}.png`, blob, 'image/png');
  }, 'image/png');
});

btnExportSvg.addEventListener('click', () => {
  if (activeTab === 'grayscott') {
    refreshGrayScottCad(false);
    const svg = exportCadSvg(gsContours, gsMetrics, {
      plateWidthMm: PLATE_WIDTH_MM,
      plateHeightMm: PLATE_HEIGHT_MM,
      title: `Gray-Scott ${GRAY_SCOTT_PRESETS[gsPresetId].name}`,
      seed: gsState.seed,
      stepCount: gsState.stepCount,
    });
    triggerDownload(`morphogenesis-${gsPresetId}.svg`, svg, 'image/svg+xml');
  } else if (activeTab === 'nca') {
    const alpha = extractNcaAlphaField(ncaState);
    const opts = { plateWidthMm: 64, plateHeightMm: 64, isoLevel: 0.25, invert: false };
    const loops = extractIsoContours(alpha, ncaState.gridSize, ncaState.gridSize, opts);
    const metrics = computeFabricationMetrics(alpha, ncaState.gridSize, ncaState.gridSize, opts);
    const svg = exportCadSvg(loops, metrics, {
      plateWidthMm: 64,
      plateHeightMm: 64,
      title: `NCA ${ncaPackId}`,
      seed: ncaState.seed,
      stepCount: ncaState.tick,
    });
    triggerDownload(`nca-${ncaPackId}.svg`, svg, 'image/svg+xml');
  }
});

btnExportStl.addEventListener('click', () => {
  if (activeTab === 'grayscott') {
    const opts = getGsFabricationOptions();
    const mesh = buildExtrudedMesh(gsState.v, gsState.cols, gsState.rows, {
      ...opts,
      baseplateMm: 1.0,
      includeBaseplate: gsBaseplate.checked,
    });
    const bytes = exportStlBinary(mesh, `Gray-Scott ${gsPresetId} Bio-CAD`);
    triggerDownload(`morphogenesis-${gsPresetId}.stl`, bytes.buffer as ArrayBuffer, 'model/stl');
    inspectorText.textContent = `Exported ${mesh.triangleCount.toLocaleString()} triangles (${mesh.boundsMm.maxX.toFixed(1)}×${mesh.boundsMm.maxY.toFixed(1)}×${mesh.boundsMm.maxZ.toFixed(1)} mm STL).`;
  } else if (activeTab === 'nca') {
    const alpha = extractNcaAlphaField(ncaState);
    const mesh = buildExtrudedMesh(alpha, ncaState.gridSize, ncaState.gridSize, {
      plateWidthMm: 64,
      plateHeightMm: 64,
      isoLevel: 0.25,
      extrusionHeightMm: 3.0,
      baseplateMm: 1.0,
      includeBaseplate: ncaBaseplate.checked,
    });
    const bytes = exportStlBinary(mesh, `NCA ${ncaPackId} Tissue STL`);
    triggerDownload(`nca-${ncaPackId}.stl`, bytes.buffer as ArrayBuffer, 'model/stl');
    inspectorText.textContent = `Exported ${mesh.triangleCount.toLocaleString()} triangles (${mesh.boundsMm.maxX.toFixed(1)}×${mesh.boundsMm.maxY.toFixed(1)}×${mesh.boundsMm.maxZ.toFixed(1)} mm STL).`;
  }
});

btnExportJson.addEventListener('click', () => {
  let payload: unknown;
  if (activeTab === 'grayscott') {
    payload = {
      lab: 'gray-scott',
      preset: gsPresetId,
      stepCount: gsState.stepCount,
      params: gsState.params,
      fabrication: {
        porosityPct: gsMetrics.porosityPct,
        connectedComponents: gsMetrics.connectedComponents,
        floatingIslands: gsMetrics.floatingIslands,
        specificSurfaceAreaPerMm: gsMetrics.specificSurfaceAreaPerMm,
        minWallThicknessMm: gsMetrics.minWallThicknessMm,
        meanWallThicknessMm: gsMetrics.meanWallThicknessMm,
        printerProfile: gsMetrics.printerProfile,
        printabilityStatus: gsMetrics.printabilityStatus,
        warnings: gsMetrics.warnings,
      },
    };
  } else if (activeTab === 'nca') {
    payload = {
      lab: 'nca',
      packId: ncaPackId,
      tick: ncaState.tick,
      metrics: computeNcaMetrics(ncaState, NCA_PACKS[ncaPackId]),
      lastCutInfo: ncaState.lastCutInfo,
      l2History: ncaState.l2History,
    };
  } else {
    payload = {
      lab: 'swarm-gnca',
      morphology: swarmState.morphology,
      tick: swarmState.tick,
      commRadius: swarmState.commRadius,
      metrics: computeSwarmMetrics(swarmState),
      edgeCount: computeSwarmEdges(swarmState).length,
      robots: swarmState.robots.map((r) => ({
        id: r.id,
        x: Number(r.x.toFixed(2)),
        y: Number(r.y.toFixed(2)),
        m1: Number(r.m1.toFixed(3)),
        m2: Number(r.m2.toFixed(3)),
        polarity: r.polarity,
        degree: r.degree,
      })),
    };
  }
  triggerDownload(
    `morphogenesis-${activeTab}-telemetry.json`,
    JSON.stringify(payload, null, 2),
    'application/json',
  );
});

// Gray-Scott controls
gsPresetSelect.addEventListener('change', () => {
  applyGrayScottPreset(gsPresetSelect.value as GrayScottPresetId);
});

gsFSlider.addEventListener('input', () => {
  gsState.params.F = Number(gsFSlider.value);
  gsFVal.textContent = gsState.params.F.toFixed(4);
  updateUiReadouts();
});

gsKSlider.addEventListener('input', () => {
  gsState.params.k = Number(gsKSlider.value);
  gsKVal.textContent = gsState.params.k.toFixed(4);
  updateUiReadouts();
});

gsDtSlider.addEventListener('input', () => {
  gsState.params.dt = Number(gsDtSlider.value);
  gsDtVal.textContent = gsState.params.dt.toFixed(2);
  updateUiReadouts();
});

gsIsoSlider.addEventListener('input', () => {
  gsIsoVal.textContent = Number(gsIsoSlider.value).toFixed(2);
  refreshGrayScottCad(false);
  updateUiReadouts();
  renderActiveStage();
});

gsHeightSlider.addEventListener('input', () => {
  gsHeightVal.textContent = Number(gsHeightSlider.value).toFixed(2);
  refreshGrayScottCad(false);
  updateUiReadouts();
});

for (const el of [gsPrinterSelect, gsPaletteSelect, gsShowContours, gsShowAniso, gsShowIslands, gsShowThin, gsInvert]) {
  el.addEventListener('change', () => {
    refreshGrayScottCad(false);
    updateUiReadouts();
    renderActiveStage();
  });
}

gsAnisoPresetSelect.addEventListener('change', () => {
  applyAnisotropyPreset(gsState, gsAnisoPresetSelect.value as AnisotropyPresetId, 0.92);
  renderActiveStage();
});

gsClearAnisoBtn.addEventListener('click', () => {
  clearAnisotropy(gsState);
  gsAnisoPresetSelect.value = 'none';
  renderActiveStage();
});

for (const btn of gsToolButtons) {
  btn.addEventListener('click', () => {
    const t = btn.dataset.gsTool as GsTool | undefined;
    if (t) setGsTool(t);
  });
}

// Phase diagram canvas interaction
function applyPhaseCanvasPointer(e: PointerEvent): void {
  const rect = phaseCanvas.getBoundingClientRect();
  const nx = clamp((e.clientX - rect.left) / rect.width, 0, 1);
  const ny = clamp(1 - (e.clientY - rect.top) / rect.height, 0, 1);
  const f = PHASE_F_MIN + nx * (PHASE_F_MAX - PHASE_F_MIN);
  const k = PHASE_K_MIN + ny * (PHASE_K_MAX - PHASE_K_MIN);
  gsState.params.F = Number(f.toFixed(4));
  gsState.params.k = Number(k.toFixed(4));
  gsFSlider.value = gsState.params.F.toFixed(4);
  gsFVal.textContent = gsState.params.F.toFixed(4);
  gsKSlider.value = gsState.params.k.toFixed(4);
  gsKVal.textContent = gsState.params.k.toFixed(4);
  updateUiReadouts();
}

phaseCanvas.addEventListener('pointerdown', (e) => {
  phaseDragging = true;
  phaseCanvas.setPointerCapture(e.pointerId);
  applyPhaseCanvasPointer(e);
});
phaseCanvas.addEventListener('pointermove', (e) => {
  if (phaseDragging) applyPhaseCanvasPointer(e);
});
phaseCanvas.addEventListener('pointerup', () => {
  phaseDragging = false;
});
phaseCanvas.addEventListener('pointercancel', () => {
  phaseDragging = false;
});

// NCA controls
ncaPackSelect.addEventListener('change', () => {
  ncaPackId = ncaPackSelect.value as NcaPackId;
  const weights = NCA_PACKS[ncaPackId];
  ncaPackDesc.textContent = weights.description;
  ncaState = createNcaState(ncaPackId, syncSeed());
  stepNca(ncaState, weights, 96);
  refreshNcaCad();
  updateUiReadouts();
  renderActiveStage();
});

ncaViewSelect.addEventListener('change', () => {
  renderActiveStage();
});

ncaCutRadiusSlider.addEventListener('input', () => {
  ncaCutRadiusVal.textContent = Number(ncaCutRadiusSlider.value).toFixed(1);
});

ncaQuick35Btn.addEventListener('click', () => btnNcaCut35.click());

ncaQuick45Btn.addEventListener('click', () => {
  const cut = applyScalpelFractionCut(ncaState, NCA_PACKS[ncaPackId], 0.45, 'bottom-half');
  inspectorText.textContent = `Scalpel erased ${(cut.erasedFraction * 100).toFixed(1)}% (${cut.erasedCells} cells). Sobel wound edge regenerating.`;
  refreshNcaCad();
  updateUiReadouts();
  renderActiveStage();
});

ncaGrow88Btn.addEventListener('click', () => {
  const weights = NCA_PACKS[ncaPackId];
  resetNcaState(ncaState, weights, syncSeed());
  stepNca(ncaState, weights, 96);
  refreshNcaCad();
  updateUiReadouts();
  renderActiveStage();
});

ncaZeroSeedBtn.addEventListener('click', () => {
  resetNcaState(ncaState, NCA_PACKS[ncaPackId], syncSeed());
  refreshNcaCad();
  updateUiReadouts();
  renderActiveStage();
});

for (const el of [ncaShowContours, ncaShowTarget]) {
  el.addEventListener('change', () => {
    refreshNcaCad();
    renderActiveStage();
  });
}

// Swarm controls
swarmMorphSelect.addEventListener('change', () => {
  swarmMorph = swarmMorphSelect.value as SwarmMorphology;
  swarmState = createSwarmState(swarmMorph, {
    robotCount: Number(swarmCountSlider.value),
    commRadius: Number(swarmRadiusSlider.value),
    seed: syncSeed(),
  });
  stepSwarmGnca(swarmState, 120);
  updateUiReadouts();
  renderActiveStage();
});

swarmCountSlider.addEventListener('input', () => {
  swarmCountVal.textContent = swarmCountSlider.value;
});

swarmCountSlider.addEventListener('change', () => {
  swarmState = createSwarmState(swarmMorph, {
    robotCount: Number(swarmCountSlider.value),
    commRadius: Number(swarmRadiusSlider.value),
    seed: syncSeed(),
  });
  stepSwarmGnca(swarmState, 120);
  updateUiReadouts();
  renderActiveStage();
});

swarmRadiusSlider.addEventListener('input', () => {
  swarmRadiusVal.textContent = swarmRadiusSlider.value;
  swarmState.commRadius = Number(swarmRadiusSlider.value);
  updateUiReadouts();
  renderActiveStage();
});

for (const btn of swarmToolButtons) {
  btn.addEventListener('click', () => {
    const t = btn.dataset.swarmTool as SwarmTool | undefined;
    if (t) setSwarmTool(t);
  });
}

swarmQuickCutBtn.addEventListener('click', () => btnSwarmCut25.click());

for (const el of [swarmShowEdges, swarmShowMorphogen, swarmShowGuides]) {
  el.addEventListener('change', () => renderActiveStage());
}

// Shared loop controls
simSpeedSlider.addEventListener('input', () => {
  stepsPerFrame = Number(simSpeedSlider.value);
  simSpeedVal.textContent = `${stepsPerFrame}×`;
});

btnNewSeed.addEventListener('click', () => {
  simSeedInput.value = String(Math.floor(Math.random() * 9000) + 1000);
  resetActiveLab(syncSeed());
});

// Interactive Stage Canvas Pointer Events
function toStageCoords(e: PointerEvent): { x: number; y: number } {
  const rect = stageCanvas.getBoundingClientRect();
  return {
    x: clamp(((e.clientX - rect.left) / rect.width) * stageCanvas.width, 0, stageCanvas.width),
    y: clamp(((e.clientY - rect.top) / rect.height) * stageCanvas.height, 0, stageCanvas.height),
  };
}

function handleStagePointer(pt: { x: number; y: number }, isClickStart: boolean): void {
  if (activeTab === 'grayscott') {
    const gx = (pt.x / stageCanvas.width) * gsState.cols;
    const gy = (pt.y / stageCanvas.height) * gsState.rows;
    if (gsTool === 'anisotropy') {
      if (lastPointerPx) {
        const vx = pt.x - lastPointerPx.x;
        const vy = pt.y - lastPointerPx.y;
        if (Math.hypot(vx, vy) > 1.5) {
          paintAnisotropy(gsState, gx, gy, vx, vy, 10.5, 0.95);
        }
      }
    } else if (gsTool === 'seed') {
      paintMorphogen(gsState, gx, gy, 5.5, 'seed');
      refreshGrayScottCad(false);
    } else {
      paintMorphogen(gsState, gx, gy, 6.5, 'erase');
      refreshGrayScottCad(false);
    }
  } else if (activeTab === 'nca') {
    const rect = getNcaReticleRect(stageCanvas.width, stageCanvas.height);
    const gx = ((pt.x - rect.x0) / rect.size) * ncaState.gridSize;
    const gy = ((pt.y - rect.y0) / rect.size) * ncaState.gridSize;
    if (gx >= -2 && gx <= ncaState.gridSize + 2 && gy >= -2 && gy <= ncaState.gridSize + 2) {
      const cutR = Number(ncaCutRadiusSlider.value);
      const erased = applyScalpelCircle(ncaState, NCA_PACKS[ncaPackId], gx, gy, cutR);
      if (erased > 0) {
        refreshNcaCad();
        updateUiReadouts();
      }
    }
  } else {
    if (
      swarmState.morphology === 'gripper' &&
      (swarmTool === 'drag' ||
        (isClickStart &&
          Math.hypot(pt.x - swarmState.payload.x, pt.y - swarmState.payload.y) <=
            swarmState.payload.radius))
    ) {
      draggingPayload = true;
      moveGripperPayload(swarmState, pt.x, pt.y);
    } else if (draggingPayload) {
      moveGripperPayload(swarmState, pt.x, pt.y);
    } else if (swarmTool === 'delete') {
      const removed = deleteRobotsInRadius(swarmState, pt.x, pt.y, 32);
      if (removed > 0) updateUiReadouts();
    } else if (swarmTool === 'spawn' && isClickStart) {
      spawnRobot(swarmState, clamp(pt.x, 30, ARENA_WIDTH - 30), clamp(pt.y, 30, ARENA_HEIGHT - 30));
      updateUiReadouts();
    }
  }
}

stageCanvas.addEventListener('pointerdown', (e) => {
  pointerDown = true;
  draggingPayload = false;
  stageCanvas.setPointerCapture(e.pointerId);
  const pt = toStageCoords(e);
  hoverCanvasPx = pt;
  handleStagePointer(pt, true);
  lastPointerPx = pt;
  renderActiveStage();
});

stageCanvas.addEventListener('pointermove', (e) => {
  const pt = toStageCoords(e);
  hoverCanvasPx = pt;

  if (activeTab === 'grayscott') {
    const xMm = (pt.x / stageCanvas.width) * PLATE_WIDTH_MM;
    const yMm = (pt.y / stageCanvas.height) * PLATE_HEIGHT_MM;
    const c = clamp(Math.floor((pt.x / stageCanvas.width) * gsState.cols), 0, gsState.cols - 1);
    const r = clamp(Math.floor((pt.y / stageCanvas.height) * gsState.rows), 0, gsState.rows - 1);
    const idx = r * gsState.cols + c;
    inspectorText.textContent = `(${xMm.toFixed(1)}, ${yMm.toFixed(1)} mm) · u=${gsState.u[idx].toFixed(3)}, v=${gsState.v[idx].toFixed(3)} · wall=${gsMetrics.wallThicknessGridMm[idx].toFixed(2)} mm`;
  } else if (activeTab === 'swarm') {
    hoverRobotIndex = null;
    let bestD = 18;
    for (let i = 0; i < swarmState.robots.length; i++) {
      const rob = swarmState.robots[i];
      const d = Math.hypot(pt.x - rob.x, pt.y - rob.y);
      if (d < bestD) {
        bestD = d;
        hoverRobotIndex = i;
      }
    }
    if (hoverRobotIndex !== null) {
      const rob = swarmState.robots[hoverRobotIndex];
      inspectorText.textContent = `Robot #${rob.id} · neighbors=${rob.degree} (R=${swarmState.commRadius}px) · m1=${rob.m1.toFixed(2)}, m2=${rob.m2.toFixed(2)}, pol=${rob.polarity > 0 ? '+1' : '-1'}`;
    }
  }

  if (pointerDown) {
    handleStagePointer(pt, false);
    lastPointerPx = pt;
  }
  renderActiveStage();
});

stageCanvas.addEventListener('pointerup', () => {
  pointerDown = false;
  draggingPayload = false;
  lastPointerPx = null;
});

stageCanvas.addEventListener('pointerleave', () => {
  hoverCanvasPx = null;
  hoverRobotIndex = null;
  if (!pointerDown) renderActiveStage();
});

// Learn the Math 1-click Demos
for (const btn of demoButtons) {
  btn.addEventListener('click', () => {
    const demo = btn.dataset.demo;
    if (demo === 'gs-aniso') {
      selectTab('grayscott');
      applyGrayScottPreset('coral');
      gsAnisoPresetSelect.value = 'horizontal';
      applyAnisotropyPreset(gsState, 'horizontal', 0.94);
      stepGrayScott(gsState, 220);
      refreshGrayScottCad(true);
      running = true;
    } else if (demo === 'gs-labyrinth') {
      selectTab('grayscott');
      applyGrayScottPreset('labyrinth');
      gsPaletteSelect.value = 'thermal';
      gsShowContours.checked = true;
      stepGrayScott(gsState, 160);
      refreshGrayScottCad(true);
      running = true;
    } else if (demo === 'nca-heal') {
      selectTab('nca');
      ncaPackSelect.value = 'porous-patch';
      ncaPackId = 'porous-patch';
      const w = NCA_PACKS[ncaPackId];
      ncaState = createNcaState(ncaPackId, syncSeed());
      stepNca(ncaState, w, 90);
      applyScalpelFractionCut(ncaState, w, 0.35, 'right-half');
      ncaViewSelect.value = 'rgba';
      refreshNcaCad();
      running = true;
    } else if (demo === 'swarm-heal') {
      selectTab('swarm');
      swarmMorphSelect.value = 'bridge';
      swarmMorph = 'bridge';
      swarmState = createSwarmState('bridge', {
        robotCount: 36,
        commRadius: Number(swarmRadiusSlider.value),
        seed: syncSeed(),
      });
      stepSwarmGnca(swarmState, 140);
      damageSwarmFraction(swarmState, 0.25, 'center');
      running = true;
    }
    updateUiReadouts();
    renderActiveStage();
    window.scrollTo({ top: 0, behavior: 'smooth' });
  });
}

// Animation Loop
function tickFrame(now: number): void {
  const dtMs = Math.max(1, now - lastFrameTime);
  lastFrameTime = now;
  const instFps = Math.min(120, 1000 / dtMs);
  smoothedFps = 0.88 * smoothedFps + 0.12 * instFps;

  if (running) {
    frameCounter++;
    if (activeTab === 'grayscott') {
      stepGrayScott(gsState, stepsPerFrame);
      if (frameCounter % 2 === 0) {
        refreshGrayScottCad(true);
      }
    } else if (activeTab === 'nca') {
      stepNca(ncaState, NCA_PACKS[ncaPackId], Math.min(8, stepsPerFrame));
      if (frameCounter % 3 === 0) {
        refreshNcaCad();
      }
    } else {
      stepSwarmGnca(swarmState, Math.min(4, Math.max(1, Math.ceil(stepsPerFrame * 0.5))));
    }
    updateUiReadouts();
    renderActiveStage();
  }

  window.requestAnimationFrame(tickFrame);
}

// Initial boot
refreshGrayScottCad(true);
updateUiReadouts();
renderActiveStage();
window.requestAnimationFrame(tickFrame);
