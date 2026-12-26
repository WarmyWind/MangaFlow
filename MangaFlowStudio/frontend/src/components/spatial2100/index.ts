/**
 * Project 2100 — Spatial Motion, Shader & Sensory Suite (`spatial2100`).
 *
 * Self-contained, zero-heavy-dependency, 60fps dual-theme (Spatial Obsidian Dark +
 * Porcelain Daylight Optics Light), `prefers-reduced-motion` compliant React components & audio engine.
 */

export { QuantumCanvasField } from './QuantumCanvasField';
export type { QuantumCanvasFieldProps } from './QuantumCanvasField';

export {
  TactileSoundEngine,
  isSoundEnabled,
  setSoundEnabled,
  onSoundEnabledChange,
  setSoundMasterGain,
  getSoundMasterGain,
  playGlassTick,
  playPageSwoosh,
  playLivingChime,
  playSuccessAura,
  disposeSoundEngine,
} from './TactileSoundEngine';

export { HolographicBookShowcase } from './HolographicBookShowcase';
export type { HolographicBookShowcaseProps } from './HolographicBookShowcase';

export {
  DirectorTimelineStrip,
  LIVING_PRESET_PALETTES,
} from './DirectorTimelineStrip';
export type {
  DirectorTimelinePanelItem,
  DirectorTimelineStripProps,
  LivingPresetVisualMeta,
} from './DirectorTimelineStrip';

export { BgmWaveOrb, DEFAULT_BGM_PRESETS } from './BgmWaveOrb';
export type { BgmPresetItem, BgmWaveOrbProps } from './BgmWaveOrb';

export { SpatialTelemetryRibbon } from './SpatialTelemetryRibbon';
export type { SpatialTelemetryRibbonProps } from './SpatialTelemetryRibbon';

export { CinemaTimelineScrubber } from './CinemaTimelineScrubber';
export type {
  CinemaScrubberPageMeta,
  CinemaTimelineScrubberProps,
} from './CinemaTimelineScrubber';

export { SpatialSplitDivider } from './SpatialSplitDivider';
export type { SpatialSplitDividerProps } from './SpatialSplitDivider';

export { AiDirectorOrb } from './AiDirectorOrb';
export type { AiDirectorOrbAction, AiDirectorOrbProps } from './AiDirectorOrb';

export { SpatialExportReveal } from './SpatialExportReveal';
export type { SpatialExportRevealProps } from './SpatialExportReveal';

export { SpatialBookSpine } from './SpatialBookSpine';
export type { SpatialBookSpineProps } from './SpatialBookSpine';

export { HoloGeneratingVeil } from './HoloGeneratingVeil';
export type { HoloGeneratingVeilProps } from './HoloGeneratingVeil';

export { ProjectGalleryDeck } from './ProjectGalleryDeck';
export type {
  ProjectGalleryItem,
  ProjectGalleryDeckProps,
} from './ProjectGalleryDeck';

export {
  SpatialHotkeysHud,
  DEFAULT_HOTKEY_COLUMNS,
} from './SpatialHotkeysHud';
export type {
  HotkeyHudEntry,
  HotkeyHudColumn,
  SpatialHotkeysHudProps,
} from './SpatialHotkeysHud';

export { SpatialZenPill } from './SpatialZenPill';
export type { SpatialZenPillProps } from './SpatialZenPill';

export { SpatialPosterCard } from './SpatialPosterCard';
export type {
  SharePosterTheme,
  SharePosterResult,
  CollectorBundleResult,
  SpatialPosterCardProps,
} from './SpatialPosterCard';

export {
  LivingPanelStage,
  LIVING_ARCHETYPE_CATALOG,
  normalizeLivingArchetype,
  inferAtmosphereKind,
} from './LivingPanelStage';
export type {
  LivingArchetype,
  AtmosphereVfxKind,
  LivingPanelLayers,
  LivingPanelStageProps,
  LivingArchetypeMeta,
} from './LivingPanelStage';

export {
  SfxSoundboardCard,
  DEFAULT_COMIC_SFX_CATALOG,
} from './SfxSoundboardCard';
export type {
  ComicSfxCueItem,
  SfxSoundboardCardProps,
} from './SfxSoundboardCard';

export { LayerDepthMiniPreview } from './LayerDepthMiniPreview';
export type { LayerDepthMiniPreviewProps } from './LayerDepthMiniPreview';
