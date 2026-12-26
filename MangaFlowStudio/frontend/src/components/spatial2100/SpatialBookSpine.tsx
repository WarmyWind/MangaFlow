import React from 'react';

export interface SpatialBookSpineProps {
  /** Optical crease & paper-roll shading strength multiplier (0.5..1.5, default 1). */
  intensity?: number;
  /** Total width in px of the curved center spine crease + paper specular roll zone (default 84). */
  spineWidth?: number;
  /** Render subtle physical paper-edge rim & page-stack depth along outer spread edges (default true). */
  showOuterRim?: boolean;
  /** Reading direction for subtle studio key-light asymmetry ('rtl' | 'ltr', default 'rtl'). */
  direction?: 'rtl' | 'ltr';
  className?: string;
}

/**
 * SpatialBookSpine — Year-2100 Physical Collector's Artbook Center-Spine Optics Overlay.
 *
 * Renders a realistic multi-stop curved radial book-crease shadow, flanking paper-crown
 * specular highlights where open manga pages catch studio light, and subtle top/bottom
 * binding valley occlusion. Strictly `pointer-events: none` — zero layout or click impact.
 */
export const SpatialBookSpine: React.FC<SpatialBookSpineProps> = ({
  intensity = 1,
  spineWidth = 84,
  showOuterRim = true,
  direction = 'rtl',
  className = '',
}) => {
  const k = Math.max(0.4, Math.min(1.6, Number.isFinite(intensity) ? intensity : 1));
  const clampedWidth = Math.max(44, Math.min(140, Math.round(spineWidth)));

  // Subtle directional studio lighting asymmetry (soft key light from reading-start side)
  const leftPeak = (direction === 'rtl' ? 0.14 : 0.22) * k;
  const rightPeak = (direction === 'rtl' ? 0.22 : 0.14) * k;
  const coreDark = Math.min(0.72, 0.54 * k);
  const midValley = Math.min(0.45, 0.28 * k);
  const softFalloff = Math.min(0.2, 0.09 * k);

  return (
    <div
      aria-hidden="true"
      data-testid="spatial-book-spine"
      className={`pointer-events-none select-none absolute inset-0 overflow-hidden rounded-[inherit] ${className}`}
    >
      {/* 1) Multi-Stop Curved Page-Roll & Binding Crease Shading */}
      <div
        className="absolute inset-y-0 left-1/2 -translate-x-1/2"
        style={{
          width: `${clampedWidth}px`,
          background: `linear-gradient(
            90deg,
            rgba(0, 0, 0, 0) 0%,
            rgba(255, 255, 255, ${leftPeak.toFixed(3)}) 16%,
            rgba(15, 23, 42, ${softFalloff.toFixed(3)}) 30%,
            rgba(6, 9, 18, ${midValley.toFixed(3)}) 44%,
            rgba(2, 4, 10, ${coreDark.toFixed(3)}) 50%,
            rgba(6, 9, 18, ${midValley.toFixed(3)}) 56%,
            rgba(15, 23, 42, ${softFalloff.toFixed(3)}) 70%,
            rgba(255, 255, 255, ${rightPeak.toFixed(3)}) 84%,
            rgba(0, 0, 0, 0) 100%
          )`,
        }}
      />

      {/* 2) Razor-Thin Optical Paper-Fold Specular Catchlight Right Beside the Seam */}
      <div
        className="absolute inset-y-0 left-1/2 -translate-x-1/2 w-[3px]"
        style={{
          background: `linear-gradient(
            90deg,
            rgba(255, 255, 255, ${(0.14 * k).toFixed(3)}) 0%,
            rgba(0, 0, 0, ${Math.min(0.82, 0.64 * k).toFixed(3)}) 50%,
            rgba(255, 255, 255, ${(0.18 * k).toFixed(3)}) 100%
          )`,
        }}
      />

      {/* 3) Top & Bottom Radial Binding-Valley Ambient Occlusion */}
      <div
        className="absolute top-0 left-1/2 -translate-x-1/2 h-14"
        style={{
          width: `${Math.round(clampedWidth * 1.15)}px`,
          background: `radial-gradient(ellipse at 50% 0%, rgba(2, 4, 10, ${Math.min(
            0.52,
            0.34 * k,
          ).toFixed(3)}) 0%, rgba(2, 4, 10, ${(0.12 * k).toFixed(3)}) 42%, transparent 74%)`,
        }}
      />
      <div
        className="absolute bottom-0 left-1/2 -translate-x-1/2 h-14"
        style={{
          width: `${Math.round(clampedWidth * 1.15)}px`,
          background: `radial-gradient(ellipse at 50% 100%, rgba(2, 4, 10, ${Math.min(
            0.56,
            0.38 * k,
          ).toFixed(3)}) 0%, rgba(2, 4, 10, ${(0.14 * k).toFixed(3)}) 42%, transparent 74%)`,
        }}
      />

      {/* 4) Subtle Outer Paper-Edge Inner Highlight & Stacked Page Fore-Edge Rim */}
      {showOuterRim && (
        <>
          <div
            className="absolute inset-0 rounded-[inherit]"
            style={{
              boxShadow:
                'inset 0 1px 0 rgba(255, 255, 255, 0.28), inset 0 -1px 0 rgba(0, 0, 0, 0.22), inset 3px 0 6px rgba(0, 0, 0, 0.14), inset -3px 0 6px rgba(0, 0, 0, 0.14)',
            }}
          />
          <div
            className="absolute inset-y-1 left-0 w-[3px] opacity-40"
            style={{
              backgroundImage:
                'repeating-linear-gradient(90deg, rgba(255,255,255,0.7) 0px, rgba(148,163,184,0.45) 1px, rgba(255,255,255,0.6) 2px)',
            }}
          />
          <div
            className="absolute inset-y-1 right-0 w-[3px] opacity-40"
            style={{
              backgroundImage:
                'repeating-linear-gradient(90deg, rgba(255,255,255,0.6) 0px, rgba(148,163,184,0.45) 1px, rgba(255,255,255,0.7) 2px)',
            }}
          />
        </>
      )}
    </div>
  );
};
