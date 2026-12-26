import React, { useEffect, useState } from 'react';
import type { ThemeMode } from '../types/studio';

interface AmbientPalette {
  c1: string; // "r, g, b"
  c2: string;
  c3: string;
  source: string;
}

const DEFAULT_PALETTE: AmbientPalette = {
  c1: '99, 102, 241',
  c2: '168, 85, 247',
  c3: '14, 165, 233',
  source: 'default',
};

const paletteCache = new Map<string, AmbientPalette>();

function boostSaturation(r: number, g: number, b: number): [number, number, number] {
  const avg = (r + g + b) / 3;
  const factor = 1.45;
  const clamp = (v: number) => Math.max(42, Math.min(238, Math.round(v)));
  return [
    clamp(avg + (r - avg) * factor),
    clamp(avg + (g - avg) * factor),
    clamp(avg + (b - avg) * factor),
  ];
}

function sampleImagePalette(url: string): Promise<AmbientPalette> {
  const cached = paletteCache.get(url);
  if (cached) return Promise.resolve(cached);

  return new Promise((resolve) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      try {
        const size = 16;
        const canvas = document.createElement('canvas');
        canvas.width = size;
        canvas.height = size;
        const ctx = canvas.getContext('2d', { willReadFrequently: true });
        if (!ctx) {
          resolve(DEFAULT_PALETTE);
          return;
        }
        ctx.drawImage(img, 0, 0, size, size);
        const { data } = ctx.getImageData(0, 0, size, size);

        // Bucket into warm/cool/mid vibrant accents (skip pure white paper & pure black ink)
        let warmR = 0, warmG = 0, warmB = 0, warmW = 0;
        let coolR = 0, coolG = 0, coolB = 0, coolW = 0;
        let midR = 0, midG = 0, midB = 0, midW = 0;

        for (let i = 0; i < data.length; i += 4) {
          const r = data[i];
          const g = data[i + 1];
          const b = data[i + 2];
          const a = data[i + 3];
          if (a < 120) continue;
          const max = Math.max(r, g, b);
          const min = Math.min(r, g, b);
          const lum = 0.299 * r + 0.587 * g + 0.114 * b;
          // Ignore stark paper margins (>242) and deep ink borders (<18)
          if (lum > 242 || lum < 18) continue;
          const sat = max > 0 ? (max - min) / max : 0;
          const weight = 0.25 + sat * 2.4;

          if (r >= b + 14) {
            warmR += r * weight;
            warmG += g * weight;
            warmB += b * weight;
            warmW += weight;
          } else if (b >= r + 10) {
            coolR += r * weight;
            coolG += g * weight;
            coolB += b * weight;
            coolW += weight;
          } else {
            midR += r * weight;
            midG += g * weight;
            midB += b * weight;
            midW += weight;
          }
        }

        const primary =
          warmW >= coolW && warmW > 0.5
            ? boostSaturation(warmR / warmW, warmG / warmW, warmB / warmW)
            : coolW > 0.5
              ? boostSaturation(coolR / coolW, coolG / coolW, coolB / coolW)
              : midW > 0.5
                ? boostSaturation(midR / midW, midG / midW, midB / midW)
                : ([99, 102, 241] as [number, number, number]);

        const secondary =
          coolW > 0.4 && warmW >= coolW
            ? boostSaturation(coolR / coolW, coolG / coolW, coolB / coolW)
            : warmW > 0.4 && coolW > warmW
              ? boostSaturation(warmR / warmW, warmG / warmW, warmB / warmW)
              : ([139, 92, 246] as [number, number, number]);

        const tertiary =
          midW > 0.4
            ? boostSaturation(midR / midW, midG / midW, midB / midW)
            : ([14, 165, 233] as [number, number, number]);

        const result: AmbientPalette = {
          c1: `${primary[0]}, ${primary[1]}, ${primary[2]}`,
          c2: `${secondary[0]}, ${secondary[1]}, ${secondary[2]}`,
          c3: `${tertiary[0]}, ${tertiary[1]}, ${tertiary[2]}`,
          source: 'sampled',
        };
        if (paletteCache.size > 40) {
          const firstKey = paletteCache.keys().next().value;
          if (firstKey) paletteCache.delete(firstKey);
        }
        paletteCache.set(url, result);
        resolve(result);
      } catch {
        resolve(DEFAULT_PALETTE);
      }
    };
    img.onerror = () => resolve(DEFAULT_PALETTE);
    img.src = url;
  });
}

interface AmbientBackdropProps {
  imageUrl?: string | null;
  theme?: ThemeMode;
  variant?: 'canvas' | 'reader';
  overridePalette?: [string, string, string] | null;
  className?: string;
}

/**
 * Project 2100 Adaptive Ambient Canvas Cinema Halo + Subtle Spatial Horizon Grid.
 * Strictly `pointer-events: none` — reacts organically to active manga artwork colors.
 */
export const AmbientBackdrop: React.FC<AmbientBackdropProps> = ({
  imageUrl,
  theme = 'dark',
  variant = 'canvas',
  overridePalette = null,
  className = '',
}) => {
  const [palette, setPalette] = useState<AmbientPalette>(DEFAULT_PALETTE);

  useEffect(() => {
    if (!imageUrl) {
      setPalette(DEFAULT_PALETTE);
      return;
    }
    let cancelled = false;
    void sampleImagePalette(imageUrl).then((pal) => {
      if (!cancelled) setPalette(pal);
    });
    return () => {
      cancelled = true;
    };
  }, [imageUrl]);

  const effectivePalette: AmbientPalette = overridePalette
    ? { c1: overridePalette[0], c2: overridePalette[1], c3: overridePalette[2], source: 'override' }
    : palette;

  // Broadcast live ambient colors to document root so QuantumCanvasField & glass edges sync organically!
  useEffect(() => {
    if (variant !== 'canvas') return;
    const root = document.documentElement;
    root.style.setProperty('--ambient-c1', effectivePalette.c1);
    root.style.setProperty('--ambient-c2', effectivePalette.c2);
    root.style.setProperty('--ambient-c3', effectivePalette.c3);
  }, [effectivePalette.c1, effectivePalette.c2, effectivePalette.c3, variant]);

  const isLight = theme === 'light' && variant === 'canvas';
  const alphaPrimary = variant === 'reader' ? 0.38 : isLight ? 0.28 : 0.36;
  const alphaSecondary = variant === 'reader' ? 0.32 : isLight ? 0.22 : 0.30;
  const alphaTertiary = variant === 'reader' ? 0.22 : isLight ? 0.15 : 0.22;

  return (
    <div
      aria-hidden="true"
      data-testid={variant === 'reader' ? 'reader-ambient-backdrop' : 'ambient-canvas-backdrop'}
      data-ambient-palette={`${effectivePalette.c1}|${effectivePalette.c2}`}
      data-ambient-source={effectivePalette.source}
      className={`pointer-events-none absolute inset-0 overflow-hidden select-none ${className}`}
      style={
        {
          '--ambient-c1': effectivePalette.c1,
          '--ambient-c2': effectivePalette.c2,
          '--ambient-c3': effectivePalette.c3,
        } as React.CSSProperties
      }
    >
      {/* Artwork-Reactive Ambient Cinema Halo Orbs (1000ms smooth optical crossfade) */}
      <div
        className="absolute inset-0 transition-all duration-1000 ease-out"
        style={{
          background: `
            radial-gradient(52% 62% at 22% 38%, rgba(${effectivePalette.c1}, ${alphaPrimary}) 0%, transparent 74%),
            radial-gradient(52% 62% at 78% 62%, rgba(${effectivePalette.c2}, ${alphaSecondary}) 0%, transparent 74%),
            radial-gradient(58% 42% at 50% 8%, rgba(${effectivePalette.c3}, ${alphaTertiary}) 0%, transparent 76%)
          `,
        }}
      />

      {/* Precision Spatial Perspective Horizon Grid (subtle optical architectural depth) */}
      {variant === 'canvas' && (
        <div
          className="absolute inset-x-0 bottom-0 h-[44%] opacity-90"
          style={{
            backgroundImage: `
              linear-gradient(to right, var(--horizon-line) 1px, transparent 1px),
              linear-gradient(to bottom, var(--horizon-line) 1px, transparent 1px)
            `,
            backgroundSize: '42px 42px',
            transform: 'perspective(520px) rotateX(60deg) scale(1.38)',
            transformOrigin: 'center bottom',
            WebkitMaskImage: 'linear-gradient(to top, rgba(0,0,0,0.85) 0%, transparent 90%)',
            maskImage: 'linear-gradient(to top, rgba(0,0,0,0.85) 0%, transparent 90%)',
          }}
        />
      )}

      {/* Soft Optical Cinema Vignette (keeps flanking auras luminous!) */}
      <div
        className="absolute inset-0"
        style={{
          background: isLight
            ? 'radial-gradient(circle at 50% 48%, transparent 66%, rgba(15, 23, 42, 0.05) 100%)'
            : 'radial-gradient(circle at 50% 48%, transparent 64%, rgba(4, 6, 12, 0.28) 100%)',
        }}
      />
    </div>
  );
};
