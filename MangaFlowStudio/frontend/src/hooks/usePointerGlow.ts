import { useEffect } from 'react';

/**
 * Project 2100 — Zero-React-Rerender 60fps Global Pointer Spotlight & 3D Tilt Engine.
 *
 * Delegated once at app root:
 * - Any element with `[data-glow-card]` receives live `--mx` / `--my` (px) and `data-glow-active="1"`.
 * - Any element with `[data-tilt-card]` ALSO receives smooth 3D `--rx` / `--ry` (deg) and `--gx` / `--gy` (%)
 *   for holographic specular foil sweep.
 * Respects `prefers-reduced-motion: reduce` automatically.
 */
export function useGlobalSpatialOptics(): void {
  useEffect(() => {
    if (typeof window === 'undefined') return;
    const reducedMotion = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;

    let activeGlowEl: HTMLElement | null = null;
    let activeTiltEl: HTMLElement | null = null;
    let rafId: number | null = null;
    let lastClientX = 0;
    let lastClientY = 0;
    let lastTarget: EventTarget | null = null;

    const resetTilt = (el: HTMLElement | null) => {
      if (!el) return;
      el.removeAttribute('data-tilt-active');
      el.style.setProperty('--rx', '0deg');
      el.style.setProperty('--ry', '0deg');
      el.style.setProperty('--gx', '50%');
      el.style.setProperty('--gy', '50%');
    };

    const resetGlow = (el: HTMLElement | null) => {
      if (!el) return;
      el.removeAttribute('data-glow-active');
    };

    const flush = () => {
      rafId = null;
      const node = lastTarget instanceof HTMLElement ? lastTarget : null;

      // 1) Specular Pointer Glow Card
      const glowEl = node?.closest?.('[data-glow-card]') as HTMLElement | null;
      if (glowEl !== activeGlowEl) {
        resetGlow(activeGlowEl);
        activeGlowEl = glowEl;
      }
      if (glowEl) {
        const rect = glowEl.getBoundingClientRect();
        if (rect.width > 0 && rect.height > 0) {
          const x = Math.round(lastClientX - rect.left);
          const y = Math.round(lastClientY - rect.top);
          glowEl.style.setProperty('--mx', `${x}px`);
          glowEl.style.setProperty('--my', `${y}px`);
          glowEl.setAttribute('data-glow-active', '1');
        }
      }

      // 2) Collectible 3D Perspective Tilt Card
      const tiltEl = reducedMotion ? null : ((node?.closest?.('[data-tilt-card]') as HTMLElement | null) ?? null);
      if (tiltEl !== activeTiltEl) {
        resetTilt(activeTiltEl);
        activeTiltEl = tiltEl;
      }
      if (tiltEl) {
        const rect = tiltEl.getBoundingClientRect();
        if (rect.width > 0 && rect.height > 0) {
          const nx = Math.max(-0.5, Math.min(0.5, (lastClientX - rect.left) / rect.width - 0.5));
          const ny = Math.max(-0.5, Math.min(0.5, (lastClientY - rect.top) / rect.height - 0.5));
          const rx = (-ny * 9.5).toFixed(2);
          const ry = (nx * 11.0).toFixed(2);
          const gx = Math.round((nx + 0.5) * 100);
          const gy = Math.round((ny + 0.5) * 100);
          tiltEl.style.setProperty('--rx', `${rx}deg`);
          tiltEl.style.setProperty('--ry', `${ry}deg`);
          tiltEl.style.setProperty('--gx', `${gx}%`);
          tiltEl.style.setProperty('--gy', `${gy}%`);
          tiltEl.setAttribute('data-tilt-active', '1');
        }
      }
    };

    const onPointerMove = (e: PointerEvent) => {
      lastClientX = e.clientX;
      lastClientY = e.clientY;
      lastTarget = e.target;
      if (rafId === null) {
        rafId = window.requestAnimationFrame(flush);
      }
    };

    const onWindowLeave = () => {
      resetGlow(activeGlowEl);
      resetTilt(activeTiltEl);
      activeGlowEl = null;
      activeTiltEl = null;
    };

    window.addEventListener('pointermove', onPointerMove, { passive: true });
    window.addEventListener('blur', onWindowLeave);
    document.addEventListener('pointerleave', onWindowLeave);
    return () => {
      if (rafId !== null) window.cancelAnimationFrame(rafId);
      window.removeEventListener('pointermove', onPointerMove);
      window.removeEventListener('blur', onWindowLeave);
      document.removeEventListener('pointerleave', onWindowLeave);
      resetGlow(activeGlowEl);
      resetTilt(activeTiltEl);
    };
  }, []);
}
