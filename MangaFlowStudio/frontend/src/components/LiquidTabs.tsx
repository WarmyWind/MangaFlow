import React, { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { playGlassTick } from './spatial2100';

export interface LiquidTabOption<T extends string = string> {
  id: T;
  label: React.ReactNode;
  icon?: React.ReactNode;
  testId?: string;
  title?: string;
  disabled?: boolean;
  pillClassName?: string;
}

interface LiquidTabsProps<T extends string = string> {
  options: LiquidTabOption<T>[];
  value: T;
  onChange: (value: T) => void;
  containerTestId?: string;
  className?: string;
  buttonClassName?: string;
  activeTextClassName?: string;
  inactiveTextClassName?: string;
  pillClassName?: string;
  fullWidth?: boolean;
}

/**
 * Project 2100 Liquid Spring Segmented Control.
 * Measures active button geometry via layout effect & ResizeObserver and glides a
 * GPU-composited pill indicator (`translate3d` + `width`, cubic-bezier(0.22, 1, 0.36, 1)).
 */
export function LiquidTabs<T extends string = string>({
  options,
  value,
  onChange,
  containerTestId,
  className = '',
  buttonClassName = 'h-7 px-2.5 text-xs',
  activeTextClassName = 'text-white',
  inactiveTextClassName = 'text-studio-secondary hover:text-studio-text',
  pillClassName = 'bg-indigo-600 shadow-sm',
  fullWidth = false,
}: LiquidTabsProps<T>) {
  const containerRef = useRef<HTMLDivElement>(null);
  const btnRefs = useRef<Record<string, HTMLButtonElement | null>>({});
  const [pill, setPill] = useState<{ left: number; width: number; ready: boolean }>({
    left: 0,
    width: 0,
    ready: false,
  });

  const activeOpt = options.find((o) => o.id === value);

  const measure = () => {
    const activeBtn = btnRefs.current[value];
    if (!activeBtn) return;
    setPill({
      left: activeBtn.offsetLeft,
      width: activeBtn.offsetWidth,
      ready: activeBtn.offsetWidth > 0,
    });
  };

  useLayoutEffect(() => {
    measure();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [value, options.length]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el || typeof ResizeObserver === 'undefined') return;
    const ro = new ResizeObserver(() => measure());
    ro.observe(el);
    return () => ro.disconnect();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [value]);

  return (
    <div
      ref={containerRef}
      data-testid={containerTestId}
      className={`relative inline-flex items-center p-0.5 rounded-lg border border-studio-border bg-studio-surface ${
        fullWidth ? 'w-full flex' : ''
      } ${className}`}
    >
      {/* Liquid Gliding Spring Pill Indicator */}
      {pill.ready && (
        <span
          aria-hidden="true"
          data-testid="liquid-pill-indicator"
          style={{
            transform: `translate3d(${pill.left}px, 0, 0)`,
            width: `${pill.width}px`,
            transition:
              'transform 280ms cubic-bezier(0.22, 1, 0.36, 1), width 280ms cubic-bezier(0.22, 1, 0.36, 1)',
          }}
          className={`pointer-events-none absolute top-0.5 bottom-0.5 left-0 rounded-md ${
            activeOpt?.pillClassName || pillClassName
          }`}
        />
      )}

      {options.map((opt) => {
        const active = opt.id === value;
        return (
          <button
            key={opt.id}
            ref={(node) => {
              btnRefs.current[opt.id] = node;
            }}
            type="button"
            data-testid={opt.testId}
            disabled={opt.disabled}
            title={opt.title}
            onClick={() => {
              if (opt.id !== value) playGlassTick(1.06);
              onChange(opt.id);
            }}
            className={`relative z-10 rounded-md font-medium flex items-center justify-center gap-1 whitespace-nowrap select-none transition-colors duration-200 active:scale-[0.97] disabled:opacity-45 ${
              fullWidth ? 'flex-1 min-w-0' : ''
            } ${buttonClassName} ${active ? activeTextClassName : inactiveTextClassName}`}
          >
            {opt.icon}
            <span>{opt.label}</span>
          </button>
        );
      })}
    </div>
  );
}
