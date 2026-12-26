/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  darkMode: ['class', '[data-theme="dark"]'],
  theme: {
    extend: {
      fontFamily: {
        sans: ['Inter', '"Noto Sans SC"', '"Microsoft YaHei"', 'system-ui', 'sans-serif'],
        serif: ['"Noto Serif SC"', 'Songti SC', 'SimSun', 'serif'],
        mono: ['"JetBrains Mono"', 'Consolas', 'monospace'],
      },
      colors: {
        studio: {
          app: 'var(--bg-app)',
          panel: 'var(--bg-panel)',
          surface: 'var(--bg-surface)',
          hover: 'var(--bg-surface-hover)',
          border: 'var(--border)',
          borderStrong: 'var(--border-strong)',
          text: 'var(--text-primary)',
          secondary: 'var(--text-secondary)',
          muted: 'var(--text-muted)',
          accent: 'var(--accent)',
          accentHover: 'var(--accent-hover)',
        },
      },
      boxShadow: {
        paper: '0 22px 64px -14px rgba(0, 0, 0, 0.55), 0 4px 16px -2px rgba(0, 0, 0, 0.35)',
        paperLight: '0 22px 54px -14px rgba(15, 23, 42, 0.22), 0 4px 14px -2px rgba(15, 23, 42, 0.10)',
        float: '0 12px 32px -6px rgba(0, 0, 0, 0.42)',
      },
    },
  },
  plugins: [],
};
