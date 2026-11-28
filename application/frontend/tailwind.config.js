/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  darkMode: 'class',
  theme: {
    extend: {
      colors: {
        'bg-primary': '#080D18',
        'bg-secondary': '#101827',
        'bg-card': '#151F30',
        'border-custom': '#1E2D45',
        'accent-cyan': '#22D3EE',
        'accent-blue': '#3B82F6',
        'status-success': '#22C55E',
        'status-warning': '#F59E0B',
        'status-danger': '#EF4444',
        'text-primary': '#F8FAFC',
        'text-secondary': '#94A3B8',
      },
      fontFamily: {
        mono: ['JetBrains Mono', 'Menlo', 'Monaco', 'Courier New', 'monospace'],
        sans: ['Inter', 'system-ui', '-apple-system', 'sans-serif'],
      },
    },
  },
  plugins: [],
}
