/** @type {import('tailwindcss').Config} */
export default {
  darkMode: "class",
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: [
          "Inter",
          "ui-sans-serif",
          "system-ui",
          "-apple-system",
          "BlinkMacSystemFont",
          "Segoe UI",
          "sans-serif",
        ],
        display: [
          '"Plus Jakarta Sans"',
          "Inter",
          "ui-sans-serif",
          "system-ui",
          "sans-serif",
        ],
        mono: [
          '"JetBrains Mono"',
          "ui-monospace",
          "SFMono-Regular",
          "Menlo",
          "monospace",
        ],
      },
      colors: {
        brand: {
          400: "#2dd4bf",
          500: "#14b8a6",
          600: "#0d9488",
          700: "#0f766e",
        },
        surface: {
          950: "#070b0f",
          900: "#0d131a",
          850: "#111922",
          800: "#16202b",
          700: "#223040",
        },
      },
      boxShadow: {
        glow: "0 0 36px -8px rgba(20, 184, 166, 0.35)",
        card: "0 1px 0 0 rgba(255, 255, 255, 0.04) inset, 0 18px 42px -24px rgba(0, 0, 0, 0.85)",
      },
    },
  },
  plugins: [],
};
