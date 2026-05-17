/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  theme: {
    extend: {
      colors: {
        shl: {
          green: '#00A650',
          'green-dark': '#007A3D',
          'green-light': '#E6F7EE',
          navy: '#1B2B4B',
          'navy-light': '#2D4373',
          'gray-bg': '#F5F6F8',
          'gray-border': '#E2E4E9',
          'gray-text': '#6B7280',
        },
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', 'sans-serif'],
      },
      keyframes: {
        'card-in': {
          '0%': { opacity: '0', transform: 'translateY(8px)' },
          '100%': { opacity: '1', transform: 'translateY(0)' },
        },
      },
      animation: {
        'card-in': 'card-in 0.2s ease-out forwards',
      },
    },
  },
  plugins: [],
}
