import { defineConfig } from 'vitest/config';

export default defineConfig({
  test: {
    globals: true,
    environment: 'node',
    coverage: {
      provider: 'v8',
      reporter: ['text', 'json', 'html', 'lcov'],
      include: ['src/lmlite/js/**/*.js'],
      exclude: ['src/lmlite/**/*.test.js', 'src/lmlite/js/test-support.js', 'node_modules/']
    }
  }
});
