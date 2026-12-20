import { defineConfig } from 'vitest/config';

export default defineConfig({
  test: {
    globals: true,
    environment: 'node',
    silent: 'passed-only', // a test's console output shows only if it fails: expected error logs bury vitest's summary
    coverage: {
      provider: 'v8',
      reporter: ['text', 'json', 'html', 'lcov'],
      include: ['src/lmlite/js/**/*.js'],
      exclude: ['src/lmlite/**/*.test.js', 'src/lmlite/js/test-support.js', 'node_modules/']
    }
  }
});
