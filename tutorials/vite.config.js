import { readFileSync } from 'node:fs';
import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';
import { viteSingleFile } from 'vite-plugin-singlefile';
import { parse } from 'yaml';

const repository = new URL('../', import.meta.url);
const read = (name) => readFileSync(new URL(name, repository), 'utf8');

// Pliki content/*.yml jako moduły JS.
const yaml = {
  name: 'yaml',
  transform(source, id) {
    if (id.endsWith('.yml')) return { code: `export default ${JSON.stringify(parse(source))}`, map: null };
  },
};

// Jeden plik docs/index.html bez zasobów zewnętrznych: otwiera się z dysku, bez serwera.
export default defineConfig({
  base: './',
  plugins: [yaml, react(), viteSingleFile()],
  define: {
    __GEM_VERSION__: JSON.stringify(read('lib/rbtorchrl_ai/version.rb').match(/VERSION = '(.+?)'/)[1]),
    __LIBTORCH_VERSION__: JSON.stringify(read('.github/workflows/ci.yml').match(/LIBTORCH_VERSION: (\S+)/)[1]),
  },
  // W docs jest też dokumentacja gema w Markdown, więc katalog nie jest czyszczony.
  build: { outDir: '../docs', emptyOutDir: false },
});
