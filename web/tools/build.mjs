// Bundles the demo app, the parity test page, an ESM library build, the WebGPU decoder worker and its HQ
// helper workers. The WebAssembly cx2 decoder and the cx2 tables are served from ../wasm/www (see
// tools/serve.mjs). The workers (dist/gpu-worker.js, cx2-worker.js, render-worker.js) are also copied to
// ../wasm/www/picotone/, next to the WebAssembly worker, for PicotoneDecoder's `backend: 'webgpu'`.
import { build } from 'esbuild';
import { copyFileSync, mkdirSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const common = { bundle: true, format: 'esm', target: 'es2022', sourcemap: true, logLevel: 'info', absWorkingDir: root };

await build({
  ...common,
  entryPoints: { app: 'src/app/main.ts', parity: 'src/test/parity.ts', 'hq-kernels': 'src/test/hq-kernels.ts' },
  outdir: 'public/build',
  minify: true,
});
await build({ ...common, entryPoints: { 'picotone-webgpu': 'src/index.ts' }, outdir: 'dist', minify: false });
await build({ ...common, entryPoints: { 'gpu-worker': 'src/worker.ts' }, outdir: 'dist', minify: true, sourcemap: false });
await build({
  ...common,
  entryPoints: { 'cx2-worker': 'src/cx2-worker.ts', 'render-worker': 'src/render-worker.ts' },
  outdir: 'dist',
  minify: true,
  sourcemap: false,
});

const deploy = join(root, '..', 'wasm', 'www', 'picotone');
mkdirSync(deploy, { recursive: true });
for (const file of ['gpu-worker.js', 'cx2-worker.js', 'render-worker.js']) copyFileSync(join(root, 'dist', file), join(deploy, file));
console.log(`copied dist/gpu-worker.js, cx2-worker.js and render-worker.js to ${deploy}`);
