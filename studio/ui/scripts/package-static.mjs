import { cpSync, existsSync, readFileSync, writeFileSync } from 'node:fs';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawnSync } from 'node:child_process';

const ui = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const studio = resolve(ui, '..');
const source = resolve(process.env.STUDIO_DEMO_DATA ?? resolve(studio, 'artifacts/static-demo'));
if (!existsSync(resolve(source, 'manifest.json'))) throw new Error('Prepare the publication first, or set STUDIO_DEMO_DATA to its directory. See studio/docs/static-deployment.md.');
const check = spawnSync(process.env.STUDIO_VERIFY_PYTHON ?? 'python3', [resolve(studio, 'scripts/static_demo.py'), 'verify', source], { stdio: 'inherit' });
if (check.status !== 0) throw new Error('Static publication verification failed.');
const output = resolve(ui, 'dist-static');
cpSync(source, resolve(output, 'demo'), { recursive: true });
const licenses = ['react', 'react-dom', 'scheduler', 'vite'].map(name => {
  const directory = resolve(ui, 'node_modules', name);
  const pkg = JSON.parse(readFileSync(resolve(directory, 'package.json'), 'utf8'));
  const license = resolve(directory, name === 'vite' ? 'LICENSE.md' : 'LICENSE');
  return `${name} ${pkg.version}\n\n${readFileSync(license, 'utf8')}`;
});
writeFileSync(resolve(output, 'frontend-licenses.txt'), licenses.join('\n\n--------------------\n\n'));
// Only public teaching resources are copied; runtime data and research files are never swept into the site.
cpSync(resolve(studio, 'docs/primers'), resolve(output, 'docs/primers'), { recursive: true });
// Rendered Markdown lives with the reviewed source revision; the interactive lab
// itself is fully local. This avoids serving raw Markdown with broken onward links.
const sourceUrl = process.env.VITE_STUDIO_SOURCE_URL ?? 'https://github.com/IBM/table-representation-evals/blob/main/studio';
const lab = resolve(output, 'docs/primers/lab.html');
writeFileSync(lab, readFileSync(lab, 'utf8').replace(/href="([^"#]+\.md(?:#[^"]*)?)"/g,
  (_, href) => `href="${new URL(href, `${sourceUrl}/docs/primers/lab.html`).href}" target="_blank" rel="noreferrer"`));
writeFileSync(resolve(output, '.nojekyll'), '');
const index = resolve(output, 'index.html');
writeFileSync(index, readFileSync(index, 'utf8').replace(/<title>[^<]*<\/title>/, '<title>TEmBed Studio · Precomputed public demo</title>'));
console.log(`Static site ready: ${output}`);
