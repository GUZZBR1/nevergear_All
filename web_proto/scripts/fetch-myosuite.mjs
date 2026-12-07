// Download MyoSuite anatomical GLB assets from Hugging Face (myohub/myosuite-assets, CC BY 4.0)
// into browser/models/myosuite/. Sizes and SHA-256 hashes are verified against the HF LFS metadata.
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const out = path.join(root, 'browser/models/myosuite');
const base = 'https://huggingface.co/datasets/myohub/myosuite-assets/resolve/main/';

const assets = [
  {
    name: 'fullbody_muscles_skin.glb',
    remote: 'composite/fullbody_muscles_skin.glb',
    size: 27930740,
    sha256: '27d77489d748cbdc8c6eb5ad9ae28ee7cf705d2473777f1430dadc31b85ee303',
  },
  {
    name: 'fullbody_atlas_light.glb',
    remote: 'muscles/fullbody_atlas_light.glb',
    size: 10424448,
    sha256: '1d74b59bf052f568b558eb05a4508b06e9482f342e1fe01fae543471c53ca9a4',
  },
];

mkdirSync(out, { recursive: true });

for (const asset of assets) {
  const target = path.join(out, asset.name);
  if (existsSync(target) && statSync(target).size === asset.size) {
    console.log(`${asset.name}: ok`);
    continue;
  }
  console.log(`${asset.name}: downloading...`);
  const res = await fetch(base + asset.remote, { redirect: 'follow' });
  if (!res.ok) throw new Error(`${asset.name}: HTTP ${res.status}`);
  const buf = Buffer.from(await res.arrayBuffer());
  if (buf.length !== asset.size) {
    throw new Error(`${asset.name}: size ${buf.length}, expected ${asset.size}`);
  }
  const hash = createHash('sha256').update(buf).digest('hex');
  if (hash !== asset.sha256) {
    throw new Error(`${asset.name}: sha256 ${hash}, expected ${asset.sha256}`);
  }
  writeFileSync(target, buf);
  console.log(`${asset.name}: downloaded (${(buf.length / 1e6).toFixed(1)} MB)`);
}
