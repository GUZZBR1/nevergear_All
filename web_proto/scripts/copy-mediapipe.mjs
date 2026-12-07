// Copy the MediaPipe Tasks Vision bundle and its WASM next to the app, so it loads from ./mediapipe/ (benchmark only).
import { cpSync, mkdirSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const src = path.join(root, 'node_modules/@mediapipe/tasks-vision');
const dst = path.join(root, 'browser/mediapipe');
mkdirSync(dst, { recursive: true });
cpSync(path.join(src, 'vision_bundle.mjs'), path.join(dst, 'vision_bundle.mjs'));
cpSync(path.join(src, 'wasm'), path.join(dst, 'wasm'), { recursive: true });
console.log('copied MediaPipe tasks-vision to browser/mediapipe/');
