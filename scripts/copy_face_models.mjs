#!/usr/bin/env node
/**
 * 离线拷贝 @vladmandic/face-api 预训练模型权重到 public/models/face-api/
 * 严格按各 *-weights_manifest.json 声明的 paths 精确拷贝全部关联 .bin 文件，
 * 保证平台完全离线运行、零外网请求。
 */
import { copyFileSync, existsSync, mkdirSync, readFileSync, statSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const root = resolve(here, '..');
const srcDir = join(root, 'node_modules', '@vladmandic', 'face-api', 'model');
const dstDir = join(root, 'public', 'models', 'face-api');

/** 实战系统所需的 4 组模型（检测×2 + 68点对齐 + 128D识别） */
const REQUIRED_MODELS = [
  'ssd_mobilenetv1_model',
  'tiny_face_detector_model',
  'face_landmark_68_tiny_model',
  'face_recognition_model',
];

if (!existsSync(srcDir)) {
  console.error(`[copy_face_models] 未找到模型源目录: ${srcDir}\n请先运行 npm install @vladmandic/face-api`);
  process.exit(1);
}

mkdirSync(dstDir, { recursive: true });

const copied = [];
let totalBytes = 0;
let missing = 0;

for (const model of REQUIRED_MODELS) {
  const manifestName = `${model}-weights_manifest.json`;
  const manifestSrc = join(srcDir, manifestName);
  if (!existsSync(manifestSrc)) {
    console.error(`[copy_face_models] 缺失 manifest: ${manifestName}`);
    missing++;
    continue;
  }

  const files = [manifestName];
  try {
    const manifest = JSON.parse(readFileSync(manifestSrc, 'utf-8'));
    const paths = Array.isArray(manifest?.[0]?.paths) ? manifest[0].paths : manifest.paths ?? [];
    for (const p of paths) files.push(p);
  } catch (err) {
    console.error(`[copy_face_models] manifest 解析失败 ${manifestName}: ${err.message}`);
    missing++;
    continue;
  }

  for (const file of files) {
    const src = join(srcDir, file);
    const dst = join(dstDir, file);
    if (!existsSync(src)) {
      console.error(`[copy_face_models] 缺失权重分片: ${file}`);
      missing++;
      continue;
    }
    copyFileSync(src, dst);
    const size = statSync(dst).size;
    totalBytes += size;
    copied.push({ file, size });
  }
}

console.log(`[copy_face_models] 已拷贝 ${copied.length} 个文件 -> public/models/face-api/`);
for (const { file, size } of copied) {
  console.log(`  ${file.padEnd(52)} ${(size / 1024).toFixed(1).padStart(9)} KB`);
}
console.log(`[copy_face_models] 总大小: ${(totalBytes / (1024 * 1024)).toFixed(2)} MB`);

if (missing > 0) {
  console.error(`[copy_face_models] 有 ${missing} 个文件缺失，请检查！`);
  process.exit(1);
}
console.log('[copy_face_models] 全部 4 组模型离线就绪 ✓');
