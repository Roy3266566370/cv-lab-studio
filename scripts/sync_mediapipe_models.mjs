#!/usr/bin/env node
/**
 * 离线同步 @mediapipe/tasks-vision 的 WASM 运行时与两个轻量离线模型到 public/models/mediapipe/
 * 保证 M06 实时实战实验室（VideoLiveSystemLab）在浏览器中完全离线真推理、零外网 CDN 请求。
 *
 * 用法：
 *   node scripts/sync_mediapipe_models.mjs           # 幂等：已存在且体积达标则跳过下载
 *   node scripts/sync_mediapipe_models.mjs --force   # 强制重新下载模型文件
 */
import { copyFileSync, existsSync, mkdirSync, readdirSync, statSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawnSync } from 'node:child_process';

const here = dirname(fileURLToPath(import.meta.url));
const root = resolve(here, '..');
const wasmSrcDir = join(root, 'node_modules', '@mediapipe', 'tasks-vision', 'wasm');
const dstDir = join(root, 'public', 'models', 'mediapipe');
const wasmDstDir = join(dstDir, 'wasm');

/** 是否强制重新下载（--force） */
const FORCE = process.argv.includes('--force');

/** 需要下载的离线模型清单（最小校验字节数用于幂等判断与完整性校验） */
const MODELS = [
  {
    file: 'pose_landmarker_lite.task',
    minBytes: 2 * 1024 * 1024,
    url: 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task',
  },
  {
    file: 'efficientdet_lite0.tflite',
    minBytes: 2 * 1024 * 1024,
    url: 'https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/int8/latest/efficientdet_lite0.tflite',
  },
];

/** 读取环境变量中的代理地址（可能为空） */
function readProxy() {
  return (
    process.env.HTTPS_PROXY ||
    process.env.https_proxy ||
    process.env.HTTP_PROXY ||
    process.env.http_proxy ||
    ''
  ).trim();
}

/** 是否在 Windows 平台（用于回退调用系统 curl.exe） */
const IS_WINDOWS = process.platform === 'win32';

/**
 * 回退下载：调用系统 curl.exe -L
 * 若检测到代理环境变量，则同时尝试「走代理」与「直连（--noproxy）」两种方式，
 * 避免因代理失效导致整个离线同步流程中断。
 */
function downloadViaCurl(url, dst) {
  const proxy = readProxy();
  const attempts = [];
  if (proxy) {
    attempts.push({ label: 'curl(走代理)', args: ['-L', '--fail', '--silent', '--show-error', '--max-time', '300', url, '-o', dst] });
    attempts.push({ label: 'curl(直连)', args: ['--noproxy', '*', '-L', '--fail', '--silent', '--show-error', '--max-time', '300', url, '-o', dst] });
  } else {
    attempts.push({ label: 'curl(直连)', args: ['--noproxy', '*', '-L', '--fail', '--silent', '--show-error', '--max-time', '300', url, '-o', dst] });
  }

  const errors = [];
  for (const attempt of attempts) {
    const res = spawnSync(IS_WINDOWS ? 'curl.exe' : 'curl', attempt.args, {
      encoding: 'utf-8',
      shell: false,
    });
    if (res.error) {
      errors.push(`${attempt.label}: ${res.error.message}`);
      continue;
    }
    if (res.status === 0 && existsSync(dst) && statSync(dst).size > 0) {
      return { ok: true, via: attempt.label };
    }
    errors.push(`${attempt.label}: exit=${res.status} ${(res.stderr || '').trim()}`);
  }
  return { ok: false, errors };
}

/**
 * 下载单个模型文件
 * 优先使用 Node 原生 fetch（不读取代理环境变量，天然直连）；
 * 失败时回退到系统 curl.exe（自动兼容代理与直连）。
 */
async function downloadModel({ file, url, minBytes }, dst) {
  const size = existsSync(dst) ? statSync(dst).size : 0;
  if (!FORCE && size >= minBytes) {
    console.log(`  [跳过] ${file} 已存在且体积达标 (${(size / 1024).toFixed(1)} KB)`);
    return { ok: true, skipped: true };
  }

  console.log(`  [下载] ${file} <- ${url}`);

  // 方式一：Node 原生 fetch（undici 默认不读取 HTTP_PROXY，直接出网）
  try {
    const resp = await fetch(url, { redirect: 'follow' });
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status} ${resp.statusText}`);
    }
    const buf = Buffer.from(await resp.arrayBuffer());
    if (buf.byteLength < minBytes) {
      throw new Error(`下载内容仅 ${buf.byteLength} 字节，小于最小校验 ${minBytes} 字节`);
    }
    writeFileSync(dst, buf);
    console.log(`  [完成] ${file}（fetch） ${(buf.byteLength / 1024).toFixed(1)} KB`);
    return { ok: true, via: 'fetch' };
  } catch (fetchErr) {
    console.log(`  [提示] fetch 下载失败（${fetchErr.message}），回退到系统 curl.exe`);
  }

  // 方式二：系统 curl.exe 回退
  const curl = downloadViaCurl(url, dst);
  if (curl.ok) {
    const finalSize = statSync(dst).size;
    if (finalSize < minBytes) {
      console.error(`  [错误] ${file} 经 curl 下载后体积仅 ${finalSize} 字节，小于最小校验 ${minBytes} 字节`);
      return { ok: false };
    }
    console.log(`  [完成] ${file}（${curl.via}） ${(finalSize / 1024).toFixed(1)} KB`);
    return { ok: true, via: curl.via };
  }

  console.error(`  [错误] ${file} 下载失败：`);
  for (const e of curl.errors ?? []) console.error(`          ${e}`);
  console.error(`  请手动下载并保存到：${dst}`);
  console.error(`  下载地址：${url}`);
  return { ok: false };
}

/** 打印手动下载提示（统一文案） */
function printManualHint() {
  console.error('\n[sync_mediapipe_models] 若网络受限，可手动下载以下文件并放入 public/models/mediapipe/：');
  for (const m of MODELS) {
    console.error(`  ${m.file}\n    ${m.url}`);
  }
}

async function main() {
  // ===== 第 1 步：拷贝本地 WASM 运行时 =====
  if (!existsSync(wasmSrcDir)) {
    console.error(
      `[sync_mediapipe_models] 未找到 WASM 源目录: ${wasmSrcDir}\n请先运行 npm install @mediapipe/tasks-vision`,
    );
    process.exit(1);
  }

  mkdirSync(wasmDstDir, { recursive: true });
  mkdirSync(dstDir, { recursive: true });

  const wasmFiles = readdirSync(wasmSrcDir).filter((f) => f.endsWith('.js') || f.endsWith('.wasm'));
  const copied = [];
  for (const name of wasmFiles) {
    const src = join(wasmSrcDir, name);
    const dst = join(wasmDstDir, name);
    copyFileSync(src, dst);
    copied.push({ file: `wasm/${name}`, size: statSync(dst).size });
  }
  console.log(`[sync_mediapipe_models] 已拷贝 ${copied.length} 个 WASM 运行时文件 -> public/models/mediapipe/wasm/`);

  // ===== 第 2 步：下载并校验 2 个离线模型 =====
  const results = [];
  let failed = 0;
  for (const model of MODELS) {
    const dst = join(dstDir, model.file);
    const res = await downloadModel(model, dst);
    if (res.ok && existsSync(dst)) {
      results.push({ file: model.file, size: statSync(dst).size });
    } else {
      failed++;
    }
  }

  // ===== 第 3 步：打印体积清单 =====
  const all = [...copied, ...results];
  let totalBytes = 0;
  for (const { file, size } of all) {
    totalBytes += size;
  }
  console.log('\n[sync_mediapipe_models] 离线模型清单：');
  for (const { file, size } of all) {
    console.log(`  ${file.padEnd(46)} ${(size / 1024).toFixed(1).padStart(10)} KB`);
  }
  console.log(`  总大小: ${(totalBytes / (1024 * 1024)).toFixed(2)} MB`);

  if (failed > 0) {
    console.error(`\n[sync_mediapipe_models] 有 ${failed} 个模型文件未就绪，请检查网络后重试。`);
    printManualHint();
    process.exit(1);
  }

  console.log('[sync_mediapipe_models] WASM 运行时与 2 个离线模型全部就绪 ✓');
}

main().catch((err) => {
  console.error(`[sync_mediapipe_models] 未预期错误: ${err?.stack || err}`);
  printManualHint();
  process.exit(1);
});
