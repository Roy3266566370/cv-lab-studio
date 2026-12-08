const jsonCache = new Map<string, Promise<unknown>>();
const imageCache = new Map<string, Promise<HTMLImageElement>>();

export function resolveAssetUrl(relativePath: string): string {
  const clean = relativePath.replace(/^\/+/, '').replace(/^\.\//, '');
  return `./${clean}`;
}

export async function loadJsonAsset<T>(relativePath: string, fallback?: T): Promise<T> {
  const url = resolveAssetUrl(relativePath);
  if (!jsonCache.has(url)) {
    const p = fetch(url)
      .then(async (res) => {
        if (!res.ok) {
          throw new Error(`加载资产失败 (${res.status}): ${url}`);
        }
        return (await res.json()) as T;
      })
      .catch((err) => {
        jsonCache.delete(url);
        if (fallback !== undefined) {
          return fallback;
        }
        throw err;
      });
    jsonCache.set(url, p);
  }
  return jsonCache.get(url) as Promise<T>;
}

export function loadImageElement(src: string): Promise<HTMLImageElement> {
  const url = src.startsWith('data:') || src.startsWith('blob:') || src.startsWith('http')
    ? src
    : resolveAssetUrl(src);

  if (imageCache.has(url)) {
    return imageCache.get(url)!;
  }

  const p = new Promise<HTMLImageElement>((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = () => {
      imageCache.delete(url);
      reject(new Error(`图像加载失败: ${url}`));
    };
    img.src = url;
  });

  if (!url.startsWith('blob:')) {
    imageCache.set(url, p);
  }
  return p;
}

/**
 * 生成内置几何光学合成测试图（当离线样图尚未加载或用于精确几何验证时兜底）
 */
export function createSyntheticCalibrationImageData(width = 360, height = 240): ImageData {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    return new ImageData(width, height);
  }

  const grad = ctx.createLinearGradient(0, 0, width, height);
  grad.addColorStop(0, '#1E293B');
  grad.addColorStop(1, '#334155');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, width, height);

  ctx.strokeStyle = 'rgba(148, 163, 184, 0.25)';
  ctx.lineWidth = 1;
  const horizon = Math.round(height * 0.62);
  for (let x = 0; x < width; x += 24) {
    ctx.beginPath();
    ctx.moveTo(x, horizon);
    ctx.lineTo(width / 2 + (x - width / 2) * 2.2, height);
    ctx.stroke();
  }

  // 建筑立面与窗口网格
  ctx.fillStyle = '#38BDF8';
  ctx.fillRect(36, 48, 72, horizon - 44);
  ctx.fillStyle = '#E0F2FE';
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 2; c++) {
      ctx.fillRect(48 + c * 26, 60 + r * 24, 16, 13);
    }
  }

  // 光学同心圆靶
  const cx = Math.round(width * 0.52);
  const cy = Math.round(height * 0.38);
  ctx.beginPath();
  ctx.arc(cx, cy, 38, 0, Math.PI * 2);
  ctx.fillStyle = '#F8FAFC';
  ctx.fill();
  ctx.beginPath();
  ctx.arc(cx, cy, 24, 0, Math.PI * 2);
  ctx.fillStyle = '#4F46E5';
  ctx.fill();
  ctx.beginPath();
  ctx.arc(cx, cy, 11, 0, Math.PI * 2);
  ctx.fillStyle = '#F59E0B';
  ctx.fill();

  // 右侧车辆目标块
  ctx.fillStyle = '#F43F5E';
  ctx.fillRect(width - 122, horizon - 38, 80, 44);
  ctx.fillStyle = '#FDA4AF';
  ctx.fillRect(width - 108, horizon - 58, 48, 22);
  ctx.fillStyle = '#0F172A';
  ctx.beginPath();
  ctx.arc(width - 102, horizon + 6, 11, 0, Math.PI * 2);
  ctx.arc(width - 62, horizon + 6, 11, 0, Math.PI * 2);
  ctx.fill();

  // 底部棋盘标定格
  const sq = 16;
  for (let i = 0; i < 6; i++) {
    ctx.fillStyle = i % 2 === 0 ? '#F8FAFC' : '#0F172A';
    ctx.fillRect(128 + i * sq, height - 52, sq, sq);
    ctx.fillStyle = i % 2 === 1 ? '#F8FAFC' : '#0F172A';
    ctx.fillRect(128 + i * sq, height - 52 + sq, sq, sq);
  }

  return ctx.getImageData(0, 0, width, height);
}

export async function loadImageAsImageData(
  src: string,
  maxSide = 420,
): Promise<ImageData> {
  try {
    const img = await loadImageElement(src);
    const scale = Math.min(1, maxSide / Math.max(img.naturalWidth || 360, img.naturalHeight || 240));
    const w = Math.max(16, Math.round((img.naturalWidth || 360) * scale));
    const h = Math.max(16, Math.round((img.naturalHeight || 240) * scale));
    const canvas = document.createElement('canvas');
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d');
    if (!ctx) return createSyntheticCalibrationImageData(w, h);
    ctx.drawImage(img, 0, 0, w, h);
    return ctx.getImageData(0, 0, w, h);
  } catch {
    return createSyntheticCalibrationImageData(360, 240);
  }
}
