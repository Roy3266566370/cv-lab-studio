/**
 * 缩略图工具：把 RGBA 像素缓冲区或 ImageData 高倍缩小为轻量 DataURL，
 * 供分镜胶片带、对比视图等组件使用。
 *
 * 复用单个离屏 canvas 做缩放绘制，避免每个节点都新建 DOM 节点；
 * 在无 canvas 能力的测试环境（如 jsdom）下安全降级为空字符串。
 */

let sharedCanvas: HTMLCanvasElement | null = null;

/** 获取复用的离屏画布；环境不支持 canvas 时返回 null */
function getSharedCanvas(): HTMLCanvasElement | null {
  if (sharedCanvas) return sharedCanvas;
  if (typeof document === 'undefined') return null;
  try {
    const canvas = document.createElement('canvas');
    if (typeof canvas.getContext !== 'function') return null;
    sharedCanvas = canvas;
    return canvas;
  } catch {
    return null;
  }
}

/**
 * 将 RGBA 缓冲区绘制为缩略图 DataURL。
 * @param rgba 长度为 w*h*4 的像素缓冲区
 * @param w 源宽（像素）
 * @param h 源高（像素）
 * @param maxW 缩略图最大宽度，等比缩放
 * @param type 输出类型，默认 jpeg 更轻量
 */
export function rgbaToThumbDataUrl(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  maxW = 96,
  type: 'image/jpeg' | 'image/png' = 'image/jpeg',
): string {
  if (!rgba || w <= 0 || h <= 0 || rgba.length < w * h * 4) return '';
  const canvas = getSharedCanvas();
  if (!canvas) return '';
  const scale = Math.min(1, maxW / w);
  const tw = Math.max(1, Math.round(w * scale));
  const th = Math.max(1, Math.round(h * scale));
  canvas.width = tw;
  canvas.height = th;
  let ctx: CanvasRenderingContext2D | null = null;
  try {
    ctx = canvas.getContext('2d');
  } catch {
    // jsdom 等环境未实现 canvas 2d，静默降级
    return '';
  }
  if (!ctx) return '';

  // 先写入源尺寸的临时画布，再缩放绘制到目标尺寸，保证缩放质量
  const source = document.createElement('canvas');
  source.width = w;
  source.height = h;
  let sctx: CanvasRenderingContext2D | null = null;
  try {
    sctx = source.getContext('2d');
  } catch {
    return '';
  }
  if (!sctx) return '';
  const imgData = sctx.createImageData(w, h);
  imgData.data.set(rgba.subarray(0, w * h * 4));
  sctx.putImageData(imgData, 0, 0);
  ctx.imageSmoothingEnabled = true;
  ctx.clearRect(0, 0, tw, th);
  ctx.drawImage(source, 0, 0, w, h, 0, 0, tw, th);

  try {
    return canvas.toDataURL(type, type === 'image/jpeg' ? 0.78 : undefined);
  } catch {
    return '';
  }
}

/**
 * 将 ImageData 转为缩略图 DataURL（复用 rgbaToThumbDataUrl）。
 */
export function imageDataToThumbDataUrl(
  img: ImageData,
  maxW = 96,
  type: 'image/jpeg' | 'image/png' = 'image/jpeg',
): string {
  if (!img || !img.data || !img.width || !img.height) return '';
  return rgbaToThumbDataUrl(img.data, img.width, img.height, maxW, type);
}
