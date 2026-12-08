export type ChannelMode = 'rgb' | 'r' | 'g' | 'b' | 'gray' | 'gamma';

export type Matrix2x3 = [
  [number, number, number],
  [number, number, number],
];

export interface AffineParams {
  tx: number;
  ty: number;
  angleDeg: number;
  scale: number;
  shearX: number;
  shearY?: number;
  cx?: number;
  cy?: number;
}

export function clampByte(v: number): number {
  return v < 0 ? 0 : v > 255 ? 255 : Math.round(v);
}

export function rgbaToGrayscale(rgba: Uint8ClampedArray, width: number, height: number): Uint8ClampedArray {
  const n = width * height;
  const out = new Uint8ClampedArray(n);
  for (let i = 0; i < n; i++) {
    const o = i * 4;
    out[i] = clampByte(0.299 * rgba[o] + 0.587 * rgba[o + 1] + 0.114 * rgba[o + 2]);
  }
  return out;
}

export function applyChannelAndGamma(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  mode: ChannelMode,
  gamma = 1.0,
): Uint8ClampedArray {
  const n = width * height;
  const out = new Uint8ClampedArray(n * 4);
  const gSafe = Math.max(0.1, gamma);
  const lut = new Uint8ClampedArray(256);
  for (let v = 0; v < 256; v++) {
    lut[v] = clampByte(Math.pow(v / 255, gSafe) * 255);
  }

  for (let i = 0; i < n; i++) {
    const o = i * 4;
    const r = rgba[o];
    const g = rgba[o + 1];
    const b = rgba[o + 2];
    const a = rgba[o + 3];

    if (mode === 'rgb') {
      out[o] = lut[r];
      out[o + 1] = lut[g];
      out[o + 2] = lut[b];
    } else if (mode === 'r') {
      out[o] = lut[r];
      out[o + 1] = 0;
      out[o + 2] = 0;
    } else if (mode === 'g') {
      out[o] = 0;
      out[o + 1] = lut[g];
      out[o + 2] = 0;
    } else if (mode === 'b') {
      out[o] = 0;
      out[o + 1] = 0;
      out[o + 2] = lut[b];
    } else {
      const gray = clampByte(0.299 * r + 0.587 * g + 0.114 * b);
      const gv = mode === 'gamma' ? lut[gray] : lut[gray];
      out[o] = gv;
      out[o + 1] = gv;
      out[o + 2] = gv;
    }
    out[o + 3] = a;
  }
  return out;
}

/**
 * 围绕中心点 (cx, cy) 构建 2x3 仿射矩阵 M: [x', y']^T = M * [x, y, 1]^T
 */
export function buildAffineMatrix2x3(params: AffineParams): Matrix2x3 {
  const {
    tx,
    ty,
    angleDeg,
    scale,
    shearX,
    shearY = 0,
    cx = 0,
    cy = 0,
  } = params;
  const rad = (angleDeg * Math.PI) / 180;
  const cosA = Math.cos(rad) * scale;
  const sinA = Math.sin(rad) * scale;

  // R_scale * Shear: [[cosA, -sinA],[sinA, cosA]] * [[1, shearX],[shearY, 1]]
  const m00 = cosA - sinA * shearY;
  const m01 = cosA * shearX - sinA;
  const m10 = sinA + cosA * shearY;
  const m11 = sinA * shearX + cosA;

  const m02 = cx - m00 * cx - m01 * cy + tx;
  const m12 = cy - m10 * cx - m11 * cy + ty;

  return [
    [m00, m01, m02],
    [m10, m11, m12],
  ];
}

export function invertAffine2x3(m: Matrix2x3): Matrix2x3 | null {
  const [[a, b, tx], [c, d, ty]] = m;
  const det = a * d - b * c;
  if (Math.abs(det) < 1e-8) return null;
  const invDet = 1 / det;
  const ia = d * invDet;
  const ib = -b * invDet;
  const ic = -c * invDet;
  const id = a * invDet;
  const itx = -(ia * tx + ib * ty);
  const ity = -(ic * tx + id * ty);
  return [
    [ia, ib, itx],
    [ic, id, ity],
  ];
}

/**
 * 逆向双线性插值仿射变换，避免前向映射空洞
 */
export function warpAffineRgba(
  srcRgba: Uint8ClampedArray,
  width: number,
  height: number,
  matrix: Matrix2x3,
  bgColor: [number, number, number, number] = [17, 22, 43, 255],
): Uint8ClampedArray {
  const out = new Uint8ClampedArray(width * height * 4);
  const inv = invertAffine2x3(matrix);
  if (!inv) return out;

  const [[ia, ib, itx], [ic, id, ity]] = inv;

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const sx = ia * x + ib * y + itx;
      const sy = ic * x + id * y + ity;
      const dstIdx = (y * width + x) * 4;

      if (sx < 0 || sy < 0 || sx >= width - 1 || sy >= height - 1) {
        out[dstIdx] = bgColor[0];
        out[dstIdx + 1] = bgColor[1];
        out[dstIdx + 2] = bgColor[2];
        out[dstIdx + 3] = bgColor[3];
        continue;
      }

      const x0 = Math.floor(sx);
      const y0 = Math.floor(sy);
      const dx = sx - x0;
      const dy = sy - y0;
      const w00 = (1 - dx) * (1 - dy);
      const w10 = dx * (1 - dy);
      const w01 = (1 - dx) * dy;
      const w11 = dx * dy;

      const i00 = (y0 * width + x0) * 4;
      const i10 = i00 + 4;
      const i01 = ((y0 + 1) * width + x0) * 4;
      const i11 = i01 + 4;

      for (let c = 0; c < 3; c++) {
        out[dstIdx + c] = clampByte(
          srcRgba[i00 + c] * w00 +
            srcRgba[i10 + c] * w10 +
            srcRgba[i01 + c] * w01 +
            srcRgba[i11 + c] * w11,
        );
      }
      out[dstIdx + 3] = 255;
    }
  }
  return out;
}

export interface AffineNeighborSample {
  x: number;
  y: number;
  /** 邻域整型坐标处的原图像素值（越界记 0） */
  value: number;
  /** 该角点的双线性合成权重 (wx·wy) */
  weight: number;
}

export interface AffineBackwardTrace {
  dstX: number;
  dstY: number;
  /** 逆变换回原图的浮点坐标 */
  srcX: number;
  srcY: number;
  /** 逆映射落点是否越出原图范围 */
  outOfBounds: boolean;
  /** 2×2 邻域四角，顺序 (x0,y0)→(x1,y0)→(x0,y1)→(x1,y1) */
  neighbors: [AffineNeighborSample, AffineNeighborSample, AffineNeighborSample, AffineNeighborSample];
  /** 双线性可分离权重：wx0=1-dx, wx1=dx, wy0=1-dy, wy1=dy */
  weights: { wx0: number; wx1: number; wy0: number; wy1: number };
  /** 双线性加权求和结果（越界时为 0） */
  interpolated: number;
}

/**
 * 逆向追踪：给定输出像素 (dstX, dstY)，经 M⁻¹ 映射回原图浮点坐标，
 * 拆解 2×2 邻域整型坐标、像素值、双线性权重与加权结果，供白盒演算与 UI 高亮复用。
 */
export function traceAffineBackwardPixel(
  dstX: number,
  dstY: number,
  matrix: Matrix2x3,
  srcGray: ArrayLike<number>,
  width: number,
  height: number,
): AffineBackwardTrace | null {
  const inv = invertAffine2x3(matrix);
  if (!inv) return null;
  const [[ia, ib, itx], [ic, id, ity]] = inv;
  const srcX = ia * dstX + ib * dstY + itx;
  const srcY = ic * dstX + id * dstY + ity;

  const x0 = Math.floor(srcX);
  const y0 = Math.floor(srcY);
  const dx = srcX - x0;
  const dy = srcY - y0;
  const wx0 = 1 - dx;
  const wx1 = dx;
  const wy0 = 1 - dy;
  const wy1 = dy;

  const outOfBounds = srcX < 0 || srcY < 0 || srcX > width - 1 || srcY > height - 1;

  const sampleAt = (x: number, y: number, weight: number): AffineNeighborSample => {
    const inRange = x >= 0 && y >= 0 && x < width && y < height;
    return { x, y, value: inRange ? srcGray[y * width + x] : 0, weight };
  };

  const neighbors: AffineBackwardTrace['neighbors'] = [
    sampleAt(x0, y0, wx0 * wy0),
    sampleAt(x0 + 1, y0, wx1 * wy0),
    sampleAt(x0, y0 + 1, wx0 * wy1),
    sampleAt(x0 + 1, y0 + 1, wx1 * wy1),
  ];

  const interpolated = neighbors.reduce((sum, n) => sum + n.value * n.weight, 0);

  return {
    dstX,
    dstY,
    srcX,
    srcY,
    outOfBounds,
    neighbors,
    weights: { wx0, wx1, wy0, wy1 },
    interpolated,
  };
}

/**
 * 双图 Alpha 加权线性融合: Out = alpha * A + (1 - alpha) * B
 * 自动对图 B 进行最近邻/双线性重采样对齐至图 A 尺寸
 */
export function blendImagesRgba(
  rgbaA: Uint8ClampedArray,
  wA: number,
  hA: number,
  rgbaB: Uint8ClampedArray,
  wB: number,
  hB: number,
  alpha: number,
): Uint8ClampedArray {
  const out = new Uint8ClampedArray(wA * hA * 4);
  const a = Math.max(0, Math.min(1, alpha));
  const bWeight = 1 - a;

  for (let y = 0; y < hA; y++) {
    const by = Math.min(hB - 1, Math.floor((y / Math.max(1, hA)) * hB));
    for (let x = 0; x < wA; x++) {
      const bx = Math.min(wB - 1, Math.floor((x / Math.max(1, wA)) * wB));
      const idxA = (y * wA + x) * 4;
      const idxB = (by * wB + bx) * 4;
      out[idxA] = clampByte(rgbaA[idxA] * a + rgbaB[idxB] * bWeight);
      out[idxA + 1] = clampByte(rgbaA[idxA + 1] * a + rgbaB[idxB + 1] * bWeight);
      out[idxA + 2] = clampByte(rgbaA[idxA + 2] * a + rgbaB[idxB + 2] * bWeight);
      out[idxA + 3] = 255;
    }
  }
  return out;
}
