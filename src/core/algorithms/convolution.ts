import { clampByte } from './imageOps';

export interface KernelPreset {
  id: string;
  name: string;
  size: number;
  weights: number[][];
  divisor: number;
  category: 'smooth' | 'edge' | 'sharpen';
  formula: string;
}

export const KERNEL_PRESETS: Record<string, KernelPreset> = {
  mean3: {
    id: 'mean3',
    name: '均值滤波 3×3',
    size: 3,
    weights: [
      [1, 1, 1],
      [1, 1, 1],
      [1, 1, 1],
    ],
    divisor: 9,
    category: 'smooth',
    formula: 'Out(x,y) = (1/9) · Σ I(x+u, y+v)',
  },
  gaussian3: {
    id: 'gaussian3',
    name: '高斯平滑 3×3',
    size: 3,
    weights: [
      [1, 2, 1],
      [2, 4, 2],
      [1, 2, 1],
    ],
    divisor: 16,
    category: 'smooth',
    formula: 'G(u,v) = (1/16) · [1 2 1; 2 4 2; 1 2 1]',
  },
  gaussian5: {
    id: 'gaussian5',
    name: '高斯平滑 5×5',
    size: 5,
    weights: [
      [1, 4, 6, 4, 1],
      [4, 16, 24, 16, 4],
      [6, 24, 36, 24, 6],
      [4, 16, 24, 16, 4],
      [1, 4, 6, 4, 1],
    ],
    divisor: 256,
    category: 'smooth',
    formula: 'G_{5×5}(u,v) = (1/256) · Binomial(4)^T · Binomial(4)',
  },
  roberts: {
    id: 'roberts',
    name: 'Roberts 交叉梯度',
    size: 3,
    weights: [
      [0, 0, 0],
      [0, 1, 0],
      [0, 0, -1],
    ],
    divisor: 1,
    category: 'edge',
    formula: 'G = √( (I(x,y)-I(x+1,y+1))² + (I(x+1,y)-I(x,y+1))² )',
  },
  prewitt: {
    id: 'prewitt',
    name: 'Prewitt 边缘算子',
    size: 3,
    weights: [
      [-1, 0, 1],
      [-1, 0, 1],
      [-1, 0, 1],
    ],
    divisor: 1,
    category: 'edge',
    formula: 'G_x = [-1 0 1; -1 0 1; -1 0 1] * I,  G = √(G_x² + G_y²)',
  },
  sobel: {
    id: 'sobel',
    name: 'Sobel 一阶梯度算子',
    size: 3,
    weights: [
      [-1, 0, 1],
      [-2, 0, 2],
      [-1, 0, 1],
    ],
    divisor: 1,
    category: 'edge',
    formula: 'G_x = [-1 0 1; -2 0 2; -1 0 1] * I,  G = √(G_x² + G_y²)',
  },
  laplacian: {
    id: 'laplacian',
    name: 'Laplacian 二阶算子',
    size: 3,
    weights: [
      [0, -1, 0],
      [-1, 4, -1],
      [0, -1, 0],
    ],
    divisor: 1,
    category: 'edge',
    formula: '∇²I = 4·I(x,y) - [I(x-1,y)+I(x+1,y)+I(x,y-1)+I(x,y+1)]',
  },
  sharpen: {
    id: 'sharpen',
    name: '拉普拉斯锐化核 3×3',
    size: 3,
    weights: [
      [0, -1, 0],
      [-1, 5, -1],
      [0, -1, 0],
    ],
    divisor: 1,
    category: 'sharpen',
    formula: 'I_sharp = I + ∇²I = 5·I(x,y) - Σ_N4 I',
  },
};

export interface ConvolutionInspection {
  cx: number;
  cy: number;
  patch: number[][];
  weights: number[][];
  products: number[][];
  rawSum: number;
  normalizedValue: number;
  clampedOutput: number;
}

export function convolveGrayscale(
  gray: Uint8ClampedArray,
  width: number,
  height: number,
  weights: number[][],
  divisor = 1,
  takeAbs = false,
): Float32Array {
  const kSize = weights.length;
  const half = Math.floor(kSize / 2);
  const out = new Float32Array(width * height);
  const invDiv = divisor !== 0 ? 1 / divisor : 1;

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let acc = 0;
      for (let ky = 0; ky < kSize; ky++) {
        const sy = Math.max(0, Math.min(height - 1, y + ky - half));
        const rowW = weights[ky];
        for (let kx = 0; kx < kSize; kx++) {
          const sx = Math.max(0, Math.min(width - 1, x + kx - half));
          acc += gray[sy * width + sx] * rowW[kx];
        }
      }
      const val = acc * invDiv;
      out[y * width + x] = takeAbs ? Math.abs(val) : val;
    }
  }
  return out;
}

export function computeGradientFields(
  gray: Uint8ClampedArray,
  width: number,
  height: number,
  operator: 'roberts' | 'prewitt' | 'sobel' = 'sobel',
): {
  gx: Float32Array;
  gy: Float32Array;
  magnitude: Float32Array;
} {
  let kx: number[][];
  let ky: number[][];

  if (operator === 'roberts') {
    kx = [
      [0, 0, 0],
      [0, 1, 0],
      [0, 0, -1],
    ];
    ky = [
      [0, 0, 0],
      [0, 0, 1],
      [0, -1, 0],
    ];
  } else if (operator === 'prewitt') {
    kx = [
      [-1, 0, 1],
      [-1, 0, 1],
      [-1, 0, 1],
    ];
    ky = [
      [-1, -1, -1],
      [0, 0, 0],
      [1, 1, 1],
    ];
  } else {
    kx = [
      [-1, 0, 1],
      [-2, 0, 2],
      [-1, 0, 1],
    ];
    ky = [
      [-1, -2, -1],
      [0, 0, 0],
      [1, 2, 1],
    ];
  }

  const gx = convolveGrayscale(gray, width, height, kx, 1, false);
  const gy = convolveGrayscale(gray, width, height, ky, 1, false);
  const n = width * height;
  const magnitude = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    magnitude[i] = Math.hypot(gx[i], gy[i]);
  }
  return { gx, gy, magnitude };
}

export function inspectConvolutionWindow(
  gray: Uint8ClampedArray,
  width: number,
  height: number,
  cx: number,
  cy: number,
  weights: number[][],
  divisor = 1,
  takeAbs = false,
): ConvolutionInspection {
  const kSize = weights.length;
  const half = Math.floor(kSize / 2);
  const patch: number[][] = [];
  const products: number[][] = [];
  let rawSum = 0;

  const safeX = Math.max(0, Math.min(width - 1, Math.round(cx)));
  const safeY = Math.max(0, Math.min(height - 1, Math.round(cy)));

  for (let ky = 0; ky < kSize; ky++) {
    const sy = Math.max(0, Math.min(height - 1, safeY + ky - half));
    const pRow: number[] = [];
    const prodRow: number[] = [];
    for (let kx = 0; kx < kSize; kx++) {
      const sx = Math.max(0, Math.min(width - 1, safeX + kx - half));
      const pxVal = gray[sy * width + sx];
      const wVal = weights[ky][kx];
      const prod = pxVal * wVal;
      pRow.push(pxVal);
      prodRow.push(prod);
      rawSum += prod;
    }
    patch.push(pRow);
    products.push(prodRow);
  }

  const norm = divisor !== 0 ? rawSum / divisor : rawSum;
  const finalVal = takeAbs ? Math.abs(norm) : norm;

  return {
    cx: safeX,
    cy: safeY,
    patch,
    weights,
    products,
    rawSum,
    normalizedValue: Number(finalVal.toFixed(2)),
    clampedOutput: clampByte(finalVal),
  };
}

export function scalarFieldToRgba(
  field: Float32Array | Uint8ClampedArray,
  width: number,
  height: number,
  options: { signed?: boolean; threshold?: number; gain?: number } = {},
): Uint8ClampedArray {
  const { signed = false, threshold = 0, gain = 1 } = options;
  const n = width * height;
  const out = new Uint8ClampedArray(n * 4);

  for (let i = 0; i < n; i++) {
    const v = field[i] * gain;
    const o = i * 4;
    if (signed) {
      // 正梯度青色，负梯度玫红，零值深暗底
      if (v >= 0) {
        const mag = clampByte(v);
        out[o] = Math.round(mag * 0.15);
        out[o + 1] = Math.round(mag * 0.85);
        out[o + 2] = mag;
      } else {
        const mag = clampByte(-v);
        out[o] = mag;
        out[o + 1] = Math.round(mag * 0.25);
        out[o + 2] = Math.round(mag * 0.55);
      }
    } else {
      const mag = Math.abs(v) >= threshold ? clampByte(Math.abs(v)) : 0;
      out[o] = mag;
      out[o + 1] = mag;
      out[o + 2] = mag;
    }
    out[o + 3] = 255;
  }
  return out;
}
