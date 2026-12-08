export interface LeNetWeightsJson {
  architecture: string;
  inputShape: [number, number, number];
  normalization: string;
  layers: {
    conv1: {
      shape: [number, number, number, number]; // [5, 5, 1, 6]
      padding: 'same';
      activation: 'tanh';
      kernel: number[][][][];
      bias: number[];
    };
    conv2: {
      shape: [number, number, number, number]; // [5, 5, 6, 16]
      padding: 'valid';
      activation: 'tanh';
      kernel: number[][][][];
      bias: number[];
    };
    fc1: {
      shape: [number, number]; // [400, 120]
      activation: 'tanh';
      kernel: number[][];
      bias: number[];
    };
    fc2: {
      shape: [number, number]; // [120, 84]
      activation: 'tanh';
      kernel: number[][];
      bias: number[];
    };
    fc3: {
      shape: [number, number]; // [84, 10]
      activation: 'softmax';
      kernel: number[][];
      bias: number[];
    };
  };
}

export interface LeNetForwardResult {
  input28x28: number[][]; // [28][28] 归一化 [0, 1]
  conv1: number[][][]; // [6][28][28]
  pool1: number[][][]; // [6][14][14]
  conv2: number[][][]; // [16][10][10]
  pool2: number[][][]; // [16][5][5]
  fc1: number[]; // [120]
  fc2: number[]; // [84]
  logits: number[]; // [10]
  probs: number[]; // [10]
  predictedDigit: number;
  confidence: number;
  elapsedMs: number;
}

/**
 * 将用户手写笔迹按 MNIST 规范提取最小外接框、等比缩放至 20×20 并按质心居中放置于 28×28 画布
 */
export function normalizeHandwrittenTo28x28(rawGrid: number[][]): number[][] {
  const H = rawGrid.length;
  const W = rawGrid[0]?.length ?? 28;

  let minR = H;
  let maxR = -1;
  let minC = W;
  let maxC = -1;
  let maxVal = 0;

  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) {
      const v = rawGrid[r][c];
      if (v > maxVal) maxVal = v;
    }
  }

  const scale = maxVal > 1.5 ? 1 / 255 : 1;
  const normSrc: number[][] = Array.from({ length: H }, (_, r) =>
    Array.from({ length: W }, (__, c) => Math.max(0, Math.min(1, rawGrid[r][c] * scale))),
  );

  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) {
      if (normSrc[r][c] > 0.08) {
        if (r < minR) minR = r;
        if (r > maxR) maxR = r;
        if (c < minC) minC = c;
        if (c > maxC) maxC = c;
      }
    }
  }

  if (maxR < minR || maxC < minC) {
    return Array.from({ length: 28 }, () => Array(28).fill(0));
  }

  const boxH = maxR - minR + 1;
  const boxW = maxC - minC + 1;
  const fitScale = 20 / Math.max(boxH, boxW);
  const newH = Math.max(1, Math.round(boxH * fitScale));
  const newW = Math.max(1, Math.round(boxW * fitScale));

  const temp28: number[][] = Array.from({ length: 28 }, () => Array(28).fill(0));
  const topOff = Math.floor((28 - newH) / 2);
  const leftOff = Math.floor((28 - newW) / 2);

  let massSum = 0;
  let massR = 0;
  let massC = 0;

  for (let r = 0; r < newH; r++) {
    const sy = minR + ((r + 0.5) / newH) * boxH - 0.5;
    const y0 = Math.max(minR, Math.min(maxR, Math.floor(sy)));
    const y1 = Math.max(minR, Math.min(maxR, y0 + 1));
    const wy = sy - Math.floor(sy);

    for (let c = 0; c < newW; c++) {
      const sx = minC + ((c + 0.5) / newW) * boxW - 0.5;
      const x0 = Math.max(minC, Math.min(maxC, Math.floor(sx)));
      const x1 = Math.max(minC, Math.min(maxC, x0 + 1));
      const wx = sx - Math.floor(sx);

      const val =
        normSrc[y0][x0] * (1 - wx) * (1 - wy) +
        normSrc[y0][x1] * wx * (1 - wy) +
        normSrc[y1][x0] * (1 - wx) * wy +
        normSrc[y1][x1] * wx * wy;

      const dr = topOff + r;
      const dc = leftOff + c;
      if (dr >= 0 && dr < 28 && dc >= 0 && dc < 28) {
        temp28[dr][dc] = val;
        massSum += val;
        massR += dr * val;
        massC += dc * val;
      }
    }
  }

  if (massSum <= 1e-5) return temp28;

  // 质心微调对齐至 (13.5, 13.5)
  const shiftR = Math.max(-4, Math.min(4, Math.round(13.5 - massR / massSum)));
  const shiftC = Math.max(-4, Math.min(4, Math.round(13.5 - massC / massSum)));
  const out28: number[][] = Array.from({ length: 28 }, () => Array(28).fill(0));
  for (let r = 0; r < 28; r++) {
    for (let c = 0; c < 28; c++) {
      const sr = r - shiftR;
      const sc = c - shiftC;
      if (sr >= 0 && sr < 28 && sc >= 0 && sc < 28) {
        out28[r][c] = temp28[sr][sc];
      }
    }
  }
  return out28;
}

export type LeNetFeatureLayer = 'c1' | 's2' | 'c3' | 's4';

export interface ReceptiveFieldRect {
  layer: LeNetFeatureLayer;
  row: number;
  col: number;
  /** 原始（未裁断）感受野矩形，可能越出 [0,27] */
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  /** 裁断到 28×28 输入边界内，供画布叠加绘制 */
  clampedX1: number;
  clampedY1: number;
  clampedX2: number;
  clampedY2: number;
  /** 感受野边长（x2-x1+1），沿单轴恒定 */
  size: number;
}

function clampInput(v: number): number {
  return Math.max(0, Math.min(27, v));
}

/**
 * 精确反算 LeNet-5（本实现架构：Conv1 5×5 same→28², Pool1 2×2→14²,
 * Conv2 5×5 valid→10², Pool2 2×2→5²）某特征图 (row,col) 单元对应到
 * 输入 28×28 上的感受野矩形。逐轴感受野：
 *   c1: [p-2, p+2]        (5)
 *   s2: [2q-2, 2q+3]      (6)
 *   c3: [2r-2, 2r+11]     (14)
 *   s4: [4s-2, 4s+13]     (16)
 */
export function mapFeatureCellToInputReceptiveField(
  layer: LeNetFeatureLayer,
  row: number,
  col: number,
): ReceptiveFieldRect {
  let x1: number;
  let x2: number;
  let y1: number;
  let y2: number;

  switch (layer) {
    case 'c1':
      x1 = col - 2;
      x2 = col + 2;
      y1 = row - 2;
      y2 = row + 2;
      break;
    case 's2':
      x1 = 2 * col - 2;
      x2 = 2 * col + 3;
      y1 = 2 * row - 2;
      y2 = 2 * row + 3;
      break;
    case 'c3':
      x1 = 2 * col - 2;
      x2 = 2 * col + 11;
      y1 = 2 * row - 2;
      y2 = 2 * row + 11;
      break;
    case 's4':
    default:
      x1 = 4 * col - 2;
      x2 = 4 * col + 13;
      y1 = 4 * row - 2;
      y2 = 4 * row + 13;
      break;
  }

  return {
    layer,
    row,
    col,
    x1,
    y1,
    x2,
    y2,
    clampedX1: clampInput(x1),
    clampedY1: clampInput(y1),
    clampedX2: clampInput(x2),
    clampedY2: clampInput(y2),
    size: x2 - x1 + 1,
  };
}

/**
 * 纯 TypeScript 执行 LeNet-5 完整前向传播并返回全部卷积/池化/全连接中间张量
 */
export function runLeNetForward(
  rawPixels28x28: number[][],
  weights: LeNetWeightsJson,
): LeNetForwardResult {
  const t0 = performance.now();

  let maxIn = 0;
  for (let r = 0; r < 28; r++) {
    for (let c = 0; c < 28; c++) {
      if (rawPixels28x28[r][c] > maxIn) maxIn = rawPixels28x28[r][c];
    }
  }
  const div = maxIn > 1.5 ? 255 : 1;
  const input28x28: number[][] = Array.from({ length: 28 }, (_, r) =>
    Array.from({ length: 28 }, (__, c) => rawPixels28x28[r][c] / div),
  );

  // 1. Conv1: (28, 28, 1) -> (28, 28, 6), kernel [5][5][1][6], padding='same' (pad=2), tanh
  const conv1: number[][][] = Array.from({ length: 6 }, () =>
    Array.from({ length: 28 }, () => Array(28).fill(0)),
  );
  const k1 = weights.layers.conv1.kernel;
  const b1 = weights.layers.conv1.bias;

  for (let oc = 0; oc < 6; oc++) {
    const bias = b1[oc];
    for (let y = 0; y < 28; y++) {
      for (let x = 0; x < 28; x++) {
        let sum = bias;
        for (let ky = 0; ky < 5; ky++) {
          const sy = y + ky - 2;
          if (sy < 0 || sy >= 28) continue;
          for (let kx = 0; kx < 5; kx++) {
            const sx = x + kx - 2;
            if (sx < 0 || sx >= 28) continue;
            sum += input28x28[sy][sx] * k1[ky][kx][0][oc];
          }
        }
        conv1[oc][y][x] = Math.tanh(sum);
      }
    }
  }

  // 2. AvgPool1: (28, 28, 6) -> (14, 14, 6), 2x2 stride 2
  const pool1: number[][][] = Array.from({ length: 6 }, () =>
    Array.from({ length: 14 }, () => Array(14).fill(0)),
  );
  for (let c = 0; c < 6; c++) {
    for (let py = 0; py < 14; py++) {
      const y0 = py * 2;
      for (let px = 0; px < 14; px++) {
        const x0 = px * 2;
        pool1[c][py][px] =
          0.25 *
          (conv1[c][y0][x0] +
            conv1[c][y0][x0 + 1] +
            conv1[c][y0 + 1][x0] +
            conv1[c][y0 + 1][x0 + 1]);
      }
    }
  }

  // 3. Conv2: (14, 14, 6) -> (10, 10, 16), kernel [5][5][6][16], padding='valid', tanh
  const conv2: number[][][] = Array.from({ length: 16 }, () =>
    Array.from({ length: 10 }, () => Array(10).fill(0)),
  );
  const k2 = weights.layers.conv2.kernel;
  const b2 = weights.layers.conv2.bias;

  for (let oc = 0; oc < 16; oc++) {
    const bias = b2[oc];
    for (let y = 0; y < 10; y++) {
      for (let x = 0; x < 10; x++) {
        let sum = bias;
        for (let ky = 0; ky < 5; ky++) {
          for (let kx = 0; kx < 5; kx++) {
            const wRow = k2[ky][kx];
            for (let ic = 0; ic < 6; ic++) {
              sum += pool1[ic][y + ky][x + kx] * wRow[ic][oc];
            }
          }
        }
        conv2[oc][y][x] = Math.tanh(sum);
      }
    }
  }

  // 4. AvgPool2: (10, 10, 16) -> (5, 5, 16), 2x2 stride 2
  const pool2: number[][][] = Array.from({ length: 16 }, () =>
    Array.from({ length: 5 }, () => Array(5).fill(0)),
  );
  for (let c = 0; c < 16; c++) {
    for (let py = 0; py < 5; py++) {
      const y0 = py * 2;
      for (let px = 0; px < 5; px++) {
        const x0 = px * 2;
        pool2[c][py][px] =
          0.25 *
          (conv2[c][y0][x0] +
            conv2[c][y0][x0 + 1] +
            conv2[c][y0 + 1][x0] +
            conv2[c][y0 + 1][x0 + 1]);
      }
    }
  }

  // 5. Flatten (Keras channels_last 展平顺序: y -> x -> channel)
  const flat400 = new Float64Array(400);
  let ptr = 0;
  for (let y = 0; y < 5; y++) {
    for (let x = 0; x < 5; x++) {
      for (let c = 0; c < 16; c++) {
        flat400[ptr++] = pool2[c][y][x];
      }
    }
  }

  // 6. FC1: 400 -> 120 (tanh)
  const fc1 = new Array<number>(120);
  const wFc1 = weights.layers.fc1.kernel;
  const bFc1 = weights.layers.fc1.bias;
  for (let j = 0; j < 120; j++) {
    let sum = bFc1[j];
    for (let i = 0; i < 400; i++) {
      sum += flat400[i] * wFc1[i][j];
    }
    fc1[j] = Math.tanh(sum);
  }

  // 7. FC2: 120 -> 84 (tanh)
  const fc2 = new Array<number>(84);
  const wFc2 = weights.layers.fc2.kernel;
  const bFc2 = weights.layers.fc2.bias;
  for (let j = 0; j < 84; j++) {
    let sum = bFc2[j];
    for (let i = 0; i < 120; i++) {
      sum += fc1[i] * wFc2[i][j];
    }
    fc2[j] = Math.tanh(sum);
  }

  // 8. FC3: 84 -> 10 (softmax)
  const logits = new Array<number>(10);
  const wFc3 = weights.layers.fc3.kernel;
  const bFc3 = weights.layers.fc3.bias;
  let maxLogit = -Infinity;
  for (let j = 0; j < 10; j++) {
    let sum = bFc3[j];
    for (let i = 0; i < 84; i++) {
      sum += fc2[i] * wFc3[i][j];
    }
    logits[j] = sum;
    if (sum > maxLogit) maxLogit = sum;
  }

  const exps = logits.map((v) => Math.exp(v - maxLogit));
  const sumExp = exps.reduce((a, b) => a + b, 0);
  const probs = exps.map((v) => v / Math.max(1e-12, sumExp));

  let predictedDigit = 0;
  for (let d = 1; d < 10; d++) {
    if (probs[d] > probs[predictedDigit]) predictedDigit = d;
  }

  return {
    input28x28,
    conv1,
    pool1,
    conv2,
    pool2,
    fc1,
    fc2,
    logits,
    probs,
    predictedDigit,
    confidence: probs[predictedDigit],
    elapsedMs: Number((performance.now() - t0).toFixed(2)),
  };
}
