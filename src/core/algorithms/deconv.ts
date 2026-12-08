export interface DeconvStepRecord {
  stepIndex: number;
  inRow: number;
  inCol: number;
  inVal: number;
  topRow: number;
  leftCol: number;
  patch: number[][];
  accumulatedGrid: number[][];
  overlapMask: boolean[][];
}

export interface TransposedConvResult {
  inRows: number;
  inCols: number;
  kSize: number;
  stride: number;
  outRows: number;
  outCols: number;
  finalGrid: number[][];
  overlapCountGrid: number[][];
  steps: DeconvStepRecord[];
}

/**
 * 计算二维转置卷积 (Transposed Convolution / Deconvolution) 逐元素展开与重叠累加全过程
 * 输出尺寸公式: H_out = (H_in - 1) * stride + kSize
 */
export function computeTransposedConv2D(
  input: number[][],
  kernel: number[][],
  stride: number,
): TransposedConvResult {
  const inRows = input.length;
  const inCols = input[0]?.length ?? 0;
  const kSize = kernel.length;
  const s = Math.max(1, Math.round(stride));

  const outRows = (inRows - 1) * s + kSize;
  const outCols = (inCols - 1) * s + kSize;

  const acc: number[][] = Array.from({ length: outRows }, () => Array(outCols).fill(0));
  const counts: number[][] = Array.from({ length: outRows }, () => Array(outCols).fill(0));
  const steps: DeconvStepRecord[] = [];

  let stepIdx = 0;
  for (let r = 0; r < inRows; r++) {
    for (let c = 0; c < inCols; c++) {
      const inVal = input[r][c];
      const topRow = r * s;
      const leftCol = c * s;
      const patch: number[][] = [];
      const overlapMask: boolean[][] = Array.from({ length: outRows }, () =>
        Array(outCols).fill(false),
      );

      for (let kr = 0; kr < kSize; kr++) {
        const pRow: number[] = [];
        for (let kc = 0; kc < kSize; kc++) {
          const prod = Number((inVal * kernel[kr][kc]).toFixed(3));
          pRow.push(prod);
          const or = topRow + kr;
          const oc = leftCol + kc;
          if (counts[or][oc] > 0) {
            overlapMask[or][oc] = true;
          }
          acc[or][oc] = Number((acc[or][oc] + prod).toFixed(3));
          counts[or][oc] += 1;
        }
        patch.push(pRow);
      }

      steps.push({
        stepIndex: stepIdx++,
        inRow: r,
        inCol: c,
        inVal,
        topRow,
        leftCol,
        patch,
        accumulatedGrid: acc.map((row) => [...row]),
        overlapMask,
      });
    }
  }

  return {
    inRows,
    inCols,
    kSize,
    stride: s,
    outRows,
    outCols,
    finalGrid: acc,
    overlapCountGrid: counts,
    steps,
  };
}
