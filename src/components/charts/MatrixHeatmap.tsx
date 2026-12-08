import React from 'react';

export interface MatrixHeatmapProps {
  /** 行列共用标签（老模块默认行为） */
  labels?: string[];
  matrix: number[][];
  mode?: 'confusion' | 'distance';
  threshold?: number;
  selectedCell?: [number, number] | null;
  onSelectCell?: (row: number, col: number, value: number) => void;
  valueDigits?: number;
  /** 行标签（缺省时回退到 labels），用于非方阵场景 */
  rowLabels?: string[];
  /** 列标签（缺省时回退到 labels），用于非方阵场景 */
  colLabels?: string[];
  /** 是否高亮对角线（默认 true 保持老模块行为；非对称关联矩阵应传 false） */
  highlightDiagonal?: boolean;
}

export const MatrixHeatmap: React.FC<MatrixHeatmapProps> = ({
  labels,
  matrix,
  mode = 'confusion',
  threshold = 1.0,
  selectedCell,
  onSelectCell,
  valueDigits = 0,
  rowLabels,
  colLabels,
  highlightDiagonal = true,
}) => {
  const flatVals = matrix.flat();
  const maxVal = Math.max(1e-6, ...flatVals);
  const headerLabels = colLabels ?? labels ?? [];
  const getRowLabel = (rIdx: number) => rowLabels?.[rIdx] ?? labels?.[rIdx] ?? '';

  const getCellStyle = (r: number, c: number, val: number): React.CSSProperties => {
    const isSelected = selectedCell?.[0] === r && selectedCell?.[1] === c;
    const isDiag = highlightDiagonal && r === c;

    if (mode === 'distance') {
      const isSame = val < threshold;
      const bg = isDiag
        ? 'rgba(79, 70, 229, 0.14)'
        : isSame
          ? 'rgba(5, 150, 105, 0.20)'
          : 'rgba(225, 29, 72, 0.14)';
      const color = isDiag
        ? 'var(--accent-primary)'
        : isSame
          ? 'var(--sem-inlier)'
          : 'var(--sem-outlier)';
      return {
        background: bg,
        color,
        outline: isSelected ? '2px solid var(--accent-primary)' : 'none',
      };
    }

    const ratio = Math.min(1, val / maxVal);
    const bg = isDiag
      ? `rgba(79, 70, 229, ${0.12 + ratio * 0.68})`
      : val > 0
        ? `rgba(225, 29, 72, ${0.08 + ratio * 0.45})`
        : 'rgba(255, 255, 255, 0.72)';
    const color = isDiag && ratio > 0.55 ? '#FFFFFF' : 'var(--text-primary)';
    return {
      background: bg,
      color,
      outline: isSelected ? '2px solid var(--accent-secondary)' : 'none',
    };
  };

  return (
    <div className="overflow-x-auto">
      <table className="mono w-full border-collapse text-center text-[11px]">
        <thead>
          <tr>
            <th className="p-1.5 text-left font-semibold" style={{ color: 'var(--text-muted)' }}>
              {mode === 'confusion' ? '真实 \\ 预测' : '样本 A \\ B'}
            </th>
            {headerLabels.map((lbl, idx) => (
              <th
                key={idx}
                className="max-w-[78px] truncate p-1.5 font-semibold"
                title={lbl}
                style={{ color: 'var(--text-secondary)' }}
              >
                {lbl}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, rIdx) => (
            <tr key={rIdx}>
              <td
                className="max-w-[96px] truncate p-1.5 text-left font-semibold"
                title={getRowLabel(rIdx)}
                style={{ color: 'var(--text-secondary)' }}
              >
                {getRowLabel(rIdx)}
              </td>
              {row.map((val, cIdx) => (
                <td key={cIdx} className="p-0.5">
                  <button
                    type="button"
                    onClick={() => onSelectCell?.(rIdx, cIdx, val)}
                    className="w-full cursor-pointer rounded-md border px-2 py-1.5 font-semibold transition-transform hover:scale-[1.03]"
                    style={{
                      borderColor: 'var(--border-subtle)',
                      ...getCellStyle(rIdx, cIdx, val),
                    }}
                  >
                    {valueDigits > 0 ? val.toFixed(valueDigits) : Math.round(val)}
                  </button>
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
};
