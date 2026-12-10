import type {
  AlgorithmFlowchartSpec,
  FlowchartEdgeSpec,
  FlowchartGroupBox,
  FlowchartNodeSpec,
  FlowNodeVisual,
} from './AlgorithmFlowchartPanel';

export type FlowchartNodeDraft = Omit<FlowchartNodeSpec, 'x' | 'y' | 'w' | 'h' | 'order' | 'stepName'> & {
  formulaText: string;
};

type Route = 'above' | 'below' | 'outer-left' | 'outer-right';
type Edge = [from: string, to: string, label?: string, tone?: FlowchartEdgeSpec['tone'], route?: Route, dashed?: boolean];
type Group = Pick<FlowchartGroupBox, 'id' | 'label' | 'stepIndex' | 'accent'> & {
  row: number;
  from: string;
  to: string;
};

interface FlowchartLayoutInput {
  id: string;
  title: string;
  subtitle: string;
  steps: string[];
  rows: (FlowchartNodeDraft | null)[][];
  edges: Edge[];
  groups?: Group[];
  /** 开启上画窗、下标题的卡片布局。 */
  visualCards?: true | 'compact';
  visuals?: Readonly<Partial<Record<string, FlowNodeVisual>>>;
}

type Point = [x: number, y: number];
type PositionedNode = FlowchartNodeSpec & { row: number };
type VisualCards = FlowchartLayoutInput['visualCards'];

const SIDE = 12;
const NODE_GAP = 22;
const ARROW_GAP = 2;

function textWidth(text: string, fontSize: number) {
  return [...text].reduce((width, char) => width + (char.charCodeAt(0) > 127 ? 1 : 0.62) * fontSize, 0);
}

function shapeSize(node: FlowchartNodeDraft | null, visualCards: VisualCards) {
  const labelWidth = node ? Math.max(textWidth(node.label, 12), textWidth(node.sublabel ?? '', 10)) : 0;
  if (visualCards === 'compact') {
    if (node?.kind === 'dec') return { minWidth: 120, width: Math.min(144, Math.max(120, labelWidth + 24)), height: 62 };
    return { minWidth: 148, width: Math.min(178, Math.max(164, labelWidth + 24)), height: 92 };
  }
  if (visualCards) {
    if (node?.kind === 'dec') return { minWidth: 134, width: Math.min(160, Math.max(134, labelWidth + 26)), height: 72 };
    return { minWidth: 196, width: Math.min(236, Math.max(216, labelWidth + 32)), height: 122 };
  }
  if (node?.kind === 'dec') return { minWidth: 112, width: Math.min(134, Math.max(112, labelWidth + 28)), height: 54 };
  if (node?.kind === 'bad') return { minWidth: 88, width: Math.min(116, Math.max(88, labelWidth + 18)), height: 40 };
  return { minWidth: 108, width: Math.min(176, Math.max(108, labelWidth + 24)), height: 44 };
}

/** Pack each row with a fixed clearance, then share any remaining width among its gaps. */
function positionNodes(input: FlowchartLayoutInput, rowCenters: number[], width: number) {
  const { rows, steps, visualCards, visuals } = input;
  let order = 0;
  return rows.flatMap((row, rowIndex) => {
    const sizes = row.map((item) => shapeSize(item, visualCards));
    const available = width - 2 * SIDE - NODE_GAP * Math.max(0, row.length - 1);
    const preferred = sizes.reduce((sum, size) => sum + size.width, 0);
    const minimum = sizes.reduce((sum, size) => sum + size.minWidth, 0);
    const scale = preferred > available ? (available - minimum) / (preferred - minimum) : 1;
    const widths = sizes.map((size) => Math.floor(size.minWidth + (size.width - size.minWidth) * scale));
    const used = widths.reduce((sum, width) => sum + width, 0);
    const extraGap = (available - used) / Math.max(1, row.length);
    let x = SIDE + extraGap / 2;

    return row.flatMap((draft, index): PositionedNode[] => {
      const w = widths[index];
      const center = Math.round(x + w / 2);
      x += w + NODE_GAP + extraGap;
      if (!draft) return [];
      return [{
        ...draft, order: ++order, row: rowIndex, stepName: steps[draft.stepIndex],
        x: center, y: rowCenters[rowIndex], w, h: sizes[index].height,
        visual: visuals?.[draft.id] ?? draft.visual,
      }];
    });
  });
}

function routeEdges(input: FlowchartLayoutInput, nodes: PositionedNode[], centers: number[], width: number, height: number) {
  const byId = new Map(nodes.map((node) => [node.id, node]));
  const reservations = new Map<number, Array<[minX: number, maxX: number]>>();

  const halfClearance = input.visualCards === 'compact' ? 58 : input.visualCards ? 74 : 38;
  const edgeClearance = shapeSize(null, input.visualCards).height / 2 + 4;
  const laneSpacing = input.visualCards === 'compact' ? 7 : 11;

  function lane(rowA: number, rowB: number, fromX: number, toX: number) {
    const above = Math.min(rowA, rowB);
    const below = Math.max(rowA, rowB);
    const min = above < 0 ? 5 : centers[above] + (below >= centers.length ? edgeClearance : halfClearance);
    const max = below >= centers.length ? height - 5 : centers[below] - (above < 0 ? edgeClearance : halfClearance + 1);
    const middle = Math.round((min + max) / 2);
    const left = Math.min(fromX, toX);
    const right = Math.max(fromX, toX);
    const choices = [0, -1, 1, -2, 2].map((offset) => middle + offset * laneSpacing)
      .filter((y) => y >= min && y <= max);
    const selected = choices.find((y) => !reservations.get(y)?.some(([start, end]) => left <= end && start <= right)) ?? middle;
    const occupied = reservations.get(selected) ?? [];
    occupied.push([left, right]);
    reservations.set(selected, occupied);
    return selected;
  }

  const port = (node: PositionedNode, direction: number, gap = 0): Point => [node.x, node.y + direction * (node.h / 2 + gap)];

  return input.edges.map(([from, to, label, tone, route, dashed], index): FlowchartEdgeSpec => {
    const a = byId.get(from);
    const b = byId.get(to);
    if (!a || !b) throw new Error(`${input.id} 缺少连线节点：${from} → ${to}`);
    let points: Point[];

    if (a.row === b.row) {
      const dir = a.x < b.x ? 1 : -1;
      const between = nodes.some((node) => node.row === a.row && Math.min(a.x, b.x) < node.x && node.x < Math.max(a.x, b.x));
      if (!between && tone !== 'loop' && !route) {
        points = [[a.x + dir * a.w / 2, a.y], [b.x - dir * (b.w / 2 + ARROW_GAP), b.y]];
      } else {
        const side = route === 'below' || (!route && tone === 'loop') ? 1 : -1;
        const y = lane(a.row, a.row + side, a.x, b.x);
        points = [port(a, side), [a.x, y], [b.x, y], port(b, side, ARROW_GAP)];
      }
    } else {
      const dir = a.row < b.row ? 1 : -1;
      if (Math.abs(a.row - b.row) === 1 && route !== 'outer-left' && route !== 'outer-right') {
        const y = lane(a.row, b.row, a.x, b.x);
        points = [port(a, dir), [a.x, y], [b.x, y], port(b, -dir, ARROW_GAP)];
      } else {
        const right = route === 'outer-right' || (route !== 'outer-left' && a.x + b.x >= width);
        const x = right ? width - 5 : 5;
        const y1 = lane(a.row, a.row + dir, a.x, x);
        const y2 = lane(b.row, b.row - dir, x, b.x);
        points = [port(a, dir), [a.x, y1], [x, y1], [x, y2], [b.x, y2], port(b, -dir, ARROW_GAP)];
      }
    }

    const path = points.map(([x, y], i) => `${i === 0 ? 'M' : 'L'} ${x} ${y}`).join(' ');
    const labelSegment = points.slice(1).map((point, i) => ({ start: points[i], end: point }))
      .sort((a, b) => Math.abs(b.start[0] - b.end[0]) - Math.abs(a.start[0] - a.end[0]))[0];
    const labelX = (labelSegment.start[0] + labelSegment.end[0]) / 2;
    const labelY = Math.max(10, Math.min(height - 10, (labelSegment.start[1] + labelSegment.end[1]) / 2 - 6));
    return { id: `${from}-${to}-${index}`, from, to, path, label, labelX, labelY, tone, dashed: dashed ?? (tone === 'loop' || a.kind === 'data') };
  });
}

function hasOuterLabel(input: FlowchartLayoutInput, row: number, side: 'above' | 'below') {
  const nodes = input.rows[row].filter((node) => node !== null);
  return input.edges.some(([from, to, label, tone, route]) => {
    if (!label) return false;
    const a = nodes.findIndex((node) => node.id === from);
    const b = nodes.findIndex((node) => node.id === to);
    if (a < 0 || b < 0) return false;
    if (route) return route === 'below' ? side === 'below' : side === 'above';
    if (tone === 'loop') return side === 'below';
    return Math.abs(a - b) > 1 && side === 'above';
  });
}

/** Shared SVG card grid and orthogonal routing for the course charts. */
export function defineFlowchart(input: FlowchartLayoutInput): AlgorithmFlowchartSpec {
  const visual = input.visualCards;
  const count = input.rows.length;
  const width = visual === 'compact' ? 1040 : 940;
  const centers = visual === 'compact'
    ? (count === 1 ? [62] : count === 2 ? [62, 206] : [58, 192, 326])
    : visual
    ? (count === 1 ? [76] : count === 2 ? [76, 250] : [72, 236, 400])
    : (input.rows.length === 2 ? [52, 178] : [48, 158, 278]);
  const baseHeight = visual === 'compact'
    ? (count === 1 ? 124 : count === 2 ? 270 : 388)
    : visual
    ? (count === 1 ? 152 : count === 2 ? 326 : 476)
    : (input.rows.length === 2 ? 248 : 324);
  const topPadding = visual && (input.groups?.some(({ row }) => row === 0) || hasOuterLabel(input, 0, 'above')) ? 18 : 0;
  const bottomPadding = visual && hasOuterLabel(input, count - 1, 'below') ? 18 : 0;
  const rowCenters = centers.map((center) => center + topPadding);
  const viewBoxHeight = baseHeight + topPadding + bottomPadding;
  const nodes = positionNodes(input, rowCenters, width);
  const edges = routeEdges(input, nodes, rowCenters, width, viewBoxHeight);
  const groups = input.groups?.map(({ row, from, to, ...group }): FlowchartGroupBox => {
    const first = nodes.find((node) => node.id === from);
    const last = nodes.find((node) => node.id === to);
    if (!first || !last || first.row !== row || last.row !== row) throw new Error(`${input.id} 分组节点不在同一行：${group.label}`);
    const x = Math.min(first.x - first.w / 2, last.x - last.w / 2) - 7;
    const right = Math.max(first.x + first.w / 2, last.x + last.w / 2) + 7;
    const halfHeight = visual ? shapeSize(null, visual).height / 2 : 28;
    const y = Math.max(2, rowCenters[row] - halfHeight - 22);
    return { ...group, x, y, w: right - x, h: rowCenters[row] + halfHeight + 8 - y };
  });

  return {
    id: input.id, title: input.title, subtitle: input.subtitle, expectedStepCount: input.steps.length,
    viewBoxWidth: width, viewBoxHeight, nodes, edges, groups,
  };
}
