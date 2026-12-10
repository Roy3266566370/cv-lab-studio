import { existsSync } from 'node:fs';
import { createElement, isValidElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { ALL_FLOWCHARTS } from '../../../modules/allFlowcharts';
import { buildRgbGammaNodeVisuals } from '../../../modules/m1-basics-features/rgbGammaVisuals';
import type { FlowchartNodeSpec } from '../AlgorithmFlowchartPanel';

function bounds(node: FlowchartNodeSpec) {
  return {
    left: node.x - node.w / 2, right: node.x + node.w / 2,
    top: node.y - node.h / 2, bottom: node.y + node.h / 2,
  };
}

function crossesNode(path: string, node: FlowchartNodeSpec) {
  const { left, right, top, bottom } = bounds(node);
  const segments = [...path.matchAll(/[MLQ](?: -?[\d.]+ -?[\d.]+)+/g)]
    .map(([segment]) => segment.split(' ').slice(1).map(Number));
  return segments.slice(1).some((segment, i) => {
    // A quadratic curve stays within the bounds of its start, control and end points.
    const points = [...segments[i].slice(-2), ...segment];
    const xs = points.filter((_, index) => index % 2 === 0);
    const ys = points.filter((_, index) => index % 2 === 1);
    return Math.min(...xs) < right && Math.max(...xs) > left &&
      Math.min(...ys) < bottom && Math.max(...ys) > top;
  });
}

it('覆盖 31 张独立流程图', () => {
  expect(ALL_FLOWCHARTS).toHaveLength(31);
  expect(new Set(ALL_FLOWCHARTS.map((chart) => chart.id)).size).toBe(31);
});

it('每个节点都有可渲染的纯 SVG 图解，包含动态 RGB 样板和判断节点', () => {
  const rgbVisuals = buildRgbGammaNodeVisuals({ channelMode: 'rgb', gamma: 1 });
  for (const chart of ALL_FLOWCHARTS) {
    for (const node of chart.nodes) {
      const key = `${chart.id}/${node.id}`;
      const visual = chart.id === 'rgb-gamma' ? rgbVisuals[node.id] : node.visual;
      expect(visual, key).toBeDefined();
      const element = visual!.renderSvg('test');
      expect(isValidElement(element), key).toBe(true);
      if (isValidElement(element)) {
        const markup = renderToStaticMarkup(createElement('svg', null, element));
        expect(markup, key).toMatch(/<(?:path|line|rect|circle|ellipse|polygon|polyline)\b/);
        expect(markup, key).not.toMatch(/<(?:canvas|img|image|foreignObject)\b/i);
      }
    }
  }
});

it('31 张图的非菱形节点都使用可容纳画窗的视觉卡片', () => {
  for (const chart of ALL_FLOWCHARTS) {
    for (const node of chart.nodes.filter(({ kind }) => kind !== 'dec')) {
      expect(node.h, `${chart.id}/${node.id}`).toBeGreaterThanOrEqual(84);
    }
  }
});

describe.each(ALL_FLOWCHARTS)('$id', (chart) => {
  it('节点、箭头、步骤和教学代码完整', () => {
    const ids = new Set(chart.nodes.map((node) => node.id));
    expect(ids.size).toBe(chart.nodes.length);
    expect(chart.nodes.map((node) => node.order)).toEqual(chart.nodes.map((_, i) => i + 1));
    expect(new Set(chart.nodes.map((node) => node.stepIndex)).size).toBe(chart.expectedStepCount);

    const connected = new Set(chart.edges.flatMap((edge) => [edge.from, edge.to]));
    expect(connected).toEqual(ids);
    for (const edge of chart.edges) {
      expect(edge.path.trim(), `${edge.from} → ${edge.to}`).not.toBe('');
    }

    for (const node of chart.nodes) {
      expect(Number.isInteger(node.stepIndex), node.id).toBe(true);
      expect(node.stepIndex, node.id).toBeGreaterThanOrEqual(0);
      expect(node.stepIndex, node.id).toBeLessThan(chart.expectedStepCount);
      for (const text of [node.stepName, node.inputSpec, node.outputSpec, node.explanation, node.formulaText]) {
        expect(text?.trim(), node.id).toBeTruthy();
      }
      const { python, pythonHighlight = [], typescript, typescriptHighlight = [], sourceRef } = node.code;
      expect(python.length, node.id).toBeGreaterThanOrEqual(chart.id === 'sift-stitch' ? 2 : 4);
      if (chart.id !== 'sift-stitch') {
        expect(python.length, node.id).toBeLessThanOrEqual(9);
        expect(pythonHighlight.length, node.id).toBeGreaterThan(0);
        expect(pythonHighlight.length, node.id).toBeLessThanOrEqual(3);
      }
      for (const [lines, highlights] of [[python, pythonHighlight], [typescript ?? [], typescriptHighlight]] as const) {
        for (const index of highlights) {
          expect(Number.isInteger(index) && index >= 0 && index < lines.length, node.id).toBe(true);
        }
      }
      if (typescript?.length) expect(sourceRef && existsSync(sourceRef), node.id).toBeTruthy();
    }
  });

  it('节点在画布内互不重叠，箭头不穿框', () => {
    for (const [i, node] of chart.nodes.entries()) {
      const box = bounds(node);
      expect(box.left, node.id).toBeGreaterThanOrEqual(0);
      expect(box.top, node.id).toBeGreaterThanOrEqual(0);
      expect(box.right, node.id).toBeLessThanOrEqual(chart.viewBoxWidth);
      expect(box.bottom, node.id).toBeLessThanOrEqual(chart.viewBoxHeight);
      for (const other of chart.nodes.slice(i + 1)) {
        const candidate = bounds(other);
        expect(box.right <= candidate.left || candidate.right <= box.left ||
          box.bottom <= candidate.top || candidate.bottom <= box.top, `${node.id} × ${other.id}`).toBe(true);
      }
      for (const edge of chart.edges) {
        if (edge.from === node.id || edge.to === node.id) continue;
        expect(crossesNode(edge.path, node), `${edge.from} → ${edge.to} × ${node.id}`).toBe(false);
      }
    }
  });
});
