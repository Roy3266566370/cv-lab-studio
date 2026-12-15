import { existsSync, readFileSync } from 'node:fs';
import katex from 'katex';
import { normalizeFormulaToLatex } from '../mathNormalize';
import { CLASSIC_LESSONS } from '../../../modules/m2-classification/ClassicCnnLab';
import { YOLO2_FLOWCHART } from '../../../modules/m4-detection/flowcharts';
import { EUCLIDEAN_FORMULA, reorgFormula, YOLO2_STEPS } from '../../../modules/m4-detection/YoloV2Lab';
import { YOLOV2_MULTI_SCALES } from '../../../core/algorithms/yolov2';
import { LBP_FACE_FLOWCHART, ARCFACE_FLOWCHART } from '../../../modules/m5-recognition/flowcharts';
import { LBP_STEPS, dimensionFormula, distanceFormulas } from '../../../modules/m5-recognition/LbpFaceLab';
import { ARC_STEPS } from '../../../modules/m5-recognition/ArcFaceLab';
import { UNET_FLOWCHART, DEEPLAB_FLOWCHART } from '../../../modules/m3-segmentation/flowcharts';
import { UNET_STEPS } from '../../../modules/m3-segmentation/UNetLab';
import { ASPP_V2_FORMULA, DEEPLAB_STEPS } from '../../../modules/m3-segmentation/DeepLabLab';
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

it('覆盖 39 张独立流程图', () => {
  expect(ALL_FLOWCHARTS).toHaveLength(39);
  expect(new Set(ALL_FLOWCHARTS.map((chart) => chart.id)).size).toBe(39);
});

it('CH4 两套分割沙盒具有独立的四步导航', () => {
  expect(UNET_STEPS.map(s => s.id)).toEqual(['u-topology', 'concat-vs-add', 'dice-vs-bce', 'seg-compare']);
  expect(DEEPLAB_STEPS.map(s => s.id)).toEqual(['atrous-grid', 'os-crf', 'aspp-pyramid', 'v1-v3plus']);
  for (const steps of [UNET_STEPS, DEEPLAB_STEPS]) {
    expect(steps.map(s => s.node.stepIndex)).toEqual([0, 1, 2, 3]);
  }
});

it.each(Object.values(CLASSIC_LESSONS))('$title 的公式、步骤和源码一致', ({ chart, steps }) => {
  expect(ALL_FLOWCHARTS).toContain(chart);
  expect(steps).toHaveLength(3);
  expect(chart.expectedStepCount).toBe(steps.length);
  const source = readFileSync('src/core/algorithms/classicCnn.ts', 'utf8').split(/\r?\n/).map(line => line.trim());
  for (const node of chart.nodes) {
    expect(node.stepName).toBe(steps[node.stepIndex].title);
    expect(node.code.sourceRef).toBe('src/core/algorithms/classicCnn.ts');
    expect(node.code.typescript?.length).toBeGreaterThan(0);
    for (const line of node.code.typescript!) expect(source).toContain(line.trim());
  }
  for (const raw of [...steps.map(s => s.formulaLatex), ...chart.nodes.map(n => n.formulaText)]) {
    expect(raw?.trim()).toBeTruthy();
    expect(() => katex.renderToString(normalizeFormulaToLatex(raw!), { throwOnError: true, strict: 'ignore' }), raw).not.toThrow();
  }
});

it('YOLOv2 四步、八节点、动态公式与真实源码保持一致', () => {
  expect(ALL_FLOWCHARTS).toContain(YOLO2_FLOWCHART);
  expect(YOLO2_FLOWCHART.nodes).toHaveLength(8);
  expect(YOLO2_STEPS.map(s => s.id)).toEqual(['darknet-passthrough', 'kmeans-anchor', 'direct-location', 'ablation-evolve']);
  const file = 'src/core/algorithms/yolov2.ts';
  const source = readFileSync(file, 'utf8').split(/\r?\n/).map(line => line.trim());
  for (const node of YOLO2_FLOWCHART.nodes) {
    expect(node.stepName).toBe(YOLO2_STEPS[node.stepIndex].title);
    if (node.code.typescript) {
      expect(node.code.sourceRef).toBe(file);
      for (const line of node.code.typescript) expect(source).toContain(line.trim());
    }
  }
  const formulas = [
    ...YOLO2_STEPS.map(s => s.formulaLatex), ...YOLO2_FLOWCHART.nodes.map(n => n.formulaText!),
    ...YOLOV2_MULTI_SCALES.map(size => reorgFormula(size / 32)), EUCLIDEAN_FORMULA,
  ];
  for (const raw of formulas) {
    expect(() => katex.renderToString(normalizeFormulaToLatex(raw), { throwOnError: true, strict: 'ignore' }), raw).not.toThrow();
  }
});

it.each([
  { chart: LBP_FACE_FLOWCHART, steps: LBP_STEPS, file: 'lbpFace', formulas: [
    ...Object.values(distanceFormulas), ...[4, 6, 8].flatMap(n => [59, 256].map(b => dimensionFormula(n, b))),
  ] },
  { chart: ARCFACE_FLOWCHART, steps: ARC_STEPS, file: 'arcface', formulas: [] },
  { chart: UNET_FLOWCHART, steps: UNET_STEPS, file: 'unet', formulas: [] },
  { chart: DEEPLAB_FLOWCHART, steps: DEEPLAB_STEPS, file: 'deeplab', formulas: [ASPP_V2_FORMULA] },
])('$file 的四步、六节点、教学公式及 TypeScript 片段一致', ({ chart, steps, file, formulas }) => {
  expect(ALL_FLOWCHARTS).toContain(chart);
  expect(chart.nodes).toHaveLength(6);
  expect(steps).toHaveLength(4);
  const path = 'src/core/algorithms/' + file + '.ts';
  const source = readFileSync(path, 'utf8').split(/\r?\n/).map(line => line.trim());
  for (const node of chart.nodes) {
    expect(node.stepName).toBe(steps[node.stepIndex].title);
    if (node.code.typescript) {
      expect(node.code.sourceRef).toBe(path);
      for (const line of node.code.typescript) expect(source).toContain(line.trim());
    }
  }
  for (const raw of [...formulas, ...steps.map(s => s.formulaLatex), ...chart.nodes.map(n => n.formulaText!)]) {
    expect(() => katex.renderToString(normalizeFormulaToLatex(raw), { throwOnError: true, strict: 'ignore' }), raw).not.toThrow();
  }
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

it('39 张图的非菱形节点都使用可容纳画窗的视觉卡片', () => {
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
      expect(() => katex.renderToString(normalizeFormulaToLatex(node.formulaText!), {
        throwOnError: true, strict: 'ignore',
      }), chart.id + '/' + node.id).not.toThrow();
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
