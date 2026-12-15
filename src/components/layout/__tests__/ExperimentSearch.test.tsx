import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, expect, it } from 'vitest';
import { MemoryRouter, useLocation } from 'react-router-dom';
import { ExperimentSearch } from '../ExperimentSearch';
import { searchExperiments } from '../../../core/experimentSearch';
import { CHAPTER_REGISTRY, chapterPath, TOTAL_CHAPTER_ENTRIES } from '../../../core/registry';

afterEach(cleanup);

it.each([
  ['RANSAC', 'sift-stitch'],
  ['sLiC', 'slic-superpixel'],
  ['U-Net', 'unet-skip'],
  ['Dice Loss', 'unet-skip'],
  ['空洞卷积', 'deeplab-aspp'],
  ['ASPP', 'deeplab-aspp'],
  ['DeepLab', 'deeplab-aspp'],
  ['k_eff = k + (k-1)(r-1)', 'deeplab-aspp'],
  ['RoI Align', 'mask-rcnn'],
  ['卡尔曼协方差椭圆', 'kalman-filter'],
  ['卡曼椭圆', 'kalman-filter'],
  ['CH7 轨迹 ID', 'live-mot'],
  ['P = FPF^T + Q', 'kalman-filter'],
  ['F(x)+x', 'resnet-cifar'],
  ['ＬｅＮｅｔ５', 'lenet-studio'],
  ['ReLU', 'alexnet-cnn'],
  ['Dropout', 'alexnet-cnn'],
  ['3×3 堆叠', 'vgg-stack'],
  ['Inception', 'googlenet-inception'],
  ['1×1 卷积', 'googlenet-inception'],
  ['交并比', 'yolov3-nms'],
  ['Darknet-19', 'yolov2-anchor'],
  ['Passthrough', 'yolov2-anchor'],
  ['K-Means Anchor', 'yolov2-anchor'],
  ['1 - IoU', 'yolov2-anchor'],
  ['LBP', 'lbp-face'],
  ['均衡模式', 'lbp-face'],
  ['卡方距离', 'lbp-face'],
  ['χ²', 'lbp-face'],
  ['ArcFace', 'arcface-margin'],
  ['角度间隔', 'arcface-margin'],
  ['cos(θ + m)', 'arcface-margin'],
])('检索 %s 时首选 %s', (term, id) => {
  expect(searchExperiments(term)[0]?.entry.entryId).toBe(id);
});

it('覆盖所有注册入口，按章节过滤，算法标签不扩散到同章其他实验', () => {
  expect(searchExperiments('')).toHaveLength(TOTAL_CHAPTER_ENTRIES);
  for (const chapter of CHAPTER_REGISTRY) {
    const paths = searchExperiments(chapter.title).map(item => item.path);
    for (const entry of chapter.entries) {
      expect(paths).toContain(chapterPath(chapter.id, entry.entryId));
    }
  }
  expect(searchExperiments('SLIC')).toHaveLength(1);
  expect(searchExperiments('P = FPF^T + Q')[0].hint).toBe('P = FPFᵀ + Q');
  expect(searchExperiments('没有这个算法')).toHaveLength(0);
});

function SearchPage() {
  const location = useLocation();
  return <><ExperimentSearch /><output>{location.pathname + location.search}</output></>;
}

function setup() {
  Object.defineProperties(HTMLDialogElement.prototype, {
    showModal: { configurable: true, value(this: HTMLDialogElement) { this.open = true; } },
    close: { configurable: true, value(this: HTMLDialogElement) { this.open = false; } },
  });
  render(<MemoryRouter><SearchPage /></MemoryRouter>);
}

it('快捷键打开，方向键循环选择，输入法确认不跳转，回车进入实验', () => {
  setup();
  fireEvent.keyDown(window, { key: 'k', ctrlKey: true });
  const input = screen.getByRole('combobox');
  fireEvent.change(input, { target: { value: 'CH7' } });
  fireEvent.keyDown(input, { key: 'ArrowUp' });
  expect(screen.getByRole('option', { selected: true }).textContent).toContain('摄像头');
  fireEvent.keyDown(input, { key: 'ArrowDown' });
  fireEvent.keyDown(input, { key: 'ArrowDown' });
  fireEvent.keyDown(input, { key: 'Enter', isComposing: true });
  expect(screen.getByRole('combobox')).toBe(input);
  fireEvent.keyDown(input, { key: 'Enter' });
  expect(screen.getByText('/chapter/ch7-tracking?entry=kalman-filter')).toBeTruthy();
  expect(screen.queryByRole('combobox')).toBeNull();
});

it('按钮打开，空结果回车不跳转，Esc 关闭，重新打开后可点击结果', () => {
  setup();
  fireEvent.click(screen.getByRole('button', { name: '搜索实验' }));
  const input = screen.getByRole('combobox');
  fireEvent.change(input, { target: { value: '无匹配算法' } });
  fireEvent.keyDown(input, { key: 'Enter' });
  expect(screen.getByText(/没有匹配的实验/)).toBeTruthy();
  fireEvent.keyDown(input, { key: 'Escape' });
  expect(screen.queryByRole('combobox')).toBeNull();
  fireEvent.keyDown(window, { key: 'k', metaKey: true });
  fireEvent.change(screen.getByRole('combobox'), { target: { value: 'SLIC' } });
  fireEvent.click(screen.getByRole('option'));
  expect(screen.getByText('/chapter/ch4-segmentation?entry=slic-superpixel')).toBeTruthy();
});
