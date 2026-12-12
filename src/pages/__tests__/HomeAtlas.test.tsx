import { readFileSync } from 'node:fs';
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vitest';
import App from '../../App';
import * as registry from '../../core/registry';
import HomeAtlas from '../HomeAtlas';

vi.mock('../../components/layout/PrismBackdrop', () => ({
  HeroConstellationCanvas: () => null,
  PrismBackdrop: () => null,
}));

vi.mock('../home/canvasUtils', async (importOriginal) => ({
  ...await importOriginal<typeof import('../home/canvasUtils')>(),
  setupCanvas: () => ({ ctx: {}, state: { w: 0, h: 0 }, resize: () => false }),
  startLoop: () => () => {},
}));

function mockLabEnvironment() {
  vi.spyOn(window, 'scrollTo').mockImplementation(() => {});
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null);
  vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => {});
  vi.spyOn(HTMLMediaElement.prototype, 'load').mockImplementation(() => {});
  vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new Error('offline')));
  vi.stubGlobal('ImageData', class {
    width: number;
    height: number;
    data: Uint8ClampedArray;

    constructor(dataOrWidth: Uint8ClampedArray | number, widthOrHeight: number, height?: number) {
      this.width = typeof dataOrWidth === 'number' ? dataOrWidth : widthOrHeight;
      this.height = height ?? widthOrHeight;
      this.data = typeof dataOrWidth === 'number' ? new Uint8ClampedArray(this.width * this.height * 4) : dataOrWidth;
    }
  });
}

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  window.history.replaceState(null, '', '/');
});

describe('课件章节导航', () => {
  it('展开语义色图例时显示色块和示例图，收起后移除内容', () => {
    // 加载实际样式，避免只检查 DOM 而漏掉 display: none 的回归。
    const homeStyles = readFileSync('src/styles/home-atlas.css', 'utf8');
    const { container } = render(
      <MemoryRouter>
        <style>{homeStyles}</style>
        <HomeAtlas />
      </MemoryRouter>,
    );
    const toggle = screen.getByRole('button', { name: /CV 视觉语义色图例/ });
    const panel = () => container.querySelector('.ha-legend-body');
    expect(toggle.getAttribute('aria-expanded')).toBe('false');
    expect(panel()).toBeNull();

    fireEvent.click(toggle);
    expect(toggle.getAttribute('aria-expanded')).toBe('true');
    const body = panel()!;
    expect(getComputedStyle(body).display).toBe('flex');
    expect(body.querySelectorAll('.ha-swatch')).toHaveLength(7);
    expect(body.querySelector('.ha-legend-demo svg')).toBeTruthy();

    fireEvent.click(toggle);
    expect(toggle.getAttribute('aria-expanded')).toBe('false');
    expect(panel()).toBeNull();
  });

  it('展示 CH1 剧场、六张标准章节卡和 CH8 全宽特色卡', () => {
    render(<MemoryRouter><HomeAtlas /></MemoryRouter>);
    expect(screen.getByRole('heading', { name: '计算机视觉概述 · 从像素到语义理解的四层视觉抽象' })).toBeTruthy();
    const chapters = within(screen.getByRole('region', { name: '课程核心章节图谱' }));
    const cards = chapters.getAllByRole('article');
    expect(cards.map((card) => card.querySelector('h3')?.textContent)).toEqual([
      '基础知识与特征拼接', '图像分类与特征表达', '图像语义分割', '目标检测演进',
      '生物特征与人脸识别', '目标跟踪', '人体动作识别',
    ]);
    expect(cards.slice(0, 6).every((card) => card.parentElement?.classList.contains('ha-atlas-grid'))).toBe(true);
    expect(cards[6].classList.contains('ha-mod-card--featured')).toBe(true);
    const entries = chapters.getAllByRole('link').map((link) => link.getAttribute('href')).filter((href) => href?.includes('?entry='));
    expect(entries).toHaveLength(29);
    expect(new Set(entries).size).toBe(29);
    expect(document.body.textContent).not.toContain('.pdf');
  });

  it('使用新章节路径直达共享实验的对应模式', () => {
    render(<MemoryRouter><HomeAtlas /></MemoryRouter>);
    const entries = [
      ['HOG 梯度方向直方图描述子', '/chapter/ch2-basics?entry=hog-descriptor'],
      ['SLIC 超像素贴合迭代', '/chapter/ch4-segmentation?entry=slic-superpixel'],
      ['实战 · 摄像头实时多目标跟踪', '/chapter/ch7-tracking?entry=live-mot'],
      ['I3D 3D 卷积视频动作识别', '/chapter/ch8-action?entry=i3d-action'],
      ['实战 · 摄像头实时骨骼动作识别', '/chapter/ch8-action?entry=live-action'],
    ];
    for (const [name, href] of entries) {
      expect(screen.getByRole('link', { name }).getAttribute('href')).toBe(href);
    }
  });

  it('从旧 HOG 链接打开 CH2 及所属标签，并启动 HOG 视角', async () => {
    mockLabEnvironment();
    window.history.replaceState(null, '', '/#/module/m4-detection?lab=classic-detect&view=hog-cell');
    render(<App />);

    expect(await screen.findByRole('heading', { name: '基础知识与特征拼接' })).toBeTruthy();
    expect(window.location.hash).toBe('#/chapter/ch2-basics?entry=hog-descriptor');
    expect(screen.getByRole('link', { name: 'CH2 基础特征' }).getAttribute('aria-current')).toBe('page');
    const tabs = within(screen.getByRole('tablist', { name: '实验算法切换' }));
    expect(tabs.getAllByRole('tab')).toHaveLength(6);
    expect(tabs.getByRole('tab', { name: /HOG 描述子/, selected: true }).getAttribute('title'))
      .toBe('HOG 梯度方向直方图描述子');
    expect(await screen.findByRole('heading', { name: 'HOG 梯度方向直方图描述子' })).toBeTruthy();
    expect(screen.queryByRole('button', { name: 'Viola-Jones 人脸检测' })).toBeNull();
    expect(screen.queryByRole('button', { name: 'HOG+SVM 车辆热力图' })).toBeNull();
    expect(screen.queryByText(/多尺度滑窗命中叠加/)).toBeNull();
    expect(screen.queryByRole('tablist', { name: '算法流水线步骤' })).toBeNull();
    expect(screen.getByText('8×8 Cell 方向梯度：')).toBeTruthy();
    expect(screen.getByText('STEP 2/3')).toBeTruthy();
  });

  it('CH5 Viola-Jones 专注视图仅展示人脸检测流程且隐藏 HOG 切换', async () => {
    mockLabEnvironment();
    window.history.replaceState(null, '', '/#/chapter/ch5-detection?entry=viola-jones');
    render(<App />);

    expect(await screen.findByRole('heading', { name: 'Viola–Jones 积分图与级联人脸检测' })).toBeTruthy();
    expect(screen.queryByRole('button', { name: 'HOG+SVM 车辆热力图' })).toBeNull();
    expect(screen.queryByRole('button', { name: 'Viola-Jones 人脸检测' })).toBeNull();
    expect(screen.getByText('STEP 1/4')).toBeTruthy();
    expect(screen.getByText('合影灰度化：')).toBeTruthy();
  });

  it.each([
    ['ch4-segmentation', [
      'Canny 5 步边缘解剖', 'Mean Shift 核密度漂移', 'SLIC 超像素贴合迭代', '转置卷积与 FCN 跳跃连接',
    ]],
    ['ch5-detection', [
      'Viola–Jones 积分图与级联', 'HOG + SVM 车辆滑窗检测', 'Faster R-CNN 两阶段检测',
      'Mask R-CNN 实例分割', 'YOLOv1 网格解码解剖台（选做）', 'YOLOv3 特征网格与实时 NMS',
    ]],
  ])('%s 按讲解顺序排列实验，并默认打开第一节', async (chapter, titles) => {
    mockLabEnvironment();
    window.history.replaceState(null, '', `/#/chapter/${chapter}`);
    render(<App />);

    const tabs = within(await screen.findByRole('tablist', { name: '实验算法切换' }));
    expect(tabs.getAllByRole('tab').map((tab) => tab.getAttribute('title'))).toEqual(titles);
    expect(tabs.getByRole('tab', { selected: true }).getAttribute('title')).toBe(titles[0]);
  });

  it('从页底跨章前进和返回，章内也能继续切换实验', async () => {
    mockLabEnvironment();
    window.history.replaceState(null, '', '/#/chapter/ch2-basics?entry=sift-stitch');
    render(<App />);

    const navigation = () => within(screen.getByRole('navigation', { name: '实验章节导航' }));
    await screen.findByRole('heading', { name: '基础知识与特征拼接', level: 1 });
    fireEvent.click(navigation().getByRole('link', { name: /下一节.*CH3.*BoVW/ }));
    expect(window.location.hash).toBe('#/chapter/ch3-classification?entry=bovw-svm');
    expect(screen.getByRole('tab', { name: /BoVW 视觉词袋/, selected: true })).toBeTruthy();

    fireEvent.click(navigation().getByRole('link', { name: /下一节.*LeNet-5/ }));
    expect(window.location.hash).toBe('#/chapter/ch3-classification?entry=lenet-studio');
    fireEvent.click(navigation().getByRole('link', { name: /上一节.*BoVW/ }));
    fireEvent.click(navigation().getByRole('link', { name: /上一节.*CH2.*全景图像拼接/ }));
    expect(window.location.hash).toBe('#/chapter/ch2-basics?entry=sift-stitch');
    expect(screen.getByRole('tab', { name: /全景拼接/, selected: true })).toBeTruthy();
  });

  it.each([
    ['ch2-basics', /下一节.*仿射变换/, /上一节/],
    ['ch8-action?entry=live-action', /上一节.*I3D/, /下一节/],
  ])('%s 只提供课程顺序内有效的页底链接', async (page, available, unavailable) => {
    mockLabEnvironment();
    window.history.replaceState(null, '', `/#/chapter/${page}`);
    render(<App />);

    const navigation = within(await screen.findByRole('navigation', { name: '实验章节导航' }));
    expect(navigation.getByRole('link', { name: available })).toBeTruthy();
    expect(navigation.queryByRole('link', { name: unavailable })).toBeNull();
  });

  it.each([
    {
      entry: 'ch2-basics?entry=affine-2x3', title: /2×3 仿射变换与双图加权/, chart: /仿射.*矢量流程图/,
      step: 'STEP 1/2', excluded: /原图采样与像素张量/,
    },
    {
      entry: 'ch2-basics?entry=sift-dog', title: /SIFT 尺度空间与 128 维/, chart: /SIFT.*矢量流程图/,
      step: 'STEP 1/2', excluded: /RANSAC 迭代投票/,
    },
    {
      entry: 'ch4-segmentation?entry=slic-superpixel', title: 'SLIC 超像素贴合迭代', chart: /SLIC.*矢量流程图/,
      step: 'STEP 1/4', excluded: /Canny.*边缘检测/,
    },
    {
      entry: 'ch5-detection?entry=faster-rcnn', title: 'Faster R-CNN 两阶段目标检测', chart: /Faster R-CNN.*矢量流程图/,
      step: 'STEP 4/4', excluded: /Mask Head|Mask R-CNN.*实例分割/,
    },
    {
      entry: 'ch6-recognition?entry=retinaface-align', title: /RetinaFace 人脸检测与 5 点/, chart: /RetinaFace.*矢量流程图/,
      step: 'STEP 1/2', excluded: /端到端系统联调输出/,
    },
    {
      entry: 'ch6-recognition?entry=facenet-embed', title: /FaceNet 128D 特征嵌入/, chart: /FaceNet.*矢量流程图/,
      step: 'STEP 1/3', excluded: /人脸框与 5 关键点检测/,
    },
    {
      entry: 'ch7-tracking?entry=lk-optical-flow', title: /Lucas–Kanade 稀疏光流/, chart: /Lucas–Kanade.*矢量流程图/,
      step: 'STEP 1/4', excluded: /I3D.*动作识别/,
    },
    {
      entry: 'ch8-action?entry=i3d-action', title: /I3D 膨胀 3D 卷积/, chart: /I3D.*矢量流程图/,
      step: 'STEP 1/3', excluded: /Lucas.Kanade.*光流/,
    },
  ])('$entry 聚焦当前算法和局部步骤', async ({ entry, title, chart, step, excluded }) => {
    mockLabEnvironment();
    window.history.replaceState(null, '', `/#/chapter/${entry}`);
    render(<App />);

    expect(await screen.findByRole('heading', { name: title, level: 2 }, { timeout: 3000 })).toBeTruthy();
    expect(screen.getByRole('group', { name: chart })).toBeTruthy();
    expect(screen.getByText(step)).toBeTruthy();
    expect(screen.queryByRole('tablist', { name: '算法流水线步骤' })).toBeNull();
    expect(screen.queryByRole('button', { name: excluded })).toBeNull();

    if (entry.endsWith('affine-2x3')) {
      fireEvent.keyDown(window, { key: 'ArrowRight' });
      expect(screen.getByText('STEP 2/2')).toBeTruthy();
      expect(screen.getByText('双图加权线性融合：')).toBeTruthy();
    }
    if (entry.endsWith('retinaface-align')) {
      expect(screen.getByRole('tab', { name: '公式与代码', selected: true })).toBeTruthy();
      expect(screen.queryByRole('tab', { name: '过程演算' })).toBeNull();
    }
  });

  it('解析旧模式链接和模块默认入口', () => {
    expect(registry.resolveLegacyModuleRoute('m6-video-tracking', 'flow-i3d', 'i3d'))
      .toBe('/chapter/ch8-action?entry=i3d-action');
    expect(registry.resolveLegacyModuleRoute('m6-video-tracking', 'video-live-system', 'mot'))
      .toBe('/chapter/ch7-tracking?entry=live-mot');
    expect(registry.resolveLegacyModuleRoute('m3-segmentation', 'canny-slic', 'slic'))
      .toBe('/chapter/ch4-segmentation?entry=slic-superpixel');
    expect(registry.resolveLegacyModuleRoute('m4-detection', 'classic-detect', 'unknown'))
      .toBe('/chapter/ch2-basics?entry=hog-descriptor');
    expect(registry.resolveLegacyModuleRoute('m6-video-tracking', 'missing'))
      .toBe('/chapter/ch7-tracking?entry=lk-optical-flow');
    expect(registry.resolveLegacyModuleRoute('missing')).toBe('/');
  });

  it('通过剧场链接打开第一组实操', () => {
    render(<MemoryRouter><HomeAtlas /></MemoryRouter>);
    const start = screen.getByRole('link', { name: /从 CH2 开始实操/ });
    expect(start.getAttribute('href')).toBe('/chapter/ch2-basics');
  });
});

