import { readFileSync } from 'node:fs';
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vitest';
import App from '../../App';
import * as registry from '../../core/registry';
import HomeAtlas from '../HomeAtlas';

// 导航测试只检查传给图表的数据，避免在无画布的环境中初始化绘图引擎。
vi.mock('../../components/charts/MetricChart', () => ({
  MetricChart: ({ option, onDataClick }: { option: unknown; onDataClick?: (i: number) => void }) =>
    <div data-testid="metric" data-option={JSON.stringify(option)}>
      {onDataClick && <button onClick={() => onDataClick(3)}>选择第四根柱</button>}
    </div>,
}));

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
    expect(entries).toHaveLength(37);
    expect(new Set(entries).size).toBe(37);
    expect(entries.filter(path => path?.includes('ch3-classification'))).toEqual(
      ['bovw-svm', 'lenet-studio', 'alexnet-cnn', 'vgg-stack', 'googlenet-inception', 'resnet-cifar']
        .map(id => registry.chapterPath('ch3-classification', id)),
    );
    expect(document.body.textContent).not.toContain('.pdf');
  });

  it.each([
    ['alexnet-cnn', 'AlexNet', 'AlexNet 深度架构与训练突破', 'lenet-studio', 'vgg-stack'],
    ['vgg-stack', 'VGG', 'VGG 3×3 小核堆叠与感受野', 'alexnet-cnn', 'googlenet-inception'],
    ['googlenet-inception', 'GoogLeNet', 'GoogLeNet Inception 多尺度与瓶颈', 'vgg-stack', 'resnet-cifar'],
  ])('%s 的专注视图、前后导航和沙盒联动', async (id, name, title, prev, next) => {
    const path = (key: string) => registry.chapterPath('ch3-classification', key);
    mockLabEnvironment();
    window.history.replaceState(null, '', '/#' + path(id));
    render(<App />);
    expect(await screen.findByRole('heading', { name: title, level: 2 }, { timeout: 10000 })).toBeTruthy();
    expect(screen.getByRole('tab', { name: new RegExp(name), selected: true })).toBeTruthy();
    expect(screen.getByRole('group', { name: new RegExp(name + '.*矢量流程图') })).toBeTruthy();
    expect(screen.getByText('STEP 1/3')).toBeTruthy();
    for (const other of ['AlexNet', 'VGG', 'GoogLeNet'].filter(o => o !== name)) {
      expect(screen.queryByRole('button', { name: new RegExp(other) })).toBeNull();
      expect(screen.queryByRole('heading', { name: new RegExp(other) })).toBeNull();
    }
    const nav = within(screen.getByRole('navigation', { name: '实验章节导航' }));
    expect(nav.getByRole('link', { name: /上一节/ }).getAttribute('href')).toBe('#' + path(prev));
    expect(nav.getByRole('link', { name: /下一节/ }).getAttribute('href')).toBe('#' + path(next));
    expect(document.body.textContent).not.toContain('.pdf');

    // 通过流程节点进入第二步，验证控件、实时代入与图表同步更新。
    fireEvent.click(screen.getByRole('button', { name: /节点 4：/ }));
    expect(screen.getByText('STEP 2/3')).toBeTruthy();
    const adjust = (label: string, value: string) =>
      fireEvent.change(screen.getByRole('slider', { name: label }), { target: { value } });
    const chartData = () => screen.getByTestId('metric').getAttribute('data-option');
    if (id === 'alexnet-cnn') {
      const before = chartData();
      adjust('测试输入 z₀', '0');
      expect(chartData()).not.toBe(before);
      expect(screen.getByText('梯度残留 ≈ 1.526e-5')).toBeTruthy();
      fireEvent.click(screen.getByRole('button', { name: /节点 5：/ }));
      fireEvent.click(screen.getByRole('button', { name: '推理' }));
      expect(screen.getByText('32/32')).toBeTruthy();
    } else if (id === 'vgg-stack') {
      adjust('堆叠层数 n', '2');
      expect(screen.getByText('73,728 / 102,400')).toBeTruthy();
      fireEvent.click(screen.getByRole('button', { name: /节点 5：/ }));
      const before = chartData();
      fireEvent.click(screen.getByRole('button', { name: 'VGG-19' }));
      expect(chartData()).not.toBe(before);
      expect(screen.getByText('143,667,240')).toBeTruthy();
    } else {
      const before = chartData();
      adjust('5×5 前通道 b5Reduce', '32');
      expect(chartData()).not.toBe(before);
      fireEvent.click(screen.getByRole('button', { name: '关闭 1×1 降维' }));
      expect(screen.getByText('120,422,400')).toBeTruthy();
      fireEvent.click(screen.getByRole('button', { name: /节点 5：/ }));
      expect(screen.getByRole('link', { name: 'VGG-16' }).getAttribute('href')).toBe('#' + path(prev));
    }
    expect(screen.getByText('STEP 3/3')).toBeTruthy();
  }, 15000);

  it('使用新章节路径直达共享实验的对应模式', () => {
    render(<MemoryRouter><HomeAtlas /></MemoryRouter>);
    const entries = [
      ['HOG 梯度方向直方图描述子', '/chapter/ch2-basics?entry=hog-descriptor'],
      ['AlexNet 深度架构与训练突破', '/chapter/ch3-classification?entry=alexnet-cnn'],
      ['星图 · AlexNet', '/chapter/ch3-classification?entry=alexnet-cnn'],
      ['VGG 3×3 小核堆叠与感受野', '/chapter/ch3-classification?entry=vgg-stack'],
      ['星图 · VGG', '/chapter/ch3-classification?entry=vgg-stack'],
      ['GoogLeNet Inception 多尺度与瓶颈', '/chapter/ch3-classification?entry=googlenet-inception'],
      ['星图 · GoogLeNet', '/chapter/ch3-classification?entry=googlenet-inception'],
      ['SLIC 超像素贴合迭代', '/chapter/ch4-segmentation?entry=slic-superpixel'],
      ['U-Net 对称编解码与通道拼接', '/chapter/ch4-segmentation?entry=unet-skip'],
      ['星图 · U-Net', '/chapter/ch4-segmentation?entry=unet-skip'],
      ['DeepLab 空洞卷积与 ASPP', '/chapter/ch4-segmentation?entry=deeplab-aspp'],
      ['星图 · DeepLab', '/chapter/ch4-segmentation?entry=deeplab-aspp'],
      ['YOLOv2 改进：Darknet-19 与先验框聚类', '/chapter/ch5-detection?entry=yolov2-anchor'],
      ['星图 · YOLOv2', '/chapter/ch5-detection?entry=yolov2-anchor'],
      ['LBP 局部二值模式人脸识别', '/chapter/ch6-recognition?entry=lbp-face'],
      ['星图 · LBP 人脸', '/chapter/ch6-recognition?entry=lbp-face'],
      ['ArcFace 加性角度间隔损失', '/chapter/ch6-recognition?entry=arcface-margin'],
      ['星图 · ArcFace', '/chapter/ch6-recognition?entry=arcface-margin'],
      ['实战 · 摄像头实时多目标跟踪', '/chapter/ch7-tracking?entry=live-mot'],
      ['I3D 3D 卷积视频动作识别', '/chapter/ch8-action?entry=i3d-action'],
      ['实战 · 摄像头实时骨骼动作识别', '/chapter/ch8-action?entry=live-action'],
    ];
    for (const [name, href] of entries) {
      expect(screen.getByRole('link', { name }).getAttribute('href')).toBe(href);
    }
  });

  it('CH4 U-Net 切换尺寸、选层、改变通道、模拟全背景并直达 DeepLab', async () => {
    mockLabEnvironment();
    window.history.replaceState(null, '', '/#/chapter/ch4-segmentation?entry=unet-skip');
    render(<App />);
    const click = (name: RegExp | string) => fireEvent.click(screen.getByRole('button', { name }));
    expect(await screen.findByRole('heading', { name: 'U-Net 对称编解码与通道拼接' }, { timeout: 10000 })).toBeTruthy();
    expect(screen.getAllByText('256 → 256').length).toBeGreaterThan(0);
    click(/原论文 Valid/);
    click('解码器 D1');
    expect(screen.getByText(/每边裁掉 88 px/)).toBeTruthy();
    expect(screen.getByText('388×388 × 64')).toBeTruthy();
    click(/节点 5：/);
    fireEvent.change(screen.getByRole('slider', { name: '每路特征通道 C' }), { target: { value: '3' } });
    expect(screen.getByText('512×')).toBeTruthy();
    click(/节点 6：/);
    click(/全猜背景/);
    expect(screen.getByText('98%')).toBeTruthy();
    expect(screen.getByText('1.00')).toBeTruthy();
    expect(screen.getByText(/200 个前景像素全部漏检/)).toBeTruthy();
    click(/4 分割架构对比/);
    expect(screen.getByRole('link', { name: '查看 FCN' }).getAttribute('href')).toBe('#/chapter/ch4-segmentation?entry=deconv-fcn');
    fireEvent.click(screen.getByRole('link', { name: /进入 DeepLab/ }));
    expect(window.location.hash).toBe('#/chapter/ch4-segmentation?entry=deeplab-aspp');
    expect(await screen.findByRole('heading', { name: 'DeepLab 空洞卷积与 ASPP' }, { timeout: 10000 })).toBeTruthy();
    expect(fetch).not.toHaveBeenCalled();
  }, 20000);

  it('CH4 DeepLab 四步联动覆盖网格、双边核、全局分支和计算量', async () => {
    mockLabEnvironment();
    window.history.replaceState(null, '', '/#/chapter/ch4-segmentation?entry=deeplab-aspp');
    render(<App />);
    const click = (name: RegExp | string) => fireEvent.click(screen.getByRole('button', { name }));
    const slide = (name: RegExp, value: string) => fireEvent.change(screen.getByRole('slider', { name }), { target: { value } });
    expect(await screen.findByRole('heading', { name: 'DeepLab 空洞卷积与 ASPP' }, { timeout: 10000 })).toBeTruthy();
    slide(/膨胀率/, '4');
    expect(screen.getByText('13×13')).toBeTruthy();
    click(/两层 r=/);
    expect(screen.getByText('56')).toBeTruthy();
    click('Multi-Grid [1,2,4]');
    expect(screen.getByText('225 / 225', { selector: 'dd' })).toBeTruthy();
    click(/2 输出步幅/);
    click(/OS = 8/);
    expect(screen.getByText(/4,096 个位置/)).toBeTruthy();
    const curves = () => screen.getByTestId('metric').getAttribute('data-option');
    const initial = curves();
    slide(/颜色尺度/, '0.9');
    expect(curves()).not.toBe(initial);
    const colored = curves();
    slide(/空间尺度/, '1');
    expect(curves()).not.toBe(colored);
    click(/3 ASPP 多尺度/);
    click(/v2 · ASPP-L/);
    click(/3×3 · r=24/);
    expect(screen.getByText('1 / 9')).toBeTruthy();
    click(/v3 · 5/);
    click(/Image Pooling/);
    expect(screen.getByText('全部位置')).toBeTruthy();
    click(/4 版本演进/);
    expect(screen.getByText('86.9%')).toBeTruthy();
    expect(screen.getByText('88.5%', { selector: 'dd' })).toBeTruthy();
    slide(/输出通道/, '1024');
    expect(screen.getByText('88.8%', { selector: 'dd' })).toBeTruthy();
    expect(fetch).not.toHaveBeenCalled();
  }, 20000);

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

  it('CH5 直达 YOLOv2，四步联动并保持离线', async () => {
    mockLabEnvironment();
    window.history.replaceState(null, '', '/#/chapter/ch5-detection?entry=yolov2-anchor');
    render(<App />);
    expect(await screen.findByRole('heading', { name: 'YOLOv2 改进：Darknet-19 与先验框聚类' }, { timeout: 10000 })).toBeTruthy();
    expect(screen.getByRole('tab', { name: /YOLOv2/, selected: true })).toBeTruthy();
    const adjust = (name: string, value: string) =>
      fireEvent.change(screen.getByRole('slider', { name }), { target: { value } });
    const jump = (node: number) => fireEvent.click(screen.getByRole('button', { name: new RegExp('节点 ' + node + '：') }));
    expect(screen.getByText('13 × 13 × 5 = 845 个候选框')).toBeTruthy();
    adjust('输入分辨率', '608');
    expect(screen.getByText('19 × 19 × 5 = 1805 个候选框')).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: '浅层像素 15' }));
    expect(screen.getByText('(3, 3) → (1, 1) · 通道槽 3')).toBeTruthy();
    jump(4);
    expect(screen.getByText('STEP 2/4')).toBeTruthy();
    const before = screen.getByText(/^平均 IoU = /).textContent;
    fireEvent.click(screen.getByRole('button', { name: '欧氏距离' }));
    expect(screen.getByText(/^平均 IoU = /).textContent).not.toBe(before);
    adjust('聚类数 K', '12');
    adjust('迭代回放', '0');
    expect(screen.getByText('回放中')).toBeTruthy();
    jump(6);
    expect(screen.getByText('STEP 3/4')).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: /测试极端值/ }));
    adjust('ty', '-4');
    expect(screen.getByText('σ = (0.971, 0.018)')).toBeTruthy();
    expect(screen.getByText('线性中心越界，Sigmoid 留在格内')).toBeTruthy();
    jump(8);
    expect(screen.getByText('STEP 4/4')).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: '选择第四根柱' }));
    expect(screen.getByText('净变化 -0.3 个 mAP 点')).toBeTruthy();
    expect(screen.getByRole('link', { name: 'YOLOv1' }).getAttribute('href')).toBe('#/chapter/ch5-detection?entry=yolov1-decode');
    expect(screen.getByRole('link', { name: 'YOLOv3' }).getAttribute('href')).toBe('#/chapter/ch5-detection?entry=yolov3-nms');
    expect(document.body.textContent).not.toContain('.pdf');
    expect(fetch).not.toHaveBeenCalled();
  }, 15000);

  it('CH6 对齐图不可用时 LBP 使用校准图，分块设置沿用到三种距离判决', async () => {
    mockLabEnvironment();
    window.history.replaceState(null, '', '/#/chapter/ch6-recognition?entry=lbp-face');
    render(<App />);
    expect(await screen.findByRole('heading', { name: 'LBP 局部二值模式人脸识别' }, { timeout: 10000 })).toBeTruthy();
    const tabs = within(screen.getByRole('tablist', { name: '实验算法切换' }));
    expect(tabs.getAllByRole('tab').map(t => t.textContent?.replace(/^\d+/, '').trim()))
      .toEqual(['RetinaFace', 'LBP 人脸', 'FaceNet', 'ArcFace', '在线实战']);
    expect(await screen.findByText(/真实对齐脸 0\/5/)).toBeTruthy();
    const click = (name: RegExp | string) => fireEvent.click(screen.getByRole('button', { name }));
    click(/节点 3：/);
    expect(screen.getByText(/中心 \(36, 40\)/)).toBeTruthy();
    fireEvent.change(screen.getByRole('slider', { name: '像素 x' }), { target: { value: '0' } });
    expect(screen.getByText(/中心 \(0, 40\)/)).toBeTruthy();
    click(/节点 5：/);
    expect(screen.getByText('8 × 8 × 59 = 3776')).toBeTruthy();
    click('完整 256 桶');
    expect(screen.getByText('8 × 8 × 256 = 16384')).toBeTruthy();
    click('6×6');
    click(/节点 6：/);
    expect(screen.getByText(/6×6 网格 · 256 桶 · 9216 维/)).toBeTruthy();
    for (const name of ['卡方距离 χ²', '欧氏距离', '直方图交集']) {
      click(name);
      expect(within(screen.getByRole('table')).getAllByRole('button')).toHaveLength(25);
    }
    fireEvent.change(screen.getByRole('slider', { name: '拒识阈值 τ' }), { target: { value: '0' } });
    expect(screen.getByText('D ≥ τ，拒识')).toBeTruthy();
    expect(document.body.textContent).not.toContain('.pdf');
  }, 15000);

  it('CH6 ArcFace 调节间隔和尺度，比较四种损失并回放聚类', async () => {
    mockLabEnvironment();
    window.history.replaceState(null, '', '/#/chapter/ch6-recognition?entry=arcface-margin');
    render(<App />);
    expect(await screen.findByRole('heading', { name: 'ArcFace 加性角度间隔损失' }, { timeout: 10000 })).toBeTruthy();
    const adjust = (name: string, value: string) =>
      fireEvent.change(screen.getByRole('slider', { name }), { target: { value } });
    const jump = (n: number) => fireEvent.click(screen.getByRole('button', { name: new RegExp('节点 ' + n + '：') }));
    expect(screen.getByText('空带合计 57.3°')).toBeTruthy();
    jump(4);
    adjust('角度间隔 m', '0');
    expect(screen.getByText('空带合计 0.0°')).toBeTruthy();
    adjust('角度间隔 m', '0.7');
    adjust('样本夹角 θ₁', '170');
    expect(screen.getByText(/超过 π，使用单调延拓/)).toBeTruthy();
    jump(5);
    expect(screen.getByText('空带合计 80.2°')).toBeTruthy();
    const loss = () => screen.getAllByTestId('metric')[1].getAttribute('data-option');
    const before = loss();
    adjust('缩放因子 s', '64');
    expect(loss()).not.toEqual(before);
    jump(6);
    adjust('训练迭代', '20');
    expect(screen.getByRole('button', { name: '重新播放' })).toBeTruthy();
    expect(screen.getByText('第 20 步 · ArcFace')).toBeTruthy();
    expect(document.body.textContent).not.toContain('.pdf');
    expect(fetch).not.toHaveBeenCalled();
  }, 15000);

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
      'U-Net 对称编解码与通道拼接', 'DeepLab 空洞卷积与 ASPP',
    ]],
    ['ch6-recognition', [
      'RetinaFace 检测与 5 点对齐', 'LBP 局部二值模式人脸识别', 'FaceNet 128D 嵌入与阈值拒识',
      'ArcFace 加性角度间隔损失', '在线人脸识别实战（选做）',
    ]],
    ['ch5-detection', [
      'Viola–Jones 积分图与级联', 'HOG + SVM 车辆滑窗检测', 'Faster R-CNN 两阶段检测',
      'Mask R-CNN 实例分割', 'YOLOv1 网格解码解剖台（选做）', 'YOLOv2 改进：Darknet-19 与先验框聚类', 'YOLOv3 特征网格与实时 NMS',
    ]],
  ])('%s 按讲解顺序排列实验，并默认打开第一节', async (chapter, titles) => {
    mockLabEnvironment();
    window.history.replaceState(null, '', `/#/chapter/${chapter}`);
    render(<App />);

    const tabs = within(await screen.findByRole('tablist', { name: '实验算法切换' }));
    expect(tabs.getAllByRole('tab').map((tab) => tab.getAttribute('title'))).toEqual(titles);
    if (chapter === 'ch4-segmentation') {
      expect(tabs.getAllByRole('tab').map(tab => tab.textContent?.replace(/^\d+/, '').trim()))
        .toEqual(['Canny', 'Mean Shift', 'SLIC', 'FCN', 'U-Net', 'DeepLab']);
    }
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

