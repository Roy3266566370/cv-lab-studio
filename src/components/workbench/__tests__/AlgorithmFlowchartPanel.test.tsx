import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { AlgorithmFlowchartPanel } from '../AlgorithmFlowchartPanel';
import { PipelineStepper } from '../PipelineStepper';
import { SIFT_STITCH_FLOWCHART } from '../../../modules/m1-basics-features/siftStitchFlowchart';

afterEach(() => {
  cleanup();
  window.localStorage.removeItem('cvlab.flowchart.expanded');
});

describe('AlgorithmFlowchartPanel', () => {
  it('紧凑卡片优先使用动态画窗，菱形节点只在详情区展示静态图解', () => {
    const spec = {
      ...SIFT_STITCH_FLOWCHART,
      nodes: SIFT_STITCH_FLOWCHART.nodes.map((node) =>
        node.id === 'in' || node.id === 'ratio'
          ? { ...node, h: node.id === 'in' ? 92 : node.h, visual: { renderSvg: () => <text>静态图解</text> } }
          : node,
      ),
    };
    render(
      <AlgorithmFlowchartPanel
        spec={spec}
        currentStep={0}
        onStepChange={() => {}}
        nodeVisuals={{ in: { renderSvg: () => <text>动态覆盖</text> } }}
      />,
    );
    const input = screen.getByRole('button', { name: /节点 1：/ });
    expect(input.querySelector('svg')?.textContent).toBe('动态覆盖');
    fireEvent.click(input);
    expect(screen.getByRole('img', { name: /输入重叠双图 示例图/ }).textContent).toBe('动态覆盖');

    const decision = screen.getByRole('button', { name: /节点 6：/ });
    expect(decision.querySelector('polygon')).toBeTruthy();
    expect(decision.querySelector('svg')).toBeNull();
    fireEvent.click(decision);
    expect(screen.getByRole('img', { name: /示例图/ }).textContent).toBe('静态图解');
  });

  it('更换实验或重新挂载时记住流程图折叠偏好', () => {
    const props = { spec: SIFT_STITCH_FLOWCHART, currentStep: 0, onStepChange: vi.fn() };
    const first = render(<AlgorithmFlowchartPanel {...props} />);
    fireEvent.click(screen.getByRole('button', { name: '收起流程图' }));
    first.unmount();

    const next = render(<AlgorithmFlowchartPanel {...props} spec={{ ...props.spec, id: 'another-chart' }} />);
    expect(screen.queryByRole('group', { name: /矢量流程图/ })).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: '展开流程图与代码' }));
    next.unmount();

    render(<AlgorithmFlowchartPanel {...props} defaultExpanded={false} />);
    expect(screen.getByRole('group', { name: /矢量流程图/ })).toBeTruthy();
  });

  it('无法读取或写入本地存储时仍能折叠流程图', () => {
    const failure = () => { throw new Error('storage unavailable'); };
    const read = vi.spyOn(Storage.prototype, 'getItem').mockImplementation(failure);
    const write = vi.spyOn(Storage.prototype, 'setItem').mockImplementation(failure);
    try {
      render(<AlgorithmFlowchartPanel spec={SIFT_STITCH_FLOWCHART} currentStep={0} onStepChange={vi.fn()} />);
      fireEvent.click(screen.getByRole('button', { name: '收起流程图' }));
      expect(screen.queryByRole('group', { name: /矢量流程图/ })).toBeNull();
    } finally {
      read.mockRestore();
      write.mockRestore();
    }
  });

  it('用空格选中流程节点时不会触发沙盒播放快捷键', () => {
    const onStepChange = vi.fn();
    const onTogglePlay = vi.fn();
    render(
      <>
        <AlgorithmFlowchartPanel spec={SIFT_STITCH_FLOWCHART} currentStep={3} onStepChange={onStepChange} />
        <PipelineStepper
          steps={Array.from({ length: 5 }, (_, i) => ({ id: String(i), title: `步骤 ${i + 1}`, summary: '' }))}
          currentStep={3}
          onStepChange={onStepChange}
          onTogglePlay={onTogglePlay}
        />
      </>,
    );

    fireEvent.keyDown(screen.getByRole('button', { name: /节点 2：DoG 尺度极值/ }), { key: ' ' });
    expect(onStepChange).toHaveBeenCalledExactlyOnceWith(0);
    expect(onTogglePlay).not.toHaveBeenCalled();

    expect(fireEvent.keyDown(screen.getByRole('button', { name: '收起流程图' }), { key: ' ' })).toBe(true);
    expect(onTogglePlay).not.toHaveBeenCalled();
    fireEvent.keyDown(window, { key: ' ' });
    expect(onTogglePlay).toHaveBeenCalledOnce();
  });

  it('切换流程图时重置同名节点，保留面板的展开状态', () => {
    const onStepChange = vi.fn();
    const { rerender } = render(
      <AlgorithmFlowchartPanel spec={SIFT_STITCH_FLOWCHART} currentStep={3} onStepChange={onStepChange} />,
    );
    fireEvent.click(screen.getByRole('button', { name: /节点 8：/ }));
    const nextSpec = {
      ...SIFT_STITCH_FLOWCHART,
      id: 'another-mode',
      title: '另一种模式',
      nodes: SIFT_STITCH_FLOWCHART.nodes.map((node) =>
        node.id === 'sample' ? { ...node, label: '同名旧节点' } : node,
      ),
    };
    rerender(<AlgorithmFlowchartPanel spec={nextSpec} currentStep={3} onStepChange={onStepChange} />);

    expect(screen.getByText('重投影误差投票', { selector: 'h3' })).toBeTruthy();
    expect(onStepChange).not.toHaveBeenCalled();
  });

  it('展示从输入到输出的全部 15 个节点，并在点击节点时切换关键代码与同步沙盒步骤', () => {
    const onStepChange = vi.fn();
    render(
      <AlgorithmFlowchartPanel
        spec={SIFT_STITCH_FLOWCHART}
        currentStep={3}
        onStepChange={onStepChange}
        liveMetrics={{ ratio: 'τ=0.75', vote: '47内点' }}
      />,
    );

    // 默认聚焦当前步骤（STEP 4: RANSAC）的核心节点
    expect(screen.getByText('重投影误差投票', { selector: 'h3' })).toBeTruthy();
    expect(screen.getByText(/实时：47内点/)).toBeTruthy();

    // 点击节点 2（DoG 尺度极值，属于 stepIndex 0），应同步触发 onStepChange(0) 并更新代码
    fireEvent.click(screen.getByRole('button', { name: /节点 2：DoG 尺度极值/ }));
    expect(onStepChange).toHaveBeenCalledWith(0);
    expect(screen.getByText('DoG 尺度极值', { selector: 'h3' })).toBeTruthy();
    expect(screen.getAllByText(/GaussianBlur/).length).toBeGreaterThan(0);

    // 切换为 TS 实算代码
    fireEvent.click(screen.getByRole('button', { name: 'TS 实算' }));
    expect(screen.getAllByText(/gaussianBlurSeparable/).length).toBeGreaterThan(0);

    // 收起后再展开
    fireEvent.click(screen.getByRole('button', { name: /收起流程图/ }));
    expect(screen.queryByRole('group', { name: /矢量流程图/ })).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: /展开流程图与代码/ }));
    expect(screen.getByRole('group', { name: /矢量流程图/ })).toBeTruthy();
  });
});
