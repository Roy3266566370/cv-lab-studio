import { Component, type ReactNode } from 'react';
import { Link } from 'react-router-dom';

interface Props {
  children: ReactNode;
  experiment?: string;
}

export class RenderErrorBoundary extends Component<Props, { failed: boolean }> {
  state = { failed: false };

  static getDerivedStateFromError() {
    return { failed: true };
  }

  render() {
    if (!this.state.failed) return this.props.children;
    const { experiment } = this.props;
    return (
      <section role="alert" className="spectral-card flex min-h-[280px] flex-col items-center justify-center gap-4 p-6 text-center">
        <h2 className="text-lg font-bold">{experiment ? `「${experiment}」运行出错` : '页面加载失败'}</h2>
        <p className="text-sm text-slate-600">
          {experiment ? '可以重置当前实验或切换到其他实验。重置会清除当前实验的输入和参数。' : '请刷新页面重试，或返回首页。'}
        </p>
        <div className="flex gap-3 text-sm">
          <button type="button" className="cursor-pointer rounded-lg bg-indigo-600 px-4 py-2 text-white"
            onClick={() => experiment ? this.setState({ failed: false }) : window.location.reload()}>
            {experiment ? '重置当前实验' : '刷新页面'}
          </button>
          <Link to="/" className="rounded-lg border border-indigo-300 px-4 py-2 text-indigo-700">返回首页</Link>
        </div>
      </section>
    );
  }
}
