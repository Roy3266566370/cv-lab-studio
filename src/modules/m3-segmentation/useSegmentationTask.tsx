import { useEffect, useState } from 'react';

type Task<T> = (signal: AbortSignal) => Promise<T>;

export function useSegmentationTask<T>(task: Task<T> | null) {
  const [attempt, setAttempt] = useState(0);
  const [outcome, setOutcome] = useState<{ task: Task<T>; result?: T; error?: string }>();
  useEffect(() => {
    if (!task) return;
    const controller = new AbortController();
    const { signal } = controller;
    const timer = window.setTimeout(async () => {
      try {
        const result = await task(signal);
        if (!signal.aborted) setOutcome({ task, result });
      } catch (err) {
        if (!signal.aborted) setOutcome({ task, error: err instanceof Error ? err.message : '计算失败' });
      }
    }, 45);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [task, attempt]);

  const current = outcome?.task === task ? outcome : undefined;
  const error = current?.error;
  const notice = error && (
    <div role="alert" className="rounded-lg border border-amber-300 bg-amber-50 p-3 text-xs text-amber-950">
      分割失败，当前显示输入图像。{error}
      <button type="button" className="ml-2 cursor-pointer font-bold underline"
        onClick={() => { setOutcome(undefined); setAttempt(n => n + 1); }}>重新计算</button>
    </div>
  );
  return { result: current?.result, error, notice };
}
