# 新增课程上机模块标准接入指南（3 步零耦合扩展）

CV-Lab Studio 采用**声明式注册中心（`src/core/registry.ts`）+ 统一算法解剖台组件（`AlgorithmWorkbench`）**设计。后续新增第 7 次上机（例如：光流目标跟踪、张正友相机标定、双目立体匹配等）无需改动路由、顶栏或首页代码，只需按以下 3 步接入：

---

## 第 1 步：准备轻量化静态资产（可选，针对 L3 回放层）

如果新实验包含离线训练好的结果或测试序列图：

1. 在 `public/data/` 下创建子目录，例如 `public/data/m7-tracking/`（或在 `scripts/export_lab_assets.py` 中补充导出逻辑）。
2. 图像长边建议压缩至 `≤ 720px`，检测框坐标统一归一化为 `[x1, y1, x2, y2]`（`box_xyxy`）。
3. 在前端组件中通过 `loadJsonAsset` 或 `loadImageAsImageData`（位于 `src/core/assetLoader.ts`）按需读取。

---

## 第 2 步：编写算法过程解剖台组件

在 `src/modules/` 下新建目录与组件，例如 `src/modules/m6-extension/OpticalFlowLab.tsx`：

```tsx
import React, { useState } from 'react';
import { AlgorithmWorkbench } from '../../components/workbench/AlgorithmWorkbench';
import { CanvasViewport } from '../../components/workbench/CanvasViewport';
import { FormulaCodeCard } from '../../components/workbench/FormulaCodeCard';
import type { PipelineStep } from '../../core/types';

const STEPS: PipelineStep[] = [
  { id: 's1', title: '角点提取', summary: 'Shi-Tomasi 强角点筛选' },
  { id: 's2', title: '时空梯度', summary: '计算 Ix, Iy, It 偏导数' },
  { id: 's3', title: 'LK 光流方程', summary: '最小二乘求解局部运动矢量 (u, v)' },
];

export default function OpticalFlowLab() {
  const [step, setStep] = useState(0);
  return (
    <AlgorithmWorkbench
      title="Lucas-Kanade 稀疏光流追踪"
      subtitle="亮度恒定假设与局部窗口最小二乘运动估计"
      engine="L1"
      steps={STEPS}
      currentStep={step}
      onStepChange={setStep}
      stageSlot={
        <CanvasViewport defaultDarkSlot={true}>
          <canvas width={420} height={280} />
        </CanvasViewport>
      }
      inspectorSlot={
        <FormulaCodeCard
          title="光流基本约束方程"
          formula="I_x · u + I_y · v + I_t = 0"
        />
      }
    />
  );
}
```

---

## 第 3 步：在 `src/core/registry.ts` 注册

打开 `src/core/registry.ts`，在 `m6-extension` 的 `labs` 数组追加一项（或新增 `m7-*` 模块项）：

```ts
const OpticalFlowLab = lazy(() => import('../modules/m6-extension/OpticalFlowLab'));
```

保存后：
- 首页知识图谱卡片自动更新标签与入口；
- 顶部导航栏与模块内部胶囊 Tab 自动挂载懒加载路由；
- 步骤快捷键（`← / → / Space`）自动生效。
