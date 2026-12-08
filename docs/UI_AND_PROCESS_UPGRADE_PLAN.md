# CV-Lab Studio 排版重构与算法过程展示深化改造方案

> **适用对象**：本方案面向接手执行的开发 Agent，提供可直接落地的架构设计、文件改动清单、组件接口契约、分阶段实施步骤与验收标准。
>
> **核心目标**：
> 1. **排版瘦身与视觉平衡**：消除“顶部五层套娃”与“左侧空旷、右侧千像素瀑布流”的失衡布局，让核心视觉画布稳居首屏 C 位。
> 2. **公式与版式质感升级**：引入 KaTeX 真数学排版，优化字号层级与留白，减少嵌套细边框视觉噪音。
> 3. **算法过程具象化**：从“右侧纯文字数字演算”升级为“画布上直接可见的过程”——包含**真实缩略图分镜条、前后步骤联动对比、8× 像素放大镜、画布矢量标注（IoU 交并集/梯度法向/关键点轨迹）、一键经典预设与宏/微观两层播放分离**。

---

## 0. 项目上下文与执行护栏（必读）

- **技术栈**：React 19 + TypeScript 5.7 + Vite 6 + Tailwind CSS v4 (`@tailwindcss/vite`) + ECharts 5.6 + Lucide React + Vitest 3。
- **核心设计语言**：保持现有 `Spectral Glass`（镜头镀膜浅色底 + 可切换光学暗室观察窗）配色与语义色变量（见 `src/styles/tokens.css`）：
  - `--sem-inlier: #059669`（内点/保留）
  - `--sem-outlier: #E11D48`（外点/抑制）
  - `--sem-anchor: #D97706`（锚框/候选/虚拟边界）
  - `--sem-mask: #7C3AED`（掩码/关键点）
- **严格护栏**：
  1. **向后兼容优先**：全站 16 个模块中有 15 个复用 `AlgorithmWorkbench`。对公共组件的改造必须通过**可选 Props 渐进增强**，严禁破坏尚未迁移模块的编译与运行。
  2. **按 Phase 提交与验证**：每个 Phase 完成后必须执行 `npm run build`（含 `tsc -b`）与 `npm run test`，全部通过后再进入下一 Phase。
  3. **中文规范**：新增代码注释、UI 文案、预设说明统一使用自然流畅的简体中文；标识符保持规范英文命名。
  4. **纯前端静态约束**：不引入任何后端服务依赖，保持 `vite preview` 纯静态离线可运行。

---

## Phase 1：公共工作台排版重构与视觉减负（全站 15 个实验立即受益）

> **目标**：把顶部压缩释放 150–200px 空间；左侧舞台 `sticky` 锁定；右侧改为「常驻控制 + Tab 切换」；升级 KaTeX 数学公式渲染；修正首页信息。

### T1.1 合并顶部冗余层级（释放首屏高度）

**涉及文件**：
- `src/pages/ModulePage.tsx`
- `src/components/workbench/AlgorithmWorkbench.tsx`
- `src/components/workbench/CanvasViewport.tsx`

**具体改动**：
1. **`ModulePage.tsx` 顶栏瘦身**：
   - 将当前占用两行的模块标题卡片（含长描述 `mod.description`）压缩为**紧凑单行导航条**（`py-2 px-4`）：
     - 左侧：返回按钮 + `M01 · CH1–2` 微徽章 + 模块名 `mod.title`；将 `mod.description` 改为 hover tooltip 或可点击的 `Info` 图标悬浮气泡，不再常驻占高。
     - 右侧：模块内子实验切换胶囊 Tab（保留 `role="tablist"` 与 URL `?lab=` 同步逻辑）。
2. **`AlgorithmWorkbench.tsx` 标题行瘦身**：
   - 将实验标题、引擎徽章（`L1 / L2 / L3`）、`toolbarExtra`（如样图选择器）合并在同一紧凑工具条中；`subtitle` 改为单行截断或在 `?` 说明按钮内展开完整描述。
   - 步骤摘要条（`STEP x/N`）与 `PipelineStepper` 视觉上融为一体，高度更紧凑，右侧键盘快捷键提示改为轻量浅灰角标，避免换行撑高。
3. **`CanvasViewport.tsx` 去掉独立状态顶栏**：
   - 移除原本占据 40px 高度的“光学暗室观察窗 / 清透浅色画布”顶部文字条。
   - 将「暗室/浅色切换按钮」与 `topRightExtra` 改为**悬浮在画布视口右上角的半透明毛玻璃紧凑工具栏**（`absolute top-2.5 right-3 z-10`），只在 `showTopBar` 显式要求时才保留外置顶栏，默认悬浮省出整行高度。

### T1.2 解决左右高度失衡：左侧 Sticky 舞台 + 右侧 Tab 化分流

**涉及文件**：
- `src/components/workbench/AlgorithmWorkbench.tsx`
- `src/core/types.ts`

**具体改动**：
1. **布局比例与 Sticky 锁定**：
   - 主体容器保持双栏，在大屏下采用 `lg:grid-cols-[minmax(0,1.45fr)_minmax(340px,1fr)] lg:items-start`。
   - **左侧舞台列**添加 `lg:sticky lg:top-[72px]`，确保用户在右侧展开审计列表、公式或参数时，图像画布始终停留在视野内。
   - 在左侧舞台下方新增可选插槽 `stageFooterSlot?: React.ReactNode`（用于就近放置分镜缩略图条 `ProcessFlowStrip`，紧贴画布而不是沉在页面最底端）。
2. **右侧检视区渐进式 Tab 分流**（核心）：
   - 在 `AlgorithmWorkbenchProps` 中新增以下**可选 Props**（保留旧 `inspectorSlot` 作为降级兼容）：
     ```ts
     /** 常驻顶部：高频交互控件（参数滑块、一键预设、子步回放条） */
     controlsSlot?: React.ReactNode;
     /** Tab 1「过程演算」：矩阵明细、生命周期诊断、审计面板、局部指标 */
     analysisSlot?: React.ReactNode;
     /** Tab 2「公式与代码」：FormulaCodeCard、数学推导与伪代码 */
     formulaSlot?: React.ReactNode;
     /** Tab 3「原理与观察」：本步解决什么问题、调参看什么现象、结论对比 */
     insightSlot?: React.ReactNode;
     /** 左侧舞台正下方插槽（推荐放置带缩略图的 ProcessFlowStrip） */
     stageFooterSlot?: React.ReactNode;
     /** 默认激活的右侧 Tab */
     defaultInspectorTab?: 'analysis' | 'formula' | 'insight';
     ```
   - **渲染规则**：
     - 若调用方传入了 `controlsSlot` / `analysisSlot` / `formulaSlot` / `insightSlot` 任一项，则渲染新版结构：顶部常驻 `controlsSlot`，下方紧跟胶囊分段 Tab 栏（仅展示有内容的 Tab），切换展示对应面板；支持面板内独立滚动（`lg:max-h-[calc(100vh-220px)] lg:overflow-y-auto`）以维持左右视觉高度均衡。
     - 若调用方仅传入旧的 `inspectorSlot`，则完整保留原渲染方式，确保全部 15 个模块零报错平滑过渡。

### T1.3 引入 KaTeX 真数学公式排版

**涉及文件**：
- `package.json`（安装 `katex` 与 `@types/katex`）
- `src/main.tsx`（引入 `katex/dist/katex.min.css`）
- 新建 `src/components/workbench/MathFormula.tsx`
- `src/components/workbench/FormulaCodeCard.tsx`

**具体改动**：
1. 安装依赖：`npm install katex && npm install -D @types/katex`。
2. 新建 `MathFormula.tsx` 组件：
   - Props：`tex: string; displayMode?: boolean; className?: string`。
   - **兼容转换层（关键）**：现有 15 个模块的 `formulaLatex` 大多是混合 Unicode 字符串（例如 `'Out(x, y) = (1 / Z) · Σ_u Σ_v K(u, v) · I(x + u, y + v)'`、`'M = √(G_x² + G_y²)'`、`'X ∈ [0, 1]^{28×28×1}'`）。在传入 `katex.renderToString` 前，先经过轻量规范化函数 `normalizeFormulaToLatex(raw: string)`：
     - 将常见 Unicode 数学符号安全映射为标准 LaTeX（如 `Σ` → `\sum`, `√(` → `\sqrt{`, `∈` → `\in`, `ℝ` → `\mathbb{R}`, `≤` → `\le`, `≥` → `\ge`, `≠` → `\neq`, `≈` → `\approx`, `×` → `\times`, `·` → `\cdot`, `±` → `\pm`, `²` → `^2`, `ᵀ` → `^\top`, `‖` → `\|`, `→` → `\rightarrow`, `⇒` → `\Rightarrow`, `∧` → `\wedge`, `∀` → `\forall`, `∃` → `\exists`, `⌊` → `\lfloor`, `⌋` → `\rfloor`, `σ/θ/α/λ/τ/ε/μ/π/∇/∂` → 对应希腊字母与算子命令）。
     - `katex.renderToString(tex, { throwOnError: false, strict: 'ignore', displayMode })`；若出现异常则静默降级为美观的等宽公式块，绝不白屏。
3. 改造 `FormulaCodeCard.tsx`：
   - 主公式区使用 `<MathFormula tex={formula} displayMode />`，支持居中排印与横向自适应缩放，不再强制 `11.5px` 单行等宽硬挤。
   - 提升卡片内文字可读性：描述文字至少 `text-xs`（12px）至 `text-[13px]`，伪代码行高放宽至 `leading-6`，高亮行增加左侧 2px 指示条。

### T1.4 全局版式呼吸感与首页信息修正

**涉及文件**：
- `src/styles/tokens.css`
- `src/styles/global.css`
- `src/pages/HomeAtlas.tsx`

**具体改动**：
1. **字号与层级梳理**：减少页面中 `9.5px / 10px` 极小字号的使用，普通辅助标签不低于 `11px`，正文与解释不低于 `12px`；减弱次级面板的边框对比度（去掉“卡片里套面板、面板里再套白框”的三层硬边框，改用浅色背景块分区）。
2. **`HomeAtlas.tsx` 修正与减负**：
   - 将硬编码的 `'13 个交互式算法实验室'` 改为动态计算：`MODULE_REGISTRY.filter(m => !m.isExtension).reduce((sum, m) => sum + m.labs.length, 0)`（当前为 15 个）。
   - 模块卡片网格统一子实验列表高度或使用折叠/紧凑布局，保证 3 列卡片底边视觉齐平。
   - 将底部的整行「全站统一 CV 视觉语义色规范」改为紧凑折叠条或右上角「图例」Popover，减少首页干扰信息。

### Phase 1 验收标准
- [ ] `npm run build` 与 `npm run test` 零错误通过。
- [ ] 在 `1280×720` 与 `1440×900` 视口下，进入任意实验页无需滚动即可完整看到主画布。
- [ ] `FormulaCodeCard` 所有现有 15 个模块的公式均正确渲染为 KaTeX 排版，无报错或乱码。
- [ ] `HomeAtlas` 实验室数量与 `MODULE_REGISTRY` 一致。

---

## Phase 2：通用“过程可视化”基础设施建设

> **目标**：打造 4 项可全站复用的过程展示基础设施，把“算的过程”从右边小字真正搬到舞台上。

### T2.1 真实缩略图分镜带（Filmstrip）与缩略图工具

**涉及文件**：
- 新建 `src/core/thumbUtils.ts`
- `src/components/workbench/ProcessFlowStrip.tsx`

**具体改动**：
1. 新建 `src/core/thumbUtils.ts`：
   - 提供 `rgbaToThumbDataUrl(rgba: Uint8ClampedArray, w: number, h: number, maxW = 96): string` 与 `imageDataToThumbDataUrl(img: ImageData, maxW = 96): string`。
   - 内部复用单个离屏 `<canvas>` 缩放绘制并导出轻量 `image/jpeg`（quality `0.78`）或 `image/png` DataURL，配合 `useMemo` 避免频繁 GC。
2. 升级 `ProcessFlowStrip.tsx`：
   - 新增 `compact?: boolean`（适配放在 `stageFooterSlot` 画布正下方）。
   - 当节点提供 `thumbnailUrl` 或 `previewNode` 时，将其作为卡片视觉主体（`w-full h-[52px]` 宽画幅预览窗），叠加步骤编号角标与维度/指标徽章；点击即切换步骤，形成类似视频剪辑软件的“图像演变分镜胶片带”。

### T2.2 前后步骤对比视图组件（`CompareStage`）

**涉及文件**：
- 新建 `src/components/workbench/CompareStage.tsx`

**设计规格**：
- Props：
  ```ts
  export type StageViewMode = 'single' | 'side-by-side' | 'overlay';

  export interface CompareStageProps {
    beforeImageData?: ImageData | null;
    afterImageData?: ImageData | null;
    beforeLabel?: string;
    afterLabel?: string;
    mode: StageViewMode;
    onModeChange: (mode: StageViewMode) => void;
    /** 单图模式下渲染原有自定义画布（保留点击选点、矢量叠加等全部交互） */
    singleSlot: React.ReactNode;
    /** 原图叠层透明度（0~1） */
    overlayAlpha?: number;
    onOverlayAlphaChange?: (alpha: number) => void;
  }
  ```
- **核心交互（`side-by-side` 模式）**：
  - 左右并排绘制 `beforeImageData` 与 `afterImageData`。
  - **同步十字准星探针**：鼠标在任意一侧画布移动时，两侧画布在同一 `(x, y)` 处同步绘制细十字线，并在下方浮出差值对比徽章：`XY(140, 110) · 前: Gray 142 → 后: Gray 128 (Δ -14)`，让去噪/边缘/增强效果一目了然。
- **核心交互（`overlay` 模式）**：
  - 底层绘制原图/上一步，顶层按 `overlayAlpha`（带迷你滑块 0%–100%）叠加当前步骤输出，适合边缘、超像素边界、分割掩码与原图对齐检查。

### T2.3 通用 8× 像素放大镜（`PixelLoupe`）与一键实验预设条（`ScenarioPresetBar`）

**涉及文件**：
- 新建 `src/components/workbench/PixelLoupe.tsx`
- 新建 `src/components/workbench/ScenarioPresetBar.tsx`

**具体改动**：
1. **`PixelLoupe.tsx`**：
   - 接收 `imageData: ImageData`、`centerX: number`、`centerY: number`、`gridSize?: 5 | 7`（默认 `5`，展示 `5×5` 像素邻域）、可选 `cellOverlay?: (dx: number, dy: number, x: number, y: number) => { text?: string; borderColor?: string; highlight?: boolean }`、可选 `vectorAngleRad?: number`（用于绘制梯度法向箭头）。
   - 在一个紧凑的 `168×168`（或自适应）卡片/画布角标内，用 Canvas 清晰绘制放大后的像素块、白/黑自适应像素数值文字、中心高亮框和可选方向矢量。
2. **`ScenarioPresetBar.tsx`**：
   - Props：
     ```ts
     export interface ScenarioPreset {
       id: string;
       label: string;
       badge?: string;
       /** 点击后向观众展示的一句现象观察提示 */
       observation: string;
       onApply: () => void;
     }
     ```
   - 渲染一行轻巧的「一键示范预设」胶囊按钮；选中某个预设后，下方以浅蓝/琥珀信息条高亮展示 `observation`（例如：“已切换至低阈值模式：观察到背景孤立弱边缘显著增加，噪点开始连通成伪轮廓”）。

### T2.4 统一“宏观自动导览”与“微观子步推演”两层播放语义

**涉及文件**：
- `src/components/workbench/PipelineStepper.tsx`
- `src/components/workbench/AlgorithmWorkbench.tsx`
- `src/core/types.ts`

**具体改动**：
1. 在 `PipelineStep` 类型中新增可选教学引导字段（向后兼容）：
   ```ts
   /** 导览模式下展示的通俗观察要点："本步看什么" */
   takeaway?: string;
   /** 这一步解决什么问题 */
   problemSolved?: string;
   /** 本步输入→输出简要说明 */
   ioSummary?: string;
   ```
2. 在 `AlgorithmWorkbench.tsx` 中新增可选 `enableMacroTour?: boolean`（默认支持一键「自动导览」按钮或复用顶栏播放按钮）：
   - 开启自动导览时，按 `2600ms / speed` 自动从 `Step 0 → Step N-1` 顺序推进，并在画布上方显示精炼的「导览字幕条」（优先展示 `activeStep.takeaway ?? activeStep.summary`）。
   - 明确约定：**顶部工具栏负责“跨步骤宏观导览”**；**右侧/画布内的 `SubStepScrubber` 专门负责“单步内部的微观迭代推演”**（如 RANSAC 轮次、NMS 轮次、K-Means 两拍、Canny BFS 扩散），两者状态独立不互相打架。

### Phase 2 验收标准
- [ ] 新增组件 `MathFormula`、`CompareStage`、`PixelLoupe`、`ScenarioPresetBar`、`thumbUtils` 均导出完整 TypeScript 类型，且为 `thumbUtils` 编写 Vitest 单元测试。
- [ ] `npm run build` 与 `npm run test` 全部通过。

---

## Phase 3：6 个核心答辩实验模块深度改造（标杆落地）

> **目标**：优先将最具代表性的 6 个核心实验全面迁入新版工作台（Tab 分流 + 左侧分镜缩略图 + 画布过程可视化 + 一键实验预设），形成极高完成度的演示标杆。

### T3.1 空间滤波与卷积显微镜 (`src/modules/m1-basics-features/ConvolutionMicroscopeLab.tsx`)
1. **排版迁移**：拆分为 `controlsSlot`（算子选择、阈值、预设条、滑窗推演条）、`analysisSlot`（3×3 / 5×5 像素×核=乘积阵）、`formulaSlot`（KaTeX 公式 + 实时代入 + 伪代码）、`insightSlot`（平滑/锐化/边缘算子对比说明）。
2. **分镜缩略图**：在 `stageFooterSlot` 传入 `ProcessFlowStrip`（`compact`），用 `rgbaToThumbDataUrl` 实时生成 4 步真实缩略图：`灰度输入 → 滑窗滤波响应 → 有符号梯度 Gx/Gy → 阈值二值边缘`。
3. **画布增强**：
   - 接入 `CompareStage`（单图 / 左右对比灰度原图 vs 当前结果 / 边缘叠回原图）。
   - 接入 `PixelLoupe`（悬停或锁定卷积中心时，画布右下角实时显示 8× 像素放大镜，标出当前核覆盖的 `3×3` 或 `5×5` 区域数值与边界虚拟复制格子）。
4. **一键预设**：
   - `Sobel 边缘锐提取`（`step=3, gradOp='sobel', edgeThreshold=55`）
   - `5×5 高斯强降噪`（`step=1, kernelId='gaussian5'`）
   - `Laplacian 细节锐化`（`step=1, kernelId='sharpen'`）

### T3.2 SIFT 特征与全景拼接 (`src/modules/m1-basics-features/SiftStitchLab.tsx`)
1. **排版迁移**：迁入右侧 Tab 分流，把 `AuditFilterPanel`（Lowe Ratio 审计列表）与 RANSAC 迭代诊断归入 `analysisSlot`，把公式与伪代码归入 `formulaSlot`。
2. **分镜缩略图**：在 `stageFooterSlot` 展示 5 步真实图像缩略图（直接复用 `public/data/m1-stitch/` 下的 `sift_kp_img1.png`、`sift_good_matches.png`、`sift_inlier_matches.png`、`sift_overlap_vis.png`、`sift_panorama.png`）。
3. **画布增强**：
   - RANSAC 步骤（`step === 3`）在画布上用**醒目金色大圆点 + 序号 1~4** 标出当前轮次随机抽取的 4 个求解单应矩阵的样本点，并绘制选中样本点的重投影目标点与误差红/绿短线段。
   - Ratio 步骤（`step === 2`）在 `analysisSlot` 新增轻量 SVG 曲线：横轴为 `τ_ratio ∈ [0.45, 0.95]`，纵轴展示保留匹配数与 RANSAC 内点率，当前阈值以竖线实时联动。
4. **一键预设**：
   - `严格筛选 τ=0.55（高纯度少点）`
   - `经典标准 τ=0.75（平衡推荐）`
   - `宽松筛选 τ=0.90（观察误匹配干扰）`

### T3.3 Canny 5 步解剖 & SLIC 超像素 (`src/modules/m3-segmentation/CannySlicLab.tsx`)
1. **排版迁移**：迁入右侧 Tab 分流；拆分单像素 5 步数值追踪（`analysisSlot`）、公式与 BFS 伪代码（`formulaSlot`）、双阈值/紧密度原理总结（`insightSlot`）。
2. **分镜缩略图**：在 `stageFooterSlot` 实时生成 Canny 5 步真实缩略图（`灰度 → 高斯平滑 → 梯度方向色图 → NMS 脊线 → 三色滞后边缘`）。
3. **画布增强**：
   - 接入 `CompareStage`：支持**上一步 vs 本步左右对比**（例如 Step 1 对比灰度 vs 高斯去噪，Step 3 对比粗梯度 vs NMS 细化脊线，Step 4 对比 NMS vs 双阈值结果）及**边缘叠回原图**模式。
   - NMS 步骤（`step === 3`）接入 `PixelLoupe`：以 `probePos` 为中心放大 5×5 邻域，画出**梯度法向方向箭头**并高亮被比较的两个邻居 `p⁺` 与 `p⁻`，把数值直接画在放大格里，直观说明为何保留或被抑平。
4. **一键预设**：
   - Canny：`标准均衡 (σ=1.2, 26/68)` / `低阈值噪点爆发 (σ=0.8, 10/25)` / `强模糊边缘偏移 (σ=2.6, 30/75)`
   - SLIC：`紧凑轮廓贴合 (K=100, M=10)` / `均衡超像素 (K=80, M=22)` / `规整网格偏好 (K=60, M=40)`

### T3.4 YOLOv3 网格与实时 NMS (`src/modules/m4-detection/YoloLab.tsx`)
1. **修正播放行为**：移除原代码中播放时用 `Math.sin(t)` 来回晃动 `iouThresh` 的非常规逻辑；顶部播放改为标准**宏观 4 步导览**，NMS 步骤内通过 `SubStepScrubber` 独立控制逐轮回放。
2. **排版迁移**：迁入右侧 Tab 分流（顶部常驻网格尺寸/Confidence/IoU 滑块 + 一键预设 + NMS 逐轮回放；Tab 1 候选框生命周期与 `AuditFilterPanel`；Tab 2 公式/IoU 实时代入/伪代码；Tab 3 单阶段检测要点）。
3. **画布增强**：
   - 当选中任意候选框且存在比较对象（`selectedIouBreakdown` 非空）时，**直接在画布上绘制两框的交集半透明高亮阴影（Intersection）与并集虚线外框（Union）**，并在交集中心标注 `IoU = 0.xx`，把公式真正画到图上。
   - 当处于网格步骤或选中框时，高亮该目标中心落入的 Grid Cell，并用矢量箭头标出网格左上角 `(c_x, c_y)` 到目标中心 `(b_x, b_y)` 的偏移。
4. **一键预设**：
   - `宽松阈值 τ=0.75（观察重叠冗余框）`
   - `标准配置 (Conf=0.45, τ=0.45)`
   - `过严阈值 τ=0.20（观察相邻车辆被误杀）`

### T3.5 转置卷积与 FCN 跳跃连接 (`src/modules/m3-segmentation/DeconvFcnLab.tsx`)
1. **排版迁移**：迁入右侧 Tab 分流，将 `ProcessFlowStrip` 移至 `stageFooterSlot` 并填入真实 Rider 实验缩略图（`input / fcn32 / fcn16 / fcn8`）。
2. **核心过程深化（Rider 局部 4× 放大五宫格对比）**：
   - 在 Step 2（`rider-compare`）支持在骑手图上点击任意细节位置（提供快捷定位按钮：`车轮辐条` / `头盔轮廓` / `人物腿部`），在舞台下方或并列区弹出 **5 格同步 4× 局部放大对比卡**：`原图 | Ground Truth | FCN-32s | FCN-16s | FCN-8s`，并用定量说明指出浅层 `Pool4/Pool3` 跳跃连接如何恢复细长结构边界。

### T3.6 RetinaFace + FaceNet 人脸识别流水线 (`src/modules/m5-recognition/FaceRecognitionLab.tsx`)
1. **排版迁移**：迁入右侧 Tab 分流，将 `ProcessFlowStrip` 移至 `stageFooterSlot` 并接入人脸原图/裁剪/对齐缩略图。
2. **画布增强**：
   - 仿射对齐步骤（`step === 1`）在画布上清晰绘制 **5 关键点（左眼、右眼、鼻尖、左嘴角、右嘴角）从源坐标到 160×160 标准模板坐标的彩色位移轨迹虚线与箭头**，拖动 `alignProgress` 滑块或播放时，点沿轨迹平滑对齐，直观呈现相似变换的旋转+缩放+平移效果。
3. **一键门禁预设**：
   - `宽松门禁 τ=1.25（易把陌生人误识为目标）`
   - `推荐阈值 τ=0.95（准确识别并拒识他人）`
   - `严苛门禁 τ=0.65（可能将本人侧脸误拒）`

### Phase 3 验收标准
- [ ] 上述 6 个核心实验全部完成新版工作台迁移，左右栏高度视觉均衡，无需反复上下翻找对比。
- [ ] 每个实验均具备真实缩略图分镜条、至少 1 项画布级过程可视化增强（放大镜 / 左右对比 / 交并集或关键点矢量标注 / 局部五宫格）以及 3 个可点击的一键示范预设。
- [ ] `npm run build` 与 `npm run test` 全部通过。

---

## Phase 4：全站剩余模块统一收口与端到端回归验收

> **目标**：让全站其余模块也保持统一的高水准排版风格，消除割裂感，并完成全面测试。

### T4.1 剩余实验模块统一迁移至新版布局
依次将以下模块迁移至 `AlgorithmWorkbench` 的 Tab 分流槽位，并将 `ProcessFlowStrip` 移至 `stageFooterSlot`：
- `src/modules/m1-basics-features/AffinePixelLab.tsx`（补充 3 步缩略图 + 仿射前后左右对比 + 一键预设如“旋转+错切对比”）
- `src/modules/m2-classification/BovwLab.tsx`（K-Means 两拍归属/移动轨迹与词频直方图归入 `analysisSlot`）
- `src/modules/m2-classification/LeNetStudioLab.tsx`（保留 6/16 通道交互特征图在主舞台，右侧精简为 Tab 分流）
- `src/modules/m2-classification/CifarBoardLab.tsx`（优化残差块对比图与 200 轮曲线布局，精简右侧堆叠）
- `src/modules/m3-segmentation/MeanShiftLab.tsx`（补齐 2D 散点核密度漂移预设：小带宽过分割 vs 大带宽合并）
- `src/modules/m4-detection/ClassicDetectLab.tsx`（积分图 4 角点演算与级联漏斗归入 Tab 分流）
- `src/modules/m4-detection/RcnnLab.tsx`（在 RoI Align 步骤增加 `RoI Pooling vs RoI Align` 采样偏移红箭头可视化对比）
- `src/modules/m4-detection/YoloV1Lab.tsx`（7×7×15 张量解剖与 NMS 审计归入 Tab 分流）
- `src/modules/m5-recognition/FaceLiveSystemLab.tsx`（对齐紧凑顶栏间距与字号规范，保持实时摄像头/底库功能不变）

### T4.2 端到端回归与视觉检查清单
- [ ] **类型与构建**：执行 `npm run build`（`tsc -b && vite build`），确保 0 error。
- [ ] **单元测试**：执行 `npm run test`（`vitest run`），确保全部既有测试 + 新增测试 100% 通过。
- [ ] **逐页无报错巡检**：启动 `npm run dev` 或 `npm run preview`，依次访问首页及全部 15 个实验模块，检查浏览器控制台无未捕获异常、无图片/JSON 404。
- [ ] **响应式与视口验证**：在 `1440×900`、`1280×720` 及移动端窄屏下抽查关键页面：
  - 首屏无需滚动即可看见主画布；
  - 滚动右侧分析区时左侧画布保持 `sticky` 锁定；
  - KaTeX 公式无溢出截断；
  - 暗室观察窗与纯浅色画布两种模式下文字、标尺、放大镜与矢量标注均有足够对比度。

---

## 附：推荐执行节奏与汇报约定（给执行 Agent）

1. **严格按 `Phase 1 → Phase 2 → Phase 3 → Phase 4` 顺序推进**，不要一次性跨多个阶段大改导致难以排错。
2. 每完成一个 Phase：
   - 运行 `npm run build` 和 `npm run test`；
   - 简要汇报该阶段改动的文件清单、验证结果以及页面视觉变化点，再继续下一个 Phase。
3. 如在某模块遇到静态数据格式限制（例如某 L3 资产无某中间图），优先通过离屏 Canvas 处理原图实时生成缩略图或采用矢量叠层，不得伪造不真实的实验评估指标数值。
