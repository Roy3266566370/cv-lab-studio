# M01（图像基础与特征拼接）分镜胶片带独立步骤补齐与实体/抽象展示改造方案

> **适用范围**：`src/modules/m1-basics-features/` 下全部 3 个交互实验室  
> **改造目标**：消除“分镜格数与实际步骤不对齐 / 点击无独立展示画面”的问题，为每一个缺失独立视图的分镜补齐**实体展示（主舞台画布）**与**抽象状态展示（张量/直方图/数值解剖）**，实现 **分镜胶片带与演示步骤 100% 严格 1:1 联动（点哪格、亮哪格、看哪格）**。  
> **约束说明**：不破坏现有视觉设计体系（Spectral Glass 浅色玻璃 + 外浅内暗观察窗 + `tokens.css` 语义色），全部采用纯前端 TypeScript / Canvas / SVG 实现，不引入新第三方依赖。

---

## 一、M01 全量现状统计

| 实验室文件 | 实验名称 | 现有 `STEPS` 数 | `ProcessFlowStrip` 分镜数 | 当前映射状态 | 诊断结论 |
| :--- | :--- | :---: | :---: | :--- | :--- |
| `src/modules/m1-basics-features/AffinePixelLab.tsx` | 像素探针与仿射变换沙盒 | **3 步** (`0~2`) | **4 格** (`0~3`) | `currentStep={[1,2,3][step]}`<br>`onStepSelect={(i)=>setStep([0,0,1,2][i])}` | **缺失独立步骤（必改）**：第 1 格「原图采样」没有独立步骤，无法被高亮激活，点击后与第 2 格同样跳入「通道/伽马」 |
| `src/modules/m1-basics-features/ConvolutionMicroscopeLab.tsx` | 空间滤波与边缘算子 · 卷积显微镜 | **4 步** (`0~3`) | **4 格** (`0~3`) | `currentStep={step}`<br>`onStepSelect={(i)=>setStep(i)}` | **已 1:1 对齐，但有 2 处展示瑕疵（建议同步补齐）**：① Step 0 缺少专属 RGB→灰度抽象状态展示，且误展示仅在 Step 1 生效的卷积核选择器；② Step 2 分镜 `outputLabel` 错误引用了 Step 1 的 `inspection.normalizedValue` |
| `src/modules/m1-basics-features/SiftStitchLab.tsx` | SIFT 关键点匹配与全景拼接 | **5 步** (`0~4`) | **5 格** (`0~4`) | `currentStep={step}`<br>`onStepSelect={(i)=>setStep(i)}` | **已 5:5 严格对齐（无需改动）**：DoG → 关键点主方向 → Ratio 匹配 → RANSAC 投票 → 羽化卷帘均有独立实体展示，可作为对齐基准参考 |

---

## 二、任务 1（核心必做）：`AffinePixelLab.tsx` 补齐「原图采样」独立步骤

**目标文件**：`src/modules/m1-basics-features/AffinePixelLab.tsx`

### 2.1 步骤表升级（3 步 → 4 步，严格 4:4 对齐）

将 `STEPS` 扩充为 4 项，并与底部 4 格 `ProcessFlowStrip` 严格一一对应：

| 新 `step` 索引 | 分镜节点 `id` / 标题 | 展示类型 | 说明 |
| :---: | :--- | :--- | :--- |
| **`0`（新增）** | `sample` · 原图采样 | **实体展示 + 抽象状态展示** | **本次新增独立步骤**：原图 RGB 像素采样与三维张量结构解剖 |
| `1`（原 `0`） | `channel` · 通道/伽马 | 实体展示 | 通道拆解与幂律伽马映射（原逻辑完整保留） |
| `2`（原 `1`） | `affine` · 仿射逆映射 | 实体展示 + 数学代入 | 2×3 仿射矩阵联动 + 逆向双线性探针（原逻辑完整保留） |
| `3`（原 `2`） | `blend` · Alpha 融合 | 实体展示 + 卷帘对比 | 双图加权线性融合与卷帘对比（原逻辑完整保留） |

> **默认初始步骤**：建议将 `useState(0)` 保持从 `step = 0` 启动（让用户进页即看到第 1 格「原图采样」亮起，从源头开始完整体验 4 步流水线）。

### 2.2 新增 `Step 0 · 原图采样与像素张量` 具体展示设计

1. **`STEPS[0]` 元数据定义**：
   - `id`: `'raw-sample'`
   - `title`: `'原图采样与像素张量'`
   - `summary`: `'将光学成像离散化为 H×W×3 的 uint8 像素张量，点击画布任意像素可实时探查 RGB 三通道分量与 3×3 局部采样邻域'`
   - `formulaTitle`: `'三维离散图像张量与像素采样'`
   - `formulaLatex`: `'I \\in \\{0, 1, \\dots, 255\\}^{H \\times W \\times 3} , \\quad I(x, y) = [R, G, B]^\\top'`
   - `pseudoCode`:
     - `'tensor = decodeRgbaImage(src)  // Shape: H × W × 3'`
     - `'[R, G, B] = tensor[y][x]       // uint8 ∈ [0, 255]'`
     - `'norm = [R/255, G/255, B/255]   // 归一化浮点分量'`
     - `'Y = 0.299*R + 0.587*G + 0.114*B // 感知亮度'`
   - `highlightLines`: `[0, 1]`

2. **主舞台（实体展示）**：
   - `outputImageData` 在 `step === 0` 时直接返回原始 `srcImg`（不做通道掩码或伽马修改）。
   - 维护一个采样点状态 `sampleProbe`（默认落在图像中心 `{ x: Math.floor(srcImg.width / 2), y: Math.floor(srcImg.height / 2) }`，切样本图时同步重置到新图中心；在 `step === 0` 时点击主画布即可更新 `sampleProbe`）。
   - 在 `canvasRef` 绘制 `step === 0` 叠加层：
     - 在 `sampleProbe` 处绘制细致的**光学十字准星** + 围绕它的 **3×3 局部采样高亮框**（使用青色 `#06B6D4` / 靛紫 `#4F46E5` 随 `darkSlot` 适配）；
     - 在准星旁叠加紧凑的像素坐标与 RGB 浮标，例如 `(190,190) RGB(224,136,121)`（注意自动防越界贴边偏移）。
   - 播放动画联动：当 `step === 0 && isPlaying` 时，让 `sampleProbe` 沿一条平滑轨迹（如李萨如/水平往返扫描）在图内缓慢移动，实时驱动画布准星与右侧抽象面板跳动。

3. **右侧控制与演算区（抽象状态展示）**：
   在 `controlsSlot` 中新增 `{step === 0 && (...)}` 专属面板，包含以下 3 块直观、低噪音的抽象状态可视化：
   - **① 图像张量摘要卡**：
     - 以等宽数字卡片展示：`张量维度 H×W×3`、`总像素数`、`通道位深 uint8 (0~255)`，以及当前图像 `R / G / B` 三通道均值（用红/绿/蓝语义微色条呈现）。
   - **② RGB 三通道亮度分布直方图（纯轻量 SVG，16~32 bins）**：
     - 统计 `srcImg` 的 R、G、B 通道直方图（`useMemo` 随 `srcImg` 计算，零性能负担），用 3 条半透明折线/面积路径叠加渲染在紧凑 SVG（约 `280×96`）中，并在直方图上用竖线标出当前 `sampleProbe` 像素的 R / G / B 所处位置！
   - **③ 当前采样点 `3×3` 局部像素矩阵 + 分量分解**：
     - 展示以 `sampleProbe` 为中心的 **3×3 真实色块网格**（每格按真实 `rgb(r,g,b)` 着色，中心格高亮描边，悬停 `title` 显示完整 RGB），右侧/下方列出中心像素的 `R / G / B` 原始值、归一化 `[0,1]` 进度条与 `Y` 感知亮度值。
   - **快捷采样预设**：提供 2~3 个快捷按钮（如「采样中心点」「采样最亮像素」「采样最暗像素」），一键跳转准星观察极端亮度区域。

4. **公式卡 `liveSubstitution` 联动**：
   - `step === 0` 时，向 `FormulaCodeCard` 传入当前采样点的实时代入：
     - `label`: `采样像素 (x, y) 实时张量读数`
     - `expression`: `I(x, y) = [R, G, B] → norm [r, g, b]`
     - `result`: `亮度 Y = xx.x / 255`
     - `verdict`: 根据亮度给出简短判定（如偏暗区域 / 中间调 / 高光区域）。

5. **全文件索引顺延核查清单（防回归必检）**：
   因为原 `step 0 / 1 / 2` 全部顺延为 `1 / 2 / 3`，必须逐处检查并更新：
   - [ ] `ProcessFlowStrip`：`currentStep={step}`、`onStepSelect={handleStepChange}`（彻底移除原来的 `[1, 2, 3][step]` 与 `[0, 0, 1, 2][i]` 硬编码偏移）
   - [ ] 统一抽离 `handleStepChange(i: number)`：同时传给 `AlgorithmWorkbench.onStepChange` 和 `ProcessFlowStrip.onStepSelect`，在 `i !== 2` 时清空 `probePixel`
   - [ ] 播放动画 `useEffect`：`step === 0`（游走采样点）、`step === 1`（扫描 `gamma`）、`step === 2`（扫描 `angleDeg / scale`）、`step === 3`（扫描 `alpha`）
   - [ ] `affineTrace`：`step !== 2 || !probePixel`
   - [ ] `outputImageData`：`step === 0` 原图、`step === 1` 通道/伽马、`step === 2` 仿射、`step === 3` Alpha 融合
   - [ ] 主画布 `useEffect` 叠加：`step === 0` 绘采样准星；`step === 2` 绘仿射逆映射 2×2 邻域
   - [ ] `handleCanvasClick`：`step === 0` 更新 `sampleProbe`；`step === 2` 更新 `probePixel`
   - [ ] `topRightExtra` 与 `SplitCompare` 卷帘开关：`step === 3`
   - [ ] `controlsSlot`：`step === 0` 张量与采样面板、`step === 1` 通道/伽马、`step === 2` 仿射矩阵 + `ScenarioPresetBar`、`step === 3` Alpha 融合
   - [ ] `CompareStage`：`step === 0` 时 `beforeLabel="原图 RGB"`、`afterLabel="原图采样探针"`（保持单画布模式体验流畅）

---

## 三、任务 2（M01 质量补齐）：`ConvolutionMicroscopeLab.tsx` 补齐 Step 0 抽象状态与修正 Step 2 分镜指标

**目标文件**：`src/modules/m1-basics-features/ConvolutionMicroscopeLab.tsx`

### 3.1 补齐 `Step 0 · 原图与灰度采样` 专属抽象状态展示（消除无效控件）
- **现状问题**：`step === 0` 时主画布只渲染 `grayField`（完全不使用卷积核 `preset`），但右侧 `controlsSlot` 在 `step < 2` 时就显示「空间卷积核选择（3×3 / 5×5）」，用户在 Step 0 切换高斯/拉普拉斯/锐化时主画布无任何变化，容易误以为交互失效。
- **改造内容**：
  1. 将「空间卷积核选择」收紧为仅在 **`step === 1`** 显示（`step === 1 ? 卷积核选择 : step >= 2 ? 梯度算子 : Step 0 专属面板`）。
  2. 为 **`step === 0`** 新增**「RGB → 灰度亮度场采样分解」抽象状态卡**：
     - 读取 `srcImg.data` 在当前 `focusPt (cx, cy)` 处的原始 `R、G、B` 分量；
     - 用三条直观权重贡献条展示 `0.299 × R`、`0.587 × G`、`0.114 × B` 如何相加合成最终灰度值 `Gray(cx, cy)`；
     - 附带一个紧凑的 **16-bin 灰度亮度分布直方图（纯 SVG）**，高亮当前 `focusPt` 亮度所落的柱体，同时展示全图亮度均值与标准差（对比度）。
  3. 在 `step === 0` 的 `FormulaCodeCard` `liveSubstitution` 中，将当前 `(cx, cy)` 的 `R / G / B → Gray` 计算过程实时代入公式卡。

### 3.2 修正 `ProcessFlowStrip` 第 3 格（有符号梯度）`outputLabel` 错位
- **现状问题**：`ConvolutionMicroscopeLab.tsx` 第 473–478 行中，节点 `grad`（`有符号梯度 Gx/Gy`）的 `outputLabel` 错误写了 `` `÷${preset.divisor}=${inspection.normalizedValue}` ``（这是 Step 1 卷积核的值，与 Step 2 梯度算子无关）。
- **修正方案**：改为直接读取 `focusPt` 处的真实梯度分量：
  - `const focusGradVal = Math.round((gradView === 'gx' ? gradFields.gx : gradFields.gy)[focusPt.y * srcImg.width + focusPt.x] ?? 0);`
  - `outputLabel: `${gradView.toUpperCase()}=${focusGradVal >= 0 ? '+' : ''}${focusGradVal}``

---

## 四、任务 3：`SiftStitchLab.tsx` 核查确认

- `src/modules/m1-basics-features/SiftStitchLab.tsx` 已有 5 个独立步骤与 5 格缩略图分镜严格 1:1 映射，**本次无需改动**，保持原样即可。

---

## 五、验收标准（执行 Agent 完成前必须自检）

1. **交互对齐验收**：
   - 打开 `M01 · 像素探针与仿射变换沙盒`：分镜胶片带共 4 格，**依次点击 1 / 2 / 3 / 4 格，对应格立即蓝色高亮**，顶部步骤条同步切换，且 4 步的主画布与右侧控制区各不相同；
   - 在 Step 1（索引 0「原图采样」）点击主画布任意像素，准星与 3×3 框即时跟随，右侧 RGB 直方图标记线、3×3 色块矩阵与公式实时代入同步更新；点击「播放」可自动游走采样；
   - 在 Step 2/3/4 中，通道/伽马、仿射逆映射点击取点、Alpha 融合与卷帘对比功能 100% 正常无错位。
   - 打开 `M01 · 空间滤波与边缘算子（卷积显微镜）`：Step 1（索引 0「灰度输入」）右侧显示 RGB→灰度加权分解与亮度直方图，点击画布焦点实时刷新；第 3 格分镜显示真实的 `Gx / Gy` 梯度值；切换 Step 2/3/4 原有卷积滑窗与边缘阈值功能正常。
2. **代码与工程验收**：
   - 仅修改 `src/modules/m1-basics-features/AffinePixelLab.tsx` 与 `src/modules/m1-basics-features/ConvolutionMicroscopeLab.tsx`（如需抽纯统计函数，可放在 `src/core/algorithms/imageOps.ts` 并补充单元测试）；
   - 新增/修改代码注释使用简体中文，保持原有 CSS 变量与视觉风格；
   - 运行 `npm test` 全部通过；
   - 运行 `npm run build`（`tsc -b && vite build`）零错误通过。
