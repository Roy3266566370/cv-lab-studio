# M02–M06 全站分镜胶片带独立步骤补齐与实体/抽象展示改造方案

> **适用范围**：`M02`（图像分类）、`M03`（语义分割）、`M04`（目标检测）、`M05`（人脸识别）、`M06`（视频姿态与跟踪）共 17 个实验室 + 通用组件 `ProcessFlowStrip.tsx`  
> **核心原则**：消除所有「分镜格数与步骤数不对齐」「某些分镜格永远无法高亮」「未绑定 `onStepSelect` 导致点击无反应」的问题；按每格算法本质分别补齐**实体展示（真实画布/叠加态）**或**抽象状态展示（张量块/神经元热力矩阵/向量条/直方图）**，做到全站 20 个实验室每一格分镜**点哪格、亮哪格、看哪格**。  
> **技术约束**：保持 Spectral Glass 视觉体系与 `src/styles/tokens.css` 变量；零新增第三方依赖（全部用纯 TypeScript / Canvas / SVG / 现有组件实现）；新增注释使用简体中文。

---

## 一、M02–M06 全量 17 个实验室现状统计

| 模块 | 实验室文件 | 现有步骤数 | 分镜格数 | 当前状态 | 是否需改 | 改造方式 |
| :--- | :--- | :---: | :---: | :--- | :---: | :--- |
| **M02** | `BovwLab.tsx` | 4 | 4 | 已 1:1 对齐 | 否 | 保持原样 |
| **M02** | `LeNetStudioLab.tsx` | 4 | **8** | `currentStep` 跳格，`Pool1/Pool2/FC1/FC2` 永不亮；`fc1/fc2` 已算未画 | **必改（Batch A）** | 新增 `activeLayerIdx (0~7)` 双向联动 + 补齐 4 个缺失层实体/抽象图 |
| **M02** | `CifarBoardLab.tsx` | 3 | **8** | **无 `onStepSelect`**，点击无反应；5 格永不亮 | **必改（Batch A）** | 绑定 `selectedLayerIdx (0~7)` + 补齐 ResNet-18 逐层抽象张量剖面 |
| **M03** | `DeconvFcnLab.tsx` | 3+变体 | 4 | 4 格已分别绑定 `input/fcn32/fcn16/fcn8` | 否 | 保持原样 |
| **M03** | `CannySlicLab.tsx` | Canny 5 / SLIC 3 | Canny 5 / **SLIC 4** | Canny 已 5:5；**SLIC 第 3 格「质心重算」永不亮** | **必改（Batch A）** | SLIC 扩为 4 步 4:4 对齐，补齐质心位移矢量实体+收敛抽象态 |
| **M03** | `MeanShiftLab.tsx` | 3 | **4** | `currentStep` 仅亮 0/2，`step=2` 时竟为 `-1` 全灭 | **必改（Batch A）** | 扩为 4 步 4:4 对齐，拆分「带宽搜索」单点圆与「5D 分割」独立格 |
| **M04** | `RcnnLab.tsx` | 5 | 5 | 已 5:5 严格对齐 | 否 | 保持原样 |
| **M04** | `YoloV1Lab.tsx` | 5 | 5 | 已 5:5 严格对齐 | 否 | 保持原样 |
| **M04** | `YoloLab.tsx` | 4 | **5** | `currentStep={step+1}`，第 1 格「图像输入」永不亮 | **必改（Batch B）** | 扩为 5 步 5:5 对齐，补齐 `Step 0 图像输入与预处理` 实体+抽象态 |
| **M04** | `ClassicDetectLab.tsx` | VJ 2 / HOG 2 | **VJ 4 / HOG 5** | VJ 缺「灰度化/Haar」；HOG 缺「灰度化/Cell/SVM」独立步 | **必改（Batch B）** | VJ 扩为 4:4、HOG 扩为 5:5，补齐中间实体图与 36D L2 抽象对比 |
| **M05** | `FaceRecognitionLab.tsx` | 5 | 5 | 已 5:5 严格对齐 | 否 | 保持原样 |
| **M05** | `FaceLiveSystemLab.tsx` | 实时流 | **4** | **无 `onStepSelect`**，写死 `currentStep={3}` | **必改（Batch C）** | 新增 `inspectStage (0~3)` 阶段透视（检测/对齐/128D向量/完整门控） |
| **M06** | `DeepSortMotLab.tsx` | 4 | 4 | 已 4:4 严格对齐 | 否 | 保持原样 |
| **M06** | `KalmanTrackingLab.tsx` | 4 | 4 | 已 4:4 严格对齐 | 否 | 保持原样 |
| **M06** | `OpticalFlowI3dLab.tsx` | 4 | 4 | 已 4:4 严格对齐 | 否 | 保持原样 |
| **M06** | `PoseEstimationLab.tsx` | 4 | 4 | 已 4:4 严格对齐 | 否 | 保持原样 |
| **M06** | `VideoLiveSystemLab.tsx` | 实时流×2 | **5×2** | **无 `onStepSelect`**，写死 `currentStep={4}` | **必改（Batch C）** | 新增 `inspectStage (0~4)` 阶段透视（覆盖动作识别与 DeepSORT 双模式） |
| **公共** | `ProcessFlowStrip.tsx` | 通用组件 | — | 无 `onStepSelect` 时仍写死「点击任一阶段跳转」 | **必改（Batch C）** | 按 `Boolean(onStepSelect)` 动态切换提示文案与鼠标指针样式 |

> **总计需改造**：8 个实验室 + 1 个公共组件护栏；建议按 **Batch A（M02+M03）→ Batch B（M04）→ Batch C（M05+M06+公共）** 分三批执行与回归测试，确保每批改动可控、零回归。

---

## 二、Batch A：M02（图像分类）+ M03（语义分割）改造细则

### A1. `src/modules/m2-classification/LeNetStudioLab.tsx`（8 层实时张量全亮）

- **现状核查**：`runLeNetForward(activeGrid28, weights)` 返回的 `LeNetForwardResult`（见 `src/core/algorithms/lenetInference.ts` 第 41–54 行）**已经实时计算出全部 8 层真实数据**：`input28x28`、`conv1[6][28][28]`、`pool1[6][14][14]`、`conv2[16][10][10]`、`pool2[16][5][5]`、`fc1[120]`、`fc2[84]`、`logits[10]`、`probs[10]`。但旧代码将 `ProcessFlowStrip` 的 8 格粗暴压缩映射到 4 个 `step`，导致 `Pool1 / Pool2 / FC1 / FC2` 永不高亮，`fc1` 与 `fc2` 从未展示。
- **状态联动方案（不膨胀顶部 4 步，实现分镜 8:8 精细联动）**：
  - 保留顶部 `STEPS` 4 个宏观步骤（便于导览），新增状态 `activeLayerIdx: number`（范围 `0..7`，默认 `1` 对应 `Conv1`）。
  - 双向同步函数：
    - 点击顶部宏观步骤 `handleMacroStepChange(s)`：`setStep(s)`，同时 `setActiveLayerIdx([0, 1, 3, 7][s] ?? 0)`；
    - 点击底部 8 格分镜 `handleLayerSelect(layerIdx)`：`setActiveLayerIdx(layerIdx)`，同时 `setStep([0, 1, 1, 2, 2, 3, 3, 3][layerIdx] ?? 0)`；
    - `ProcessFlowStrip` 改为 `currentStep={activeLayerIdx}`、`onStepSelect={handleLayerSelect}`。
- **8 格独立舞台展示规范**：
  1. `activeLayerIdx === 0`（输入 `1×28×28`）：**实体** — 质心对齐 28×28 输入张量（已有，保持）。
  2. `activeLayerIdx === 1`（Conv1 `6×28×28`）：**实体** — 重点高亮放大展示 6 张 28×28 卷积特征图（`sizePx={58}`）+ 输入感受野反投（已有），下方以折叠/弱化参考行保留 Pool1 或只聚焦 Conv1。
  3. **`activeLayerIdx === 2`（Pool1 `6×14×14` · 新增独立聚焦）**：**实体 + 抽象** — 主舞台聚焦展示 6 张 `14×14` 平均池化图（`sizePx={62}`）+ 输入感受野反投（悬停高亮 `s2` 对应 `6×6` 感受野），并附带一条**降采样压缩抽象摘要**（`28×28×6 (4,704) → 14×14×6 (1,176)，空间压缩 75%`）。
  4. `activeLayerIdx === 3`（Conv2 `16×10×10`）：**实体** — 重点聚焦展示 16 张 10×10 特征图 + 感受野反投。
  5. **`activeLayerIdx === 4`（Pool2 `16×5×5` · 新增独立聚焦）**：**实体 + 抽象** — 主舞台聚焦展示 16 张 `5×5` 池化图（放大至 `sizePx={46}` 更清晰）+ 感受野反投（`s4` `16×16` 大视野），并在底部展示 **`16×5×5 → Flatten 400 维` 展平过渡抽象条**。
  6. **`activeLayerIdx === 5`（FC1 `400 → 120` · 新增实时抽象状态展示）**：**抽象状态** — 直接渲染 `inference.fc1` 的 **120 个真实 `tanh` 神经元**为 **`12×10` 双极热力矩阵**（正激活用棱镜青 `#06B6D4`，负抑制用玫红 `#E11D48`，悬停单格显示 `FC1[i] = ±0.xxx`），同步展示活跃神经元数（`|v| > 0.5`）、L2 模长 `‖fc1‖₂` 与 Top-5 最强响应神经元编号。手写画板每划一笔，120 个神经元色块毫秒级实时跳动！
  7. **`activeLayerIdx === 6`（FC2 `120 → 84` · 新增实时抽象状态展示）**：**抽象状态** — 直接渲染 `inference.fc2` 的 **84 个真实 `tanh` 神经元**为 **`12×7` 双极热力矩阵**，同步展示正/负激活比例、与最终预测数字 `predictedDigit` 连接权重最大的 Top-5 语义特征神经元，体现“从 400 维空间特征收敛到 84 维紧致表征”。
  8. `activeLayerIdx === 7`（Softmax `84 → 10`）：**抽象 + 消融** — 展示原有拓扑对比图（原版 LeNet vs ExtraConv）与 10 维 logits / Softmax 概率分布（已有）。

---

### A2. `src/modules/m2-classification/CifarBoardLab.tsx`（8 层 ResNet-18 可点击张量剖面）

- **现状核查**：3 个宏观步骤（残差恒等 / 200 轮曲线 / 16 样本诊断），但底部 `ProcessFlowStrip` 有 8 格网络层，未传 `onStepSelect`，点击完全失效。
- **改造设计（抽象状态展示）**：
  - 定义常量元数据表 `RESNET_LAYER_SPECS`（对应 8 格 `in / stem / r1 / r2 / r3 / r4 / gap / fc`），包含每层的：`id`、`title`、`inShape`、`outShape`、`spatialSize`（32/32/32/16/8/4/1/1）、`channels`（3/64/64/128/256/512/512/100）、`stride`、`shortcutType`（无 / 恒等 `+x` / `1×1` 投影降采样）、`paramsText`、`roleDesc`（中文一句原理作用）。
  - 新增状态 `selectedLayerIdx: number`（0..7，默认随初始 `step = 2` 设为 `7`）：
    - 点击顶部 3 步 `handleStepChange(s)` 时同步 `setSelectedLayerIdx(s === 0 ? 2 : s === 1 ? 4 : 7)`；
    - 给 `ProcessFlowStrip` 绑定 `currentStep={selectedLayerIdx}` 与 `onStepSelect={(i) => setSelectedLayerIdx(i)}`（点击任一分镜格立即高亮该格，不再无反应！）。
  - **新增「ResNet-18 选中层抽象张量剖面卡」**（放在 `controlsSlot` 顶部或紧贴 `stageSlot` 内独立子面板，始终随 `selectedLayerIdx` 实时联动）：
    - 用轻量 SVG/CSS 渲染**8 阶段张量体块缩略轮廓**（高度代表空间尺寸 `32→16→8→4→1`，宽度/色深代表通道数 `3→64→128→256→512`），当前选中的第 `selectedLayerIdx` 层高亮发光；
    - 展示选中层的精确参数：`输入 → 输出维度`、`步长与跳跃连接类型`、`参数量占比`、`本层职责说明`；
    - 当选中 `fc`（第 7 格）且存在 `selectedSample` 时，直接联动展示该测试样本的 Top-1 类别与置信度；选中 `r1~r4` 时可点击快捷按钮「切到残差块原理图」联动 `setStep(0)`。

---

### A3. `src/modules/m3-segmentation/CannySlicLab.tsx`（仅 SLIC 模式 3 步 → 4 步严格 4:4）

- **现状核查**：Canny 模式已 5:5 完整对齐无需修改；SLIC 模式 `SLIC_STEPS` 只有 3 步，而 `ProcessFlowStrip` 有 4 格（`init / assign / update / final`），第 3 格 `质心重算` 永无法独立高亮。
- **改造设计（扩为 4 步严格 4:4 对齐）**：
  - 将 `SLIC_STEPS` 扩充为 **4 步**（在原 `s-iter` 和 `s-final` 之间插入 `s-update`）：
    - `0 · s-grid`：均匀网格种子初始化（实体：原图 + `S×S` 均匀网格与初始种子点）
    - `1 · s-iter`：2S×2S 局部聚类分配（实体：高亮单个聚焦种子的 `2S×2S` 搜索框与像素归属着色）
    - **`2 · s-update`（新增独立步骤 · 质心重算与位移收敛）**：
      - **实体展示（主画布）**：基于 `slicState` 的 `labels` 计算每个超像素簇的当前几何质心 `(cx, cy)` 与对应初始网格中心 `(gx, gy)`；在低透明度超像素底图上绘制**初始网格点（浅灰空心圆）→ 当前新质心（亮青实心点）的位移箭头/连线**，肉眼可见每个种子向同色物体内部收敛的过程！
      - **抽象状态展示（右侧面板）**：展示全图 `count` 个种子的**平均质心位移 `Δ̄` (px)**、**最大位移种子**、以及**位移分布摘要条**，配合已有 `slicIter` 滑块，拖动迭代次数可直观观察质心位移逐步趋稳。
    - `3 · s-final`：超像素轮廓贴合（原 `step=2` 逻辑完整顺延至 `step=3`）。
  - `ProcessFlowStrip`（SLIC 分支）改为：`currentStep={safeStep}`、`onStepSelect={setStep}`（彻底移除原来的 `safeStep === 0 ? 0 : safeStep === 1 ? 1 : 3` 跳格逻辑）。
  - 顺延检查：将 SLIC 渲染逻辑中所有原 `safeStep === 2` 的轮廓分支检查更新为 `safeStep === 3`。

---

### A4. `src/modules/m3-segmentation/MeanShiftLab.tsx`（消除 `-1` 全灭，重构为 4 步 4:4 对齐）

- **现状核查**：`STEPS` 3 步（`0: 2D采样`、`1: 漂移轨迹`、`2: 5D图像分割`），但 `ProcessFlowStrip` 4 格全写的是 2D 阶段，导致 `step === 2` 时 `currentStep = -1` 整条熄灭，且 `1 带宽搜索` 和 `3 峰值收敛` 永不亮。
- **改造设计（扩为 4 步，并与 4 格分镜严格 4:4 对齐）**：
  - 将 `STEPS` 调整为 **4 步**：
    - `0 · ms-scatter-init`（`2D 采样` · 实体）：纯 2D 样本点集，支持点击画布追加样本点（原 step 0）。
    - **`1 · ms-bandwidth-search`（`带宽搜索` · 新增独立步骤 — 实体 + 抽象）**：
      - **实体展示（主画布）**：锁定当前选中种子（点击画布任意点可切换观测种子），静态展示该种子当前的**半径 `h` 带宽搜索圆**；圆内邻域点用翠绿 `#059669` 高亮、圆外点灰化半透明；画出从当前点指向圆内加权质心的**单步漂移矢量红色箭头 `m_h(x)`**。
      - **抽象状态展示（右侧面板）**：实时展示**圆内命中样本数 / 总样本数占比条**、当前坐标 `(x, y)` → 加权质心 `(x', y')`、单步漂移模长 `‖m_h(x)‖`，并代入公式卡。
    - `2 · ms-drift`（`漂移与峰值收敛` · 实体）：动态播放全部样本点的多轮漂移轨迹、收敛密度峰星标与聚类着色（原 step 1 逻辑顺延至 step 2）。
    - `3 · ms-image-seg`（`5D 图像分割` · 实体）：Web Worker 异步 5D `(x,y,R,G,B)` 图像保边分割与卷帘对比（原 step 2 逻辑顺延至 step 3）。
  - `ProcessFlowStrip` 4 格节点更新为：`0 2D 采样` → `1 带宽搜索` → `2 漂移收敛` → `3 5D 图像分割`（第 4 格给图像分割真实缩略图或 5D 色块预览），绑定 `currentStep={step}`、`onStepSelect={setStep}`！
  - 顺延检查：检查全文件 `step < 2`、`step === 1`、`step === 2` 判断（原 2D/5D 分界 `step < 2` 变为 `step < 3`，5D 模式变为 `step === 3`，播放动画作用于 `step === 2`）。

---

## 三、Batch B：M04（目标检测演进）改造细则

### B1. `src/modules/m4-detection/YoloLab.tsx`（4 步 → 5 步严格 5:5 对齐）

- **现状核查**：`STEPS` 4 步（网格/候选框/阈值初筛/NMS）vs `ProcessFlowStrip` 5 格（图像输入/网格/候选框/阈值初筛/NMS），`currentStep={step + 1}` 导致第 1 格「图像输入」永不亮、点击跳去网格划分。
- **改造设计（扩为 5 步，严格 5:5 对齐）**：
  - 在 `STEPS` 头部新增 **`Step 0 · 图像输入与多尺度特征预处理`**（`id: 'yolo-input'`）：
    - **实体展示（主画布）**：展示干净无叠框的原始输入图，角落/边缘绘制极细的输入分辨率与 Letterbox 等比缩放标注（如 `原图 W×H → Darknet-53 416×416`）。
    - **抽象状态展示（右侧面板）**：展示 **YOLO-v3 三尺度特征金字塔抽象结构卡**（`÷32 → 13×13 大目标`、`÷16 → 26×26 中目标`、`÷8 → 52×52 小目标` 三个可视化网格比例块 + 每尺度 3 Anchor 统计 + 原始候选框总数 `allDetections.length`），并向公式卡代入 `S = 416 / stride` 的特征图尺寸计算。
  - 原 `step 0 / 1 / 2 / 3` 顺延为 `1 / 2 / 3 / 4`，初始 `useState(4)`（或 `0`，保留体验连贯性可默认 `4` NMS 结果或 `0`），`ProcessFlowStrip` 改为 `currentStep={step}`、`onStepSelect={setStep}`。
  - 顺延检查：`effectiveConfThresh`（原 `step === 1` 改为 `step === 2`）、画布绘制各分支、`AuditFilterPanel`（原 `step === 3` 改为 `step === 4`）、`yoloLive` 实时代入分支全部顺延 +1。

---

### B2. `src/modules/m4-detection/ClassicDetectLab.tsx`（VJ 4:4、HOG 5:5 全独立展示）

- **现状核查**：VJ 模式 2 步 vs 4 格分镜；HOG 模式 2 步 vs 5 格分镜；点击前半段或后半段多格会跳到同一界面，多个分镜格永不高亮。
- **改造设计（严格按分镜格数拆齐：VJ 4 步、HOG 5 步）**：

1. **VJ 模式（`VJ_STEPS` 扩为 4 步，严格 4:4）**：
   - **`0 · vj-gray`（灰度化 · 新增实体 + 抽象）**：主画布显示索尔维会议合影的**纯灰度单通道亮度图**（复用 `rgbaToGrayscale`）；右侧显示通道压缩摘要（`RGB 3 通道 → 单通道亮度 I，计算量降为 1/3`）+ 16-bin 灰度直方图抽象条。
   - `1 · vj-integral`（积分图 II · 原 step 0 增强）：保留现有拖拽矩形 4 角点 `A/B/C/D` 实时 `O(1)` 求和演算，并增加一个切换开关「叠加积分图归一化伪彩热图」，让 `II(x,y)` 从左上向右下递增的累积态势直观可见。
   - **`2 · vj-haar`（Haar 特征 · 新增独立步骤 — 实体 + 抽象）**：主画布在拖拽矩形上清晰绘制**白区（正权重）与黑区（负权重）Haar 矩形模板**（支持一键切换 `水平两矩形 / 垂直两矩形 / 三矩形` 模板），右侧以柱状对比条展示 `Sum(白区)`、`Sum(黑区)` 与 `Haar 响应 = 白 − 黑`（直接复用已导入的 `computeHaarFeatureResponse`）。
   - `3 · vj-cascade`（AdaBoost 级联 · 原 step 1）：保留现有 `2→10→25` 级联淘汰漏斗与人脸绿框。

2. **HOG 模式（`HOG_STEPS` 扩为 5 步，严格 5:5）**：
   - **`0 · hog-gray`（灰度化 · 新增实体）**：主画布显示当前公路帧的**纯灰度图**（不叠检测窗与热图），保留帧号切换与基本亮度统计。
   - **`1 · hog-cell`（8×8 Cell 方向梯度 · 新增实体 + 抽象）**：主画布高亮选中区域内的 `2×2` 个 `8×8 Cell` 网格与各 Cell 主方向梯度短线（支持点击画布移动观测 Block）；右侧聚焦展示已有的 **`HogRoseChart`（9-bin 梯度方向玫瑰图）**（复用已有 `computeHogCellHistogram`）。
   - **`2 · hog-block`（Block L2 归一化 · 新增抽象状态展示）**：主画布标出当前 `16×16 Block` 框；右侧聚焦展示 **36 维 Block 特征向量 L2 归一化前后对照柱状图**（两组紧凑 36-bin 迷你柱条：`原始 36D 梯度幅值` vs `L2 归一化后 36D` + `‖v‖₂: raw → 1.000` 模长收敛条，直接复用已有 `l2NormalizeHogBlock`），直观解释为何归一化能抵抗光照变化！
   - `3 · hog-windows`（SVM 滑窗 · 原 step 0）：保留现有连续帧多尺度 SVM 命中框叠加。
   - `4 · hog-heatmap`（投票热力图 · 原 step 1）：保留现有热力图累加与 `T_heat` 阈值过滤。

3. **`ProcessFlowStrip` 统一绑定**：
   - `currentStep={step}`、`onStepSelect={(i) => { setIsPlaying(false); setStep(i); }}`（彻底移除 `mode === 'vj' ? (step === 0 ? 1 : 3) : ...` 的跳格代码）；切换 `mode`（VJ ↔ HOG）时 `setStep(0)` 防止越界。

---

## 四、Batch C：M05 & M06 实时实战阶段透视 + 公共组件护栏

### C1. `src/components/workbench/ProcessFlowStrip.tsx`（通用护栏）
- 第 61–63 行：当未传入 `onStepSelect` 时，右上角文案改为 `实时流水线概览`（仅在有 `onStepSelect` 时显示 `点击任一阶段跳转`），且按钮仅在有 `onStepSelect` 时使用 `cursor-pointer`，避免只读流水线误导用户点击。

### C2. `src/modules/m5-recognition/FaceLiveSystemLab.tsx`（4 格实时阶段透视）
- **现状核查**：底部 4 格实时流水线（`0 人脸检测 / 1 关键点对齐 / 2 ResNet-34 128D 嵌入 / 3 Top-K 闸门`）写死 `currentStep={3}` 且未传 `onStepSelect`。
- **改造设计**：
  - 新增状态 `inspectStage: 0 | 1 | 2 | 3`（默认 `3` 完整模式，同步维护 `inspectStageRef` 供实时帧回调读取），绑定给 `ProcessFlowStrip`：`currentStep={inspectStage}`、`onStepSelect={(i) => setInspectStage(i as 0 | 1 | 2 | 3)}`。
  - **4 格点击后的实时透视效果（实时推理不中断，只切换当前聚焦展示层次）**：
    - `0 · ① 人脸检测`（实体透视）：画布**仅绘制检测框 + 检测置信度 `conf`**（隐藏关键点与识别身份标签），聚焦检测器召回与阈值 `minConf`。
    - `1 · ② 关键点定位对齐`（实体透视）：画布强制显示 **68 点/5 点关键点叠加**（即便之前关了也临时高亮展示）+ 检测框，并在舞台角标或侧栏突出展示选中人脸的 **`160×160` 对齐裁剪图**。
    - `2 · ③ ResNet-34 128D 嵌入`（抽象状态透视）：在主舞台底部/右侧突出显示当前选中人脸的 **128 维 L2 归一化特征向量热力矩阵（16×8 双极色块网格，青正/玫红负）**，显示 `‖e‖₂ = 1.000` 及与底库最近匹配样本的欧氏距离/余弦相似度摘要！
    - `3 · ④ Top-K 最近邻 · τ 闸门`（完整模式，默认）：完整绘制检测框、关键点（遵循用户开关）、身份名、距离值与绿通过/红拒识胶囊。

### C3. `src/modules/m6-video-tracking/VideoLiveSystemLab.tsx`（双模式 5 格实时阶段透视）
- **现状核查**：模式 1（动作识别）与模式 2（DeepSORT）各有 5 格实时流水线，均写死 `currentStep={4}` 且未传 `onStepSelect`。
- **改造设计**：
  - 新增状态 `inspectStage: 0 | 1 | 2 | 3 | 4`（默认 `4` 完整模式，同步 `inspectStageRef.current = inspectStage` 供 `processVideoFrame` / `runStaticImageInference` 实时读取，切换 `mode` 时自动重置为 `4`）。
  - 绑定 `ProcessFlowStrip`：`currentStep={inspectStage}`、`onStepSelect={(i) => setInspectStage(i as 0 | 1 | 2 | 3 | 4)}`（静态图模式下将 `inspectStage` 加入重推理依赖数组，确保点击分镜立即重绘静态图）。
  - **模式 1（姿态与动作识别）5 格实时透视**：
    - `0 · ① 输入帧`（实体）：仅绘制纯净视频/摄像头帧 + 左上角 FPS/分辨率 HUD（不画骨骼与动作胶囊）。
    - `1 · ② MediaPipe 33 点推理`（实体）：仅绘制**原始未滤波抖动红点 + 原始淡红连线**（隐藏绿色平滑骨骼与角度胶囊），直观对比原始抖动。
    - `2 · ③ 在线卡尔曼去抖`（实体对比）：同屏强制叠加**原始抖动红点 + 绿色卡尔曼平滑骨骼 + 琥珀色外推环**（隐藏角度与动作胶囊），聚焦平滑效果与抖动降幅。
    - `3 · ④ 几何特征与滑窗投票`（实体 + 抽象）：绘制绿色平滑骨骼 + **重点高亮肘/膝角度标注与躯干基准中轴线（肩中点 ↔ 髋中点虚线）**，直观展示尺度归一化几何特征。
    - `4 · ⑤ 动作标签与计数`（完整模式，默认）：完整绘制骨骼、角度、顶部动作胶囊与计数器（完全遵循用户勾选开关）。
  - **模式 2（目标检测与 DeepSORT 跟踪）5 格实时透视**：
    - `0 · ① 输入帧`（实体）：仅绘制纯净视频帧 + HUD。
    - `1 · ② EfficientDet 检测`（实体）：仅绘制**当前帧原始检测框（白色/青色实线框 + 类别与置信度，不画 Track ID、不画尾迹、不画预测框）**，清晰展示纯检测器输出。
    - `2 · ③ 卡尔曼 Predict + 外观`（实体 + 抽象）：重点绘制**青色虚线卡尔曼预测框 + 速度矢量箭头**（弱化检测实线框），并在画布左上角 HUD 下方叠加一个迷你色条展示当前聚焦轨迹的 **64 维 RGB 外观直方图**（若已选中 `focusedTrackId` 则展示该轨迹，否则取首条 confirmed 轨迹）。
    - `3 · ④ 联合代价与匈牙利匹配`（实体 + 抽象）：画布绘制**预测框中心 → 匹配检测框中心的指派连线**（翠绿线=匹配成功，红虚线=门控拒配），同时自动切换右侧 Tab 到 `live` 突出联合代价矩阵热力图。
    - `4 · ⑤ Track ID 状态机与尾迹`（完整模式，默认）：完整绘制 confirmed 彩色框、历史尾迹、预测框（遵循开关）与 lost 红色保活框。

---

## 五、统一验收清单（每批执行完均需逐条自检）

1. **交互 1:1 验收**：
   - 所有改造后的实验室，逐一点击 `ProcessFlowStrip` 的每一格（从第 1 格点到最后一格）：
     - 被点击格立即变为蓝色激活态（绝不出现跳格、卡住或 `-1` 全灭）；
     - 主舞台画面或右侧抽象状态面板发生清晰、符合该阶段算法语义的变化；
     - 切回原有核心步骤时，原有交互（手写板、卷帘对比、滑块、播放动画、摄像头/样例视频实时推理、审计过滤面板）零回归。
2. **工程质量验收**：
   - `npm test` 全部单元测试通过（含既有 `liveVisionEngines.test.ts`、`faceSystemEngine.test.ts`、`lenetInference.test.ts` 等）；
   - `npm run build`（`tsc -b && vite build`）零报错、零类型警告通过；
   - 保持轻量性能：实时模式（`FaceLiveSystemLab`、`VideoLiveSystemLab`）在切换 `inspectStage` 时不得重建模型实例、不得重启摄像头流或清空跟踪轨迹。
