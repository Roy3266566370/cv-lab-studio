# CV-Lab Studio 实施方案：全站 31 张流程图升级为「论文级 2.5D 立体纯矢量图解流」

> **文档用途**：本方案面向执行 Agent，指导将已在 **CH2 · 灰度与 RGB 通道映射** 验证通过的 **论文 Figure 1 级 2.5D 立体纯矢量图解 + 下标题** 风格，系统性推广至全站其余 **30 张流程图（覆盖 CH2–CH8 全部算法页面）**。  
> **已验证视觉样板（必须严格对齐画风）**：
> - 2.5D 图元与节点视觉样板：`src/modules/m1-basics-features/rgbGammaVisuals.tsx`
> - 流程图布局引擎：`src/components/workbench/flowchartLayout.ts`
> - 流程图渲染与详情联动：`src/components/workbench/AlgorithmFlowchartPanel.tsx`
> - 全站流程图汇总与几何测试：`src/modules/allFlowcharts.ts`、`src/components/workbench/__tests__/allFlowcharts.test.ts`

---

## 1. 视觉规范与画风铁律（全站 100% 统一）

用户已明确拍板 **2.5D 立体纯矢量学术图解风格**，执行 Agent 必须严守以下美学标准：

1. **纯矢量、不贴真实照片**：不调用 Canvas 生成样图缩略图，不嵌入杂乱实拍照片，所有节点均采用清爽、轻盈、几何精准的 2.5D 等轴测/斜投影矢量图。
2. **浅色透明学术纸感**：画窗底色为纯净白色/极淡靛青玻璃底（`#FFFFFF` / `#F8FAFF`），**禁止使用大面积黑底（`#0F172A`）仪表盘**；使用柔和半透明语义色填充（`fillOpacity: 0.16–0.28`）、清晰描边（`strokeWidth: 1.2–1.8`）和极浅灰色椭圆底影（`#94A3B8`, `opacity 0.16`），与全站 Spectral Glass 浅色主题浑然一体。
3. **统一 2.5D 视角语言**：所有竖直平面/特征图统一采用向右上方轻微倾斜的 **CS231n / CVPR 立体薄片投影**（左下角 `(x, y)`，右上偏移 `dy ≈ 8–11px`），并配极简等宽维度标注（`H`、`W`、`C`、`T`、`K`、`N`、`3×3`、`128D`）。
4. **节点上画窗 + 下标题**：统一使用 `viewBox="0 0 216 80"` 画窗；点击节点时，下方详情区左侧自动复用同一张 2.5D 矢量图作为大号图解（无需重复绘制两套）。
5. **条件分支（菱形 `dec`）保持轻盈**：菱形节点在流程图里继续保持清晰的菱形判断外形（避免被塞爆），但在点击选中后，可在下方详情区左侧展示该判断节点的 2.5D 阈值/门控示意图（如 `d₁/d₂ < τ`、`IoU > τ`、`d < τ`）。

---

## 2. Stage 0：基础设施升级与 2.5D 通用图元库建设（先搭积木）

### 2.1 升级 `AlgorithmFlowchartPanel.tsx`（支持节点静态 `visual` + 动态覆盖 + 紧凑卡片）
1. 在 `FlowchartNodeSpec` 中新增可选字段 `visual?: FlowNodeVisual;`（同步透传到 `FlowchartNodeDraft`）。
2. 渲染节点时视觉查找优先级：`const visual = nodeVisuals?.[node.id] ?? node.visual;`
   - **好处**：绝大部分纯原理 2.5D 图解直接作为静态视觉配置绑定在流程图数据上，**无需在每个 `*Lab.tsx` 里写重复胶水代码**；需要跟随滑块微动效的页面（如 `rgb-gamma` 的 γ 曲线与通道上浮）仍可通过 `nodeVisuals` 动态覆盖！
3. 放宽卡片渲染高度门限：将 `hasVisualCard` 判断从 `node.h >= 96` 调整为 `node.h >= 84`，并在紧凑卡片（`node.h < 108`）下将内边距与标题条压缩为 `pad = 6`、`titleStrip = 26`、`fontSize = 11.2`，确保 5–6 列密集流程图同样清晰不裁切。
4. 在下方详情区，**即使 `selectedNode.kind === 'dec'`（菱形节点）**，只要存在 `selectedVisual` 就在左侧渲染放大图解框，让条件判断步骤也同样有图可看。

### 2.2 升级 `flowchartLayout.ts`（支持 `visualCards: true | 'compact'`）
针对不同节点密度的流程图提供两档自动布局，保证 `allFlowcharts.test.ts` 的**零重叠、不出界、箭头不穿框** 100% 通过：

| 档位 | 适用场景 | `viewBoxWidth` | 单卡尺寸 (`w × h`) | 行中心 `rowCenters` 与 `viewBoxHeight` | `halfClearance` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `visualCards: true` | 每行 ≤ 4 节点（6–8 节点图） | `940` | 非菱形：`196–236 × 122`<br>菱形：`134–160 × 72` | 1 行：`[76]` / `152`<br>2 行：`[76, 250]` / `326`<br>3 行：`[72, 236, 400]` / `476` | `74` |
| `visualCards: 'compact'` | 每行 5–6 节点（9–15 节点图） | `1040` | 非菱形：`148–178 × 92`<br>菱形：`120–144 × 62` | 2 行：`[62, 206]` / `270`<br>3 行：`[58, 192, 326]` / `388` | `58` |

> **关键排布建议**：对于原本 2 行里某一行塞了 6–7 个节点的复杂算法（如 `CONV`、`MEANSHIFT`、`YOLO3`、`YOLO1`、`FACE_LIVE`），开启 `visualCards: 'compact'` 时优先拆成 **3 行 × 4–5 个节点**，单卡宽度就能稳定在 `175–195px`，2.5D 图形极其舒展！  
> **特例 `SIFT_STITCH_FLOWCHART`（手写坐标 15 节点）**：可直接迁移到 `defineFlowchart({ visualCards: 'compact', rows: [5, 5, 5], ... })` 或按 `1040 × 392` 手调 3 行 × 5 卡坐标，保留 RANSAC 虚线循环框与循环回边。

### 2.3 建设共享 2.5D 图元库：`src/components/workbench/isoPrimitives.tsx`
把 `rgbGammaVisuals.tsx` 里的 `<IsoSheet />` 抽取并扩充为 **10 个高复用 2.5D 学术图元**（所有图元均工作在 `216 × 80` SVG 坐标系内，统一配色与线条语言）：

| 图元组件 | 视觉形态描述 | 复用场景 |
| :--- | :--- | :--- |
| `<IsoSheet />` | 单张 2.5D 倾斜透明薄片（可选内部网格、中心标签、角点高亮） | 灰度图、单通道、掩码、距离变换图、热图 |
| `<IsoStack />` | 多张沿深度/尺度轴错层叠放的 2.5D 薄片（支持等大堆叠或金字塔逐层缩小） | RGB 三层、DoG 尺度金字塔、FPN 特征金字塔、视频时空帧栈 `T×H×W` |
| `<IsoCube />` | 带顶面/侧面/正面三面光影的 **3D 特征张量立方体**（支持传 `depth` 厚度体现通道数变厚、`height` 体现空间降采样） | LeNet Conv/Pool、ResNet 残差块、FCN 编解码、YOLO Darknet、I3D 3D 卷积核 |
| `<IsoConvFrustum />` | 左侧 2.5D 平面上高亮 `k×k` 滑窗核，4 条虚线视锥汇聚到右侧平面单个像素点 | 空间卷积乘加、LeNet/ResNet 卷积、转置卷积（反向发散视锥！）、I3D 3D 核膨胀 |
| `<IsoWarpGrid />` | 左侧规则方格平面 → 箭头 → 右侧仿射错切平行四边形 / 透视梯形网格（可选标出 4 角点或 2×2 双线性插值红点） | 仿射变换、逆向重采样、RANSAC 单应透视对齐、RetinaFace 5 点仿射矫正 |
| `<IsoBoxStage />` | 2.5D 图像平面上叠加多尺度虚线候选框、Anchor 簇、绿框保留 / 红虚线 NMS 抑制框或热度等高线 | Viola–Jones 滑窗/级联、HOG 滑窗热力图、YOLOv1/v3 网格与 NMS、Faster/Mask R-CNN |
| `<IsoCluster />` | 2D/超球面特征散点簇 + 聚类质心十字 + 漂移轨迹箭头 / 半径圆 / 协方差椭圆 | BoVW K-Means 词典、Mean Shift 带宽漂移、SLIC 局部搜索、FaceNet 128D 超球面、卡尔曼协方差椭圆 |
| `<IsoBarChart />` | 浅底极简柱状图 / 9-bin 半圆玫瑰图 / Softmax 概率条 / 欧氏距离双峰分布 + 竖直阈值线 `τ` | HOG 9-bin 玫瑰图、36D L2 归一化、BoVW 词频直方图、LeNet/ResNet/I3D Top-5、FaceNet 阈值拒识 |
| `<IsoMatrixGrid />` | 精致矩阵格子（积分图 A/B/C/D 四角涂色、7×7×15 张量切片、代价矩阵匈牙利连线、对称距离矩阵） | 积分图 O(1)、YOLOv1 输出张量、DeepSORT 联合代价矩阵与匈牙利匹配、人脸距离矩阵 |
| `<IsoPoseMotion />` | 极简几何人体骨架（17/25/33 关节点 + 夹角弧线）或双帧光流矢量箭头阵列 + HSV 色轮 | AlphaPose/OpenPose、Lucas–Kanade 光流、卡尔曼关节点去抖、实时骨骼动作与多目标轨迹尾迹 |

---

## 3. 全站其余 30 张流程图的 2.5D 立体节点图解设计总表

> **说明**：`RGB_GAMMA_FLOWCHART`（第 1 张）已完成样板，请顺手将其内部的 `IsoSheet` 改为复用 `isoPrimitives.tsx` 保持同源。其余 **30 张流程图** 按模块分批落地，全部使用 `src/modules/<module>/flowVisuals.tsx`（或同模块统一导出 `attachVisuals` 辅助函数）绑定到每张流程图的节点上。

### 批次 1：M1 图像基础与特征（5 张待升级）

| 流程图 ID & 布局档位 | 核心节点 2.5D 立体图解设计要点 |
| :--- | :--- |
| `affine-transform`<br>（8 节点 · `visualCards: true`） | `in`: 2.5D 规则方格原图；`build`: 2×3 矩阵框 + 旋转/缩放/错切小图标；`inv`: `M → M⁻¹` 双向逆矩阵箭头；`back`: 右侧目标点虚线反向射回左侧原图小数点；`dec`: 图像边界框 + 内绿点/外红点；`bil`: 放大 2×2 四邻域格点 + 4 条权重连线到中心小数点；`zero`: 越界填 0 黑边角标；`blend`: 两张半透明 2.5D 平面按 `α / 1−α` 叠合；`out`: 成品立体输出面。 |
| `affine`<br>（12 节点 · `visualCards: 'compact'`） | 直接复用 `rgb-gamma`（`in`/`tensor`/`gamma`）+ `affine-transform`（`build`/`inv`/`loop`/`back`/`dec`/`bil`/`zero`/`blend`/`out`）的 2.5D 图元，零重复绘制！ |
| `conv`<br>（12 节点 · `visualCards: 'compact'`） | `in`/`gray`: 3 层 RGB → 单层灰片；`k`: 3×3 带数字权重小方格；`slide`: 2.5D 灰片上滑移虚线 3×3 窗口；`mac`: `<IsoConvFrustum />` 3×3 乘加视锥汇聚单像素；`norm`: `÷Z` 标尺缩放；`more`: 蛇形扫描路径；`grad`: `Gx`（竖纹）+ `Gy`（横纹）两片立体梯度图；`mag`: 合成边缘轮廓高亮平面；`th`/`edge`/`bg`: 阈值门控 + 亮白边缘线 vs 零值背景。 |
| `sift-features`<br>（7 节点 · `visualCards: true`） | `in`/`gray`: RGB 块 → 灰片；`gauss`: 4 层由清到糊的 2.5D 高斯尺度栈；`dog`: 相邻两层减号产出 3 层 DoG 差分立体片；`extrema`: 三层叠加的 3×3×3 共 26 邻域立体小立方体 + 中心高亮极值点；`ori`: 极坐标 36-bin 主方向圆盘与粗箭头 `θ`；`desc`: 4×4 网格小方向箭头 → 展开 `128D` 柱向量。 |
| `sift-stitch`<br>（15 节点 · `visualCards: 'compact'`） | 前 4 节点复用 `sift-features`；`knn`: 左右两张 2.5D 倾斜图间 `d₁/d₂` 双连线；`ratio`/`drop`: 比值门限尺与红虚线剔除；`sample`: 左右图 4 颗橙色配对点；`solve-h`: `8×8` 线性方程解 `H₃ₓ₃`；`vote`: 左右 2.5D 平面间绿线内点 + 红虚线外点；`best`/`iter`: 票数对比柱与循环弧；`warp`: `<IsoWarpGrid />` 右图梯形透视对齐；`blend`: 两片重叠区渐变羽化权重带；`out`: 宽幅无缝 2.5D 全景平面。 |

---

### 批次 2：M2 图像分类与特征表达（3 张待升级）

| 流程图 ID & 布局档位 | 核心节点 2.5D 立体图解设计要点 |
| :--- | :--- |
| `bovw`<br>（11 节点 · `visualCards: 'compact'`） | `train`: 3 张叠放 2.5D 训练场景卡片；`feat`/`pool`: 局部小圆点描述子汇入特征池；`km`: `<IsoCluster />` K 个彩色聚类中心星簇；`img`/`feat2`: 单张测试图提局部点；`assign`: 点连线落入最近视觉词中心；`hist`: `<IsoBarChart />` K 维词频直方图；`fuse`: `[SIFT ‖ KAZE]` 双色拼接向量条；`svm`: 2D 分类超平面虚线间隔；`out`: 7 类得分 Top-1 类别标签。 |
| `lenet`<br>（12 节点 · `visualCards: 'compact'`） | 经典 **CNN 3D 立方体演进流水线**！`draw`/`prep`: 手写数字“7”的 2.5D 格片 `28×28×1`；`c1`: `<IsoConvFrustum />` 变厚为 6 通道 `<IsoCube />` (`6×24×24`)；`p1`: 空间减半立方体 (`6×12×12`)；`c2`: 更厚 16 通道立方体 (`16×8×8`)；`p2`: 紧凑立方体 (`16×4×4`)；`w`: 紫色彩柱权重模型块；`flat`: 立体块拉直为 `256D` 一维条；`fc`/`fc3`: 3 层全连接神经节点网 (`120→84→10`)；`sm`/`out`: 10 类 Softmax 柱图最高柱高亮。 |
| `resnet`<br>（12 节点 · `visualCards: 'compact'`） | `in`/`stem`: `32×32×3` 输入块 → 64 通道初始立方体；`x`/`f1`/`f2`/`add`/`relu`: 经典 **残差跳跃连接图**（主路径两块 3×3 立体卷积块 + 顶部青色恒等弧线直接汇入 `⊕` 圆圈）；`stack`: 4 阶段逐渐变小变厚的 3D 残差阶段塔 (`64→128→256→512`)；`gap`: 512 通道每个平面压成 1 个点形成 `512D` 向量；`train`: 200 轮双曲线收敛折线；`sm`/`out`: CIFAR-100 Top-5 概率横条。 |

---

### 批次 3：M3 图像语义分割（4 张待升级）

| 流程图 ID & 布局档位 | 核心节点 2.5D 立体图解设计要点 |
| :--- | :--- |
| `mean-shift`<br>（11 节点 · `visualCards: 'compact'`） | `in`/`seed`: 2D 特征空间散点 + 起始点；`nb`: 半径 `h` 虚线搜索圆；`w`: 高斯核钟形加权曲线；`mean`/`move`: 粗矢量箭头 `m(x)` 指向局部高密度重心；`conv`/`mode`: 螺旋收敛到密度峰星标；`all`: 多起点轨迹汇聚；`merge`: 相近峰值合并着色；`out`: 2.5D 色块化平滑分割平面。 |
| `canny`<br>（12 节点 · `visualCards: 'compact'`） | `in`/`gray`: RGB → 灰片；`gauss`: 高斯钟形核平滑模糊平面；`grad`: 梯度幅值与四色方向箭头平面；`nms`: 粗边缘脊线对比左右邻域细化为 1px 锐线；`cls`: 双阈值标尺（红 `<T_low` / 琥珀弱 / 绿 `≥T_high`）；`strong`/`weak`/`none`: 三色分级片段；`bfs`: 强边缘沿 8 邻域点亮相连弱边缘；`iso`: 孤立弱点变灰剔除；`out`: 干净单像素二值边缘立体图。 |
| `slic`<br>（10 节点 · `visualCards: 'compact'`） | `in`/`s`/`seed`: 图像平面切出间距 `S` 的均匀网格种子点；`adj`: 3×3 格内种子微移至低梯度点；`win`: 仅在 `2S×2S` 亮色局部方窗内搜索；`dist`: 5D `[L,a,b,x,y]` 双项加权距离标尺；`asg`/`upd`: 像素归属着色与质心重新居中；`iter`: 迭代残差下降环；`out`: 紧贴物体轮廓的蜂窝状 2.5D 超像素平面。 |
| `fcn`<br>（14 节点 · `visualCards: 'compact'`） | 经典 **编码-跳跃解码沙漏图**！`in`/`bb`/`p3`/`p4`/`p5`: 逐级缩小的 3D 特征立方体塔（`1/8 → 1/16 → 1/32`）；`up32`/`up2a`/`up2b`/`up8`: **反向发散**的转置卷积上采样视锥；`f4`/`f3`: 跳跃连接弧线 + `⊕` 特征融合立方体；`o32`/`o16`/`o8`: 3 张由粗糙马赛克边缘逐步变精细的 2.5D 彩色语义掩码片（直观对比 32s / 16s / 8s！）。 |

---

### 批次 4：M4 目标检测演进（6 张待升级）

| 流程图 ID & 布局档位 | 核心节点 2.5D 立体图解设计要点 |
| :--- | :--- |
| `viola-jones`<br>（11 节点 · `visualCards: 'compact'`） | `in`/`gray`: 2.5D 合影灰片；`ii`: `<IsoMatrixGrid />` 积分图 `A/B/C/D` 四角涂色公式 `D−B−C+A`；`win`: 多尺度扫描框；`haar`: 黑白两/三矩形模板示意；`ab`: 弱分类器权重 `α_t` 柱；`s1`/`s2`/`s3`: 逐级变窄的 **2→10→25 级联淘汰漏斗**；`rej`: 红叉秒拒背景窗；`face`: 绿框人脸输出平面。 |
| `hog-descriptor`<br>（8 节点 · `visualCards: true`） | `in`/`gray`: RGB → 灰片；`grad`: 网格像素正交箭头 `(Gx, Gy)`；`cell`: 8×8 网格 + 9-bin 半圆方向玫瑰图；`block`: 2×2 Cell 拼成 36 维向量条；`norm-check`: `‖v‖₂ ≥ ε` 标尺；`norm`: 单位化 36 维等高柱图；`flat`: 平坦区零向量警示。 |
| `hog`<br>（13 节点 · `visualCards: 'compact'`） | 前 5 节点直接复用 `hog-descriptor`；`win`: 图像金字塔多尺度滑窗；`svm`/`neg`: 线性超平面分类正/负窗；`hit`: 重叠橙色命中框簇；`heat`: 2.5D 伪彩热度等高丘；`th`/`fp`: 阈值截平面切掉低矮孤立峰；`out`: 连通域合并后的绿框输出。 |
| `yolo3`<br>（13 节点 · `visualCards: 'compact'`） | `in`/`lb`: 灰边 Letterbox 正方形 2.5D 图；`bb`: Darknet-53 3D 立方体；`s13`/`s26`/`s52`: 3 张由疏到密的网格立体特征图（大/中/小目标）；`dec`: 网格内 Anchor 解码为预测框；`conf`/`low`: 置信度门限柱过滤低分灰框；`sort`: 按分数降序队列；`nms`/`sup`: 两重叠框高 IoU 红虚线划叉抑制；`out`: 清爽绿框输出。 |
| `faster-rcnn` & `rcnn`<br>（10 / 11 节点 · `visualCards: 'compact'`） | `in`/`bb`/`fpn`: 3D 骨干 + FPN 倒金字塔特征栈；`anc`: 单点 9 比例彩色 Anchor 簇；`rpn`/`prop`: 筛出 Top-K 橙色 Proposal 框；`roi`: 任意大小框双线性对齐成规整 `7×7` 立方体；`cls`/`box`: 分类柱 + 坐标偏移箭头；`mask`（仅 `rcnn`）: 28×28 紫色像素级实例掩码片；`out`: 检测框（或框+掩码）2.5D 成品平面。 |
| `yolo1`<br>（13 节点 · `visualCards: 'compact'`） | `in`/`net`: `448²` 输入 → 骨干 3D 特征块；`t`: 标志性 **`7×7×15` 3D 网格张量立方体**；`cell`/`split`: 抽出单个 `1×1×15` 彩色长条拆成 `[B1(5) | B2(5) | C(5)]`；`dec`: 网格偏移转全图坐标；`deg`/`bad`/`conf`/`low`: 退化框与低分过滤；`nms`/`out`: 类别感知 NMS 输出框；`loss`: 四分量（定位/宽高/置信/分类）四色损失柱。 |

---

### 批次 5：M5 生物特征与人脸识别（4 张待升级）

| 流程图 ID & 布局档位 | 核心节点 2.5D 立体图解设计要点 |
| :--- | :--- |
| `retinaface-align`<br>（7 节点 · `visualCards: true`） | `in`: 2.5D 多人框示意平面；`det`: 人脸椭圆轮廓 + 橙框 + 5 颗发光关键点（双眼/鼻尖/双嘴角）；`dc`/`skip`: 置信门限与丢弃；`sim`: 倾斜 5 点 → 目标标准 5 点相似变换矩阵 `M`；`warp`: `<IsoWarpGrid />` 歪斜人脸网格扶正；`out`: 端正的 `160×160` 标准正面脸 2.5D 卡片。 |
| `facenet-embed`<br>（7 节点 · `visualCards: true`） | `in`: 正面人脸 2.5D 卡片；`emb`: 投射到 **3D 单位超球面** 向量簇（`128D`, `‖e‖₂=1`）；`gal`: 紫色已注册底库向量圆柱栈；`dist`: `<IsoMatrixGrid />` 对称距离热力方阵；`th`: 同人（绿峰）vs 异人（红峰）距离分布与竖直阈值线 `τ`；`id`/`unk`: 绿勾身份铭牌 vs 红叉 Unknown 拒识。 |
| `face` & `face-live`<br>（11 / 13 节点 · `visualCards: 'compact'`） | 直接复用 `retinaface-align` + `facenet-embed` 的 2.5D 图元；`face-live` 额外补 `load`（离线模型包 3D 立方体）、`src`（相机/图片三源图标）、`lm`（68 点网格脸廓）、`mode`/`reg`（注册入底库 vs 实时刷脸双分支）。 |

---

### 批次 6：M6 视频理解、目标跟踪与动作识别（7 张待升级）

| 流程图 ID & 布局档位 | 核心节点 2.5D 立体图解设计要点 |
| :--- | :--- |
| `pose`<br>（11 节点 · `visualCards: 'compact'`） | `in`: 2.5D 场景帧；Top-Down 路：`yolo`（人框）→ `crop`（裁出单人片）→ `hm17`（17 通道高斯热点立体栈）；Bottom-Up 路：`hm25`（整图 25 点热图）→ `peak`（局部峰值星标）→ `paf`（肢体方向矢量场）；`gate`/`keep`/`rej`: 置信度门控亮/暗关节；`out`: 17 点 vs 25 点（含足部 6 点）并排骨架对照。 |
| `lk-flow`<br>（11 节点 · `visualCards: 'compact'`） | `in`/`gray`: 两张沿时间轴前后错位的 2.5D 帧 `I(t), I(t+1)`；`grad`: `Ix, Iy` 空间箭头 + `It` 帧间差分；`grid`: 稀疏采样网格点；`acc`: 窗口内累加 `2×2` 结构张量 `M`；`eig`/`ap`: 特征值椭圆 vs 退化细线（孔径问题）；`solve`/`clip`: 求解 `(u,v)` 光流矢量箭头；`hsv`: 彩虹色轮方向编码；`out`: 叠加光流矢量场的 2.5D 平面。 |
| `i3d`<br>（10 节点 · `visualCards: 'compact'`） | `in`/`samp`: 沿时间轴排开的 `T` 帧 **2.5D 视频时空立方体**；`inf`: 平面 `k×k` 卷积核沿时间轴拉伸膨胀成 **3D 立方卷积核 `k×k×k`**；`rgb`/`flow`: 外观流立方体 + 光流矢量流立方体双路并行；`sm`/`avg`: 双流概率条平均融合；`ood`/`top5`/`warn`: 高峰置信输出 vs 平坦低置信 OOD 警示。 |
| `kalman`<br>（9 节点 · `visualCards: 'compact'`） | `init`: 初始位置点 + 速度箭头；`pred`: 状态沿虚线外推 + **协方差椭圆膨胀**；`has`/`only`: 遮挡丢帧仅惯性外推（大椭圆）；`innov`: 预测点与红点观测值之间的残差向量 `y`；`gain`: 信任权衡天平 `K_k`（模型 vs 观测）；`upd`: 融合后**协方差椭圆收紧**；`out`/`next`: 锯齿噪点变为丝滑绿曲线 + `k→k+1` 递归环。 |
| `deepsort`<br>（11 节点 · `visualCards: 'compact'`） | `frame`: 视频帧；`det`: 检测框 + 128D 外观色条；`pred`: 卡尔曼预测虚线框；`cost`: `<IsoMatrixGrid />` 运动 IoU + 外观余弦联合代价方阵；`gate`/`ban`: 超门控格标红 `∞`；`km`: 二分图绿色最优匹配连线；`m`/`ut`/`ud`: 三态轨迹生命周期卡（命中更新 / 老化计数 / 新建暂态）；`trail`: 2.5D 画面上多条彩色带 ID 轨迹尾迹。 |
| `live-action`<br>（11 节点 · `visualCards: 'compact'`） | `cam`: 实时摄像头帧流；`mp`: 紫色 MediaPipe 33 点模型块；`vis`/`kf`/`ext`: 可见度门控 → 卡尔曼去抖 vs 惯性补帧；`geo`: 肘/膝/肩关节夹角弧线 `θ`；`rule`/`norm`: 7 类规则打分柱 + 肩宽归一化尺；`vote`/`cnt`: 滑窗投票队列 + 峰值计数波峰；`out`: 实时骨骼 + 动作标签 + 计数徽章。 |
| `live-mot`<br>（12 节点 · `visualCards: 'compact'`） | `cam`: 实时帧流；`det`: 紫色 EfficientDet 模型块；`pred`/`app`: 预测框 + 16D 颜色直方图外观条；`match`/`m`: 代价矩阵匹配；`hits`/`conf`: 连续 3 帧转正为绿框确认态；`lost`/`del`/`keep`/`new`: 丢失计数销毁红叉 / 暂态保留 / 新目标建轨状态机。 |

---

## 4. 分阶段实施路线与质量验收标准

### 4.1 推荐执行节奏（分批验证，稳扎稳打）
1. **Phase 0（底层积木）**：完成 `isoPrimitives.tsx`、`flowchartLayout.ts`（`visualCards: true | 'compact'`）、`AlgorithmFlowchartPanel.tsx`（支持 `node.visual` 与紧凑视觉卡），并把现有 `rgbGammaVisuals.tsx` 重构为基于 `isoPrimitives.tsx`。跑通 `npm test` + `npm run build`。
2. **Phase 1（M1 + M2）**：落地批次 1 & 2（8 张流程图）。
3. **Phase 2（M3 + M4）**：落地批次 3 & 4（10 张流程图）。
4. **Phase 3（M5 + M6）**：落地批次 5 & 6（11 张流程图）。
5. **Phase 4（全站验收）**：补充视觉覆盖率测试，全量跑通 `npm test` 与 `npm run build`。

### 4.2 自动化校验门禁（升级 `src/components/workbench/__tests__/allFlowcharts.test.ts`）
在现有 63 项几何与内容测试的基础上，新增 **2 项全站视觉覆盖断言**：
1. **100% 2.5D 视觉覆盖**：对 `ALL_FLOWCHARTS` 中的全部 31 张流程图，除 `rgb-gamma`（由 `AffinePixelLab` 动态传入 `nodeVisuals`）外，其余 30 张流程图的每一个非菱形节点（`node.kind !== 'dec'`）都必须具备非空 `node.visual`（且建议每个菱形判断节点也附带 `node.visual` 供下方详情区放大展示），并验证 `node.visual.renderSvg('test')` 可无异常返回有效 React 元素。
2. **紧凑视觉卡几何零重叠**：所有开启 `visualCards: true | 'compact'` 的 31 张流程图，100% 通过已有的**画布不越界、两两外接矩形零重叠、自动路由箭头零穿框**测试。

### 4.3 最终验收命令与视觉抽查
```powershell
npm test
npm run build
```
浏览器抽查重点（建议至少抽查 1 个 6–8 节点页 + 2 个 12–15 节点页，如 `CH2 仿射变换`、`CH3 LeNet-5`、`CH4 FCN`、`CH5 YOLOv3`、`CH7 DeepSORT`、`CH8 I3D`）：
- [ ] 全站采用统一浅色 2.5D 立体矢量学术画风，无黑底杂乱卡片、无真实照片违和感；
- [ ] 2.5D 图形在卡片内居中舒展、不裁切、下方标题字号清晰；
- [ ] 密集算法（12–15 节点）箭头走线清爽不穿过任何卡片，且点击任一节点（含菱形判断节点）下方左侧均同步展示清晰的放大图解 + 右侧 Python/TS 关键代码。
