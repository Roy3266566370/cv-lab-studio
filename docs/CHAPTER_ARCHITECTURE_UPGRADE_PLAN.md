# CV-Lab Studio 实施方案：按课件章节统一架构 & 首页高颜值特效全面回归

> **文档用途**：本方案为可执行工程改造规格书，供开发 Agent 按步骤直接落地。  
> **核心原则**：在**完整保留现有未提交工作区中各实验 `initialView` 直达能力**的前提下，彻底解决“章节划分流于首页表面、全站导航跳戏、原有卡片 3D 光影与动态微缩特效丢失”三大问题。

---

## 1. 现状诊断与改造边界

### 1.1 当前工作区问题清单
1. **视觉特效退化**：`src/pages/HomeAtlas.tsx` 将原有的 `ModuleCard` 网格替换成了纯文本列表 `src/pages/home/CourseChapters.tsx`，导致 `ModuleCard.tsx`、`moduleVisuals.tsx` 与 `home-atlas.css` 中已经写好的以下特效全部失效：
   - 卡片 3D 鼠标跟随视差倾斜（`perspective(1100px) rotateX/rotateY`）
   - 光标聚光内发光（`.ha-glow`）与边缘流光边框（`.ha-edge`）
   - 顶部 3px 主题语义色渐变条与滚动渐入动画（`useReveal`）
   - 卡片顶部动态微缩算法画布（Micro-SVG）与公式/指标角标
   - 实验行悬浮毛玻璃预览卡（Portal Tooltip，含引擎层级 `L1/L2/L3` 彩点与算法简介）
   - 4 列窄卡排布导致第 1 章（2 项）与第 2/5 章（6 项）高度悬殊、视觉失衡
2. **章节体系表里不一（严重跳戏）**：
   - 首页按 8 个课件章节展示，但 `TopNav.tsx`、`ModulePage.tsx`、`KnowledgeAtlas.tsx` 仍停留在旧的 6 模块（`M01`–`M06`）。
   - 例如从“第 2 章 基础知识”点击「HOG 描述子」，进入后顶栏高亮 `M04 目标检测`，页面标题为 `M04 · CH5 目标检测演进`，Tab 栏全变为 YOLO/R-CNN。
3. **章节编排与命名瑕疵**：
   - “第 1 章 计算机视觉概述”仅硬塞了 BoVW 与 LeNet-5，与第 3 章完全重复。
   - 第 8 项标签直接暴露文件名 `专题 · chp8.pdf`，界面观感不正式。

### 1.2 必须遵守的改造边界（Guardrails）
- **保留底子**：**严禁回退** `src/core/types.ts` 中新增的 `AlgorithmLabProps` 以及 8 个实验组件（`AffinePixelLab`、`SiftStitchLab`、`CannySlicLab`、`ClassicDetectLab`、`RcnnLab`、`YoloLab`、`FaceRecognitionLab`、`OpticalFlowI3dLab`、`VideoLiveSystemLab`）已接入的 `initialView?: string` 能力。
- **不动核心算法**：不修改 `src/core/algorithms/` 下任何数值计算逻辑、不修改 `public/data/` 资产路径。
- **旧链接向后兼容**：保留 `/module/:moduleId?lab=...&view=...` 路由兼容（自动解析并重定向到对应的新章节路由 `/chapter/:chapterId?entry=...`），避免已有书签或文档链接失效。
- **界面文案规范**：禁止在任何可见 UI 标签中出现 `.pdf` 文件名。

---

## 2. 总体信息架构设计

### 2.1 首页视觉叙事与版块布局

采用**“CH1 实时剧场总览 + CH2–CH7 三列双行流光卡 + CH8 通栏特色流光卡 + 可点击知识星图”**的均衡构图：

```text
1. Hero 镜面镀膜头图（保留 HeroConstellationCanvas 交互星座 + 更新统计数字）
2. [CH1 · 计算机视觉概述] 四层视觉抽象实时剧场（升级 TheatreStage，承担第 1 章总览定位）
3. [CH2 – CH7] 课程核心章节图谱（3 列 × 2 行 ChapterCard 网格，100% 恢复并升级全套特效）
4. [CH8 · 人体动作识别专题] 横跨全宽特色流光卡（Featured ChapterCard，双栏布局突出实时骨骼/光流实战）
5. [KnowledgeAtlas] 知识脉络星图（筛选胶囊同步为 CH2–CH8 + 新增点击节点直达实验）
6. 全站统一 CV 视觉语义色图例（默认折叠） + 页脚
```

> **为什么这样排布最好看？**
> - **消除第 1 章空洞与重复**：第 1 章课件本就是计算机视觉全貌导览，四个 60fps 实时过程式 Canvas（卷积滤波 → 特征匹配 → 语义检测 → 时序骨骼）天然对应 CH1，一进首页既有惊艳动效又合乎教学逻辑。
> - **网格完全对称**：CH2–CH7 共 6 章构成完美的 **3×2 对称网格**；CH8 作为动作识别专题做成底部 **全宽双栏特色卡**，彻底消灭“4 列长窄卡”和“最后一行缺角”的丑陋留白。

---

### 2.2 全站统一章节注册表映射（单一数据源）

下表为 `CHAPTER_REGISTRY` 的**完整精确映射**。执行 Agent 必须严格按此表配置每一章的 `id`、`code`、`title`、`shortTitle`、主题色以及每一条实验的 `entryId`、`component` 和 `initialView`：

| 章节 ID | 徽章 | 标题 / 顶栏简称 | 主题色 | 布局形态 | 包含实验条目（`entryId` → 展示标题 / 组件 / `initialView` / 引擎） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `ch2-basics` | `CH2` | 基础知识与特征拼接<br>简称：`基础特征` | `#06B6D4`<br>棱镜青 | 3×2 网格 | 1. `rgb-gamma`：灰度与 RGB 通道映射 · `AffinePixelLab` · `view='channel-gamma'` · `L1`<br>2. `affine-2x3`：2×3 仿射变换沙盒 · `AffinePixelLab` · `view='affine-2x3'` · `L1`<br>3. `conv-microscope`：空间滤波与卷积显微镜 · `ConvolutionMicroscopeLab` · `undefined` · `L1`<br>4. `sift-dog`：SIFT 尺度空间与局部特征 · `SiftStitchLab` · `view='dog-scale'` · `L1+L3`<br>5. `hog-descriptor`：HOG 梯度方向直方图描述子 · `ClassicDetectLab` · `view='hog-cell'` · `L1+L3`<br>6. `sift-stitch`：全景图像拼接（SIFT + RANSAC）· `SiftStitchLab` · `undefined` · `L1+L3` |
| `ch3-classification` | `CH3` | 图像分类与特征表达<br>简称：`图像分类` | `#6366F1`<br>光谱靛紫 | 3×2 网格 | 1. `bovw-svm`：BoVW 视觉词袋 + SVM · `BovwLab` · `undefined` · `L1+L3`<br>2. `lenet-studio`：LeNet-5 手写实时推理台 · `LeNetStudioLab` · `undefined` · `L2`<br>3. `resnet-cifar`：CIFAR-100 ResNet-18 看板 · `CifarBoardLab` · `undefined` · `L3` |
| `ch4-segmentation` | `CH4` | 图像语义分割<br>简称：`语义分割` | `#A855F7`<br>掩码紫 | 3×2 网格 | 1. `mean-shift`：Mean Shift 核密度漂移 · `MeanShiftLab` · `undefined` · `L1`<br>2. `slic-superpixel`：SLIC 超像素贴合迭代 · `CannySlicLab` · `view='slic'` · `L1`<br>3. `canny-edge`：Canny 5 步边缘解剖 · `CannySlicLab` · `view='canny'` · `L1`<br>4. `deconv-fcn`：转置卷积与 FCN 跳跃连接 · `DeconvFcnLab` · `undefined` · `L1+L3` |
| `ch5-detection` | `CH5` | 目标检测演进<br>简称：`目标检测` | `#F59E0B`<br>锚框琥珀 | 3×2 网格 | 1. `viola-jones`：Viola–Jones 积分图与级联 · `ClassicDetectLab` · `view='vj'` · `L1+L3`<br>2. `hog-vehicle`：HOG + SVM 车辆滑窗检测 · `ClassicDetectLab` · `view='hog-windows'` · `L1+L3`<br>3. `yolov1-decode`：YOLOv1 网格解码解剖台（选做）· `YoloV1Lab` · `undefined` · `L3+L1`<br>4. `yolov3-nms`：YOLOv3 特征网格与实时 NMS · `YoloLab` · `undefined` · `L1+L3`<br>5. `faster-rcnn`：Faster R-CNN 两阶段检测 · `RcnnLab` · `view='faster'` · `L3+L1`<br>6. `mask-rcnn`：Mask R-CNN 实例分割 · `RcnnLab` · `view='mask'` · `L3+L1` |
| `ch6-recognition` | `CH6` | 生物特征与人脸识别<br>简称：`人脸识别` | `#F43F5E`<br>生物红 | 3×2 网格 | 1. `retinaface-align`：RetinaFace 检测与 5 点对齐 · `FaceRecognitionLab` · `undefined` · `L1+L3`<br>2. `facenet-embed`：FaceNet 128D 嵌入与阈值拒识 · `FaceRecognitionLab` · `view='facenet-emb'` · `L1+L3`<br>3. `face-live-system`：在线人脸识别实战（选做）· `FaceLiveSystemLab` · `undefined` · `L2` |
| `ch7-tracking` | `CH7` | 目标跟踪<br>简称：`目标跟踪` | `#10B981`<br>追踪翠绿 | 3×2 网格 | 1. `lk-optical-flow`：Lucas–Kanade 光流场求解 · `OpticalFlowI3dLab` · `view='flow'` · `L1+L3`<br>2. `kalman-filter`：卡尔曼滤波沙盒与关节去抖 · `KalmanTrackingLab` · `undefined` · `L1+L3`<br>3. `deepsort-mot`：DeepSORT 多目标跟踪剖析 · `DeepSortMotLab` · `undefined` · `L3+L1`<br>4. `live-mot`：实战 · 摄像头实时多目标跟踪 · `VideoLiveSystemLab` · `view='mot'` · `L2` |
| `ch8-action` | `CH8 · 专题` | 人体动作识别<br>简称：`动作识别` | `#0EA5E9`<br>动作天蓝 | **全宽特色卡** | 1. `pose-compare`：人体姿态估计（AlphaPose vs OpenPose）· `PoseEstimationLab` · `undefined` · `L3+L1`<br>2. `i3d-action`：I3D 3D 卷积视频动作识别 · `OpticalFlowI3dLab` · `view='i3d'` · `L1+L3`<br>3. `live-action`：实战 · 摄像头实时骨骼动作识别 · `VideoLiveSystemLab` · `view='action'` · `L2` |

> **关键设计收益**：
> - 从 CH2 点击「HOG 梯度方向直方图描述子」，URL 为 `/chapter/ch2-basics?entry=hog-descriptor`，顶栏高亮 `CH2 基础特征`，页面内 Tab 栏始终是 CH2 的 6 个算法，**彻底根治跨模块跳戏问题**。
> - 合计 29 个精炼算法入口（零重复），底层对应 19 个独立交互式实验组件；Hero 区统计指标展示准确数字：
>   - 算法解剖入口（或独立交互实验数，清晰标注，如 `29` 个算法专题入口 / `8` 个课件章节 / `7` 次上机实验）。

---

## 3. 详细技术改造方案

### 步骤 1：重构类型定义与统一章节注册表

#### 1.1 修改 `src/core/types.ts`
在保留现有 `AlgorithmLabProps`、`AlgorithmLabSpec`、`ModuleSpec` 的基础上，新增章节级数据契约：

```ts
export interface ChapterLabEntry {
  /** 章节内唯一条目 ID，用于 ?entry= 参数与 React key */
  entryId: string;
  /** 对应的底层实验 ID（便于兼容旧 /module/:moduleId?lab=... 路由） */
  labId: string;
  /** 卡片行与内页 Tab 显示名称 */
  title: string;
  /** 悬浮毛玻璃预览卡副标题（简洁说明本算法的交互亮点与可视化内容） */
  subtitle: string;
  engine: EngineTier;
  tags: string[];
  /** 传给复合实验组件的初始视角/子模式参数 */
  initialView?: string;
  component: ComponentType<AlgorithmLabProps>;
}

export interface ChapterSpec {
  /** 路由 ID，如 'ch2-basics' */
  id: string;
  /** 章节编号，如 'CH2' 或 'CH8' */
  code: string;
  /** 卡片顶部角标后缀，如 '第 2 章' 或 '专题 · 第 8 章' */
  chapterLabel: string;
  title: string;
  /** 顶部导航栏紧凑简称（3–4 字） */
  shortTitle: string;
  description: string;
  engineSummary: string;
  tags: string[];
  /** 是否以首页全宽特色卡形式呈现（CH8 设为 true） */
  featured?: boolean;
  entries: ChapterLabEntry[];
}
```

#### 1.2 修改 `src/core/registry.ts`
1. 导出新的主数据源 `CHAPTER_REGISTRY: ChapterSpec[]`，严格按照第 2.2 节映射表填充 `ch2-basics` ~ `ch8-action`，为每个 `ChapterLabEntry` 补齐精准的 `subtitle` 和 `tags`（供悬浮预览卡显示，内容从原有 `MODULE_REGISTRY` 提炼润色）。
2. 导出查询与兼容工具函数：
   - `getChapterById(id: string): ChapterSpec | undefined`
   - `TOTAL_CHAPTER_ENTRIES`: `CHAPTER_REGISTRY.reduce((s, c) => s + c.entries.length, 0)`
   - `resolveLegacyModuleRoute(moduleId: string, labId?: string | null, view?: string | null): string`：
     - 精确匹配规则：先按 `(labId, view)` 在 `CHAPTER_REGISTRY` 中查找完全匹配项；若未命中，再按 `labId` 查找首匹配项；若仍未命中，按旧 `moduleId` 映射到默认章节（`m1-basics-features -> ch2-basics`、`m2-classification -> ch3-classification`、`m3-segmentation -> ch4-segmentation`、`m4-detection -> ch5-detection`、`m5-recognition -> ch6-recognition`、`m6-video-tracking -> ch7-tracking`）。
     - 返回形如 `/chapter/${chapter.id}?entry=${entry.entryId}` 的规范路径。
3. **兼容保留**：保留原有 `MODULE_REGISTRY` 与 `getModuleById` 导出（或基于 `CHAPTER_REGISTRY` 兼容），确保项目中任何旧引用或脚本不出现编译报错。

---

### 步骤 2：视觉配置与特效章节卡片（核心颜值回归）

#### 2.1 新建 `src/pages/home/chapterVisuals.tsx`（取代 `moduleVisuals.tsx`）
在复用原有 5 组精美动态 SVG 的基础上，把 `m6-video-tracking` 拆分成 **CH7 目标跟踪** 和 **CH8 动作识别** 两套独立视觉：

| `chapterId` | `accent` | 左上 `caption` | 右上 `metric` | 动态 Micro-SVG 设计 |
| :--- | :--- | :--- | :--- | :--- |
| `ch2-basics` | `#06B6D4` | `3×3 KERNEL` | `Σ K·I` | 复用原 M01：像素矩阵 + `.ha-micro-kernel` 左右滑窗卷积核 |
| `ch3-classification` | `#6366F1` | `SOFTMAX` | `p = 0.93` | 复用原 M02：三层神经网络连线 + `.ha-micro-flow` 信号流 + 概率条 |
| `ch4-segmentation` | `#A855F7` | `PIXEL MASK` | `mIoU 0.91` | 复用原 M03：语义掩码区域填充 + 流动边缘曲线 + 关键点脉冲 |
| `ch5-detection` | `#F59E0B` | `IoU · NMS` | `IoU 0.86` | 复用原 M04：多目标检测框 + 闪烁置信度角标 + 红色虚线 NMS 抑制框 |
| `ch6-recognition` | `#F43F5E` | `128D EMBED` | `d = 0.42` | 复用原 M05：人脸轮廓 + 5 关键点流动三角 + 128D 嵌入聚类图 |
| `ch7-tracking` | `#10B981` | `KALMAN · MOT` | `x̂⁻ → x̂⁺` | **新建专属 SVG**：双条平滑运动轨迹贝塞尔曲线（一条虚线预测、一条实线 `.ha-micro-flow` 更新轨迹）+ 两个移动目标框（带 `ID#1` / `ID#2` 迷你标签）+ `.ha-micro-blink` 呼吸脉冲的卡尔曼协方差椭圆 |
| `ch8-action` | `#0EA5E9` | `POSE · I3D` | `33 KPTS · 60FPS` | **新建宽幅专属 SVG**（适配特色卡宽画布）：背景规律排布的光流矢量小箭头阵列 + 中央升级版 `.ha-micro-float` 动态人体骨骼（头/肩/肘/腕/髋/膝/踝清晰关节点）+ 两侧关节夹角弧线与动作周期波纹 |

同时保留 `LAYER_COLORS` 与 `LayerDots` 组件（渲染 `L1` 青 / `L2` 靛 / `L3` 翠 引擎小方块）。

#### 2.2 新建 `src/pages/home/ChapterCard.tsx`（由 `ModuleCard.tsx` 升级）
完整继承 `ModuleCard.tsx` 的全部高颜值交互特效，并针对章节场景增强：
1. **完整保留的交互特效**：
   - `useReveal<HTMLElement>()` 滚动渐入动画（`.ha-reveal`）
   - 鼠标移动实时写入 `--mx` / `--my` CSS 变量 + 3D 透视倾斜（`perspective(1100px) rotateX(...) rotateY(...) translateY(-4px)`）
   - `<span className="ha-glow" />` 光标内发光层 + `<span className="ha-edge" />` 光标边缘流光边框
   - 顶部语义色角标（`{chapter.code} · {chapter.chapterLabel}`）+ 引擎彩点（`LayerDots`）
   - 顶部 `.ha-mod-visual` 动态微缩画布（悬停整卡时，微缩画布轻微 `scale(1.04)` 且动画加速）
   - 实验条目悬浮毛玻璃预览卡（`createPortal(..., document.body)`，展示 `engine`、`title`、`subtitle`、`tags`，支持视口防溢出与滚动自动隐藏）
2. **新增 `featured` 双栏模式（专供 CH8 动作识别专题）**：
   - 当 `chapter.featured === true` 时，给 `<article>` 添加 `.ha-mod-card--featured` 类名。
   - **桌面端结构**：
     - 左侧列：顶栏徽章 + 加高版微缩画布（`height: 112px`）+ 标题 + 描述 + 标签组；
     - 右侧列：3 条实验入口行（空间更宽敞，附带简短副标题摘要或直接用清晰行样式）+ 底部「进入专题 →」动作条。
   - **移动端（`<= 960px`）**：自动回落为单列标准卡片排布，无缝自适应。
3. **无障碍与交互优化**：
   - 卡片整卡点击默认进入该章第一个实验（`/chapter/${chapter.id}`），实验行使用 `<Link>` 或阻止冒泡的 `<button>` 直达 `/chapter/${chapter.id}?entry=${entry.entryId}`。
   - 支持键盘聚焦（`onFocus` / `onBlur` 可选触发或保留清晰 `focus-visible` 轮廓）。
   - 若系统开启 `prefers-reduced-motion: reduce`，跳过 3D `rotateX/rotateY` 倾斜计算，仅保留柔和的边框高亮。

#### 2.3 清理冗余过渡文件
确认无引用后，删除临时过渡的 `src/pages/home/CourseChapters.tsx`、`src/pages/home/ModuleCard.tsx`、`src/pages/home/moduleVisuals.tsx`，避免代码库中残留两套并行卡片逻辑。

---

### 步骤 3：首页组件联动升级

#### 3.1 升级 `src/pages/home/TheatreStage.tsx`（定位为 CH1 计算机视觉概述）
保留全部 4 个 60fps 实时过程式 Canvas（卷积滤波、特征匹配、语义检测、时序骨骼），仅增强头部与页脚的教学章节归属感：
- 顶部眉标前增加章节胶囊：`CH1 · 第 1 章 计算机视觉概述`
- 主标题微调为：`计算机视觉概述 · 从像素到语义理解的四层视觉抽象`
- 页脚右侧增加两个轻量快捷跳转链接（保持克制、不破坏精致感）：
  - `从 CH2 开始实操 →`（跳转 `/chapter/ch2-basics`）
  - `查看知识脉络星图 ↓`（平滑滚动到 `#atlas`）

#### 3.2 升级 `src/pages/home/KnowledgeAtlas.tsx`（按章节筛选 + 点击直达实验）
1. **节点与分组同步按章节重构**：
   - `GROUPS` 替换为：
     ```ts
     const GROUPS = [
       { key: 'all', label: '全部脉络' },
       { key: 'ch2', label: 'CH2 基础特征' },
       { key: 'ch3', label: 'CH3 图像分类' },
       { key: 'ch4', label: 'CH4 语义分割' },
       { key: 'ch5', label: 'CH5 目标检测' },
       { key: 'ch6', label: 'CH6 人脸识别' },
       { key: 'ch7', label: 'CH7 目标跟踪' },
       { key: 'ch8', label: 'CH8 动作识别' },
     ];
     ```
   - `GROUP_COLORS` 与 `chapterVisuals.tsx` 保持 100% 一致（新增 `ch7: '#10B981'`、`ch8: '#0EA5E9'`）。
   - 将 `pose` 节点归入 `ch8`（同时可视需要微调或新增 `i3d` 节点，或让 `pose` 徽章改为 `CH8 · 动作识别专题`），所有节点 `badge` 统一去掉旧的 `M01`–`M06` 前缀，改为 `CH2`–`CH8`。
2. **新增点击节点直达实验功能**：
   - 每个 `AtlasNode` 新增 `to: string` 属性，指向对应的 `/chapter/:chapterId?entry=...` 路径（如 `conv -> /chapter/ch2-basics?entry=conv-microscope`、`yolo -> /chapter/ch5-detection?entry=yolov3-nms`、`deepsort -> /chapter/ch7-tracking?entry=deepsort-mot`、`pose -> /chapter/ch8-action?entry=live-action`）。
   - 在 `<canvas>` 上绑定 `onClick`：若当前命中节点 `hoveredRef.current`，调用 `useNavigate()` 直接跳转至 `node.to`。
   - 在悬停浮层 `.ha-kg-tooltip` 底部增加一行提示：`点击节点直接进入对应实验 →`。

#### 3.3 重组 `src/pages/HomeAtlas.tsx`
1. **Hero 区**：
   - 保留 `HeroConstellationCanvas` 互动粒子星座、镜头镀膜光晕、渐变标题、4 项核心特征胶囊。
   - 副标题恢复流畅有感染力的课程说明：  
     `按课程第 1–8 章脉络拆解核心视觉算法：每一步可单步执行并查看中间结果，参数调整即时重算，覆盖传统算子实时演算、深度模型浏览器离线推理与 7 次上机真实实验数据。`
   - 统计指标卡展示 3 项清晰数字：
     - `TOTAL_CHAPTER_ENTRIES`（29） · `算法解剖入口`
     - `CHAPTER_REGISTRY.length + 1`（8） · `课程章节与专题`（CH1 总览 + CH2–CH8）
     - `7` · `次上机真实实验`
2. **主体区域编排**：
   - `<TheatreStage />`（CH1 概述与四层实时剧场）
   - 章节图谱标题区（恢复原先的 `.ha-sec-head`，带图标、`CH2–CH8 CHAPTER ATLAS` 芯片标、副标题与“纯前端离线计算”徽章）
   - **CH2–CH7 标准 3×2 网格**：`<section className="ha-atlas-grid">` 渲染 `CHAPTER_REGISTRY.filter((c) => !c.featured)`
   - **CH8 通栏特色卡**：渲染 `CHAPTER_REGISTRY.filter((c) => c.featured)`，紧跟网格下方保持 `16px` 统一间距
   - `<KnowledgeAtlas />`
   - 折叠式语义色图例 + 页脚

---

### 步骤 4：全站导航、路由与实验内页统一为章节制

#### 4.1 修改 `src/App.tsx`
- 新增主路由：`<Route path="/chapter/:chapterId" element={<ChapterPage />} />`
- 保留兼容路由：`<Route path="/module/:moduleId" element={<LegacyModuleRedirect />} />`
  - `LegacyModuleRedirect` 读取 `moduleId` 与 `searchParams.get('lab')`、`searchParams.get('view')`，调用 `resolveLegacyModuleRoute(...)`，使用 `<Navigate to={target} replace />` 无损跳转。

#### 4.2 修改 `src/components/layout/TopNav.tsx`
- 遍历 `CHAPTER_REGISTRY` 渲染顶部导航胶囊：
  - 左侧固定 `知识总览`（`/`）
  - 随后依次为 `CH2 基础特征`、`CH3 图像分类`、`CH4 语义分割`、`CH5 目标检测`、`CH6 人脸识别`、`CH7 目标跟踪`、`CH8 动作识别`
- 激活态判断改为 `location.pathname.startsWith('/chapter/' + ch.id)`，并可给激活项增加对应章节的主题色指示点（小圆点或微弱底色），视觉更精致。
- 注意响应式宽度控制：7 个章节 + 1 个总览共 8 枚胶囊，在 `1280px` 宽屏下需单行放得下（可将胶囊 `px-2.5 py-1.5 text-[11.5px]` 略微收紧，避免两行折行）。

#### 4.3 升级 `src/pages/ModulePage.tsx`（可重命名为 `src/pages/ChapterPage.tsx`）
1. 通过 `useParams<{ chapterId: string }>()` 与 `getChapterById(chapterId)` 获取当前章节 `chapter`，不存在时重定向回 `/`。
2. 读取 `searchParams.get('entry')` 匹配 `activeEntry = chapter.entries.find((e) => e.entryId === entryParam) ?? chapter.entries[0]`。
3. 顶栏左侧显示：
   - 返回首页按钮
   - 章节主题色徽章：`{chapter.code} · {chapter.chapterLabel}`（配色联动 `getChapterVisual(chapter.id).accent`）
   - 章节标题 `{chapter.title}` + 悬浮章节说明气泡
4. 顶栏右侧算法切换胶囊 Tab：
   - 遍历 `chapter.entries`，显示当前章节内的全部算法条目，点击切换执行 `setSearchParams({ entry: item.entryId })`。
5. 挂载实验组件：
   ```tsx
   <ActiveComponent
     key={`${chapter.id}:${activeEntry.entryId}`}
     initialView={activeEntry.initialView}
   />
   ```
   > **关键点**：`key` 必须包含 `chapter.id` 和 `activeEntry.entryId`，这样当用户在同一章节内切换共用同一底层组件的条目时（例如在 CH2 从「灰度与 RGB」切到「2×3 仿射变换」，或在 CH4 从「SLIC」切到「Canny」），React 会干净地重新挂载并应用新的 `initialView`，不会残留旧步骤状态。

---

### 步骤 5：CSS 样式打磨（`src/styles/home-atlas.css`）

1. **删除旧的简陋样式**：移除第 771–812 行的 `.ha-chapter-grid`、`.ha-chapter-card`、`.ha-chapter-label`、`.ha-chapter-link` 静态样式。
2. **保留并微调原有特效样式**：保留 `.ha-atlas-grid`、`.ha-mod-card`、`.ha-glow`、`.ha-edge`、`.ha-mod-visual`、`.ha-micro*`、`.ha-lab-row`、`.ha-lab-preview` 全套高颜值样式。
3. **新增全宽特色卡样式 `.ha-mod-card--featured`**：
   ```css
   .ha-featured-wrap {
     margin-top: 16px;
   }

   .ha-mod-card--featured {
     display: grid;
     grid-template-columns: minmax(0, 1.05fr) minmax(0, 1.15fr);
     gap: 18px 24px;
     align-items: stretch;
     padding: 22px 24px;
   }

   .ha-mod-card--featured .ha-featured-left,
   .ha-mod-card--featured .ha-featured-right {
     display: flex;
     flex-direction: column;
     gap: 12px;
     min-width: 0;
   }

   .ha-mod-card--featured .ha-mod-visual {
     height: 112px;
   }

   @media (max-width: 960px) {
     .ha-mod-card--featured {
       grid-template-columns: 1fr;
       padding: 20px 20px 16px;
     }
     .ha-mod-card--featured .ha-mod-visual {
       height: 82px;
     }
   }
   ```
4. **增强 `prefers-reduced-motion` 兼容**：在减弱动态效果模式下关闭 `.ha-micro-kernel` / `.ha-micro-flow` / `.ha-micro-float` / `.ha-micro-blink` 动画，确保可访问性达标。

---

## 4. 测试与验收清单

执行 Agent 完成后，必须逐项完成以下自动化测试与人工/浏览器验收：

### 4.1 单元测试更新（`src/pages/__tests__/HomeAtlas.test.tsx`）
重写并扩展测试覆盖以下断言：
1. **章节完整性**：首页正确展示 CH1 剧场总览与 CH2–CH8 共 7 张章节卡片（CH2–CH7 在 3×2 网格，CH8 具备特色卡标记），不包含 `.pdf` 字样，不存在重复实验条目。
2. **链接与 `initialView` 直达正确性**：
   - CH2「HOG 梯度方向直方图描述子」指向 `/chapter/ch2-basics?entry=hog-descriptor`
   - CH4「SLIC 超像素贴合迭代」指向 `/chapter/ch4-segmentation?entry=slic-superpixel`
   - CH7「实战 · 摄像头实时多目标跟踪」指向 `/chapter/ch7-tracking?entry=live-mot`
   - CH8「I3D 3D 卷积视频动作识别」指向 `/chapter/ch8-action?entry=i3d-action`
   - CH8「实战 · 摄像头实时骨骼动作识别」指向 `/chapter/ch8-action?entry=live-action`
3. **跨章不跳戏验证**：渲染 `ChapterPage` 访问 `/chapter/ch2-basics?entry=hog-descriptor`，断言顶栏标题仍为 `CH2` 基础知识，且 Tab 栏为 CH2 的 6 个算法，同时 `ClassicDetectLab` 自动处于 HOG 模式。
4. **旧路由兼容验证**：测试 `resolveLegacyModuleRoute` 对 `/module/m6-video-tracking?lab=flow-i3d&view=i3d` 精准解析到 `/chapter/ch8-action?entry=i3d-action`，对 `/module/m3-segmentation?lab=canny-slic&view=slic` 精准解析到 `/chapter/ch4-segmentation?entry=slic-superpixel`。

### 4.2 构建与测试命令
```powershell
npm test
npm run build
```
要求：
- Vitest 全部测试 100% 通过（0 失败）。
- `tsc -b && vite build` 零 TypeScript 错误、零构建警告报错。

### 4.3 浏览器视觉与交互验收要点（`npm run dev` 或 `npm run preview`）
- [ ] **首页第一眼**：Hero 星座粒子动效 + CH1 四层实时剧场 60fps 运转正常。
- [ ] **卡片特效全面回归**：鼠标划过 CH2–CH7 与 CH8 卡片时，均可见 3D 微微倾斜、光标内聚光晕、边缘流光边框、顶部动态 Micro-SVG 加速。
- [ ] **悬浮预览浮层**：悬停任意章节卡片内的实验条目，正确弹出毛玻璃预览卡（含引擎徽章、简介、标签），靠近屏幕边缘时不裁切，页面滚动时自动消失。
- [ ] **对称美感**：桌面端 CH2–CH7 为整齐 3×2 网格，CH8 为全宽双栏特色卡；窄屏（`<= 1100px` / `<= 620px`）自动平滑折叠无横向滚动条。
- [ ] **全站章节一致不跳戏**：顶部导航栏单行整齐排布 `知识总览 + CH2–CH8`；从 CH2 进入「HOG 描述子」或从 CH8 进入「I3D」，顶栏高亮与内页 Tab 栏均严格停留在当前章节。
- [ ] **知识星图可点击导航**：切换 CH2–CH8 筛选胶囊正确高亮对应节点与连线；点击任意星图节点可直接跳转至对应章节实验。
