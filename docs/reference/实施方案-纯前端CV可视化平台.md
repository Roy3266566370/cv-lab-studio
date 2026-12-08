# 纯前端计算机视觉算法过程可视化平台（CV-Lab Studio）实施方案

> **文档用途**：本实施方案为**可直接交由研发 Agent 分阶段执行**的工程与交互规格书。  
> **视觉基准**：严格采用 [cv-theme-preview.html](./cv-theme-preview.html) 中已确认的 **方案 B「镜头镀膜 · Spectral Glass」** 浅色科技风，并在算法主舞台保留 **「外浅内暗观察窗 / 纯浅色画布」一键切换开关**。  
> **项目位置**：直接部署于当前工作区根目录 `E:\代码\计算机视觉大作业\`。

---

## 0. 给执行 Agent 的核心约束（红线规则）

在执行任何阶段前，实施 Agent **必须严格遵守**以下规则：

1. **纯前端零后端**：本项目不引入任何后端服务（FastAPI/Node API/MySQL），构建产物为纯静态 `dist/`，配置 `base: './'` 与 `HashRouter`，保证 `npm run build` 后通过 `npm run preview`、GitHub Pages、Vercel 或本地静态服务均可离线独立运行。
2. **根目录共存与隔离**：
   - 新前端工程的 `package.json`、`index.html`、`vite.config.ts`、`tsconfig.json`、`src/`、`public/`、`scripts/` 直接创建在根目录 `E:\代码\计算机视觉大作业\`。
   - **严禁删除、修改或引用**根目录已有的旧目录 `cv-vis-platform/`、课程课件 `*.pdf`、对比原型 `cv-theme-preview.html` 以及 `.arts/`、`.codeartsdoer/`。
   - 必须在 `tsconfig.json` 的 `exclude`、`vite.config.ts` 的监听/优化配置和 `.gitignore` 中明确忽略 `cv-vis-platform` 与 `*.pdf`，防止类型检查或构建扫描到旧项目。
3. **实验源目录严格只读**：`E:\代码\计算机视觉实验` 仅作为开发期离线导出脚本的**只读数据源**，严禁写入、修改或删除其中任何文件，也不得改动其 Python 虚拟环境。
4. **过程可视化优先于静态展示**：禁止把算法页做成“左原图 + 右静态截图”的画廊。每个算法必须以**步进流程（Step 1 → Step N）+ 动态过程可视化 + 参数即时联动 + 公式/伪代码同步高亮**呈现。
5. **中文优先规范**：所有面向用户的界面文案、步骤说明、注释、报错提示均使用自然流畅的简体中文；代码标识符保持规范英文。

---

## 1. 根目录规划与工程架构

```text
E:\代码\计算机视觉大作业\
├── cv-vis-platform/                 # [保留勿动] 旧项目目录（tsconfig/vite 需排除）
├── 计算机视觉chp*.pdf                # [保留勿动] 课程课件
├── cv-theme-preview.html            # [视觉基准] 方案 B 视觉参考原型
├── 实施方案-纯前端CV可视化平台.md     # [本文档] 执行总规约
│
├── index.html                       # [新建] 前端入口
├── package.json                     # [新建] React 19 + Vite 6 + TS 5 + Tailwind v4
├── tsconfig.json                    # [新建] exclude 必须含 ["cv-vis-platform", "dist"]
├── vite.config.ts                   # [新建] base: './'，配置 worker 与分包
├── vitest.config.ts                 # [新建] 算法核单元测试配置
├── scripts/
│   └── export_lab_assets.py         # [新建] 一次性只读资产导出脚本（不参与运行期）
├── public/
│   ├── data/                        # [脚本生成] 轻量化真实实验数据包（总计建议 < 15MB）
│   │   ├── manifest.json            # 全局资产索引与缺失告警记录
│   │   ├── samples/                 # 精选实验样例图（压缩 PNG/WebP，长边 ≤ 960px）
│   │   ├── m1-stitch/               # SIFT 特征点、匹配对、拼接对比资产
│   │   ├── m2-classify/             # BoVW metrics/混淆矩阵 + CIFAR-100 manifest
│   │   ├── m3-fcn/                  # FCN-32s/16s/8s rider 图与 Loss/mIoU 日志
│   │   ├── m4-detection/            # YOLO/Faster/Mask R-CNN 归一化检测框 JSON + 车辆序列图 + Solvay 合影
│   │   └── m5-face/                 # RetinaFace 5 关键点 + FaceNet 合影裁剪与 128D 特征/距离矩阵
│   └── models/
│       └── lenet5-weights.json      # [脚本生成] LeNet-5 轻量权重（~200KB，含量化/FP32）
└── src/
    ├── main.tsx
    ├── App.tsx                      # HashRouter + 汇报模式(PresentationContext)
    ├── styles/
    │   ├── tokens.css               # 方案 B「镜头镀膜」CSS 变量与语义色
    │   └── global.css               # 玻璃态、镀膜光晕、等宽数字排版
    ├── core/
    │   ├── types.ts                 # 模块/算法/步骤/参数/检测框统一类型定义
    │   ├── registry.ts              # 【核心扩展点】声明式模块注册中心
    │   ├── assetLoader.ts           # 带缓存与兜底提示的静态 JSON/图像加载器
    │   ├── algorithms/              # L1 纯 TS 实时算法核（全白盒、可单测）
    │   │   ├── imageOps.ts          # 灰度、伽马、2x3 仿射变换、双图融合
    │   │   ├── convolution.ts       # 空间滤波与 Roberts/Prewitt/Sobel/Laplacian
    │   │   ├── canny.ts             # Canny 5 步拆解（高斯、梯度方向、NMS、双阈值滞后连接）
    │   │   ├── clustering.ts        # Mean Shift（2D 轨迹 + 图像版）、SLIC 超像素、K-Means
    │   │   ├── deconv.ts            # 转置卷积（stride / kernel / weight 动态展开）
    │   │   ├── detection.ts         # 积分图 O(1) 求和、Haar 响应、IoU、实时 NMS
    │   │   ├── ransac.ts            # RANSAC 4 点采样迭代过程记录
    │   │   └── lenetInference.ts    # L2 纯 TS LeNet-5 前向推理 + 逐层 Feature Map 输出
    │   └── workers/
    │       └── cv.worker.ts         # 耗时像素算子异步 Worker（SLIC / 图像 Mean Shift）
    ├── components/
    │   ├── layout/
    │   │   ├── TopNav.tsx           # 悬浮磨砂顶栏 + 2px 棱镜光带 + 汇报模式切换
    │   │   └── PrismBackdrop.tsx    # 方案 B 镀膜光晕 + 首页特征点微星座交互 Canvas
    │   ├── workbench/
    │   │   ├── AlgorithmWorkbench.tsx   # 统一算法解剖台三区骨架
    │   │   ├── PipelineStepper.tsx      # 步骤条 + 播放/暂停/倍速 + 键盘 ←/→/Space 控制
    │   │   ├── CanvasViewport.tsx       # 像素刻度尺 + 悬浮探针 HUD + 【外浅内暗/纯浅色】切换开关
    │   │   ├── SplitCompare.tsx         # 卷帘对比组件（融合前后、分割掩码对比）
    │   │   ├── FormulaCodeCard.tsx      # 随步骤同步高亮的公式与核心伪代码卡片
    │   │   └── SamplePicker.tsx         # 预设实验样图选择 + 本地上传自定义图片
    │   └── charts/
    │       ├── MetricChart.tsx          # ECharts 按需封装（折线/柱状/散点）
    │       └── MatrixHeatmap.tsx        # 交互式混淆矩阵 / 欧氏距离热力矩阵
    ├── modules/
    │   ├── m1-basics-features/      # 模块 1：像素仿射、卷积显微镜、SIFT+RANSAC 拼接
    │   ├── m2-classification/       # 模块 2：BoVW 词袋、LeNet-5 手写实时推理、CIFAR 看板
    │   ├── m3-segmentation/         # 模块 3：Mean Shift 漂移、Canny/SLIC、转置卷积 + FCN
    │   ├── m4-detection/            # 模块 4：Viola-Jones/HOG、YOLO 网格 NMS、Faster/Mask R-CNN
    │   ├── m5-recognition/          # 模块 5：RetinaFace 5 点对齐 + FaceNet 嵌入与距离矩阵
    │   └── m6-extension/            # 模块 6：后续新上机预留标准模板
    └── pages/
        ├── HomeAtlas.tsx            # 首页：CV 知识脉络总览卡片 + 特征点星座 Hero
        └── ModulePage.tsx           # 通用模块页（顶部算法 Tab 切换 + 解剖台挂载）
```

---

## 2. 视觉设计规格（方案 B「镜头镀膜 · Spectral Glass」）

参考 [cv-theme-preview.html](./cv-theme-preview.html) 中 `data-theme="spectral"` 的精确参数：

### 2.1 设计 Token（写入 `src/styles/tokens.css`）

```css
:root {
  /* 字体与数字对齐 */
  --font-sans: "Inter", "HarmonyOS Sans SC", "PingFang SC", "Microsoft YaHei", system-ui, sans-serif;
  --font-mono: "JetBrains Mono", "Cascadia Code", "Fira Code", Consolas, monospace;

  /* 方案 B：镜头镀膜浅色底与磨砂玻璃层级 */
  --bg-page: #FAFBFD;
  --bg-surface: rgba(255, 255, 255, 0.78);
  --bg-surface-solid: #FFFFFF;
  --bg-surface-alt: rgba(241, 245, 255, 0.72);
  --bg-glass: rgba(255, 255, 255, 0.68);
  --bg-stage-light: #F3F6FC;
  --bg-stage-dark: #11162B;

  /* 文字层级 */
  --text-primary: #111827;
  --text-secondary: #4B5563;
  --text-muted: #6B7280;

  /* 边界与圆角 */
  --border-subtle: rgba(148, 163, 184, 0.28);
  --border-strong: rgba(99, 102, 241, 0.35);
  --radius-card: 20px;
  --radius-inner: 14px;
  --radius-pill: 999px;

  /* 主辅科技色与棱镜光带 */
  --accent-primary: #4F46E5;          /* 光谱靛紫 */
  --accent-primary-soft: rgba(79, 70, 229, 0.09);
  --accent-secondary: #06B6D4;        /* 棱镜青 */
  --accent-secondary-soft: rgba(6, 182, 212, 0.11);
  --accent-gradient: linear-gradient(90deg, #06B6D4 0%, #6366F1 50%, #EC4899 100%);
  --btn-gradient: linear-gradient(135deg, #4F46E5 0%, #06B6D4 100%);

  /* 弥散柔和阴影 */
  --shadow-card: 0 14px 36px -16px rgba(79, 70, 229, 0.14), 0 1px 2px rgba(15, 23, 42, 0.03);
  --shadow-hover: 0 22px 44px -14px rgba(79, 70, 229, 0.22), 0 0 0 1px rgba(99, 102, 241, 0.25);

  /* 全站统一 CV 算法语义色 */
  --sem-inlier: #059669;              /* 内点 / NMS 保留 / 正样本 / 识别通过 */
  --sem-outlier: #E11D48;             /* 外点 / NMS 抑制 / 强边缘 / 拒识 */
  --sem-anchor: #D97706;              /* 滑窗 / Anchor / 弱边缘 / RPN Proposal */
  --sem-mask: #7C3AED;                /* 分割掩码 / 关键点 / Embedding 簇 */
}
```

### 2.2 关键视觉交互约定

1. **镀膜背景光晕**：仅在首页顶部与顶栏附近柔和呈现（青 `#67E8F9` / 靛 `#A5B4FC` / 粉 `#F472B6` 极低透明度径向渐变）；进入具体算法解剖台后自动弱化，确保图像色彩不被干扰。
2. **外浅内暗局部观察窗（保留切回浅色开关）**：
   - `CanvasViewport` 组件右上角**常驻「暗室观察窗 / 浅色画布」切换开关**（`darkSlot: boolean`）；
   - 对于边缘图（Sobel/Canny）、热力图（HOG 车辆热力图）、特征图激活（LeNet Feature Map）、SIFT 荧光连线等深底高对比场景，默认 `darkSlot = true`（`#11162B`）；普通彩色原图、2D 散点聚类（Mean Shift）等默认 `darkSlot = false`（`#F3F6FC`）；用户可随时一键切换。
3. **等宽对齐与探针 HUD**：所有动态数值、坐标、矩阵、阈值必须施加 `font-family: var(--font-mono); font-variant-numeric: tabular-nums;`，画布附带 `X/Y` 像素刻度尺与悬浮毛玻璃像素探针。
4. **课堂汇报演示模式**：顶栏提供「演示模式」按钮（快捷键 `F`），开启后隐藏非核心装饰，放大主舞台，支持 `← / →` 切步骤、`Space` 播放/暂停动画。

---

## 3. 三层纯前端引擎与真实上机资产映射

### 3.1 引擎分层策略

- **L1 实时真算层（Pure TS + Canvas 2D + Web Worker）**：
  覆盖所有经典图像与几何算法，**不引入 OpenCV.js**，确保体积极小且每一步中间张量透明可绘，支持本地上传任意图片。
- **L2 浏览器轻推理层（Pure TS LeNet-5 前向核）**：
  从 `E:\代码\计算机视觉实验\lenet\pretrained\LeNet-teacher.keras` 导出轻量 JSON 权重（约 200KB），在前端实现精确的 `Conv2D(6,5,same,tanh) → AvgPool(2) → Conv2D(16,5,valid,tanh) → AvgPool(2) → Flatten → Dense(120,tanh) → Dense(84,tanh) → Dense(10,softmax)` 推理，实时输出每层 Feature Map。
- **L3 真实实验过程回放层（Static Trace Bundle）**：
  通过 `scripts/export_lab_assets.py` 将重型实验产物整理为标准化前端 JSON，前端在 Canvas/SVG 中进行**实时二次交互**（如实时改阈值重跑 NMS、实时改距离阈值重判身份、实时卷帘对比、实时悬停查网格概率）。

### 3.2 真实上机资产导出映射表（供 `scripts/export_lab_assets.py` 实现）

> **重要 Schema 提醒**：经实测核对，上机 5 三个检测模型的 JSON 坐标格式不完全一致，导出脚本**必须全部归一化为 `[x1, y1, x2, y2]`（`box_xyxy`）**！

| 目标目录 (`public/...`) | 只读来源路径 (`E:\代码\计算机视觉实验\...`) | 导出处理要求与注意事项 |
| :--- | :--- | :--- |
| `data/samples/` | `image\lena.png`, `image\cat.png`, `image\fusion1.png`, `image\fusion2.png`, `image2\Eiffel_1.jpg`, `image2\in1.png`, `image2\in2.png` | 统一缩放长边 ≤ 720px，PNG/JPEG 压缩 |
| `data/m1-stitch/` | `image2\in1.png`, `in2.png`, `sift_kp_img1.png`, `sift_kp_img2.png`, `sift_good_matches.png`, `sift_inlier_matches.png`, `sift_overlap_vis.png` | 同步样例拼接中间产物，并生成一组结构化匹配点 JSON（支持前端交互式 Ratio/RANSAC 动画） |
| `data/m2-classify/` | `Bag-of-Visual-Words-master\results\20261029-201809-feature-comparison\metrics.json`, `*-confusion.csv`, `comparison.csv`；`pytorch-cifar100-master\images\manifest.json` 及样图 | 解析 7 类场景（`city, face, green, house_building, house_indoor, office, sea`）的 SIFT50/KAZE50/Fusion100 指标与混淆矩阵 |
| `models/lenet5-weights.json` & `data/m2-classify/lenet/` | `lenet\pretrained\LeNet-teacher.keras`, `lenet\pretrained\metrics.json`, `lenet\images\mnist-0..9.png`, `个人手写.jpg` | 提取各层卷积核与全连接权重（保留 4 位小数控体积 ≤ 400KB）；如当前 Python 环境无 TensorFlow/h5py，需通过 `zipfile + h5py` 读取 `.keras` 内部 `model.weights.h5` 或生成清晰错误提示与备用预设权重 |
| `data/m3-fcn/` | `上机4_练习6_结果\lab6_output\03_rider_input.png`, `04_rider_ground_truth.png`, `05_fcn32/16/8_pred_label.png`, `metrics.json`, `fullres_acc.json` | 完整保留实测全分辨率精度（`fcn32: 92.58%`, `fcn16: 96.97%`, `fcn8: 97.63%`）及 5 轮 Loss/mIoU 曲线 |
| `data/m4-detection/` | `上机5\yolo_v3-master\course_support\outputs\yolov3_prediction.json` + `imgs\traffic.jpeg` + `coco.names`；`上机5\py-faster-rcnn-master\course_support\course_predictions.json` + `course_predictions\*.jpg`；`上机5\Mask_RCNN-master\course_support\mask_rcnn_*_prediction.json` + `*.jpg`；`上机6\上机练习2\images\solvay-conference.jpg`；`上机6\练习1\vehicle-detection\test_series\series1..6.jpg` | **关键归一化**：<br>① YOLOv3 为 `box_xyxy`，需通过 `coco.names` 补全 `class_name`；<br>② Faster R-CNN 为 `results[].detections[].box_xyxy`；<br>③ **Mask R-CNN 为 `box_yxyx: [y1, x1, y2, x2]`，导出时必须交换转为 `box_xyxy: [x1, y1, x2, y2]`** |
| `data/m5-face/` | `上机6\人脸识别\result.jpg`, `result_group.jpg`；`上机6\Retinaface\Pytorch_Retinaface\test.jpg` | 导出演示图与结构化 JSON（包含人脸框、5 关键点坐标、裁剪缩略图、128D 归一化特征向量或 2D 投影坐标、对称欧氏距离矩阵） |

---

## 4. 模块与算法交互详细规格（5 + 1 模块）

每个模块在 `src/core/registry.ts` 中通过统一接口声明，内部多个算法通过 `ModulePage` 顶部的平滑胶囊 Tab 切换。

### 模块 1：图像基础与特征拼接（`m1-basics-features`）
1. **像素探针与仿射变换沙盒（L1）**
   - 步骤：`通道拆解（RGB/Gray/Gamma）` → `2×3 仿射矩阵联动` → `双图加权融合`
   - 交互：滑块调平移/旋转/缩放/错切/Gamma/融合权重 `α`，实时更新公式矩阵数值与 Canvas；支持上传自定义图片。
2. **空间滤波与边缘算子“卷积显微镜”（L1）**
   - 步骤：`原图采样` → `3×3 / 5×5 卷积核滑窗动画` → `水平/垂直梯度 Gx/Gy` → `边缘幅值合成`
   - 交互：切换均值/高斯/Roberts/Prewitt/Sobel/Laplacian 核；滑窗动画运行时右侧实时展开 `局部像素 × 核权重 = 输出值` 计算过程，可暂停并点击画布任意像素定点查看。
3. **SIFT 特征与全景拼接流水线（L1 + L3）**
   - 步骤：`DoG 尺度空间` → `关键点与主方向` → `Ratio Test 特征匹配` → `RANSAC 迭代投票` → `透视对齐与羽化融合`
   - 交互：拖动 Lowe's Ratio 阈值实时筛除匹配连线；播放 RANSAC 每轮随机采样 4 对点、绿线内点/红线外点变化及单应矩阵 `H` 收敛；最后一步提供卷帘对比直接拼接 vs 距离变换加权融合。

### 模块 2：图像分类与特征表达（`m2-classification`）
1. **BoVW 视觉词袋流水线（L1 + L3）**
   - 步骤：`局部特征采样` → `K-Means 视觉词典聚类动画` → `特征量化落桶（词频直方图）` → `SVM 分类与多特征消融对比`
   - 交互：可调词典大小 `K` 观看 2D 特征点聚类与逐点落桶直方图动画；底部切换查看真实实验的 `SIFT50 / KAZE50 / SIFT50+KAZE50 / SIFT100 / KAZE100` 交互式混淆矩阵与准确率。
2. **LeNet-5 手写实时白盒推理台（L2 · 核心亮点）**
   - 步骤：`28×28 手写画板输入` → `Conv1(6) & Pool1 特征图` → `Conv2(16) & Pool2 特征图` → `全连接 Softmax 预测 & 加层改进对比`
   - 交互：鼠标/触屏手写数字或一键加载 MNIST 0–9 样图，**毫秒级在浏览器内真跑前向推理**，以热力图展开所有卷积层通道激活；右侧支持切换对比“原版 LeNet”与“加层 Conv(16,3×3) 改进版”的网络结构 SVG、参数增量（`+2320` / `+3.76%`）与实测曲线。
3. **CIFAR-100 ResNet-18 看板（L3）**
   - 交互：200 轮训练曲线（标注第 194 轮最佳点）+ 16 张真实测试样图点击查看预测类别与 Top-5 概率分布。

### 模块 3：图像语义分割（`m3-segmentation`）
1. **Mean Shift 密度漂移实验室（L1）**
   - 模式 A（2D 散点漂移）：画布点击加点、调 `Radius`，播放每个点的搜索圆与质心向局部密度峰值漂移的完整轨迹线与收敛簇统计。
   - 模式 B（图像色彩分割）：Web Worker 实时计算轻量色彩空间 Mean Shift，调带宽观察色块平滑与区域合并。
2. **Canny 5 步解剖 & SLIC 超像素迭代（L1）**
   - **Canny**：5 步切分（灰度 → 高斯滤波调 `σ` → 梯度幅值与方向色图 → **NMS 细化局部对比** → **双阈值强/弱/抑制三色滞后连接**）。
   - **SLIC**：调超像素数 `K` 和紧密度 `M`，Web Worker 异步迭代展示种子中心与超像素边界从均匀网格逐步贴合物体轮廓。
3. **转置卷积动画 + FCN-32s/16s/8s 跳跃连接（L1 + L3）**
   - 上半区：交互式转置卷积计算网格（调 `stride ∈ {1,2,4}`、`kernel ∈ {1,2,3}`、`weight`），动态高亮输入元素铺开与重叠累加过程。
   - 下半区：FCN 跳跃连接 SVG 拓扑（点击 `Pool5/Pool4/Pool3` 联动切换右侧 `rider` 分割掩码卷帘对比）+ 真实 5 轮 Loss / mIoU 曲线与全分辨率精度对照。

### 模块 4：目标检测演进（`m4-detection`）
1. **传统检测双秀：Viola-Jones & HOG+SVM 车辆检测（L1 + L3）**
   - **Viola-Jones**：在图像/网格上自由拖拽矩形框，高亮积分图 4 个角点并实时演算 `Sum = D - B - C + A`；右侧演示 `2 → 10 → 25` 三级联漏斗逐步提前淘汰背景窗口的动画（附 Solvay 会议合影滑窗演示）。
   - **HOG+SVM 车辆热力图**：播放公路序列帧多尺度滑窗命中 → 叠加热力图 → 拖动热力图阈值滑块实时观察“去误检 vs 远车漏检”。
2. **单阶段检测解剖：YOLOv1 / YOLOv3（L1 + L3）**
   - 步骤：`特征网格划分` → `多尺度候选框预测` → `置信度过滤` → `前端实时 NMS 抑制`
   - 交互：在真实 `traffic.jpeg` 上开关网格，悬停网格查看预测类别概率；拖动 Confidence 与 NMS IoU 滑块，**前端实时运行 NMS**，以绿实线（保留）与红虚线（抑制）动态展示过滤过程。
3. **两阶段检测与实例分割：Faster R-CNN / Mask R-CNN（L3 + L1）**
   - 步骤：`Backbone + FPN 金字塔` → `Anchor 生成示意` → `RPN Proposal 筛选` → `RoI 精分类回归（实时阈值）` → `Mask R-CNN 实例掩码叠加`
   - 交互：基于真实 `course_predictions.json` 与 `mask_rcnn_*_prediction.json`，支持点击任意目标框高亮其类别、置信度、面积与实例掩码层开关。

### 模块 5：生物特征与人脸识别（`m5-recognition`）
1. **端到端人脸识别流水线：RetinaFace → 关键点对齐 → FaceNet（L1 + L3）**
   - 步骤：`人脸框与 5 关键点检测` → `相似变换仿射对齐动画` → `128D Embedding 2D 投影簇` → `欧氏距离矩阵与阈值拒识`
   - 交互：点击合影中任意一张人脸，播放基于双眼/鼻尖/嘴角 5 关键点矫正为正面的动画；点击对称欧氏距离矩阵任意单元格对比两张脸及距离值；**拖动距离阈值 `τ`**，实时刷新矩阵的绿色（同一人）/ 红色（未知身份拒识）判定边界。

### 模块 6：后续新上机预留扩展槽（`m6-extension`）
- 提供标准 `ExtensionPlaceholder.tsx` 与 `README-ADD-MODULE.md` 接入说明：后续新增上机只需在 `src/modules/` 新建目录并在 `src/core/registry.ts` 追加 1 条注册项，首页图谱与顶栏路由自动生效。

---

## 5. 分阶段实施计划与阶段验收门禁（供执行 Agent 逐步推进）

> **执行建议**：请按 **阶段 1 → 阶段 2 → 阶段 3 → 阶段 4** 严格顺序实施。每完成一个阶段，**必须通过该阶段的验收门禁命令**后，再进入下一阶段。

---

### 阶段 1：根目录骨架、方案 B 视觉系统、通用解剖台与真实资产导出

#### 1.1 具体任务清单
1. **初始化工程（根目录 `E:\代码\计算机视觉大作业\`）**：
   - 创建 `package.json`（依赖：`react`, `react-dom`, `react-router-dom`, `framer-motion`, `lucide-react`, `echarts`；开发依赖：`vite`, `@vitejs/plugin-react`, `typescript`, `tailwindcss`, `@tailwindcss/vite`, `vitest`, `@testing-library/react`, `jsdom`）。
   - 创建 `tsconfig.json`（务必 `exclude: ["cv-vis-platform", "dist", "node_modules"]`）、`vite.config.ts`（`base: './'`，配置忽略 `cv-vis-platform`）、`vitest.config.ts`、`index.html`、`.gitignore`。
2. **落地「方案 B · 镜头镀膜」设计系统**：
   - 编写 `src/styles/tokens.css` 与 `src/styles/global.css`（精确复刻第 2 节 Token 与 `tabular-nums`）。
   - 实现 `src/components/layout/TopNav.tsx`（磨砂玻璃顶栏 + 2px 棱镜光带 + 模块快捷导航 + 演示模式开关）与 `PrismBackdrop.tsx`（镀膜光晕 + 首页可交互特征点微星座 Canvas）。
3. **搭建统一算法解剖台组件库**：
   - 实现 `AlgorithmWorkbench.tsx`、`PipelineStepper.tsx`（含播放/暂停/倍速与键盘 `←/→/Space`）、`CanvasViewport.tsx`（含像素刻度尺、悬浮探针 HUD、**外浅内暗/纯浅色一键切换开关**）、`SplitCompare.tsx`、`FormulaCodeCard.tsx`、`SamplePicker.tsx`。
   - 实现 `src/core/types.ts`、`src/core/registry.ts`（注册全部 5+1 模块元信息）、`src/core/assetLoader.ts`、`src/pages/HomeAtlas.tsx`、`src/pages/ModulePage.tsx` 与 `src/App.tsx`。
4. **编写并运行离线资产导出脚本**：
   - 编写 `scripts/export_lab_assets.py`，只读读取 `E:\代码\计算机视觉实验` 按第 3.2 节规范导出所有静态样图、归一化 JSON、FCN 产物及 `public/models/lenet5-weights.json`，并写入 `public/data/manifest.json` 记录资产完整性。

#### 1.2 阶段 1 验收门禁（Stage 1 Gate）
- [ ] `npm run build` 零 TypeScript / Vite 报错，且未扫描 `cv-vis-platform/`。
- [ ] 运行 `python scripts/export_lab_assets.py` 成功生成 `public/data/manifest.json` 及各模块资产目录，`E:\代码\计算机视觉实验` 无任何文件改动。
- [ ] `npm run dev` 启动后，首页完整呈现方案 B「镜头镀膜」风格、交互式特征点微星座与 5+1 模块卡片，点击任意模块可正常路由进入。
- [ ] `CanvasViewport` 的「外浅内暗 / 纯浅色」开关与像素探针 HUD 工作正常。

---

### 阶段 2：L1 实时算法核与标杆模块（模块 1 & 模块 3）

#### 2.1 具体任务清单
1. **实现 L1 实时算法核 + Web Worker + 单元测试**：
   - 编写 `imageOps.ts`（灰度、伽马、2×3 仿射变换、双图融合）、`convolution.ts`（均值/高斯/Roberts/Prewitt/Sobel/Laplacian 及局部窗口乘加明细）、`ransac.ts`（模拟/真实特征点集 RANSAC 迭代状态记录）。
   - 编写 `canny.ts`（完整 5 步输出：灰度、高斯、梯度幅值与方向、NMS 细化、双阈值滞后连接三色分类）、`clustering.ts`（Mean Shift 2D 轨迹记录 + 轻量化图像分割、SLIC 超像素迭代、K-Means）、`deconv.ts`（转置卷积步长与重叠累加明细）。
   - 将 SLIC 与图像 Mean Shift 封装进 `src/core/workers/cv.worker.ts` 避免阻塞 UI 主线程。
   - 在 `src/core/algorithms/__tests__/` 编写 Vitest 单测覆盖上述核心算子。
2. **完整实现模块 1（`src/modules/m1-basics-features/`）**：
   - `AffinePixelLab.tsx`（通道/伽马 + 2×3 矩阵实时联动 + 双图融合）
   - `ConvolutionMicroscopeLab.tsx`（3×3 / 5×5 滑窗动画 + 逐项乘加展开 + 局部暗室对比梯度）
   - `SiftStitchLab.tsx`（5 步解剖 + Ratio 阈值滑块 + RANSAC 4 点内外点迭代动画 + 卷帘对比羽化融合）
3. **完整实现模块 3（`src/modules/m3-segmentation/`）**：
   - `MeanShiftLab.tsx`（2D 交互加点漂移轨迹动画 + 图像色彩聚类分割）
   - `CannySlicLab.tsx`（Canny 5 步解剖 + SLIC `K/M` 参数实时超像素迭代）
   - `DeconvFcnLab.tsx`（交互式转置卷积网格动画 + FCN-32s/16s/8s 跳跃连接 SVG 联动卷帘对比与真实 Loss/mIoU 曲线）

#### 2.2 阶段 2 验收门禁（Stage 2 Gate）
- [ ] `npx vitest run` 全部 L1 算法单测通过。
- [ ] 模块 1 与模块 3 共 6 个互动实验室均可流畅播放步骤动画、上传自定义图片、切换暗室/浅色画布，无控制台报错与卡顿。
- [ ] FCN 页面正确展示真实实验精度（`92.58% / 96.97% / 97.63%`）与 5 轮曲线。

---

### 阶段 3：L2 轻推理亮点与高阶视觉模块（模块 2、模块 4 & 模块 5）

#### 3.1 具体任务清单
1. **实现 L2 LeNet-5 推理核与检测算法核 + 单元测试**：
   - 编写 `src/core/algorithms/lenetInference.ts`（加载 `public/models/lenet5-weights.json`，执行前向推理并返回 `conv1`, `pool1`, `conv2`, `pool2`, `fc1`, `fc2`, `probs` 全部中间张量），编写单测验证加载真实 MNIST 样图预测准确率 ≥ 90%。
   - 编写 `src/core/algorithms/detection.ts`（二维积分图构建与 `O(1)` 矩形求和、Haar 特征响应、IoU 与贪心 NMS 返回 `{kept, suppressed, trace}`），补充单测验证积分图与暴力求和结果完全一致、NMS 逻辑正确。
2. **完整实现模块 2（`src/modules/m2-classification/`）**：
   - `BovwLab.tsx`（2D K-Means 聚类成词典动画 + 特征逐点落桶直方图 + 真实 SIFT50/KAZE50/Fusion100 交互混淆矩阵）
   - `LeNetStudioLab.tsx`（28×28 丝滑手写画板 + MNIST 预设样图 + 实时逐层 Feature Map 热力图展开 + 原版/加层版结构对比与曲线）
   - `CifarBoardLab.tsx`（CIFAR-100 200 轮训练曲线 + 16 张真实测试样图预测概率看板）
3. **完整实现模块 4（`src/modules/m4-detection/`）**：
   - `ClassicDetectLab.tsx`（Viola-Jones 拖拽矩形 4 角点积分图实时演算 + `2→10→25` 级联淘汰漏斗动画 + HOG/SVM 车辆滑窗热力图阈值调节）
   - `YoloLab.tsx`（叠加网格 + 悬停格子查概率 + 基于真实 `yolov3_prediction.json` 的 Confidence & NMS IoU 实时过滤动画）
   - `RcnnLab.tsx`（Faster R-CNN / Mask R-CNN 5 步回放：FPN → Anchor → RPN → RoI 精修 → Mask 实例掩码分层开关）
4. **完整实现模块 5（`src/modules/m5-recognition/`）**：
   - `FaceRecognitionLab.tsx`（RetinaFace 检测框与 5 关键点开关 → 点击任意人脸播放 5 点相似变换仿射对齐动画 → 2D Embedding 簇散点 + 对称欧氏距离热力矩阵 + 距离阈值 `τ` 实时判定同人/拒识）

#### 3.2 阶段 3 验收门禁（Stage 3 Gate）
- [ ] `npx vitest run` 全部单测（含 LeNet 推理核、积分图、NMS）通过。
- [ ] 在 LeNet 手写画板手写数字 `0–9`，能毫秒级输出正确预测并实时刷新 6 通道 / 16 通道 Feature Map 热力图。
- [ ] YOLO / Faster R-CNN / Mask R-CNN 所有检测框坐标对齐准确（无 `yxyx` 颠倒问题），拖动阈值滑块可实时观察保留框与抑制框变化。
- [ ] FaceNet 距离矩阵保持主对角线为 `0` 且关于主对角线对称，拖动阈值 `τ` 时同人/未知身份判定实时联动。

---

### 阶段 4：扩展槽模板、课堂汇报模式与全量验收

#### 4.1 具体任务清单
1. **完善模块 6 预留扩展槽（`src/modules/m6-extension/`）**：
   - 实现风格统一的预留占位页，并附带 `README-ADD-MODULE.md` 写明新增第 7 次上机（如目标跟踪/多目视觉）的 3 步标准接入流程。
2. **打磨课堂汇报演示模式与细节体验**：
   - 全局快捷键：`F` 切换演示模式（隐藏非核心元素、扩大画布）；算法页内 `← / →` 切换步骤、`Space` 播放/暂停动画。
   - 检查 `1366×768`（教室常见投影分辨率）与 `1920×1080` 下无横向溢出、无文字重叠；ECharts 按需引入并对路由做 `React.lazy` 懒加载优化首屏体积。
3. **全量构建与静态预览验收**：
   - 运行 `npm run test` → `npm run build` → `npm run preview`，在无网络/无后端环境下逐一走查首页 + 全部 5 个模块共 13 个算法实验室。

#### 4.2 最终验收标准（Final Acceptance）
- [ ] `npm run test` 与 `npm run build` 均退出码为 `0`，无 TS 警告与打包错误。
- [ ] 静态预览下零 404 资源请求、零未捕获控制台异常。
- [ ] 全站统一保持 **方案 B「镜头镀膜」** 浅色科技风，且每个算法画布均保留可随时切换的 **「外浅内暗观察窗 / 浅色画布」** 开关。
- [ ] `E:\代码\计算机视觉实验`、`cv-vis-platform/` 与课程 PDF 文件均未被修改。

---

## 6. 给后续执行 Agent 的分阶段派工提示词（可直接复制使用）

你可以每次开启一个执行 Agent，按以下方式分阶段派工，避免单次上下文过长导致质量下降：

- **派工阶段 1**：  
  > 请阅读根目录的 `实施方案-纯前端CV可视化平台.md` 和视觉参考原型 `cv-theme-preview.html`（方案 B），严格遵守第 0 节红线规则，完整执行 **阶段 1** 的全部任务，并在完成后逐项运行阶段 1 验收门禁验证。
- **派工阶段 2**：  
  > 请阅读 `实施方案-纯前端CV可视化平台.md`，基于当前已完成的阶段 1 代码，执行 **阶段 2**（L1 算法核、Worker、单测以及模块 1 和模块 3 共 6 个算法实验室），完成后运行单测与构建验证并汇报结果。
- **派工阶段 3**：  
  > 请阅读 `实施方案-纯前端CV可视化平台.md`，基于当前代码执行 **阶段 3**（LeNet-5 轻推理核、检测算子核、模块 2、模块 4 与模块 5），重点核对 Mask R-CNN 坐标归一化与 LeNet 手写实时特征图效果，完成后通过阶段 3 验收门禁。
- **派工阶段 4**：  
  > 请阅读 `实施方案-纯前端CV可视化平台.md`，执行 **阶段 4**（M6 扩展模板、汇报模式快捷键、分包优化、1366/1920 响应式检查与全量静态构建验收）。
