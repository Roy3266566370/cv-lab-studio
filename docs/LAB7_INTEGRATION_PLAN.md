# 上机 7（M06 · 视频姿态与目标跟踪）接入实施方案

> **适用对象**：本方案面向接手执行的开发 Agent，提供从原始资产提取、前端纯 TypeScript 算法核编写、4 个交互式实验室页面开发到模块注册与回归验收的端到端工程规范。
>
> **数据来源说明**：严格以 `E:\代码\计算机视觉实验\上机7\` 中的官方实验代码、输入素材与标准运行产物（`reference/` 与 `练习1~3_结果存档/` 下的 JSON / CSV / 图像 / 视频）为准，**不依赖个人实验报告文本**。

---

## 0. 总体架构与执行护栏（必读）

### 0.1 模块合并策略（7 个子实验 → M06 下 4 个精品实验室）
将 `src/core/registry.ts` 中预留的 `m6-extension` 正式激活升级为 **`M06 · CH7 · 视频姿态与目标跟踪`**（`id: 'm6-video-tracking'`），首页 6 个核心模块形成完美的 **3×2 对称网格**，全站交互式实验室由 15 个升级为 **19 个**：

| Lab ID | 页面标题 | 覆盖上机 7 子实验 | 引擎层级 | 核心交互亮点 |
|---|---|---|---|---|
| `pose-compare` | 人体姿态估计：AlphaPose vs OpenPose | `01_alphapose` + `02_openpose` | `L3+L1` | 同图对比 Top-Down (COCO-17) vs Bottom-Up (BODY_25)、关节置信度门控审计、脚部/遮挡 4× 局部放大 |
| `flow-i3d` | 光流场与 3D 动作识别：Optical Flow + I3D | `04_optical_flow` + `03_i3d` | `L1+L3` | 前端纯 TS 实时 Lucas-Kanade 稀疏光流结构张量白盒求解 + HSV 方向色轮 + I3D 三视频对比（含 OOD 误判剖析） |
| `kalman-joints` | 卡尔曼滤波沙盒 & 关节点去抖跟踪 | `05_kalman_filter` + `06_body_joint_kalman` | `L1+L3` | 2D 运动目标预测-更新实时沙盒（支持遮挡丢帧与协方差椭圆膨胀）+ 上机 7 真实 205 帧人体骨架实时去抖 |
| `deepsort-mot` | 多目标跟踪 MOT：YOLOv5 + DeepSORT | `07_yolov5_deepsort` | `L3+L1` | 真实行人跟踪轨迹尾迹回放 + 前端实时联合代价矩阵 (`MatrixHeatmap`) + 匈牙利匹配与轨迹状态机剖析 |

### 0.2 严格工程护栏
1. **严禁拷贝大权重与冗余环境**：禁止将 `.pth`、`.pt`、`.caffemodel`、`.venv`、`upstream/` 拷贝进 `public/`；新增静态资产总目录 `public/data/m6-video/` 控制在 **15 MB 以内**。
2. **复用新版工作台架构**：全部 4 个新实验室必须使用已升级的 `AlgorithmWorkbench`（传入 `controlsSlot`、`analysisSlot`、`formulaSlot`、`insightSlot`、`stageFooterSlot`、`enableMacroTour`）、`ProcessFlowStrip (compact)`、`ScenarioPresetBar`、`MathFormula`（KaTeX）、`AuditFilterPanel` / `MatrixHeatmap` / `MetricChart` / `SubStepScrubber`。
3. **公式书写规范**：所有 `formulaLatex` 中多字符上下标必须显式使用花括号（如 `P_{k|k-1}`、`H_{2\times 4}`、`I_x`、`\lambda_{\min}`），确保经 `MathFormula` 渲染后零报错、零下标截断畸形。
4. **分 Phase 验证**：每个 Phase 完成后运行 `npm run build` 与 `npm run test` 验证通过后再进入下一 Phase。
5. **中文规范**：新增代码注释、UI 文案、预设说明均使用简体中文；文件名与代码标识符保持规范英文。

---

## Phase 1：静态实验资产轻量化导出脚本

> **目标**：编写 `scripts/export_lab7_assets.py`，从 `E:\代码\计算机视觉实验\上机7` 提取干净、紧凑、可直接被前端消费的静态资产至 `public/data/m6-video/`，保证离线静态运行秒开。

### T1.1 资产源路径与输出规范

- **源根目录常量**：
  - `LAB7_ROOT = Path(r"E:\代码\计算机视觉实验\上机7")`
  - `CODE_ROOT = LAB7_ROOT / "第7次上机实验代码" / "第7次上机实验代码"`
- **输出根目录**：`public/data/m6-video/`

脚本需生成以下 5 组资产（并在缺失某可选文件时打印清晰告警，保证幂等重复运行）：

#### 1. 姿态对比资产 (`public/data/m6-video/pose/`)
- **原图拷贝**（4 张双模型同图对照样例）：
  - `person-1.jpg` ← `CODE_ROOT / "01_alphapose/images/person-1.jpg"`
  - `person-2.jpg` ← `CODE_ROOT / "01_alphapose/images/person-2.jpg"`
  - `coco_192.jpg` ← `CODE_ROOT / "01_alphapose/reference/images/COCO_val2014_000000000192.jpg"`
  - `coco_241.jpg` ← `CODE_ROOT / "01_alphapose/reference/images/COCO_val2014_000000000241.jpg"`
- **数据整合输出**：`public/data/m6-video/pose_compare.json`
  - 来源：
    - AlphaPose：`练习1_AlphaPose_结果存档/结果目录副本/20261203-190337-2a2b83_person-1/keypoints.json`、`20261203-190437-5a8ddb_person-2/keypoints.json`，以及 `CODE_ROOT / "01_alphapose/reference/images_keypoints.json"`；
    - OpenPose：`练习2_OpenPose_结果存档/结果目录副本/20261203-195817-4e3597_person-1_web/keypoints/person-1_keypoints.json`、`20261203-194039-297520_person-2_notebook/keypoints/person-2_keypoints.json`，以及 `CODE_ROOT / "02_openpose/reference/images_json/COCO_val2014_000000000192_keypoints.json"` 与 `...0241_keypoints.json`。
  - **统一 JSON Schema**：
    ```ts
    export interface PoseCompareAsset {
      coco17Names: string[];
      coco17Edges: Array<[number, number]>;
      body25Names: string[];
      body25Edges: Array<[number, number]>;
      samples: Array<{
        id: string;
        label: string;
        imageUrl: string;
        width: number;
        height: number;
        /** 推荐局部对比焦点（相对坐标 0~1，如 person-2 指向脚部/遮挡处） */
        focusSpot: { x: number; y: number; note: string };
        alphaPose: Array<{
          bbox: [number, number, number, number];
          detectorScore: number;
          keypoints: Array<[number, number, number]>; // 17×[x,y,score]，坐标保留 1 位小数，score 保留 3 位
        }>;
        openPose: Array<{
          keypoints: Array<[number, number, number]>; // 25×[x,y,score]（由 pose_keypoints_2d 75 维 reshape）
        }>;
      }>;
    }
    ```

#### 2. 光流与相邻帧资产 (`public/data/m6-video/flow/`)
- **连续帧对抽取**（供前端 L1 纯 TS 实时 Lucas-Kanade 计算）：
  - 使用 OpenCV（可调用 `CODE_ROOT / ".venv/Scripts/python.exe"` 或当前 Python 的 `cv2`）从 `CODE_ROOT / "04_optical_flow/images/vtest.mp4"` 抽取 **3 组典型行人运动帧对**（如 `frame 180 & 181`、`frame 320 & 321`、`frame 480 & 481`），等比缩放为 `384×216` 保存为 JPG：`pair0_a.jpg`, `pair0_b.jpg`, `pair1_a.jpg`, `pair1_b.jpg`, `pair2_a.jpg`, `pair2_b.jpg`。
- **L3 稠密光流参考资产拷贝**：
  - `flow_0001.jpg`, `flow_0200.jpg`, `flow_0500.jpg` ← `CODE_ROOT / "04_optical_flow/reference/"`
  - `optical_flow_h264.mp4` (2.91 MB) ← `CODE_ROOT / "04_optical_flow/reference/optical_flow_h264.mp4"`
- **元数据输出**：`public/data/m6-video/optical_flow.json`（含 3 组帧对路径、帧号、宽高、L3 视频路径与关键帧缩略图路径）。

#### 3. I3D 视频动作识别资产 (`public/data/m6-video/i3d/`)
- **视频拷贝**（总计仅 ~1.9 MB，直接拷贝）：
  - `archery.mp4` (0.52 MB) ← `CODE_ROOT / "03_i3d/images/archery.mp4"`
  - `basketball.mp4` (0.09 MB) ← `CODE_ROOT / "03_i3d/images/basketball.mp4"`
  - `pose.mp4` (1.27 MB) ← `CODE_ROOT / "01_alphapose/images/pose.mp4"`
- **时序采样关键帧抽取**：对每个视频均匀抽取 5 张缩略帧（宽 192px JPG，如 `archery_f0.jpg`..`f4.jpg`），用于在界面上直观呈现 I3D 3D 卷积的时间维度输入切片。
- **元数据输出**：`public/data/m6-video/i3d_actions.json`
  - 汇总 `archery.json`（100% `archery`）、`basketball` 的 `predictions.json`（69.1% `shooting basketball`）、`pose` 的 `predictions.json`（40.6% `playing bagpipes`, 30.4% `tai chi`），并为 `pose` 标记 `isOodCase: true` 与客观原因说明（Kinetics-400 词表外动作导致的分布外误判）。

#### 4. 人体关节点卡尔曼去抖资产 (`public/data/m6-video/kalman/`)
- **CSV 压缩转换**：读取 `CODE_ROOT / "06_body_joint_kalman/reference/joint_trajectories.csv"`（3486 行 = 205 帧 × 17 关节），导出紧凑 JSON `public/data/m6-video/body_joint_kalman.json`：
  ```ts
  export interface BodyJointKalmanAsset {
    width: number;  // 由 pose.mp4 读取真实帧宽（约 640/768）
    height: number; // 真实帧高
    fps: number;
    jointNames: string[]; // COCO-17 中文名
    edges: Array<[number, number]>;
    /** keyframeThumbs: 第 0/50/100/200 帧对比缩略图 */
    keyframeUrls: Array<{ frame: number; url: string }>;
    /** 205 帧，每帧 17 个关节：[rawX, rawY, conf, available(0|1), refFiltX, refFiltY] */
    frames: Array<Array<[number, number, number, 0 | 1, number, number]>>;
  }
  ```
- **对比关键帧拷贝**（缩放到最大宽 480px JPG 控制体积）：`comparison_0000.jpg`, `comparison_0050.jpg`, `comparison_0100.jpg`, `comparison_0200.jpg`。

#### 5. YOLOv5 + DeepSORT 多目标跟踪资产 (`public/data/m6-video/mot/`)
- **CSV 压缩转换**：读取 `CODE_ROOT / "07_yolov5_deepsort/reference/tracks.csv"`（4608 行），输出 `public/data/m6-video/deepsort_tracks.json`：
  ```ts
  export interface DeepSortMotAsset {
    width: number;
    height: number;
    fps: number;
    totalFrames: number;
    videoUrl: string;
    keyframeUrls: Array<{ frame: number; url: string }>;
    /** 稀疏帧字典：frameIndex -> Array<[trackId, x1, y1, x2, y2]> */
    frames: Record<string, Array<[number, number, number, number, number]>>;
    /** 预汇总每条 Track 的起止帧与点数，便于右侧审计面板快速渲染 */
    tracksSummary: Array<{
      trackId: number;
      startFrame: number;
      endFrame: number;
      frameCount: number;
      avgSpeedPx: number;
    }>;
  }
  ```
- **背景视频与关键帧**：
  - 拷贝 `frame_0001.jpg`, `frame_0200.jpg`, `frame_0500.jpg`；
  - 从 `vtest.mp4` 导出浏览器可播放的 H.264 轻量化底图视频 `vtest_mot.mp4`（若环境支持转码可压至 ~2.5 MB；否则可直接拷贝 `vtest.mp4` 6 MB 并确认 H.264 编码可在 Chrome/Edge `<video>` 正常解码；如 `vtest.mp4` 为非 H.264 编码导致 `<video>` 无法播放，则**必须**用 OpenCV/ffmpeg 转为 H.264 或抽取每 5 帧一张轻量化 JPG 序列兜底，并在脚本中自检视频编解码器！）。

### T1.2 注册导出脚本命令
- 在 `package.json` 的 `scripts` 中添加：
  `"export-lab7": "python -B scripts/export_lab7_assets.py"`
- 执行导出脚本，检查 `public/data/m6-video/` 总大小与每个 JSON 可正确解析。

### Phase 1 验收标准
- [ ] `public/data/m6-video/` 下全部 5 份 JSON 与配套图像/视频均成功生成，总体积控制在 15 MB 以内。
- [ ] 所有 `.mp4` 确认编码兼容现代浏览器（H.264 / `avc1`），非 H.264 已自动转换或降级为帧序列。

---

## Phase 2：纯前端 L1 核心算法引擎与单元测试

> **目标**：为光流、卡尔曼滤波、多目标关联编写纯 TypeScript 白盒算法核（零外部重依赖，毫秒级运行），并补齐 Vitest 单元测试。

### T2.1 Lucas-Kanade 稀疏光流与 HSV 色图引擎 (`src/core/algorithms/opticalFlow.ts`)
导出以下核心函数与类型：
1. `computeLucasKanadeFlow(prevGray: Uint8Array, nextGray: Uint8Array, width: number, height: number, opts: { winRadius: number; gridStep: number; minEigThresh: number; maxFlow?: number }): LkFlowResult`
   - 空间梯度 $I_x(x,y) = \frac{1}{2}(I_1(x+1,y)-I_1(x-1,y) + I_2(x+1,y)-I_2(x-1,y))$，$I_y$ 同理；时间差分 $I_t = I_2(x,y) - I_1(x,y)$；
   - 按 `gridStep` 采样网格点，在半径 `winRadius` 窗口内构建 $2\times 2$ 结构张量 $M = \begin{bmatrix} s_{xx} & s_{xy} \\ s_{xy} & s_{yy} \end{bmatrix}$ 与右端向量 $[-s_{xt}, -s_{yt}]^\top$；
   - 计算较小特征值 $\lambda_{\min} = \frac{1}{2}\left((s_{xx}+s_{yy}) - \sqrt{(s_{xx}-s_{yy})^2 + 4 s_{xy}^2}\right)$：若 $\lambda_{\min} < \text{minEigThresh}$ 标记 `valid: false`（低纹理平坦区或一维边缘孔径问题点），否则求解 $(u, v) = M^{-1}[-s_{xt}, -s_{yt}]^\top$ 并截断异常尖峰。
   - 返回：`vectors` 数组、统计量（有效点数、平均速率、最大速率、孔径/平坦剔除数）及 `itRgba`（时间差分热力图 RGBA）。
2. `inspectLkPoint(prevGray, nextGray, width, height, cx, cy, winRadius)`：返回某点击点的完整白盒数值（`sxx, syy, sxy, sxt, syt, det, lambdaMin, u, v, speed, angleDeg, status`），供 `FormulaCodeCard.liveSubstitution` 实时代入。
3. `flowVectorsToHsvRgba(vectors, width, height, gridStep, maxSpeed)`：生成 HSV 方向着色预览图（色相 Hue = 角度、明度 Value = 速率归一化），并配合 Canvas 绘制标准方向色轮图例。

### T2.2 2D 常速度卡尔曼滤波引擎 (`src/core/algorithms/kalman.ts`)
导出以下核心函数与类型：
1. `runKalman2DTrace(measurements: Array<{ x: number; y: number } | null>, opts: { dt?: number; processNoiseQ: number; measurementNoiseR: number }): KalmanTraceResult`
   - 状态向量 $\mathbf{x}_k = [x, y, v_x, v_y]^\top$，状态转移矩阵：
     $$F = \begin{bmatrix} 1 & 0 & \Delta t & 0 \\ 0 & 1 & 0 & \Delta t \\ 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \end{bmatrix}, \quad H = \begin{bmatrix} 1 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 \end{bmatrix}$$
   - 支持纯预测步（当 `measurements[k] === null` 时，模拟遮挡/低置信掉点：跳过 Update，令 $\hat{\mathbf{x}}_{k|k} = \hat{\mathbf{x}}_{k|k-1}$、$P_{k|k} = P_{k|k-1}$，协方差椭圆自然膨胀）；
   - 有观测时计算新息 $\mathbf{y}_k = \mathbf{z}_k - H\hat{\mathbf{x}}_{k|k-1}$、新息协方差 $S_k = H P_{k|k-1} H^\top + R$、卡尔曼增益 $K_k = P_{k|k-1} H^\top S_k^{-1}$ 与后验状态/协方差更新；
   - 每帧返回：`step, hasMeasurement, raw, pred, est, vx, vy, kalmanGainPos, innovationNorm, covRadiusX, covRadiusY, covAngleRad`（由 $P_{k|k}$ 左上 $2\times 2$ 子阵特征分解得到 2σ 置信椭圆半轴）。
2. `generateNoisy2DTrack(opts: { length?: number; noiseStd: number; dropoutStart?: number; dropoutEnd?: number; seed?: number })`：生成平滑真值曲线（如 S 形/抛物线运动）+ 确定性伪随机高斯噪声观测 + 可选中间遮挡区间，返回 `{ groundTruth, measurements }`。
3. `filterBodyJointTrajectory(frames, jointIdx, opts: { processNoiseQ: number; measurementNoiseR: number; confThreshold: number })`：对上机 7 真实 `body_joint_kalman.json` 的指定关节运行实时卡尔曼滤波（当 `conf < confThreshold` 或 `available === 0` 时视为丢观测仅预测），计算并返回原始抖动 RMS、滤波后抖动 RMS、平滑降幅百分比及逐帧对比序列。

### T2.3 多目标跟踪数据关联与匹配引擎 (`src/core/algorithms/motAssociation.ts`)
导出以下核心函数与类型：
1. `predictNextBoxesConstantVelocity(prevFrameBoxes, prevPrevFrameBoxes)`：基于前两帧位姿用常速度外推当前帧预测框（模拟 DeepSORT 卡尔曼 Predict 框）。
2. `computeMotAssociation(predictedTracks, currentDetections, opts: { iouWeight: number; appearanceWeight: number; gateThreshold: number })`：
   - 计算每对 `(Track_i, Det_j)` 的 IoU 距离 $d_{\text{IoU}} = 1 - \text{IoU}$ 与基于目标尺度/外观特征的余弦距离 $d_{\text{app}}$，加权得联合代价矩阵 $C_{ij} = \lambda d_{\text{IoU}} + (1-\lambda) d_{\text{app}}$；
   - 运行贪心/匈牙利最优二分图指派（小规模 $N \le 20$ 实现标准 Kuhn-Munkres 或精确最小代价指派，代码约 60 行），输出 `costMatrix`、`matches`（含 `trackId, detIdx, cost, iou`）、`unmatchedTracks`、`unmatchedDetections`（用于演示新 ID 诞生与丢失保活）。

### T2.4 单元测试 (`src/core/algorithms/__tests__/lab7Algorithms.test.ts`)
编写不少于 10 个核心单元测试：
- **LK 光流**：给定纯向右平移 2px 的棋盘/纹理图，验证 `computeLucasKanadeFlow` 求出的平均 $u \approx +2, |v| < 0.3$；纯平坦纯色图全部被 `minEigThresh` 滤除。
- **卡尔曼滤波**：验证有噪声观测下滤波 RMSE 显著低于原始观测 RMSE；验证遮挡丢帧区间内 `covRadiusX` 单调增大，恢复观测后迅速收缩；验证 $R \gg Q$ 时卡尔曼增益 $K_{\text{pos}}$ 变小、轨迹更平滑。
- **MOT 数据关联**：验证完全重合框代价为 0 且 1-to-1 正确匹配；验证超 `gateThreshold` 的远距离目标被拒配并归入 `unmatchedTracks` / `unmatchedDetections`。

### Phase 2 验收标准
- [ ] `npm run test` 全量通过（既有 52 个测试 + 新增 `lab7Algorithms.test.ts` 全部通过）。
- [ ] `npm run build` 0 类型错误。

---

## Phase 3：开发 M06 的 4 个交互式实验室页面

> **目录**：`src/modules/m6-video-tracking/`
> **统一规范**：全部接入 `AlgorithmWorkbench` 新版槽位（`controlsSlot` / `analysisSlot` / `formulaSlot` / `insightSlot` / `stageFooterSlot` / `enableMacroTour`）与 `ScenarioPresetBar`。

### T3.1 人体姿态估计对比台 (`PoseEstimationLab.tsx`)
- **4 个流水线步骤 (`STEPS`)**：
  1. `检测框与热图定位`（Top-Down 先用 YOLOv5 框出人再回归 17 个关键点热图；Bottom-Up 直接全图预测 25 通道置信热图）
  2. `关键点置信度门控`（拖动 `confThresh ∈ [0.05, 0.85]`，实时观察遮挡/边缘低分点被剔除）
  3. `骨架连线与 PAF 组装`（对比 COCO-17 躯干连线与 OpenPose BODY_25 亲和场 + 足部 6 点结构）
  4. `AlphaPose 17点 vs OpenPose 25点 同图对比`（支持切换：并排双画布对比 / 同图叠层对比 / 焦点 4× 局部放大镜）
- **画布与交互**：
  - 顶栏 `toolbarExtra` 放 `SamplePicker`（4 张双模型样例：`person-1` / `person-2` / `COCO 192` / `COCO 241`）；
  - 鼠标悬停/点击任意关键点，高亮其所属肢体连线并在 `FormulaCodeCard.liveSubstitution` 中代入该关节的 `(x, y, score)` 与门控判定；
  - Step 3/4 在画布旁并列展示 `PixelLoupe` 或局部 4× 对比框（默认对准 `focusSpot`，如 `person-2` 的脚部，一目了然对比 17 点无脚部 vs 25 点完整脚趾/脚跟）；
  - 右侧「过程演算」Tab 接入 `AuditFilterPanel`：列出当前选中人体的全部 17 或 25 个关节点，支持筛选「保留 / 低于阈值被滤除」，点击条目在画布高亮该关节。
- **3 个一键示范预设**：
  - `脚部 25 点细节对比`（切到 `person-2` + Step 4 + 聚焦脚部）
  - `严格置信度 τ=0.60（看遮挡掉点）`（切到 `person-2` + Step 2 + `confThresh=0.60`）
  - `多人场景 Top-Down vs Bottom-Up`（切到 `COCO 192` + Step 4）

### T3.2 光流场与 3D 动作识别 (`OpticalFlowI3dLab.tsx`)
- **模式切换胶囊**（位于 `toolbarExtra`，类似 `CannySlicLab`）：`光流场解剖 (LK + Farnebäck)` / `I3D 3D 视频动作识别`。
- **模式 A：光流场解剖（4 步）**
  1. `相邻帧时间差分 I_t`（画布渲染两帧差分热力图，红=变亮、青=变暗，支持选 3 组 `vtest` 真实相邻帧对）
  2. `空间梯度与结构张量 M`（点击画布任意网格点，在右侧展开 $2\times 2$ 结构张量 $M$、最小特征值 $\lambda_{\min}$ 与是否发生“孔径问题”的实时判定）
  3. `Lucas-Kanade 稀疏光流矢量`（纯 TS 实时计算并在画布上绘制彩色运动矢量箭头，调 `winRadius`、`minEigThresh`、`gridStep` 实时联动）
  4. `Farnebäck 稠密光流色轮`（同时展示前端 HSV 稠密插值场与上机 7 真实 `optical_flow_h264.mp4` 稠密光流视频 + 画布角标准 **HSV 方向色轮图例**）
- **模式 B：I3D 3D 时空卷积动作识别（3 步）**
  1. `2D → 3D 卷积核膨胀 (Inflation)`（SVG 交互示意 $3\times 3$ 空间核沿时间轴复制归一化为 $3\times 3\times 3$ 时空核，配 KaTeX 公式 `W_{3D}(t,y,x) = \frac{1}{T} W_{2D}(y,x)`）
  2. `时空片段采样与视频播放`（切换 `archery.mp4` / `basketball.mp4` / `pose.mp4`，播放真实视频并在下方分镜条展示 5 张均匀抽样的时序帧）
  3. `Top-5 动作概率与 OOD 失败剖析`（用 `MetricChart` 横向柱状图展示真实 Top-5 概率分布；选中 `pose.mp4` 时高亮分析为什么 Kinetics-400 训练集词表外动作被误判为 `playing bagpipes (40.6%) / tai chi (30.4%)`）
- **3 个一键示范预设**：
  - `小窗口锐利运动 (r=3)`（LK 模式，细节敏锐但受噪点影响）
  - `大窗口平滑抗噪 (r=9)`（LK 模式，运动场连贯但边界略平滑）
  - `I3D 域外 OOD 误判剖析`（切到 I3D 模式 + `pose.mp4` + Step 3）

### T3.3 卡尔曼滤波沙盒 & 人体关节点去抖 (`KalmanTrackingLab.tsx`)
- **4 个流水线步骤 (`STEPS`)**：
  1. `状态预测与不确定性膨胀 (Predict)`（展示状态转移矩阵 $F$ 与先验协方差 $P_{k|k-1} = F P_{k-1} F^\top + Q$）
  2. `卡尔曼增益与观测更新 (Update)`（展示 $K_k$ 如何在“相信模型预测”与“相信带噪观测”之间动态加权，支持点击/回放任意一帧看 $K_k$ 数值实时代入）
  3. `遮挡丢帧惯性外推实验`（一键开启「中间遮挡 12 帧」，画布上红色观测点消失区间内蓝色预测协方差椭圆持续放大，目标重现瞬间迅速收敛）
  4. `上机 7 实战：205 帧人体关节点去抖`（加载真实 `body_joint_kalman.json`：画布逐帧播放**红色虚线原始抖动骨架 vs 绿色实线实时卡尔曼滤波骨架**，低置信掉帧点标琥珀色外推环；右侧/下方 ECharts 实时绘制选中关节如“右手腕 / 左膝盖”的原始 X/Y vs 滤波 X/Y 曲线，并显示**抖动 RMS 降低百分比**与官方参考滤波值误差对比）
- **核心控件 (`controlsSlot`)**：
  - 过程噪声 $Q$（对数滑块）、观测噪声 $R$（对数滑块）、遮挡丢帧开关（Step 1–3）或关节选择器 + 置信度丢帧阈值（Step 4）；
  - `SubStepScrubber` 逐帧回放条（支持播放/暂停/单步前进，驱动画布上的当前帧高亮点与椭圆）。
- **3 个一键示范预设**：
  - `信任观测（R 极小）`（轨迹紧贴红点但抖动明显）
  - `强力平滑（R 较大）`（噪声被大幅抹平但急转弯略有滞后）
  - `真实遮挡丢帧演练`（切至 Step 3 开启中间 12 帧遮挡，观察协方差椭圆膨胀与重现拉回）

### T3.4 多目标跟踪 MOT：YOLOv5 + DeepSORT (`DeepSortMotLab.tsx`)
- **4 个流水线步骤 (`STEPS`)**：
  1. `YOLOv5 逐帧行人检测`（在视频帧上绘制当前帧全部检测框）
  2. `卡尔曼运动预测框`（同时绘制实线检测框与青色虚线卡尔曼预测框，连线标出帧间位移速度矢量）
  3. `联合代价矩阵与匈牙利匹配`（前端实时调用 `computeMotAssociation`，在「过程演算」Tab 用 `MatrixHeatmap` 展示当前帧「已跟踪轨迹 × 新检测框」的代价矩阵；绿色格=成功延续原 ID，红色格=超门控阈值拒配；支持调节 `IoU 权重` 与 `门控阈值` 实时看匹配变化）
  4. `多目标 ID 尾迹与生命周期审计`（画布绘制每个 Track ID 的彩色历史尾迹，支持调节尾迹长度 `10~80` 帧；右侧 `AuditFilterPanel` 列出全部 Track ID 的存活帧段与平均速度，点击任一 ID 在画布聚焦高亮其完整轨迹）
- **画布同步方案**：
  - 使用隐藏或底层的 `<video>`（或帧图序列）配合 `SubStepScrubber` 的帧索引 `frameIdx` 定位 `video.currentTime = frameIdx / fps`（在 `seeked` 事件后绘制视频帧 + 叠加 Canvas 框与尾迹，避免音视频不同步；若视频未加载完则优雅回退为深色坐标系网格背景 + 真实坐标轨迹回放，保证 100% 可用不卡死）。
- **3 个一键示范预设**：
  - `拥挤交汇帧匹配解剖`（跳至行人数量最多的帧 + Step 3，展示多目标代价矩阵）
  - `长尾迹全局路径视图`（切至 Step 4 + 尾迹长度 60 帧）
  - `严苛门控观察断链`（Step 3 + 收紧门控阈值，观察原本匹配成功的轨迹出现拒配告警）

### Phase 3 验收标准
- [ ] 4 个实验室全部使用新版 `AlgorithmWorkbench` 槽位与 `ProcessFlowStrip (compact)`，无空白 Tab、无僵尸播放按钮。
- [ ] 全部公式经 KaTeX 渲染无报错、无下标截断。
- [ ] 每个实验室至少 3 个一键示范预设，且点击预设会自动切换到最直观的生效步骤。

---

## Phase 4：模块注册、导航整合与全站回归验收

### T4.1 注册 M06 并更新首页信息
**涉及文件**：
- `src/core/registry.ts`
- `src/pages/HomeAtlas.tsx`

**具体改动**：
1. 在 `src/core/registry.ts` 中将原先的 `m6-extension` 替换为正式模块 `m6-video-tracking`（移除 `isExtension: true`）：
   - `code: 'M06'`, `chapter: 'CH7'`, `title: '视频姿态与目标跟踪'`, `shortTitle: '姿态跟踪'`, `engineSummary: 'L1 + L3'`
   - `tags: ['AlphaPose/OpenPose', '光流/I3D', '卡尔曼滤波', 'DeepSORT']`
   - `labs`: 懒加载挂载上述 4 个实验室组件（`PoseEstimationLab`、`OpticalFlowI3dLab`、`KalmanTrackingLab`、`DeepSortMotLab`）。
2. 在 `src/pages/HomeAtlas.tsx` 中：
   - 将 `'5 + 1 MODULES ATLAS'` 更新为 `'6 CORE MODULES ATLAS'`；
   - 将副标题 `'覆盖课程第 1–6 章核心理论与全部 6 次上机真实实验资产'` 更新为 `'覆盖课程第 1–7 章核心理论与全部 7 次上机真实实验资产'`。

### T4.2 端到端回归验收清单
- [ ] **构建检查**：`npm run build`（`tsc -b && vite build`）0 错误。
- [ ] **单元测试**：`npm run test`（`vitest run`）100% 通过，且无 `stderr` 噪音。
- [ ] **全站公式检查**：确保 `M06` 新增的全部 `formulaLatex` 通过 `normalizeFormulaToLatex` + KaTeX 渲染且无畸形下标。
- [ ] **运行巡检**：`npm run preview` 打开站点验证：
  - 首页 6 张卡片 3×2 对齐，实验室总数自动显示为 `19 个交互式算法实验室`；
  - 进入 `M06` 依次切换 4 个实验室，检查所有图片、JSON、MP4 均返回 `200` 无 404，控制台无未捕获异常；
  - 在 `1280×720` 与 `1440×900` 视口下左侧画布 `sticky` 正常、右侧 Tab 滚动顺畅、无遮挡。

---

## 附：给执行 Agent 的执行节奏约定
1. 严格按 **Phase 1 → Phase 2 → Phase 3 → Phase 4** 顺序执行。
2. Phase 1 完成后汇报 `public/data/m6-video/` 生成文件清单与总大小（确认未超过 15 MB 且视频编码浏览器可读）。
3. Phase 2 完成后汇报新增单元测试运行结果。
4. Phase 3 与 Phase 4 全部完成后，汇报 `npm run build`、`npm run test` 结果及 M06 四个实验室的核心验收点。
