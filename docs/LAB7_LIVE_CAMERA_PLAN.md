# M06 实时实战系统：摄像头动作识别与多目标跟踪落地实施方案

> **适用对象**：本方案面向接手执行的开发 Agent，为 `M06 · 视频姿态与目标跟踪` 新增第 5 个压轴实战实验室 **`VideoLiveSystemLab`（L2 浏览器离线真推理）**，与 `M05` 的 `FaceLiveSystemLab` 形成对称双实战体系。
>
> **核心价值**：不是简单调用黑盒库画框，而是用轻量离线推理引擎（`@mediapipe/tasks-vision`）提取实时骨骼与检测框，再**直接串联本项目自研的 L1 卡尔曼滤波与 DeepSORT 匈牙利关联引擎**，在浏览器里实现 15–30 FPS 的白盒实时动作识别与多目标跟踪。

---

## 0. 技术选型与工程护栏（必读）

### 0.1 技术栈与离线模型选型
- **推理运行时**：`@mediapipe/tasks-vision`（WASM + WebGL GPU 加速，GPU 不可用时自动降级 CPU）。
- **两套轻量离线模型**（均托管在 `public/models/mediapipe/` 下，零外网 CDN 请求）：
  1. **姿态估计**：`pose_landmarker_lite.task`（约 5.8 MB，33 个全身关键点，核显笔记本 20–30 FPS）
  2. **目标检测**：`efficientdet_lite0.tflite`（约 4.4 MB，COCO 80 类常见目标，核显笔记本 15–25 FPS）
  3. **WASM 运行时**：从 `node_modules/@mediapipe/tasks-vision/wasm/` 拷贝至 `public/models/mediapipe/wasm/`（约 4 MB）
- **总离线模型体积**：约 **14 MB**，按需懒加载（动作模式仅加载姿态模型，跟踪模式按需加载检测模型）。

### 0.2 严格工程护栏
1. **100% 离线静态运行**：前端运行时所有模型与 WASM 路径必须通过 `resolveAssetUrl('models/mediapipe/...')` 加载，严禁在前端代码中出现任何外网 URL（如 `cdn.jsdelivr.net`、`storage.googleapis.com`）。
2. **严控主包体积**：在 `visionLiveRuntime.ts` 中使用动态 `import('@mediapipe/tasks-vision')` 懒加载，不影响首页和其他实验页首屏加载。
3. **无摄像头完整兜底**：除了「实时摄像头」，必须同时提供「内置样例视频实时真推理」（直接复用 `public/data/m6-video/i3d/pose.mp4`、`archery.mp4`、`mot/vtest_mot.mp4`）与「上传本地视频/图片」，保证在无摄像头或非 HTTPS 环境下依然能完整演示全部实时能力。
4. **严格资源释放**：切换模式、切换输入源、点击停止或路由切走卸载组件时，必须释放所有 `MediaStreamTrack`（熄灭摄像头指示灯）并取消 `requestAnimationFrame` 循环。
5. **时间戳单调保护（MediaPipe 必防坑点）**：MediaPipe `detectForVideo(video, timestampMs)` 要求 `timestampMs` 严格递增，切视频、循环播放或暂停恢复时必须通过单调计数器 `Math.max(lastTs + 1, Math.round(performance.now()))` 传入，防止抛错中断推理循环。
6. **每 Phase 必须验证**：通过 `npm run test` 与 `npm run build` 后再进入下一阶段。所有新增注释与 UI 文案使用简体中文。

---

## Phase 1：安装依赖与离线模型同步脚本

> **目标**：安装 `@mediapipe/tasks-vision`，编写离线同步脚本 `scripts/sync_mediapipe_models.mjs` 将 WASM 与两个 `.task/.tflite` 模型稳妥落盘到 `public/models/mediapipe/`。

### T1.1 安装依赖与配置脚本
1. 安装运行时依赖：`npm install @mediapipe/tasks-vision`。
2. 在 `package.json` 的 `scripts` 中增加：
   `"sync-vision-models": "node scripts/sync_mediapipe_models.mjs"`

### T1.2 编写 `scripts/sync_mediapipe_models.mjs`（风格对齐 `scripts/copy_face_models.mjs`）
脚本功能规格：
1. **拷贝本地 WASM 运行时**：
   - 源目录：`node_modules/@mediapipe/tasks-vision/wasm/`
   - 目标目录：`public/models/mediapipe/wasm/`
   - 拷贝全部 `.js` 与 `.wasm` 文件（含 SIMD 与 non-SIMD 版本）。
2. **下载并校验 2 个离线模型文件**至 `public/models/mediapipe/`（若目标文件已存在且大于最小校验字节数，默认跳过以保证幂等；支持 `--force` 强制重下）：
   - `pose_landmarker_lite.task`（最小校验 2 MB）：
     `https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task`
   - `efficientdet_lite0.tflite`（最小校验 2 MB）：
     `https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/int8/latest/efficientdet_lite0.tflite`
   - 下载实现优先使用 Node 原生 `fetch`（若设置了 `HTTPS_PROXY`/`HTTP_PROXY` 环境变量则自动兼容或回退调用系统 `curl.exe -L`），失败时打印清晰错误与手动下载保存路径提示并以非零码退出。
3. 打印每个文件体积（KB）与总大小（MB），确认全部文件就绪。

### Phase 1 验收标准
- [ ] `npm run sync-vision-models` 成功执行，`public/models/mediapipe/wasm/` 及两个模型文件均已存在且完整。
- [ ] `npm run build` 正常通过。

---

## Phase 2：纯前端在线动作识别与在线 DeepSORT 算法核（含单元测试）

> **目标**：将核心业务逻辑与 MediaPipe DOM 解耦，写成纯 TypeScript 算法核，确保算法透明白盒且可被 Vitest 100% 单元测试覆盖。

### T2.1 在线骨骼卡尔曼平滑与动作识别引擎 (`src/core/algorithms/liveActionEngine.ts`)

定义以下清晰接口与类：

1. **输入数据结构**（兼容 MediaPipe 33 点归一化坐标）：
   ```ts
   export interface PoseLandmark2D {
     x: number; // 0~1 或像素坐标
     y: number;
     z?: number;
     visibility?: number; // 0~1
   }

   export type ActionClass =
     | 'hands_up'      // 举双手 / 投降
     | 'waving'        // 挥手打招呼
     | 't_pose'        // 双臂平举 (T-Pose)
     | 'squat'         // 深蹲
     | 'jumping_jack'  // 开合跳 / 跳跃
     | 'standing';     // 自然站立 / 坐姿基准
   ```

2. **`OnlinePoseKalmanSmoother`（在线关节点卡尔曼去抖器）**：
   - 为 33 个关节点分别维护一个轻量 4 状态常速度卡尔曼滤波器（状态 `[x, y, vx, vy]`，Joseph 稳定协方差更新）；
   - 方法：`update(rawLandmarks, opts: { enabled: boolean; processNoiseQ: number; measurementNoiseR: number; minVisibility: number })`、`reset()`；
   - 当 `enabled === false` 时直接透传原始点；开启时，若某点 `visibility < minVisibility` 则仅执行 Predict 外推并标记 `extrapolated: true`（供画布绘制琥珀色外推环，与 `KalmanTrackingLab` 视觉语言完全统一！）；
   - 同时统计近 30 帧原始点与平滑点的二阶差分抖动 RMS，实时输出 `jitterReductionPct`。

3. **骨骼几何特征提取 `extractPoseGeometry(landmarks: PoseLandmark2D[])`**：
   - MediaPipe Pose 关键索引：`0 鼻, 7 左耳, 8 右耳, 11 左肩, 12 右肩, 13 左肘, 14 右肘, 15 左腕, 16 右腕, 23 左髋, 24 右髋, 25 左膝, 26 右膝, 27 左踝, 28 右踝`；
   - 计算并返回：
     - `leftElbowDeg`, `rightElbowDeg`（肩-肘-腕夹角，单位 °）
     - `leftShoulderDeg`, `rightShoulderDeg`（髋-肩-肘外展角）
     - `leftKneeDeg`, `rightKneeDeg`（髋-膝-踝夹角）
     - `torsoScale`（肩中点到髋中点的距离，用于尺度无关归一化，防止人离镜头远近导致阈值失灵！）
     - `shoulderWidth`（左右肩距离）
     - 归一化相对高度：双腕相对鼻/肩的高度差、髋中点相对坐标。

4. **`OnlineActionRecognizer`（时序滑窗动作识别 + 自动计数器）**：
   - 维护最近 `windowSize = 24` 帧的历史滑窗（存每帧瞬时分类与左/右手腕水平坐标、髋部纵坐标）；
   - **白盒判定规则与置信度打分（6 类归一化分布 `scores`）**：
     - **`hands_up`（举双手）**：双腕 y 坐标均明显高于鼻尖/双耳（`wristY < noseY - 0.05 * torsoScale`），且双腕高出对应肩部；
     - **`waving`（挥手打招呼）**：单侧手腕高于同侧肩部（另一侧未高举或仅单侧摆动），且近 18 帧内该手腕横向位移范围 `> 0.22 * torsoScale` 且速度符号反转 ≥ 2 次；
     - **`t_pose`（双臂平举）**：双肘角 ≥ 145°、双腕纵坐标与双肩纵坐标差均 `< 0.22 * torsoScale`，且双腕水平距离 `> 2.2 * shoulderWidth`；
     - **`squat`（深蹲）**：左右膝可见度 ≥ 0.4 且平均膝角 `< 128°`（或可见单侧膝角 `< 125°`）；
     - **`jumping_jack`（开合跳 / 跳跃）**：近 16 帧内双腕垂直位移幅值大（`> 0.55 * torsoScale`）且伴随髋部/双肩明显垂直上下起伏；
     - **`standing`（自然站立 / 坐姿）**：上述特征均未触发时的默认稳态。
   - **时序投票平滑**：对滑窗内最近 12 帧的瞬时判定做加权投票得到稳定的 `smoothedAction`，避免单帧抖动乱跳；
   - **滞后动作计数器**：
     - `squat`：完成一次 `standing → squat (持续≥3帧) → standing` 自动 `+1`；
     - `handsUp`：每次举起双手保持 ≥ 4 帧后放下自动 `+1`；
     - `wave`：每次进入挥手态持续 ≥ 6 帧自动 `+1`（带 15 帧冷却防止连加）；
   - 每帧输出：`rawAction, smoothedAction, labelCn, confidence, scores, angles, counters, reason`（中文一句几何判定依据，如 `"左肘 169° / 右肘 172°，双腕展开 2.6×肩宽 → 双臂平举"`）、`jitterReductionPct`。

### T2.2 在线 DeepSORT 多目标跟踪器 (`src/core/algorithms/liveMotTracker.ts`)

**必须直接复用**本项目已有的 `computeMotAssociation` 和 `buildAppearanceDescriptor`（位于 `src/core/algorithms/motAssociation.ts`），不要另起炉灶重复实现匈牙利算法！

1. **配置接口**：
   ```ts
   export interface OnlineMotOptions {
     iouWeight: number;       // 默认 0.65
     appearanceWeight: number; // 默认 0.35
     gateThreshold: number;   // 默认 0.72
     maxAge: number;          // 丢失保活最大帧数，默认 18
     minHits: number;         // 转正确认最小命中帧数，默认 2
     trailLen: number;        // 历史尾迹最大点数，默认 40
   }
   ```
2. **单条 Track 内部状态**：
   - `trackId: number`、`className: string`、`score: number`
   - `state: 'tentative' | 'confirmed' | 'lost'`
   - 独立常速度卡尔曼状态（中心 `(cx, cy, vx, vy)` + 协方差 `P` + 宽高 EMA 平滑 `(w, h)`）
   - `box: MotBox`（当前后验/外推框）、`predictedBox: MotBox`（本帧 Predict 青色虚线框）、`velocity: [number, number]`
   - `feature?: number[]`（64 维 RGB 归一化外观直方图，匹配后按 `0.8 * old + 0.2 * new` EMA 更新并重新 L2 归一化）
   - `hits: number`、`missedFrames: number`、`age: number`、`trail: Array<[number, number]>`
3. **`OnlineDeepSortTracker.update(detections, frameRgba?, width?, height?)` 执行流程**：
   - Step 1：所有存活 Track 调用卡尔曼 `predict()`，构造 `PredictedTrack[]`；
   - Step 2：若传入 `frameRgba`，为每个检测框调用 `buildAppearanceDescriptor(frameRgba, width, height, det.box, 4)` 提取外观特征；
   - Step 3：调用已有 `computeMotAssociation(predictedTracks, motDetections, { iouWeight, appearanceWeight, gateThreshold })`；
   - Step 4：匹配成功的 Track 执行卡尔曼 Update、刷新外观特征、追加中心点至 `trail`（裁断长度 `trailLen`）、清零 `missedFrames`，当 `hits >= minHits` 置为 `confirmed`；
   - Step 5：未匹配 Track 递增 `missedFrames` 并置为 `lost`（继续以预测框外推，支持遮挡保活）；若 `missedFrames > maxAge` 或 `tentative` 阶段即丢帧则淘汰；
   - Step 6：未匹配检测诞生新 `tentative` Track（分配递增 `nextId++`）；
   - 返回：`tracks`（当前存活全部轨迹）、`confirmedTracks`、`lostTracks`、`predictedTracks`（供 `MatrixHeatmap` 展示行标签 `ID k`）、`detections`（供展示列标签 `Det #j`）、`association`（实时 `costMatrix` / `matches` / `gatedPairs`）、`stats: { totalCreated, confirmedCount, lostCount, matchedCount }`。

### T2.3 MediaPipe 离线运行时封装 (`src/core/algorithms/visionLiveRuntime.ts`)
- 封装按需懒加载：
  - `loadPoseLandmarker(onStage?: (msg: string) => void)`：从 `resolveAssetUrl('models/mediapipe/wasm')` 初始化 `FilesetResolver.forVisionTasks`，加载 `resolveAssetUrl('models/mediapipe/pose_landmarker_lite.task')`；优先 `delegate: 'GPU'`，抛错时自动降级 `delegate: 'CPU'` 并返回实际 `backend: 'WebGL GPU' | 'WASM CPU'`；
  - `loadObjectDetector(onStage?: (msg: string) => void)`：加载 `resolveAssetUrl('models/mediapipe/efficientdet_lite0.tflite')`，同样支持 GPU→CPU 自动降级；
  - 统一提供 `detectPoseOnVideo(video, numPoses)`、`detectPoseOnImage(img)`、`detectObjectsOnVideo(video, scoreThreshold)`、`detectObjectsOnImage(img, scoreThreshold)`，内部维护严格单调递增的时间戳 `nextVideoTimestamp()`；
  - 针对静态图模式与视频模式（MediaPipe 需 `setOptions({ runningMode: 'IMAGE' | 'VIDEO' })`）做好内部切换缓存，避免重复创建实例。

### T2.4 单元测试 (`src/core/algorithms/__tests__/liveVisionEngines.test.ts`)
编写不少于 12 个单元测试：
- `OnlinePoseKalmanSmoother`：带噪坐标序列滤波后抖动 RMS 明显降低；低 `visibility` 帧执行纯预测不跳零；`enabled=false` 时原样透传。
- `OnlineActionRecognizer`：合成 33 点关键点序列，验证准确识别 `hands_up`、`t_pose`、`squat`（且完成下蹲→起立后 `counters.squat === 1`）、`waving`（手腕横向周期摆动）、`standing`。
- `OnlineDeepSortTracker`：连续移动框保持同一 `trackId` 并转为 `confirmed`；目标短暂消失 4 帧（`< maxAge`）进入 `lost` 态并按速度预测外推，重现后成功重关联保持原 `trackId`；消失超 `maxAge` 后淘汰并分配新 ID；关闭/调整 `gateThreshold` 能正确反映到 `association.gatedPairs`。

### Phase 2 验收标准
- [ ] `npm run test` 全量通过（含新增 `liveVisionEngines.test.ts` ≥ 12 个用例），0 stderr 噪音。
- [ ] `npm run build` 0 错误。

---

## Phase 3：开发实时互动实战页面 (`src/modules/m6-video-tracking/VideoLiveSystemLab.tsx`)

> **设计风格**：对齐 [FaceLiveSystemLab.tsx](file:///e:/代码/计算机视觉大作业/src/modules/m5-recognition/FaceLiveSystemLab.tsx) 与新版 `AlgorithmWorkbench` 的视觉层次（Spectral Glass 卡片、左侧 `sticky` 舞台、右侧「常驻控制 + Tab 分流」、底部实时 `ProcessFlowStrip`）。

### T3.1 顶部工具栏与双模式切换
1. **标题行**：`实时实战 · 摄像头动作识别与多目标跟踪` + `L2 · 浏览器离线真推理` 徽章 + 后端/模型加载状态胶囊（`WebGL GPU / WASM CPU`）。
2. **双核心模式切换胶囊**：
   - `模式 1 · 实时姿态与动作识别`（默认，仅加载 5.8 MB 姿态模型，秒开）
   - `模式 2 · 实时目标检测与 DeepSORT 跟踪`（点击切入时按需懒加载 4.4 MB 检测模型）
3. **输入源切换栏**：
   - `实时摄像头`（主按钮：`开启摄像头 / 停止摄像头` + 勾选「水平镜像」，摄像头权限拒绝或无设备时展示友好中文排障提示并一键引导切换到样例视频）
   - `内置样例视频`（3 个一键快捷按钮，直接复用 M06 已有 H.264 视频：`pose.mp4`、`archery.mp4`、`vtest_mot.mp4`——**确保没摄像头也能秒玩全套 L2 实时推理！**）
   - `上传本地视频 / 图片`（支持用户上传自己的 `.mp4/.webm/.jpg/.png` 现场实测）

### T3.2 左侧舞台区（`CanvasViewport` + 底部实时 `ProcessFlowStrip`）
1. **画布叠加渲染**：
   - 画面左上角悬浮轻量性能 HUD：`FPS · 推理耗时 ms · 模式/后端`；
   - **模式 1（姿态与动作识别）**：
     - 绘制视频/图像帧（开启水平镜像时同步镜像画面与关键点坐标，保持文字正向可读！）；
     - 开启“对比原始抖动点”时绘制半透明红色原始关节点；
     - 绘制绿色卡尔曼平滑骨骼连线（含 33 点躯干/四肢清晰连线，低可见度外推点画琥珀色环）；
     - 在肘关节与膝关节旁标注实时角度数字（如 `168°`、`112°`）；
     - 画面顶部居中醒目胶囊显示当前识别动作名称、置信度与即时计数（如 `当前动作：深蹲 (91%) · 计数 3`）。
   - **模式 2（目标检测与 DeepSORT 跟踪）**：
     - 绘制每个 `confirmed` 目标的彩色实线框 + 顶标 `ID #3 · person 0.89`；
     - 可勾选叠加青色虚线卡尔曼预测框与速度箭头；
     - 绘制每个目标的历史彩色运动尾迹（尾迹长度可调 `10~80` 帧）；
     - 对处于 `lost` 保活期的目标绘制红色虚线外推框并标 `ID #3 保活 5/18`；
     - 点击画布任意目标框可聚焦高亮该 Track ID。
2. **底部实时分镜数据流（`ProcessFlowStrip`）**：
   - 展示 5 节点实时流水线：
     - 模式 1：`摄像头/视频输入` → `MediaPipe 33 点推理` → `在线卡尔曼去抖` → `几何特征与滑窗投票` → `动作标签与计数`；
     - 模式 2：`摄像头/视频输入` → `EfficientDet-Lite0 检测` → `卡尔曼 Predict + 外观直方图` → `联合代价与匈牙利匹配` → `Track ID 状态机与尾迹`。

### T3.3 右侧检视区（常驻控制 + 3 Tab 分流）
1. **常驻控制区**：
   - **模式 1**：
     - 开关：`开启在线卡尔曼去抖`、`叠加显示原始抖动红点`、`显示关节角度标注`
     - 滑块：过程噪声 `Q`、观测噪声 `R`、最小可见度阈值
     - 按钮：`重置动作计数器` + 2~3 个快捷演示按钮（如「加载 pose.mp4 测姿态」、「开启高强度去抖对比」）
   - **模式 2**：
     - 类别过滤胶囊：`全部 80 类` / `仅行人 (person)` / `桌面常见物 (杯/手机/书/笔电/瓶)`
     - 滑块：`检测置信度阈值`、`IoU 权重 λ`、`门控阈值 τ_gate`、`丢失保活 max_age`、`尾迹长度`
     - 开关：`显示卡尔曼预测虚线框`
     - 按钮：`重置跟踪器` + 快捷按钮（「加载 vtest_mot.mp4 实时追行人」、「严格门控看断链」）
2. **Tab 1「实时演算」**：
   - **模式 1**：
     - 动作计数卡片（深蹲 / 举双手 / 挥手次数）；
     - 6 类动作实时置信度进度条（高亮当前胜出动作）+ 几何判定一句大白话原因；
     - 实时指标卡：左/右肘角、左/右膝角、卡尔曼抖动降幅百分比。
   - **模式 2**：
     - 实时 **`MatrixHeatmap`** 联合代价矩阵（使用已增强的 `rowLabels`=`ID k`、`colLabels`=`Det #j`、`highlightDiagonal={false}`，展示当前帧真实匹配与拒配！）；
     - 活跃 / 保活轨迹列表（点击聚焦画布目标框，展示 ID、类别、状态 `confirmed/lost`、存活帧数）。
3. **Tab 2「公式与原理」**：
   - 使用 `FormulaCodeCard`（KaTeX 排印）：
     - 模式 1：向量夹角公式 `\theta = \arccos(\frac{\vec{u}\cdot\vec{v}}{\|\vec{u}\|\|\vec{v}\|})` + 卡尔曼去抖公式 + 当前帧实时角度代入；
     - 模式 2：DeepSORT 联合代价公式 `C_{ij} = \lambda(1 - \mathrm{IoU}_{ij}) + (1 - \lambda) d_{\mathrm{cos}}(f_i, g_j)` + 当前帧匹配统计实时代入。
4. **Tab 3「现场演示指南」**：
   - 简明提示答辩/现场演示推荐动作列表（举双手、挥手、T-Pose、深蹲）与目标跟踪演示技巧（拿手机/水杯慢速移动、用手短暂遮挡 1 秒演示 `max_age` 保活重连）。

### Phase 3 验收标准
- [ ] 在摄像头模式、内置样例视频模式（`pose.mp4` / `vtest_mot.mp4`）、上传本地图片/视频模式下均可流畅运行。
- [ ] 模式切换、输入源切换、组件卸载时无残留摄像头流与定时器泄漏。
- [ ] 所有公式在 KaTeX 下零报错、零下标畸形。

---

## Phase 4：模块注册、导航整合与端到端回归验收

### T4.1 注册为 M06 第 5 个实验
**涉及文件**：
- `src/core/registry.ts`

**具体改动**：
1. 懒加载引入 `const VideoLiveSystemLab = lazy(() => import('../modules/m6-video-tracking/VideoLiveSystemLab'));`
2. 在 `m6-video-tracking` 模块中：
   - 将 `engineSummary` 从 `'L1 + L3'` 更新为 `'L1 + L2 + L3'`；
   - 在 `labs` 数组末尾追加第 5 项：
     ```ts
     {
       id: 'video-live-system',
       title: '实战 · 摄像头实时动作识别与目标跟踪',
       subtitle:
         '浏览器离线真推理：摄像头/视频实时骨骼去抖与动作计数、80 类目标检测与自研 DeepSORT 多目标跟踪',
       engine: 'L2',
       defaultDarkSlot: true,
       tags: ['离线真推理', '摄像头动作识别', '实时 DeepSORT', '卡尔曼去抖'],
       component: VideoLiveSystemLab,
     }
     ```
   - 首页 `HomeAtlas.tsx` 的 `TOTAL_LAB_COUNT` 会自动更新为 **20 个交互式算法实验室**（无需硬编码修改）。

### T4.2 端到端回归验收清单
- [ ] **离线模型完整**：确认 `public/models/mediapipe/` 下 WASM 与 2 个模型文件齐全，运行中浏览器 Network 面板对外部域名请求数为 `0`。
- [ ] **构建检查**：`npm run build`（`tsc -b && vite build`）0 错误，主包 `index-*.js` 未因 MediaPipe 显著膨胀。
- [ ] **单元测试**：`npm run test` 全量通过（原有 71 个 + 新增 ≥ 12 个），0 `stderr` 噪音。
- [ ] **全站公式校验**：新增公式通过 KaTeX 校验无 `FAIL` 无 `WARN`。
- [ ] **双通路实机巡检**：
  - 用 `npm run preview` 在 `http://localhost:4173` 打开 M06 第 5 个实验：
    1. 点击「内置样例视频 `pose.mp4`」，验证模式 1 实时画出绿色卡尔曼骨骼、切换去抖开关可见差异、实时输出动作标签与角度；
    2. 切换模式 2 + 点击「内置样例视频 `vtest_mot.mp4`」，验证实时检测行人、分配稳定 Track ID、画出历史尾迹，右侧 `MatrixHeatmap` 实时跳动且行列对齐无紫色对角线误导；
    3. 点击「开启摄像头」验证实时镜像画面与关闭后摄像头指示灯立即熄灭。

---

## 附：给执行 Agent 的执行节奏约定
1. 严格按 **Phase 1 → Phase 2 → Phase 3 → Phase 4** 顺序推进。
2. Phase 1 完成后汇报 `public/models/mediapipe/` 文件清单与总大小。
3. Phase 2 完成后运行 `npm run test` 并汇报新增单元测试数量与结果。
4. Phase 3 与 Phase 4 全部完成后，运行 `npm run build` 与 `npm run test`，并汇报双模式（样例视频 + 摄像头）关键验收结果。
