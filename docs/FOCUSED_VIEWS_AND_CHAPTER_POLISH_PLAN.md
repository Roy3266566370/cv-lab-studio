# CV-Lab Studio 实施方案：全站「一算法一专注视图」改造与章节体验打磨

> **文档用途**：本方案面向执行 Agent，将已在 **CH2 · HOG 梯度方向直方图描述子** 与 **CH5 · Viola–Jones 积分图与级联** 验证通过的 `focusMode` 专注视图模式，推广至全站其余 **8 个共享/复用实验组件（共 15 个章节入口）**，并顺带完成章节顶栏单行优化、流程图折叠记忆与临时文件清理。  
> **已验证样板（黄金参考）**：
> - 类型与透传：`src/core/types.ts`（`AlgorithmLabProps.focusMode` / `ChapterLabEntry.focusMode`）、`src/pages/ChapterPage.tsx`
> - 注册配置：`src/core/registry.ts`（`hog-descriptor`、`viola-jones`）
> - 专注组件改造样板：`src/modules/m4-detection/ClassicDetectLab.tsx`
> - 裁剪流程图样板：`src/modules/m4-detection/flowcharts.ts`（`HOG_DESCRIPTOR_FLOWCHART`）
> - 校验测试样板：`src/components/workbench/__tests__/allFlowcharts.test.ts`、`src/pages/__tests__/HomeAtlas.test.tsx`

---

## 1. 改造目标与核心原则

### 1.1 要彻底解决的问题
1. **消除“同一页面复用感”**：目前 CH2（灰度/仿射、SIFT 特征/全景拼接）、CH4（SLIC/Canny）、CH5（HOG 车辆/Faster R-CNN/Mask R-CNN）、CH6（RetinaFace/FaceNet）、CH7/CH8（光流/I3D、实时 MOT/实时骨骼动作）仍共享未裁剪的页面标题、全量流程图、全量步骤条或跨章模式切换开关。
2. **一算法一专属流程**：点进哪个章节的哪个算法，就**只看到这个算法自己的标题、自己的端到端流程图、自己从 `STEP 1/k` 开始的步骤条、自己的观察要点与预设**，且不露出属于其他算法的切换开关。
3. **零算法代码拷贝**：所有改造均通过 `focusMode?: string` 驱动视图裁剪，底层计算引擎与 Canvas 渲染逻辑保持单一实现。

### 1.2 关键防踩坑约束（Guardrails）
- **不要误删非切换类 `toolbarExtra`**：例如 `AffinePixelLab`、`CannySlicLab` 的 `toolbarExtra` 里同时包含**样图选择器（`SamplePicker`）**，`RcnnLab` 里包含**场景切换**，`VideoLiveSystemLab` 里包含**输入源切换（示例/上传/摄像头）**。专注模式下**只隐藏“跨算法模式切换按钮”**，必须完整保留样图/场景/输入源切换！
- **步骤索引映射零错乱**：对于“只保留后半段步骤”的专注视图（如 `affine-2x3` 取原 `STEPS[2..3]`、`facenet-embed` 取原 `STEPS[2..4]`），务必采用**显式索引映射**：
  - 组件内部渲染逻辑继续使用原始 `rawStep`（如 `2, 3` 或 `2, 3, 4`），零改动既有绘制分支；
  - 传给 `AlgorithmWorkbench`、`AlgorithmFlowchartPanel`、`ProcessFlowStrip` 的 `currentStep` 为 `localStep = rawStep - stepOffset`（从 `0` 开始，显示 `STEP 1/k`）；
  - 传给三者的 `onStepChange` 回调统一执行 `setRawStep(localIdx + stepOffset)`。
- **保留默认兜底行为**：当组件未传 `focusMode`（如单测或直接挂载）时，保持原有完整功能不变。

---

## 2. 第一批：双模式锁定改造（4 个组件 · 7 个入口 · 零新增流程图）

这类组件原本就已经为两个子算法准备好了独立的流程图和 `STEPS`，只需根据 `focusMode` 锁定子模式、隐藏多余切换按钮并更新专属标题/观察要点即可，投入极小、收益极大：

| 章节入口（`registry.ts`） | 目标组件 | `focusMode` 值 | 具体改造要求 |
| :--- | :--- | :--- | :--- |
| **CH5 · `hog-vehicle`** | `ClassicDetectLab.tsx` | `'hog-vehicle'` | 锁定 `mode = 'hog'`；隐藏 `Viola-Jones / HOG+SVM` 切换；标题改为「HOG + 线性 SVM 车辆滑窗检测」；保留 `HOG_FLOWCHART` 与完整 5 步 `HOG_STEPS`；`insightSlot` 仅展示 HOG+SVM 车辆热力图观察要点。 |
| **CH4 · `slic-superpixel`** | `CannySlicLab.tsx` | `'slic'` | 锁定 `subAlgo = 'slic'`；隐藏 `Canny / SLIC` 切换按钮（**保留样图切换**）；标题改为「SLIC 超像素贴合迭代」；展示 `SLIC_FLOWCHART`、`SLIC_STEPS`（4 步）与纯 SLIC 观察要点。 |
| **CH4 · `canny-edge`** | `CannySlicLab.tsx` | `'canny'` | 锁定 `subAlgo = 'canny'`；隐藏 `Canny / SLIC` 切换按钮（**保留样图切换**）；标题改为「Canny 5 步边缘检测解剖」；展示 `CANNY_FLOWCHART`、`CANNY_STEPS`（5 步）与纯 Canny 观察要点。 |
| **CH7 · `lk-optical-flow`** | `OpticalFlowI3dLab.tsx` | `'flow'` | 锁定 `mode = 'flow'`；隐藏 `光流 / I3D` 切换按钮（保留样本对切换）；标题改为「Lucas–Kanade 稀疏光流与稠密光流场」；展示 `LK_FLOWCHART`、`FLOW_STEPS`（4 步）与纯光流观察要点。 |
| **CH8 · `i3d-action`** | `OpticalFlowI3dLab.tsx` | `'i3d'` | 锁定 `mode = 'i3d'`；隐藏 `光流 / I3D` 切换按钮（保留视频样例切换）；标题改为「I3D 膨胀 3D 卷积视频动作识别」；展示 `I3D_FLOWCHART`、`I3D_STEPS`（3 步）与纯 I3D 观察要点。 |
| **CH7 · `live-mot`** | `VideoLiveSystemLab.tsx` | `'mot'` | 锁定 `mode = 'mot'`；隐藏顶部 `骨骼动作 / 多目标跟踪` 切换按钮（**保留示例视频/上传/摄像头输入源控件**）；顶部标题改为「摄像头实时多目标跟踪（EfficientDet + DeepSORT）」；仅展示 `LIVE_MOT_FLOWCHART`。 |
| **CH8 · `live-action`** | `VideoLiveSystemLab.tsx` | `'action'` | 锁定 `mode = 'action'`；隐藏顶部 `骨骼动作 / 多目标跟踪` 切换按钮（**保留输入源控件**）；顶部标题改为「摄像头实时骨骼动作识别（MediaPipe + 卡尔曼）」；仅展示 `LIVE_ACTION_FLOWCHART`。 |

---

## 3. 第二批：步骤切片与专属子流程图改造（4 个组件 · 8 个入口 · 新增 6 张流程图）

这类组件在章节中按教学知识点拆分成了前后两段，需新增 **6 张精简专属流程图**（均用 `defineFlowchart` 自动布局，严格满足 `allFlowcharts.test.ts` 的 4–9 行 Python 代码、1–3 行高亮、零重叠与不穿框校验）并切片步骤条：

### 3.1 `AffinePixelLab.tsx`（CH2：拆分「通道与伽马」vs「仿射变换与融合」）
1. **CH2 · `rgb-gamma`（`focusMode: 'rgb-gamma'`）**
   - **专属标题**：「灰度与 RGB 通道映射（像素探针 + 伽马 LUT）」
   - **步骤切片**：`stepOffset = 0`，取 `STEPS.slice(0, 2)`（`STEP 1/2 原图采样与像素张量`、`STEP 2/2 通道拆解与伽马映射`），初始 `localStep = 1`。
   - **新增流程图 `RGB_GAMMA_FLOWCHART`**（放 `src/modules/m1-basics-features/flowcharts.ts`，`id: 'rgb-gamma'`，2 行 6 节点，2 步）：
     - Row 1：`in`「输入彩色图」(io,0) → `tensor`「采样像素张量 H×W×3」(op,0) → `luma`「感知亮度 Y」(key,0)
     - Row 2：`channel`「RGB / 灰度通道拆分」(op,1) → `lut`「构建 256 项伽马 LUT」(key,1) → `out`「输出映射图像」(out,1)
   - **底部胶片带**：只保留前 2 帧；**保留** `SamplePicker`。

2. **CH2 · `affine-2x3`（`focusMode: 'affine-2x3'`）**
   - **专属标题**：「2×3 仿射变换与双图加权融合沙盒」
   - **步骤切片**：`stepOffset = 2`，取 `STEPS.slice(2, 4)`（`STEP 1/2 2×3 仿射矩阵联动`、`STEP 2/2 双图加权线性融合`），初始 `localStep = 0`（对应 `rawStep = 2`）。
   - **新增流程图 `AFFINE_TRANSFORM_FLOWCHART`**（放 `src/modules/m1-basics-features/flowcharts.ts`，`id: 'affine-transform'`，2 行 8 节点，2 步）：
     - Row 1：`in`「输入原图」(io,0) → `build`「组合 2×3 仿射矩阵 M」(op,0) → `inv`「求逆矩阵 M⁻¹」(op,0) → `back`「遍历目标像素逆映射」(key,0)
     - Row 2：`dec`「落点在原图内?」(dec,0) —是→ `bil`「2×2 双线性插值」(key,0) / —否→ `zero`「填 0 黑边」(bad,0) → 汇入 `blend`「Alpha 加权融合」(op,1) → `out`「输出变换 / 融合图」(out,1)
   - **底部胶片带**：只保留后 2 帧（仿射变换、Alpha 融合）；**保留** `SamplePicker`。

---

### 3.2 `SiftStitchLab.tsx`（CH2：拆分「SIFT 局部特征」vs「全景拼接」）
1. **CH2 · `sift-dog`（`focusMode: 'sift-features'`）**
   - **专属标题**：「SIFT 尺度空间与 128 维局部特征」
   - **步骤切片**：`stepOffset = 0`，取 `STEPS.slice(0, 2)`（`STEP 1/2 DoG 尺度空间极值`、`STEP 2/2 关键点与主方向`），初始 `localStep = 0`。
   - **新增流程图 `SIFT_FEATURES_FLOWCHART`**（放 `src/modules/m1-basics-features/flowcharts.ts`，`id: 'sift-features'`，2 行 7 节点，2 步）：
     - Row 1：`in`「输入图像」(io,0) → `gray`「灰度化」(op,0) → `gauss`「多尺度高斯金字塔」(op,0) → `dog`「相邻层相减得 DoG」(key,0)
     - Row 2：`extrema`「3×3×3 共 26 邻域极值」(op,0) → `ori`「36-bin 主方向直方图」(key,1) → `desc`「4×4×8 = 128D 描述子」(out,1)
   - **实时角标 `liveMetrics`**：`dog: \`σ=${dogSigma.toFixed(1)}\``、`ori: kpStats ? \`${kpStats.n1 + kpStats.n2}点\` : undefined`。
   - **预设与底带**：替换为 2–3 个 SIFT 尺度/关键点大小示范预设（不出现 Ratio 预设），底部胶片带只留前 2 帧（`DoG 尺度极值`、`关键点与主方向`），隐藏不相关的 RANSAC 观察要点。

2. **CH2 · `sift-stitch`（`focusMode: 'sift-stitch'` 或默认）**
   - 保持现有完整的 5 步 + 15 节点 `SIFT_STITCH_FLOWCHART`（已验证满意，无需大动）。

---

### 3.3 `RcnnLab.tsx`（CH5：拆分「Faster R-CNN」vs「Mask R-CNN」）
1. **CH5 · `faster-rcnn`（`focusMode: 'faster'`）**
   - **专属标题**：「Faster R-CNN 两阶段目标检测」
   - **模式与步骤**：锁定 `family = 'faster'`；隐藏 `Mask R-CNN / Faster R-CNN` 切换按钮（**保留场景图切换按钮**）；步骤条裁剪为 `STEPS.slice(0, 4)`（`STEP 1/4` ~ `STEP 4/4`，去掉第 5 步 Mask Head），初始 `step = 3`。
   - **新增流程图 `FASTER_RCNN_FLOWCHART`**（放 `src/modules/m4-detection/flowcharts.ts`，`id: 'faster-rcnn'`，2 行 10 节点，4 步，与 `RCNN_FLOWCHART` 对齐但移除 `mask` 节点，二阶段输出为 `cls` 类别分类 + `box` 框回归 → `out`「输出精准检测框」）。
   - **底部流程带 & 观察要点**：只保留 4 步与两阶段检测要点，不提实例掩码。

2. **CH5 · `mask-rcnn`（`focusMode: 'mask'`）**
   - **专属标题**：「Mask R-CNN 实例分割与像素掩码」
   - **模式与步骤**：锁定 `family = 'mask'`；隐藏 `Mask R-CNN / Faster R-CNN` 切换按钮（**保留场景图切换按钮**）；保留完整 5 步与 `RCNN_FLOWCHART`。

---

### 3.4 `FaceRecognitionLab.tsx`（CH6：拆分「RetinaFace 检测对齐」vs「FaceNet 嵌入拒识」）
1. **CH6 · `retinaface-align`（`focusMode: 'retinaface-align'`）**
   - **专属标题**：「RetinaFace 人脸检测与 5 点相似变换对齐」
   - **步骤切片**：`stepOffset = 0`，取 `STEPS.slice(0, 2)`（`STEP 1/2 人脸框与 5 关键点检测`、`STEP 2/2 相似变换仿射对齐动画`），初始 `localStep = 0`。
   - **新增流程图 `RETINAFACE_ALIGN_FLOWCHART`**（放 `src/modules/m5-recognition/flowcharts.ts`，`id: 'retinaface-align'`，2 行 7 节点，2 步）：
     - Row 1：`in`「输入合影图像」(io,0) → `det`「RetinaFace 框 + 5 关键点」(key,0) → `dc`「置信度达标?」(dec,0) —否→ `skip`「滤除低置信候选」(bad,0)
     - Row 2：`dc` —是→ `sim`「5 点相似变换求 M」(key,1) → `warp`「仿射矫正至标准模板」(op,1) → `out`「输出 160×160 正面人脸」(out,1)
   - **底部流程带 & 观察要点**：只展示前 2 步与检测/对齐要点。

2. **CH6 · `facenet-embed`（`focusMode: 'facenet-embed'`）**
   - **专属标题**：「FaceNet 128D 特征嵌入与欧氏距离拒识」
   - **步骤切片**：`stepOffset = 2`，取 `STEPS.slice(2, 5)`（`STEP 1/3 128D Embedding 超球面簇`、`STEP 2/3 欧氏距离矩阵与阈值拒识`、`STEP 3/3 选做 · 端到端系统联调输出`），初始 `localStep = 0`（对应 `rawStep = 2`）。
   - **新增流程图 `FACENET_EMBED_FLOWCHART`**（放 `src/modules/m5-recognition/flowcharts.ts`，`id: 'facenet-embed'`，2 行 7 节点，3 步）：
     - Row 1：`in`「160×160 对齐人脸」(io,0) → `emb`「FaceNet 提取 128D 嵌入」(key,0) → `gal`「已注册底库向量」(data,1) → `dist`「计算对称欧氏距离矩阵」(op,1)
     - Row 2：`th`「最小距离 d < τ ?」(dec,1) —是→ `id`「匹配命中 · 标注身份」(out,2) / —否→ `unk`「拒识 Unknown」(bad,2)
   - **底部流程带 & 观察要点**：只展示后 3 步与 128D 嵌入/阈值拒识要点。

---

## 4. 配套章节体验打磨（3 项高性价比优化）

### 4.1 章节内页 Tab 单行紧凑标题（解决 CH2 / CH5 顶栏折行）
1. 在 `src/core/types.ts` 中为 `ChapterLabEntry` 增加可选属性 `tabTitle?: string`。
2. 在 `src/pages/ChapterPage.tsx` 的 Tab 渲染处使用 `{entry.tabTitle ?? entry.title}`（悬停 `title={entry.title}` 保留完整名称）。
3. 在 `src/core/registry.ts` 中为条目较多的 CH2（6 项）和 CH5（6 项）补充简洁 `tabTitle`，确保在 1366px/1440px 屏幕下稳稳单行不折行：
   - **CH2**：`通道与伽马`、`仿射变换`、`空间卷积`、`SIFT 特征`、`HOG 描述子`、`全景拼接`
   - **CH5**：`Viola–Jones`、`HOG + SVM`、`YOLOv1（选做）`、`YOLOv3`、`Faster R-CNN`、`Mask R-CNN`

### 4.2 流程图展开/收起状态持久化记忆（解决首屏反复手动收起）
- 在 `src/components/workbench/AlgorithmFlowchartPanel.tsx` 中，初始化 `expanded` 状态时安全读取 `window.localStorage.getItem('cvlab.flowchart.expanded')`（包裹在 `try/catch` 内，无值时回退 `defaultExpanded`）；用户点击展开/收起按钮时写回 `'1'` / `'0'`。
- 效果：用户第一次访问默认展开看到炫酷流程图与代码；若在实操画布时点击了「收起流程图」，切换同章其他算法时自动保持收起状态，不再反复把画布顶出首屏。

### 4.3 清理根目录遗留异常文件
- 检查并删除仓库根目录中误创建的未跟踪文件 `s.includes(AlgorithmFlowchartPanel))`（若存在），保持工作区干净。

---

## 5. 注册表汇总与自动化测试验收标准

### 5.1 `src/modules/allFlowcharts.ts` 与 `allFlowcharts.test.ts`
- 将新增的 6 张流程图全部导出并加入 `ALL_FLOWCHARTS`：
  1. `RGB_GAMMA_FLOWCHART`（`rgb-gamma`）
  2. `AFFINE_TRANSFORM_FLOWCHART`（`affine-transform`）
  3. `SIFT_FEATURES_FLOWCHART`（`sift-features`）
  4. `FASTER_RCNN_FLOWCHART`（`faster-rcnn`）
  5. `RETINAFACE_ALIGN_FLOWCHART`（`retinaface-align`）
  6. `FACENET_EMBED_FLOWCHART`（`facenet-embed`）
- 更新 `src/components/workbench/__tests__/allFlowcharts.test.ts` 总数断言：`25 → 31` 张，确保全部 31 张流程图通过节点完整、高亮合法、**画布内零重叠、箭头零穿框**校验。

### 5.2 专注视图单元测试扩展（`src/pages/__tests__/HomeAtlas.test.tsx`）
在已有 `CH2 HOG 描述子` 与 `CH5 Viola–Jones` 专注测试基础上，补充断言以下代表入口（至少覆盖步骤切片与模式锁定两类）：
1. `/chapter/ch2-basics?entry=affine-2x3`：标题含仿射变换，步骤条为 `STEP 1/2`（不含「原图采样与像素张量」），流程图为 `affine-transform`。
2. `/chapter/ch2-basics?entry=sift-dog`：步骤条为 `STEP 1/2`（不含「RANSAC 迭代投票」）。
3. `/chapter/ch4-segmentation?entry=slic-superpixel`：隐藏 Canny/SLIC 内部切换按钮，展示 SLIC 流程。
4. `/chapter/ch5-detection?entry=faster-rcnn`：步骤条共 4 步（不含 Mask Head），隐藏 Mask/Faster 内部切换按钮。
5. `/chapter/ch6-recognition?entry=facenet-embed`：步骤条从 `STEP 1/3` 开始（不含「人脸框与 5 关键点检测」）。
6. `/chapter/ch7-tracking?entry=lk-optical-flow` 与 `/chapter/ch8-action?entry=i3d-action`：各自隐藏另一章的模式切换按钮。

### 5.3 最终验收命令与浏览器抽查
```powershell
npm test
npm run build
```
通过标准：
- Vitest 全量测试 100% 通过（含 31 张流程图几何防重叠校验与专注视图测试）；
- `tsc -b && vite build` 零错误；
- 浏览器抽查：
  - [ ] CH2 6 个 Tab 单行整齐排布，点选 1–6 每个页面标题、流程图与步骤条各不相同、无重复感；
  - [ ] CH4 SLIC/Canny、CH5 VJ/HOG/Faster/Mask、CH6 RetinaFace/FaceNet、CH7/CH8 光流与实时系统均不再露出跨算法切换开关，但样图/场景/摄像头输入源切换全部正常；
  - [ ] 收起流程图后切换相邻 Tab，保持收起偏好；刷新或重新展开后仍完整正常。
