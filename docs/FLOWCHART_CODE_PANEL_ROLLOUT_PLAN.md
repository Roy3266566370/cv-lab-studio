# CV-Lab Studio 实施方案：全站算法「端到端流程图 + 关键代码」通栏联动推广

> **文档用途**：本方案面向执行 Agent，指导将已在「SIFT 特征匹配与 RANSAC 全景拼接」页面验证通过的**上下通栏式算法流程图 + 关键代码联动面板**，高质量、无遗漏地推广到全站其余 **18 个实验页面（共 23 张算法流程图）**。  
> **参考样板（黄金模板）**：
> - 通用组件：`src/components/workbench/AlgorithmFlowchartPanel.tsx`
> - 样板配置：`src/modules/m1-basics-features/siftStitchFlowchart.ts`
> - 样板接入：`src/modules/m1-basics-features/SiftStitchLab.tsx`
> - 样板测试：`src/components/workbench/__tests__/AlgorithmFlowchartPanel.test.tsx`
> - 权威流程来源：`scripts/algorithm_doc/content_m1_m2.py`、`content_m3_m4.py`、`content_m5_m6.py`

---

## 1. 架构复盘与组件微调（先决步骤）

### 1.1 已定型的交互与视觉规范（不可改动大布局）
用户已确认**上下通栏结构**效果满意，全站必须严格保持一致：
1. **顶部卡片栏**：图标 + 流程图标题 + `输入 ⟶ 输出 · N 节点联动` 徽章 + 语义色图例 + `收起流程图 / 展开流程图与代码` 折叠按钮（默认展开）。
2. **上方全宽流程图区**：居中 `max-w-[1160px]` 矢量 SVG，支持点击节点、键盘 `Enter / Space`、所属当前步骤柔和光晕、选中节点阴影高亮、节点右上角暗色实时数值角标。
3. **下方左解说右代码通栏区**：
   - 左列（`0.92fr`）：节点编号与语义类型徽章、标题、`← i/N →` 逐节点步进器、`IN → OUT` 数据流条、原理解说与实时数值徽标、所属 `STEP` 标签与精炼公式。
   - 右列（`1.28fr`）：暗色关键代码块（`12.5px` 等宽字体、行号、青色高亮行边框），支持 `Python`（教学直观版，默认）与 `TS 实算`（对应浏览器真实执行代码片段）一键切换。
4. **双向联动规则**：
   - 点击上方流程图任意节点 → 展示该节点代码，若 `node.stepIndex !== currentStep` 则同步调用 `onStepChange(node.stepIndex)` 切换下方沙盒步骤；
   - 切换下方沙盒步骤（点步骤条或自动播放）→ `AlgorithmFlowchartPanel` 自动聚焦到新步骤的首个核心/判断节点（通过 `prevStepRef` 防止反向覆写）。

### 1.2 组件前置小升级（`AlgorithmFlowchartPanel.tsx`）
在开始批量接入前，先对 `src/components/workbench/AlgorithmFlowchartPanel.tsx` 做 2 处向后兼容的小增强：
1. **新增第 7 种节点类型 `'data'`**（对齐手册里的预训练权重 / 底库 / 模型加载 / 张量节点）：
   - 更新 `FlowNodeKind = 'io' | 'op' | 'key' | 'dec' | 'bad' | 'out' | 'data'`
   - 配色：`badge: '数据 / 模型'`，`fill: '#F5F3FF'`，`stroke: '#7C3AED'`，`activeFill: '#EDE9FE'`，`text: '#5B21B6'`，`pillBg: 'rgba(124, 58, 237, 0.14)'`
   - 在顶栏图例中按需补充或保持简洁（仅当 `spec.nodes` 含 `data` 时展示紫点 `数据/模型`）。
2. **支持 `spec` 动态切换重置（适配双模式实验）**：
   - `CannySlicLab`、`ClassicDetectLab`、`OpticalFlowI3dLab`、`VideoLiveSystemLab` 4 个双模式实验会根据子模式切换传入不同的 `spec` 对象。
   - 在 `AlgorithmFlowchartPanel` 中增加监听 `spec.title`（或给 `AlgorithmFlowchartSpec` 增加必填 `id: string`）：当 `spec` 切换时，同步将 `selectedNodeId` 重置为新 `spec` 对应 `currentStep` 的核心节点，避免引用到旧流程图的 `nodeId`。
3. **可选 `stepLabelPrefix` / `hideStepSync` 支持（适配 2 个实战系统页）**：
   - `FaceLiveSystemLab` 与 `VideoLiveSystemLab` 没有使用 `AlgorithmWorkbench`，而是自定义工作台 + `ProcessFlowStrip`（`inspectStage` 阶段索引）。
   - 直接在这两个页面的顶部控制栏下方挂载 `<AlgorithmFlowchartPanel ... />`，传入 `currentStep={inspectStage}` 与 `onStepChange={(idx) => setInspectStage(idx)}`（或等效状态）即可无缝联动！

---

## 2. 全站 18 个剩余实验页面（23 张流程图）完整规划清单

> **组织方式建议**：每个模块目录下新建 `flowcharts/` 子目录（或按模块汇总文件），例如：
> - `src/modules/m1-basics-features/flowcharts.ts`（保留已有 `siftStitchFlowchart.ts`，新增 `AFFINE_FLOWCHART`、`CONV_FLOWCHART`）
> - `src/modules/m2-classification/flowcharts.ts`（`BOVW`、`LENET`、`RESNET`）
> - `src/modules/m3-segmentation/flowcharts.ts`（`MEANSHIFT`、`CANNY`、`SLIC`、`FCN`）
> - `src/modules/m4-detection/flowcharts.ts`（`VJ`、`HOG`、`YOLO3`、`RCNN`、`YOLO1`）
> - `src/modules/m5-recognition/flowcharts.ts`（`FACE`、`FACE_LIVE`）
> - `src/modules/m6-video-tracking/flowcharts.ts`（`POSE`、`LK`、`I3D`、`KALMAN`、`DEEPSORT`、`LIVE_ACTION`、`LIVE_MOT`）

### 批次 A：M1 图像基础与特征（2 页 · 2 张流程图，SIFT 已完成）

| 实验文件 | 流程图 ID & 手册来源 | 节点概览（从输入到输出）与 `stepIndex` 映射 | 推荐注入的 `liveMetrics` 动态角标 |
| :--- | :--- | :--- | :--- |
| `AffinePixelLab.tsx`<br>（4 步：`0 raw-sample` / `1 channel-gamma` / `2 affine-2x3` / `3 alpha-blend`） | `AFFINE_FLOWCHART`<br>`content_m1_m2.py :: AFFINE`（12 节点） | **Row 1**：`in`(io,0)→`tensor`(op,0)→`gamma`(op,1)→`build`(op,2)→`inv`(op,2)<br>**Row 2**（逆映射循环框 `stepIndex=2`）：`loop`(op,2)→`back`(key,2)→`dec`「落点在图内?」(dec,2) —是→`bil`「2×2 双线性插值」(key,2) / —否→`zero`「填 0 黑边」(bad,2)<br>**Row 3**：`bil`/`zero` 汇合 →`blend`「Alpha 融合」(op,3)→`out`(out,3) | `gamma`: `γ=${gamma.toFixed(2)}`<br>`build`: `θ=${angle}°`<br>`blend`: `α=${alpha.toFixed(2)}` |
| `ConvolutionMicroscopeLab.tsx`<br>（4 步：`0 sample-gray` / `1 sliding-window` / `2 gx-gy` / `3 edge-mag`） | `CONV_FLOWCHART`<br>`content_m1_m2.py :: CONV`（12 节点） | **Row 1**：`in`(io,0)→`gray`(op,0)→`k`「选定卷积核」(op,1)→`slide`(op,1)→`mac`「局部乘加 Σ K·I」(key,1)→`norm`(op,1)→`more`「遍历完?」(dec,1，否回边至 `slide`)<br>**Row 2**：`grad`「水平/垂直梯度 Gx,Gy」(op,2)→`mag`「幅值 √(Gx²+Gy²)」(key,3)→`th`「超过边缘阈值?」(dec,3) —是→`edge`(out,3) / —否→`bg`(bad,3) | `k`: `${kernelPreset}`<br>`slide`: `(${cursorX},${cursorY})`<br>`mag`: 当前中心响应值 |

---

### 批次 B：M2 图像分类与特征表达（3 页 · 3 张流程图）

| 实验文件 | 流程图 ID & 手册来源 | 节点概览（从输入到输出）与 `stepIndex` 映射 | 推荐注入的 `liveMetrics` 动态角标 |
| :--- | :--- | :--- | :--- |
| `BovwLab.tsx`<br>（4 步：`0 local-desc` / `1 kmeans-vocab` / `2 hist-binning` / `3 svm-ablation`） | `BOVW_FLOWCHART`<br>`content_m1_m2.py :: BOVW`（11 节点） | **Row 1（离线建词典）**：`train`(io,0)→`feat`「提取 SIFT/KAZE」(op,0)→`pool`「汇总描述子」(op,0)→`km`「K-Means 聚类 K 中心」(key,1)<br>**Row 2（单图编码分类）**：`img`(io,2)→`feat2`(op,2)→`assign`「量化落桶（接 `km` 词典虚线）」(op,2)→`hist`「词频直方图 L1 归一化」(key,2)→`fuse`「多特征融合标准化」(op,3)→`svm`「线性 SVM 分类」(op,3)→`out`(out,3) | `km`: `K=${vocabK}`<br>`hist`: `L1 归一化`<br>`svm`: 当前方案准确率 |
| `LeNetStudioLab.tsx`<br>（4 步：`0 lenet-input` / `1 lenet-conv1` / `2 lenet-conv2` / `3 lenet-fc-ablation`） | `LENET_FLOWCHART`<br>`content_m1_m2.py :: LENET`（12 节点） | **Row 1**：`draw`(io,0)→`prep`「缩放归一化 28×28」(op,0)→`c1`「Conv1 6×24×24」(key,1)→`p1`「Pool1 6×12×12」(op,1)→`c2`「Conv2 16×8×8」(key,2)→`p2`「Pool2 16×4×4」(op,2)<br>**Row 2**：`w`「离线 JSON 权重」(data,1，虚线连至 `c1`/`fc`)，`flat`「展平 256D」(op,3)→`fc`「FC1(120)→FC2(84)」(op,3)→`fc3`「FC3(10) Logits」(op,3)→`sm`「Softmax 概率」(key,3)→`out`(out,3) | `draw`: `28×28`<br>`sm`: `Pred=${top1Digit}`<br>`out`: `${(top1Prob*100).toFixed(1)}%` |
| `CifarBoardLab.tsx`<br>（3 步：`0 resnet-skip` / `1 epochs-200` / `2 sample-top5`） | `RESNET_FLOWCHART`<br>`content_m1_m2.py :: RESNET`（12 节点） | **Row 1（残差块解剖，框 `stepIndex=0`）**：`in`(io,0)→`stem`「3×3 Stem Conv」(op,0)→`x`「恒等输入 x」(op,0)分两路：主路 `f1`(3×3+BN+ReLU)→`f2`(3×3+BN)，捷径直连→`add`「F(x)+x 残差相加」(key,0)→`relu`(op,0)<br>**Row 2（全局推理与训练曲线）**：`stack`「4 阶段残差堆叠」(op,1)→`gap`「全局平均池化 512D」(op,1)→`sm`「FC(100)+Softmax」(key,2)→`out`「Top-5 类别预测」(out,2)；旁挂 `train`「200 Epoch 余弦退火训练记录」(data,1) | `train`: `200 Ep`<br>`out`: 当前选中测试样本 Top-1 类别 |

---

### 批次 C：M3 图像语义分割（3 页 · 4 张流程图，含 1 个双模式页）

| 实验文件 | 流程图 ID & 手册来源 | 节点概览（从输入到输出）与 `stepIndex` 映射 | 推荐注入的 `liveMetrics` 动态角标 |
| :--- | :--- | :--- | :--- |
| `MeanShiftLab.tsx`<br>（4 步：`0 ms-scatter-init` / `1 ms-bandwidth-search` / `2 ms-drift` / `3 ms-image-seg`） | `MEANSHIFT_FLOWCHART`<br>`content_m3_m4.py :: MEANSHIFT`（11 节点） | **Row 1**：`in`(io,0)→`seed`「选定起始点 x」(op,0)→（漂移迭代框 `stepIndex=1`）`nb`「搜索半径 h 邻域」(op,1)→`w`「核函数加权」(op,1)→`mean`「计算均值漂移向量 m(x)」(key,1)→`move`「更新位置 x←x+m」(op,2)<br>**Row 2**：`conv`「‖m‖ < ε 收敛?」(dec,2，否回边至 `nb`)—是→`mode`「记录密度峰」(op,2)→`all`「全部点遍历?」(dec,2，否回边至 `seed`)—是→`merge`「合并相近峰值并着同色」(key,3)→`out`(out,3) | `nb`: `h=${bandwidth}`<br>`merge`: 聚类簇数 |
| `CannySlicLab.tsx`（模式 1：`subAlgo === 'canny'`）<br>（5 步：`0 c-gray` / `1 c-gauss` / `2 c-grad` / `3 c-nms` / `4 c-hyst`） | `CANNY_FLOWCHART`<br>`content_m3_m4.py :: CANNY`（12 节点） | **Row 1**：`in`(io,0)→`gray`(op,0)→`gauss`「高斯平滑去噪」(op,1)→`grad`「Sobel 梯度幅值与方向」(op,2)→`nms`「沿梯度方向非极大值抑制」(key,3)<br>**Row 2**：`cls`「双阈值分类 (T_low, T_high)」(dec,4) 分三路：① `≥T_high`→`strong`「强边缘保留」(out,4)；② 介于中间→`weak`「弱边缘候选」(op,4)→`bfs`「8 邻域连通强边缘?」(key,4)→连通并入 `out` / 孤立→`iso`(bad,4)；③ `<T_low`→`none`「直接抑制」(bad,4) | `gauss`: `σ=${sigma.toFixed(1)}`<br>`cls`: `T=${lowT}/${highT}` |
| `CannySlicLab.tsx`（模式 2：`subAlgo === 'slic'`）<br>（4 步：`0 s-grid` / `1 s-iter` / `2 s-update` / `3 s-final`） | `SLIC_FLOWCHART`<br>`content_m3_m4.py :: SLIC`（10 节点） | **Row 1**：`in`(io,0)→`s`「步长 S=√(N/K)」(op,0)→`seed`「均匀网格初始化 K 中心」(op,0)→`adj`「3×3 最低梯度微调」(op,0)<br>**Row 2**（SLIC 迭代框 `stepIndex=1`）：`win`「2S×2S 局部搜索窗」(key,1)→`dist`「Lab+空间加权距离 D」(key,1)→`asg`「分配最近中心」(op,1)→`upd`「重算 K 个聚类质心」(op,2)→`iter`「达迭代次数?」(dec,2，否回边至 `win`)—是→`out`「贴合边界的超像素」(out,3) | `seed`: `K=${slicK}`<br>`dist`: `m=${compactness}`<br>`iter`: 当前迭代轮次 |
| `DeconvFcnLab.tsx`<br>（3 步：`0 deconv-grid` / `1 skip-topology` / `2 rider-compare`） | `FCN_FLOWCHART`<br>`content_m3_m4.py :: FCN`（14 节点） | **Row 1（编码器下采样）**：`in`(io,0)→`bb`「主干卷积编码」(op,0)→`p3`「Pool3 (1/8)」(op,1)→`p4`「Pool4 (1/16)」(op,1)→`p5`「Pool5 (1/32)」(op,1)<br>**Row 2（三级跳跃上采样）**：分支 1：`p5`→`up32`「32× 转置卷积」→`o32`「FCN-32s」(out,2)；分支 2：`p5`→`up2a`「2× 上采样」→`f4`「⊕ Pool4 跳跃融合」(key,1)→`o16`「FCN-16s」(out,2)；分支 3：`f4`→`up2b`「2× 上采样」→`f3`「⊕ Pool3 跳跃融合」(key,1)→`up8`「8× 上采样」→`o8`「FCN-8s 精细掩码」(out,2) | `up32`: `s=${stride}`<br>`o8`: `97.63%` |

---

### 批次 D：M4 目标检测演进（4 页 · 5 张流程图，含 1 个双模式页）

| 实验文件 | 流程图 ID & 手册来源 | 节点概览（从输入到输出）与 `stepIndex` 映射 | 推荐注入的 `liveMetrics` 动态角标 |
| :--- | :--- | :--- | :--- |
| `ClassicDetectLab.tsx`（模式 1：`mode === 'vj'`）<br>（4 步：`0 vj-gray` / `1 vj-integral` / `2 vj-haar` / `3 vj-cascade`） | `VJ_FLOWCHART`<br>`content_m3_m4.py :: VJ`（11 节点） | **Row 1**：`in`(io,0)→`gray`(op,0)→`ii`「构建积分图 I(x,y)」(key,1)→`win`「多尺度滑窗扫描」(op,2)→`haar`「4 角点 O(1) 算 Haar 特征」(op,2)（旁挂 `ab`「AdaBoost 弱分类器权重」(data,2)）<br>**Row 2（级联淘汰漏斗 `stepIndex=3`）**：`s1`「Stage 1 (2 特征)」(dec,3)→`s2`「Stage 2 (10 特征)」(dec,3)→`s3`「Stage 3 (25 特征)」(dec,3)→`face`「输出人脸检测框」(out,3)；各 Stage `否` 分支统一汇入 `rej`「立即淘汰非人脸窗」(bad,3) | `ii`: 当前框 4 角点求和<br>`s3`: 通过窗口数 |
| `ClassicDetectLab.tsx`（模式 2：`mode === 'hog'`）<br>（5 步：`0 hog-gray` / `1 hog-cell` / `2 hog-block` / `3 hog-windows` / `4 hog-heatmap`） | `HOG_FLOWCHART`<br>`content_m3_m4.py :: HOG`（13 节点） | **Row 1（特征提取）**：`in`(io,0)→`gray`(op,0)→`grad`「计算梯度幅值与方向」(op,1)→`cell`「8×8 Cell 9-bin 玫瑰图」(key,1)→`block`「16×16 Block L2 归一化」(key,2)<br>**Row 2（滑窗分类与热力图）**：`win`「多尺度滑窗」(op,3)→`svm`「线性 SVM 判定车辆?」(dec,3) —否→`neg`(bad,3) / —是→`hit`「累加命中框」(op,3)→`heat`「生成重叠热力图」(op,4)→`th`「热度 ≥ 阈值?」(dec,4) —否→`fp`「过滤零星误检」(bad,4) / —是→`out`「连通域合并输出车辆框」(out,4) | `win`: 命中窗数<br>`th`: `th=${heatThresh}` |
| `YoloLab.tsx`<br>（5 步：`0 yolo-input` / `1 yolo-grid` / `2 yolo-anchors` / `3 yolo-conf` / `4 yolo-nms`） | `YOLO3_FLOWCHART`<br>`content_m3_m4.py :: YOLO3`（13 节点） | **Row 1（多尺度预测）**：`in`(io,0)→`lb`「Letterbox 416×416」(op,0)→`bb`「Darknet-53 + FPN」(op,1) 并行分三尺度 `s13`/`s26`/`s52`(op,1) 汇入 `dec`「Anchor 解码候选框」(key,2)<br>**Row 2（置信度与贪心 NMS）**：`conf`「Conf ≥ τ_conf ?」(dec,3) —否→`low`(bad,3) / —是→`sort`「按得分降序」(op,4)→（NMS 循环框）`nms`「IoU > τ_nms ?」(dec,4) —是→`sup`「红框抑制」(bad,4) / —否→`out`「绿框保留输出」(out,4) | `conf`: `τ=${confThresh.toFixed(2)}`<br>`nms`: `IoU=${nmsThresh.toFixed(2)}`<br>`out`: 保留框数 |
| `RcnnLab.tsx`<br>（5 步：`0 fpn-backbone` / `1 anchors-gen` / `2 rpn-proposals` / `3 roi-refine` / `4 mask-head`） | `RCNN_FLOWCHART`<br>`content_m3_m4.py :: RCNN`（11 节点） | **Row 1（一阶段 RPN）**：`in`(io,0)→`bb`「ResNet 主干」(op,0)→`fpn`「FPN 特征金字塔」(op,0)→`anc`「多比例 Anchor 生成」(op,1)→`rpn`「RPN 前景打分+回归」(key,2)→`prop`「Top-K Proposal」(op,2)<br>**Row 2（二阶段精修与掩码）**：`roi`「RoI Align 双线性特征对齐」(key,3) 并行分三头：`cls`「类别分类」(op,3)、`box`「坐标精修」(op,3)、`mask`「28×28 FCN 掩码分支（Mask R-CNN）」(op,4) 汇入 `out`(out,4) | `prop`: 当前候选数<br>`mask`: `family === 'mask' ? '启用' : '关闭'` |
| `YoloV1Lab.tsx`<br>（5 步：`0 grid-encode` / `1 tensor-anatomy` / `2 decode-candidates` / `3 conf-nms` / `4 gt-vs-pred`） | `YOLO1_FLOWCHART`<br>`content_m3_m4.py :: YOLO1`（13 节点） | **Row 1（前向与网格解码）**：`in`(io,0)→`net`「24 Conv + 2 FC」(op,0)→`t`「输出张量 (1,7,7,15)」(data,1)→`cell`「遍历 7×7=49 格」(op,1)→`split`「拆 B1/B2(10) + 5 类」(key,1)→`dec`「转全局坐标得 98 候选」(key,2)<br>**Row 2（过滤与损失边界）**：`deg`「退化无效框?」(dec,2) —是→`bad`(bad,2) / —否→`conf`「类置信度 ≥ τ ?」(dec,3) —否→`low`(bad,3) / —是→`nms`「类别感知 NMS」(op,3)→`out`(out,4)；旁接 `loss`「四分量复合损失对比 GT」(op,4) | `t`: `7×7×15`<br>`conf`: 保留数<br>`out`: 最终框数 |

---

### 批次 E：M5 生物特征与人脸识别（2 页 · 2 张流程图）

| 实验文件 | 流程图 ID & 手册来源 | 节点概览（从输入到输出）与 `stepIndex` 映射 | 推荐注入的 `liveMetrics` 动态角标 |
| :--- | :--- | :--- | :--- |
| `FaceRecognitionLab.tsx`<br>（5 步：`0 retina-detect` / `1 affine-align` / `2 facenet-emb` / `3 dist-reject` / `4 system-integration`） | `FACE_FLOWCHART`<br>`content_m5_m6.py :: FACE`（11 节点） | **Row 1**：`in`(io,0)→`det`「RetinaFace 检测框+5 关键点」(op,0)→`dc`「检测置信度达标?」(dec,0) —否→`skip`(bad,0) / —是→`align`「5 点相似变换仿射对齐 160²」(key,1)→`emb`「FaceNet 提取 128D L2 嵌入」(key,2)<br>**Row 2**：`gal`「已注册底库嵌入」(data,3) 与 `emb` 汇入 `dist`「计算欧氏/余弦距离矩阵」(op,3)→`th`「最小距离 < τ ?」(dec,3) —是→`id`「识别命中并标注身份」(out,4) / —否→`unk`「拒识 Unknown」(bad,4) | `emb`: `128D`<br>`th`: `τ=${tau.toFixed(2)}` |
| `FaceLiveSystemLab.tsx`<br>（直接挂载在顶栏下方，联动 `inspectStage` `0..3`） | `FACE_LIVE_FLOWCHART`<br>`content_m5_m6.py :: FACE_LIVE`（13 节点） | **Row 1**：`load`「离线加载 face-api 模型」(data,0)，`src`「底库照片 / 合影 / 摄像头帧」(io,0)→`det`「SSD/TinyFace 检测」(op,0)→`mc`「score ≥ minConf?」(dec,0) —否→`drop`(bad,0) / —是→`lm`「68 关键点定位对齐」(op,1)→`desc`「128D 描述子推理」(key,1)<br>**Row 2**：`mode`「当前操作模式?」(dec,2) —注册→`reg`「写入浏览器底库」(op,2)；—识别→`match`「遍历底库求最小欧氏距离」(key,2)→`th`「d < τ ?」(dec,3) —是→`ok`「绿框标注姓名」(out,3) / —否→`unk`「红框拒识」(bad,3) | `mc`: `conf≥${minConf.toFixed(2)}`<br>`th`: `τ=${tau.toFixed(2)}` |

---

### 批次 F：M6 视频理解、跟踪与动作识别（5 页 · 7 张流程图，含 2 个双模式页）

| 实验文件 | 流程图 ID & 手册来源 | 节点概览（从输入到输出）与 `stepIndex` 映射 | 推荐注入的 `liveMetrics` 动态角标 |
| :--- | :--- | :--- | :--- |
| `PoseEstimationLab.tsx`<br>（4 步：`0 pose-detect` / `1 pose-gate` / `2 pose-edges` / `3 pose-compare`） | `POSE_FLOWCHART`<br>`content_m5_m6.py :: POSE`（11 节点） | **Row 1（双范式并行）**：`in`(io,0) 分两路：① Top-Down（AlphaPose）：`yolo`「先检人体框」→`crop`「裁剪单人」→`hm17`「预测 COCO-17 热图」(op,0)；② Bottom-Up（OpenPose）：`hm25`「整图 BODY_25 热图」→`peak`「峰值提取」→`paf`「PAF 肢体亲和场组装」(key,2)<br>**Row 2（门控与对比）**：汇入 `gate`「关节置信度 ≥ τ_kpt ?」(dec,1) —是→`keep`「绘制骨架连线」(op,2)→`out`「17 点 vs 25 点同图对比」(out,3) / —否→`rej`「隐藏低置信度关节」(bad,1) | `gate`: `τ=${confThresh.toFixed(2)}` |
| `OpticalFlowI3dLab.tsx`（模式 1：`mode === 'flow'`）<br>（4 步：`0 flow-it` / `1 flow-tensor` / `2 flow-lk` / `3 flow-dense`） | `LK_FLOWCHART`<br>`content_m5_m6.py :: LK`（11 节点） | **Row 1**：`in`「相邻两帧 I(t), I(t+1)」(io,0)→`gray`(op,0)→`grad`「计算 Ix, Iy, It 偏导」(op,0)→`grid`「划分稀疏采样网格」(op,1)→`acc`「窗口累加 2×2 结构张量 M」(key,1)<br>**Row 2**：`eig`「det(M) 足够大?」(dec,1) —否→`ap`「平坦/孔径退化，置零」(bad,1) / —是→`solve`「求解 M·[u,v]ᵀ = −b」(key,2)→`clip`「限幅滤异常值」(op,2)→`hsv`「映射 HSV 方向色轮」(op,3)→`out`「叠加矢量与稠密色图」(out,3) | `acc`: `win=${winSize}`<br>`solve`: 有效矢量数 |
| `OpticalFlowI3dLab.tsx`（模式 2：`mode === 'i3d'`）<br>（3 步：`0 i3d-inflate` / `1 i3d-sample` / `2 i3d-top5`） | `I3D_FLOWCHART`<br>`content_m5_m6.py :: I3D`（10 节点） | **Row 1**：`in`「视频片段」(io,1)→`samp`「均匀采样 T 帧时空立方体」(op,1)→`inf`「2D 核膨胀为 3D 核 k×k×k」(key,0) 并行分双流：`rgb`「RGB 外观流」与 `flow`「光流运动流」(op,1)<br>**Row 2**：双流分别 `sm`「Softmax 概率」(op,2)→`avg`「双流概率融合平均」(op,2)→`ood`「域外低置信度 OOD?」(dec,2) —否→`top5`「输出 Top-5 动作类别」(out,2) / —是→`warn`「标注 OOD 失败原因」(bad,2) | `samp`: 当前视频名<br>`top5`: Top-1 类别 |
| `KalmanTrackingLab.tsx`<br>（4 步：`0 kf-predict` / `1 kf-update` / `2 kf-dropout` / `3 kf-joints`） | `KALMAN_FLOWCHART`<br>`content_m5_m6.py :: KALMAN`（9 节点） | **Row 1（Predict）**：`init`「初始状态 x₀=[x,y,vx,vy]ᵀ, P₀」(io,0)→（递归循环框 `stepIndex=0`）`pred`「状态外推 x̂⁻=Fx, P⁻=FPFᵀ+Q」(key,0)→`has`「本帧有观测 z_k ?」(dec,2) —否（遮挡丢帧）→`only`「仅惯性外推，协方差椭圆膨胀」(bad,2)<br>**Row 2（Update）**：—是→`innov`「计算新息 y=z−Hx̂⁻」(op,1)→`gain`「计算卡尔曼增益 K_k」(key,1)→`upd`「状态与协方差更新 x̂⁺, P⁺」(op,1)→`out`「平滑估计轨迹 / 去抖骨架」(out,3)→`next`「推进至 k+1」(op,0，虚线回边至 `pred`) | `pred`: `Q=${processNoise}`<br>`gain`: `R=${measNoise}` |
| `DeepSortMotLab.tsx`<br>（4 步：`0 mot-detect` / `1 mot-predict` / `2 mot-match` / `3 mot-trail`） | `DEEPSORT_FLOWCHART`<br>`content_m5_m6.py :: DEEPSORT`（11 节点） | **Row 1**：`frame`「视频第 t 帧」(io,0)→`det`「YOLOv5 检测框+外观特征」(op,0) 与 `pred`「已有轨迹卡尔曼预测」(op,1) 汇入 `cost`「联合代价矩阵 C=λ(1−IoU)+(1−λ)d_cos」(key,2)<br>**Row 2**：`gate`「代价 ≤ 门控阈值?」(dec,2) —否→`ban`「置为禁止匹配 ∞」(bad,2) / —是→`km`「匈牙利算法全局最优分配」(key,2)→三类生命周期输出：`m`「成功匹配更新轨迹」(out,3)、`ut`「未匹配轨迹计数老化」(op,3)、`ud`「未匹配检测建新轨迹」(op,3)→`trail`「渲染多目标 ID 尾迹」(out,3) | `cost`: `λ=${lambda.toFixed(2)}`<br>`gate`: `gate=${gateThresh.toFixed(2)}` |
| `VideoLiveSystemLab.tsx`（模式 1：`mode === 'action'`）<br>（直接挂载顶栏下方，联动 `inspectStage`） | `LIVE_ACTION_FLOWCHART`<br>`content_m5_m6.py :: LIVE_ACTION`（11 节点） | **Row 1**：`cam`「摄像头 / 视频帧」(io,0)→`mp`「MediaPipe Pose 33 关节点」(data,0)→`vis`「可见度 ≥ 门限?」(dec,1) —否→`ext`「卡尔曼惯性外推补帧」(bad,1) / —是→`kf`「在线卡尔曼滤波去抖」(op,1)<br>**Row 2**：汇入 `geo`「计算肘/膝/肩几何夹角」(op,2)→`rule`「7 类动作规则打分」(key,2)→`norm`「相对肩宽归一化」(op,2)→`vote`「滑窗时序多数投票防闪烁」(key,3)→`cnt`「状态机峰值动作计数」(op,3)→`out`「实时骨骼+动作标签+计数」(out,3) | `cam`: `${fps} FPS`<br>`out`: 当前识别动作 |
| `VideoLiveSystemLab.tsx`（模式 2：`mode === 'mot'`）<br>（直接挂载顶栏下方，联动 `inspectStage`） | `LIVE_MOT_FLOWCHART`<br>`content_m5_m6.py :: LIVE_MOT`（12 节点） | **Row 1**：`cam`「摄像头 / 视频帧」(io,0)→`det`「MediaPipe EfficientDet 80 类检测」(data,0) 与 `pred`「轨迹卡尔曼预测」(op,1)→`app`「16D 颜色直方图外观特征」(op,1)→`match`「联合代价+匈牙利匹配」(key,2)<br>**Row 2**：匹配结果分流：① 命中 `m`(op,2)→`hits`「连续命中 ≥ 3 帧?」(dec,3)→`conf`「确认态绿框+ID 尾迹」(out,3)；② 漏检→`lost`「丢失超上限?」(dec,3) —是→`del`「销毁轨迹」(bad,3) / —否→`keep`「暂态外推保留」(op,3)；③ 新检测→`new`「创建暂态新轨迹」(op,3) | `cam`: `${fps} FPS`<br>`conf`: 活跃轨迹数 |

---

## 3. 流程图 SVG 坐标与代码编写硬性规范（防止重叠、错位与字小）

执行 Agent 在编写所有 23 张流程图配置时，必须严格遵循以下参数基准（与已验证的 `siftStitchFlowchart.ts` 一致）：

### 3.1 统一画布与坐标栅格
- **`viewBoxWidth`**：统一采用 `940`（节点较少时可 `900`–`940`，切勿超过 `980`，否则字体会被等比缩小）。
- **`viewBoxHeight`**：
  - **2 行结构（9–12 节点，推荐首选）**：`viewBoxHeight = 236` ~ `250`（Row 1 `y = 52`，通道 `y = 114`，Row 2 `y = 178`，回边 `y = 224`）。
  - **3 行结构（13–15 节点）**：`viewBoxHeight = 312` ~ `324`（Row 1 `y = 48`，通道 `y = 101`，Row 2 `y = 158`，回边 `y = 204`，通道 2 `y = 230`，Row 3 `y = 278`）。
- **节点推荐尺寸**：
  - 标准矩形 `op` / `key` / `io` / `out` / `data`：`w = 108 ~ 176`，`h = 42 ~ 44`；
  - 菱形判断 `dec`：`w = 112 ~ 134`，`h = 52 ~ 56`；
  - 短剔除框 `bad`：`w = 88 ~ 116`，`h = 38 ~ 42`。
- **文本长度上限**（确保永不溢出节点边界）：
  - `label`：≤ 9 个汉字（或等效长度），如 `距离变换羽化融合`；
  - `sublabel`：≤ 18 个半角字符（或 ≤ 10 汉字），如 `w₁·I₁ + (1−w₁)·Warp`；
  - `liveMetrics` 实时角标：≤ 8 字符，如 `τ=0.75`、`47内点`、`K=50`。
- **防碰撞规则**：
  - 任意两节点水平净间距 ≥ `22px`，垂直净间距 ≥ `34px`；
  - 连线终点距离目标节点边缘留 `2px` 箭头余量（例如目标左边缘 `x = 140`，则路径终点 `x = 138`）；
  - 分支标签 `(labelX, labelY)` 避开相邻节点右上角的实时角标区域（参考 `siftStitchFlowchart.ts` 中 `e-iter-warp` 的 `labelX: 690` 避开节点 14 的右上角标）。

### 3.2 关键代码编写质量要求
- **Python 教学代码（必填）**：每个节点 `4 ~ 9` 行，使用标准 `cv2` / `numpy` / `torch` / 清晰伪代码风格，附 1 行中文意图注释，并用 `pythonHighlight` 高亮最核心的 `1 ~ 3` 行（0-based 行号）。
- **TS 实算代码（核心节点强烈推荐）**：直接摘取 `src/core/algorithms/*.ts` 或对应 `*Lab.tsx` 中的真实关键代码（`3 ~ 8` 行），并准确填写 `sourceRef`（如 `src/core/algorithms/canny.ts`），不要编造不存在的函数名。
- **数据契约**：每个节点必填 `inputSpec`、`outputSpec`、`explanation`（1–2 句直白中文）、`formulaText`（简短核心式）。

---

## 4. 分批执行与自动化防错校验

### 4.1 推荐执行顺序
1. **Stage 0**：升级 `AlgorithmFlowchartPanel.tsx`（增加 `'data'` 语义类型、支持 `spec.id` 切换重置）。
2. **Stage 1（M1 + M2）**：完成 `AffinePixelLab`、`ConvolutionMicroscopeLab`、`BovwLab`、`LeNetStudioLab`、`CifarBoardLab`（5 页 5 图）。
3. **Stage 2（M3 + M4）**：完成 `MeanShiftLab`、`CannySlicLab`（双图）、`DeconvFcnLab`、`ClassicDetectLab`（双图）、`YoloLab`、`RcnnLab`、`YoloV1Lab`（7 页 9 图）。
4. **Stage 3（M5 + M6）**：完成 `FaceRecognitionLab`、`FaceLiveSystemLab`、`PoseEstimationLab`、`OpticalFlowI3dLab`（双图）、`KalmanTrackingLab`、`DeepSortMotLab`、`VideoLiveSystemLab`（双图）（7 页 9 图）。
5. **Stage 4（全量结构测试 + 生产构建）**：跑全站流程图完整性与**零重叠几何校验测试**。

### 4.2 必须补充的自动化校验测试（`src/components/workbench/__tests__/allFlowcharts.test.ts`）
导出一个全站汇总列表 `ALL_FLOWCHARTS`（含 `SIFT_STITCH_FLOWCHART` 及全部 23 张新流程图，共 24 张），用 Vitest 自动校验每一张图：
1. **节点序号与唯一性**：`id` 无重复，`order` 严格为 `1..N`。
2. **连线完整性**：每条 `edge.from` 与 `edge.to` 必须存在于 `nodes` 中，且 `edge.path` 非空。
3. **步骤映射合法性**：所有节点的 `stepIndex` 都在 `0 .. expectedStepCount - 1` 合法范围内。
4. **代码与说明完整**：每个节点 `code.python.length >= 2`、`inputSpec`、`outputSpec`、`explanation` 均非空；所有 `pythonHighlight` / `typescriptHighlight` 索引不越界。
5. **几何防重叠 + 不出画布校验（强烈推荐！）**：
   - 每个节点矩形 `[x - w/2, x + w/2] × [y - h/2, y + h/2]` 必须完全落在 `[0, viewBoxWidth] × [0, viewBoxHeight]` 内；
   - 任意两节点的外接矩形不得相交（`!(aRight <= bLeft || bRight <= aLeft || aBottom <= bTop || bBottom <= aTop)` 必须为 `false`）。

### 4.3 最终验收命令与浏览器抽查
```powershell
npm test
npm run build
```
验收通过标准：
- 全站 Vitest 测试（含 `allFlowcharts.test.ts` 几何防重叠校验）**100% 通过**；
- `tsc -b && vite build` **零错误**；
- 浏览器抽查至少 1 个单模式页（如 `LeNet` / `Canny`）、1 个双模式切换页（`ClassicDetectLab` 切换 `VJ ↔ HOG`、`OpticalFlowI3dLab` 切换 `LK ↔ I3D`）、1 个实战系统页（`FaceLiveSystemLab` 或 `VideoLiveSystemLab`）：
  - 上下通栏清晰无小字、节点无重叠、箭头不穿框；
  - 点击流程图节点能联动代码与下方沙盒步骤；
  - 切换双模式子算法时，上方流程图同步切换且不报错；
  - 收起/展开按钮丝滑正常。
