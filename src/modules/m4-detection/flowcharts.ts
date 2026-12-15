import { defineFlowchart } from '../../components/workbench/flowchartLayout';
import {
  FASTER_RCNN_VISUALS, HOG_DESCRIPTOR_VISUALS, HOG_VISUALS, RCNN_VISUALS, VJ_VISUALS,
  YOLO1_VISUALS, YOLO2_VISUALS, YOLO3_VISUALS,
} from './flowVisuals';

export const VJ_FLOWCHART = defineFlowchart({
  id: "viola-jones",
  visualCards: 'compact',
  visuals: VJ_VISUALS,
  title: "Viola-Jones 人脸检测 · 端到端算法流程图与关键代码",
  subtitle: "索尔维合影的灰度积分图、Haar 响应和级联筛选；实际人脸框由 OpenCV 离线导出",
  steps: ["合影灰度化","积分图 4 角点 O(1) 演算","Haar 矩形特征响应","2→10→25 级联淘汰漏斗"],
  rows: [[
    {
      id: "in", kind: "io", label: "输入索尔维合影", sublabel: "H × W × 3", stepIndex: 0,
      inputSpec: "索尔维会议合影", outputSpec: "RGB 像素和图像尺寸",
      explanation: "浏览器解码历史合影，用同一张图演示亮度、矩形求和和人脸框。",
      formulaText: "I∈[0,255]ᴴˣᵂˣ³",
      code: {
        python: [
          "# 解码彩色合影并读取实际图像宽高",
          "bgr = cv2.imread(\"solvay.jpg\", cv2.IMREAD_COLOR)",
          "assert bgr is not None",
          "height, width = bgr.shape[:2]",
        ], pythonHighlight: [1,3],
      },
    },
    {
      id: "gray", kind: "op", label: "灰度化", sublabel: "保留明暗结构", stepIndex: 0,
      inputSpec: "RGB 像素", outputSpec: "H×W 单通道亮度图",
      explanation: "Haar 模板比较眼眶、颊部等区域的亮度，先把三通道投影成一个亮度值。",
      formulaText: "Y=0.299R+0.587G+0.114B",
      code: {
        python: [
          "# 将彩色合影转换为单通道亮度图",
          "gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)",
          "histogram = np.bincount(gray.ravel(), minlength=256)",
          "assert gray.shape == (height, width)",
        ], pythonHighlight: [1],
      },
    },
    {
      id: "ii", kind: "key", label: "构建积分图", sublabel: "四角点 O(1)", stepIndex: 1,
      inputSpec: "单通道亮度、拖选矩形边界", outputSpec: "积分图及当前矩形像素和",
      explanation: "积分图记录从原点到各位置的累积和。拖选矩形时使用四个边角，矩形越大也只需四次读取。",
      formulaText: "Σ矩形=D−B−C+A",
      code: {
        python: [
          "# 首行首列为零，闭区间右下角向外偏一格",
          "ii = cv2.integral(gray, sdepth=cv2.CV_64F)",
          "A, B = ii[y1, x1], ii[y1, x2+1]",
          "C, D = ii[y2+1, x1], ii[y2+1, x2+1]",
          "region_sum = D - B - C + A",
        ], pythonHighlight: [1,4],
        typescript: [
          "const stride = width + 1;",
          "const A = ii[y1 * stride + x1];",
          "const B = ii[y1 * stride + (x2 + 1)];",
          "const C = ii[(y2 + 1) * stride + x1];",
          "const D = ii[(y2 + 1) * stride + (x2 + 1)];",
          "const sum = D - B - C + A;",
        ], typescriptHighlight: [1,4,5], sourceRef: "src/core/algorithms/detection.ts",
      },
    },
    {
      id: "win", kind: "op", label: "多尺度滑窗", sublabel: "位置 × 尺度", stepIndex: 2,
      inputSpec: "灰度图或积分图、基本人脸窗口", outputSpec: "待打分的候选窗口",
      explanation: "改变窗口的大小和位置以搜索不同尺寸的人脸。浏览器的拖框可检查任意一块的 Haar 响应。",
      formulaText: "Wₛ=(x,y,⌊24s⌋,⌊24s⌋)",
      code: {
        python: [
          "# 在多个比例下枚举可能存在人脸的窗口",
          "for scale in scales:",
          "    size = round(24 * scale)",
          "    for y in range(0, height-size+1, stride):",
          "        for x in range(0, width-size+1, stride):",
          "            evaluate_window(x, y, size)",
        ], pythonHighlight: [2,4],
      },
    },
    {
      id: "haar", kind: "op", label: "Haar 矩形差", sublabel: "亮区和 − 暗区和", stepIndex: 2,
      inputSpec: "积分图、候选窗口与矩形模板", outputSpec: "Haar 特征响应",
      explanation: "矩形模板把窗口分为明暗子区，每块用四角点计算。页面支持眼区、鼻侧与鼻梁三种示例。",
      formulaText: "f=Σ白−Σ黑",
      code: {
        python: [
          "# 用上下两矩形示意眼区和颊部的亮度差",
          "mid = (y1 + y2) // 2",
          "dark = integral_rect(ii, x1, y1, x2, mid)",
          "bright = integral_rect(ii, x1, min(y2, mid+1), x2, y2)",
          "response = bright - dark",
        ], pythonHighlight: [2,4],
        typescript: [
          "const midY = Math.floor((y1 + y2) / 2);",
          "const topDark = queryIntegralRect(ii, width, height, x1, y1, x2, midY).sum;",
          "const botBright = queryIntegralRect(ii, width, height, x1, Math.min(y2, midY + 1), x2, y2).sum;",
          "return { whiteSum: botBright, blackSum: topDark, response: botBright - topDark };",
        ], typescriptHighlight: [1,2,3], sourceRef: "src/core/algorithms/detection.ts",
      },
    },
  ], [
    {
      id: "ab", kind: "data", label: "AdaBoost 权重", sublabel: "离线选特征", stepIndex: 2,
      inputSpec: "标注人脸/背景窗与 Haar 特征库", outputSpec: "弱分类器及权重 α",
      explanation: "训练时反复提高误分类窗口的权重，选择有判别力的 Haar 特征。真实合影结果来自离线 OpenCV 级联。",
      formulaText: "αₜ=½ ln((1−εₜ)/εₜ)",
      code: {
        python: [
          "# 按加权错误率确定当前弱分类器的投票权",
          "weak, error = best_weighted_stump(train_features, target, weights)",
          "error = np.clip(error, 1e-8, 1 - 1e-8)",
          "alpha = 0.5 * np.log((1 - error) / error)",
          "weights *= np.exp(-alpha * target * weak(train_features))",
          "weights /= weights.sum()",
        ], pythonHighlight: [1,3],
      },
    },
    {
      id: "s1", kind: "dec", label: "第一级通过?", sublabel: "演示：2 特征", stepIndex: 3,
      inputSpec: "初始候选窗与第一级分类器", outputSpec: "快速通过或提前淘汰",
      explanation: "第一级使用少量特征排除明显背景。页面用固定的背景窗和人脸窗回放 2→10→25 漏斗。",
      formulaText: "通过 ⇔ Σᵢαᵢhᵢ≥τ₁",
      code: {
        python: [
          "# 用最少的弱分类器快速淘汰大部分背景候选",
          "stage = toy_stages[0]",
          "margin = sum(alpha * weak(window) for alpha, weak in stage.stumps) - stage.threshold",
          "passed1 = margin >= 0",
        ], pythonHighlight: [2,3],
        typescript: [
          "const rejectedAt = rows.findIndex((r) => !r.keep);",
          "const evaluated = rows.slice(0, rejectedAt < 0 ? cascadeStageView : Math.min(cascadeStageView, rejectedAt + 1));",
          "const cumulativeWeak = evaluated.reduce((s, r) => s + r.weak, 0);",
        ], typescriptHighlight: [0,1,2], sourceRef: "src/modules/m4-detection/ClassicDetectLab.tsx",
      },
    },
    {
      id: "s2", kind: "dec", label: "第二级通过?", sublabel: "演示：10 特征", stepIndex: 3,
      inputSpec: "第一级通过窗和第二级分类器", outputSpec: "进入精筛或被淘汰",
      explanation: "第二级只检查已通过窗口，增加特征用于判断粗筛无法分辨的候选。",
      formulaText: "Pass₂=Pass₁∧(H₂≥τ₂)",
      code: {
        python: [
          "# 延迟计算更昂贵的第二级特征",
          "passed2 = False",
          "if passed1:",
          "    stage2_score = sum(a * h(window) for a, h in toy_stages[1].stumps)",
          "    passed2 = stage2_score >= toy_stages[1].threshold",
        ], pythonHighlight: [2,3],
      },
    },
    {
      id: "s3", kind: "dec", label: "第三级通过?", sublabel: "演示：25 特征", stepIndex: 3,
      inputSpec: "第二级通过窗和第三级分类器", outputSpec: "最终通过或淘汰",
      explanation: "最后一级检查更细的明暗关系。角标显示离线级联在整张合影上输出的框数。",
      formulaText: "Pass=∧ₖ(Hₖ≥τₖ)",
      code: {
        python: [
          "# 只对幸存窗口执行最终示意分类级",
          "passed3 = False",
          "if passed2:",
          "    stage3_score = sum(a * h(window) for a, h in toy_stages[2].stumps)",
          "    passed3 = stage3_score >= toy_stages[2].threshold",
        ], pythonHighlight: [2,4],
      },
    },
    {
      id: "face", kind: "out", label: "输出人脸框", sublabel: "OpenCV 离线结果", stepIndex: 3,
      inputSpec: "全级通过的候选窗口", outputSpec: "合并后的实际检测框",
      explanation: "OpenCV 离线运行合影的整级模型并合并邻近候选，浏览器读取结果并叠加框。",
      formulaText: "(x,y,w,h)→(x,y,x+w,y+h)",
      code: {
        python: [
          "# 离线检测合影并转换为左上右下坐标",
          "path = cv2.data.haarcascades + \"haarcascade_frontalface_default.xml\"",
          "detector = cv2.CascadeClassifier(path)",
          "rects = detector.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=4, minSize=(20, 20))",
          "faces = [(x, y, x+w, y+h) for x, y, w, h in rects]",
        ], pythonHighlight: [2,3],
      },
    },
  ], [
    null,
    null,
    {
      id: "rej", kind: "bad", label: "淘汰背景窗", sublabel: "首次失败即停止", stepIndex: 3,
      inputSpec: "任一级低于阈值的窗口", outputSpec: "拒绝窗口与失败级编号",
      explanation: "级联遇到首个失败就结束该窗口，提高密集扫描的速度。",
      formulaText: "reject=首个满足 Hₖ<τₖ 的 k",
      code: {
        python: [
          "# 遇到首个失败级立即结束这个窗口",
          "for k, stage in enumerate(stages):",
          "    if stage.score(window) < stage.threshold:",
          "        reject_log.append((window, k + 1))",
          "        break",
        ], pythonHighlight: [2,3],
      },
    },

    null,
    null,
  ]],
  edges: [
    ["in", "gray"],
    ["gray", "ii"],
    ["ii", "win"],
    ["win", "haar"],
    ["haar", "s1"],
    ["ab", "s1", "权重", "loop"],
    ["s1", "s2", "是", "yes"],
    ["s2", "s3", "是", "yes"],
    ["s3", "face", "是", "yes"],
    ["s1", "rej", "否", "no"],
    ["s2", "rej", "否", "no"],
    ["s3", "rej", "否", "no"],
  ],
  groups: [{"id":"cascade","label":"级联筛选","row":1,"from":"s1","to":"s3","stepIndex":3}],
});

export const HOG_DESCRIPTOR_FLOWCHART = defineFlowchart({
  id: 'hog-descriptor',
  visualCards: true,
  visuals: HOG_DESCRIPTOR_VISUALS,
  title: 'HOG 梯度方向直方图描述子 · 端到端特征提取流程图与关键代码',
  subtitle: '专注 CH2 局部特征提取：灰度化 → 中心差分梯度 → 8×8 Cell 9-bin 投票 → 16×16 Block L2 归一化',
  steps: ['图像灰度化', '8×8 Cell 方向梯度', '16×16 Block L2 归一化'],
  rows: [
    [
      {
        id: 'in', kind: 'io', label: '输入样本图像', sublabel: 'H × W × 3', stepIndex: 0,
        inputSpec: '待提取局部特征的彩色图像帧', outputSpec: 'RGB 像素与图像尺寸',
        explanation: '读取样本图像帧并解码为像素数组，为后续逐像素边缘梯度计算提供输入。',
        formulaText: 'I ∈ [0, 255]^(H×W×3)',
        code: {
          python: [
            '# 读取样本图像并获取宽高尺寸',
            'bgr = cv2.imread(frame_path, cv2.IMREAD_COLOR)',
            'assert bgr is not None',
            'height, width = bgr.shape[:2]',
          ],
          pythonHighlight: [1, 3],
        },
      },
      {
        id: 'gray', kind: 'op', label: '图像灰度化', sublabel: 'RGB → 单通道 I', stepIndex: 0,
        inputSpec: '三通道彩色像素', outputSpec: '单通道亮度场 I(x, y)',
        explanation: 'HOG 关注物体轮廓与纹理方向，先将三通道颜色按人眼感知权重投影为单通道亮度图。',
        formulaText: 'I = 0.299R + 0.587G + 0.114B',
        code: {
          python: [
            '# 转为单通道浮点灰度图，保留轮廓明暗变化',
            'gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)',
            'gray = gray.astype(np.float32)',
            'assert gray.shape == (height, width)',
          ],
          pythonHighlight: [1, 2],
          typescript: [
            'const gray = rgbaToGrayscale(img.data, img.width, img.height);',
            '// 随后按中心差分在单通道亮度场上计算水平与垂直梯度',
          ],
          typescriptHighlight: [0],
          sourceRef: 'src/core/algorithms/imageOps.ts',
        },
      },
      {
        id: 'grad', kind: 'op', label: '中心差分梯度', sublabel: '幅值 M · 方向 θ', stepIndex: 1,
        inputSpec: '灰度图像素及其上下左右邻居', outputSpec: '梯度幅值 M 与无符号方向 θ ∈ [0°,180°)',
        explanation: '用水平/垂直中心差分求梯度向量，并将方向折叠到 0°–180° 无符号区间，使明暗反转的边缘落在同一方向桶。',
        formulaText: 'M=√(Gx²+Gy²), θ=atan2(Gy,Gx) mod 180°',
        code: {
          python: [
            '# 中心差分估计水平与垂直梯度，并计算幅值与无符号方向',
            'gx = gray[y, x + 1] - gray[y, x - 1]',
            'gy = gray[y + 1, x] - gray[y - 1, x]',
            'mag = np.hypot(gx, gy)',
            'ang = np.degrees(np.arctan2(gy, gx)) % 180.0',
          ],
          pythonHighlight: [1, 2, 4],
          typescript: [
            'const gx = gray[y * w + (x + 1)] - gray[y * w + (x - 1)];',
            'const gy = gray[(y + 1) * w + x] - gray[(y - 1) * w + x];',
            'const mag = Math.hypot(gx, gy);',
            'let ang = (Math.atan2(gy, gx) * 180) / Math.PI;',
            'if (ang < 0) ang += 180;',
          ],
          typescriptHighlight: [0, 1, 2],
          sourceRef: 'src/core/algorithms/detection.ts',
        },
      },
      {
        id: 'cell', kind: 'key', label: '8×8 Cell 投票', sublabel: '9-bin 方向玫瑰图', stepIndex: 1,
        inputSpec: '8×8 单元内 64 像素的 (M, θ)', outputSpec: '9 维梯度方向直方图',
        explanation: '将 0°–180° 等分为 9 个 20° 区间，每个像素以自身梯度幅值作为权重向对应方向桶投票，形成局部轮廓签名。',
        formulaText: 'H_j = Σ_{p∈Cell} M_p · 𝟙[⌊θ_p/20°⌋ = j]',
        code: {
          python: [
            '# 统计 8×8 Cell 内的 9-bin 幅值加权方向直方图',
            'hist = np.zeros(9, dtype=np.float32)',
            'bin_idx = np.minimum(8, (cell_ang // 20).astype(int))',
            'for b, m in zip(bin_idx.ravel(), cell_mag.ravel()):',
            '    hist[b] += m',
          ],
          pythonHighlight: [2, 4],
          typescript: [
            'const bin = Math.min(8, Math.floor(ang / 20));',
            'bins[bin] += mag;',
            'total += mag;',
          ],
          typescriptHighlight: [0, 1],
          sourceRef: 'src/core/algorithms/detection.ts',
        },
      },
    ],
    [
      {
        id: 'block', kind: 'key', label: '16×16 Block 拼接', sublabel: '2×2 Cell → 36 维', stepIndex: 2,
        inputSpec: '相邻 2×2 共四个 8×8 Cell 直方图', outputSpec: '36 维原始块特征向量 v',
        explanation: '把相邻 4 个 Cell 的 9 维直方图首尾拼接成 36 维向量，保留更大空间范围的结构组合关系。',
        formulaText: 'v = [H₁ ‖ H₂ ‖ H₃ ‖ H₄] ∈ ℝ³⁶',
        code: {
          python: [
            '# 将 2×2 相邻 Cell 拼接为 36 维 Block 原始向量',
            'v = np.concatenate([h_tl, h_tr, h_bl, h_br])',
            'norm_l2 = float(np.linalg.norm(v))',
            'assert v.shape == (36,)',
          ],
          pythonHighlight: [1, 2],
          typescript: [
            'const flat = cellHistograms.flatMap((c) => c.bins);',
            'const norm = Math.sqrt(flat.reduce((s, x) => s + x * x, 0));',
          ],
          typescriptHighlight: [0, 1],
          sourceRef: 'src/core/algorithms/detection.ts',
        },
      },
      {
        id: 'norm-check', kind: 'dec', label: '‖v‖₂ ≥ ε ?', sublabel: '检查平坦区', stepIndex: 2,
        inputSpec: '36 维块向量 v 及其 L2 范数', outputSpec: '正常归一化或平坦区置零',
        explanation: '判断该 16×16 区域是否存在足够边缘能量：若为纯色平坦区（‖v‖₂ 极小），需防止除以接近 0 的数放大噪声。',
        formulaText: '‖v‖₂ = √(Σ v_i²) ≥ ε',
        code: {
          python: [
            '# 数值稳定性保护：判断当前块是否为低梯度平坦区',
            'eps = 1e-4',
            'has_texture = norm_l2 >= eps',
            'if not has_texture:',
            '    descriptor = np.zeros_like(v)',
          ],
          pythonHighlight: [2, 3],
          typescript: [
            'if (norm < eps) return flat.map(() => 0);',
          ],
          typescriptHighlight: [0],
          sourceRef: 'src/core/algorithms/detection.ts',
        },
      },
      {
        id: 'norm', kind: 'out', label: 'L2 归一化描述子', sublabel: 'v̂ = v / ‖v‖₂', stepIndex: 2,
        inputSpec: '有效纹理块的 36 维原始向量 v', outputSpec: '单位范数 36D HOG 局部描述子',
        explanation: '将 36 维向量除以其 L2 范数（单位化），抵消整体对比度与光照倍增变化，得到光照鲁棒的 HOG 块描述子。',
        formulaText: 'v̂ = v / ‖v‖₂ ,  ‖v̂‖₂ = 1',
        code: {
          python: [
            '# 沿 Block 执行 L2 归一化，消除局部对比度与光照缩放影响',
            'descriptor = v / norm_l2',
            'assert np.isclose(np.linalg.norm(descriptor), 1.0)',
            '# 供后续分类或目标检测器作为局部结构特征使用',
          ],
          pythonHighlight: [1, 2],
          typescript: [
            'return flat.map((x) => x / norm);',
          ],
          typescriptHighlight: [0],
          sourceRef: 'src/core/algorithms/detection.ts',
        },
      },
      {
        id: 'flat', kind: 'bad', label: '平坦区置零', sublabel: '避免除零放噪', stepIndex: 2,
        inputSpec: '‖v‖₂ < ε 的无纹理平坦块', outputSpec: '36 维全零向量',
        explanation: '对于天空、纯白墙面等几乎没有边缘梯度的平坦块，直接输出全零向量，防止微小传感器噪声被归一化放大成假边缘。',
        formulaText: '‖v‖₂ < ε  ⇒  v̂ = 0 ∈ ℝ³⁶',
        code: {
          python: [
            '# 平坦区无显著边缘方向，直接输出零向量防止噪声放大',
            'descriptor = np.zeros(36, dtype=np.float32)',
            'norm_after = float(np.linalg.norm(descriptor))',
            'assert norm_after == 0.0',
          ],
          pythonHighlight: [1],
          typescript: [
            'if (norm < eps) return flat.map(() => 0);',
          ],
          typescriptHighlight: [0],
          sourceRef: 'src/core/algorithms/detection.ts',
        },
      },
    ],
  ],
  edges: [
    ['in', 'gray'],
    ['gray', 'grad'],
    ['grad', 'cell'],
    ['cell', 'block'],
    ['block', 'norm-check'],
    ['norm-check', 'norm', '是', 'yes'],
    ['norm-check', 'flat', '否', 'no', 'below'],
  ],
  groups: [
    { id: 'hog-norm-group', label: 'Block 归一化与防除零保护', row: 1, from: 'block', to: 'flat', stepIndex: 2, accent: '#06B6D4' },
  ],
});

export const HOG_FLOWCHART = defineFlowchart({
  id: "hog",
  visualCards: 'compact',
  visuals: HOG_VISUALS,
  title: "HOG + SVM 车辆热力图 · 端到端算法流程图与关键代码",
  subtitle: "在公路帧实时观察梯度直方图，并用预置滑窗和可调热度重现检测后处理",
  steps: ["公路帧灰度化","8×8 Cell 方向梯度","16×16 Block L2 归一化","多尺度滑窗命中叠加","热力图累加与去误检阈值"],
  rows: [[
    {
      id: "in", kind: "io", label: "读取公路帧", sublabel: "连续公路图像", stepIndex: 0,
      inputSpec: "公路序列的当前帧", outputSpec: "彩色像素与帧尺寸",
      explanation: "切换帧时一同读取当前路况图像和随帧变化的演示命中窗口。",
      formulaText: "Iₜ∈[0,255]ᴴˣᵂˣ³",
      code: {
        python: [
          "# 选取与窗口记录相同时间的公路帧",
          "frame_meta = video_frames[frame_index]",
          "bgr = cv2.imread(frame_meta[\"url\"])",
          "height, width = bgr.shape[:2]",
        ], pythonHighlight: [1,2],
      },
    },
    {
      id: "gray", kind: "op", label: "灰度化", sublabel: "BGR → 亮度", stepIndex: 0,
      inputSpec: "当前帧的彩色像素", outputSpec: "单通道公路图",
      explanation: "亮度通道保留车辆轮廓与道路线条，供局部梯度差分。",
      formulaText: "Y=0.299R+0.587G+0.114B",
      code: {
        python: [
          "# 将当前视频帧投影到单通道亮度",
          "gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)",
          "gray = gray.astype(np.float32)",
          "assert gray.shape == (height, width)",
        ], pythonHighlight: [1],
      },
    },
    {
      id: "grad", kind: "op", label: "方向梯度", sublabel: "中心差分", stepIndex: 1,
      inputSpec: "Cell 内像素及其四个正交邻居", outputSpec: "梯度幅值与无符号方向",
      explanation: "方向折叠为 180° 周期，同一条边的正反亮度变化投到相同方向桶。",
      formulaText: "M=√(Gx²+Gy²)，θ=atan2(Gy,Gx) mod 180°",
      code: {
        python: [
          "# 用中心差分估计灰度变化",
          "gx = gray[y, x+1] - gray[y, x-1]",
          "gy = gray[y+1, x] - gray[y-1, x]",
          "magnitude = np.hypot(gx, gy)",
          "angle = np.degrees(np.arctan2(gy, gx)) % 180",
        ], pythonHighlight: [1,2,4],
      },
    },
    {
      id: "cell", kind: "key", label: "Cell 方向投票", sublabel: "8×8 · 9 bins", stepIndex: 1,
      inputSpec: "一个 8×8 单元的梯度幅值与方向", outputSpec: "9 维方向直方图",
      explanation: "每个像素按方向分入一个 20° 桶，投票权等于梯度幅值。页面用玫瑰图展示分布。",
      formulaText: "Hⱼ=Σₚ Mₚ·𝟙[⌊θₚ/20⌋=j]",
      code: {
        python: [
          "# 将单元内的方向按幅值累加到九个桶",
          "hist = np.zeros(9)",
          "bin_id = np.minimum(8, (cell_angles / 20).astype(int))",
          "for j, magnitude in zip(bin_id.ravel(), cell_magnitudes.ravel()):",
          "    hist[j] += magnitude",
        ], pythonHighlight: [2,4],
        typescript: [
          "let ang = (Math.atan2(gy, gx) * 180) / Math.PI; // (-180, 180]",
          "if (ang < 0) ang += 180;                         // 无符号方向 → [0, 180)",
          "const bin = Math.min(8, Math.floor(ang / 20));",
          "bins[bin] += mag;",
        ], typescriptHighlight: [0,2,3], sourceRef: "src/core/algorithms/detection.ts",
      },
    },
    {
      id: "block", kind: "key", label: "Block L2 归一化", sublabel: "16×16 · 36 维", stepIndex: 2,
      inputSpec: "四个相邻 Cell 的 9 维直方图", outputSpec: "36 维归一化块描述子",
      explanation: "归一化能降低整体对比度缩放的影响。近平坦区域直接返回零向量，避免数值不稳定。",
      formulaText: "v′=v/‖v‖₂（‖v‖₂<ε 时输出 0）",
      code: {
        python: [
          "# 拼接四个方向直方图，再按 L2 范数归一化",
          "v = np.concatenate(cell_histograms)",
          "norm = np.linalg.norm(v)",
          "descriptor = np.zeros_like(v) if norm < 1e-4 else v / norm",
        ], pythonHighlight: [1,3],
        typescript: [
          "const flat = cellHistograms.flatMap((c) => c.bins);",
          "const norm = Math.sqrt(flat.reduce((s, x) => s + x * x, 0));",
          "if (norm < eps) return flat.map(() => 0);",
          "return flat.map((x) => x / norm);",
        ], typescriptHighlight: [0,1,3], sourceRef: "src/core/algorithms/detection.ts",
      },
    },
  ], [
    {
      id: "win", kind: "op", label: "多尺度滑窗", sublabel: "窗口 HOG", stepIndex: 3,
      inputSpec: "图像金字塔与窗口尺寸", outputSpec: "各窗口的 HOG 描述子",
      explanation: "完整算法在多个尺度沿网格滑动，取得每个窗口的 HOG 向量。页面直接读取预置命中框。",
      formulaText: "W=(s,x,y,w,h)",
      code: {
        python: [
          "# 按尺度扫描并构建每个窗口的描述子",
          "for scale, image in pyramid(gray):",
          "    for box, patch in sliding_windows(image, size=(64, 64)):",
          "        features = extract_window_hog(patch)",
          "        evaluate_svm(box, scale, features)",
        ], pythonHighlight: [2,3],
      },
    },
    {
      id: "svm", kind: "dec", label: "SVM 判车辆?", sublabel: "线性评分", stepIndex: 3,
      inputSpec: "窗口描述子和训练好的线性参数", outputSpec: "正负窗口及边距分数",
      explanation: "线性 SVM 通常按边距筛选窗口。这里展示算法原理，公路数据的命中框来自导出脚本中的预置窗口。",
      formulaText: "s=w·v+b；车辆 ⇔ s≥τ",
      code: {
        python: [
          "# 用训练后的线性权重评估窗口",
          "margin = svm_weights @ features + svm_bias",
          "positive = margin >= svm_threshold",
          "if positive:",
          "    hits.append(box_in_original_frame)",
        ], pythonHighlight: [1,2],
      },
    },
    {
      id: "hit", kind: "op", label: "收集命中窗", sublabel: "回到原图坐标", stepIndex: 3,
      inputSpec: "多尺度中通过筛选的窗口", outputSpec: "当前帧原图坐标系的命中框",
      explanation: "把通过窗口映射回同一帧的坐标系。浏览器的橙色虚线显示供投票使用的预置命中框。",
      formulaText: "(x,y)原图=(x,y)尺度/s",
      code: {
        python: [
          "# 将不同尺度上的正窗口统一到原图",
          "x1, y1, x2, y2 = box_at_scale",
          "original_box = np.asarray([x1, y1, x2, y2]) / scale",
          "hit_windows.append(np.rint(original_box).astype(int))",
        ], pythonHighlight: [1,3],
      },
    },
    {
      id: "heat", kind: "op", label: "累加热力图", sublabel: "覆盖一票", stepIndex: 4,
      inputSpec: "当前帧命中框集合", outputSpec: "逐像素窗口重叠次数",
      explanation: "每个命中窗口对覆盖的像素各投一票。多重覆盖的车体得到较高热度。",
      formulaText: "Heat(p)=Σᵢ𝟙[p∈Wᵢ]",
      code: {
        python: [
          "# 每个命中窗口覆盖的像素各加一票",
          "heat = np.zeros((height, width), dtype=np.uint16)",
          "for x1, y1, x2, y2 in hit_windows:",
          "    heat[y1:y2+1, x1:x2+1] += 1",
        ], pythonHighlight: [2,3],
        typescript: [
          "if (heat) {",
          "  for (let py = y1; py <= y2; py++) {",
          "    const off = py * w;",
          "    for (let px = x1; px <= x2; px++) {",
          "      heat[off + px]++;",
          "    }",
          "  }",
          "}",
        ], typescriptHighlight: [2,4], sourceRef: "src/modules/m4-detection/ClassicDetectLab.tsx",
      },
    },
    {
      id: "th", kind: "dec", label: "热度达阈值?", sublabel: "热度 ≥ T", stepIndex: 4,
      inputSpec: "热力图、阈值 T", outputSpec: "高热度掩码与低热度区域",
      explanation: "达到阈值的像素组成车辆候选区域。阈值过大时，一些命中较少的远处目标也会消失。",
      formulaText: "valid=𝟙[Heat≥T]",
      code: {
        python: [
          "# 将热度计数转换为候选像素掩码",
          "valid = heat >= heat_threshold",
          "weak = (heat > 0) & ~valid",
          "assert valid.shape == heat.shape",
        ], pythonHighlight: [1,2],
      },
    },
    {
      id: "out", kind: "out", label: "合并车辆框", sublabel: "高热度区外接框", stepIndex: 4,
      inputSpec: "阈值后的热区", outputSpec: "合并后的车辆矩形框",
      explanation: "标准后处理可取热力掩码的连通域外接框。浏览器对三个预设横向路区分别计算外接框来演示阈值效果。",
      formulaText: "B=box{x,y:Heat(x,y)≥T}",
      code: {
        python: [
          "# 标准方案为各个连通的高热度区域生成外接框",
          "mask = valid.astype(np.uint8)",
          "n, _, stats, _ = cv2.connectedComponentsWithStats(mask)",
          "boxes = [tuple(row[:4]) for row in stats[1:n] if row[4] >= min_area]",
        ], pythonHighlight: [2,3],
      },
    },
  ], [
    null,
    {
      id: "neg", kind: "bad", label: "丢弃负样本窗", sublabel: "SVM 低分", stepIndex: 3,
      inputSpec: "SVM 分数小于阈值的窗口", outputSpec: "排除的窗口记录",
      explanation: "背景窗口不进入后续投票。偶尔误判为正的窗口在热力阈值阶段还有一次过滤机会。",
      formulaText: "s<τₛᵥₘ ⇒ reject",
      code: {
        python: [
          "# 拒绝分类边距低于阈值的窗口",
          "if margin < svm_threshold:",
          "    label = \"background\"",
          "    rejected.append(box_in_original_frame)",
        ], pythonHighlight: [1,3],
      },
    },
    null,
    null,
    {
      id: "fp", kind: "bad", label: "过滤零星误检", sublabel: "热度 < T", stepIndex: 4,
      inputSpec: "低于热阈值的非零响应", outputSpec: "排除的孤立响应",
      explanation: "同一位置只有一两个命中窗时，热度通常很低。增加阈值会清除这些孤立响应。",
      formulaText: "filtered={p:0<Heat(p)<T}",
      code: {
        python: [
          "# 保留诊断掩码，清除不足阈值的响应",
          "isolated = (heat > 0) & (heat < heat_threshold)",
          "clean_heat = heat.copy()",
          "clean_heat[isolated] = 0",
        ], pythonHighlight: [1,3],
      },
    },
    null,
  ]],
  edges: [
    ["in", "gray"],
    ["gray", "grad"],
    ["grad", "cell"],
    ["cell", "block"],
    ["block", "win"],
    ["win", "svm"],
    ["svm", "hit", "是", "yes"],
    ["svm", "neg", "否", "no"],
    ["hit", "heat"],
    ["heat", "th"],
    ["th", "out", "是", "yes"],
    ["th", "fp", "否", "no"],
  ],
});

const YOLO2_SOURCE = 'src/core/algorithms/yolov2.ts';

export const YOLO2_FLOWCHART = defineFlowchart({
  id: 'yolov2-anchor', visualCards: 'compact', visuals: YOLO2_VISUALS,
  title: 'YOLOv2 单阶段检测与改进路径',
  subtitle: '以 416 输入和 VOC 20 类为例。聚类在训练前完成，推理时直接使用学到的先验框。',
  steps: ['Darknet-19 与 Passthrough', 'K-Means 先验框聚类', 'Sigmoid 有界定位', 'VOC2007 消融与演进'],
  rows: [[
    {
      id: 'scale', kind: 'io', label: '多尺度输入', sublabel: '320–608 · 步长 32', stepIndex: 0,
      inputSpec: '训练图像与归一化标注框', outputSpec: '边长为 32 倍数的图像批次',
      explanation: '去掉全连接层后，训练每隔 10 个批次就能更换分辨率。将 448 换成 416，输出变成奇数网格，图像中心正好落在中心格内。',
      formulaText: 'S = InputSize / 32',
      code: {
        python: [
          'sizes = range(320, 609, 32)', 'if batch_id % 10 == 0:',
          '    size = random.choice(sizes)', 'images = resize(batch, size)', 'S = size // 32',
        ], pythonHighlight: [2, 4],
        typescript: ['const gridS = inputSize / 32;'], typescriptHighlight: [0], sourceRef: YOLO2_SOURCE,
      },
    },
    {
      id: 'darknet', kind: 'op', label: 'Darknet-19', sublabel: 'BN · 1×1 / 3×3', stepIndex: 0,
      inputSpec: '416×416×3', outputSpec: '26×26×512 与 13×13×1024',
      explanation: '用 1×1 瓶颈压缩通道，再用 3×3 卷积提取特征。五次最大池化将总步幅放大到 32。检测时用卷积检测头替换第 19 层分类卷积。',
      formulaText: 'P = k² C_{in} C_{out}, MACs = H W P',
      code: {
        python: [
          'for i, block in enumerate(features):', '    x = block(x)  # 卷积、BN、激活',
          '    if i == 4: shallow = x', '    if i < 5: x = max_pool(x, 2)', 'deep = conv3x3(conv3x3(x))',
        ], pythonHighlight: [2, 3],
        typescript: ['const kernel = index % 2 ? 1 : 3;', 'params += kernel ** 2 * channels * out;', 'channels = out;'],
        typescriptHighlight: [1], sourceRef: YOLO2_SOURCE,
      },
    },
    {
      id: 'reorg', kind: 'key', label: 'Passthrough 重排', sublabel: '256 + 1024 通道', stepIndex: 0,
      inputSpec: '浅层经 1×1 降维至 26×26×64', outputSpec: '拼接后 13×13×1280',
      explanation: '每个 2×2 邻域按行拆成四组通道。重排保留全部元素，深层特征由此获得小目标的局部细节。',
      formulaText: '2H × 2W × C → H × W × 4C',
      code: {
        python: [
          'x = conv1x1(shallow, 64)', 'x = x.reshape(S, 2, S, 2, 64)',
          'x = x.transpose(0, 2, 1, 3, 4)', 'skip = x.reshape(S, S, 256)', 'fused = concat([skip, deep], axis=-1)',
        ], pythonHighlight: [2, 3, 4],
        typescript: ['const subChannelSlot = (srcY % 2) * 2 + (srcX % 2);'],
        typescriptHighlight: [0], sourceRef: YOLO2_SOURCE,
      },
    },
    {
      id: 'cluster', kind: 'key', label: 'K-Means 聚类', sublabel: '1 − IoU · 5 个 Anchor', stepIndex: 1,
      inputSpec: '训练集标注框的宽高', outputSpec: '按面积排序的 K 个先验框',
      explanation: '把框中心对齐，用交并比衡量形状匹配程度。欧氏距离受绝对尺寸影响，同样的宽高误差对小框的覆盖率影响更大。',
      formulaText: 'd(box, centroid) = 1 − IoU(box, centroid)',
      code: {
        python: [
          'centers = init_prior(boxes, K)', 'for _ in range(15):',
          '    d = 1 - aligned_iou(boxes, centers)', '    ids = d.argmin(axis=1)',
          '    centers = mean_wh(boxes, ids, centers)',
        ], pythonHighlight: [2, 3, 4],
        typescript: [
          'const distance = (a: Size, b: Size) => metric === \'iou\'',
          '  ? 1 - computeOriginAlignedIoU(a, b)', '  : Math.hypot(a.w - b.w, a.h - b.h);',
        ], typescriptHighlight: [1, 2], sourceRef: YOLO2_SOURCE,
      },
    },
  ], [
    {
      id: 'tensor', kind: 'data', label: '预测张量', sublabel: '13×13×125', stepIndex: 2,
      inputSpec: '融合特征与每格 5 个先验框', outputSpec: '845 组预测，每组 25 个数',
      explanation: '每个先验框独立预测四个位置参数、一个目标置信度和二十个类别分数。416 输入的候选数由 YOLOv1 的 98 增至 845。',
      formulaText: '13×13×125 = 13×13×5×(20+5)',
      code: {
        python: [
          'B, C = 5, 20', 'features = conv3x3(fused)', 'raw = conv1x1(features, B * (5 + C))',
          'pred = raw.reshape(S, S, B, 5 + C)',
        ], pythonHighlight: [2, 3],
        typescript: ['const outputChannels = numAnchors * (5 + numClasses);', 'const candidateCount = gridS * gridS * numAnchors;'],
        typescriptHighlight: [0, 1], sourceRef: YOLO2_SOURCE,
      },
    },
    {
      id: 'decode', kind: 'key', label: 'Sigmoid 有界定位', sublabel: '中心约束 · 指数缩放', stepIndex: 2,
      inputSpec: '责任格、先验框与网络偏移', outputSpec: '中心、宽高与置信度',
      explanation: '线性偏移会把中心推到远处，训练初期容易震荡。Sigmoid 把中心偏移压到 0 与 1 之间，框的边缘仍可跨格。',
      formulaText: 'b_x = σ(t_x) + c_x, b_w = p_w e^{t_w}',
      code: {
        python: [
          'bx = cx + sigmoid(tx)', 'by = cy + sigmoid(ty)', 'bw = pw * exp(tw)',
          'bh = ph * exp(th)', 'confidence = sigmoid(to)',
        ], pythonHighlight: [0, 1, 2],
        typescript: ['const sigmaTx = sigmoid(tx);', 'const sigmaTy = sigmoid(ty);',
          'const unboundedBx = cx + tx * pw;', 'const unboundedBy = cy + ty * ph;'],
        typescriptHighlight: [0, 2], sourceRef: YOLO2_SOURCE,
      },
    },
    {
      id: 'nms', kind: 'op', label: '阈值初筛 + NMS', sublabel: '按类别去重', stepIndex: 3,
      inputSpec: '候选框、目标置信度与类别概率', outputSpec: '保留的检测结果',
      explanation: '先过滤低分框，再按类别保留高分框，抑制与其重叠过大的候选框。下一节可逐步回放 NMS。',
      formulaText: 'score = σ(t_o) × P(class | object)',
      code: {
        python: [
          'for c in classes:', '    scores = confidence * prob[:, c]', '    valid = scores >= threshold',
          '    keep = nms(boxes[valid], scores[valid], iou_limit)', '    outputs[c] = boxes[valid][keep]',
        ], pythonHighlight: [2, 3],
      },
    },
    {
      id: 'voc', kind: 'out', label: 'VOC2007 消融', sublabel: '544 输入 · 78.6 mAP', stepIndex: 3,
      inputSpec: '逐项加入改进的九组实验', outputSpec: 'mAP 累计提高 15.2 个点',
      explanation: '九组结果来自课件。训练中改变输入大小能平衡速度与精度，但一次推理仍只用一张预测图。YOLOv3 使用三个尺度改善小目标检测。',
      formulaText: 'Δ mAP = 78.6 − 63.4 = 15.2',
      code: {
        python: [
          'scores = [63.4, 65.8, 69.5, 69.2, 69.6,', '          74.4, 75.4, 76.8, 78.6]',
          'gain = np.diff(scores)', 'total = scores[-1] - scores[0]',
        ], pythonHighlight: [2, 3],
      },
    },
  ]],
  edges: [['scale', 'darknet'], ['darknet', 'reorg'], ['reorg', 'cluster'], ['cluster', 'tensor'],
    ['tensor', 'decode'], ['decode', 'nms'], ['nms', 'voc']],
});

export const YOLO3_FLOWCHART = defineFlowchart({
  id: "yolov3",
  visualCards: 'compact',
  visuals: YOLO3_VISUALS,
  title: "YOLOv3 单阶段检测 · 端到端算法流程图与关键代码",
  subtitle: "三个预测尺度汇入候选框，浏览器对离线交通检测结果和演示冗余框实时筛选、去重",
  steps: ["图像输入与多尺度特征预处理","S×S 特征网格划分","多尺度候选框预测","置信度阈值初筛","前端实时贪心 NMS"],
  rows: [[
    {
      id: "in", kind: "io", label: "输入交通图像", sublabel: "任意宽高比", stepIndex: 0,
      inputSpec: "交通彩色照片", outputSpec: "原图像素与宽高",
      explanation: "离线模型读取交通照片。页面加载导出的同场景图像和候选框，候选坐标以导出图像为基准。",
      formulaText: "I∈[0,255]ᴴˣᵂˣ³",
      code: {
        python: [
          "# 读取交通样图的 RGB 像素与尺寸",
          "bgr = cv2.imread(\"traffic.jpg\", cv2.IMREAD_COLOR)",
          "rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)",
          "h, w = rgb.shape[:2]",
        ], pythonHighlight: [1,3],
      },
    },
    {
      id: "lb", kind: "op", label: "Letterbox", sublabel: "416 × 416", stepIndex: 0,
      inputSpec: "RGB 图像及其宽高", outputSpec: "按原比例填充的方形输入",
      explanation: "等比缩放后在短边留出填充区域。页面展示实际图像的缩放后宽高，模型前向已离线完成。",
      formulaText: "r=min(416/W,416/H)",
      code: {
        python: [
          "# 先等比缩放，再居中填充至 416 像素见方",
          "r = 416 / max(w, h)",
          "rw, rh = round(w*r), round(h*r)",
          "dx, dy = (416-rw)//2, (416-rh)//2",
          "boxed = np.full((416, 416, 3), 128, dtype=np.uint8)",
          "boxed[dy:dy+rh, dx:dx+rw] = cv2.resize(rgb, (rw, rh))",
        ], pythonHighlight: [1,4,5],
      },
    },
    {
      id: "bb", kind: "op", label: "Darknet-53", sublabel: "主干与多尺度融合", stepIndex: 1,
      inputSpec: "416×416 图像张量", outputSpec: "供三个预测头使用的特征",
      explanation: "Darknet-53 提取多层特征，深层上采样后拼接浅层特征，提供更密的预测尺度。",
      formulaText: "F细=Concat(Up₂(F深),F浅)",
      code: {
        python: [
          "# 用深层语义与浅层空间细节构建预测特征",
          "f8, f16, f32 = darknet53(image_tensor)",
          "p32 = neck32(f32)",
          "p16 = neck16(torch.cat((up2(p32), f16), dim=1))",
          "p8 = neck8(torch.cat((up2(p16), f8), dim=1))",
        ], pythonHighlight: [1,3],
      },
    },
    null,
    null,
  ], [
    {
      id: "s13", kind: "op", label: "13×13 预测头", sublabel: "步长 32", stepIndex: 1,
      inputSpec: "低分辨率预测特征 P32", outputSpec: "13×13×3 组预测向量",
      explanation: "粗尺度通常使用较大的先验框。较大的感受野有利于覆盖大目标。",
      formulaText: "S=416/32=13",
      code: {
        python: [
          "# 给粗网格配置大尺寸先验框",
          "raw13 = head_large(p32)",
          "large_anchors = anchors_by_stride[32]",
          "assert raw13.shape[-2:] == (13, 13)",
        ], pythonHighlight: [1,2],
      },
    },
    {
      id: "s26", kind: "op", label: "26×26 预测头", sublabel: "步长 16", stepIndex: 1,
      inputSpec: "融合后的中尺度特征 P16", outputSpec: "26×26×3 组预测向量",
      explanation: "该尺度让网格比粗尺度更密，并使用中等大小的先验框。",
      formulaText: "S=416/16=26",
      code: {
        python: [
          "# 在中尺度输出中心、尺寸和类别预测",
          "raw26 = head_medium(p16)",
          "medium_anchors = anchors_by_stride[16]",
          "assert raw26.shape[-2:] == (26, 26)",
        ], pythonHighlight: [1,2],
      },
    },
    {
      id: "s52", kind: "op", label: "52×52 预测头", sublabel: "步长 8", stepIndex: 1,
      inputSpec: "融合后的高分辨率特征 P8", outputSpec: "52×52×3 组预测向量",
      explanation: "细尺度的网格间距更小，给小目标更多可能负责的网格位置。",
      formulaText: "S=416/8=52",
      code: {
        python: [
          "# 在最密网格配置尺寸较小的先验框",
          "raw52 = head_small(p8)",
          "small_anchors = anchors_by_stride[8]",
          "assert raw52.shape[-2:] == (52, 52)",
        ], pythonHighlight: [1,2],
      },
    },
    {
      id: "dec", kind: "key", label: "Anchor 解码", sublabel: "中心与宽高偏移", stepIndex: 2,
      inputSpec: "格子索引、先验尺寸与网络偏移", outputSpec: "原图候选框及类别分数",
      explanation: "离线推理按中心偏移和先验尺寸解码。浏览器读取已解码框和人工扰动候选，下面的 TS 从装载后的框反查网格。",
      formulaText: "bₓ=(σ(tₓ)+cₓ)·s，b_w=p_w·e^(t_w)",
      code: {
        python: [
          "# 将某预测头的网格输出还原到图像坐标",
          "cx, cy = (grid_xy + expit(raw_xy)) * stride",
          "bw, bh = anchor_wh * np.exp(raw_wh)",
          "boxed_xyxy = np.array([cx-bw/2, cy-bh/2, cx+bw/2, cy+bh/2])",
          "image_xyxy = (boxed_xyxy - np.array([dx, dy, dx, dy])) / r",
          "scores = expit(objectness_logit) * expit(class_logits)",
        ], pythonHighlight: [1,2,5],
        typescript: [
          "const wOrig = asset?.imageWidth ?? imgData.width;",
          "const hOrig = asset?.imageHeight ?? imgData.height;",
          "const gx = Math.max(0, Math.min(gridS - 1, Math.floor((cx / wOrig) * gridS)));",
          "const gy = Math.max(0, Math.min(gridS - 1, Math.floor((cy / hOrig) * gridS)));",
          "const cellW = wOrig / gridS;",
          "const cellH = hOrig / gridS;",
        ], typescriptHighlight: [2,3,4], sourceRef: "src/modules/m4-detection/YoloLab.tsx",
      },
    },
    {
      id: "conf", kind: "dec", label: "置信度达标?", sublabel: "Score ≥ τ", stepIndex: 3,
      inputSpec: "带类别和导出分数的候选框", outputSpec: "通过门控的候选框",
      explanation: "比较每个候选框的分数和工作台阈值，再把通过的框送去排序。",
      formulaText: "valid ⇔ score≥τconf",
      code: {
        python: [
          "# 用同一阈值标记候选框的通过状态",
          "for candidate in candidates:",
          "    score = candidate[\"score\"]",
          "    candidate[\"passes\"] = score >= conf_threshold",
        ], pythonHighlight: [1,3],
        typescript: [
          "const candidates = detections",
          "  .filter((d) => d.score >= scoreThreshold)",
          "  .sort((a, b) => b.score - a.score);",
        ], typescriptHighlight: [1,2], sourceRef: "src/core/algorithms/detection.ts",
      },
    },
  ], [
    {
      id: "low", kind: "bad", label: "丢弃低分框", sublabel: "Score < τ", stepIndex: 3,
      inputSpec: "低于置信度门限的候选", outputSpec: "低分过滤记录",
      explanation: "低分框被提前去除，因此不会进入 IoU 去重，也不会影响已通过框的重叠判定。",
      formulaText: "reject ⇔ score<τconf",
      code: {
        python: [
          "# 记录被置信度阈值过滤的候选框",
          "low_score = [b for b in candidates if b[\"score\"] < conf_threshold]",
          "low_score_ids = [b[\"id\"] for b in low_score]",
          "num_filtered = len(low_score_ids)",
        ], pythonHighlight: [1,2],
      },
    },
    {
      id: "sort", kind: "op", label: "按得分降序", sublabel: "最高分先处理", stepIndex: 4,
      inputSpec: "通过门控的候选框", outputSpec: "按分数降序排列的候选",
      explanation: "贪心 NMS 先处理最高分框。重叠的同类框发生竞争时，已保留的高分框优先。",
      formulaText: "score(b₁)≥score(b₂)≥⋯",
      code: {
        python: [
          "# 按置信度从高到低排出贪心检查顺序",
          "pool = sorted(valid_candidates, key=lambda b: b[\"score\"], reverse=True)",
          "first = pool[0] if pool else None",
          "kept = []",
        ], pythonHighlight: [1,2],
      },
    },
    {
      id: "nms", kind: "dec", label: "同类且重叠?", sublabel: "IoU > τ", stepIndex: 4,
      inputSpec: "当前候选与已保留框", outputSpec: "重复框或新的保留框",
      explanation: "只有已保留的同类框能抑制当前候选。IoU 必须严格超过阈值。",
      formulaText: "抑制 ⇔ 类相同 且 IoU>τnms",
      code: {
        python: [
          "# 找到首个越过 IoU 门限的同类保留框",
          "killer = next(",
          "    (b for b in kept if b[\"class_id\"] == cand[\"class_id\"]",
          "     and iou(b[\"box\"], cand[\"box\"]) > iou_threshold),",
          "    None,",
          " )",
        ], pythonHighlight: [2,3,4],
        typescript: [
          "for (const k of kept) {",
          "  if (classAware && k.classId !== cand.classId) continue;",
          "  const iou = computeIoUXyxy(cand.box_xyxy, k.box_xyxy);",
          "  if (iou > iouThreshold) {",
          "    killer = k;",
          "    maxIou = iou;",
          "    break;",
          "  }",
        ], typescriptHighlight: [1,2,3], sourceRef: "src/core/algorithms/detection.ts",
      },
    },
    {
      id: "sup", kind: "bad", label: "抑制重复框", sublabel: "红色虚线框", stepIndex: 4,
      inputSpec: "与同类高分框高度重叠的候选", outputSpec: "抑制日志、优先框 ID 和 IoU",
      explanation: "保留抑制原因，方便检查哪一个高分框淘汰了当前候选。它不再参与后续比较。",
      formulaText: "suppressed += (cand,keeper,IoU)",
      code: {
        python: [
          "# 记录重复框及导致抑制的高分框",
          "if killer is not None:",
          "    overlap = iou(cand[\"box\"], killer[\"box\"])",
          "    suppressed.append((cand[\"id\"], killer[\"id\"], overlap))",
        ], pythonHighlight: [2,3],
      },
    },
    {
      id: "out", kind: "out", label: "输出保留框", sublabel: "绿色实线框", stepIndex: 4,
      inputSpec: "没有被更高分同类框抑制的候选", outputSpec: "最终类别、得分与边界框",
      explanation: "候选可以继续抑制后续同类低分框。处理结束后，所有保留框一起在交通图上绘制。",
      formulaText: "keep ⇔ 无同类保留框满足 IoU>τnms",
      code: {
        python: [
          "# 接受当前候选并加入之后的比较集合",
          "if killer is None:",
          "    kept.append(cand)",
          "for b in kept:",
          "    draw_box(image, b[\"box\"], color=\"green\")",
        ], pythonHighlight: [2,4],
      },
    },
  ]],
  edges: [
    ["in", "lb"],
    ["lb", "bb"],
    ["bb", "s13"],
    ["bb", "s26"],
    ["bb", "s52"],
    ["s13", "dec", undefined, "default", "above"],
    ["s26", "dec", undefined, "default", "below"],
    ["s52", "dec"],
    ["dec", "conf"],
    ["conf", "low", "否", "no"],
    ["conf", "sort", "是", "yes"],
    ["sort", "nms"],
    ["nms", "sup", "是", "yes"],
    ["nms", "out", "否", "no", "above"],
  ],
  groups: [{"id":"yolo-nms","label":"逐框贪心 NMS","row":2,"from":"sort","to":"out","stepIndex":4}],
});

const rcnnDraft = {
  id: "rcnn",
  visualCards: 'compact',
  visuals: RCNN_VISUALS,
  title: "Faster / Mask R-CNN · 端到端算法流程图与关键代码",
  subtitle: "由 FPN 和 RPN 产生候选，RoI Align 对齐后分出类别、坐标和可选掩码三个头",
  steps: ["Backbone + FPN 金字塔","多比例 Anchor 生成","RPN Proposal 前景筛选","RoI Align 精分类与回归","Mask R-CNN 实例掩码叠加"],
  rows: [[
    {
      id: "in", kind: "io", label: "输入检测图像", sublabel: "单个场景", stepIndex: 0,
      inputSpec: "Faster 或 Mask 场景的原图", outputSpec: "供离线网络使用的图像张量",
      explanation: "页面加载图像及同场景的离线检测产物。框、类别与可能的掩码统计都保留在场景数据中。",
      formulaText: "x∈ℝ^(1×3×H×W)",
      code: {
        python: [
          "# 将彩色图像整理成模型输入批次",
          "bgr = cv2.imread(image_path)",
          "rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)",
          "x = torch.from_numpy(rgb).permute(2, 0, 1).float()[None] / 255",
        ], pythonHighlight: [1,3],
      },
    },
    {
      id: "bb", kind: "op", label: "ResNet 主干", sublabel: "输出 C2–C5", stepIndex: 0,
      inputSpec: "预处理后的图像张量", outputSpec: "从高分辨率到低分辨率的特征层",
      explanation: "ResNet 逐级降低空间分辨率，提取从边缘纹理到物体语义的特征。",
      formulaText: "Cₗ=ResStageₗ(Cₗ₋₁)",
      code: {
        python: [
          "# 依次提取四层尺度特征",
          "f = stem(x)",
          "c2, c3 = layer1(f), None",
          "c3 = layer2(c2)",
          "c4 = layer3(c3)",
          "c5 = layer4(c4)",
        ], pythonHighlight: [2,3],
      },
    },
    {
      id: "fpn", kind: "op", label: "FPN 多尺度融合", sublabel: "输出 P2–P6", stepIndex: 0,
      inputSpec: "ResNet 的 C2–C5 层输出", outputSpec: "具语义与空间分辨率的金字塔特征",
      explanation: "深层信息从高层逐级上采样，与同尺寸的浅层特征横向相加，每层再进行卷积。",
      formulaText: "Pₗ=Conv₃×₃(Conv₁×₁(Cₗ)+Up₂(Mₗ₊₁))",
      code: {
        python: [
          "# 自顶向下把深层语义传给分辨率更高的浅层",
          "m5 = lateral5(c5)",
          "m4 = lateral4(c4) + resize_to(m5, c4)",
          "m3 = lateral3(c3) + resize_to(m4, c3)",
          "m2 = lateral2(c2) + resize_to(m3, c2)",
          "p2, p3, p4, p5 = smooth_layers(m2, m3, m4, m5)",
          "p6 = downsample(p5)",
        ], pythonHighlight: [2,3,4],
      },
    },
  ], [
    {
      id: "anc", kind: "op", label: "生成多比例锚框", sublabel: "3 尺度 × 3 比例", stepIndex: 1,
      inputSpec: "网格中心、基准尺寸和长宽比", outputSpec: "不同大小形状的先验锚框",
      explanation: "围绕候选中心展示三种长宽比和三种大小的组合。这些锚框提供后续回归的基准。",
      formulaText: "w=a·s√r，h=a·s/√r",
      code: {
        python: [
          "# 固定基准面积，按尺度和长宽比构造锚框",
          "for scale in (0.7, 1.0, 1.4):",
          "    for ratio in (0.5, 1.0, 2.0):",
          "        w = base * scale * np.sqrt(ratio)",
          "        h = base * scale / np.sqrt(ratio)",
          "        anchors.append((cx, cy, w, h))",
        ], pythonHighlight: [2,3],
      },
    },
    {
      id: "rpn", kind: "key", label: "RPN 前景与回归", sublabel: "粗调候选边框", stepIndex: 2,
      inputSpec: "金字塔特征与先验锚框", outputSpec: "前景概率与粗调位置",
      explanation: "RPN 预测前景分数和锚框的回归偏移。工作台从一个离线检出框反算偏移量来展示编码。",
      formulaText: "tₓ=(x−xₐ)/wₐ，t_w=ln(w/wₐ)",
      code: {
        python: [
          "# 以锚框为基准解码 RPN 输出的位置",
          "foreground = torch.sigmoid(objectness_logits)",
          "tx, ty, tw, th = deltas.unbind(dim=-1)",
          "x, y = xa + tx*wa, ya + ty*ha",
          "w, h = wa*tw.exp(), ha*th.exp()",
          "boxes = cxcywh_to_xyxy(x, y, w, h)",
        ], pythonHighlight: [1,3,4],
        typescript: [
          "const reg = {",
          "  tx: (cx - a.cx) / a.w,",
          "  ty: (cy - a.cy) / a.h,",
          "  tw: Math.log(gw / a.w),",
          "  th: Math.log(gh / a.h),",
          "};",
        ], typescriptHighlight: [1,2,3], sourceRef: "src/modules/m4-detection/RcnnLab.tsx",
      },
    },
    {
      id: "prop", kind: "op", label: "筛选候选区域", sublabel: "NMS 后取 Top-K", stepIndex: 2,
      inputSpec: "RPN 候选框及前景得分", outputSpec: "精简的 proposal 集合",
      explanation: "完整模型按前景分数排序并去重。页面用离线检出框扩边来示意候选区的位置和数量。",
      formulaText: "P=TopK(NMS(B,s))",
      code: {
        python: [
          "# 先按前景分数截取，再对候选框去重",
          "pre = scores.argsort(descending=True)[:pre_nms_top_k]",
          "keep = torchvision.ops.nms(boxes[pre], scores[pre], rpn_iou)",
          "keep = pre[keep[:post_nms_top_k]]",
          "proposals = boxes[keep]",
        ], pythonHighlight: [2,4],
      },
    },
  ], [
    {
      id: "roi", kind: "key", label: "RoI Align 对齐", sublabel: "浮点位置采样", stepIndex: 3,
      inputSpec: "FPN 特征与候选区域", outputSpec: "固定大小的区域特征",
      explanation: "每个小格从浮点坐标双线性采样后汇总。浏览器在选中框画出 3×3 浮点格心及其取整对照，展示量化误差。",
      formulaText: "Fbin=Pool(Bilinear(F,x,y))",
      code: {
        python: [
          "# 在所选 FPN 层上对齐区域，得到固定大小的特征",
          "scaled = [proposals_for_level]",
          "features7 = torchvision.ops.roi_align(",
          "    level_feature, scaled, output_size=(7, 7),",
          "    spatial_scale=1 / stride, sampling_ratio=2, aligned=True,",
          ")",
        ], pythonHighlight: [2,3],
        typescript: [
          "for (let r = 0; r < bins; r++) {",
          "  for (let c = 0; c < bins; c++) {",
          "    const ax = bx1 + (c + 0.5) * cw;",
          "    const ay = by1 + (r + 0.5) * ch;",
          "    samples.push({ ax, ay, px: Math.round(ax), py: Math.round(ay) });",
          "  }",
          "}",
        ], typescriptHighlight: [2,3,4], sourceRef: "src/modules/m4-detection/RcnnLab.tsx",
      },
    },
    {
      id: "cls", kind: "op", label: "类别分类头", sublabel: "识别实际类别", stepIndex: 3,
      inputSpec: "对齐后的区域特征", outputSpec: "类别概率和类别标签",
      explanation: "分类头区别不同对象和背景。页面直接使用数据中的类别和置信度。",
      formulaText: "p(c|RoI)=softmax(z)꜀",
      code: {
        python: [
          "# 由区域特征计算前景类别的概率",
          "z = class_head(features7)",
          "probs = torch.softmax(z, dim=-1)",
          "foreground = probs[:, 1:]",
          "score, class_id = foreground.max(dim=-1)",
          "class_id += 1",
        ], pythonHighlight: [2,4],
      },
    },
    {
      id: "box", kind: "op", label: "边框精修头", sublabel: "第二次坐标回归", stepIndex: 3,
      inputSpec: "对齐区域特征、候选框与预测类别", outputSpec: "最终精修框",
      explanation: "回归头再预测一次相对位移和尺寸变化以贴合目标。页面使用离线导出后的精修框作图。",
      formulaText: "B′=Decode(B,ΔB꜀)",
      code: {
        python: [
          "# 为该候选使用预测类别对应的坐标修正",
          "deltas = box_head(features7).reshape(len(proposals), -1, 4)",
          "chosen = deltas[torch.arange(len(proposals)), class_id]",
          "refined = decode_boxes(proposals, chosen)",
          "refined = clip_to_image(refined, width, height)",
        ], pythonHighlight: [2,3],
      },
    },
    {
      id: "mask", kind: "op", label: "实例掩码头", sublabel: "仅 Mask R-CNN", stepIndex: 4,
      inputSpec: "正样本区域特征、预测类别", outputSpec: "逐实例 28×28 掩码概率或导出的掩码统计",
      explanation: "FCN 掩码头为每类预测一张图并选出对应类别。当前页面使用离线掩码像素数量，并在框内绘制实例轮廓示意。",
      formulaText: "M=𝟙[sigmoid(Z꜀)≥0.5]",
      code: {
        python: [
          "# 对每个实例独立选择其类别的二值掩码",
          "logits = mask_head(mask_roi_features)",
          "chosen = logits[torch.arange(len(class_id)), class_id]",
          "binary28 = torch.sigmoid(chosen) >= 0.5",
          "instance_masks = paste_masks(binary28, refined, image_size)",
        ], pythonHighlight: [2,3],
      },
    },
    {
      id: "out", kind: "out", label: "输出检测实例", sublabel: "类别、框和可选掩码", stepIndex: 4,
      inputSpec: "类别得分、精修框与可选掩码", outputSpec: "置信度达标的场景对象",
      explanation: "归一化后的离线框使用左上和右下坐标。浏览器可以筛选置信度并高亮单个检测实例。",
      formulaText: "D={d:score(d)≥τ}",
      code: {
        python: [
          "# 读取离线结果并按置信度筛选",
          "results = [d for d in scene[\"detections\"] if d[\"score\"] >= threshold]",
          "for d in results:",
          "    draw_box(image, d[\"box_xyxy\"], label=d[\"className\"])",
        ], pythonHighlight: [1,3],
        typescript: [
          "const filteredDetections = useMemo(() => {",
          "  return (currentScene?.detections ?? []).filter((d) => d.score >= scoreThresh);",
          "}, [currentScene, scoreThresh]);",
        ], typescriptHighlight: [1], sourceRef: "src/modules/m4-detection/RcnnLab.tsx",
      },
    },
  ]],
  edges: [
    ["in", "bb"],
    ["bb", "fpn"],
    ["fpn", "anc"],
    ["anc", "rpn"],
    ["rpn", "prop"],
    ["prop", "roi"],
    ["roi", "cls"],
    ["roi", "box", undefined, "default", "below"],
    ["roi", "mask", "Mask 模式", "default", "above"],
    ["cls", "out", undefined, "default", "above"],
    ["box", "out", undefined, "default", "below"],
    ["mask", "out"],
  ],
  groups: [{"id":"first-stage","label":"第一阶段 · 区域建议","row":1,"from":"anc","to":"prop","stepIndex":2}],
} satisfies Parameters<typeof defineFlowchart>[0];

export const RCNN_FLOWCHART = defineFlowchart(rcnnDraft);

const [image, ...featureStages] = rcnnDraft.rows[0];
const [roi, classifier, regressor, , detectionOutput] = rcnnDraft.rows[2];

export const FASTER_RCNN_FLOWCHART = defineFlowchart({
  id: 'faster-rcnn',
  visualCards: 'compact',
  visuals: FASTER_RCNN_VISUALS,
  title: 'Faster R-CNN · 两阶段目标检测流程图与关键代码',
  subtitle: 'RPN 生成候选区域，RoI Align 对齐区域特征，再预测类别并精修检测框。',
  steps: rcnnDraft.steps.slice(0, 4),
  rows: [[
    {
      ...image,
      inputSpec: 'Faster R-CNN 示例场景的原图',
      explanation: '从同一示例场景加载图像、类别、置信度与检测框，按步骤展示两阶段检测。',
    },
    ...featureStages,
  ], rcnnDraft.rows[1], [
    roi,
    classifier,
    regressor,
    {
      ...detectionOutput,
      label: '输出精准检测框',
      sublabel: '类别、置信度与坐标',
      stepIndex: 3,
      inputSpec: '类别得分与精修检测框',
      outputSpec: '通过置信度阈值的类别与检测框',
    },
  ]],
  edges: rcnnDraft.edges.filter(([from, to]) => from !== 'mask' && to !== 'mask'),
  groups: rcnnDraft.groups,
});

const YOLO1_LAB_SOURCE = "src/modules/m4-detection/YoloV1Lab.tsx";

export const YOLO1_FLOWCHART = defineFlowchart({
  id: "yolov1",
  visualCards: 'compact',
  visuals: YOLO1_VISUALS,
  title: "YOLOv1 网格解码与后处理",
  subtitle: "沿着真实输出张量观察候选框生成、置信度过滤和类别感知 NMS，并对照真实标签。",
  steps: ["网格责任编码", "输出张量解剖", "候选框解码", "置信度过滤与 NMS", "标签与预测对比"],
  rows: [[
    {
      id: "in", kind: "io", label: "输入形状图像", sublabel: "448 × 448", stepIndex: 0,
      inputSpec: "shapes 数据集图像与标注框", outputSpec: "模型图像输入与网格责任索引",
      explanation: "把图像划分为 7×7 网格。训练时，目标中心所在的格子负责回归目标的位置和类别。",
      formulaText: "(gₓ,gᵧ)=(⌊7x⌋,⌊7y⌋)",
      code: {
        python: [
          "# 缩放图像并计算标注框归属的格子",
          "rgb = cv2.resize(image, (448, 448))",
          "gx, gy = np.clip(np.floor(7 * center_xy), 0, 6).astype(int)",
          "offset = 7 * center_xy - np.array([gx, gy])",
        ], pythonHighlight: [2, 3],
      },
    },
    {
      id: "net", kind: "op", label: "网络一次前向", sublabel: "单阶段检测", stepIndex: 0,
      inputSpec: "448×448 图像", outputSpec: "各网格的类别分数与边框预测",
      explanation: "经典 YOLOv1 用 24 层卷积和 2 层全连接联合预测类别和位置。实验读取课程 mini_dense 模型在 shapes 数据集上离线导出的预测。",
      formulaText: "P=fθ(I)",
      code: {
        python: [
          "# 离线运行模型，导出一次前向的结果",
          "model.eval()",
          "with torch.inference_mode():",
          "    raw = model(image_batch).reshape(-1, 7, 7, 15)",
        ], pythonHighlight: [2, 3],
      },
    },
    {
      id: "t", kind: "data", label: "读取预测张量", sublabel: "(1, 7, 7, 15)", stepIndex: 1,
      inputSpec: "对齐样本的离线模型裸输出", outputSpec: "7×7 网格，每格 15 个通道",
      explanation: "浏览器读取样本的 7×7×15 数组，单样本的批维已经去掉。裸输出未经 sigmoid，置信度可能超过 1，宽高也可能为负。",
      formulaText: "15=C+5B=5+5×2",
      code: {
        python: [
          "# 恢复单样本的三个网格维度",
          "S, B, C = 7, 2, 5",
          "raw = np.asarray(sample['prediction'])",
          "tensor = raw.reshape(S, S, C + 5 * B)",
        ], pythonHighlight: [2, 3],
      },
    },
    {
      id: "cell", kind: "op", label: "遍历网格", sublabel: "49 个责任格", stepIndex: 1,
      inputSpec: "导出的预测张量", outputSpec: "带 (gₓ,gᵧ) 索引的格子向量",
      explanation: "按导出格式先取横向索引，再取纵向索引。每个格子提供两个待解码的预测框。",
      formulaText: "7×7×2=98",
      code: {
        python: [
          "# 使用与导出张量相同的索引顺序",
          "for gx in range(S):",
          "    for gy in range(S):",
          "        cell = tensor[gx, gy]",
          "        visit_cell(gx, gy, cell)",
        ], pythonHighlight: [3],
        typescript: [
          "for (let gx = 0; gx < S; gx++) {",
          "  for (let gy = 0; gy < S; gy++) {",
          "    const cell = sample.prediction[gx][gy];",
        ], typescriptHighlight: [2], sourceRef: YOLO1_LAB_SOURCE,
      },
    },
    {
      id: "split", kind: "key", label: "拆分格子向量", sublabel: "5 类 + 2 框", stepIndex: 1,
      inputSpec: "单格 15 维预测向量", outputSpec: "预测类别与两个 (conf,x,y,w,h)",
      explanation: "前 5 维的最大值索引给出该格的预测类别。其余 10 维按两个框拆分，页面直接用各框的裸置信度排序和过滤。",
      formulaText: "c*=argmax(cell[:5])，off=5+5b",
      code: {
        python: [
          "# 每格共享类别，每个框使用自己的裸置信度",
          "class_id = int(np.argmax(cell[:C]))",
          "for b in range(B):",
          "    off = C + 5 * b",
          "    conf, x, y, w, h = cell[off:off + 5]",
        ], pythonHighlight: [1, 3, 4],
        typescript: [
          "for (let b = 0; b < B; b++) {",
          "  const off = C + 5 * b;",
          "  const conf = cell[off];",
        ], typescriptHighlight: [1, 2], sourceRef: YOLO1_LAB_SOURCE,
      },
    },
  ], [
    {
      id: "dec", kind: "key", label: "解码全图坐标", sublabel: "格内偏移 → 像素", stepIndex: 2,
      inputSpec: "网格索引、中心偏移与归一化宽高", outputSpec: "98 个带坐标和退化标志的候选框",
      explanation: "将格内偏移加到格子坐标上并除以 7，得到全图归一化中心。中心加减半个宽高后乘 448，得到框的像素坐标。",
      formulaText: "(cₓ,cᵧ)=((gₓ+x)/7,(gᵧ+y)/7)",
      code: {
        python: [
          "# 从相对网格偏移还原到图像像素坐标",
          "cx, cy = (gx + x) / S, (gy + y) / S",
          "dx, dy = abs(w) / 2, abs(h) / 2",
          "xyxy = np.array([cx-dx, cy-dy, cx+dx, cy+dy]) * 448",
        ], pythonHighlight: [1, 3],
        typescript: [
          "const cx = (gx + cell[off + 1]) / S;",
          "const cy = (gy + cell[off + 2]) / S;",
          "const w = cell[off + 3];",
          "const h = cell[off + 4];",
        ], typescriptHighlight: [0, 1], sourceRef: YOLO1_LAB_SOURCE,
      },
    },
    {
      id: "deg", kind: "dec", label: "退化框?", sublabel: "min(w,h)≤.01", stepIndex: 2,
      inputSpec: "候选框的原始宽高", outputSpec: "退化或者继续后处理",
      explanation: "使用原始宽高判断退化。实验也会剔除尺寸小于或等于图像边长 1% 的候选。",
      formulaText: "degenerate=(w≤0.01)∨(h≤0.01)",
      code: {
        python: [
          "# 用原始宽高识别退化框",
          "w, h = candidate.cxcywh[2:]",
          "degenerate = w <= 0.01 or h <= 0.01",
          "candidate.degenerate = degenerate",
        ], pythonHighlight: [2],
        typescript: [
          "const w = cell[off + 3];",
          "const h = cell[off + 4];",
          "const degenerate = w <= 0.01 || h <= 0.01;",
        ], typescriptHighlight: [2], sourceRef: YOLO1_LAB_SOURCE,
      },
    },
    {
      id: "conf", kind: "dec", label: "置信度达标?", sublabel: "conf ≥ 阈值", stepIndex: 3,
      inputSpec: "有效候选框和当前置信度阈值", outputSpec: "可参加 NMS 的候选框",
      explanation: "从有效候选中保留裸置信度大于等于阈值的框。滑杆改变阈值时会立即重算通过数。",
      formulaText: "Cτ={b:valid(b)∧conf(b)≥τ}",
      code: {
        python: [
          "# 排除退化框，再筛选裸置信度",
          "score = candidate.score",
          "valid = not candidate.degenerate",
          "passed = valid and score >= conf_threshold",
        ], pythonHighlight: [3],
        typescript: [
          "const candidates = detections",
          "  .filter((d) => d.score >= scoreThreshold)",
          "  .sort((a, b) => b.score - a.score);",
        ], typescriptHighlight: [1], sourceRef: "src/core/algorithms/detection.ts",
      },
    },
    {
      id: "nms", kind: "op", label: "同类贪心 NMS", sublabel: "分数降序去重", stepIndex: 3,
      inputSpec: "置信度达标的候选框、类别和 IoU 阈值", outputSpec: "保留框与被抑制的重复框",
      explanation: "从高分到低分遍历。当前框与一个已保留的同类框的 IoU 超过阈值时，抑制当前框。",
      formulaText: "同类 ∧ IoU(b,k)>τₙₘₛ ⇒ 抑制 b",
      code: {
        python: [
          "# 只在同类且高重叠时淘汰较低分候选",
          "kept = []",
          "for box in sorted(passed_boxes, key=lambda b: b.score, reverse=True):",
          "    if any(box.cls == k.cls and iou(box, k) > iou_threshold for k in kept):",
          "        continue",
          "    kept.append(box)",
        ], pythonHighlight: [2, 3, 5],
        typescript: [
          "for (const k of kept) {",
          "  if (classAware && k.classId !== cand.classId) continue;",
          "  const iou = computeIoUXyxy(cand.box_xyxy, k.box_xyxy);",
          "  if (iou > iouThreshold) {",
          "    killer = k;",
          "    maxIou = iou;",
          "    break;",
          "  }",
        ], typescriptHighlight: [1, 2, 3], sourceRef: "src/core/algorithms/detection.ts",
      },
    },
    {
      id: "out", kind: "out", label: "预测与标签对照", sublabel: "绿框预测 · 白框标签", stepIndex: 4,
      inputSpec: "NMS 保留框与样本真实标签", outputSpec: "原图上的预测和标签叠加结果",
      explanation: "页面用绿色实线绘制保留的预测框，用白色实线绘制真实框。单张图可以定性观察偏差，检测精度还需在独立测试集上用 mAP 评估。",
      formulaText: "B最终=NMS(B有效且达标)",
      code: {
        python: [
          "# 叠加真实框和保留的预测框",
          "for gt in ground_truth:",
          "    draw_box(canvas, gt, color='white')",
          "for prediction in kept:",
          "    draw_box(canvas, prediction, color='green')",
        ], pythonHighlight: [2, 4],
      },
    },
  ], [null,
    {
      id: "bad", kind: "bad", label: "记录退化框", sublabel: "只计数", stepIndex: 2,
      inputSpec: "标记为退化的候选", outputSpec: "退化计数",
      explanation: "这些候选仍会计入解码总数，后续的置信度过滤和 NMS 只处理有效候选。",
      formulaText: "N退化=N总−N有效",
      code: {
        python: [
          "# 为退化框计数，并保留有效候选",
          "bad_count = sum(box.degenerate for box in candidates)",
          "valid = [box for box in candidates if not box.degenerate]",
          "assert len(valid) + bad_count == len(candidates)",
        ], pythonHighlight: [1, 2],
      },
    },
    {
      id: "low", kind: "bad", label: "丢弃低分框", sublabel: "conf < 阈值", stepIndex: 3,
      inputSpec: "置信度低于当前阈值的有效候选", outputSpec: "低分过滤计数",
      explanation: "低分框在做 IoU 比较之前移出候选池，因此不会抑制任何框。",
      formulaText: "N低分=N有效−N达标",
      code: {
        python: [
          "# 单独统计被置信度门限滤掉的框",
          "scores = np.asarray([box.score for box in valid_boxes])",
          "low_score = scores < conf_threshold",
          "low_count = int(low_score.sum())",
        ], pythonHighlight: [2, 3],
      },
    },
    null,
    {
      id: "loss", kind: "op", label: "观察四项损失", sublabel: "离线前向统计", stepIndex: 4,
      inputSpec: "原始预测张量和真实网格标签", outputSpec: "坐标、有目标置信、无目标置信和分类四项损失",
      explanation: "四项损失从原始预测和标签计算。页面读取离线导出的损失均值，与 NMS 后的框一起用于观察误差。",
      formulaText: "L=5Lbox+Lobj+0.5Lnoobj+Lclass",
      code: {
        python: [
          "# 对原始预测计算四项平方误差",
          "xy_error = xy_pred[obj] - xy_target[obj]",
          "wh_error = sqrt_wh_pred[obj] - sqrt_wh_target[obj]",
          "box = (xy_error ** 2).sum() + (wh_error ** 2).sum()",
          "obj_conf = ((conf[obj] - 1) ** 2).sum()",
          "noobj_conf = (conf[noobj] ** 2).sum()",
          "cls = ((class_pred[obj] - class_target[obj]) ** 2).sum()",
          "total = 5 * box + obj_conf + 0.5 * noobj_conf + cls",
        ], pythonHighlight: [2, 3, 7],
      },
    },
  ]],
  edges: [
    ["in", "net"],
    ["net", "t"],
    ["t", "cell", undefined, "default", undefined, false],
    ["cell", "split"],
    ["split", "dec"],
    ["dec", "deg"],
    ["deg", "bad", "是", "no"],
    ["deg", "conf", "否", "yes"],
    ["conf", "low", "否", "no"],
    ["conf", "nms", "是", "yes"],
    ["nms", "out"],
    ["out", "loss", "观察", "default", undefined, true],
  ],
});
