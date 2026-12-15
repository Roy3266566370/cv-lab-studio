import { defineFlowchart } from '../../components/workbench/flowchartLayout';
import { alexnetVisuals, bovwVisuals, googlenetVisuals, lenetVisuals, resnetVisuals, vggVisuals } from './flowVisuals';

const BOVW_LAB = 'src/modules/m2-classification/BovwLab.tsx';
const LENET_ENGINE = 'src/core/algorithms/lenetInference.ts';
const CIFAR_LAB = 'src/modules/m2-classification/CifarBoardLab.tsx';

export const BOVW_FLOWCHART = defineFlowchart({
  id: 'bovw',
  visualCards: 'compact',
  visuals: bovwVisuals,
  title: 'BoVW 视觉词袋分类',
  subtitle: '用训练描述子建立词典，将单张图像编码为定长词频向量，再用线性 SVM 分类。',
  steps: ['局部特征采样', 'K-Means 视觉词典聚类', '特征量化落桶（词频直方图）', 'SVM 分类与多特征消融'],
  rows: [
    [
      {
        id: 'train', kind: 'io', label: '输入训练图像', sublabel: '7 类场景', stepIndex: 0,
        inputSpec: '训练图片及场景标签', outputSpec: '带标签的训练图像集合',
        explanation: '训练图仅用于拟合词典和分类器。测试图片沿单图编码分支进入，避免将测试分布泄露给训练过程。',
        formulaText: '训练集 = {(Iᵢ, yᵢ)}，yᵢ ∈ {1,…,7}',
        code: {
          python: [
            '# 逐张读取训练图片并保留类别标签',
            'samples = []',
            'for path, label in train_index:',
            '    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)',
            '    if image is not None: samples.append((image, label))',
          ],
          pythonHighlight: [3, 4],
        },
      },
      {
        id: 'feat', kind: 'op', label: '提取局部特征', sublabel: 'SIFT / KAZE', stepIndex: 0,
        inputSpec: '单通道训练图及选定的描述子算法', outputSpec: '每图一个 m×D 描述子数组',
        explanation: '每个关键点产生一个局部纹理向量。SIFT 向量有 128 维，默认 KAZE 有 64 维，两者各自学习词典。',
        formulaText: 'D = 128（SIFT）或 64（KAZE）',
        code: {
          python: [
            '# 用相同算法提取每张训练图的局部描述子',
            'detectors = {"sift": cv2.SIFT_create(), "kaze": cv2.KAZE_create()}',
            'extractor = detectors[feature_name]',
            'local_descriptors = [extractor.detectAndCompute(im, None)[1] for im, _ in samples]',
          ],
          pythonHighlight: [2, 3],
        },
      },
      {
        id: 'pool', kind: 'op', label: '汇总训练描述子', sublabel: '最多 20,000 个', stepIndex: 0,
        inputSpec: '各训练图的局部描述子矩阵', outputSpec: '某一特征类型的 N×D 训练池',
        explanation: '沿样本维堆叠不同图像的同类描述子。实验对每种词典最多保留 20,000 个描述子来控制聚类规模。',
        formulaText: 'N = min(Σᵢ mᵢ, 20000)',
        code: {
          python: [
            '# 堆叠有效描述子并对过大的池随机下采样',
            'pool = np.vstack([d for d in local_descriptors if d is not None and len(d)])',
            'if len(pool) > 20_000:',
            '    ids = np.random.default_rng(42).choice(len(pool), 20_000, replace=False)',
            '    pool = pool[ids]',
          ],
          pythonHighlight: [1, 3, 4],
        },
      },
      {
        id: 'km', kind: 'key', label: 'K-Means 聚类', sublabel: 'K 个视觉单词', stepIndex: 1,
        inputSpec: '训练描述子池和词典大小 K', outputSpec: 'K×D 聚类中心矩阵',
        explanation: '交替分配最近中心与重算簇均值，最终质心即视觉单词。浏览器用二维合成点演示这些迭代。',
        formulaText: 'min Σᵢ minₖ ‖dᵢ−μₖ‖₂²',
        code: {
          python: [
            '# 将各簇质心保存为视觉词典',
            'from sklearn.cluster import KMeans',
            'model = KMeans(n_clusters=K, n_init=10, random_state=42)',
            'model.fit(pool)',
            'words = model.cluster_centers_',
          ],
          pythonHighlight: [2, 3, 4],
          typescript: [
            'const kmeansHistory = useMemo(',
            '  () => runKMeans2DTrace(points, vocabK, 10, 42),',
            '  [points, vocabK],',
            ');',
          ],
          typescriptHighlight: [1], sourceRef: BOVW_LAB,
        },
      },
    ],
    [
      {
        id: 'img', kind: 'io', label: '输入单张图', sublabel: '待编码场景', stepIndex: 2,
        inputSpec: '一张待分类图片', outputSpec: '灰度场景图像',
        explanation: '单图输入走固定词典的编码流程。它可以来自训练分类器的样本，也可以来自测试集。',
        formulaText: 'I ∈ ℝ^(H×W×3) → gray ∈ ℝ^(H×W)',
        code: {
          python: [
            '# 读取待编码图片并复用训练图的灰度格式',
            'image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)',
            'if image is None: raise ValueError("图像无法读取")',
            'h, w = image.shape',
          ],
          pythonHighlight: [1, 2],
        },
      },
      {
        id: 'feat2', kind: 'op', label: '提取图像特征', sublabel: 'm 个局部向量', stepIndex: 2,
        inputSpec: '单图及构建词典时使用的特征算法', outputSpec: '该图描述子 D_img ∈ ℝ^(m×D)',
        explanation: '对单张图片运行与词典构建相同的描述子提取流程。没有关键点时，用长度为零的描述子集合继续编码。',
        formulaText: 'I → {d₁,…,dₘ}',
        code: {
          python: [
            '# 与词典使用相同的局部特征空间',
            '_, desc = extractor.detectAndCompute(image, None)',
            'dim = words.shape[1]',
            'if desc is None: desc = np.empty((0, dim), dtype=np.float32)',
          ],
          pythonHighlight: [1, 3],
        },
      },
      {
        id: 'assign', kind: 'op', label: '最近视觉词', sublabel: '硬分配落桶', stepIndex: 2,
        inputSpec: 'm 个局部描述子、已训练的 K 个中心', outputSpec: '每个局部描述子的词索引',
        explanation: '逐个比较描述子到所有中心的平方欧氏距离，只给距离最小的词桶投一票。',
        formulaText: 'cᵢ = argminₖ ‖dᵢ−μₖ‖₂²',
        code: {
          python: [
            '# 用同一词典给每个描述子选定唯一词桶',
            'diff = desc[:, None, :] - words[None, :, :]',
            'squared_dist = (diff ** 2).sum(axis=2)',
            'word_ids = squared_dist.argmin(axis=1)',
          ],
          pythonHighlight: [2, 3],
        },
      },
      {
        id: 'hist', kind: 'key', label: '词频直方图', sublabel: 'L1 归一化', stepIndex: 2,
        inputSpec: '词索引序列和词典大小 K', outputSpec: 'K 维归一化词频向量',
        explanation: '分类实验用词频除以总票数，消除特征总量差异。浏览器的落桶动画展示归一化前的逐桶计数。',
        formulaText: 'hₖ = Σᵢ [cᵢ=k]，ĥ = h / max(1, Σₖhₖ)',
        code: {
          python: [
            '# 将投票计数转为定长频率向量',
            'counts = np.bincount(word_ids, minlength=len(words))',
            'total = counts.sum()',
            'hist = counts.astype(np.float32) / max(1, total)',
          ],
          pythonHighlight: [1, 3],
          typescript: [
            'const p = points[i];',
            'const lbl = finalKm.labels[i];',
            'const counted = i < limit;',
            'if (counted) counts[lbl]++;',
          ],
          typescriptHighlight: [1, 3], sourceRef: BOVW_LAB,
        },
      },
    ],
    [
      {
        id: 'fuse', kind: 'op', label: '融合与标准化', sublabel: 'SIFT50 ∥ KAZE50', stepIndex: 3,
        inputSpec: '单个词频向量，或 SIFT 与 KAZE 两个向量', outputSpec: '标准化后的分类特征',
        explanation: '融合方案拼接两个 50 维向量，再使用训练集拟合的均值和标准差做逐维标准化。',
        formulaText: 'z = StandardScaler([ĥ_SIFT ∥ ĥ_KAZE])',
        code: {
          python: [
            '# 只用训练图拟合标准化参数',
            'from sklearn.preprocessing import StandardScaler',
            'train_vecs = np.concatenate([sift_train, kaze_train], axis=1)',
            'scaler = StandardScaler().fit(train_vecs)',
            'z = scaler.transform(np.concatenate([sift_hist, kaze_hist])[None, :])',
          ],
          pythonHighlight: [2, 3, 4],
        },
      },
      {
        id: 'svm', kind: 'op', label: '线性 SVM', sublabel: '一对多分类', stepIndex: 3,
        inputSpec: '标准化特征与已拟合的分类器', outputSpec: '各场景的线性分类分数',
        explanation: '用类别平衡权重训练线性一对多分类器。页面读取离线评测资产，对比五种特征方案。',
        formulaText: 'score_c = w_cᵀz + b_c',
        code: {
          python: [
            '# 学习每类场景与其他场景的分界面',
            'from sklearn.svm import LinearSVC',
            'svm = LinearSVC(C=1, class_weight="balanced")',
            'svm.fit(scaler.transform(train_vecs), y_train)',
            'scores = svm.decision_function(z)[0]',
          ],
          pythonHighlight: [2, 3, 4],
        },
      },
      {
        id: 'out', kind: 'out', label: '输出场景类别', sublabel: '最高得分', stepIndex: 3,
        inputSpec: '场景类别列表和各类分数', outputSpec: '预测类别及可用于评测的结果',
        explanation: '用最高分类分数对应的标签作为预测。汇总测试图预测可得到准确率和混淆矩阵。',
        formulaText: 'ŷ = classes[argmax_c score_c]',
        code: {
          python: [
            '# 映射最高分索引到场景类名',
            'best_index = int(np.argmax(scores))',
            'scene_label = svm.classes_[best_index]',
            'prediction = {"label": scene_label, "score": float(scores[best_index])}',
          ],
          pythonHighlight: [1, 2],
        },
      },
    ],
  ],
  edges: [
    ['train', 'feat'], ['feat', 'pool'], ['pool', 'km'], ['km', 'assign', '词典', undefined, undefined, true],
    ['img', 'feat2'], ['feat2', 'assign'], ['assign', 'hist'], ['hist', 'fuse'], ['fuse', 'svm'], ['svm', 'out'],
  ],
});

export const LENET_FLOWCHART = defineFlowchart({
  id: 'lenet',
  visualCards: 'compact',
  visuals: lenetVisuals,
  title: 'LeNet-5 手写数字识别',
  subtitle: '从笔迹规范化到激活图、全连接分数和十类概率。张量按通道×高×宽标注。',
  steps: ['28×28 手写画板输入', 'Conv1(6) & Pool1 特征图', 'Conv2(16) & Pool2 特征图', '全连接 Softmax & 加层消融'],
  rows: [
    [
      {
        id: 'draw', kind: 'io', label: '输入手写笔迹', sublabel: '画板 / MNIST', stepIndex: 0,
        inputSpec: '鼠标笔迹、MNIST 样图或上传数字图', outputSpec: '背景暗、笔迹亮的像素网格',
        explanation: '画板将笔迹表示为灰度强度。浏览器把绘图缩采样为 56×56 再做规范化，载入的 MNIST 预设已经是 28×28。',
        formulaText: '笔迹 → 灰度网格',
        code: {
          python: [
            '# 将一笔的相邻采样点连到灰度网格',
            'ink = np.zeros((56, 56), dtype=np.uint8)',
            'for pts in strokes:',
            '    for start, end in zip(pts, pts[1:]):',
            '        cv2.line(ink, start, end, 255, thickness=4, lineType=cv2.LINE_AA)',
          ],
          pythonHighlight: [3, 4],
        },
      },
      {
        id: 'prep', kind: 'op', label: '规范化与居中', sublabel: '1×28×28', stepIndex: 0,
        inputSpec: '任意位置和大小的笔迹灰度网格', outputSpec: '28×28 且强度在 [0,1] 的网格',
        explanation: '裁剪有墨迹的外接框，把长边缩到 20，放入 28×28 画布后向中心微调质心。空白输入得到零张量。',
        formulaText: 'max(h′,w′)=20，质心 → (13.5,13.5)',
        code: {
          python: [
            '# 按外接框缩放，并将笔迹质心移向中心',
            'ink = raw.astype(np.float32) / (255 if raw.max() > 1.5 else 1)',
            'ink = np.clip(ink, 0, 1)',
            'canvas = np.zeros((28, 28), dtype=np.float32)',
            'if np.any(ink > 0.08):',
            '    x, y, w, h = cv2.boundingRect((ink > 0.08).astype(np.uint8))',
            '    shape = tuple(max(1, round(20 * d / max(h, w))) for d in (w, h))',
            '    patch = cv2.resize(ink[y:y+h, x:x+w], shape, interpolation=cv2.INTER_LINEAR)',
            '    canvas = center_of_mass_align(patch, canvas, max_shift=4)',
          ],
          pythonHighlight: [5, 7, 8],
          typescript: [
            'const boxH = maxR - minR + 1;',
            'const boxW = maxC - minC + 1;',
            'const fitScale = 20 / Math.max(boxH, boxW);',
            'const newH = Math.max(1, Math.round(boxH * fitScale));',
            'const newW = Math.max(1, Math.round(boxW * fitScale));',
          ],
          typescriptHighlight: [2, 3, 4], sourceRef: LENET_ENGINE,
        },
      },
      {
        id: 'c1', kind: 'key', label: 'Conv1 卷积', sublabel: '6×28×28', stepIndex: 1,
        inputSpec: '1×28×28 输入及 6 个 5×5 权重核', outputSpec: '6×28×28 的 tanh 激活',
        explanation: '每个卷积核扫描一张输入图。四周各补两格零，空间尺寸保持 28×28。',
        formulaText: 'C₁ = tanh(conv₂-pad(X, W₁) + b₁)',
        code: {
          python: [
            '# Keras 核转为 Torch 的输出通道优先布局',
            'x = torch.as_tensor(canvas)[None, None, :, :]',
            'w1 = torch.as_tensor(layers["conv1"]["kernel"]).permute(3, 2, 0, 1)',
            'b1 = torch.as_tensor(layers["conv1"]["bias"])',
            'c1 = torch.tanh(F.conv2d(x, w1, b1, padding=2))',
          ],
          pythonHighlight: [2, 4],
          typescript: [
            '  for (let kx = 0; kx < 5; kx++) {',
            '    const sx = x + kx - 2;',
            '    if (sx < 0 || sx >= 28) continue;',
            '    sum += input28x28[sy][sx] * k1[ky][kx][0][oc];',
            '  }',
            '}',
            'conv1[oc][y][x] = Math.tanh(sum);',
          ],
          typescriptHighlight: [2, 3, 6], sourceRef: LENET_ENGINE,
        },
      },
      {
        id: 'p1', kind: 'op', label: 'Pool1 池化', sublabel: '6×14×14', stepIndex: 1,
        inputSpec: '6 张 28×28 卷积激活图', outputSpec: '6 张 14×14 的局部均值图',
        explanation: '在每个通道上以两格为步长取 2×2 区域的均值，宽高减半且通道数保持 6。',
        formulaText: 'P₁[c,y,x] = ¼Σᵤ,ᵥ∈{0,1} C₁[c,2y+u,2x+v]',
        code: {
          python: [
            '# 对每个通道做不重叠的 2×2 平均池化',
            'window = (2, 2)',
            'p1 = F.avg_pool2d(c1, kernel_size=window, stride=window)',
            'assert p1.shape[1:] == (6, 14, 14)',
          ],
          pythonHighlight: [2, 3],
        },
      },
    ],
    [
      {
        id: 'c2', kind: 'key', label: 'Conv2 卷积', sublabel: '16×10×10', stepIndex: 2,
        inputSpec: '6×14×14 特征及 16 个 6×5×5 权重核', outputSpec: '16×10×10 的 tanh 激活',
        explanation: '每个输出通道对六个输入通道累加，再取 tanh。卷积只在核完整覆盖的位置计算。',
        formulaText: 'C₂ = tanh(Σᵢ W₂⁽ⁱ⁾ ∗ P₁⁽ⁱ⁾ + b₂)，14−5+1=10',
        code: {
          python: [
            '# 不补边地组合六通道的局部笔画响应',
            'w2 = torch.as_tensor(layers["conv2"]["kernel"]).permute(3, 2, 0, 1)',
            'b2 = torch.as_tensor(layers["conv2"]["bias"])',
            'c2 = torch.tanh(F.conv2d(p1, w2, b2, padding=0))',
            'assert c2.shape[1:] == (16, 10, 10)',
          ],
          pythonHighlight: [1, 3, 4],
          typescript: [
            '    const wRow = k2[ky][kx];',
            '    for (let ic = 0; ic < 6; ic++) {',
            '      sum += pool1[ic][y + ky][x + kx] * wRow[ic][oc];',
            '    }',
            '  }',
            '}',
            'conv2[oc][y][x] = Math.tanh(sum);',
          ],
          typescriptHighlight: [2, 6], sourceRef: LENET_ENGINE,
        },
      },
      {
        id: 'p2', kind: 'op', label: 'Pool2 池化', sublabel: '16×5×5', stepIndex: 2,
        inputSpec: '16×10×10 卷积激活', outputSpec: '16×5×5 局部均值',
        explanation: '第二次平均池化把 10×10 空间网格降到 5×5，保留每张特征图的二阶局部响应。',
        formulaText: '16×10×10 → AvgPool₂×₂ → 16×5×5',
        code: {
          python: [
            '# 将局部部件响应压缩为 5×5 网格',
            'stride = 2',
            'p2 = F.avg_pool2d(c2, kernel_size=2, stride=stride)',
            'assert p2.shape[1:] == (16, 5, 5)',
          ],
          pythonHighlight: [2, 3],
        },
      },
      {
        id: 'w', kind: 'data', label: '离线训练权重', sublabel: 'lenet5-weights.json', stepIndex: 1,
        inputSpec: 'MNIST 模型导出的 JSON 文件', outputSpec: '各卷积层和全连接层的核及偏置',
        explanation: '浏览器从本地资产读取训练好的参数，用同一组权重对每份新输入执行完整前向传播。',
        formulaText: 'JSON → {(Wₗ,bₗ)}',
        code: {
          python: [
            '# 读取卷积和全连接层的核与偏置',
            'with open("models/lenet5-weights.json", encoding="utf-8") as fp:',
            '    layers = json.load(fp)["layers"]',
            'assert {"conv1", "conv2", "fc1", "fc2", "fc3"} <= layers.keys()',
          ],
          pythonHighlight: [2, 3],
        },
      },
      {
        id: 'flat', kind: 'op', label: '展平池化张量', sublabel: '400D · HWC 顺序', stepIndex: 3,
        inputSpec: '16×5×5 池化张量', outputSpec: '按行、列、通道排列的 400 维向量',
        explanation: '展平次序必须匹配全连接权重的训练格式。按 Keras 的通道末置顺序在每个空间点连续写入 16 个通道。',
        formulaText: 'flat[(5y+x)·16+c] = P₂[c,y,x]',
        code: {
          python: [
            '# 从 NCHW 转为 NHWC 再展平',
            'p2_nhwc = p2.permute(0, 2, 3, 1)',
            'flat = p2_nhwc.reshape(p2.shape[0], -1)',
            'assert flat.shape[1] == 400',
          ],
          pythonHighlight: [1, 2],
          typescript: [
            'let ptr = 0;',
            'for (let y = 0; y < 5; y++) {',
            '  for (let x = 0; x < 5; x++) {',
            '    for (let c = 0; c < 16; c++) {',
            '      flat400[ptr++] = pool2[c][y][x];',
            '    }',
            '  }',
            '}',
          ],
          typescriptHighlight: [3, 4], sourceRef: LENET_ENGINE,
        },
      },
    ],
    [
      {
        id: 'fc', kind: 'op', label: '两层全连接', sublabel: '400 → 120 → 84', stepIndex: 3,
        inputSpec: '400 维特征及 FC1、FC2 权重', outputSpec: '84 维 tanh 激活',
        explanation: '先从 400 维提取 120 个全局响应，再组合为 84 个激活，两层均逐点使用 tanh。',
        formulaText: 'h₂ = tanh(tanh(flat·W₁+b₁)·W₂+b₂)',
        code: {
          python: [
            '# 按导出的输入×输出权重布局做矩阵乘法',
            'def dense(v, layer):',
            '    w = torch.as_tensor(layer["kernel"], dtype=v.dtype)',
            '    b = torch.as_tensor(layer["bias"], dtype=v.dtype)',
            '    return v @ w + b',
            'fc1 = torch.tanh(dense(flat, layers["fc1"]))',
            'fc2 = torch.tanh(dense(fc1, layers["fc2"]))',
          ],
          pythonHighlight: [4, 5, 6],
        },
      },
      {
        id: 'fc3', kind: 'op', label: 'FC3 分类打分', sublabel: '84 → 10', stepIndex: 3,
        inputSpec: '84 维隐藏激活及最后一层权重', outputSpec: '数字 0–9 的 10 个 logits',
        explanation: '对每个数字计算一个仿射分数，最后一层的线性输出交给 Softmax 转成概率。',
        formulaText: 'z_j = Σᵢ h₂ᵢ·Wᵢⱼ + bⱼ',
        code: {
          python: [
            '# 计算未归一化的十类分数',
            'last = layers["fc3"]',
            'logits = dense(fc2, last)',
            'assert logits.shape[-1] == 10',
          ],
          pythonHighlight: [2, 3],
        },
      },
      {
        id: 'sm', kind: 'key', label: 'Softmax 概率', sublabel: '10 类 · 和为 1', stepIndex: 3,
        inputSpec: '10 个实数 logits', outputSpec: '10 个和为 1 的概率',
        explanation: '先整体减去最大 logit，再指数化和归一化。相同的平移不改变概率，同时避免指数溢出。',
        formulaText: 'p_j = e^(z_j−max z) / Σᵢ e^(z_i−max z)',
        code: {
          python: [
            '# 先减最大值再指数化以提高数值稳定性',
            'shifted = logits - logits.amax(dim=-1, keepdim=True)',
            'weights = torch.exp(shifted)',
            'probs = weights / weights.sum(dim=-1, keepdim=True)',
          ],
          pythonHighlight: [1, 2, 3],
          typescript: [
            'const exps = logits.map((v) => Math.exp(v - maxLogit));',
            'const sumExp = exps.reduce((a, b) => a + b, 0);',
            'const probs = exps.map((v) => v / Math.max(1e-12, sumExp));',
          ],
          typescriptHighlight: [0, 2], sourceRef: LENET_ENGINE,
        },
      },
      {
        id: 'out', kind: 'out', label: '输出预测数字', sublabel: 'Argmax', stepIndex: 3,
        inputSpec: '每个数字的预测概率', outputSpec: 'Top-1 数字及其置信度',
        explanation: '取概率最高的数字和对应概率。画布保留十类分布，展示模型在相似数字之间的犹豫程度。',
        formulaText: 'ŷ = argmax_j p_j，confidence = p_ŷ',
        code: {
          python: [
            '# 同时读取最高概率及其类别索引',
            'confidence, digit = probs[0].max(dim=0)',
            'predicted = int(digit.item())',
            'result = (predicted, float(confidence.item()))',
          ],
          pythonHighlight: [1, 3],
        },
      },
    ],
  ],
  edges: [
    ['draw', 'prep'], ['prep', 'c1'], ['c1', 'p1'], ['p1', 'c2'], ['c2', 'p2'],
    ['p2', 'flat'], ['flat', 'fc'], ['fc', 'fc3'], ['fc3', 'sm'], ['sm', 'out'],
    ['w', 'c1'], ['w', 'c2'], ['w', 'fc', undefined, undefined, 'below'],
  ],
});

export const RESNET_FLOWCHART = defineFlowchart({
  id: 'resnet',
  visualCards: 'compact',
  visuals: resnetVisuals,
  title: 'ResNet-18 残差分类与 CIFAR-100',
  subtitle: '从剖析残差捷径到四阶段分类推理，并联动真实的训练记录。',
  steps: ['ResNet-18 残差恒等映射', '学习率衰减与最佳点', '真实测试样本 Top-5 剖析'],
  rows: [
    [
      {
        id: 'in', kind: 'io', label: '输入彩色图', sublabel: '3×32×32', stepIndex: 0,
        inputSpec: 'CIFAR-100 的 32×32 彩色样本', outputSpec: '通道优先的浮点输入张量',
        explanation: '把 RGB 图像组织为通道优先张量，方便卷积对各输入通道分别施加权重。',
        formulaText: '32×32×3 → 3×32×32',
        code: {
          python: [
            '# 将 RGB 样本换轴后添加批次维',
            'rgb = np.asarray(pil_image.convert("RGB"), dtype=np.float32)',
            'x = torch.from_numpy(rgb / 255).permute(2, 0, 1)[None]',
            'assert x.shape[-3:] == (3, 32, 32)',
          ],
          pythonHighlight: [2, 3],
        },
      },
      {
        id: 'stem', kind: 'op', label: '3×3 Stem', sublabel: '64×32×32', stepIndex: 0,
        inputSpec: '3×32×32 输入张量', outputSpec: '64×32×32 的低层特征图',
        explanation: 'CIFAR 版使用步幅为 1 的 3×3 卷积，并省去首层最大池化，在第一阶段保留 32×32 网格。',
        formulaText: 'Stem = ReLU(BN(Conv₃×₃(x)))',
        code: {
          python: [
            '# 小分辨率图像的首层保留空间尺寸',
            'stem_conv = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)',
            'stem_bn = nn.BatchNorm2d(64)',
            'features = F.relu(stem_bn(stem_conv(x)))',
          ],
          pythonHighlight: [1, 3],
        },
      },
    ],
    [
      {
        id: 'x', kind: 'op', label: '残差块输入', sublabel: '主路 / 恒等捷径', stepIndex: 0,
        inputSpec: '当前残差块特征 x', outputSpec: '主路输入和捷径张量',
        explanation: '将同一个输入分别送入两层卷积主路和捷径。保持形状时直接传递 x，阶段切换时用投影匹配形状。',
        formulaText: 'x → (F 的输入, S(x))，同形时 S(x)=x',
        code: {
          python: [
            '# 相加前保留一条与主路形状一致的捷径',
            'def shortcuts(x, projection=None):',
            '    skip = x if projection is None else projection(x)',
            '    return x, skip',
            'main, skip = shortcuts(features, projection)',
          ],
          pythonHighlight: [2, 4],
        },
      },
      {
        id: 'f1', kind: 'op', label: '卷积与激活', sublabel: '3×3 + BN + ReLU', stepIndex: 0,
        inputSpec: '残差块主路输入', outputSpec: '归一化并激活的中间特征',
        explanation: '主路第一层使用 3×3 卷积、批归一化和 ReLU。在下采样块中，这一层的步幅为 2。',
        formulaText: 'u = ReLU(BN₁(Conv₁(x)))',
        code: {
          python: [
            '# 第一层卷积后接归一化与非线性',
            'u = block.conv1(main)',
            'u = block.bn1(u)',
            'u = F.relu(u)',
          ],
          pythonHighlight: [1, 3],
        },
      },
      {
        id: 'f2', kind: 'op', label: '卷积与归一化', sublabel: '3×3 + BN', stepIndex: 0,
        inputSpec: '残差主路中间特征 u', outputSpec: '与捷径同形的变换 F(x)',
        explanation: '主路第二次卷积与归一化后直接交给相加节点，等两条路径合并后再激活。',
        formulaText: 'F(x) = BN₂(Conv₂(u))',
        code: {
          python: [
            '# 第二层保留有符号的残差响应直至相加',
            'delta = block.conv2(u)',
            'delta = block.bn2(delta)',
            'assert delta.shape == skip.shape',
          ],
          pythonHighlight: [2, 3],
        },
      },
      {
        id: 'add', kind: 'key', label: '残差相加', sublabel: 'F(x) + x', stepIndex: 0,
        inputSpec: '同形的主路变换 F(x) 和捷径 S(x)', outputSpec: '逐元素相加后的特征',
        explanation: '主路学习在输入基础上应改多少。恒等捷径在反向传播中提供一条直接的梯度路径。',
        formulaText: 'y = F(x)+x，∂y/∂x = ∂F/∂x + I',
        code: {
          python: [
            '# 按位置叠加两路激活',
            'assert delta.shape == skip.shape',
            'combined = delta + skip',
            'shortcut_is_identity = projection is None',
          ],
          pythonHighlight: [1, 2],
          typescript: [
            "expression: plainVsResidual",
            "  ? '∂L/∂x = ∂L/∂y · ∏ᵢ ∂fᵢ/∂x  (逐层连乘 → 梯度衰减)'",
            "  : '∂L/∂x = ∂L/∂y · (1 + ∂F/∂x)  (跳跃直通 → 梯度稳定)',",
            "result: plainVsResidual ? '加深后训练误差反升（退化）' : 'y = F(x) + x，18 层仍可平滑优化',",
          ],
          typescriptHighlight: [2, 3], sourceRef: CIFAR_LAB,
        },
      },
      {
        id: 'relu', kind: 'op', label: '相加后激活', sublabel: 'ReLU', stepIndex: 0,
        inputSpec: '残差相加的特征张量', outputSpec: '供下一块使用的非负张量',
        explanation: '对相加结果逐元素施加 ReLU，保持张量形状并抑制负响应。',
        formulaText: 'out = max(0,F(x)+S(x))',
        code: {
          python: [
            '# 主路与捷径合并后再执行 ReLU',
            'combined = delta + skip',
            'activated = torch.relu(combined)',
            'assert activated.shape == combined.shape',
          ],
          pythonHighlight: [1, 2],
        },
      },
    ],
    [
      {
        id: 'stack', kind: 'op', label: '堆叠四阶段', sublabel: '每阶段 2 个块', stepIndex: 1,
        inputSpec: 'Stem 的 64×32×32 特征', outputSpec: '最后一阶段的 512×4×4 特征',
        explanation: '四个阶段均含两个残差块。第 2–4 阶段首块将空间边长减半，并用 1×1 捷径投影调整通道。',
        formulaText: '64×32² → 128×16² → 256×8² → 512×4²',
        code: {
          python: [
            '# 从 Stem 特征开始运行完整的四阶段',
            'z = features',
            'for stage in (model.layer1, model.layer2, model.layer3, model.layer4):',
            '    z = stage(z)',
            'assert z.shape[1:] == (512, 4, 4)',
          ],
          pythonHighlight: [2, 3, 4],
        },
      },
      {
        id: 'gap', kind: 'op', label: '全局平均池化', sublabel: '512D', stepIndex: 1,
        inputSpec: '512 个 4×4 特征通道', outputSpec: '512 维图像级特征',
        explanation: '对每个通道的空间位置取平均。输出的每一维概括对应特征在全图的整体响应。',
        formulaText: 'g_c = (1/16)Σᵧ Σₓ z[c,y,x]',
        code: {
          python: [
            '# 将空间网格压缩为每通道一个平均值',
            'spatial_axes = (-2, -1)',
            'pooled = z.mean(dim=spatial_axes)',
            'assert pooled.shape[-1] == 512',
          ],
          pythonHighlight: [2, 3],
        },
      },
      {
        id: 'sm', kind: 'key', label: '分类与 Softmax', sublabel: 'FC(100) → 概率', stepIndex: 2,
        inputSpec: '512 维特征和 100 类线性权重', outputSpec: 'CIFAR-100 的归一化概率向量',
        explanation: '离线模型用全连接层得到 100 个类别分数并转换为概率。浏览器看板读取实测结果而无需重新运行网络。',
        formulaText: 'p = softmax(Wg+b)，p ∈ ℝ¹⁰⁰',
        code: {
          python: [
            '# 将线性分数转换为各类别概率',
            'logits = model.fc(pooled)',
            'probs = torch.softmax(logits, dim=1)',
            'assert probs.shape[-1] == 100',
          ],
          pythonHighlight: [1, 2],
          typescript: [
            "  label: `测试样本 #${selectedSample.testIndex} 的 Top-1 判定`,",
            "  expression: `argmax_c Softmax(z₁..z₁₀₀) = ${selectedSample.predictedClass}`,",
            "  result: `置信度 ${(selectedSample.confidence * 100).toFixed(1)}% · 真实标签 ${",
            "    selectedSample.trueClass",
            "  }`,",
          ],
          typescriptHighlight: [1, 2], sourceRef: CIFAR_LAB,
        },
      },
      {
        id: 'out', kind: 'out', label: 'Top-5 预测', sublabel: '候选与真实标签', stepIndex: 2,
        inputSpec: '100 类概率和样本真实标签', outputSpec: '5 个最高概率类别和命中状态',
        explanation: '按概率排序取前五。Top-1 检查首位，Top-5 检查真实标签是否进入列表。',
        formulaText: 'Correct@5 ⇔ y_true ∈ topk(p,5)',
        code: {
          python: [
            '# 对比首位预测与前五类别覆盖情况',
            'top_prob, top_ids = probs.topk(5, dim=-1)',
            'top1_hit = top_ids[:, 0] == true_labels',
            'top5_hit = (top_ids == true_labels[:, None]).any(dim=-1)',
          ],
          pythonHighlight: [1, 2, 3],
        },
      },
      {
        id: 'train', kind: 'data', label: '训练曲线记录', sublabel: 'MultiStepLR', stepIndex: 1,
        inputSpec: '训练批次、交叉熵损失及 SGD 学习率', outputSpec: '逐轮评估记录和最佳 checkpoint',
        explanation: '原训练脚本在第 60、120、160 轮开始时将学习率乘以 0.2。看板展示逐轮日志与最佳权重的复测结果。',
        formulaText: 'lr = 0.1·0.2^|{m∈{60,120,160}:m≤epoch}|（脚本默认配置）',
        code: {
          python: [
            '# SGD 在里程碑轮次开始前调整学习率',
            'opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)',
            'sched = torch.optim.lr_scheduler.MultiStepLR(opt, [60, 120, 160], gamma=0.2)',
            'for epoch in range(1, 201):',
            '    if epoch > warmup_epochs: sched.step(epoch)',
            '    train_epoch(model, train_loader, opt, F.cross_entropy)',
            '    record(epoch, evaluate(model, eval_loader))',
          ],
          pythonHighlight: [2, 4, 6],
          typescript: [
            'const milestones = [60, 120, 160];',
            'const lrAtEpoch = (epoch: number) =>',
            '  (0.1 * 0.2 ** milestones.filter(m => m <= epoch).length).toPrecision(1);',
          ],
          typescriptHighlight: [1, 2], sourceRef: CIFAR_LAB,
        },
      },
    ],
  ],
  groups: [{ id: 'residual', label: '残差块', row: 1, from: 'x', to: 'relu', stepIndex: 0 }],
  edges: [
    ['in', 'stem'], ['stem', 'x'], ['x', 'f1'], ['f1', 'f2'], ['f2', 'add'],
    ['x', 'add', '恒等捷径', undefined, 'below', true], ['add', 'relu'], ['relu', 'stack'],
    ['stack', 'gap'], ['gap', 'sm'], ['sm', 'out'], ['train', 'stack', undefined, undefined, 'below'],
  ],
});

function teachingCode(python: string[], pythonHighlight: number[], typescript: string[]) {
  return { python, pythonHighlight, typescript, typescriptHighlight: [typescript.length - 1], sourceRef: 'src/core/algorithms/classicCnn.ts' };
}

export const ALEXNET_FLOWCHART = defineFlowchart({
  id: 'alexnet-cnn', visualCards: 'compact', visuals: alexnetVisuals,
  title: 'AlexNet 从大核卷积到分类',
  subtitle: '追踪五层卷积与三层全连接，再分别检查梯度传递和训练期正则化。',
  steps: ['8 层深度拓扑与大核输入', 'ReLU 激活与反传梯度对比', 'Dropout 随机失活与 FC 参数瓶颈'],
  rows: [
    [
      {
        id: 'stem', kind: 'io', label: '大核卷积', sublabel: 'Conv1 · 11×11', stepIndex: 0,
        inputSpec: '224×224×3 彩色图像', outputSpec: '首层 96 个通道',
        explanation: '首层补两圈零，以步长 4 扫描。改用 227 输入时去掉填充，得到相同的输出尺寸。',
        formulaText: 'H_out = ⌊(H_in + 2P − K) / S⌋ + 1',
        code: teachingCode(['h = 224', 'k, s, p = 11, 4, 2', 'out = (h + 2*p - k) // s + 1', 'shape = (out, out, 96)'], [2],
          ['const size = (n: number) => Math.floor((n + 2 * padding - kernel) / stride) + 1;', 'const outH = spatial ? size(inH) : 1;']),
      },
      {
        id: 'pool', kind: 'op', label: '卷积与最大池化', sublabel: 'Conv1 → Pool5', stepIndex: 0,
        inputSpec: '卷积激活图', outputSpec: '末次池化的 256 张特征图',
        explanation: '第 1、2、5 层卷积后做重叠最大池化。累计步长决定下一层窗口能再覆盖多少输入像素。',
        formulaText: 'RF = RF_prev + (K − 1) · j_prev',
        code: teachingCode(['rf, jump = 1, 1', 'for k, s in spatial_layers:', '    rf += (k - 1) * jump', '    jump *= s'], [2, 3],
          ['const receptiveField = (previous?.receptiveField ?? 1) + (span - 1) * prevJump;', 'const jump = prevJump * stride;']),
      },
      {
        id: 'relu', kind: 'key', label: '截断负响应', sublabel: 'ReLU', stepIndex: 1,
        inputSpec: '线性响应 z', outputSpec: '非负激活',
        explanation: '用 ReLU 替代易饱和的 Sigmoid 或 Tanh，正输入上的斜率恒为 1，有利于加快训练。零点导数约定取 0。',
        formulaText: 'ReLU(z) = max(0, z)',
        code: teachingCode(['def relu(z):', '    y = max(0, z)', '    slope = float(z > 0)', '    return y, slope'], [1, 2],
          ['const relu = Math.max(0, z);']),
      },
    ], [
      {
        id: 'grad', kind: 'op', label: '梯度连乘', sublabel: '链式法则', stepIndex: 1,
        inputSpec: '各层在同一点的导数', outputSpec: '经过 L 层的梯度残留',
        explanation: '固定各层输入并忽略权重，仅观察激活项。Sigmoid 即使在最陡处，斜率也只有四分之一。',
        formulaText: "g = (f′(z))^L",
        code: teachingCode(['s = 1 / (1 + exp(-z))', 'd = s * (1 - s)', 'g = 1', 'for _ in range(L): g *= d'], [1, 3],
          ['const derivative = [z > 0 ? 1 : 0, sigmoid * (1 - sigmoid), 1 - tanh ** 2];', 'const gradient = derivative.map(d => d ** depth);']),
      },
      {
        id: 'drop', kind: 'key', label: '随机失活', sublabel: 'Inverted Dropout', stepIndex: 2,
        inputSpec: '隐藏层激活和丢弃率 p', outputSpec: '缩放后的训练激活或原始推理激活',
        explanation: '训练时让神经元减少对固定同伴的依赖，缓解过拟合。保留值放大后，重复采样的期望等于输入。',
        formulaText: 'y_train = m · x / (1 − p)',
        code: teachingCode(['def dropout(x, p, training):', '    if not training: return x', '    m = random() >= p', '    return m * x / (1 - p)'], [2, 3],
          ['const mask = random() < p ? 0 : 1;', 'const train = mask * activation / (1 - p);', 'const output = isTraining ? train : activation;']),
      },
      {
        id: 'fc', kind: 'out', label: '全连接分类', sublabel: 'FC6 → FC8', stepIndex: 2,
        inputSpec: '展平的 Pool5 输出', outputSpec: '1000 类得分',
        explanation: '首个全连接层为每个空间位置单独学习权重。先在通道内做全局平均，可以缩短分类器的输入向量。',
        formulaText: 'P = (HWC + 1) · C_out',
        code: teachingCode(['features = h * w * c', 'params = 0', 'for width in [4096, 4096, 1000]:', '    params += (features + 1) * width', '    features = width'], [3],
          ["const fc6 = append('fc', 'FC6', 4096, 0);", "append('fc', 'FC7', 4096, 0);", "append('fc', 'FC8', 1000, 0);"]),
      },
    ],
  ],
  edges: [['stem', 'pool'], ['pool', 'relu'], ['relu', 'grad'], ['grad', 'drop'], ['drop', 'fc']],
});

export const VGG_FLOWCHART = defineFlowchart({
  id: 'vgg-stack', visualCards: 'compact', visuals: vggVisuals,
  title: 'VGG 从局部邻域到深层网络',
  subtitle: '固定输出尺寸与通道数，比较相同感受野的两种实现，再核算完整网络。',
  steps: ['3×3 堆叠感受野等价模拟', '参数量削减与非线性增益', 'VGG 家族与 FC 瓶颈'],
  rows: [
    [
      {
        id: 'kernel', kind: 'io', label: '中心点反投', sublabel: '3×3 邻域', stepIndex: 0,
        inputSpec: '中心坐标 (4, 4)', outputSpec: '输入平面的闭区间',
        explanation: '从输出点沿计算路径往回看，每增加一层 3×3 卷积，上下左右各多覆盖一格。',
        formulaText: 'r = n',
        code: teachingCode(['center = 4', 'radius = n', 'start = center - radius', 'end = center + radius'], [2, 3],
          ['const radius = i + 1;', 'return { start: 4 - radius, end: 4 + radius, side: 2 * radius + 1 };']),
      },
      {
        id: 'field', kind: 'key', label: '扩张感受野', sublabel: '步长恒为 1', stepIndex: 0,
        inputSpec: 'n 层串联', outputSpec: '等效单核边长 K',
        explanation: '不使用池化和空洞卷积时，边长从 1 开始逐层加 2。覆盖区域相同，学到的函数仍可不同。',
        formulaText: 'RF_n = 2n + 1',
        code: teachingCode(['rf = 1', 'for _ in range(n):', '    rf += 3 - 1', 'k = rf'], [2],
          ['const equivKernel = 2 * stackCount + 1;']),
      },
      {
        id: 'single', kind: 'op', label: '单层大核', sublabel: '一次非线性', stepIndex: 1,
        inputSpec: '输入、输出均为 C 通道', outputSpec: '单层卷积权重数',
        explanation: '每个输出通道要读取所有输入通道，核边长增加会使权重数按平方增长。这里忽略偏置。',
        formulaText: 'P_single = K² C²',
        code: teachingCode(['k = 2*n + 1', 'weights = k*k*c*c', 'macs = h*w*weights', 'activations = 1'], [1],
          ['const singleParams = equivKernel ** 2 * channels ** 2;']),
      },
    ], [
      {
        id: 'stack', kind: 'key', label: '小核串联', sublabel: '逐层 ReLU', stepIndex: 1,
        inputSpec: '等宽的 n 个卷积层', outputSpec: '节省比例和激活次数',
        explanation: '小核串联的参数随层数线性增长，层间还可插入更多非线性变换。',
        formulaText: 'P_stack / P_single = 9n / (2n + 1)²',
        code: teachingCode(['weights = 9*n*c*c', 'macs = h*w*weights', 'saving = 1 - weights / single', 'activations = n'], [0, 2],
          ['const stackParams = stackCount * 9 * channels ** 2;', 'const singleParams = equivKernel ** 2 * channels ** 2;', 'const paramReductionPct = (1 - stackParams / singleParams) * 100;']),
      },
      {
        id: 'blocks', kind: 'op', label: '五个卷积块', sublabel: '每块末尾池化', stepIndex: 2,
        inputSpec: '224×224×3', outputSpec: '五次下采样后的 512 通道特征',
        explanation: '家族成员改变各块的卷积层数。3×3 卷积补一圈零保持尺寸，2×2 最大池化负责下采样。',
        formulaText: 'H_i = H_0 / 2^i',
        code: teachingCode(['for depth, width in blocks:', '    for _ in range(depth):', '        x = relu(conv3(x, width, pad=1))', '    x = max_pool(x, 2, 2)'], [2, 3],
          ["const pool = append('pool', 'Pool' + (i + 1), 0, 2, 2);"]),
      },
      {
        id: 'head', kind: 'out', label: '分类头占比', sublabel: '展平与全连接', stepIndex: 2,
        inputSpec: '末块池化输出', outputSpec: '三层全连接参数占比',
        explanation: '各变体的分类头尺寸相同，卷积层越多，分类头占总参数的比例越低。',
        formulaText: '占比 = P_FC / P_total',
        code: teachingCode(['dims = [h*w*c, 4096, 4096, 1000]', 'pairs = zip(dims, dims[1:])', 'fc = sum((a+1)*b for a,b in pairs)', 'share = fc / (fc + conv)'], [2, 3],
          ['const fcSharePct = fcParams / totalParams * 100;']),
      },
    ],
  ],
  edges: [['kernel', 'field'], ['field', 'single'], ['single', 'stack'], ['stack', 'blocks'], ['blocks', 'head']],
});

export const GOOGLENET_FLOWCHART = defineFlowchart({
  id: 'googlenet-inception', visualCards: 'compact', visuals: googlenetVisuals,
  title: 'GoogLeNet 多尺度特征与分类头',
  subtitle: '从 Inception v1 的 3a 模块出发，比较直接卷积与先降维的计算开销。',
  steps: ['四路并行多尺度特征提取', '1×1 卷积瓶颈降维实算', 'GAP 替代大 FC 与五代 CNN 总结'],
  rows: [
    [
      {
        id: 'split', kind: 'io', label: '并行提取', sublabel: '三路卷积与池化', stepIndex: 0,
        inputSpec: '同一张 H×W×C 特征图', outputSpec: '空间尺寸相同的四路响应',
        explanation: '1×1 混合通道，3×3 与 5×5 捕捉不同尺度的邻域。最大池化保留局部强响应，使用步长 1 和填充对齐空间。',
        formulaText: 'P = (K − 1) / 2',
        code: teachingCode(['b1 = conv(x, 1)', 'b3 = conv(x, 3, pad=1)', 'b5 = conv(x, 5, pad=2)', 'bp = max_pool(x, 3, stride=1, pad=1)'], [1, 2, 3],
          ["branch('1×1', 1, b1Out),", "branch('3×3', 3, b3Out, reduced ? b3Reduce : 0),", "branch('5×5', 5, b5Out, reduced ? b5Reduce : 0),"]),
      },
      {
        id: 'concat', kind: 'key', label: '拼接通道', sublabel: 'Depth Concat', stepIndex: 0,
        inputSpec: '四个特征张量', outputSpec: 'H×W×总通道数',
        explanation: '对齐相同空间坐标，将各路特征依次排在通道轴上。每个分支的响应都得到保留。',
        formulaText: 'C_out = C₁ + C₃ + C₅ + C_pool',
        code: teachingCode(['paths = [b1, b3, b5, bp]', 'width = sum(t.shape[-1] for t in paths)', 'out = concatenate(paths, axis=-1)', 'assert out.shape[-1] == width'], [1, 2],
          ['const totalOutC = branches.reduce((s, b) => s + b.outChannels, 0);']),
      },
      {
        id: 'naive', kind: 'op', label: '直接卷积', sublabel: 'Naive', stepIndex: 1,
        inputSpec: '未经压缩的通道', outputSpec: '基准乘加次数',
        explanation: '大核直接读取全部输入通道。池化分支也保留全部通道，故拼接后可能比瓶颈版更宽。',
        formulaText: 'MACs = HWK² C_in C_out',
        code: teachingCode(['area = h*w', 'm3 = area * 9*c*out3', 'm5 = area * 25*c*out5', 'total = area*c*out1 + m3 + m5'], [1, 2],
          ['const naive = module(false);']),
      },
    ], [
      {
        id: 'reduce', kind: 'key', label: '瓶颈降维', sublabel: '先做 1×1 投影', stepIndex: 1,
        inputSpec: '输入通道 C 与中间通道 R', outputSpec: '投影与主卷积的合计开销',
        explanation: '投影本身也需要乘加。中间通道足够少时，后续卷积节约的成本才会超过投影开销。',
        formulaText: 'MACs = HW(CR + K² R C_out)',
        code: teachingCode(['proj = c * r', 'main = k*k*r*out', 'macs = h*w*(proj + main)', 'ratio = 1 - macs / direct'], [0, 1, 2],
          ['const projection = inC * reduce;', 'const conv = weights(kernel, reduce || inC, outChannels);', 'const macs = area * (projection + conv);']),
      },
      {
        id: 'gap', kind: 'op', label: '全局平均池化', sublabel: 'GAP', stepIndex: 2,
        inputSpec: '主干末端 7×7×1024', outputSpec: '每通道一个均值',
        explanation: '对每个通道的所有位置求平均，保留通道语义。池化本身无需学习任何参数。',
        formulaText: 'GAP_c = Σ_{y,x} F_c(y,x) / (HW)',
        code: teachingCode(['h, w, c = x.shape', 'features = x.mean(axis=(0, 1))', 'assert features.size == c', 'params = (c + 1) * classes'], [1, 3],
          ['const gapParams = dense(inC, numClasses);']),
      },
      {
        id: 'classifier', kind: 'out', label: '分类头对照', sublabel: 'GAP + FC 与 3 FC', stepIndex: 2,
        inputSpec: '相同的末端特征', outputSpec: '同类别数下的参数压缩倍数',
        explanation: '与展平后使用两层 4096 维隐藏层相比，先平均再分类能大幅减少参数。多分支训练仍需保存各路中间激活。',
        formulaText: '压缩倍数 = P_FC / P_GAP',
        code: teachingCode(['flat = h*w*c', 'fc = (flat+1)*4096 + 4097*4096', 'fc += 4097*classes', 'ratio = fc / ((c+1)*classes)'], [1, 2, 3],
          ['const fcParams = dense(flattened, 4096) + dense(4096, 4096) + dense(4096, numClasses);']),
      },
    ],
  ],
  edges: [['split', 'concat'], ['concat', 'naive'], ['naive', 'reduce'], ['reduce', 'gap'], ['gap', 'classifier']],
});
