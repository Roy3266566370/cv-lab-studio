import type { FlowchartNodeSpec } from '../../components/workbench/AlgorithmFlowchartPanel';
import { defineFlowchart } from '../../components/workbench/flowchartLayout';
import { affineVisuals, affineTransformVisuals, convolutionVisuals, siftFeatureVisuals } from './flowVisuals';
import { SIFT_STITCH_FLOWCHART } from './siftStitchFlowchart';

const IMAGE_OPS = 'src/core/algorithms/imageOps.ts';
const CONVOLUTION = 'src/core/algorithms/convolution.ts';

export const AFFINE_FLOWCHART = defineFlowchart({
  id: 'affine',
  visualCards: 'compact',
  visuals: affineVisuals,
  title: '像素采样、伽马变换与仿射变换',
  subtitle: '从检查 RGB 像素到逆向重采样，再到双图 Alpha 融合。',
  steps: ['原图采样与像素张量', '通道拆解与伽马映射', '2×3 仿射矩阵联动', '双图加权线性融合'],
  rows: [
    [
      {
        id: 'in', kind: 'io', label: '输入彩色图', sublabel: '样图 / 上传', stepIndex: 0,
        inputSpec: '内置样图或本地图片文件', outputSpec: '已解码的 RGB 像素和图像尺寸',
        explanation: '读取用户选择的彩色图像。浏览器用 ImageData 保存宽、高和 RGBA 字节，前三个分量组成颜色。',
        formulaText: '文件 → (W, H, RGBA)',
        code: {
          python: [
            '# 读取彩色图像并统一通道顺序',
            'bgr = cv2.imread(path, cv2.IMREAD_COLOR)',
            'if bgr is None: raise ValueError("图像无法读取")',
            'rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)',
          ],
          pythonHighlight: [1, 3],
        },
      },
      {
        id: 'tensor', kind: 'op', label: '采样像素张量', sublabel: 'H×W×3', stepIndex: 0,
        inputSpec: '图像及探针整数坐标 (x, y)', outputSpec: 'RGB 三元组及亮度 Y',
        explanation: '像素探针根据坐标访问 RGB 三个分量。加权亮度给绿色更大的权重，对应人眼对不同颜色的敏感程度。',
        formulaText: 'Y = 0.299R + 0.587G + 0.114B',
        code: {
          python: [
            '# 取像素的颜色与感知亮度',
            'h, w, channels = rgb.shape',
            'r, g, b = rgb[y, x].astype(float)',
            'Y = 0.299 * r + 0.587 * g + 0.114 * b',
          ],
          pythonHighlight: [2, 3],
        },
      },
      {
        id: 'gamma', kind: 'op', label: '通道与伽马', sublabel: '256 项 LUT', stepIndex: 1,
        inputSpec: 'RGB 像素、通道模式、γ', outputSpec: '通道筛选及伽马映射后的像素',
        explanation: '用 256 项查找表预先计算每个亮度的幂律响应。γ 小于 1 提亮暗部，单通道模式将其余颜色置零。',
        formulaText: 'LUT[v] = round(255·(v/255)^γ)',
        code: {
          python: [
            '# 用查找表映射选中的颜色通道',
            'levels = np.arange(256) / 255.0',
            'lut = np.rint(255 * levels ** max(0.1, gamma)).astype(np.uint8)',
            'mapped = np.zeros_like(rgb)',
            'mapped[..., selected_channels] = lut[rgb[..., selected_channels]]',
          ],
          pythonHighlight: [2, 4],
          typescript: [
            'const gSafe = Math.max(0.1, gamma);',
            'const lut = new Uint8ClampedArray(256);',
            'for (let v = 0; v < 256; v++) {',
            '  lut[v] = clampByte(Math.pow(v / 255, gSafe) * 255);',
            '}',
          ],
          typescriptHighlight: [3], sourceRef: IMAGE_OPS,
        },
      },
      {
        id: 'build', kind: 'op', label: '构造仿射矩阵', sublabel: '平移·旋转·缩放·错切', stepIndex: 2,
        inputSpec: '中心 c、平移 t、角度 θ、缩放 s、水平错切 k', outputSpec: '2×3 正向矩阵 M',
        explanation: '围绕图像中心依次错切、缩放和旋转，最后加上平移。矩阵的前两列作用于坐标，第三列补偿中心和偏移。',
        formulaText: 'M = T(c+t)·R(θ)·S(s)·Shear(k)·T(−c)',
        code: {
          python: [
            '# 把绕图像中心的四种变换合为一个矩阵',
            'c, t = np.asarray(center), np.asarray(translation)',
            'co, si = np.cos(theta), np.sin(theta)',
            'A = scale * np.array([[co, -si], [si, co]]) @ np.array([[1, shear], [0, 1]])',
            'b = c + t - A @ c',
            'M = np.column_stack((A, b))',
          ],
          pythonHighlight: [3, 4, 5],
          typescript: [
            'const m00 = cosA - sinA * shearY;',
            'const m01 = cosA * shearX - sinA;',
            'const m10 = sinA + cosA * shearY;',
            'const m11 = sinA * shearX + cosA;',
            '',
            'const m02 = cx - m00 * cx - m01 * cy + tx;',
            'const m12 = cy - m10 * cx - m11 * cy + ty;',
          ],
          typescriptHighlight: [1, 5, 6], sourceRef: IMAGE_OPS,
        },
      },
      {
        id: 'inv', kind: 'op', label: '求逆变换矩阵', sublabel: 'M⁻¹', stepIndex: 2,
        inputSpec: '2×3 正向矩阵 M = [A | t]', outputSpec: '2×3 逆向矩阵或不可逆标记',
        explanation: '先检查线性部分行列式，再求 A 的逆和新的平移项。行列式接近零时停止逆向采样。',
        formulaText: 'M⁻¹ = [A⁻¹ | −A⁻¹t]',
        code: {
          python: [
            '# 对线性部分求逆并反转平移',
            'A, t = M[:, :2], M[:, 2]',
            'if abs(np.linalg.det(A)) < 1e-8: raise ValueError("不可逆")',
            'Ai = np.linalg.inv(A)',
            'M_inv = np.column_stack((Ai, -Ai @ t))',
          ],
          pythonHighlight: [2, 4],
        },
      },
    ],
    [
      {
        id: 'loop', kind: 'op', label: '遍历目标像素', sublabel: '(x′, y′)', stepIndex: 2,
        inputSpec: '目标画布尺寸 W × H', outputSpec: '逐个待写入的目标坐标',
        explanation: '以输出网格为循环顺序，每个目标像素都独立请求一个采样值。正向搬运像素时容易产生的空洞由此避免。',
        formulaText: '0 ≤ x′ < W, 0 ≤ y′ < H',
        code: {
          python: [
            '# 给输出网格的每个像素安排一次重采样',
            'warped = np.empty((h, w, 3), dtype=np.uint8)',
            'for y_dst, x_dst in np.ndindex(h, w):',
            '    warped[y_dst, x_dst] = sample_target(x_dst, y_dst, rgb, M_inv)',
          ],
          pythonHighlight: [2, 3],
        },
      },
      {
        id: 'back', kind: 'key', label: '逆映射落点', sublabel: 'M⁻¹ · [x′,y′,1]', stepIndex: 2,
        inputSpec: '目标坐标 (x′, y′) 及逆矩阵', outputSpec: '原图浮点坐标 (sx, sy)',
        explanation: '将目标点乘以逆矩阵，反算颜色应来自原图的哪个位置。小数落点交由插值求值。',
        formulaText: '[sx, sy]ᵀ = M⁻¹·[x′, y′, 1]ᵀ',
        code: {
          python: [
            '# 从目标像素回到原图浮点坐标',
            'target = np.array([x_dst, y_dst, 1.0])',
            'source = M_inv @ target',
            'sx, sy = source',
          ],
          pythonHighlight: [2, 3],
          typescript: [
            'const sx = ia * x + ib * y + itx;',
            'const sy = ic * x + id * y + ity;',
            'const dstIdx = (y * width + x) * 4;',
          ],
          typescriptHighlight: [0, 1], sourceRef: IMAGE_OPS,
        },
      },
      {
        id: 'dec', kind: 'dec', label: '落点在图内？', sublabel: '检查 2×2 邻域', stepIndex: 2,
        inputSpec: '原图落点和尺寸', outputSpec: '插值邻域完整 / 越界',
        explanation: '双线性采样还需要右侧与下方各一个像素。触及最右列、最下行或落到图外时，走背景填充分支。',
        formulaText: '0 ≤ sx < W−1 ∧ 0 ≤ sy < H−1',
        code: {
          python: [
            '# 检查是否能访问落点的四个邻居',
            'inside = 0 <= sx < w - 1 and 0 <= sy < h - 1',
            'if inside:',
            '    pixel = bilinear(rgb, sx, sy)',
            'else:',
            '    pixel = background',
          ],
          pythonHighlight: [1, 3, 5],
          typescript: [
            'if (sx < 0 || sy < 0 || sx >= width - 1 || sy >= height - 1) {',
            '  out[dstIdx] = bgColor[0];',
            '  out[dstIdx + 1] = bgColor[1];',
            '  out[dstIdx + 2] = bgColor[2];',
            '  out[dstIdx + 3] = bgColor[3];',
            '  continue;',
            '}',
          ],
          typescriptHighlight: [0, 5], sourceRef: IMAGE_OPS,
        },
      },
      {
        id: 'bil', kind: 'key', label: '双线性插值', sublabel: '2×2 邻域', stepIndex: 2,
        inputSpec: '原图浮点落点和四个整数邻居', outputSpec: '插值后的 RGB 像素',
        explanation: '取落点上下左右的四个邻居，按横向和纵向小数位置的乘积加权。RGB 的每个通道分别使用同一组权重。',
        formulaText: 'I′ = (1−dx)(1−dy)I₀₀ + dx(1−dy)I₁₀ + (1−dx)dyI₀₁ + dxdyI₁₁',
        code: {
          python: [
            '# 先在两行分别插值，再按纵向距离混合',
            'x0, y0 = int(sx), int(sy)',
            'dx, dy = sx - x0, sy - y0',
            'top = (1-dx) * rgb[y0, x0] + dx * rgb[y0, x0+1]',
            'bottom = (1-dx) * rgb[y0+1, x0] + dx * rgb[y0+1, x0+1]',
            'pixel = np.rint((1-dy) * top + dy * bottom).astype(np.uint8)',
          ],
          pythonHighlight: [3, 4, 5],
          typescript: [
            'out[dstIdx + c] = clampByte(',
            '  srcRgba[i00 + c] * w00 +',
            '    srcRgba[i10 + c] * w10 +',
            '    srcRgba[i01 + c] * w01 +',
            '    srcRgba[i11 + c] * w11,',
            ');',
          ],
          typescriptHighlight: [1, 4], sourceRef: IMAGE_OPS,
        },
      },
      {
        id: 'zero', kind: 'bad', label: '越界填背景', sublabel: '探针值为 0', stepIndex: 2,
        inputSpec: '越界落点、画布背景颜色', outputSpec: '背景像素（教学探针数值为零）',
        explanation: '教材用零值表示无原图像素。实验中的探针同样显示 0，主画布则按照深浅主题写入背景色。',
        formulaText: '越界 ⇒ I′ = background',
        code: {
          python: [
            '# 可令背景为黑色，或写入画布主题色',
            'background = np.array(background_rgb, dtype=np.uint8)',
            'if not inside:',
            '    warped[y_dst, x_dst] = background',
          ],
          pythonHighlight: [2, 3],
        },
      },
    ],
    [
      null,
      {
        id: 'blend', kind: 'op', label: 'Alpha 融合', sublabel: 'αA + (1−α)B', stepIndex: 3,
        inputSpec: '两幅对齐画布的图像 A、B 和 α', outputSpec: '与 A 同尺寸的融合图',
        explanation: '将 B 的采样位置映射到 A 的尺寸，再逐通道按比例相加。下方双图沙盒以原图为 A，单独选择 B。',
        formulaText: 'I_mix(x,y) = αA(x,y) + (1−α)B(x,y)',
        code: {
          python: [
            '# 先使两张图同尺寸，再执行逐像素凸组合',
            'h, w = a.shape[:2]',
            'b_aligned = cv2.resize(b, (w, h), interpolation=cv2.INTER_NEAREST)',
            'alpha = np.clip(alpha, 0, 1)',
            'mixed = cv2.addWeighted(a, alpha, b_aligned, 1 - alpha, 0)',
          ],
          pythonHighlight: [2, 4],
          typescript: [
            'const idxA = (y * wA + x) * 4;',
            'const idxB = (by * wB + bx) * 4;',
            'out[idxA] = clampByte(rgbaA[idxA] * a + rgbaB[idxB] * bWeight);',
            'out[idxA + 1] = clampByte(rgbaA[idxA + 1] * a + rgbaB[idxB + 1] * bWeight);',
            'out[idxA + 2] = clampByte(rgbaA[idxA + 2] * a + rgbaB[idxB + 2] * bWeight);',
          ],
          typescriptHighlight: [2, 3, 4], sourceRef: IMAGE_OPS,
        },
      },
      {
        id: 'out', kind: 'out', label: '输出图像', sublabel: '变换 / 融合结果', stepIndex: 3,
        inputSpec: '仿射图或融合图及尺寸', outputSpec: '可渲染的彩色图像',
        explanation: '把所选处理步骤生成的像素缓冲区交给画布，可与原图并排或以卷帘方式对照。',
        formulaText: 'RGB 像素缓冲区 → 可视图像',
        code: {
          python: [
            '# 将当前阶段结果转换为可导出的图像',
            'result = mixed if show_blend else warped',
            'result_bgr = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)',
            'cv2.imwrite("result.png", result_bgr)',
          ],
          pythonHighlight: [1, 3],
        },
      },
      null,
    ],
  ],
  groups: [{ id: 'warp', label: '逆向重采样循环', row: 1, from: 'loop', to: 'zero', stepIndex: 2 }],
  edges: [
    ['in', 'tensor'], ['tensor', 'gamma'], ['gamma', 'build'], ['build', 'inv'], ['inv', 'loop'],
    ['loop', 'back'], ['back', 'dec'], ['dec', 'bil', '是', 'yes'], ['dec', 'zero', '否', 'no', 'above'],
    ['bil', 'blend'], ['zero', 'blend'], ['blend', 'out'],
  ],
});

function nodeDrafts(nodes: FlowchartNodeSpec[]) {
  return Object.fromEntries(nodes.map(({ x, y, w, h, order, stepName, visual, ...node }) => [
    node.id, { ...node, formulaText: node.formulaText ?? '' },
  ]));
}

const affineNodes = nodeDrafts(AFFINE_FLOWCHART.nodes);
const siftNodes = nodeDrafts(SIFT_STITCH_FLOWCHART.nodes);

export const RGB_GAMMA_FLOWCHART = defineFlowchart({
  id: 'rgb-gamma',
  title: '灰度与 RGB 通道映射 · 算法流程与关键代码',
  subtitle: '采用 2.5D 立体图解直观展示三维张量、感知亮度压缩、三通道拆分与伽马查找表映射流程。',
  visualCards: true,
  steps: ['原图采样与像素张量', '通道拆解与伽马映射'],
  rows: [
    [
      affineNodes.in,
      {
        id: 'tensor', kind: 'op', label: '采样像素张量 H×W×3', stepIndex: 0,
        inputSpec: 'RGB 像素张量和探针坐标 (x, y)', outputSpec: '像素 RGB 三元组',
        explanation: '从 H×W×3 张量按行、列访问像素。每个像素的三个颜色分量都可归一化至 [0, 1]。',
        formulaText: 'I(y,x) = [R, G, B] ∈ [0,255]³',
        code: {
          python: [
            '# 按行、列读取 RGB 像素，并归一化用于显示',
            'h, w, channels = rgb.shape',
            'pixel = rgb[y, x]',
            'normalized = pixel.astype(np.float32) / 255',
          ],
          pythonHighlight: [2, 3],
        },
      },
      {
        id: 'luma', kind: 'key', label: '感知亮度 Y', stepIndex: 0,
        inputSpec: '三个颜色分量 R、G、B', outputSpec: '探针亮度和全图亮度阵列 Y',
        explanation: '按感知权重求三个通道的加权和。绿色权重最高，蓝色最低。',
        formulaText: 'Y = 0.299R + 0.587G + 0.114B',
        code: {
          python: [
            '# 将 RGB 颜色投影到单通道亮度',
            'weights = np.array([0.299, 0.587, 0.114])',
            'luma = rgb @ weights',
            'Y = np.rint(luma).astype(np.uint8)',
          ],
          pythonHighlight: [2, 3],
        },
      },
    ],
    [
      {
        id: 'channel', kind: 'op', label: 'RGB / 灰度通道拆分', stepIndex: 1,
        inputSpec: 'RGB 图、亮度图 Y 和通道模式', outputSpec: '待校正的 RGB、单色或灰度图',
        explanation: '单色模式保留目标通道，将其余通道置零。灰度模式将感知亮度复制到三个分量。',
        formulaText: '红通道输出 [R,0,0]；灰度输出 [Y,Y,Y]',
        code: {
          python: [
            '# 保持三通道形状，按模式选择像素分量',
            'channels = rgb.copy()',
            'if selected_channel is not None:',
            '    channels[..., np.arange(3) != selected_channel] = 0',
            'if grayscale: channels = np.repeat(Y[..., None], 3, axis=2)',
          ],
          pythonHighlight: [3, 4],
        },
      },
      {
        ...affineNodes.gamma, id: 'lut', kind: 'key', label: '构建 256 项伽马 LUT', sublabel: undefined,
        inputSpec: '亮度取值 0 至 255 和 γ', outputSpec: '256 项伽马查找表',
        explanation: '将每个离散输入值转换为幂律响应，可在遍历像素前一次性计算。γ 小于 1 时，暗部响应上升。',
        code: {
          ...affineNodes.gamma.code,
          python: [
            '# 对全部可能的像素值建立查找表',
            'gamma = max(0.1, gamma)',
            'levels = np.arange(256) / 255.0',
            'lut = np.rint(255 * levels ** gamma).astype(np.uint8)',
          ],
          pythonHighlight: [3],
        },
      },
      {
        id: 'out', kind: 'out', label: '输出映射图像', stepIndex: 1,
        inputSpec: '通道处理图像和伽马查找表', outputSpec: '与输入同尺寸的映射图像',
        explanation: '以每个原始通道值为索引读取校正值。图像尺寸与像素坐标保持一致，便于对照。',
        formulaText: 'I′(x,y,c) = LUT[I(x,y,c)]',
        code: {
          python: [
            '# 一次索引完成所有像素的查表映射',
            'mapped = lut[channels]',
            'assert mapped.shape == rgb.shape',
            'mapped_bgr = cv2.cvtColor(mapped, cv2.COLOR_RGB2BGR)',
          ],
          pythonHighlight: [1],
        },
      },
    ],
  ],
  edges: [['in', 'tensor'], ['tensor', 'luma'], ['luma', 'channel'], ['channel', 'lut'], ['lut', 'out']],
});

export const AFFINE_TRANSFORM_FLOWCHART = defineFlowchart({
  id: 'affine-transform',
  visualCards: 'compact',
  visuals: affineTransformVisuals,
  title: '2×3 仿射变换与双图融合 · 算法流程与关键代码',
  subtitle: '求逆矩阵逐点重采样，检查四邻域与边界，再观察双图线性融合。',
  steps: ['2×3 仿射矩阵联动', '双图加权线性融合'],
  rows: [
    [
      { ...affineNodes.in, label: '输入原图' },
      { ...affineNodes.build, label: '组合 2×3 仿射矩阵 M', stepIndex: 0 },
      { ...affineNodes.inv, label: '求逆矩阵 M⁻¹', sublabel: undefined, stepIndex: 0 },
      { ...affineNodes.back, label: '遍历目标像素逆映射', stepIndex: 0 },
    ],
    [
      { ...affineNodes.dec, label: '落点在原图内?', stepIndex: 0 },
      { ...affineNodes.bil, label: '2×2 双线性插值', sublabel: undefined, stepIndex: 0 },
      { ...affineNodes.zero, label: '填 0 黑边', stepIndex: 0 },
      { ...affineNodes.blend, label: 'Alpha 加权融合', stepIndex: 1 },
      { ...affineNodes.out, label: '输出变换 / 融合图', sublabel: undefined, stepIndex: 1 },
    ],
  ],
  edges: [
    ['in', 'build'], ['build', 'inv'], ['inv', 'back'], ['back', 'dec'],
    ['dec', 'bil', '是', 'yes'], ['dec', 'zero', '否', 'no', 'below'],
    ['bil', 'blend', undefined, undefined, 'above'], ['zero', 'blend'], ['blend', 'out'],
  ],
});

export const SIFT_FEATURES_FLOWCHART = defineFlowchart({
  id: 'sift-features',
  visualCards: true,
  visuals: siftFeatureVisuals,
  title: 'SIFT 尺度空间与局部特征 · 算法流程与关键代码',
  subtitle: '沿高斯尺度空间定位 DoG 极值，为关键点分配主方向并构建 128 维描述子。',
  steps: ['DoG 尺度空间极值', '关键点与主方向'],
  rows: [
    [
      {
        id: 'in', kind: 'io', label: '输入图像', stepIndex: 0,
        inputSpec: '用于提取局部特征的彩色样图', outputSpec: '解码后的彩色像素阵列',
        explanation: '用课程样图观察尺度变化和局部梯度。图像保留边缘和纹理以产生可重复定位的关键点。',
        formulaText: '图像文件 → I ∈ [0,255]^(H×W×3)',
        code: {
          python: [
            '# 读取局部特征的输入样图',
            'bgr = cv2.imread(path, cv2.IMREAD_COLOR)',
            'if bgr is None: raise ValueError("图像无法读取")',
            'height, width = bgr.shape[:2]',
          ],
          pythonHighlight: [1, 3],
        },
      },
      {
        id: 'gray', kind: 'op', label: '灰度化', stepIndex: 0,
        inputSpec: '彩色像素阵列', outputSpec: '单通道浮点亮度图',
        explanation: '将颜色分量转换为标量亮度。采用浮点值保存后续高斯差分中的负响应。',
        formulaText: 'Y = 0.299R + 0.587G + 0.114B',
        code: {
          python: [
            '# 转换亮度并保留高斯差分的精度',
            'gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)',
            'gray = gray.astype(np.float32) / 255',
            'assert gray.shape == (height, width)',
          ],
          pythonHighlight: [1, 2],
        },
      },
      {
        id: 'gauss', kind: 'op', label: '多尺度高斯金字塔', stepIndex: 0,
        inputSpec: '灰度图像和基准尺度 σ', outputSpec: '当前倍频程的高斯层序列 L',
        explanation: '用按比例增长的 σ 构造多层高斯模糊。较小尺度可保留精细结构，较大尺度强调宽阔结构。',
        formulaText: 'L(x,y,σ) = G(x,y,σ) * Y(x,y)',
        code: {
          python: [
            '# 构造一个倍频程内的多个高斯模糊层',
            'k = 2 ** (1 / intervals_per_octave)',
            'sigmas = [sigma * k ** i for i in range(intervals_per_octave + 3)]',
            'gaussians = [cv2.GaussianBlur(gray, (0, 0), s) for s in sigmas]',
          ],
          pythonHighlight: [2, 3],
        },
      },
      {
        ...siftNodes.dog, kind: 'key', label: '相邻层相减得 DoG',
        inputSpec: '当前倍频程的高斯层序列 L', outputSpec: '有符号的高斯差分层 D',
        explanation: '将相邻高斯层相减。演示画布显示响应绝对值用于观察强度，极值检测仍需区分正负响应。',
        code: {
          ...siftNodes.dog.code,
          python: [
            '# 用相邻模糊层构造有符号的高斯差分',
            'lower, upper = gaussians[:-1], gaussians[1:]',
            'dog_pyramid = np.stack([hi - lo for lo, hi in zip(lower, upper)])',
            'response = np.abs(dog_pyramid[0])  # 可视化响应强度',
          ],
          pythonHighlight: [2],
        },
      },
    ],
    [
      {
        id: 'extrema', kind: 'op', label: '3×3×3 共 26 邻域极值', stepIndex: 0,
        inputSpec: '内部尺度层的带符号 DoG 响应和空间邻点', outputSpec: '候选极值位置 (x, y, σ)',
        explanation: '比较当前像素与同层 8 点和相邻两层各 9 点。严格大于或小于所有邻点的值可成为候选。',
        formulaText: 'D(p) > max(D(N₂₆)) 或 D(p) < min(D(N₂₆))',
        code: {
          python: [
            '# 比较内部尺度层与内部像素的 26 个邻值',
            'cube = dog_pyramid[s-1:s+2, y-1:y+2, x-1:x+2]',
            'center = cube[1, 1, 1]',
            'neighbors = np.delete(cube.ravel(), 13)',
            'is_extremum = center > neighbors.max() or center < neighbors.min()',
          ],
          pythonHighlight: [3, 4],
        },
      },
      { ...siftNodes.ori, kind: 'key', label: '36-bin 主方向直方图', sublabel: undefined },
      {
        ...siftNodes.desc, kind: 'out', label: '4×4×8 = 128D 描述子', sublabel: 'L2 归一化',
        code: {
          ...siftNodes.desc.code,
          python: [
            '# 拼接 4×4 个单元的方向直方图并归一化',
            'desc = cell_histograms.reshape(128)',
            'desc = desc / (np.linalg.norm(desc) + 1e-7)',
            'desc = np.minimum(desc, 0.2)',
            'desc = desc / (np.linalg.norm(desc) + 1e-7)',
          ],
          pythonHighlight: [1, 3, 4],
        },
      },
    ],
  ],
  edges: [['in', 'gray'], ['gray', 'gauss'], ['gauss', 'dog'], ['dog', 'extrema'], ['extrema', 'ori'], ['ori', 'desc']],
});

export const CONV_FLOWCHART = defineFlowchart({
  id: 'convolution',
  visualCards: 'compact',
  visuals: convolutionVisuals,
  title: '空间滤波与卷积显微镜',
  subtitle: '从局部乘加和整图扫描到对灰度图求梯度并筛选边缘。',
  steps: ['原图与灰度采样', '3×3 / 5×5 卷积滑窗动画', '水平/垂直梯度 Gx 与 Gy', '边缘幅值合成'],
  rows: [
    [
      {
        id: 'in', kind: 'io', label: '输入彩色图', sublabel: 'RGB', stepIndex: 0,
        inputSpec: '内置或上传的彩色图像', outputSpec: '待转换的 RGB 像素阵列',
        explanation: '读取彩色像素和图像尺寸。之后的空间滤波针对灰度场进行。',
        formulaText: '文件 → I ∈ [0,255]^(H×W×3)',
        code: {
          python: [
            '# 将文件解码为彩色像素',
            'bgr = cv2.imread(path, cv2.IMREAD_COLOR)',
            'if bgr is None: raise ValueError("图像无法读取")',
            'rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)',
          ],
          pythonHighlight: [1, 3],
        },
      },
      {
        id: 'gray', kind: 'op', label: '转灰度图', sublabel: 'H×W 亮度阵列', stepIndex: 0,
        inputSpec: 'RGB 彩色像素', outputSpec: '单通道亮度矩阵',
        explanation: '用三个颜色分量的加权和表示亮度，后续分析这一标量如何随空间位置变化。',
        formulaText: 'I = 0.299R + 0.587G + 0.114B',
        code: {
          python: [
            '# 将 RGB 加权合成为单通道亮度',
            'weights_rgb = np.array([0.299, 0.587, 0.114])',
            'intensity = rgb @ weights_rgb',
            'gray = np.rint(intensity).astype(np.uint8)',
          ],
          pythonHighlight: [2, 3],
        },
      },
      {
        id: 'k', kind: 'op', label: '选择卷积核', sublabel: '3×3 / 5×5', stepIndex: 1,
        inputSpec: '用户选择的滤波器名称', outputSpec: '权重矩阵 K 和除数 Z',
        explanation: '核的权重决定局部结构怎样影响输出。平滑核加权平均，方向核对亮度跃迁产生响应。',
        formulaText: '预设名称 → (K, Z)',
        code: {
          python: [
            '# 为卷积显微镜选择一组权重与除数',
            'mean = (np.ones((3, 3)), 9)',
            'gauss = (np.array([[1,2,1], [2,4,2], [1,2,1]]), 16)',
            'sobel = (np.array([[-1,0,1], [-2,0,2], [-1,0,1]]), 1)',
            'K, Z = {"mean3": mean, "gaussian3": gauss, "sobel": sobel}[preset]',
          ],
          pythonHighlight: [3, 4],
        },
      },
    ],
    [
      {
        id: 'slide', kind: 'op', label: '滑窗取邻域', sublabel: '复制边界', stepIndex: 1,
        inputSpec: '灰度图、窗口大小和中心 (x, y)', outputSpec: '与 K 同尺寸的像素块',
        explanation: '将窗口中心对准当前像素。越过边界的采样坐标截到最近的边缘像素。',
        formulaText: 'P[i,j] = I[clip(y+i−r), clip(x+j−r)]',
        code: {
          python: [
            '# 用边缘复制补出边界位置的完整窗口',
            'r = K.shape[0] // 2',
            'padded = np.pad(gray, r, mode="edge")',
            'patch = padded[y:y+2*r+1, x:x+2*r+1]',
          ],
          pythonHighlight: [2, 3],
        },
      },
      {
        id: 'mac', kind: 'key', label: '逐项乘加', sublabel: 'Σ K·I', stepIndex: 1,
        inputSpec: '像素窗口及相同形状的核 K', outputSpec: '乘积矩阵和累加响应',
        explanation: '局部像素和同位置的权重一一相乘，再把乘积加起来。页面使用权重原有顺序执行相关运算。',
        formulaText: 'acc = Σᵤ Σᵥ K[u,v]·P[u,v]',
        code: {
          python: [
            '# 对应元素相乘并求和',
            'patch_float = patch.astype(np.float32)',
            'products = patch_float * K',
            'acc = products.sum()',
          ],
          pythonHighlight: [2, 3],
          typescript: [
            'const pxVal = gray[sy * width + sx];',
            'const wVal = weights[ky][kx];',
            'const prod = pxVal * wVal;',
            'pRow.push(pxVal);',
            'prodRow.push(prod);',
            'rawSum += prod;',
          ],
          typescriptHighlight: [2, 5], sourceRef: CONVOLUTION,
        },
      },
      {
        id: 'norm', kind: 'op', label: '归一化与显示', sublabel: 'acc / Z', stepIndex: 1,
        inputSpec: '累加响应、核除数、绝对值标记', outputSpec: '浮点响应和 0–255 显示值',
        explanation: '响应先除以核的归一化系数，边缘核可取绝对值。裁剪和舍入只用于 8 位可视化。',
        formulaText: 'V = acc / Z，显示值 = clip(round(V),0,255)',
        code: {
          python: [
            '# 只在转为显示字节时裁剪浮点响应',
            'response = acc / Z if Z else acc',
            'if take_abs: response = abs(response)',
            'display_value = np.uint8(np.clip(np.rint(response), 0, 255))',
          ],
          pythonHighlight: [1, 3],
        },
      },
      {
        id: 'more', kind: 'dec', label: '遍历完成？', sublabel: 'H·W 个位置', stepIndex: 1,
        inputSpec: '当前扫描位置和图像大小', outputSpec: '下一位置或卷积结果',
        explanation: '按行优先顺序推进窗口，走到最后一个像素后整张响应图才完整。',
        formulaText: 'y·W + x + 1 = H·W',
        code: {
          python: [
            '# 判断是否为行优先序列的最后一项',
            'i = y * w + x',
            'finished = i + 1 == h * w',
            'if not finished: y_next, x_next = divmod(i + 1, w)',
          ],
          pythonHighlight: [2, 3],
        },
      },
    ],
    [
      {
        id: 'grad', kind: 'op', label: '双向梯度', sublabel: 'Gx、Gy', stepIndex: 2,
        inputSpec: '原灰度场及 Sobel、Prewitt 或 Roberts 核', outputSpec: '保留正负号的两张浮点梯度图',
        explanation: '对同一灰度图分别应用两个方向核。Sobel 的 Gx 和 Gy 分别测量横向和纵向亮度变化。',
        formulaText: 'Gx = Kx ∗ I，Gy = Ky ∗ I',
        code: {
          python: [
            '# 各用一个方向核，保留响应符号',
            'src = gray.astype(np.float32)',
            'gx = cv2.filter2D(src, -1, Kx, borderType=cv2.BORDER_REPLICATE)',
            'gy = cv2.filter2D(src, -1, Ky, borderType=cv2.BORDER_REPLICATE)',
          ],
          pythonHighlight: [2, 3],
          typescript: [
            'const gx = convolveGrayscale(gray, width, height, kx, 1, false);',
            'const gy = convolveGrayscale(gray, width, height, ky, 1, false);',
            'const n = width * height;',
          ],
          typescriptHighlight: [0, 1], sourceRef: CONVOLUTION,
        },
      },
      {
        id: 'mag', kind: 'key', label: '合成梯度幅值', sublabel: '√(Gx² + Gy²)', stepIndex: 3,
        inputSpec: '同位置的 Gx 与 Gy', outputSpec: '非负边缘强度图',
        explanation: '对两个梯度分量求欧氏长度，保留亮度变化的强弱。方向和符号在上一步的分量视图中呈现。',
        formulaText: 'G = √(Gx² + Gy²)',
        code: {
          python: [
            '# 把两个分量合为非负幅值',
            'gx = np.asarray(gx, dtype=np.float32)',
            'gy = np.asarray(gy, dtype=np.float32)',
            'mag = np.hypot(gx, gy)',
          ],
          pythonHighlight: [3],
          typescript: [
            'const magnitude = new Float32Array(n);',
            'for (let i = 0; i < n; i++) {',
            '  magnitude[i] = Math.hypot(gx[i], gy[i]);',
            '}',
            'return { gx, gy, magnitude };',
          ],
          typescriptHighlight: [2], sourceRef: CONVOLUTION,
        },
      },
      {
        id: 'th', kind: 'dec', label: '达到阈值？', sublabel: '0.45·G ≥ T', stepIndex: 3,
        inputSpec: '浮点幅值 G、显示增益和阈值 T', outputSpec: '强边缘 / 背景掩码',
        explanation: '按页面的 0.45 增益将幅值映射到显示尺度，再与阈值比较。降低阈值会保留更多细弱轮廓。',
        formulaText: 'mask = [0.45·G ≥ T]',
        code: {
          python: [
            '# 在与画布一致的尺度上判定边缘',
            'gain = 0.45',
            'v = gain * mag',
            'keep = v >= threshold',
          ],
          pythonHighlight: [2, 3],
          typescript: [
            'let cnt = 0;',
            'const mag = gradFields.magnitude;',
            'for (let i = 0; i < mag.length; i++) {',
            '  if (mag[i] * 0.45 >= edgeThreshold) cnt++;',
            '}',
          ],
          typescriptHighlight: [3], sourceRef: 'src/modules/m1-basics-features/ConvolutionMicroscopeLab.tsx',
        },
      },
      {
        id: 'edge', kind: 'out', label: '显示边缘', sublabel: '保留响应强度', stepIndex: 3,
        inputSpec: '达阈值的幅值及掩码', outputSpec: '裁剪到 0–255 的边缘亮度',
        explanation: '保留达阈值像素的相对强度，便于从画布上区分较强和较弱的轮廓。',
        formulaText: 'mask = 1 ⇒ E = clip(round(0.45·G),0,255)',
        code: {
          python: [
            '# 强边缘保留其幅值亮度',
            'edge = np.zeros_like(gray)',
            'strength = np.clip(np.rint(v[keep]), 0, 255)',
            'edge[keep] = strength.astype(np.uint8)',
          ],
          pythonHighlight: [2, 3],
        },
      },
      {
        id: 'bg', kind: 'bad', label: '抑制背景', sublabel: '响应置零', stepIndex: 3,
        inputSpec: '低于阈值的像素索引', outputSpec: '黑色背景像素',
        explanation: '抑制未达阈值的响应，让均匀区域和弱变化呈黑色。',
        formulaText: 'mask = 0 ⇒ E = 0',
        code: {
          python: [
            '# 把低于阈值的位置写成黑色',
            'background = v < threshold',
            'edge[background] = 0',
            'edge_rgb = np.repeat(edge[..., None], 3, axis=-1)',
          ],
          pythonHighlight: [1, 2],
        },
      },
    ],
  ],
  edges: [
    ['in', 'gray'], ['gray', 'k'], ['k', 'slide'], ['slide', 'mac'], ['mac', 'norm'], ['norm', 'more'],
    ['more', 'slide', '否', 'loop', 'above'], ['more', 'grad', '是', 'yes'], ['grad', 'mag'], ['mag', 'th'],
    ['th', 'edge', '是', 'yes'], ['th', 'bg', '否', 'no', 'below'],
  ],
});
