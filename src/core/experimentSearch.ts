import { CHAPTER_REGISTRY, chapterPath } from './registry';

// 只补充标题、标签里没有的术语和常用公式，入口与路径始终由章节注册表提供。
const concepts: Record<string, string[]> = {
  'rgb-gamma': ['像素张量', '灰度加权', 's = c r^γ', '0.299R + 0.587G + 0.114B'],
  'affine-2x3': ['仿射矩阵', '双图加权融合', 'αA + (1−α)B'],
  'conv-microscope': ['卷积核', '滑窗', '锐化', '边缘检测'],
  'sift-dog': ['高斯差分', '高斯金字塔', '128 维描述子'],
  'hog-descriptor': ['梯度幅值', '方向直方图', 'atan2(Gy,Gx)'],
  'sift-stitch': ['图像拼接', '单应矩阵', '随机采样一致性', '重投影误差', '内点外点', '羽化融合', 'p′ ∼ Hp'],
  'bovw-svm': ['视觉词典', '支持向量机', '分类超平面'],
  'lenet-studio': ['手写数字识别', 'MNIST', 'CNN', '平均池化', 'Softmax', '感受野'],
  'resnet-cifar': ['残差连接', '梯度消失', 'F(x) + x'],
  'canny-edge': ['非极大值抑制', '高斯平滑', '梯度方向'],
  'mean-shift': ['均值漂移', '核密度估计', '带宽'],
  'slic-superpixel': ['简单线性迭代聚类', 'Lab 颜色空间', '紧致度', 'D² = dc² + (m/S)² ds²'],
  'deconv-fcn': ['上采样', '反卷积', '全卷积网络', 'FCN-8s'],
  'viola-jones': ['人脸检测', '矩形特征', 'AdaBoost'],
  'hog-vehicle': ['支持向量机', '滑动窗口', '车辆检测'],
  'faster-rcnn': ['区域建议网络', '锚框', '候选区域', '边框回归'],
  'mask-rcnn': ['双线性插值', '区域对齐', '掩膜'],
  'yolov1-decode': ['网格解码', '置信度', '边界框损失'],
  'yolov3-nms': ['NMS', '非极大值抑制', '交并比 IoU', 'IoU = |A∩B| / |A∪B|', '重复框'],
  'retinaface-align': ['5 点对齐', '人脸关键点', '相似变换'],
  'facenet-embed': ['人脸特征向量', 'L2 距离', '阈值 τ'],
  'face-live-system': ['本地底库', '实时人脸识别', '人脸注册', '1:N 比对'],
  'lk-optical-flow': ['LK 光流', '亮度恒定', 'Ix u + Iy v + It = 0'],
  'kalman-filter': ['Kalman Filter', '卡尔曼协方差椭圆', '卡尔曼增益', '过程噪声', '观测噪声', 'P = FPFᵀ + Q', 'K = PHᵀ(HPHᵀ + R)⁻¹'],
  'deepsort-mot': ['匈牙利算法', '马氏距离', '余弦距离', '数据关联'],
  'live-mot': ['实时目标检测', 'DeepSORT', '外观直方图'],
  'pose-compare': ['姿态关键点', '人体骨架'],
  'i3d-action': ['膨胀卷积', '视频分类', '时空卷积'],
  'live-action': ['实时骨骼', '姿态估计', '动作计数', '关节角度'],
};

function normalize(text: string) {
  return text.normalize('NFKC').toLowerCase().replace(/×/g, 'x').replace(/[^\p{L}\p{N}∩∪]/gu, '');
}

const index = CHAPTER_REGISTRY.flatMap(chapter => chapter.entries.map(entry => {
  const keywords = [...entry.tags, ...(concepts[entry.entryId] ?? [])];
  const fields = [
    [entry.title, entry.tabTitle ?? '', entry.entryId],
    keywords,
    [chapter.title, chapter.shortTitle, chapter.code, chapter.chapterLabel, `第${chapter.code.slice(2)}章`],
    [entry.subtitle],
  ].flatMap((group, rank) => group.filter(Boolean).map(text => ({ text, key: normalize(text), rank })));
  return { chapter, entry, path: chapterPath(chapter.id, entry.entryId), fields };
}));

// 允许跳字输入，例如“卡曼椭圆”。短词只做连续匹配，减少无关结果。
function matchesInOrder(key: string, term: string) {
  if (term.length < 3) return false;
  let offset = 0;
  for (const char of term) {
    const next = key.indexOf(char, offset);
    if (next < 0) return false;
    offset = next + 1;
  }
  return true;
}

export function searchExperiments(query: string) {
  const terms = query.trim().split(/\s+/).map(normalize).filter(Boolean);
  const full = terms.join('');
  if (query.trim() && !full) return [];
  return index.flatMap(({ fields, ...item }) => {
    let score = 0;
    let hint = '';
    for (const term of terms) {
      let best = 0;
      let label = '';
      for (const { key, text, rank } of fields) {
        const match = key === term ? 100 : key.includes(term) ? 80 : matchesInOrder(key, term) ? 45 : 0;
        const value = match - rank * 8 + (rank === 0 && key.endsWith(term) && match >= 80 ? 5 : 0);
        if (value > best) {
          best = value;
          label = rank === 1 ? text : '';
        }
      }
      if (!best) return [];
      score += best;
      hint ||= label;
    }
    if (full) {
      const keyword = fields.find(f => f.rank === 1 && f.key === full);
      if (keyword) hint = keyword.text;
      if (fields.some(f => f.rank < 2 && f.key.includes(full))) score += 40;
    }
    return [{ ...item, score, hint: hint || item.entry.tags.join(' · ') }];
  }).sort((a, b) => b.score - a.score);
}
