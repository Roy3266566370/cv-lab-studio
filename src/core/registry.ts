import { lazy } from 'react';
import type { ChapterLabEntry, ChapterSpec, ModuleSpec } from './types';

const AffinePixelLab = lazy(() => import('../modules/m1-basics-features/AffinePixelLab'));
const ConvolutionMicroscopeLab = lazy(() => import('../modules/m1-basics-features/ConvolutionMicroscopeLab'));
const SiftStitchLab = lazy(() => import('../modules/m1-basics-features/SiftStitchLab'));

const BovwLab = lazy(() => import('../modules/m2-classification/BovwLab'));
const LeNetStudioLab = lazy(() => import('../modules/m2-classification/LeNetStudioLab'));
const CifarBoardLab = lazy(() => import('../modules/m2-classification/CifarBoardLab'));

const MeanShiftLab = lazy(() => import('../modules/m3-segmentation/MeanShiftLab'));
const CannySlicLab = lazy(() => import('../modules/m3-segmentation/CannySlicLab'));
const DeconvFcnLab = lazy(() => import('../modules/m3-segmentation/DeconvFcnLab'));

const ClassicDetectLab = lazy(() => import('../modules/m4-detection/ClassicDetectLab'));
const YoloLab = lazy(() => import('../modules/m4-detection/YoloLab'));
const YoloV1Lab = lazy(() => import('../modules/m4-detection/YoloV1Lab'));
const RcnnLab = lazy(() => import('../modules/m4-detection/RcnnLab'));

const FaceRecognitionLab = lazy(() => import('../modules/m5-recognition/FaceRecognitionLab'));
const FaceLiveSystemLab = lazy(() => import('../modules/m5-recognition/FaceLiveSystemLab'));

const PoseEstimationLab = lazy(() => import('../modules/m6-video-tracking/PoseEstimationLab'));
const OpticalFlowI3dLab = lazy(() => import('../modules/m6-video-tracking/OpticalFlowI3dLab'));
const KalmanTrackingLab = lazy(() => import('../modules/m6-video-tracking/KalmanTrackingLab'));
const DeepSortMotLab = lazy(() => import('../modules/m6-video-tracking/DeepSortMotLab'));
const VideoLiveSystemLab = lazy(() => import('../modules/m6-video-tracking/VideoLiveSystemLab'));

export const MODULE_REGISTRY: ModuleSpec[] = [
  {
    id: 'm1-basics-features',
    code: 'M01',
    chapter: 'CH2',
    title: '图像基础与特征拼接',
    shortTitle: '特征拼接',
    description: '像素通道与 2×3 仿射沙盒、空间滤波卷积滑窗显微镜、SIFT 关键点与 RANSAC 全景拼接五步解剖。',
    engineSummary: 'L1 + L3',
    tags: ['仿射变换', '卷积滑窗', 'SIFT 特征', 'RANSAC 融合'],
    labs: [
      {
        id: 'affine-pixel',
        title: '像素探针与仿射沙盒',
        subtitle: 'RGB/Gray/Gamma 通道映射、2×3 仿射矩阵实时联动与双图加权融合',
        engine: 'L1',
        defaultDarkSlot: false,
        tags: ['伽马变换', '2×3 仿射矩阵', 'Alpha 融合'],
        component: AffinePixelLab,
      },
      {
        id: 'conv-microscope',
        title: '空间滤波与卷积显微镜',
        subtitle: '3×3 / 5×5 卷积核滑窗扫描动画与局部乘加明细展开',
        engine: 'L1',
        defaultDarkSlot: true,
        tags: ['高斯滤波', 'Sobel / Prewitt', 'Laplacian'],
        component: ConvolutionMicroscopeLab,
      },
      {
        id: 'sift-stitch',
        title: 'SIFT 特征与全景拼接',
        subtitle: 'DoG 尺度极值、Lowe Ratio 过滤、RANSAC 4 点迭代投票与距离加权羽化融合',
        engine: 'L1+L3',
        defaultDarkSlot: true,
        tags: ['Lowe Ratio', 'RANSAC 内点', '卷帘对比'],
        component: SiftStitchLab,
      },
    ],
  },
  {
    id: 'm2-classification',
    code: 'M02',
    chapter: 'CH3',
    title: '图像分类与特征表达',
    shortTitle: '图像分类',
    description: 'BoVW 视觉词袋聚类落桶过程、LeNet-5 浏览器手写数字毫秒级白盒推理与 CIFAR-100 深度残差看板。',
    engineSummary: 'L1 + L2 + L3',
    tags: ['BoVW 词袋', 'LeNet-5 实时推理', '加层消融', 'CIFAR-100'],
    labs: [
      {
        id: 'bovw',
        title: 'BoVW 视觉词袋流水线',
        subtitle: 'K-Means 视觉词典聚类动画、特征量化落桶直方图与多特征 SVM 消融矩阵',
        engine: 'L1+L3',
        defaultDarkSlot: false,
        tags: ['K-Means 词典', '词频直方图', 'SIFT+KAZE 融合'],
        component: BovwLab,
      },
      {
        id: 'lenet-studio',
        title: 'LeNet-5 手写实时推理台',
        subtitle: '28×28 手写数字毫秒级浏览器推理、逐层 Feature Map 热力图与加层改进对比',
        engine: 'L2',
        defaultDarkSlot: true,
        tags: ['实时前向核', '6/16 通道特征图', '网络消融对比'],
        component: LeNetStudioLab,
      },
      {
        id: 'cifar-board',
        title: 'CIFAR-100 ResNet-18 看板',
        subtitle: '200 轮收敛曲线最佳点追踪与 16 张真实测试样本 Top-5 概率分布',
        engine: 'L3',
        defaultDarkSlot: false,
        tags: ['ResNet-18', '200 Epochs', 'Top-5 概率'],
        component: CifarBoardLab,
      },
    ],
  },
  {
    id: 'm3-segmentation',
    code: 'M03',
    chapter: 'CH4',
    title: '图像语义分割',
    shortTitle: '语义分割',
    description: 'Mean Shift 核密度质心漂移、Canny 5 步双阈值滞后连接、SLIC 超像素贴合与转置卷积 + FCN 跳跃连接。',
    engineSummary: 'L1 + L3',
    tags: ['Mean Shift', 'Canny 5 步', 'SLIC 超像素', 'FCN-32s/16s/8s'],
    labs: [
      {
        id: 'mean-shift',
        title: 'Mean Shift 密度漂移实验室',
        subtitle: '2D 散点核密度质心漂移轨迹与 Web Worker 图像色彩空间平滑分割',
        engine: 'L1',
        defaultDarkSlot: false,
        tags: ['核密度梯度', '漂移轨迹', '色彩聚类'],
        component: MeanShiftLab,
      },
      {
        id: 'canny-slic',
        title: 'Canny 5 步解剖 & SLIC 超像素',
        subtitle: 'Canny 梯度方向/NMS/双阈值滞后连接三色解剖与 SLIC 超像素轮廓迭代',
        engine: 'L1',
        defaultDarkSlot: true,
        tags: ['NMS 细化', '双阈值滞后', 'SLIC 迭代'],
        component: CannySlicLab,
      },
      {
        id: 'deconv-fcn',
        title: '转置卷积与 FCN 跳跃连接',
        subtitle: '交互式转置卷积步长重叠展开网格与 FCN-32s/16s/8s 实测分割卷帘对比',
        engine: 'L1+L3',
        defaultDarkSlot: true,
        tags: ['转置卷积', 'Skip Connection', '97.63% 精度'],
        component: DeconvFcnLab,
      },
    ],
  },
  {
    id: 'm4-detection',
    code: 'M04',
    chapter: 'CH5',
    title: '目标检测演进',
    shortTitle: '目标检测',
    description: 'Viola-Jones 积分图 O(1) 求和与级联淘汰漏斗、HOG 车辆热力图、YOLOv3 网格实时 NMS 与 Faster/Mask R-CNN。',
    engineSummary: 'L1 + L3',
    tags: ['积分图 O(1)', 'HOG 热力图', 'YOLO 实时 NMS', 'Mask R-CNN'],
    labs: [
      {
        id: 'classic-detect',
        title: 'Viola-Jones & HOG 车辆检测',
        subtitle: '拖拽矩形 4 角点积分图实时演算、2→10→25 级联淘汰漏斗与公路车辆滑窗热力图',
        engine: 'L1+L3',
        defaultDarkSlot: true,
        tags: ['积分图 4 角点', '级联分类器', '热力图去误检'],
        component: ClassicDetectLab,
      },
      {
        id: 'yolo-nms',
        title: '单阶段检测解剖：YOLOv3',
        subtitle: '特征网格划分、悬停网格概率探查与基于真实交通检测框的前端实时 NMS 过滤',
        engine: 'L1+L3',
        defaultDarkSlot: true,
        tags: ['S×S 网格', 'Confidence 阈值', '实时贪心 NMS'],
        component: YoloLab,
      },
      {
        id: 'rcnn-family',
        title: '两阶段与实例分割：Faster / Mask R-CNN',
        subtitle: 'FPN 金字塔、Anchor 生成、RPN Proposal 筛选、RoI 精修与实例掩码分层叠加',
        engine: 'L3+L1',
        defaultDarkSlot: true,
        tags: ['RPN 候选框', 'RoI Align', '实例掩码'],
        component: RcnnLab,
      },
      {
        id: 'yolov1-decode',
        title: '选做 · YOLOv1 网格解码解剖台',
        subtitle: 'shapes 数据集 (1,7,7,15) 真实输出张量逐格探查、98 候选解码、类别感知 NMS 与损失四分量解剖',
        engine: 'L3+L1',
        defaultDarkSlot: true,
        tags: ['选做实验', '7×7×15 张量', '网格责任编码', '损失边界'],
        component: YoloV1Lab,
      },
    ],
  },
  {
    id: 'm5-recognition',
    code: 'M05',
    chapter: 'CH6',
    title: '生物特征与人脸识别',
    shortTitle: '人脸识别',
    description: 'RetinaFace 人脸框与 5 关键点检测、相似变换仿射对齐动画、FaceNet 128D 嵌入簇与欧氏距离阈值拒识。',
    engineSummary: 'L1 + L2 + L3',
    tags: ['RetinaFace 5 点', '仿射对齐', '128D 实时推理', '底库注册与刷脸'],
    labs: [
      {
        id: 'face-pipeline',
        title: 'RetinaFace 对齐 + FaceNet 识别（含选做系统联调）',
        subtitle: '点击合影人脸播放 5 关键点正面矫正动画，拖动 τ 实时判定同人/拒识，第 5 步为选做要求的端到端系统联调输出',
        engine: 'L1+L3',
        defaultDarkSlot: true,
        tags: ['5 点相似变换', '对称距离矩阵', '阈值 τ 拒识', '选做系统联调'],
        component: FaceRecognitionLab,
      },
      {
        id: 'face-live-system',
        title: '选做实战 · 在线人脸识别系统',
        subtitle: '浏览器离线真推理：支持现场注册人脸底库、任意合影上传识别与摄像头实时刷脸',
        engine: 'L2',
        defaultDarkSlot: true,
        tags: ['离线真推理', '底库注册', '合影识别', '摄像头刷脸'],
        component: FaceLiveSystemLab,
      },
    ],
  },
  {
    id: 'm6-video-tracking',
    code: 'M06',
    chapter: 'CH7 · 动作识别专题',
    title: '视频理解与目标跟踪',
    shortTitle: '视频理解与跟踪',
    description:
      'AlphaPose 17 点 vs OpenPose 25 点同图对比、前端纯 TS Lucas-Kanade 光流与 I3D 动作识别、卡尔曼滤波沙盒与真实关节点去抖、YOLOv5 + DeepSORT 多目标跟踪。',
    engineSummary: 'L1 + L2 + L3',
    tags: ['AlphaPose/OpenPose', '光流/I3D', '卡尔曼滤波', 'DeepSORT'],
    labs: [
      {
        id: 'pose-compare',
        title: '人体姿态估计：AlphaPose vs OpenPose',
        subtitle:
          '同图对比 Top-Down (COCO-17) 与 Bottom-Up (BODY_25)、关节置信度门控审计与脚部 4× 局部放大',
        engine: 'L3+L1',
        defaultDarkSlot: true,
        tags: ['COCO-17', 'BODY_25', '置信度门控', '足部 6 点'],
        component: PoseEstimationLab,
      },
      {
        id: 'flow-i3d',
        title: '光流场与 3D 动作识别：Optical Flow + I3D',
        subtitle:
          '前端实时 Lucas-Kanade 结构张量白盒求解 + HSV 方向色轮，并对照真实 Farnebäck 稠密光流与 I3D 三视频预测',
        engine: 'L1+L3',
        defaultDarkSlot: true,
        tags: ['Lucas-Kanade', '结构张量', 'HSV 色轮', 'I3D OOD'],
        component: OpticalFlowI3dLab,
      },
      {
        id: 'kalman-joints',
        title: '卡尔曼滤波沙盒 & 关节点去抖跟踪',
        subtitle:
          '2D 运动目标预测-更新实时沙盒（支持遮挡丢帧与协方差椭圆膨胀）+ 真实 205 帧人体骨架实时去抖',
        engine: 'L1+L3',
        defaultDarkSlot: true,
        tags: ['Predict / Update', '遮挡丢帧', '协方差椭圆', '关节去抖'],
        component: KalmanTrackingLab,
      },
      {
        id: 'deepsort-mot',
        title: '多目标跟踪 MOT：YOLOv5 + DeepSORT',
        subtitle: '真实行人跟踪轨迹尾迹回放 + 前端实时联合代价矩阵与匈牙利匹配、轨迹生命周期审计',
        engine: 'L3+L1',
        defaultDarkSlot: true,
        tags: ['联合代价矩阵', '匈牙利匹配', 'ID 尾迹', '门控阈值'],
        component: DeepSortMotLab,
      },
      {
        id: 'video-live-system',
        title: '实战 · 摄像头实时动作识别与目标跟踪',
        subtitle:
          '浏览器离线真推理：摄像头/视频实时骨骼去抖与动作计数、80 类目标检测与自研 DeepSORT 多目标跟踪',
        engine: 'L2',
        defaultDarkSlot: true,
        tags: ['离线真推理', '摄像头动作识别', '实时 DeepSORT', '卡尔曼去抖'],
        component: VideoLiveSystemLab,
      },
    ],
  },
];

export function getModuleById(id: string): ModuleSpec | undefined {
  return MODULE_REGISTRY.find((m) => m.id === id);
}

const legacyLabs = new Map(MODULE_REGISTRY.flatMap(({ labs }) => labs.map((lab) => [lab.id, lab])));

function entry(
  entryId: string,
  labId: string,
  title: string,
  details?: Partial<Pick<ChapterLabEntry, 'tabTitle' | 'initialView' | 'focusMode' | 'subtitle' | 'tags'>>,
): ChapterLabEntry {
  const lab = legacyLabs.get(labId);
  if (!lab) throw new Error(`实验未注册：${labId}`);
  const { component, engine, subtitle, tags } = lab;
  return { entryId, labId, title, component, engine, subtitle, tags, ...details };
}

export const CHAPTER_REGISTRY: ChapterSpec[] = [
  {
    id: 'ch2-basics', code: 'CH2', chapterLabel: '第 2 章', title: '基础知识与特征拼接', shortTitle: '基础特征',
    accent: '#06B6D4', engineSummary: 'L1 + L3',
    description: '从像素通道、仿射与卷积入手，观察 SIFT 和 HOG 如何描述局部特征，再估计单应矩阵完成全景拼接。',
    tags: ['像素张量', '空间卷积', '局部特征', '图像拼接'],
    entries: [
      entry('rgb-gamma', 'affine-pixel', '灰度与 RGB 通道映射', {
        tabTitle: '通道与伽马', focusMode: 'rgb-gamma', initialView: 'channel-gamma',
        subtitle: '用像素探针查看 RGB 与灰度分量，拖动 γ 观察亮度映射。', tags: ['RGB', '灰度', 'Gamma'],
      }),
      entry('affine-2x3', 'affine-pixel', '2×3 仿射变换沙盒', {
        tabTitle: '仿射变换', focusMode: 'affine-2x3', initialView: 'affine-2x3',
        subtitle: '拖动矩阵参数查看平移、旋转和错切如何改变采样坐标。', tags: ['齐次坐标', '逆向采样'],
      }),
      entry('conv-microscope', 'conv-microscope', '空间滤波与卷积显微镜', { tabTitle: '空间卷积' }),
      entry('sift-dog', 'sift-stitch', 'SIFT 尺度空间与局部特征', {
        tabTitle: 'SIFT 特征', focusMode: 'sift-features', initialView: 'dog-scale',
        subtitle: '切换高斯与 DoG 尺度层，观察局部极值和关键点方向。', tags: ['尺度空间', 'DoG', '方向直方图'],
      }),
      entry('hog-descriptor', 'classic-detect', 'HOG 梯度方向直方图描述子', {
        tabTitle: 'HOG 描述子', initialView: 'hog-cell', focusMode: 'hog-descriptor',
        subtitle: '放大 8×8 Cell 观察梯度方向投票，再查看相邻 Cell 的块归一化。', tags: ['Cell', '方向分箱', 'Block L2'],
      }),
      entry('sift-stitch', 'sift-stitch', '全景图像拼接（SIFT + RANSAC）', { tabTitle: '全景拼接', focusMode: 'sift-stitch' }),
    ],
  },
  {
    id: 'ch3-classification', code: 'CH3', chapterLabel: '第 3 章', title: '图像分类与特征表达', shortTitle: '图像分类',
    accent: '#6366F1', engineSummary: 'L1 + L2 + L3',
    description: '从视觉词典和 SVM 到 LeNet-5 与 ResNet-18，对比手工特征与深度特征的分类过程。',
    tags: ['BoVW', 'LeNet-5', 'ResNet-18'],
    entries: [
      entry('bovw-svm', 'bovw', 'BoVW 视觉词袋 + SVM'),
      entry('lenet-studio', 'lenet-studio', 'LeNet-5 手写实时推理台'),
      entry('resnet-cifar', 'cifar-board', 'CIFAR-100 ResNet-18 看板'),
    ],
  },
  {
    id: 'ch4-segmentation', code: 'CH4', chapterLabel: '第 4 章', title: '图像语义分割', shortTitle: '语义分割',
    accent: '#A855F7', engineSummary: 'L1 + L3',
    description: '先用 Canny 找边缘，再比较 Mean Shift 密度聚类和 SLIC 超像素，最后观察 FCN 如何恢复像素级语义掩码。',
    tags: ['Canny', 'Mean Shift', 'SLIC', 'FCN'],
    entries: [
      entry('canny-edge', 'canny-slic', 'Canny 5 步边缘解剖', {
        focusMode: 'canny', initialView: 'canny',
        subtitle: '观察平滑、梯度与非极大值抑制，调节双阈值追踪弱边缘。', tags: ['Sobel', 'NMS', '滞后连接'],
      }),
      entry('mean-shift', 'mean-shift', 'Mean Shift 核密度漂移'),
      entry('slic-superpixel', 'canny-slic', 'SLIC 超像素贴合迭代', {
        focusMode: 'slic', initialView: 'slic',
        subtitle: '调节紧致度和超像素数量，逐轮观察局部分配与质心更新。', tags: ['5D 距离', '迭代聚类', '超像素'],
      }),
      entry('deconv-fcn', 'deconv-fcn', '转置卷积与 FCN 跳跃连接'),
    ],
  },
  {
    id: 'ch5-detection', code: 'CH5', chapterLabel: '第 5 章', title: '目标检测演进', shortTitle: '目标检测',
    accent: '#F59E0B', engineSummary: 'L1 + L3',
    description: '从积分图级联与滑窗检测入手，先看 R-CNN 如何生成和精修候选框，再看 YOLO 如何直接预测目标框。',
    tags: ['Viola–Jones', 'HOG + SVM', 'R-CNN', 'YOLO'],
    entries: [
      entry('viola-jones', 'classic-detect', 'Viola–Jones 积分图与级联', {
        tabTitle: 'Viola–Jones', initialView: 'vj', focusMode: 'vj',
        subtitle: '拖拽求和窗口查看积分图四角计算，再跟踪级联如何淘汰背景候选。', tags: ['Haar', '积分图', '级联'],
      }),
      entry('hog-vehicle', 'classic-detect', 'HOG + SVM 车辆滑窗检测', {
        tabTitle: 'HOG + SVM', focusMode: 'hog-vehicle', initialView: 'hog-windows',
        subtitle: '查看多尺度滑窗的车辆命中框，并调节热力图阈值观察响应合并。', tags: ['HOG', '线性 SVM', '多尺度滑窗'],
      }),
      entry('faster-rcnn', 'rcnn-family', 'Faster R-CNN 两阶段检测', {
        tabTitle: 'Faster R-CNN', focusMode: 'faster', initialView: 'faster',
        subtitle: '查看 RPN 候选框、RoI 特征采样与精修后的检测框。', tags: ['FPN', 'RPN', 'RoI 精修'],
      }),
      entry('mask-rcnn', 'rcnn-family', 'Mask R-CNN 实例分割', {
        tabTitle: 'Mask R-CNN', focusMode: 'mask', initialView: 'mask',
        subtitle: '切换检测框和实例掩码，观察同一场景中各目标的像素区域。', tags: ['RoI Align', 'Mask Head', '实例掩码'],
      }),
      entry('yolov1-decode', 'yolov1-decode', 'YOLOv1 网格解码解剖台（选做）', { tabTitle: 'YOLOv1（选做）' }),
      entry('yolov3-nms', 'yolo-nms', 'YOLOv3 特征网格与实时 NMS', { tabTitle: 'YOLOv3' }),
    ],
  },
  {
    id: 'ch6-recognition', code: 'CH6', chapterLabel: '第 6 章', title: '生物特征与人脸识别', shortTitle: '人脸识别',
    accent: '#F43F5E', engineSummary: 'L1 + L2 + L3',
    description: '逐步查看人脸检测、关键点对齐、特征嵌入和距离拒识，再用本地底库体验完整识别流程。',
    tags: ['RetinaFace', '5 点对齐', 'FaceNet', '本地底库'],
    entries: [
      entry('retinaface-align', 'face-pipeline', 'RetinaFace 检测与 5 点对齐', {
        focusMode: 'retinaface-align',
        subtitle: '点击合影中的人脸，查看检测框、5 点标记与仿射对齐前后的差异。', tags: ['人脸框', '5 点定位', '仿射对齐'],
      }),
      entry('facenet-embed', 'face-pipeline', 'FaceNet 128D 嵌入与阈值拒识', {
        focusMode: 'facenet-embed', initialView: 'facenet-emb',
        subtitle: '比较人脸嵌入的距离分布，调节拒识阈值查看同人与陌生人的决策。', tags: ['128D 嵌入', '欧氏距离', '阈值拒识'],
      }),
      entry('face-live-system', 'face-live-system', '在线人脸识别实战（选做）'),
    ],
  },
  {
    id: 'ch7-tracking', code: 'CH7', chapterLabel: '第 7 章', title: '目标跟踪', shortTitle: '目标跟踪',
    accent: '#10B981', engineSummary: 'L1 + L2 + L3',
    description: '由相邻帧光流估计运动，再用卡尔曼滤波预测位置、用 DeepSORT 维持多目标身份。',
    tags: ['Lucas–Kanade', '卡尔曼滤波', 'DeepSORT'],
    entries: [
      entry('lk-optical-flow', 'flow-i3d', 'Lucas–Kanade 光流场求解', {
        focusMode: 'flow', initialView: 'flow',
        subtitle: '调整窗口参数求解稀疏光流，查看运动箭头与 HSV 方向编码。', tags: ['稀疏光流', '结构张量', 'HSV 色轮'],
      }),
      entry('kalman-filter', 'kalman-joints', '卡尔曼滤波沙盒与关节去抖'),
      entry('deepsort-mot', 'deepsort-mot', 'DeepSORT 多目标跟踪剖析'),
      entry('live-mot', 'video-live-system', '实战 · 摄像头实时多目标跟踪', {
        focusMode: 'mot', initialView: 'mot',
        subtitle: '使用视频或摄像头运行 EfficientDet 检测与在线关联，查看多目标 ID 尾迹。', tags: ['EfficientDet', '轨迹 ID', '在线关联'],
      }),
    ],
  },
  {
    id: 'ch8-action', code: 'CH8', chapterLabel: '专题', title: '人体动作识别', shortTitle: '动作识别',
    accent: '#0EA5E9', engineSummary: 'L1 + L2 + L3', featured: true,
    description: '对比人体姿态关键点和 I3D 视频预测，再用实时骨骼序列观察动作判定与计数。',
    tags: ['AlphaPose / OpenPose', 'I3D', '实时骨骼'],
    entries: [
      entry('pose-compare', 'pose-compare', '人体姿态估计（AlphaPose vs OpenPose）'),
      entry('i3d-action', 'flow-i3d', 'I3D 3D 卷积视频动作识别', {
        focusMode: 'i3d', initialView: 'i3d',
        subtitle: '浏览时空采样帧和预导出的 Top-5 预测，观察 2D 卷积核如何扩展到时间维。', tags: ['核膨胀', '时空采样', 'Top-5 回放'],
      }),
      entry('live-action', 'video-live-system', '实战 · 摄像头实时骨骼动作识别', {
        focusMode: 'action', initialView: 'action',
        subtitle: '用视频或摄像头提取 33 点骨架，查看关节平滑、动作评分与计数。', tags: ['MediaPipe', '33 点骨架', '动作计数'],
      }),
    ],
  },
];

export const TOTAL_CHAPTER_ENTRIES = CHAPTER_REGISTRY.reduce((count, chapter) => count + chapter.entries.length, 0);

export function getChapterById(id: string): ChapterSpec | undefined {
  return CHAPTER_REGISTRY.find((chapter) => chapter.id === id);
}

export function chapterPath(chapterId: string, entryId?: string): string {
  const path = `/chapter/${chapterId}`;
  return entryId ? `${path}?entry=${encodeURIComponent(entryId)}` : path;
}

const legacyChapterIds: Readonly<Record<string, string>> = {
  'm1-basics-features': 'ch2-basics',
  'm2-classification': 'ch3-classification',
  'm3-segmentation': 'ch4-segmentation',
  'm4-detection': 'ch5-detection',
  'm5-recognition': 'ch6-recognition',
  'm6-video-tracking': 'ch7-tracking',
};

export function resolveLegacyModuleRoute(moduleId: string, labId?: string | null, view?: string | null): string {
  let firstMatch: string | undefined;
  for (const chapter of CHAPTER_REGISTRY) {
    for (const candidate of chapter.entries) {
      if (candidate.labId !== labId) continue;
      const path = chapterPath(chapter.id, candidate.entryId);
      if (candidate.initialView === (view ?? undefined)) return path;
      firstMatch ??= path;
    }
  }

  const chapter = getChapterById(legacyChapterIds[moduleId]);
  return firstMatch ?? (chapter ? chapterPath(chapter.id, chapter.entries[0].entryId) : '/');
}
