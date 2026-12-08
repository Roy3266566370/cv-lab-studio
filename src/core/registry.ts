import { lazy } from 'react';
import type { ModuleSpec } from './types';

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
    chapter: 'CH1–2',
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
        title: '单阶段检测解剖：YOLOv1 / v3',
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
    chapter: 'CH7',
    title: '视频姿态与目标跟踪',
    shortTitle: '姿态跟踪',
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
