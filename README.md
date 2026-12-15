# CV-Lab Studio

**计算机视觉课程 · 交互式算法实验台**

从像素卷积到视频动作识别，按课程章节逐步观察算法的中间结果。拖动参数即可查看结果变化，也可以在流程图中对照公式与关键代码。实验页底的「上一节 / 下一节」支持跨章连续演示。

## 快速启动

建议使用 **Node.js 22 或 24**。首次在项目根目录运行 `npm ci` 安装依赖，此步骤需要连接 npm 源。

| 方式 | 操作 |
| --- | --- |
| **Windows 一键预览** | 双击 [启动预览.bat](启动预览.bat)，脚本会重新构建并启动 [本地预览（4173）](http://localhost:4173/)。 |
| **终端启动** | 在项目根目录运行 `npm run dev`，打开终端显示的地址，默认是 [开发预览（5173）](http://localhost:5173/)。 |

安装完成后即可断网演示。摄像头实验需要在浏览器中允许摄像头权限，也可以使用实验页提供的图片或视频输入。

## CH1–CH8 功能全景

| 章节 | 可以演示什么 |
| --- | --- |
| **CH1 · 计算机视觉概论** | 首页四层视觉剧场，依次展示卷积滤波、特征匹配、语义检测和时序骨骼。 |
| **CH2 · 基础知识与特征拼接** | RGB/灰度与伽马映射、仿射变换、卷积滑窗、SIFT 与 HOG 特征，以及 SIFT + RANSAC 全景拼接。 |
| **CH3 · 图像分类与特征表达** | 从 BoVW + SVM 和 LeNet-5 手写推理出发，交互演算 AlexNet 激活与随机失活、VGG 小核堆叠和 GoogLeNet 多尺度瓶颈，再查看 CIFAR-100 ResNet-18 训练与预测看板。 |
| **CH4 · 图像语义分割** | Canny 五步找边缘、Mean Shift 聚类、SLIC 超像素、转置卷积与 FCN 跳跃连接、U-Net 对称编解码与通道拼接、BCE 与 Dice 损失对比、DeepLab v1 至 v3+ 的空洞卷积、网格效应、Dense CRF、ASPP 与深度可分离卷积。 |
| **CH5 · 目标检测演进** | Viola–Jones 级联、HOG + SVM 滑窗、Faster R-CNN、Mask R-CNN、YOLOv1 解码（选做）、YOLOv2 改进解剖（Darknet-19 多尺度、Passthrough、K-Means 先验框、Sigmoid 定位与 VOC2007 消融）和 YOLOv3 实时 NMS。 |
| **CH6 · 生物特征与人脸识别** | RetinaFace 五点对齐、LBP 人脸纹理与分块直方图匹配、FaceNet 嵌入、ArcFace 单位圆角度间隔与聚类模拟，以及本地人脸底库注册、合影识别和摄像头实战。 |
| **CH7 · 目标跟踪** | Lucas–Kanade 光流、卡尔曼滤波、DeepSORT 轨迹剖析，以及实时多目标跟踪。 |
| **CH8 · 人体动作识别专题** | AlphaPose / OpenPose 关键点对比、I3D 视频预测回放，以及实时骨骼动作计数。 |

## 三层离线架构

| 层级 | 浏览器内如何运行 |
| --- | --- |
| **L1 · 实时演算** | TypeScript 实现卷积、Canny、RANSAC、NMS 等算法。部分计算交给 Web Worker，调整参数后即时重算。 |
| **L2 · 本地模型推理** | 浏览器从本地站点加载权重和 WASM，运行 LeNet-5、人脸识别、姿态估计和目标检测。 |
| **L3 · 实验结果回放** | 加载预先导出的图片、张量、训练曲线和预测结果，交互查看 FCN、R-CNN、I3D 等课程实验输出。 |

React、TypeScript 和 Vite 构建为静态站点。运行只需本地 HTTP 服务，无需 Python 后端或远程推理接口。

## 模型与数据来源

| 资产 | 来源与本地位置 |
| --- | --- |
| **LeNet-5（MNIST）** | 从课程实验的 `LeNet-teacher.keras` 导出为 [本地 JSON 权重](public/models/lenet5-weights.json)，由浏览器执行前向计算。导出代码见 [实验资产脚本](scripts/export_lab_assets.py)。 |
| **人脸检测与识别** | SSD MobileNet V1、Tiny Face Detector、68 点关键点与 128 维识别模型来自 `@vladmandic/face-api` 的预训练权重，存放于 [public/models/face-api](public/models/face-api)。[上游权重说明](https://github.com/vladmandic/face-api#weights) |
| **姿态与目标检测** | Pose Landmarker Lite（FP16）与 EfficientDet-Lite0（INT8）来自 Google MediaPipe，WASM 运行时取自 `@mediapipe/tasks-vision`，均存放于 [public/models/mediapipe](public/models/mediapipe)。[姿态模型](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker#models) · [检测模型](https://developers.google.com/edge/mediapipe/solutions/vision/object_detector#efficientdet-lite0_model_recommended) |
| **课程实验输出** | 由课程上机实验导出到 `public/data/`，样图、模块与资产记录见 [数据清单](public/data/manifest.json)。 |

仓库已附带演示所需权重与数据，默认启动时直接使用本地资产。开发和生产构建都会移除 MediaPipe 1.3 的外部日志请求。升级该依赖后，请检查 [Vite 配置](vite.config.ts)，并在打开、切换和关闭实时实验时确认浏览器只访问本地资源。重新同步第三方权重可参考 [人脸模型脚本](scripts/copy_face_models.mjs) 与 [MediaPipe 模型脚本](scripts/sync_mediapipe_models.mjs)。

答辩备查可打开 [CV-Lab 算法讲解手册（历史版本）](https://github.com/Roy3266566370/cv-lab-studio/blob/bc71281fd7ef25172d03f677c3201d02bd2c7fce/docs/CV-Lab算法讲解手册.docx)，查看当时收录的算法流程图、公式和讲解要点。
