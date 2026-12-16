#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
上机 7（M06 · 视频姿态与目标跟踪）静态资产轻量化导出脚本

红线规则：
1. 全程只读访问 E:\\代码\\计算机视觉实验\\上机7，严禁在源目录写入 / 修改 / 删除任何文件
   （npm script 已带 -B，且脚本内再次强制 PYTHONDONTWRITEBYTECODE=1）。
2. 严禁拷贝 .pth / .pt / .caffemodel / .venv / upstream 等大权重与冗余环境；
   输出目录 public/data/m6-video/ 总大小必须 <= 15 MB。
3. 所有 JSON 内的资源路径均为相对 public 根目录的路径（如 data/m6-video/flow/pair0_a.jpg）。
4. 幂等：重复运行会覆盖同名输出文件，不会污染源目录。

数据来源：仅使用官方参考产物（reference/）与标准运行存档（练习1~3_结果存档/结果目录副本/），
不依赖任何个人实验报告文本。
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import cv2
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LAB7_ROOT = Path(r"E:\代码\计算机视觉实验\上机7")
CODE_ROOT = LAB7_ROOT / "第7次上机实验代码" / "第7次上机实验代码"
OUT_ROOT = PROJECT_ROOT / "public" / "data" / "m6-video"
URL_PREFIX = "data/m6-video"

WARNINGS: list[str] = []
NOTES: list[str] = []
EXPORTED: list[str] = []

# ---------------------------------------------------------------------
# 骨架定义
# ---------------------------------------------------------------------
COCO17_NAMES = [
    "鼻子", "左眼", "右眼", "左耳", "右耳",
    "左肩", "右肩", "左肘", "右肘", "左腕", "右腕",
    "左髋", "右髋", "左膝", "右膝", "左踝", "右踝",
]

COCO17_EDGES = [
    [0, 1], [0, 2], [1, 3], [2, 4],
    [5, 6], [5, 7], [7, 9], [6, 8], [8, 10],
    [5, 11], [6, 12], [11, 12],
    [11, 13], [13, 15], [12, 14], [14, 16],
]

# 本次上机 OpenPose 输出的 25 点布局（由官方 reference JSON 与 AlphaPose COCO-17 结果交叉核验得出）：
# 0 鼻子 / 1 颈部 / 2-4 右臂(肩肘腕) / 5-7 左臂 / 8 骨盆中心 / 9-11 右腿(髋膝踝) / 12-14 左腿 /
# 15-18 眼耳(右眼/左眼/右耳/左耳) / 19-21 左脚(大趾/小趾/脚跟) / 22-24 右脚(大趾/小趾/脚跟)
BODY25_NAMES = [
    "鼻子", "颈部", "右肩", "右肘", "右腕",
    "左肩", "左肘", "左腕", "骨盆中心",
    "右髋", "右膝", "右踝", "左髋", "左膝", "左踝",
    "右眼", "左眼", "右耳", "左耳",
    "左脚大趾", "左脚小趾", "左脚跟", "右脚大趾", "右脚小趾", "右脚跟",
]

BODY25_EDGES = [
    [0, 1], [1, 2], [2, 3], [3, 4], [1, 5], [5, 6], [6, 7],
    [1, 8], [8, 9], [9, 10], [10, 11], [8, 12], [12, 13], [13, 14],
    [0, 15], [0, 16], [15, 17], [16, 18],
    [14, 19], [14, 20], [14, 21], [19, 20],
    [11, 22], [11, 23], [11, 24], [22, 23],
]

BODY25_LEFT_FOOT = (19, 20, 21)
BODY25_RIGHT_FOOT = (22, 23, 24)


# ---------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------
def warn(msg: str) -> None:
    WARNINGS.append(msg)
    print(f"[export_lab7][警告] {msg}")


def note(msg: str) -> None:
    """数据特征提示（非错误），例如官方关键点略微超出图像边界"""
    NOTES.append(msg)
    print(f"[export_lab7][提示] {msg}")


def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def rel_url(path: Path) -> str:
    """把 public 下的绝对路径转换为前端可用的相对 URL"""
    return path.relative_to(PROJECT_ROOT / "public").as_posix()


def write_json(dst: Path, payload: Any, compact: bool = True) -> None:
    ensure_dir(dst.parent)
    text = (
        json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        if compact
        else json.dumps(payload, ensure_ascii=False, indent=2)
    )
    dst.write_text(text, encoding="utf-8")
    EXPORTED.append(rel_url(dst))


def read_json(path: Path) -> Any | None:
    if not path.exists():
        warn(f"缺失 JSON: {path}")
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception as exc:  # noqa: BLE001
        warn(f"JSON 解析失败 {path}: {exc}")
        return None


def copy_file(src: Path, dst: Path) -> bool:
    if not src.exists():
        warn(f"缺失文件: {src}")
        return False
    ensure_dir(dst.parent)
    shutil.copyfile(src, dst)
    EXPORTED.append(rel_url(dst))
    return True


def save_resized(
    src: Path,
    dst: Path,
    max_width: int | None = None,
    max_side: int | None = None,
    jpeg_quality: int = 86,
) -> tuple[int, int] | None:
    """只读读取源图并按约束等比缩放写入目标路径，返回输出尺寸 (w, h)"""
    if not src.exists():
        warn(f"缺失图像: {src}")
        return None
    ensure_dir(dst.parent)
    with Image.open(src) as im:
        orig_w, orig_h = im.size
        scale = 1.0
        if max_width is not None:
            scale = min(scale, max_width / orig_w)
        if max_side is not None:
            scale = min(scale, max_side / max(orig_w, orig_h))
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))
        out = im.resize((new_w, new_h), Image.Resampling.LANCZOS) if scale < 1.0 else im.copy()
        if out.mode != "RGB":
            out = out.convert("RGB")
        out.save(dst, format="JPEG", quality=jpeg_quality, optimize=True)
    EXPORTED.append(rel_url(dst))
    return new_w, new_h


def save_bgr(img_bgr: np.ndarray, dst: Path, jpeg_quality: int = 88) -> None:
    ensure_dir(dst.parent)
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    Image.fromarray(rgb).save(dst, format="JPEG", quality=jpeg_quality, optimize=True)
    EXPORTED.append(rel_url(dst))


def probe_video(path: Path) -> dict[str, Any] | None:
    """读取视频元信息并自检是否为浏览器可播放的 H.264（avc1）编码"""
    if not path.exists():
        warn(f"缺失视频: {path}")
        return None
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        warn(f"无法打开视频: {path}")
        return None
    fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
    fourcc = "".join(chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00").lower()
    info = {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": round(float(cap.get(cv2.CAP_PROP_FPS) or 0.0), 3),
        "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "fourcc": fourcc,
    }
    cap.release()
    raw = path.read_bytes()
    info["isH264"] = (b"avc1" in raw) and fourcc in {"h264", "avc1"}
    info["sizeBytes"] = len(raw)
    return info


def read_video_frames(path: Path, indices: list[int]) -> dict[int, np.ndarray]:
    """顺序解码并按需保留指定帧（避免随机 seek 带来的顺序错乱）"""
    wanted = set(indices)
    out: dict[int, np.ndarray] = {}
    if not wanted or not path.exists():
        return out
    cap = cv2.VideoCapture(str(path))
    idx = 0
    last = max(wanted)
    try:
        while idx <= last:
            ok, frame = cap.read()
            if not ok:
                break
            if idx in wanted:
                out[idx] = frame
            idx += 1
    finally:
        cap.release()
    missing = sorted(wanted - set(out))
    if missing:
        warn(f"{path.name} 缺少帧索引 {missing}")
    return out


def resize_to_width(img_bgr: np.ndarray, width: int) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    if w == width:
        return img_bgr
    height = max(1, int(round(h * width / w)))
    interp = cv2.INTER_AREA if width < w else cv2.INTER_LINEAR
    return cv2.resize(img_bgr, (width, height), interpolation=interp)


def fmt_bytes(n: int) -> str:
    return f"{n / (1024 * 1024):.2f} MB"


# ---------------------------------------------------------------------
# 1. 姿态对比资产
# ---------------------------------------------------------------------
POSE_SAMPLES: list[dict[str, Any]] = [
    {
        "id": "person-1",
        "label": "person-1（网页上传运行）",
        "image": CODE_ROOT / "01_alphapose" / "images" / "person-1.jpg",
        "dst_name": "person-1.jpg",
        "alpha_json": LAB7_ROOT
        / "练习1_AlphaPose_结果存档"
        / "结果目录副本"
        / "20261203-190337-2a2b83_person-1"
        / "keypoints.json",
        "alpha_image_key": "person-1.jpg",
        "open_json": LAB7_ROOT
        / "练习2_OpenPose_结果存档"
        / "结果目录副本"
        / "20261203-195817-4e3597_person-1_web"
        / "keypoints"
        / "person-1_keypoints.json",
    },
    {
        "id": "person-2",
        "label": "person-2（笔记本运行）",
        "image": CODE_ROOT / "01_alphapose" / "images" / "person-2.jpg",
        "dst_name": "person-2.jpg",
        "alpha_json": LAB7_ROOT
        / "练习1_AlphaPose_结果存档"
        / "结果目录副本"
        / "20261203-190437-5a8ddb_person-2"
        / "keypoints.json",
        "alpha_image_key": "person-2.jpg",
        "open_json": LAB7_ROOT
        / "练习2_OpenPose_结果存档"
        / "结果目录副本"
        / "20261203-194039-297520_person-2_notebook"
        / "keypoints"
        / "person-2_keypoints.json",
    },
    {
        "id": "pose-f100",
        "label": "pose.mp4 第 100 帧（双模型视频关键帧）",
        "video": CODE_ROOT / "01_alphapose" / "images" / "pose.mp4",
        "video_frame": 100,
        "dst_name": "pose_f100.jpg",
        "target_width": 640,
        "alpha_video_json": CODE_ROOT / "01_alphapose" / "reference" / "video_keypoints.json",
        "open_json": CODE_ROOT
        / "02_openpose"
        / "reference"
        / "video_json"
        / "pose_000000000100_keypoints.json",
    },
    {
        "id": "pose-f150",
        "label": "pose.mp4 第 150 帧（双模型视频关键帧）",
        "video": CODE_ROOT / "01_alphapose" / "images" / "pose.mp4",
        "video_frame": 150,
        "dst_name": "pose_f150.jpg",
        "target_width": 640,
        "alpha_video_json": CODE_ROOT / "01_alphapose" / "reference" / "video_keypoints.json",
        "open_json": CODE_ROOT
        / "02_openpose"
        / "reference"
        / "video_json"
        / "pose_000000000150_keypoints.json",
    },
]


def _round_kp(pt: list[float] | tuple[float, float, float]) -> list[float]:
    return [round(float(pt[0]), 1), round(float(pt[1]), 1), round(float(pt[2]), 3)]


def _score_sum(kps: list[list[float]]) -> float:
    return float(sum(k[2] for k in kps))


def export_pose() -> None:
    out_dir = ensure_dir(OUT_ROOT / "pose")
    samples: list[dict[str, Any]] = []

    for spec in POSE_SAMPLES:
        dst_img = out_dir / spec["dst_name"]

        if "video" in spec:
            # 视频关键帧样例：从 pose.mp4 抽帧并等比缩放，关键点同步按缩放比例换算
            frame_idx = int(spec["video_frame"])
            frames = read_video_frames(spec["video"], [frame_idx])
            frame = frames.get(frame_idx)
            if frame is None:
                warn(f"姿态样例抽帧失败: {spec['video'].name} 第 {frame_idx} 帧")
                continue
            src_h, src_w = frame.shape[:2]
            tw = int(spec.get("target_width", 640))
            th = max(1, int(round(src_h * tw / src_w)))
            resized = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA)
            save_bgr(resized, dst_img, jpeg_quality=88)
            width, height = tw, th
            sx, sy = tw / src_w, th / src_h
        else:
            img_src: Path = spec["image"]
            if not img_src.exists():
                warn(f"姿态样例缺图: {img_src}")
                continue
            copy_file(img_src, dst_img)
            with Image.open(img_src) as im:
                width, height = im.size
            sx = sy = 1.0

        # ---- AlphaPose（Top-Down，COCO-17）----
        alpha_people: list[dict[str, Any]] = []
        if "alpha_video_json" in spec:
            alpha_raw = read_json(spec["alpha_video_json"])
            entry = None
            if isinstance(alpha_raw, list) and alpha_raw:
                entry = next(
                    (e for e in alpha_raw if int(e.get("frame", -1)) == int(spec["video_frame"])),
                    None,
                )
            if entry is None:
                warn(f"{spec['id']} AlphaPose 视频关键点缺少第 {spec['video_frame']} 帧")
            else:
                for person in entry.get("people", []):
                    kps = person.get("keypoints", [])
                    if len(kps) != 17:
                        warn(f"{spec['id']} AlphaPose 关键点数量异常: {len(kps)}")
                        continue
                    bbox_raw = person.get("bbox", [0, 0, 0, 0])
                    bbox = [
                        round(float(bbox_raw[0]) * sx, 1),
                        round(float(bbox_raw[1]) * sy, 1),
                        round(float(bbox_raw[2]) * sx, 1),
                        round(float(bbox_raw[3]) * sy, 1),
                    ]
                    alpha_people.append(
                        {
                            "bbox": bbox,
                            "detectorScore": round(float(person.get("detector_score", 0.0)), 4),
                            "keypoints": [
                                _round_kp([k[0] * sx, k[1] * sy, k[2]]) for k in kps
                            ],
                        }
                    )
        else:
            alpha_raw = read_json(spec["alpha_json"])
            if isinstance(alpha_raw, list) and alpha_raw:
                entry = next(
                    (e for e in alpha_raw if e.get("image") == spec["alpha_image_key"]),
                    alpha_raw[0],
                )
                if entry.get("image") != spec["alpha_image_key"]:
                    warn(
                        f"AlphaPose 结果未找到 {spec['alpha_image_key']}，回退使用首条记录 {entry.get('image')}"
                    )
                for person in entry.get("people", []):
                    kps = person.get("keypoints", [])
                    if len(kps) != 17:
                        warn(f"{spec['id']} AlphaPose 关键点数量异常: {len(kps)}")
                        continue
                    bbox = [round(float(v), 1) for v in person.get("bbox", [0, 0, 0, 0])]
                    alpha_people.append(
                        {
                            "bbox": bbox,
                            "detectorScore": round(float(person.get("detector_score", 0.0)), 4),
                            "keypoints": [_round_kp(k) for k in kps],
                        }
                    )
            else:
                warn(f"{spec['id']} AlphaPose 结果为空: {spec['alpha_json']}")

        # ---- OpenPose（Bottom-Up，25 点）----
        open_people: list[dict[str, Any]] = []
        open_raw = read_json(spec["open_json"])
        if isinstance(open_raw, dict):
            for person in open_raw.get("people", []):
                flat = person.get("pose_keypoints_2d", [])
                if len(flat) != 75:
                    warn(f"{spec['id']} OpenPose 关键点维度异常: {len(flat)}")
                    continue
                kps = [
                    [float(flat[i]) * sx, float(flat[i + 1]) * sy, float(flat[i + 2])]
                    for i in range(0, 75, 3)
                ]
                open_people.append({"keypoints": [_round_kp(k) for k in kps]})
        else:
            warn(f"{spec['id']} OpenPose 结果为空: {spec['open_json']}")

        # ---- 越界自检（坐标必须落在图像像素空间内）----
        for tag, people in (("AlphaPose", alpha_people), ("OpenPose", open_people)):
            for pi, person in enumerate(people):
                for ki, (x, y, s) in enumerate(person["keypoints"]):
                    if s <= 0.01:
                        continue
                    if x < -2 or y < -2 or x > width + 2 or y > height + 2:
                        note(
                            f"{spec['id']} {tag} 第 {pi} 人关键点 {ki} 略超出图像边界: "
                            f"({x}, {y}) / 图像 {width}x{height}"
                        )

        # ---- 推荐局部对比焦点：优先脚部（25 点含足部细节）----
        focus_spot = _compute_focus_spot(alpha_people, open_people, width, height)

        samples.append(
            {
                "id": spec["id"],
                "label": spec["label"],
                "imageUrl": rel_url(dst_img),
                "width": width,
                "height": height,
                "focusSpot": focus_spot,
                "alphaPose": alpha_people,
                "openPose": open_people,
            }
        )

    write_json(
        OUT_ROOT / "pose_compare.json",
        {
            "note": (
                "OpenPose 输出为 25 点布局：0 鼻子 / 1 颈部 / 2-4 右臂 / 5-7 左臂 / 8 骨盆中心 / "
                "9-11 右腿 / 12-14 左腿 / 15-18 眼耳 / 19-21 左脚（大趾·小趾·脚跟）/ 22-24 右脚；"
                "该布局已与 AlphaPose COCO-17 结果逐点交叉核验。"
                "样例说明：person-1 / person-2 为两张静态输入图（其像素内容与 COCO val2014 #192 / #241 相同，"
                "故不再重复收录），pose-f100 / pose-f150 为 pose.mp4 的双模型视频关键帧（关键点已按 640×360 缩放换算）。"
            ),
            "coco17Names": COCO17_NAMES,
            "coco17Edges": COCO17_EDGES,
            "body25Names": BODY25_NAMES,
            "body25Edges": BODY25_EDGES,
            "samples": samples,
        },
    )


def _compute_focus_spot(
    alpha_people: list[dict[str, Any]],
    open_people: list[dict[str, Any]],
    width: int,
    height: int,
) -> dict[str, Any]:
    """与前端默认人物（alphaPose[0]）对齐，找出对应 OpenPose 人物并给出脚部焦点"""
    shared_pairs = (
        (0, 0), (5, 5), (6, 2), (7, 6), (8, 3), (9, 7), (10, 4),
        (11, 12), (12, 9), (13, 13), (14, 10), (15, 14), (16, 11),
    )

    ap = alpha_people[0] if alpha_people else None
    op: dict[str, Any] | None = None
    if ap is not None and open_people:
        best_dist = float("inf")
        for cand in open_people:
            dists = [
                float(np.hypot(ap["keypoints"][ci][0] - cand["keypoints"][bi][0],
                               ap["keypoints"][ci][1] - cand["keypoints"][bi][1]))
                for ci, bi in shared_pairs
                if ap["keypoints"][ci][2] > 0.1 and cand["keypoints"][bi][2] > 0.1
            ]
            if len(dists) >= 3:
                med = float(np.median(dists))
                if med < best_dist:
                    best_dist = med
                    op = cand
    if op is None and open_people:
        op = max(open_people, key=lambda p: _score_sum(p["keypoints"]))

    # 1) OpenPose 足部 6 点
    if op is not None:
        feet = [
            op["keypoints"][i]
            for i in (*BODY25_LEFT_FOOT, *BODY25_RIGHT_FOOT)
            if op["keypoints"][i][2] > 0.15
        ]
        if len(feet) >= 2:
            fx = float(np.mean([p[0] for p in feet]))
            fy = float(np.mean([p[1] for p in feet]))
            return {
                "x": round(fx / width, 3),
                "y": round(fy / height, 3),
                "note": (
                    "脚部区域：AlphaPose COCO-17 仅有左右脚踝 2 点，"
                    "OpenPose 25 点额外给出大趾 / 小趾 / 脚跟共 6 个足部点"
                ),
            }

    # 2) AlphaPose 脚踝
    if ap is not None:
        ankles = [ap["keypoints"][i] for i in (15, 16) if ap["keypoints"][i][2] > 0.15]
        if ankles:
            fx = float(np.mean([p[0] for p in ankles]))
            fy = float(np.mean([p[1] for p in ankles]))
            return {
                "x": round(fx / width, 3),
                "y": round(fy / height, 3),
                "note": "脚踝区域：OpenPose 未检出足部点，仅能对比脚踝定位差异",
            }

    # 3) 兜底：主目标检测框中心
    if ap is not None:
        x1, y1, x2, y2 = ap["bbox"]
        return {
            "x": round(((x1 + x2) / 2) / width, 3),
            "y": round(((y1 + y2) / 2) / height, 3),
            "note": "躯干中心区域：两模型均未给出足部点",
        }

    return {"x": 0.5, "y": 0.5, "note": "图像中心（未检出人体）"}


# ---------------------------------------------------------------------
# 2. 光流与相邻帧资产
# ---------------------------------------------------------------------
FLOW_PAIR_FRAMES = [(180, 181), (320, 321), (480, 481)]
FLOW_PAIR_SIZE = (384, 216)
FLOW_KEYFRAMES = [("flow_0001.jpg", 0), ("flow_0200.jpg", 199), ("flow_0500.jpg", 499)]


def export_flow() -> None:
    out_dir = ensure_dir(OUT_ROOT / "flow")
    src_video = CODE_ROOT / "04_optical_flow" / "images" / "vtest.mp4"
    src_info = probe_video(src_video)
    if src_info is None:
        warn("光流帧对抽取失败：vtest.mp4 不可用")
        return

    needed = sorted({i for pair in FLOW_PAIR_FRAMES for i in pair})
    frames = read_video_frames(src_video, needed)

    pairs: list[dict[str, Any]] = []
    for pi, (fa, fb) in enumerate(FLOW_PAIR_FRAMES):
        entry: dict[str, Any] = {
            "id": f"pair{pi}",
            "frameA": fa,
            "frameB": fb,
            "width": FLOW_PAIR_SIZE[0],
            "height": FLOW_PAIR_SIZE[1],
        }
        for tag, fidx in (("a", fa), ("b", fb)):
            frame = frames.get(fidx)
            if frame is None:
                warn(f"光流帧对 pair{pi} 缺少帧 {fidx}")
                continue
            resized = cv2.resize(frame, FLOW_PAIR_SIZE, interpolation=cv2.INTER_AREA)
            dst = out_dir / f"pair{pi}_{tag}.jpg"
            save_bgr(resized, dst)
            entry[f"url{tag.upper()}"] = rel_url(dst)
        pairs.append(entry)

    # L3 稠密光流参考资产
    dense_src = CODE_ROOT / "04_optical_flow" / "reference" / "optical_flow_h264.mp4"
    dense_info = probe_video(dense_src)
    dense_url = None
    if dense_info is not None:
        dense_dst = out_dir / "optical_flow_h264.mp4"
        copy_file(dense_src, dense_dst)
        dense_url = rel_url(dense_dst)
        if not dense_info["isH264"]:
            warn("optical_flow_h264.mp4 非 H.264 编码，浏览器可能无法播放")

    keyframes: list[dict[str, Any]] = []
    for name, flow_frame_idx in FLOW_KEYFRAMES:
        src = CODE_ROOT / "04_optical_flow" / "reference" / name
        if not src.exists():
            warn(f"缺失光流关键帧: {src}")
            continue
        dst = out_dir / name
        copy_file(src, dst)
        with Image.open(src) as im:
            w, h = im.size
        keyframes.append({"frame": flow_frame_idx, "url": rel_url(dst), "width": w, "height": h})

    write_json(
        OUT_ROOT / "optical_flow.json",
        {
            "note": (
                "pairs 为 vtest.mp4 的真实相邻帧（等比缩放到 384×216），供前端纯 TS Lucas-Kanade 实时求解；"
                "keyframes 的 frame 为稠密光流输出视频的 0 起始帧号（源文件名为 1 起始编号）。"
            ),
            "source": {
                "video": "vtest.mp4",
                "width": src_info["width"],
                "height": src_info["height"],
                "fps": src_info["fps"],
                "frames": src_info["frames"],
                "codec": src_info["fourcc"],
            },
            "pairs": pairs,
            "denseVideoUrl": dense_url,
            "denseVideo": dense_info,
            "keyframes": keyframes,
            "algorithm": "Farnebäck 稠密光流（官方 notebook 参数：pyr_scale=0.5, levels=3, winsize=15）",
        },
    )


# ---------------------------------------------------------------------
# 3. I3D 视频动作识别资产
# ---------------------------------------------------------------------
I3D_VIDEOS: list[dict[str, Any]] = [
    {
        "id": "archery",
        "label": "archery.mp4（射箭）",
        "src": CODE_ROOT / "03_i3d" / "images" / "archery.mp4",
        "pred_json": CODE_ROOT / "03_i3d" / "reference" / "archery.json",
        "pred_key": "top5",
        "is_ood": False,
        "note": "Top-1 命中 Kinetics-400 词表内的 archery，概率 100%，属于分布内样本。",
    },
    {
        "id": "basketball",
        "label": "basketball.mp4（投篮）",
        "src": CODE_ROOT / "03_i3d" / "images" / "basketball.mp4",
        "pred_json": LAB7_ROOT
        / "练习3_I3D_结果存档"
        / "结果目录副本"
        / "20261203-201059-d3c82a_basketball_web"
        / "predictions.json",
        "pred_key": None,
        "is_ood": False,
        "note": "Top-1 为 shooting basketball（69.1%），词表内命中，但与 dodgeball 等球类动作存在混淆。",
    },
    {
        "id": "pose",
        "label": "pose.mp4（街头多人互动 · 词表外）",
        "src": CODE_ROOT / "01_alphapose" / "images" / "pose.mp4",
        "pred_json": LAB7_ROOT
        / "练习3_I3D_结果存档"
        / "结果目录副本"
        / "20261203-201136-60e448_pose_upload_web"
        / "predictions.json",
        "pred_key": None,
        "is_ood": True,
        "note": (
            "分布外（OOD）误判案例：该视频为街头多人互动场景，画面动作不在 Kinetics-400 的 400 类词表内，"
            "模型只能在词表内寻找最相近类别，因此把动作误判为 playing bagpipes（40.6%）与 tai chi（30.4%）；"
            "Top-5 概率合计不足 90%，分布明显分散，是典型的词表外输入特征。"
        ),
    },
]


def export_i3d() -> None:
    out_dir = ensure_dir(OUT_ROOT / "i3d")
    videos: list[dict[str, Any]] = []

    for spec in I3D_VIDEOS:
        src: Path = spec["src"]
        info = probe_video(src)
        if info is None:
            continue
        if not info["isH264"]:
            warn(f"{src.name} 非 H.264 编码，浏览器可能无法播放")
        dst = out_dir / src.name
        copy_file(src, dst)

        # 均匀抽取 5 张时序关键帧（宽 192px）
        n = max(1, info["frames"])
        thumb_idx = [int(round(i * (n - 1) / 4)) for i in range(5)]
        frames = read_video_frames(src, thumb_idx)
        thumbs: list[dict[str, Any]] = []
        for ti, fidx in enumerate(thumb_idx):
            frame = frames.get(fidx)
            if frame is None:
                warn(f"{src.name} 缩略帧 {fidx} 抽取失败")
                continue
            thumb = resize_to_width(frame, 192)
            t_dst = out_dir / f"{spec['id']}_f{ti}.jpg"
            save_bgr(thumb, t_dst, jpeg_quality=84)
            thumbs.append({"index": ti, "frame": fidx, "url": rel_url(t_dst)})

        # 预测结果
        raw = read_json(spec["pred_json"])
        top5: list[dict[str, Any]] = []
        if isinstance(raw, dict) and spec["pred_key"]:
            top5 = [
                {"label": str(item["label"]), "probability": round(float(item["probability"]), 6)}
                for item in raw.get(spec["pred_key"], [])
            ]
        elif isinstance(raw, list):
            top5 = [
                {"label": str(item["label"]), "probability": round(float(item["probability"]), 6)}
                for item in raw
            ]
        if not top5:
            warn(f"{spec['id']} 未取到 Top-5 预测结果: {spec['pred_json']}")

        videos.append(
            {
                "id": spec["id"],
                "label": spec["label"],
                "videoUrl": rel_url(dst),
                "width": info["width"],
                "height": info["height"],
                "fps": info["fps"],
                "frames": info["frames"],
                "codec": info["fourcc"],
                "thumbs": thumbs,
                "top5": top5,
                "top5Sum": round(float(sum(item["probability"] for item in top5)), 4),
                "isOodCase": bool(spec["is_ood"]),
                "note": spec["note"],
            }
        )

    write_json(
        OUT_ROOT / "i3d_actions.json",
        {
            "model": "Inception-I3D RGB Kinetics-400",
            "sampling": "取视频前 10 秒，均匀采样 3 个 64 帧窗口，短片重复末帧补齐后对 softmax 概率取平均",
            "videos": videos,
        },
    )


# ---------------------------------------------------------------------
# 4. 人体关节点卡尔曼去抖资产
# ---------------------------------------------------------------------
KALMAN_KEYFRAMES = [("comparison_0000.jpg", 0), ("comparison_0050.jpg", 50), ("comparison_0100.jpg", 100), ("comparison_0200.jpg", 200)]


def export_kalman() -> None:
    out_dir = ensure_dir(OUT_ROOT / "kalman")
    csv_path = CODE_ROOT / "06_body_joint_kalman" / "reference" / "joint_trajectories.csv"
    if not csv_path.exists():
        warn(f"缺失关节轨迹 CSV: {csv_path}")
        return

    src_video = CODE_ROOT / "06_body_joint_kalman" / "images" / "pose.mp4"
    vinfo = probe_video(src_video)
    if vinfo is None:
        warn("卡尔曼资产缺少 pose.mp4，无法确定坐标系尺寸")
        return

    frames_map: dict[int, dict[int, list[float]]] = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            frame = int(row["frame"])
            joint = int(row["joint"])
            frames_map.setdefault(frame, {})[joint] = [
                round(float(row["raw_x"]), 2),
                round(float(row["raw_y"]), 2),
                round(float(row["confidence"]), 4),
                1 if int(row["measurement_available"]) else 0,
                round(float(row["filtered_x"]), 1),
                round(float(row["filtered_y"]), 1),
            ]

    total_frames = max(frames_map) + 1
    frames: list[list[list[float]]] = []
    for fi in range(total_frames):
        joints = frames_map.get(fi, {})
        if len(joints) != 17:
            warn(f"卡尔曼第 {fi} 帧关节数量异常: {len(joints)}")
        frames.append([joints.get(j, [0.0, 0.0, 0.0, 0, 0.0, 0.0]) for j in range(17)])

    keyframe_urls: list[dict[str, Any]] = []
    for name, frame_idx in KALMAN_KEYFRAMES:
        src = CODE_ROOT / "06_body_joint_kalman" / "reference" / name
        if not src.exists():
            warn(f"缺失卡尔曼对比关键帧: {src}")
            continue
        dst = out_dir / name
        size = save_resized(src, dst, max_width=480, jpeg_quality=84)
        if size is None:
            continue
        keyframe_urls.append({"frame": frame_idx, "url": rel_url(dst), "width": size[0], "height": size[1]})

    write_json(
        OUT_ROOT / "body_joint_kalman.json",
        {
            "note": (
                "关节顺序为 COCO-17；每帧每关节为 [rawX, rawY, conf, available, refFiltX, refFiltY]，"
                "available=0 表示该帧观测被丢弃（低置信），此时官方参考滤波值 refFilt 为 0。"
            ),
            "width": vinfo["width"],
            "height": vinfo["height"],
            "fps": vinfo["fps"],
            "jointNames": COCO17_NAMES,
            "edges": COCO17_EDGES,
            "keyframeUrls": keyframe_urls,
            "frames": frames,
        },
    )


# ---------------------------------------------------------------------
# 5. YOLOv5 + DeepSORT 多目标跟踪资产
# ---------------------------------------------------------------------
MOT_KEYFRAMES = [("frame_0001.jpg", 0), ("frame_0200.jpg", 199), ("frame_0500.jpg", 499)]
MOT_FRAME_STRIDE_FALLBACK = 5


def ensure_browser_video(src: Path, dst: Path) -> dict[str, Any]:
    """
    保证输出视频可被浏览器 <video> 播放：
    1) 源视频已是 H.264（avc1）→ 直接拷贝；
    2) 否则尝试 ffmpeg 转码为 H.264；
    3) 仍不可用 → 抽取每 5 帧一张 JPG 序列兜底。
    返回 {"videoUrl": str|None, "frameSequenceUrls": [...], "mode": str}
    """
    info = probe_video(src)
    if info is None:
        return {"videoUrl": None, "frameSequenceUrls": [], "mode": "missing"}

    if info["isH264"]:
        copy_file(src, dst)
        return {"videoUrl": rel_url(dst), "frameSequenceUrls": [], "mode": "copy-h264"}

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        ensure_dir(dst.parent)
        cmd = [
            ffmpeg, "-y", "-loglevel", "error", "-i", str(src),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            "-an", str(dst),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0 and dst.exists():
            EXPORTED.append(rel_url(dst))
            return {"videoUrl": rel_url(dst), "frameSequenceUrls": [], "mode": "ffmpeg-h264"}
        warn(f"ffmpeg 转码失败，回退为帧序列: {res.stderr[:200]}")
    else:
        warn("未找到 ffmpeg，且源视频非 H.264，回退为 JPG 帧序列")

    # 兜底：每 5 帧一张轻量化 JPG
    seq_dir = ensure_dir(dst.parent / "frames")
    cap = cv2.VideoCapture(str(src))
    urls: list[str] = []
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % MOT_FRAME_STRIDE_FALLBACK == 0:
                small = resize_to_width(frame, 480)
                f_dst = seq_dir / f"seq_{idx:04d}.jpg"
                save_bgr(small, f_dst, jpeg_quality=80)
                urls.append(rel_url(f_dst))
            idx += 1
    finally:
        cap.release()
    return {"videoUrl": None, "frameSequenceUrls": urls, "mode": "jpg-sequence"}


def export_mot() -> None:
    out_dir = ensure_dir(OUT_ROOT / "mot")
    csv_path = CODE_ROOT / "07_yolov5_deepsort" / "reference" / "tracks.csv"
    src_video = CODE_ROOT / "07_yolov5_deepsort" / "images" / "vtest.mp4"
    if not csv_path.exists():
        warn(f"缺失轨迹 CSV: {csv_path}")
        return

    vinfo = probe_video(src_video)
    if vinfo is None:
        warn("MOT 资产缺少 vtest.mp4，无法确定坐标系尺寸")
        return

    video_result = ensure_browser_video(src_video, out_dir / "vtest_mot.mp4")

    # 源 CSV 的 frame 为 1 起始编号（已与官方渲染帧交叉核验：CSV frame = 视频帧索引 + 1）
    frames_dict: dict[str, list[list[float]]] = {}
    per_track: dict[int, list[tuple[int, float, float]]] = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            frame_idx = int(row["frame"]) - 1
            if frame_idx < 0:
                continue
            tid = int(row["track_id"])
            x1, y1, x2, y2 = (
                float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])
            )
            frames_dict.setdefault(str(frame_idx), []).append([tid, x1, y1, x2, y2])
            per_track.setdefault(tid, []).append((frame_idx, (x1 + x2) / 2, (y1 + y2) / 2))

    tracks_summary: list[dict[str, Any]] = []
    for tid in sorted(per_track):
        pts = sorted(per_track[tid], key=lambda t: t[0])
        speeds: list[float] = []
        for (f0, cx0, cy0), (f1, cx1, cy1) in zip(pts, pts[1:]):
            if f1 - f0 == 1:
                speeds.append(float(np.hypot(cx1 - cx0, cy1 - cy0)))
        tracks_summary.append(
            {
                "trackId": tid,
                "startFrame": pts[0][0],
                "endFrame": pts[-1][0],
                "frameCount": len(pts),
                "avgSpeedPx": round(float(np.mean(speeds)), 2) if speeds else 0.0,
            }
        )

    keyframe_urls: list[dict[str, Any]] = []
    for name, frame_idx in MOT_KEYFRAMES:
        src = CODE_ROOT / "07_yolov5_deepsort" / "reference" / name
        if not src.exists():
            warn(f"缺失 MOT 关键帧: {src}")
            continue
        dst = out_dir / name
        copy_file(src, dst)
        with Image.open(src) as im:
            w, h = im.size
        keyframe_urls.append({"frame": frame_idx, "url": rel_url(dst), "width": w, "height": h})

    write_json(
        OUT_ROOT / "deepsort_tracks.json",
        {
            "note": (
                "frames 的键为 0 起始的视频帧索引（源 CSV 的 frame 为 1 起始编号，已换算：视频帧索引 = CSV frame - 1）；"
                "每条记录为 [trackId, x1, y1, x2, y2]，坐标为 vtest 原始 768×576 像素空间，"
                "部分框会略微超出画面边界（DeepSORT 预测框外推所致）。"
            ),
            "width": vinfo["width"],
            "height": vinfo["height"],
            "fps": vinfo["fps"],
            "totalFrames": vinfo["frames"],
            "videoUrl": video_result["videoUrl"],
            "videoMode": video_result["mode"],
            "frameSequenceUrls": video_result["frameSequenceUrls"],
            "keyframeUrls": keyframe_urls,
            "frames": frames_dict,
            "tracksSummary": tracks_summary,
        },
    )


# ---------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------
def main() -> None:
    print(f"[export_lab7] 只读扫描上机 7 源目录: {LAB7_ROOT}")
    if not CODE_ROOT.exists():
        print(f"[export_lab7][致命] 源目录不存在: {CODE_ROOT}")
        raise SystemExit(1)
    ensure_dir(OUT_ROOT)

    export_pose()
    export_flow()
    export_i3d()
    export_kalman()
    export_mot()

    # ---- 体积与可解析性自检 ----
    total = 0
    json_ok = 0
    json_bad: list[str] = []
    mp4_report: list[str] = []
    for path in sorted(OUT_ROOT.rglob("*")):
        if not path.is_file():
            continue
        total += path.stat().st_size
        if path.suffix.lower() == ".json":
            try:
                json.loads(path.read_text(encoding="utf-8"))
                json_ok += 1
            except Exception as exc:  # noqa: BLE001
                json_bad.append(f"{path.name}: {exc}")
        if path.suffix.lower() == ".mp4":
            info = probe_video(path)
            mp4_report.append(
                f"{path.name}: {info['fourcc'] if info else '?'} "
                f"{'H.264/avc1 可播' if info and info['isH264'] else '非 H.264'} "
                f"{fmt_bytes(path.stat().st_size)}"
            )

    print(f"[export_lab7] 导出文件数: {len(EXPORTED)}")
    print(f"[export_lab7] public/data/m6-video 总大小: {fmt_bytes(total)}（上限 15 MB）")
    print(f"[export_lab7] JSON 可解析: {json_ok} 份" + (f"，失败: {json_bad}" if json_bad else ""))
    for line in mp4_report:
        print(f"[export_lab7] MP4 自检 → {line}")
    if total > 15 * 1024 * 1024:
        warn(f"输出体积 {fmt_bytes(total)} 超过 15 MB 上限")
    if json_bad:
        warn(f"存在无法解析的 JSON: {json_bad}")
    print(f"[export_lab7] 数据特征提示: {len(NOTES)} 条")
    if WARNINGS:
        print(f"[export_lab7] 共 {len(WARNINGS)} 条告警")
    else:
        print("[export_lab7] 无告警")


if __name__ == "__main__":
    main()
