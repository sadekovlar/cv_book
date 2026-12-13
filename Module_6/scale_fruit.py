"""Все боксы YOLO и три столбика самых частых классов на кадре.

Порог уверенности почти нулевой. На кадре остаются только рамки и три
столбика: длина — доля класса среди детекций этого кадра.

    python Module_6/scale_fruit.py --video data/weighing_assistant_2.mp4
    python Module_6/scale_fruit.py --video data/weighing_assistant_3.mp4
"""

from __future__ import annotations

import argparse
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONF = 0.01
BAR_COLORS = (
    (60, 180, 75),
    (40, 140, 255),
    (220, 80, 200),
)


def require_video(path: Path) -> None:
    if path.is_file():
        return
    raise SystemExit("Ролика пока нет: {0}".format(path))


def load_detector(name: str):
    from ultralytics import YOLO

    weights = ROOT / "weights"
    weights.mkdir(exist_ok=True)
    return YOLO(str(weights / name))


def class_color(class_id: int) -> tuple[int, int, int]:
    hue = (class_id * 37) % 180
    color = cv2.cvtColor(np.uint8([[[hue, 200, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return int(color[0]), int(color[1]), int(color[2])


def detections(result):
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []
    found = []
    xyxy = boxes.xyxy.cpu().numpy()
    classes = boxes.cls.cpu().numpy()
    for box, class_id in zip(xyxy, classes):
        found.append((box, int(class_id), result.names[int(class_id)]))
    return found


def top_classes(found, limit=3):
    counts = Counter(name for _box, _class_id, name in found)
    total = sum(counts.values()) or 1
    ranked = counts.most_common(limit)
    return [(name, count / total) for name, count in ranked]


def draw_bars(view, ranked):
    height, width = view.shape[:2]
    max_bar = int(height * 0.34)
    bar_w = max(36, width // 14)
    gap = bar_w
    baseline = height - 36
    left = 16
    for index, (name, share) in enumerate(ranked):
        x = left + index * (bar_w + gap)
        bar_h = max(4, int(max_bar * share))
        color = BAR_COLORS[index % len(BAR_COLORS)]
        top = baseline - bar_h
        cv2.rectangle(view, (x, top), (x + bar_w, baseline), color, -1)
        percent = "{0}%".format(int(round(share * 100)))
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.45
        (text_w, text_h), _ = cv2.getTextSize(percent, font, scale, 1)
        text_x = x + max(2, (bar_w - text_w) // 2)
        text_y = top + max(text_h + 2, (bar_h + text_h) // 2)
        for shift in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            cv2.putText(
                view,
                percent,
                (text_x + shift[0], text_y + shift[1]),
                font,
                scale,
                (0, 0, 0),
                2,
                cv2.LINE_AA,
            )
        cv2.putText(
            view,
            percent,
            (text_x, text_y),
            font,
            scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            view,
            name,
            (x, height - 12),
            font,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )


def draw_frame(frame, found):
    view = frame.copy()
    for box, class_id, _name in found:
        color = class_color(class_id)
        cv2.rectangle(view, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), color, 2)
    draw_bars(view, top_classes(found))
    return view


def run(video: Path, model_name: str, save: str, show: bool) -> None:
    require_video(video)
    capture = cv2.VideoCapture(str(video))
    ok, frame = capture.read()
    if not ok:
        raise SystemExit("Не удалось прочитать кадр: {0}".format(video))
    fps = capture.get(cv2.CAP_PROP_FPS) or 25
    height, width = frame.shape[:2]
    writer = None
    if save:
        writer = cv2.VideoWriter(save, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    model = load_detector(model_name)
    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
    frame_ms = 1000.0 / fps
    if show:
        cv2.namedWindow("scale", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("scale", max(1, int(width * 900 / height)), 900)
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        started = time.perf_counter()
        found = detections(model.predict(frame, conf=CONF, verbose=False)[0])
        view = draw_frame(frame, found)
        if writer is not None:
            writer.write(view)
        if show:
            cv2.imshow("scale", view)
            spent = (time.perf_counter() - started) * 1000
            if cv2.waitKey(max(1, int(frame_ms - spent))) & 0xFF == ord("q"):
                break
    capture.release()
    if writer is not None:
        writer.release()
    if show:
        cv2.destroyAllWindows()
    if save:
        print(save)


def parse_args():
    parser = argparse.ArgumentParser(description="Все боксы и три столбика частых классов")
    parser.add_argument("--video", default=str(ROOT / "data" / "weighing_assistant_2.mp4"))
    parser.add_argument("--model", default="yolo11s.pt")
    parser.add_argument("--save", default="")
    parser.add_argument("--show", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(Path(args.video), args.model, args.save, args.show)
