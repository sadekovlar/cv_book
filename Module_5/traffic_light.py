"""Светофор на втором трамвайном ролике: круг Хафа и цвет сигнала.

Ролик data/city/trm.169.008.avi. Лампа ищется в верхней части кадра
по маскам красного, жёлтого и зелёного. q — выход.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
RANGES = {
    "КРАСНЫЙ": (
        ((0, 100, 100), (10, 255, 255)),
        ((160, 100, 100), (180, 255, 255)),
    ),
    "ЖЁЛТЫЙ": (
        ((15, 150, 150), (35, 255, 255)),
    ),
    "ЗЕЛЁНЫЙ": (
        ((40, 50, 50), (90, 255, 255)),
    ),
}
COLORS = {
    "КРАСНЫЙ": (0, 0, 255),
    "ЖЁЛТЫЙ": (0, 255, 255),
    "ЗЕЛЁНЫЙ": (0, 255, 0),
}


def parse_args():
    parser = argparse.ArgumentParser(description="Сигнал светофора на ролике трамвая")
    parser.add_argument(
        "--video",
        default=str(ROOT / "data" / "city" / "trm.169.008.avi"),
        help="Второй ролик, на нём светофор справа вверху",
    )
    parser.add_argument("--frame", type=int, default=None, help="Один кадр вместо ролика")
    parser.add_argument("--save", default="", help="Куда записать размеченный кадр или видео")
    return parser.parse_args()


def color_mask(hsv, name):
    mask = None
    for lower, upper in RANGES[name]:
        part = cv2.inRange(hsv, np.array(lower), np.array(upper))
        mask = part if mask is None else cv2.bitwise_or(mask, part)
    return mask


def filled(mask, column, row, radius=5):
    height, width = mask.shape[:2]
    total = 0.0
    count = 0
    for dy in range(-radius, radius):
        for dx in range(-radius, radius):
            y = row + dy
            x = column + dx
            if y < 0 or x < 0 or y >= height or x >= width:
                continue
            total += mask[y, x]
            count += 1
    if count == 0:
        return 0.0
    return total / count


def detect(frame):
    """Круги Хафа по цветовым маскам. Возвращает кадр и список сигналов."""
    smooth = cv2.medianBlur(frame, 3)
    hsv = cv2.cvtColor(smooth, cv2.COLOR_BGR2HSV)
    height, width = frame.shape[:2]
    found = []
    for name in ("КРАСНЫЙ", "ЖЁЛТЫЙ", "ЗЕЛЁНЫЙ"):
        mask = color_mask(hsv, name)
        circles = cv2.HoughCircles(
            mask,
            cv2.HOUGH_GRADIENT,
            1,
            40,
            param1=50,
            param2=10,
            minRadius=3,
            maxRadius=18,
        )
        if circles is None:
            continue
        for column, row, radius in circles[0]:
            column, row, radius = int(round(column)), int(round(row)), int(round(radius))
            if column >= width or row >= height or row > height * 0.4:
                continue
            level = 80 if name == "ЗЕЛЁНЫЙ" else 50
            if filled(mask, column, row) < level:
                continue
            found.append((name, column, row, radius))
    return found


def font_file():
    path = Path("/System/Library/Fonts/Supplemental/Arial.ttf")
    return str(path) if path.exists() else None


def draw(frame, found):
    canvas = frame.copy()
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)
    pen = ImageDraw.Draw(image)
    face = font_file()
    font = ImageFont.truetype(face, 18) if face else ImageFont.load_default()
    for name, column, row, radius in found:
        color = COLORS[name]
        rgb_color = (color[2], color[1], color[0])
        pen.ellipse(
            (column - radius - 8, row - radius - 8, column + radius + 8, row + radius + 8),
            outline=rgb_color,
            width=2,
        )
        pen.text((column + radius + 10, row - 10), name, font=font, fill=rgb_color)
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def main():
    args = parse_args()
    capture = cv2.VideoCapture(args.video)
    if not capture.isOpened():
        raise SystemExit(f"Не открывается видео: {args.video}")
    if args.frame is not None:
        capture.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
        ok, frame = capture.read()
        capture.release()
        if not ok:
            raise SystemExit(f"Нет кадра {args.frame}")
        found = detect(frame)
        marked = draw(frame, found)
        print("сигнал:", ", ".join(name for name, *_ in found) or "не найден")
        if args.save:
            Path(args.save).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(args.save, marked)
            print(f"сохранено {args.save}")
        else:
            cv2.imshow("traffic light", marked)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return

    writer = None
    if args.save:
        path = Path(args.save)
        path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        fps = capture.get(cv2.CAP_PROP_FPS) or 25
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    window = not args.save
    counts = {"КРАСНЫЙ": 0, "ЖЁЛТЫЙ": 0, "ЗЕЛЁНЫЙ": 0}
    index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        found = detect(frame)
        marked = draw(frame, found)
        for name, *_ in found:
            counts[name] += 1
        if writer is not None:
            writer.write(marked)
        if window:
            cv2.imshow("traffic light", marked)
            if cv2.waitKey(25) & 0xFF in (ord("q"), ord("Q")):
                break
        index += 1
    capture.release()
    if writer is not None:
        writer.release()
        print(f"сохранено {args.save}, кадров {index}")
    print(
        "срабатывания: "
        + ", ".join(f"{name} {counts[name]}" for name in ("КРАСНЫЙ", "ЖЁЛТЫЙ", "ЗЕЛЁНЫЙ"))
    )
    if window:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
