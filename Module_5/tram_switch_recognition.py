"""Поиск пары рельсов на одном кадре трамвая.

Четыре окна, от результата к исходному кадру: пара рельсов, вид сверху,
вырезанная маска зоны и все линии Хафа.
"""

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from srccam.calib import Calib
from srccam.load_calib import CalibReader

ROOT = Path(__file__).resolve().parents[1]
CAM_TO_VR = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
GAUGE_M = 1.54
ZONE_X = (-5.0, 5.0)
ZONE_Y = (5.0, 15.0)


def parse_args():
    parser = argparse.ArgumentParser(description="Рельсы на кадре трамвая, четыре окна")
    parser.add_argument("--video", default=str(ROOT / "data" / "city" / "trm.169.007.avi"))
    parser.add_argument("--calib", default=str(ROOT / "data" / "city" / "leftImage.yml"))
    parser.add_argument("--save", default="", help="Папка для картинок вместо окон")
    return parser.parse_args()


def load_calib(path):
    reader = CalibReader(file_name=str(path), param=["K", "D", "r", "t"])
    return Calib(reader.read())


def as_matrix(value):
    array = np.asarray(value, dtype=object)
    return np.array(
        [[float(np.asarray(item).reshape(-1)[0]) for item in row] for row in array],
        dtype=float,
    )


def as_vec(value):
    return np.array(
        [float(np.asarray(item).reshape(-1)[0]) for item in np.asarray(value, dtype=object).ravel()],
        dtype=float,
    )


def project_point(calib, point):
    rotated = as_matrix(calib.r) @ as_vec(point) - as_vec(calib.t)
    ray = CAM_TO_VR @ rotated
    pixels = as_matrix(calib.K) @ ray
    return float(pixels[0] / pixels[2]), float(pixels[1] / pixels[2])


def reproject_ground(calib, column, row):
    """Пиксель на плоскость земли z = 0. Возвращает x, y в метрах."""
    camera = as_matrix(calib.K)
    direction = np.linalg.inv(camera) @ np.array([column, row, 1.0])
    direction = CAM_TO_VR.T @ direction
    rotation = as_matrix(calib.r).T
    origin = rotation @ as_vec(calib.t)
    step = rotation @ direction
    if abs(step[2]) < 1e-9:
        return None
    scale = -origin[2] / step[2]
    point = origin + scale * step
    return float(point[0]), float(point[1])


def hough_lines(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 0, 500)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 100, minLineLength=200, maxLineGap=10)
    if lines is None:
        return []
    return [line for line in lines]


def draw_hough(frame, lines):
    canvas = frame.copy()
    for line in lines:
        x1, y1, x2, y2 = line[0]
        if x1 == x2:
            continue
        cv2.line(canvas, (x1, y1), (x2, y2), (255, 0, 0), 2)
    return canvas


def ground_segments(calib, lines):
    segments = np.zeros((len(lines), 4), dtype=float)
    for index, line in enumerate(lines):
        x1, y1, x2, y2 = line[0]
        start = reproject_ground(calib, x1, y1)
        end = reproject_ground(calib, x2, y2)
        if start is None or end is None:
            continue
        segments[index, :2] = start
        segments[index, 2:] = end
    return segments


def zone_corners(calib):
    corners = []
    for x_m, y_m in (
        (ZONE_X[0], ZONE_Y[0]),
        (ZONE_X[0], ZONE_Y[1]),
        (ZONE_X[1], ZONE_Y[1]),
        (ZONE_X[1], ZONE_Y[0]),
    ):
        column, row = project_point(calib, (x_m, y_m, 0.0))
        corners.append((int(round(column)), int(round(row))))
    return np.array(corners, dtype=np.int32)


def masked(frame, corners):
    mask = np.zeros(frame.shape, dtype=np.uint8)
    cv2.fillPoly(mask, [corners], (255, 255, 255))
    return cv2.bitwise_and(frame, mask)


def rail_parameters(segments):
    """Смещение и угол каждого отрезка на земле относительно начала координат."""
    parameters = np.zeros((len(segments), 2), dtype=float)
    for index, segment in enumerate(segments):
        angle = np.arctan2(segment[3] - segment[1], segment[2] - segment[0])
        offset = abs(np.cos(angle) * segment[1] - np.sin(angle) * segment[0])
        parameters[index, 0] = offset * np.sign(segment[0])
        parameters[index, 1] = angle
    return parameters


def segment_length(segment):
    return float(np.hypot(segment[2] - segment[0], segment[3] - segment[1]))


def choose_rails(segments):
    """Все пары линий. Берётся та, чьё расстояние на земле ближе всего к колее."""
    parameters = rail_parameters(segments)
    best_error = None
    best = None
    for i in range(len(segments)):
        if segment_length(segments[i]) < 0.05:
            continue
        for j in range(i + 1, len(segments)):
            if segment_length(segments[j]) < 0.05:
                continue
            gap = abs(parameters[i, 0] - parameters[j, 0])
            error = abs(gap - GAUGE_M)
            if best_error is None or error < best_error:
                best_error = error
                best = (i, j, gap)
    if best is None:
        raise SystemExit("Нет пары линий для колеи 1.54 м")
    return best


def draw_rails(frame, lines, first, second):
    canvas = frame.copy()
    for index in (first, second):
        x1, y1, x2, y2 = lines[index][0]
        cv2.line(canvas, (x1, y1), (x2, y2), (0, 0, 255), 3)
    return canvas


def show_image(title, image):
    figure = plt.figure(title)
    figure.canvas.manager.set_window_title(title)
    axis = figure.add_subplot(111)
    axis.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    axis.set_title(title)
    axis.axis("off")
    figure.tight_layout()
    return figure


def show_ground(title, segments, first, second):
    figure = plt.figure(title)
    figure.canvas.manager.set_window_title(title)
    axis = figure.add_subplot(111)
    for index, segment in enumerate(segments):
        chosen = index in (first, second)
        axis.plot(
            (segment[0], segment[2]),
            (segment[1], segment[3]),
            color="crimson" if chosen else "C0",
            linewidth=2.5 if chosen else 1.0,
        )
    width = ZONE_X[1] - ZONE_X[0]
    height = ZONE_Y[1] - ZONE_Y[0]
    rectangle = plt.Rectangle(
        (ZONE_X[0], ZONE_Y[0]), width, height, linewidth=1, edgecolor="r", facecolor="none"
    )
    axis.add_patch(rectangle)
    axis.set_xlim(ZONE_X[0] - 1.0, ZONE_X[1] + 1.0)
    axis.set_ylim(ZONE_Y[0] - 3.0, ZONE_Y[1] + 3.0)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("x, м")
    axis.set_ylabel("y, м")
    axis.set_title(title)
    axis.grid(True)
    figure.tight_layout()
    return figure


def main():
    args = parse_args()
    calib = load_calib(args.calib)
    capture = cv2.VideoCapture(args.video)
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise SystemExit(f"Нет кадра в {args.video}")

    lines = hough_lines(frame)
    if not lines:
        raise SystemExit("Хаф не нашёл линий")
    with_lines = draw_hough(frame, lines)
    segments = ground_segments(calib, lines)
    corners = zone_corners(calib)
    cut = masked(frame, corners)
    first, second, gap = choose_rails(segments)
    marked = draw_rails(frame, lines, first, second)
    print(f"линий {len(lines)}, рельсы {first} и {second}, расстояние {gap:.2f} м")

    figures = [
        show_image("Рельсы", marked),
        show_ground("Вид сверху", segments, first, second),
        show_image("Маска", cut),
        show_image("Линии Хафа", with_lines),
    ]
    if args.save:
        folder = Path(args.save)
        folder.mkdir(parents=True, exist_ok=True)
        for figure in figures:
            name = figure.canvas.manager.get_window_title().replace(" ", "_")
            figure.savefig(folder / f"{name}.png", dpi=120)
        print(f"сохранено в {folder}")
        return
    plt.show()


if __name__ == "__main__":
    main()
