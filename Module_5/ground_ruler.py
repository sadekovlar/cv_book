"""Линейка на плоскости пола и наклон камеры по точке схода.

На трамвайном ролике высота берётся из калибровки, наклон — из точки схода
рельсов (Кэнни и преобразование Хафа). На своём телефоне высоту измеряют
рулеткой, калибровку камеры берут из первой лабораторной. Клик по точке на
полу показывает дистанцию от камеры до этой точки. Её можно сверить рулеткой.

Дистанция вдоль пола: H / tan(α). H — высота камеры, α — угол между лучом
пикселя и горизонталью. Наклон оптической оси вниз считается по строке
точки схода: atan((cy - v) / fy).
"""

import argparse
import ctypes
import math
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from vanishing_point import FilterLines, GetVanishingPoint

ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Линейка на полу по точке схода и высоте камеры"
    )
    parser.add_argument(
        "--video",
        default=str(ROOT / "data/city/trm.169.007.avi"),
        help="Ролик трамвая или видео с телефона",
    )
    parser.add_argument(
        "--calib",
        default=str(ROOT / "data/city/leftImage.yml"),
        help="YAML с матрицей K. Для трамвая там же лежат r и t",
    )
    parser.add_argument(
        "--height",
        type=float,
        default=None,
        help="Высота камеры над полом, метры. На телефоне измеряется рулеткой",
    )
    parser.add_argument(
        "--frame",
        type=int,
        default=None,
        help="Остановиться на этом кадре (сначала точка схода накапливается)",
    )
    parser.add_argument(
        "--save",
        default="",
        help="Куда сохранить размеченный кадр. Вместе с --frame завершает работу",
    )
    return parser.parse_args()


def read_storage(path):
    storage = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    if not storage.isOpened():
        raise SystemExit(f"Не удалось открыть калибровку: {path}")
    camera = storage.getNode("K").mat()
    distortion = storage.getNode("D").mat()
    rotation = storage.getNode("r").mat()
    translation = storage.getNode("t").mat()
    width = storage.getNode("image_width").real()
    height = storage.getNode("image_height").real()
    storage.release()
    if camera is None:
        raise SystemExit(f"В {path} нет матрицы K")
    size = None
    if width > 0 and height > 0:
        size = (int(width), int(height))
    return {
        "K": np.asarray(camera, dtype=np.float64),
        "D": None if distortion is None else np.asarray(distortion, dtype=np.float64).reshape(-1),
        "r": None if rotation is None else np.asarray(rotation, dtype=np.float64).reshape(3),
        "t": None if translation is None else np.asarray(translation, dtype=np.float64).reshape(3),
        "size": size,
    }


def scale_intrinsics(camera, calibrated_size, frame_size):
    """Приводит K к разрешению ролика, если телефон снимал в другом размере."""
    if calibrated_size is None:
        return camera
    calibrated_w, calibrated_h = calibrated_size
    frame_w, frame_h = frame_size
    if calibrated_w == frame_w and calibrated_h == frame_h:
        return camera
    scaled = camera.copy()
    scaled[0, 0] *= frame_w / calibrated_w
    scaled[0, 2] *= frame_w / calibrated_w
    scaled[1, 1] *= frame_h / calibrated_h
    scaled[1, 2] *= frame_h / calibrated_h
    return scaled


def rotation_matrix(angles):
    """Rz @ Ry @ Rx, углы [крен, тангаж, рыскание] в радианах, как в srccam.Calib."""
    roll, pitch, yaw = angles
    sx, cx = math.sin(roll), math.cos(roll)
    sy, cy = math.sin(pitch), math.cos(pitch)
    sz, cz = math.sin(yaw), math.cos(yaw)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return rz @ ry @ rx


def camera_height(angles, translation):
    """Высота оптического центра над землёй, метры. Земля: Z вверх."""
    center = rotation_matrix(angles) @ translation
    return float(center[2])


def pitch_from_row(row, camera):
    """Положительный угол — оптическая ось смотрит ниже горизонта."""
    return math.atan((camera[1, 2] - row) / camera[1, 1])


def undistort(frame, camera, distortion):
    if distortion is None or np.allclose(distortion, 0):
        return frame, camera
    height, width = frame.shape[:2]
    updated, _ = cv2.getOptimalNewCameraMatrix(
        camera, distortion, (width, height), 0, (width, height)
    )
    fixed = cv2.undistort(frame, camera, distortion, None, updated)
    return fixed, updated


def find_lines(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 1)
    edges = cv2.Canny(blur, 40, 255)
    found = cv2.HoughLinesP(edges, 1, np.pi / 180, 50, 10, 15)
    if found is None:
        return []
    return FilterLines(found)


def mean_distance(point, lines):
    """Среднее расстояние от точки схода до прямых, пиксели."""
    x0, y0 = point
    total = 0.0
    for line in lines:
        slope, intercept = line[4], line[5]
        if abs(slope) > 1e6:
            total += abs(x0 - line[0])
            continue
        perpendicular = -1.0 / slope
        cross = y0 - perpendicular * x0
        if abs(perpendicular - slope) < 1e-9:
            continue
        foot_x = (intercept - cross) / (perpendicular - slope)
        foot_y = slope * foot_x + intercept
        total += math.hypot(foot_x - x0, foot_y - y0)
    return total / max(len(lines), 1)


def accept_vanishing_point(point, lines, camera, width):
    if point is None or len(lines) < 4:
        return False
    column, row = point
    if not math.isfinite(column) or not math.isfinite(row):
        return False
    if row > camera[1, 2] - 5:
        return False
    if abs(column - camera[0, 2]) > 0.25 * width:
        return False
    return mean_distance(point, lines) < 40


class VanishingPoint:
    """Медиана последних точек схода: один неудачный кадр не сдвигает линейку."""

    def __init__(self):
        self._points = deque(maxlen=15)
        self.column = None
        self.row = None

    def update(self, point):
        self._points.append(point)
        columns = sorted(item[0] for item in self._points)
        rows = sorted(item[1] for item in self._points)
        middle = len(columns) // 2
        self.column = columns[middle]
        self.row = rows[middle]

    @property
    def ready(self):
        return self.row is not None


def project_ground(x_m, y_m, pitch, height, camera):
    """Точка пола (x вправо, y вперёд) в пиксель. None, если она за камерой."""
    cosine, sine = math.cos(pitch), math.sin(pitch)
    depth = y_m * cosine + height * sine
    if depth <= 0.05:
        return None
    down = height * cosine - y_m * sine
    column = camera[0, 0] * x_m / depth + camera[0, 2]
    row = camera[1, 1] * down / depth + camera[1, 2]
    return column, row


def ground_distance(column, row, pitch, height, camera):
    """Расстояние по полу от точки под камерой до луча пикселя, метры."""
    right = (column - camera[0, 2]) / camera[0, 0]
    down = (row - camera[1, 2]) / camera[1, 1]
    cosine, sine = math.cos(pitch), math.sin(pitch)
    world_z = -sine - down * cosine
    if world_z >= -1e-4:
        return None
    scale = -height / world_z
    world_x = scale * right
    world_y = scale * (cosine - down * sine)
    return math.hypot(world_x, world_y)


def clip_segment(start, end, width, height):
    if start is None or end is None:
        return None
    inside = cv2.clipLine((0, 0, width, height),
                          (int(round(start[0])), int(round(start[1]))),
                          (int(round(end[0])), int(round(end[1]))))
    if not inside[0]:
        return None
    return inside[1], inside[2]


def draw_ruler(image, pitch, height, camera):
    """Штрихи каждые 1 м, подписи каждые 5 м. Дальше штрихи сливаются — линейка обрывается."""
    height_px, width_px = image.shape[:2]
    color = (0, 200, 255)
    labels = []
    previous_row = None
    previous_major_row = None
    for meters in range(2, 41):
        center = project_ground(0.0, meters, pitch, height, camera)
        if center is None or not (0 <= center[1] < height_px):
            continue
        major = meters % 5 == 0
        if major and previous_major_row is not None and abs(previous_major_row - center[1]) < 18:
            break
        if not major and previous_row is not None and abs(previous_row - center[1]) < 8:
            continue
        previous_row = center[1]
        if major:
            previous_major_row = center[1]
        left = project_ground(-0.8, meters, pitch, height, camera)
        right = project_ground(0.8, meters, pitch, height, camera)
        segment = clip_segment(left, right, width_px, height_px)
        if segment is None:
            continue
        cv2.line(image, segment[0], segment[1], color, 2 if major else 1, cv2.LINE_AA)
        if major:
            labels.append((f"{meters} м", segment[1][0] + 8, segment[1][1] - 8))
    spine = clip_segment(
        project_ground(0.0, 2.0, pitch, height, camera),
        project_ground(0.0, 40.0, pitch, height, camera),
        width_px,
        height_px,
    )
    if spine is not None:
        cv2.line(image, spine[0], spine[1], color, 2, cv2.LINE_AA)
    return labels


def draw_horizon(image, row, column):
    width = image.shape[1]
    y = int(round(row))
    cv2.line(image, (0, y), (width - 1, y), (40, 40, 220), 1, cv2.LINE_AA)
    cv2.circle(image, (int(round(column)), y), 5, (40, 40, 220), -1, cv2.LINE_AA)


def draw_lines(image, lines):
    for line in lines:
        cv2.line(image, (line[0], line[1]), (line[2], line[3]), (80, 180, 80), 1, cv2.LINE_AA)


def font_path():
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return path
    return None


def draw_text(image, lines, labels):
    """Подписи панели и метки линейки. OpenCV не рисует кириллицу."""
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil)
    path = font_path()
    font = ImageFont.truetype(path, 18) if path else ImageFont.load_default()
    small = ImageFont.truetype(path, 16) if path else font
    block_width = 0
    block_height = 8
    boxes = []
    for line in lines:
        box = draw.textbbox((0, 0), line, font=font)
        boxes.append(box)
        block_width = max(block_width, box[2] - box[0])
        block_height += box[3] - box[1] + 4
    draw.rectangle((6, 6, 28 + block_width, block_height + 8), fill=(0, 0, 0))
    y = 10
    for line, box in zip(lines, boxes):
        draw.text((12, y), line, font=font, fill=(255, 255, 255))
        y += box[3] - box[1] + 4
    for text, x, y_label in labels:
        draw.text((x + 1, y_label + 1), text, font=small, fill=(0, 0, 0))
        draw.text((x, y_label), text, font=small, fill=(255, 210, 0))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def format_distance(meters):
    if meters is None:
        return "выше горизонта"
    return f"{meters:.1f} м"


def set_window_title(current, title):
    """Подпись окна OpenCV на Mac читается как MacRoman, кириллица ломается.

    Имя для imshow остаётся латинским, а видимый заголовок ставится строкой Cocoa.
    """
    objc = ctypes.cdll.LoadLibrary("/usr/lib/libobjc.A.dylib")
    objc.objc_getClass.restype = ctypes.c_void_p
    objc.objc_getClass.argtypes = [ctypes.c_char_p]
    objc.sel_registerName.restype = ctypes.c_void_p
    objc.sel_registerName.argtypes = [ctypes.c_char_p]

    def send(receiver, selector, *args, restype=ctypes.c_void_p, argtypes=None):
        function = objc.objc_msgSend
        function.restype = restype
        kinds = [ctypes.c_void_p, ctypes.c_void_p]
        kinds += [ctypes.c_void_p] * len(args) if argtypes is None else list(argtypes)
        function.argtypes = kinds
        return function(receiver, objc.sel_registerName(selector), *args)

    app = send(objc.objc_getClass(b"NSApplication"), b"sharedApplication")
    windows = send(app, b"windows")
    count = send(windows, b"count", restype=ctypes.c_ulong)
    wanted = current.encode("utf-8")
    for index in range(count):
        window = send(windows, b"objectAtIndex:", index, argtypes=[ctypes.c_ulong])
        existing = send(window, b"title")
        raw = send(existing, b"UTF8String", restype=ctypes.c_char_p) if existing else b""
        if raw != wanted:
            continue
        text = send(
            objc.objc_getClass(b"NSString"),
            b"stringWithUTF8String:",
            title.encode("utf-8"),
            argtypes=[ctypes.c_char_p],
        )
        send(window, b"setTitle:", text, restype=None)
        return


def main():
    args = parse_args()
    video_path = Path(args.video)
    calib_path = Path(args.calib)
    if not video_path.exists():
        raise SystemExit(f"Нет видео: {video_path}")
    if not calib_path.exists():
        raise SystemExit(f"Нет калибровки: {calib_path}")

    calib = read_storage(calib_path)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise SystemExit(f"Не открывается видео: {video_path}")
    ok, sample = capture.read()
    if not ok:
        raise SystemExit("В ролике нет кадров")
    frame_size = (sample.shape[1], sample.shape[0])
    camera = scale_intrinsics(calib["K"], calib["size"], frame_size)
    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)

    pose_height = None
    if calib["r"] is not None and calib["t"] is not None:
        pose_height = camera_height(calib["r"], calib["t"])

    height = args.height if args.height is not None else pose_height
    if height is None or height <= 0:
        raise SystemExit(
            "Нужна высота камеры: --height 1.40 "
            "(на телефоне — рулетка от пола до объектива)"
        )

    vanishing = VanishingPoint()
    cursor = {"point": None, "mark": None}
    window = "ruler"

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_MOUSEMOVE:
            cursor["point"] = (x, y)
        elif event == cv2.EVENT_LBUTTONDOWN:
            cursor["mark"] = (x, y)

    interactive = not (args.save and args.frame is not None)
    if interactive:
        cv2.namedWindow(window)
        set_window_title(window, "линейка на полу")
        cv2.setMouseCallback(window, on_mouse)
        print("клик по полу — дистанция, пробел — пауза, s — сохранить кадр, q — выход")
    print(f"высота камеры {height:.2f} м")

    paused = False
    frame = None
    fixed = None
    pitch = None
    index = 0

    while True:
        if not paused or frame is None:
            ok, frame = capture.read()
            if not ok:
                if args.frame is not None:
                    break
                capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                index = 0
                continue
            fixed, active_camera = undistort(frame, camera, calib["D"])
            lines = find_lines(fixed)
            point = GetVanishingPoint(lines) if lines else None
            if accept_vanishing_point(point, lines, active_camera, fixed.shape[1]):
                vanishing.update(point)
            if vanishing.ready:
                pitch = pitch_from_row(vanishing.row, active_camera)

        canvas = fixed.copy()
        draw_lines(canvas, lines)
        notes = [f"высота камеры {height:.2f} м"]
        labels = []
        if pitch is not None:
            draw_horizon(canvas, vanishing.row, vanishing.column)
            labels = draw_ruler(canvas, pitch, height, active_camera)
            labels.append(("горизонт", 12, int(round(vanishing.row)) + 4))
            notes.append(f"наклон по точке схода {math.degrees(pitch):.1f}°")
        else:
            notes.append("жду точку схода прямых")
        if cursor["mark"] is not None and pitch is not None:
            mark = cursor["mark"]
            meters = ground_distance(mark[0], mark[1], pitch, height, active_camera)
            cv2.circle(canvas, mark, 4, (0, 255, 255), -1, cv2.LINE_AA)
            notes.append(f"отметка {format_distance(meters)}")
        elif cursor["point"] is not None and pitch is not None:
            place = cursor["point"]
            meters = ground_distance(place[0], place[1], pitch, height, active_camera)
            notes.append(f"курсор {format_distance(meters)}")
        notes.append("клик по полу — дистанция")
        canvas = draw_text(canvas, notes, labels)

        if args.frame is not None and index == args.frame:
            if args.save:
                destination = Path(args.save)
                destination.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(destination), canvas)
                print(f"кадр {index}: {destination}")
            if not interactive:
                break
            paused = True

        if interactive:
            cv2.imshow(window, canvas)
            key = cv2.waitKey(0 if paused else 30) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                paused = not paused
            if key == ord("s"):
                destination = Path(args.save or (Path(__file__).resolve().parent / "output" / "ruler.jpg"))
                destination.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(destination), canvas)
                print(f"сохранено {destination}")
        if not paused:
            index += 1

    capture.release()
    if interactive:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
