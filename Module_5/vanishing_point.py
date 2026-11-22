import argparse
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from srccam.load_calib import CalibReader
from srccam.calib import Calib
from srccam.camera import Camera
from srccam.point import Point3d

# Threshold by which lines will be rejected wrt the horizontal
REJECT_DEGREE_TH = 4.0

def FilterLines(Lines):
    FinalLines = []
    for Line in Lines:
        [[x1, y1, x2, y2]] = Line
        # Calculating equation of the line: y = mx + c
        if x1 != x2:
            m = (y2 - y1) / (x2 - x1)
        else:
            m = 100000000
        c = y2 - m*x2
        # theta will contain values between -90 -> +90. 
        theta = math.degrees(math.atan(m))
        # Rejecting lines of slope near to 0 degree or 90 degree and storing others
        if REJECT_DEGREE_TH <= abs(theta) <= (90 - REJECT_DEGREE_TH):
            l = math.sqrt( (y2 - y1)**2 + (x2 - x1)**2 )    # length of the line
            FinalLines.append([x1, y1, x2, y2, m, c, l])
    # Removing extra lines 
    # (we might get many lines, so we are going to take only longest 15 lines 
    # for further computation because more than this number of lines will only 
    # contribute towards slowing down of our algo.)
    if len(FinalLines) > 15:
        FinalLines = sorted(FinalLines, key=lambda x: x[-1], reverse=True)
        FinalLines = FinalLines[:15]  
    return FinalLines
    


def GetLines(Image):
    # Converting to grayscale
    GrayImage = cv2.cvtColor(Image, cv2.COLOR_BGR2GRAY)
    # Blurring image to reduce noise.
    BlurGrayImage = cv2.GaussianBlur(GrayImage, (5, 5), 1)
    # Generating Edge image
    EdgeImage = cv2.Canny(BlurGrayImage, 40, 255)
    # Finding Lines in the image
    Lines = cv2.HoughLinesP(EdgeImage, 1, np.pi / 180, 50, 10, 15)
    # Check if lines found and exit if not.
    if Lines is None:
        print("Not enough lines found in the image for Vanishing Point detection.")
        exit(0)
    # Filtering Lines wrt angle
    FilteredLines = FilterLines(Lines)
    return FilteredLines
    

def GetVanishingPoint(Lines):
    # We will apply RANSAC inspired algorithm for this. We will take combination 
    # of 2 lines one by one, find their intersection point, and calculate the 
    # total error(loss) of that point. Error of the point means root of sum of 
    # squares of distance of that point from each line.
    VanishingPoint = None
    MinError = 100000000000
    for i in range(len(Lines)):
        for j in range(i+1, len(Lines)):
            m1, c1 = Lines[i][4], Lines[i][5]
            m2, c2 = Lines[j][4], Lines[j][5]
            if m1 != m2:
                x0 = (c1 - c2) / (m2 - m1)
                y0 = m1 * x0 + c1
                err = 0
                for k in range(len(Lines)):
                    m, c = Lines[k][4], Lines[k][5]
                    m_ = (-1 / m)
                    c_ = y0 - m_ * x0
                    x_ = (c - c_) / (m_ - m)
                    y_ = m_ * x_ + c_
                    l = math.sqrt((y_ - y0)**2 + (x_ - x0)**2)
                    err += l**2
                err = math.sqrt(err)
                if MinError > err:
                    MinError = err
                    VanishingPoint = [x0, y0]
    return VanishingPoint


def project_point(camera, point):
    """Та же проекция, что у Camera, но без округления до пикселя."""
    coordinates = np.array(point, dtype=float).reshape(3, 1)
    rotated = np.array(camera.calib.r, dtype=float) @ coordinates
    rotated = rotated - np.array(camera.calib.t, dtype=float).reshape(3, 1)
    ray = np.array(camera.calib.cam_to_vr, dtype=float) @ rotated
    pixels = np.array(camera.calib.K, dtype=float) @ ray
    return float(pixels[0] / pixels[2]), float(pixels[1] / pixels[2])


def view_angles(column, row, camera_matrix):
    """Тангаж — оптическая ось ниже горизонта. Вращение — точка схода правее центра."""
    matrix = np.asarray(camera_matrix, dtype=float)
    pitch = math.degrees(math.atan((matrix[1, 2] - row) / matrix[1, 1]))
    rotation = math.degrees(math.atan((column - matrix[0, 2]) / matrix[0, 0]))
    return pitch, rotation


def draw_angles(image, lines):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil)
    font_file = "/System/Library/Fonts/Supplemental/Arial.ttf"
    font = ImageFont.truetype(font_file, 18) if Path(font_file).exists() else ImageFont.load_default()
    width = 0
    height = 8
    boxes = []
    for line in lines:
        box = draw.textbbox((0, 0), line, font=font)
        boxes.append(box)
        width = max(width, box[2] - box[0])
        height += box[3] - box[1] + 4
    draw.rectangle((6, 6, 28 + width, height + 8), fill=(0, 0, 0))
    y = 10
    for line, box in zip(lines, boxes):
        draw.text((12, y), line, font=font, fill=(255, 255, 255))
        y += box[3] - box[1] + 4
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Точка схода, тангаж и вращение")
    parser.add_argument(
        "--video",
        default=str(root / "data" / "city" / "trm.169.007.avi"),
        help="Ролик трамвая или свой коридор",
    )
    args = parser.parse_args()
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Не открывается видео: {args.video}")
    par = ['K', 'D', 'r', 't']
    calib_reader = CalibReader(
        file_name=str(root / "data" / "city" / "leftImage.yml"),
        param=par)
    calib_dict = calib_reader.read()
    calib = Calib(calib_dict)
    camera = Camera(calib)
    imPoint = camera.project_point_3d_to_2d(Point3d((0, 100, 0)))
    reference_column, reference_row = project_point(camera, (0.0, 1.0e6, 0.0))
    reference_pitch, reference_rotation = view_angles(
        reference_column, reference_row, calib.K
    )

    f = True
    while f:
        f, frame = cap.read()
        if f is False:
            break
        # Getting the lines form the image
        Lines = GetLines(frame)
        # Get vanishing point
        VanishingPoint = GetVanishingPoint(Lines)
        # Checking if vanishing point found
        if VanishingPoint is None:
            continue
        pitch, rotation = view_angles(VanishingPoint[0], VanishingPoint[1], calib.K)
        # Drawing lines and vanishing point
        for Line in Lines:
            cv2.line(frame, (Line[0], Line[1]), (Line[2], Line[3]), (0, 255, 0), 2)
        cv2.circle(frame, (int(VanishingPoint[0]), int(VanishingPoint[1])), 5, (0, 0, 255), -1)
        cv2.circle(frame, imPoint, 5, (255, 0, 0), -1)
        frame = draw_angles(
            frame,
            [
                f"тангаж {pitch:+.1f}°",
                f"вращение {rotation:+.1f}°",
                f"ошибка тангажа {pitch - reference_pitch:+.1f}°",
                f"ошибка вращения {rotation - reference_rotation:+.1f}°",
            ],
        )
        # Showing the final image
        cv2.imshow("OutputImage", frame)
        key = cv2.waitKey(3) & 0xFF
        if key in (ord("q"), ord("Q")):
            break
    cap.release()
    cv2.destroyAllWindows()