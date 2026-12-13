# Materials for the course "Computer Vision in Autonomous Driving Tasks"

## Content [in development]

- Module 1 Basic image operation
        - Reading, writing and displaying images
        - Grayscaling
        - Cropping
        - Drawing images and shapes using OpenCV
        - Scaling, re-sizing and interpolations
        - Arithmetic Operations
        - Bitwise Operations and Masking
- Module 1a Camera, project and reproject points, bev transform
        - Translations
        - Rotations
- Module 1b Camera calibration
        - Calibration
        - Fish eye calibration
        - Desk pose visualization
        - Camera pose estimation
- Module 1c Image compression
- Module 2 Image preprocessing
        - Filters
        - Histogram
        - ColorSpaces
- Module 2a Morphology
- Module 3 Edge detector
        - Haris corner detector
        - Shi Tomasi corner detector
- Module 4a Feature point detector
        - SIFT
        - ORB
        - FAST
        - descriptor extract
        - HOG
- Module 4b Feature tracking, image comparison, Network detectors
        - RANSAC
        - NN
        - SuperPoint
        - SuperGlue
- Module 5 Hough Detector for camera calibration
        - Line Extract
        - Camera Pose estimation by line
- Module 5c Area detector. Segmentattion mapping
        - Graph base segmentation
- Module 6 Detection
        - Fruit on a scale: open fruit, then fruit in a bag

## Data

link for data <https://cloud.mail.ru/public/abmx/Li8kWSVrU>

## Requirements

python 3.9–3.11
opencv 4.6 or newer
ultralytics 8.3 or newer (module 6, brings PyTorch)

Список для pip: `requirements.txt`

## Installation

With Makefile

```bash
make fullinstall
```

Or manually

```bash
pip install .
wget "https://cloclo.datacloudmail.ru/zip64/V7eVPRE2ArgWYvm1S3EPI4ckr8WGSwFKbAW0u9Nk2Mb5YRcNtM79HweQNY/data.zip"
unzip data.zip
rm -rf data.zip
```

## Tests

Минимальная проверка `srccam` (импорт, калиб, проекция точки):

```bash
make test
```

То же запускает GitHub Actions на push/PR (`.github/workflows/ci.yml`).
