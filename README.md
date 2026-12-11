# Fruit Detection Without Pretrained Object Detectors

A lightweight computer vision project that detects and classifies apples and oranges in an image using traditional image-processing techniques and OpenCV.

## Project Overview

This project explores an alternative to deep learning-based object detection.

The objective is to identify individual fruits, classify them as apples or oranges, and generate bounding boxes without using YOLO, pretrained detection models, or external detection APIs.

The implementation uses classical computer vision techniques, making it suitable for experimentation with lightweight image-processing pipelines.

## Problem Statement

A production line introduces a new product, but no labelled training data or time for training an object detector is available.

The task is to identify and count every visible instance of the target objects using a camera image.

This project demonstrates a classical computer vision approach to that problem using apples and oranges as the target objects.

## Technologies Used

- Python
- OpenCV
- NumPy
- Classical Computer Vision
- HSV Colour Space
- Hough Circle Transform

## Methodology

The detection pipeline consists of the following stages:

### 1. Image Acquisition

The input image containing apples and oranges is loaded using OpenCV.

### 2. Image Preprocessing

- Conversion to grayscale.
- Median filtering to reduce noise.
- Conversion to HSV colour space for colour analysis.

### 3. Object Detection

Hough Circle Transform is used to identify circular fruit candidates based on their geometric properties.

### 4. Colour-Based Classification

HSV colour information is used to distinguish between apples and oranges.

Red and orange pixel distributions are analysed within the detected fruit regions.

### 5. Overlap-Aware Classification

Circular masks are used to restrict colour analysis to the visible region of each detected fruit.

Regions associated with neighbouring detected circles are excluded to reduce colour contamination from overlapping objects.

### 6. Bounding Box Generation

Bounding boxes and corresponding class labels are drawn around the detected fruit candidates.

### 7. Result Generation

The program generates:
- An annotated detection image.
- An edge map for visualization.
- A text report containing the classification counts.

## Project Structure

```text
Fruit-Detection-OpenCV/
│
├── input/
│   └── fruits.jpg.jpeg
│
├── output/
│   ├── detected_fruits.jpg
│   ├── edge_map.jpg
│   └── results.txt
│
├── main.py
├── requirements.txt
└── README.md
```

## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Fruit-Detection-OpenCV.git
```

### 2. Navigate to the project directory

```bash
cd Fruit-Detection-OpenCV
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the program

```bash
python main.py
```

The input image must be available at `input/fruits.jpg.jpeg`.

## Experimental Results

The implementation was tested on an image containing five apples and five oranges.

| Object Class | Expected Count | Detected Count |
|---|---:|---:|
| Apples | 5 | 5 |
| Oranges | 5 | 5 |
| Total | 10 | 10 |

The final test successfully identified all ten fruit candidates and classified them correctly in the selected test image.

## Output Files

| File | Description |
|---|---|
| `detected_fruits.jpg` | Annotated image with bounding boxes and labels |
| `edge_map.jpg` | Edge detection visualization |
| `results.txt` | Detection summary and object counts |

## Limitations

- The implementation is optimized for the selected test image.
- Hough Circle Transform assumes approximately circular object shapes.
- Heavy occlusion and overlapping objects can affect detection accuracy.
- Colour-based classification may be affected by lighting conditions, reflections and fruit appearance.
- The system has not been validated across a large or diverse dataset.

## Future Improvements

- Improve detection of heavily occluded objects.
- Introduce adaptive colour thresholds.
- Evaluate performance across different lighting conditions.
- Optimize processing speed for edge devices.
- Test with additional fruit categories and image configurations.

## Conclusion

This project demonstrates how traditional computer vision techniques can be combined to detect and classify objects without relying on pretrained deep learning detectors.

By integrating Hough Circle Transform, HSV colour analysis and overlap-aware region masking, the implementation successfully detected and classified ten fruit instances in the selected test image.

The project serves as a lightweight experimental approach to classical computer vision-based object detection.

---

**Note:** This implementation uses image-specific parameters and should not be interpreted as a universally reliable fruit detection system.
