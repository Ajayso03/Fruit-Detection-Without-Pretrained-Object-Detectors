
import cv2
import numpy as np
import os

# ==========================================
# 1. CONFIGURATION
# ==========================================

INPUT_PATH = "input/fruits.jpg.jpeg"
OUTPUT_DIR = "output"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================
# 2. LOAD IMAGE
# ==========================================

image = cv2.imread(INPUT_PATH)

if image is None:
    raise FileNotFoundError(f"Cannot load image: {INPUT_PATH}")

original = image.copy()
height, width = image.shape[:2]

hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

print("Image loaded successfully.")
print(f"Image dimensions: {width} x {height}")

# ==========================================
# 3. IMAGE PREPROCESSING
# ==========================================

blurred = cv2.medianBlur(gray, 5)

# ==========================================
# 4. CIRCLE DETECTION
# ==========================================

circles = cv2.HoughCircles(
    blurred,
    cv2.HOUGH_GRADIENT,
    dp=1.2,
    minDist=38,
    param1=100,
    param2=26,
    minRadius=35,
    maxRadius=75
)

if circles is None:
    raise RuntimeError(
        "No circular objects detected. "
        "Try adjusting Hough parameters."
    )

circles = np.round(circles[0]).astype(int)

print(f"\nDetected circle candidates: {len(circles)}")


# ==========================================
# 5. OVERLAP-AWARE FRUIT CLASSIFICATION
# ==========================================

def classify_fruit(index):

    x, y, radius = circles[index]

    # Crop around the detected fruit
    r = max(5, int(radius * 0.85))

    x1 = max(0, x - r)
    x2 = min(width, x + r + 1)
    y1 = max(0, y - r)
    y2 = min(height, y + r + 1)

    roi = hsv[y1:y2, x1:x2]

    yy, xx = np.ogrid[y1:y2, x1:x2]

    # Mask belonging to the current fruit
    current_mask = (
        (xx - x) ** 2 + (yy - y) ** 2 <= r ** 2
    )

    # Exclude overlapping neighbouring fruit regions
    for j, (ox, oy, other_r) in enumerate(circles):

        if j == index:
            continue

        exclusion_radius = other_r * 0.78

        current_mask &= (
            (xx - ox) ** 2 + (yy - oy) ** 2
            > exclusion_radius ** 2
        )

    hue = roi[:, :, 0]
    saturation = roi[:, :, 1]
    value = roi[:, :, 2]

    valid = (
        current_mask
        & (saturation > 60)
        & (value > 40)
    )

    # Red and orange colour ranges
    red_mask = valid & (
        (hue <= 10) | (hue >= 170)
    )

    orange_mask = valid & (
        (hue >= 11) & (hue <= 28)
    )

    red_score = np.count_nonzero(red_mask)
    orange_score = np.count_nonzero(orange_mask)

    if red_score + orange_score == 0:
        return "Unknown"

    label = (
        "Apple"
        if red_score >= orange_score
        else "Orange"
    )

    print(
        f"Fruit ({x}, {y}) | "
        f"Red: {red_score} | "
        f"Orange: {orange_score} | "
        f"Class: {label}"
    )

    return label


final_labels = []

for i in range(len(circles)):

    final_labels.append(classify_fruit(i))

# ==========================================
# 6. DRAW BOUNDING BOXES AND LABELS
# ==========================================

apple_count = 0
orange_count = 0

for i, (x, y, radius) in enumerate(circles):

    label = final_labels[i]

    if label == "Apple":
        apple_count += 1
        color = (0, 0, 255)       # Red

    else:
        orange_count += 1
        color = (0, 165, 255)     # Orange

    # Bounding box
    x1 = max(0, x - radius)
    y1 = max(0, y - radius)

    x2 = min(width - 1, x + radius)
    y2 = min(height - 1, y + radius)

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        color,
        2
    )

    # Object label
    text_y = max(18, y1 + 18)

    cv2.putText(
        image,
        label,
        (x1, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2
    )

    # Circle center
    cv2.circle(
        image,
        (x, y),
        3,
        (255, 0, 0),
        -1
    )

# ==========================================
# 7. DISPLAY COUNTS
# ==========================================

total_count = apple_count + orange_count

summary = (
    f"Apples: {apple_count} | "
    f"Oranges: {orange_count} | "
    f"Total: {total_count}"
)

cv2.putText(
    image,
    summary,
    (10, 25),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.55,
    (0, 0, 0),
    2
)

# ==========================================
# 8. SAVE OUTPUTS
# ==========================================

output_path = os.path.join(
    OUTPUT_DIR,
    "detected_fruits.jpg"
)

cv2.imwrite(output_path, image)

# Save an edge map for algorithm visualization
edges = cv2.Canny(blurred, 50, 150)

cv2.imwrite(
    os.path.join(OUTPUT_DIR, "edge_map.jpg"),
    edges
)

# Save detection report
report_path = os.path.join(
    OUTPUT_DIR,
    "results.txt"
)

with open(report_path, "w") as file:

    file.write("FRUIT DETECTION REPORT\n")
    file.write("======================\n\n")

    file.write(f"Apples detected: {apple_count}\n")
    file.write(f"Oranges detected: {orange_count}\n")
    file.write(f"Total objects: {total_count}\n")

print("\n========== DETECTION RESULTS ==========")
print(f"Apples detected: {apple_count}")
print(f"Oranges detected: {orange_count}")
print(f"Total objects: {total_count}")

print("\nOutput files saved successfully.")
print(f"Location: {OUTPUT_DIR}/")

# ==========================================
# 9. DISPLAY RESULT
# ==========================================

cv2.imshow("Fruit Detection - OpenCV", image)

cv2.waitKey(0)
cv2.destroyAllWindows()
