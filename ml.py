import cv2
import numpy as np
import os
import time
import csv

# === USER SETTINGS ===
PLATE_WIDTH_MM = 103.0
PLATE_HEIGHT_MM = 90.0
OUT_FOLDER = "bead_labels"
os.makedirs(OUT_FOLDER, exist_ok=True)
LABELS_FILE = os.path.join(OUT_FOLDER, "bead_labels.csv")

# Initialize CSV if missing
if not os.path.exists(LABELS_FILE):
    with open(LABELS_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Bead_ID", "Height_mm", "Width_mm", "Timestamp"])


def capture_frame():
    # Uses camera index 0
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("❌ Cannot open camera at index 0.")
    print("🎥 Camera ready — press Enter to capture a frame.")
    input()
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError("❌ Failed to capture image.")
    return frame


def find_metal_plate(img):
    """Find the largest bright rectangular contour (metal plate)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape

    # Enhance contrast
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray_clahe = clahe.apply(gray)

    # Use top-hat to emphasize plate surface features
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (41, 41))
    tophat = cv2.morphologyEx(gray_clahe, cv2.MORPH_TOPHAT, kernel)

    # Adaptive thresholding
    th = cv2.adaptiveThreshold(
        tophat, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
    )

    # Clean up and close gaps
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, k, iterations=3)

    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None, None

    # Filter for the best candidate (largest, reasonable aspect ratio, and somewhat centered)
    best_cnt = None
    max_area = 0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 0.05 * W * H:
            continue  # Must be a significant portion of the image

        x, y, wc, hc = cv2.boundingRect(cnt)
        aspect = wc / float(hc) if hc > 0 else 0

        # Check for typical plate aspect ratio and centrality
        if 0.4 <= aspect <= 3.0 and (wc > 0.2 * W) and (hc > 0.2 * H):
            if area > max_area:
                max_area = area
                best_cnt = cnt

    if best_cnt is not None:
        x, y, wc, hc = cv2.boundingRect(best_cnt)
        return best_cnt, (x, y, wc, hc)

    return None, None


def detect_beads(img, plate_cnt, crop_x, crop_y):
    """Robust detection on the cropped image using directional morphological filtering."""
    x, y, w, h = cv2.boundingRect(plate_cnt)
    plate_crop = img[y:y + h, x:x + w]

    gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
    gray_enhanced = clahe.apply(gray)

    # Directional filtering
    kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (3, int(h * 0.15)))
    tophat_v = cv2.morphologyEx(gray_enhanced, cv2.MORPH_TOPHAT, kernel_v)

    kernel_s = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    tophat_s = cv2.morphologyEx(gray_enhanced, cv2.MORPH_TOPHAT, kernel_s)

    tophat = cv2.addWeighted(tophat_v, 0.7, tophat_s, 0.3, 0)

    # Thresholding and cleanup
    _, th = cv2.threshold(tophat, 100, 255, cv2.THRESH_BINARY)
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, k_close, iterations=2)

    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for c in contours:
        bx, by, bw, bh = cv2.boundingRect(c)
        area = cv2.contourArea(c)
        aspect = bh / float(bw) if bw > 0 else 0

        if area < 100:
            continue
        if bw > 0.4 * w:
            continue
        if bh < 0.1 * h and aspect < 1.5:
            continue

        x_original = x + bx + crop_x
        y_original = y + by + crop_y
        boxes.append((x_original, y_original, bw, bh))

    boxes = sorted(boxes, key=lambda b: b[0])

    if len(boxes) > 3:
        boxes = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)[:3]
        boxes = sorted(boxes, key=lambda b: b[0])

    return boxes


def annotate_and_save(img, bead_data):
    out = img.copy()
    for bead_id, (x, y, w, h, h_mm, w_mm) in enumerate(bead_data, start=1):
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 2)
        label = f"Bead {bead_id}: H={h_mm:.2f}mm, W={w_mm:.2f}mm"
        cv2.putText(
            out, label, (x, max(25, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2
        )

    ts = time.strftime("%Y%m%d_%H%M%S")
    fname = f"bead_labels_{ts}.jpg"
    path = os.path.join(OUT_FOLDER, fname)
    cv2.imwrite(path, out)
    print(f"💾 Labeled image saved: {path}")


def main():
    frame = capture_frame()
    plate_cnt, plate_bbox = find_metal_plate(frame)

    if plate_cnt is None:
        print("❌ Could not detect the metal plate reliably. Automatic detection failed.")
        return

    crop_x, crop_y, crop_w, crop_h = plate_bbox
    cropped_frame = frame[crop_y:crop_y + crop_h, crop_x:crop_x + crop_w]
    print(f"✅ Plate detected and cropped to area: W={crop_w}, H={crop_h} pixels.")

    boxes = detect_beads(cropped_frame, plate_cnt, crop_x, crop_y)

    if not boxes:
        print("⚠️ No beads detected after processing the cropped area.")
        return

    bead_data = []
    print(f"🧩 Detected {len(boxes)} beads (left → right) automatically.")

    for i, (x, y, w, h) in enumerate(boxes, start=1):
        print(f"\n📏 BEAD {i}: (Pixel Dims: W={w}, H={h})")
        try:
            h_mm = float(input(f"    Enter Bead {i} average height (mm): "))
            w_mm = float(input(f"    Enter Bead {i} average width (mm): "))

            bead_data.append((x, y, w, h, h_mm, w_mm))
            ts = time.strftime("%Y%m%d_%H%M%S")
            with open(LABELS_FILE, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([i, h_mm, w_mm, ts])
        except ValueError:
            print("⚠️ Invalid input, skipping bead.")
            continue

    annotate_and_save(frame, bead_data)
    print("✅ Labeling complete. CSV and image saved.")


if __name__ == "__main__":
    main()
