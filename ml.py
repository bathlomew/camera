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
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("❌ Cannot open camera.")
    print("🎥 Camera ready — press Enter to capture a frame.")
    input()
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError("❌ Failed to capture image.")
    return frame

def find_plate(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7,7), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return None
    return max(contours, key=cv2.contourArea)

def detect_beads(img, plate_cnt):
    x,y,w,h = cv2.boundingRect(plate_cnt)
    plate_crop = img[y:y+h, x:x+w]
    gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th = cv2.bitwise_not(th)
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for c in contours:
        bx,by,bw,bh = cv2.boundingRect(c)
        if bh < 0.1*h or bw < 0.05*w:
            continue
        boxes.append((x+bx, y+by, bw, bh))
    boxes = sorted(boxes, key=lambda b: b[0])  # left-to-right
    return boxes

def annotate_and_save(img, bead_data):
    out = img.copy()
    for bead_id, (x,y,w,h,h_mm,w_mm) in enumerate(bead_data, start=1):
        cv2.rectangle(out, (x,y), (x+w,y+h), (0,255,0), 2)
        label = f"Bead {bead_id}: H={h_mm:.2f}mm, W={w_mm:.2f}mm"
        cv2.putText(out, label, (x, max(25, y-10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
    ts = time.strftime("%Y%m%d_%H%M%S")
    fname = f"bead_labels_{ts}.jpg"
    path = os.path.join(OUT_FOLDER, fname)
    cv2.imwrite(path, out)
    print(f"💾 Labeled image saved: {path}")

def main():
    frame = capture_frame()
    plate_cnt = find_plate(frame)
    if plate_cnt is None:
        print("❌ Could not detect plate.")
        return

    boxes = detect_beads(frame, plate_cnt)
    if not boxes:
        print("⚠️ No beads detected.")
        return

    bead_data = []
    print(f"🧩 Detected {len(boxes)} beads (left → right).")
    for i, (x,y,w,h) in enumerate(boxes, start=1):
        print(f"\n📏 Bead {i}: enter Keyence values.")
        try:
            h_mm = float(input("   Enter average bead height (mm): "))
            w_mm = float(input("   Enter average bead width (mm): "))
            bead_data.append((x,y,w,h,h_mm,w_mm))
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
