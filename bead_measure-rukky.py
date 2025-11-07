import cv2
import numpy as np
import os
import time

# === USER SETTINGS ===
PLATE_WIDTH_MM = 103.0   # real metal plate width (left-right)
PLATE_HEIGHT_MM = 90.0   # real metal plate height (top-bottom)
INPUT_IMAGE = "beadima.png"   # used if present; otherwise camera used
OUTPUT_BASENAME = "bead_measure_output.jpg"
OUT_FOLDER = "bead_measurements_auto"
MAX_BEADS = 3

os.makedirs(OUT_FOLDER, exist_ok=True)

# === helpers ===
def load_image_or_camera():
    if os.path.exists(INPUT_IMAGE):
        print(f"ℹ️ Found image '{INPUT_IMAGE}', using file.")
        img = cv2.imread(INPUT_IMAGE)
        if img is None:
            raise RuntimeError("Failed to read the input image. Check file integrity.")
        return img
    # fallback to camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open camera and no input image found.")
    print("🎯 Camera opened. Position camera and press Enter to capture frame.")
    input("Press Enter to capture frame...")
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError("Failed to capture frame from camera.")
    return frame

def find_metal_plate(img):
    """Find the largest bright-ish rectangularish contour (metal plate)."""
    h,w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # enhance contrast
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    g = clahe.apply(gray)
    # blur + adaptive threshold to capture bright metallic plate
    blur = cv2.GaussianBlur(g, (7,7), 0)
    # Use morphological top-hat to emphasize bright plate against background
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (31,31))
    tophat = cv2.morphologyEx(blur, cv2.MORPH_TOPHAT, kernel)
    # Threshold
    _, th = cv2.threshold(tophat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Clean and find contours
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (9,9))
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, k, iterations=2)
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    # choose contour with largest area and plausible aspect ratio
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 1000:
            continue
        x,y,wc,hc = cv2.boundingRect(cnt)
        aspect = wc / float(hc) if hc>0 else 0
        # plate is wider than tall but allow some range 0.6..3.0
        if 0.4 <= aspect <= 3.0:
            # accept this as plate
            return cnt
    # fallback: return biggest
    return contours[0] if contours else None

def crop_plate(img, plate_cnt, pad_ratio=0.02):
    x,y,wc,hc = cv2.boundingRect(plate_cnt)
    pad_x = int(pad_ratio * wc)
    pad_y = int(pad_ratio * hc)
    x0 = max(0, x - pad_x)
    y0 = max(0, y - pad_y)
    x1 = min(img.shape[1], x + wc + pad_x)
    y1 = min(img.shape[0], y + hc + pad_y)
    crop = img[y0:y1, x0:x1]
    # also build mask of the contour in crop coordinates
    mask = np.zeros(crop.shape[:2], dtype=np.uint8)
    shifted = plate_cnt.copy()
    shifted[:,0,0] = shifted[:,0,0] - x0
    shifted[:,0,1] = shifted[:,0,1] - y0
    cv2.drawContours(mask, [shifted], -1, 255, -1)
    return x0, y0, crop, mask, (wc, hc)

def detect_beads_in_crop(crop, mask):
    """Return list of bbox (x,y,w,h,area) in crop coords for bead candidates."""
    # operate only inside the plate mask
    plate_only = cv2.bitwise_and(crop, crop, mask=mask)
    gray = cv2.cvtColor(plate_only, cv2.COLOR_BGR2GRAY)
    # enhance small variations (beads are raised/bright)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    gray = clahe.apply(gray)
    # top-hat with smaller kernel to emphasize bead ridges
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (21,21))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    # threshold
    _, th = cv2.threshold(tophat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # morphological clean
    k2 = cv2.getStructuringElement(cv2.MORPH_RECT, (5,5))
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, k2, iterations=2)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, k2, iterations=1)

    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h_crop, w_crop = gray.shape
    boxes = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 300:   # ignore tiny noise (tweak if needed)
            continue
        bx,by,bw,bh = cv2.boundingRect(cnt)
        aspect = bh / float(bw) if bw>0 else 0
        # weld beads are vertical elongated: aspect >> 1
        if aspect < 1.5:
            continue
        # bead should occupy a reasonable fraction of plate height
        if bh < 0.12 * h_crop:
            continue
        # store
        boxes.append((bx,by,bw,bh,area))
    # sort left->right
    boxes = sorted(boxes, key=lambda b: b[0])
    return boxes, th

def measure_beads_from_boxes(boxes, plate_px_dims):
    plate_w_px, plate_h_px = plate_px_dims
    px_per_mm_x = plate_w_px / PLATE_WIDTH_MM
    px_per_mm_y = plate_h_px / PLATE_HEIGHT_MM
    results = []
    for (bx,by,bw,bh,area) in boxes[:MAX_BEADS]:
        width_mm = bw / px_per_mm_x
        height_mm = bh / px_per_mm_y
        results.append({
            "w_px": bw, "h_px": bh,
            "width_mm": width_mm, "height_mm": height_mm,
            "area_px": int(area)
        })
    return results

def annotate_and_save(original_img, plate_origin, plate_px_dims, boxes, measures):
    x0,y0 = plate_origin
    plate_w_px, plate_h_px = plate_px_dims
    out = original_img.copy()
    # plate bbox
    cv2.rectangle(out, (x0,y0), (x0 + plate_w_px, y0 + plate_h_px), (255,0,0), 2)
    cv2.putText(out, f"Plate {PLATE_WIDTH_MM:.0f}x{PLATE_HEIGHT_MM:.0f}mm", (x0, max(15,y0-6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,0,0), 2)
    for i,(box, m) in enumerate(zip(boxes, measures), start=1):
        bx,by,bw,bh,_ = box
        X = x0 + bx; Y = y0 + by
        cv2.rectangle(out, (X, Y), (X + bw, Y + bh), (0,255,0), 2)
        label = f"Bead {i}: {m['width_mm']:.1f}mm x {m['height_mm']:.1f}mm"
        cv2.putText(out, label, (X, max(12, Y-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
    fname = os.path.join(OUT_FOLDER, f"{int(time.time())}_{OUTPUT_BASENAME}")
    cv2.imwrite(fname, out)
    print(f"📸 Annotated saved: {fname}")
    return fname

# === main processing ===
def process_image(img):
    plate_cnt = find_metal_plate(img)
    if plate_cnt is None:
        print("❌ Metal plate not detected.")
        return []
    x0,y0,crop,mask, (plate_w_px, plate_h_px) = crop_plate(img, plate_cnt)
    boxes, debug_th = detect_beads_in_crop(crop, mask)
    if not boxes:
        print("⚠️ No bead-like objects detected inside plate.")
        return []
    measures = measure_beads_from_boxes(boxes, (plate_w_px, plate_h_px))
    # print results
    for i,m in enumerate(measures, start=1):
        print(f"✅ Bead {i}: Width = {m['width_mm']:.2f} mm, Height = {m['height_mm']:.2f} mm, area_px={m['area_px']}")
    annotate_and_save(img, (x0,y0), (plate_w_px, plate_h_px), boxes, measures)
    return measures

def main():
    try:
        img = load_image_or_camera()
    except RuntimeError as e:
        print("❌", e)
        return
    process_image(img)

if __name__ == "__main__":
    main()
