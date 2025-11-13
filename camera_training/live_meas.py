import cv2
import os
import time
from ultralytics import YOLO

# --- Configuration ---
# ⚠️ 1. VERIFY THIS PATH TO YOUR EXACT best.pt FILE ⚠️
MODEL_PATH = '/home/bathlomew/camera/camera_training/weld_bead_detector/v1_small_data_run2/weights/best.pt'

# 2. CALIBRATION CONSTANT (Must be updated with YOUR measured value!)
# Ratio = Real-World Length (mm) / Measured Pixel Length
PIXEL_TO_MM_RATIO = 0.0333  # <--- REPLACE THIS PLACEHOLDER VALUE!!!

# 3. Testing folder where the snapped image will be saved for prediction
TEMP_DIR = "live_test_snaps"
# 4. Camera index (0 is usually the default webcam)
CAMERA_INDEX = 0
# 5. Minimum confidence to display a detection
CONFIDENCE_THRESHOLD = 0.1 

# Ensure the temporary output directory exists
os.makedirs(TEMP_DIR, exist_ok=True)

# 6. Load your trained custom YOLO model
try:
    custom_model = YOLO(MODEL_PATH)
    print(f"✅ Model loaded successfully from: {MODEL_PATH}")
except Exception as e:
    print(f"❌ ERROR: Failed to load model. Check MODEL_PATH. Error: {e}")
    exit()

# Open the camera
cap = cv2.VideoCapture(CAMERA_INDEX)
if not cap.isOpened():
    print("❌ ERROR: Cannot open camera. Check index.")
    exit()

print("\n--- Live Weld Bead Dimension Tool (MM) ---")
print(f"PIXEL_TO_MM_RATIO set to: {PIXEL_TO_MM_RATIO} mm/pixel")
print("Press 's' to SNAP, DETECT, and CALCULATE dimensions in MM.")
print("Press 'q' to QUIT the application.")

frame_count = 0
while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ ERROR: Failed to grab frame from camera.")
        break

    cv2.imshow("Live Feed (Press 's' to Test)", frame)

    key = cv2.waitKey(1) & 0xFF
    
    if key == ord('s'):
        frame_count += 1
        
        # ... (SNAP and SAVE LOGIC remains the same) ...
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"snap_{timestamp}_{frame_count:04d}.jpg"
        filepath = os.path.join(TEMP_DIR, filename)
        
        success = cv2.imwrite(filepath, frame)
        
        if success:
            print(f"\n📸 SNAP: Saved image to {filepath}")
            print("🔬 Running Weld Bead Detection...")
            
            results = custom_model.predict(
                source=filepath, 
                save=True,  
                conf=CONFIDENCE_THRESHOLD,
                name='live_detection' 
            )

            # --- DIMENSION CALCULATION LOGIC (UPDATED FOR MM) ---
            if results and results[0].boxes:
                H, W, _ = frame.shape 
                
                # Iterate through all detected boxes
                for i, box in enumerate(results[0].boxes):
                    
                    xywhn = box.xywhn[0].tolist() 
                    w_norm = xywhn[2]
                    h_norm = xywhn[3]
                    conf = box.conf.item()

                    # 1. Convert normalized width/height to PIXEL dimensions
                    w_pixel = w_norm * W
                    h_pixel = h_norm * H
                    
                    # 2. Convert PIXEL dimensions to MILLIMETER dimensions
                    w_mm = w_pixel * PIXEL_TO_MM_RATIO
                    h_mm = h_pixel * PIXEL_TO_MM_RATIO
                    
                    print(f"--- Bead #{i+1} ---")
                    print(f"  Confidence: {conf:.2f}")
                    print(f"  Width: {w_mm:.2f} mm")
                    print(f"  Height: {h_mm:.2f} mm")

            else:
                print("⚠️ No weld beads detected above the confidence threshold.")

            # ... (DISPLAY THE RESULT LOGIC remains the same) ...
            try:
                output_folder = results[0].save_dir 
                result_path = os.path.join(output_folder, filename)
            except IndexError:
                continue 
            except Exception:
                continue

            if os.path.exists(result_path):
                result_img = cv2.imread(result_path)
                cv2.imshow("WELD DETECTION RESULT (Press any key to close)", result_img)
                cv2.waitKey(0) 
                cv2.destroyWindow("WELD DETECTION RESULT (Press any key to close)")

        else:
            print(f"❌ SAVE ERROR: Could not save image to {filepath}")

    elif key == ord('q'):
        print("Quitting application.")
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
