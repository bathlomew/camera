import cv2
import os
import time
from ultralytics import YOLO

# --- Configuration ---
# ⚠️ 1. VERIFY THIS PATH TO YOUR EXACT best.pt FILE ⚠️
MODEL_PATH = '/home/bathlomew/camera/camera_training/weld_bead_detector/v1_small_data_run2/weights/best.pt'

# 2. Testing folder where the snapped image will be saved for prediction
TEMP_DIR = "live_test_snaps"
# 3. Camera index (0 is usually the default webcam)
CAMERA_INDEX = 0
# 4. Minimum confidence to display a detection (e.g., 0.1 is good for low confidence models)
CONFIDENCE_THRESHOLD = 0.1 

# Ensure the temporary output directory exists
os.makedirs(TEMP_DIR, exist_ok=True)

# 5. Load your trained custom YOLO model only once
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

print("\n--- Live Weld Bead Detection Tool ---")
print("Press 's' to SNAP and run prediction.")
print("Press 'q' to QUIT the application.")

frame_count = 0
while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ ERROR: Failed to grab frame from camera.")
        break

    # Display the live feed
    cv2.imshow("Live Feed (Press 's' to Test)", frame)

    key = cv2.waitKey(1) & 0xFF
    
    if key == ord('s'):
        frame_count += 1
        
        # 1. SNAP AND SAVE LOGIC
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"snap_{timestamp}_{frame_count:04d}.jpg"
        filepath = os.path.join(TEMP_DIR, filename)
        
        # Save the image temporarily
        success = cv2.imwrite(filepath, frame)
        
        if success:
            print(f"\n📸 SNAP: Saved image to {filepath}")
            
            # 2. RUN INFERENCE ON THE SNAPPED IMAGE
            print("🔬 Running Weld Bead Detection...")
            
            # The 'results' object holds the path information we need.
            results = custom_model.predict(
                source=filepath, 
                save=True,  
                conf=CONFIDENCE_THRESHOLD,
                name='live_detection' 
            )

            # --- 3. DISPLAY THE RESULT (FIXED LOGIC) ---
            try:
                # Get the folder where the image was saved (e.g., .../live_detection3)
                output_folder = results[0].save_dir 
                
                # Get the name of the original snapped file
                result_path = os.path.join(output_folder, filename)
                
            except IndexError:
                # This catches cases where the model finds NOTHING and returns an empty list
                print("⚠️ Prediction succeeded, but no objects were detected by the model.")
                continue 
            except Exception as e:
                print(f"⚠️ Error locating result path: {e}")
                continue


            if os.path.exists(result_path):
                print(f"✅ Found result image at: {result_path}")
                result_img = cv2.imread(result_path)
                
                # Show the result in a new window
                cv2.imshow("WELD DETECTION RESULT (Press any key to close)", result_img)
                
                # Wait for a key press to keep the result window open
                cv2.waitKey(0) 
                cv2.destroyWindow("WELD DETECTION RESULT (Press any key to close)")
            else:
                # This should no longer happen with the fixed logic, but is a fallback
                print(f"❌ Result file not found at expected path: {result_path}")
                print("Check 'runs/detect/' folder for the actual numbered directory.")

        else:
            print(f"❌ SAVE ERROR: Could not save image to {filepath}")

    elif key == ord('q'):
        print("Quitting application.")
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
