import cv2
import os
import time

# --- Configuration ---
# Target directory structure for YOLO training
BASE_DIR = "camera_training"
IMAGE_SUBDIR = "images/train"
# Final path where the images will be saved
OUTPUT_DIR = os.path.join(BASE_DIR, IMAGE_SUBDIR) 

# Camera index (0 is usually the default webcam, change if using external)
CAMERA_INDEX = 0

# Ensure the output directory exists
os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"Target directory for snaps: {OUTPUT_DIR}")

# Open the camera
cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    print("❌ ERROR: Cannot open camera. Check if the camera is connected and the index is correct.")
    # Try a different backend for some cameras, e.g., CAP_DSHOW for Windows
    # cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    # if not cap.isOpened():
    exit()

print("Camera Feed is Live.")
print(f"Press 's' to **SNAP** and save image to the '{OUTPUT_DIR}' folder.")
print("Press 'q' to **QUIT** the application.")

frame_count = 0
while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ ERROR: Failed to grab frame from camera.")
        break

    # Display the live feed
    cv2.imshow("Weld Bead Capture Tool - Press 's' to Snap", frame)

    key = cv2.waitKey(1) & 0xFF
    
    if key == ord('s'):
        # --- SNAP AND SAVE LOGIC ---
        frame_count += 1
        
        # Create a unique filename using timestamp and frame count
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"bead_{timestamp}_{frame_count:04d}.jpg"
        filepath = os.path.join(OUTPUT_DIR, filename)
        
        # Save the image
        success = cv2.imwrite(filepath, frame)
        
        if success:
            print(f"✅ SNAP: Saved image to {filepath}")
        else:
            print(f"❌ SAVE ERROR: Could not save image to {filepath}")

    elif key == ord('q'):
        print("Quitting application.")
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
