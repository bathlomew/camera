import cv2
import numpy as np
import time
import os

class BeadMeasurer:
    def __init__(self, camera_index=0):
        self.cap = cv2.VideoCapture(camera_index)
        self.reference_object_width = 2.0  # Default: Reference object width in cm
        self.ppm = None
        self.calibration_done = False
        self.snapshot_count = 0
        self.snapshot_folder = "bead_measurements"

        if not os.path.exists(self.snapshot_folder):
            os.makedirs(self.snapshot_folder)

        if not self.cap.isOpened():
            print("❌ Cannot open camera")
            exit()

        print("🎯 Bead Measurement Tool Started (Headless Mode)!")
        print("📏 CALIBRATION: Press 'c' (headless — will auto-save image for ROI selection)")
        print("📐 MEASURE: Press 'm' (AUTOMATED SCAN)")
        print("📸 SNAP: Press 's' to save picture with measurements")
        print("❌ QUIT: Press 'q' to exit")

    def calibrate(self, frame):
        """Manual calibration using saved image (headless-compatible)"""
        img_path = os.path.join(self.snapshot_folder, "calibration_frame.jpg")
        cv2.imwrite(img_path, frame)
        print(f"🖼️ Calibration image saved: {img_path}")
        print("➡️ Please open this image manually, note pixel width of reference object, then input actual cm value.")

        try:
            px_width = float(input("Enter pixel width of reference object (from image): "))
            ref_width = float(input("Enter actual width in cm: "))
            self.reference_object_width = ref_width
            self.ppm = px_width / self.reference_object_width
            self.calibration_done = True
            print(f"✅ Calibration complete: {self.ppm:.2f} pixels per cm")
            return True
        except ValueError:
            print("❌ Invalid input. Calibration failed.")
            return False

    def measure_bead(self, frame):
        """
        Automated bead measurement using computer vision techniques.
        Automatically finds the largest contour (the bead) and calculates its width and length.
        """
        if not self.calibration_done:
            print("❌ Please calibrate first (press 'c')")
            return None, None, None, None

        # --- 1. Pre-processing ---
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian blur to reduce noise and help with thresholding
        blurred = cv2.GaussianBlur(gray, (7, 7), 0)

        # --- 2. Segmentation (Adaptive Thresholding) ---
        # Adaptive Thresholding is better than simple thresholding for uneven lighting!
        thresh = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )
        
        # Use MORPH_CLOSE to close small gaps in the bead contour
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        
        # Save segmented image for debugging (optional)
        # cv2.imwrite(os.path.join(self.snapshot_folder, "segmented_debug.jpg"), closed)

        # --- 3. Feature Extraction (Contour Detection) ---
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            print("❌ No clear weld bead found. Adjust lighting or thresholding parameters.")
            return None, None, None, None
            
        # Find the largest contour (assumed to be the main weld bead)
        largest_contour = max(contours, key=cv2.contourArea)
        
        # --- 4. Measurement Calculation ---
        # Get the bounding box (x, y, width_px, height_px)
        x, y, w, h = cv2.boundingRect(largest_contour)
        
        # Determine Width (W) and Height/Length (H)
        # Width (W_px) is the shorter dimension, Height (H_px) is the longer dimension
        W_px = min(w, h)
        H_px = max(w, h)

        # Get the center of the bounding box for placing the measurement rectangle
        center_x = x + w / 2
        center_y = y + h / 2

        # Return center coordinates (x, y), and the final calculated width/height in pixels
        return center_x, center_y, W_px, H_px

    def calculate_real_world_size(self, width_px, height_px):
        """Converts pixel measurements to real-world centimeters using the PPM factor."""
        if not self.calibration_done or self.ppm is None:
            return None, None

        width_cm = width_px / self.ppm
        height_cm = height_px / self.ppm
        return width_cm, height_cm

    def take_snapshot(self, frame, x, y, w, h):
        """Save measurement snapshot to file with overlaid dimensions."""
        snapshot = frame.copy()
        width_cm, height_cm = self.calculate_real_world_size(w, h)
        if width_cm is None:
            print("❌ Calibration missing.")
            return

        # Draw bounding box and text
        cv2.rectangle(snapshot, (int(x - w/2), int(y - h/2)), (int(x + w/2), int(y + h/2)), (0, 255, 0), 3)
        text = f"Width: {width_cm:.2f} cm | Height: {height_cm:.2f} cm"
        cv2.putText(snapshot, text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
        filename = os.path.join(self.snapshot_folder, f"bead_snapshot_{timestamp}.jpg")
        cv2.imwrite(filename, snapshot)
        print(f"📸 Snapshot saved: {filename}")

    def run(self):
        """Main loop"""
        current_measurement = None

        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("❌ Failed to grab frame")
                break

            # Save live frame for inspection (optional, only needed for debugging)
            # cv2.imwrite("output_frame.jpg", frame) 

            key = input("Command (c=calibrate, m=measure, s=snapshot, q=quit): ").strip().lower()
            if key == 'q':
                break
            elif key == 'c':
                self.calibrate(frame.copy())
            elif key == 'm':
                x, y, w, h = self.measure_bead(frame.copy())
                if x is not None:
                    width_cm, height_cm = self.calculate_real_world_size(w, h)
                    print(f"📐 Bead Measurement: Width={width_cm:.2f}cm, Height={height_cm:.2f}cm")
                    current_measurement = (x - w/2, y - h/2, w, h) # Store top-left and size for snapshot
            elif key == 's':
                if current_measurement:
                    # Pass top-left X, Y, width, height for drawing rectangle
                    x, y, w, h = current_measurement
                    self.take_snapshot(frame.copy(), x, y, w, h)
                else:
                    print("❌ No measurement available. Please measure first (m).")

        self.cap.release()
        print("✅ Application closed")

if __name__ == "__main__":
    print("🎯 Starting Bead Measurement Tool...")
    # NOTE: If your camera index changes, update the number below (e.g., 1 or 2)
    measurer = BeadMeasurer(camera_index=0) 
    measurer.run()
