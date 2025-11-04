import cv2
import numpy as np
import time
import os

class BeadMeasurer:
    def __init__(self, camera_index=0):
        self.cap = cv2.VideoCapture(camera_index)
        self.reference_object_width = 2.0  # Reference object width in cm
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
        print("📐 MEASURE: Press 'm' (will save bead image for manual selection)")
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
        """Manual bead measurement using saved image (headless-compatible)"""
        if not self.calibration_done:
            print("❌ Please calibrate first (press 'c')")
            return None, None, None, None

        bead_path = os.path.join(self.snapshot_folder, "bead_frame.jpg")
        cv2.imwrite(bead_path, frame)
        print(f"🖼️ Bead image saved: {bead_path}")
        print("➡️ Please open this image manually and input pixel dimensions of bead:")

        try:
            w = float(input("Enter bead width in pixels: "))
            h = float(input("Enter bead height in pixels: "))
            return 0, 0, w, h
        except ValueError:
            print("❌ Invalid input. Measurement failed.")
            return None, None, None, None

    def calculate_real_world_size(self, width_px, height_px):
        if not self.calibration_done or self.ppm is None:
            return None, None

        width_cm = width_px / self.ppm
        height_cm = height_px / self.ppm
        return width_cm, height_cm

    def take_snapshot(self, frame, x, y, w, h):
        """Save measurement snapshot to file"""
        snapshot = frame.copy()
        width_cm, height_cm = self.calculate_real_world_size(w, h)
        if width_cm is None:
            print("❌ Calibration missing.")
            return

        cv2.rectangle(snapshot, (int(x), int(y)), (int(x + w), int(y + h)), (0, 255, 0), 3)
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

            # Save live frame for inspection (optional)
            cv2.imwrite("output_frame.jpg", frame)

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
                    current_measurement = (x, y, w, h)
            elif key == 's':
                if current_measurement:
                    x, y, w, h = current_measurement
                    self.take_snapshot(frame.copy(), x, y, w, h)
                else:
                    print("❌ No measurement available. Please measure first (m).")

        self.cap.release()
        print("✅ Application closed")

if __name__ == "__main__":
    print("🎯 Starting Bead Measurement Tool (Headless Mode)...")
    measurer = BeadMeasurer(camera_index=0)
    measurer.run()
