import cv2
import numpy as np
import time
import os
import statistics

class BeadMeasurer:
    def __init__(self, camera_index=0):
        self.cap = cv2.VideoCapture(camera_index)
        self.reference_object_width = 20.0  # Default: Reference object width in mm (2.0 cm)
        self.ppm = None # Pixels per Millimeter (PPMm)
        self.calibration_done = False
        self.snapshot_count = 0
        self.snapshot_folder = "bead_measurements"

        if not os.path.exists(self.snapshot_folder):
            os.makedirs(self.snapshot_folder)

        if not self.cap.isOpened():
            print("❌ Cannot open camera")
            exit()

        print("🎯 Bead Measurement Tool Started (Headless Mode)!")
        print("📏 CALIBRATION: Press 'c' (Note: Output units are now MM)")
        print("📐 MEASURE: Press 'm' (AUTOMATED 3-BEAD SCAN & STATS)")
        print("📸 SNAP: Press 's' to save picture with measurements")
        print("❌ QUIT: Press 'q' to exit")

    def calibrate(self, frame):
        """Manual calibration using saved image (headless-compatible)"""
        img_path = os.path.join(self.snapshot_folder, "calibration_frame.jpg")
        cv2.imwrite(img_path, frame)
        print(f"🖼️ Calibration image saved: {img_path}")
        print("➡️ Please open this image manually, note pixel width of reference object, then input actual MM value.")

        try:
            px_width = float(input("Enter pixel width of reference object (from image): "))
            # NOTE: We now ask for MM input
            ref_width_mm = float(input("Enter actual width in MM: "))
            self.reference_object_width = ref_width_mm
            # PPM is now Pixels per Millimeter
            self.ppm = px_width / self.reference_object_width 
            self.calibration_done = True
            print(f"✅ Calibration complete: {self.ppm:.2f} pixels per MM")
            return True
        except ValueError:
            print("❌ Invalid input. Calibration failed.")
            return False

    def calculate_real_world_size(self, width_px, height_px):
        """Converts pixel measurements to real-world millimeters using the PPM factor."""
        if not self.calibration_done or self.ppm is None:
            return None, None

        width_mm = width_px / self.ppm
        height_mm = height_px / self.ppm
        return width_mm, height_mm
    
    # --- MODIFIED MEASUREMENT LOGIC ---
    def measure_bead(self, frame, num_beads=3):
        """
        Automated bead measurement for multiple beads. Finds the 'num_beads' largest contours 
        and returns a list of dictionaries containing their measurements.
        """
        if not self.calibration_done:
            print("❌ Please calibrate first (press 'c')")
            return []

        # --- 1. Pre-processing ---
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (7, 7), 0)

        # --- 2. Segmentation (Adaptive Thresholding) ---
        thresh = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        
        # --- DEBUG: Save the segmented image for analysis ---
        cv2.imwrite(os.path.join(self.snapshot_folder, "segmented_debug.jpg"), closed)

        # --- 3. Feature Extraction (Contour Detection) ---
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            print("❌ No weld beads found. Check image quality.")
            return []

        # Sort contours by area and take the 'num_beads' largest ones
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:num_beads]
        
        all_measurements = []
        
        # --- 4. Measurement Calculation (Looping through each bead) ---
        for i, contour in enumerate(contours):
            area_px = cv2.contourArea(contour)
            
            x, y, w, h = cv2.boundingRect(contour)
            
            W_px = min(w, h)
            H_px = max(w, h)

            width_mm, height_mm = self.calculate_real_world_size(W_px, H_px)
            
            # Area conversion: (Area in pixels) / (PPM squared) gives Area in mm^2
            area_mm2 = area_px / (self.ppm * self.ppm)
            
            all_measurements.append({
                'id': i + 1,
                'width_mm': width_mm,
                'height_mm': height_mm,
                'area_mm2': area_mm2, # NEW PROFILE METRIC
                'bounding_box': (x, y, w, h)
            })

        return all_measurements

    def take_snapshot(self, frame, measurements):
        """Save measurement snapshot to file with overlaid dimensions and statistics."""
        snapshot = frame.copy()
        
        widths_mm = [m['width_mm'] for m in measurements if m['width_mm'] is not None]
        heights_mm = [m['height_mm'] for m in measurements if m['height_mm'] is not None]
        areas_mm2 = [m['area_mm2'] for m in measurements if m['area_mm2'] is not None]

        if not widths_mm:
            print("❌ Cannot save snapshot: No valid measurements found.")
            return
            
        # Calculate statistics
        avg_w = statistics.mean(widths_mm)
        var_w = statistics.variance(widths_mm) if len(widths_mm) > 1 else 0.0
        avg_h = statistics.mean(heights_mm)
        var_h = statistics.variance(heights_mm) if len(heights_mm) > 1 else 0.0
        avg_area = statistics.mean(areas_mm2)

        # Draw individual boxes
        for measurement in measurements:
            x, y, w, h = measurement['bounding_box']
            color = (0, 255, 0) if measurement['id'] == 1 else (255, 255, 0) if measurement['id'] == 2 else (0, 0, 255)
            cv2.rectangle(snapshot, (x, y), (x + w, y + h), color, 3)

        # Draw overall statistics
        text_w = f"Avg W: {avg_w:.2f} mm | Var W: {var_w:.2f}"
        text_h = f"Avg H: {avg_h:.2f} mm | Var H: {var_h:.2f}"
        text_area = f"Avg Area: {avg_area:.2f} mm^2"
        
        cv2.putText(snapshot, text_w, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(snapshot, text_h, (50, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(snapshot, text_area, (50, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
        filename = os.path.join(self.snapshot_folder, f"bead_stats_{timestamp}.jpg")
        cv2.imwrite(filename, snapshot)
        print(f"📸 Snapshot saved: {filename}")

    def run(self):
        """Main loop"""
        current_measurements = None

        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("❌ Failed to grab frame")
                break

            key = input("Command (c=calibrate, m=measure, s=snapshot, q=quit): ").strip().lower()
            if key == 'q':
                break
            elif key == 'c':
                self.calibrate(frame.copy())
            elif key == 'm':
                measurements = self.measure_bead(frame.copy(), num_beads=3)
                if measurements:
                    current_measurements = measurements
                    
                    widths_mm = [m['width_mm'] for m in measurements if m['width_mm'] is not None]
                    heights_mm = [m['height_mm'] for m in measurements if m['height_mm'] is not None]
                    areas_mm2 = [m['area_mm2'] for m in measurements if m['area_mm2'] is not None]


                    if len(widths_mm) >= 3:
                        avg_w = statistics.mean(widths_mm)
                        var_w = statistics.variance(widths_mm)
                        avg_h = statistics.mean(heights_mm)
                        var_h = statistics.variance(heights_mm)
                        avg_area = statistics.mean(areas_mm2)


                        print("\n" + "="*40)
                        print("       📊 Weld Bead Quality Report (MM)")
                        print("="*40)
                        print(f"Total Beads Measured: {len(widths_mm)}")
                        print(f"Average Width: {avg_w:.2f} mm | Variance: {var_w:.2f}")
                        print(f"Average Height: {avg_h:.2f} mm | Variance: {var_h:.2f}")
                        print(f"Average Area: {avg_area:.2f} mm²")
                        print("="*40 + "\n")

                    # Print individual measurements
                    for m in measurements:
                        print(f"Bead {m['id']}: W={m['width_mm']:.2f} mm, H={m['height_mm']:.2f} mm, Area={m['area_mm2']:.2f} mm²")
            
            elif key == 's':
                if current_measurements:
                    self.take_snapshot(frame.copy(), current_measurements)
                else:
                    print("❌ No measurement available. Please measure first (m).")

        self.cap.release()
        print("✅ Application closed")

if __name__ == "__main__":
    print("🎯 Starting Bead Measurement Tool...")
    measurer = BeadMeasurer(camera_index=0) 
    measurer.run()
