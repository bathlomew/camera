import cv2
import numpy as np
import time
import os

class BeadMeasurer:
    def __init__(self, camera_index=0):  # Changed from 2 to 0
        self.cap = cv2.VideoCapture(camera_index)
        self.reference_object_width = 2.0  # Reference object width in cm (coin, card, etc.)
        self.ppm = None  # Pixels per cm
        self.calibration_done = False
        self.snapshot_count = 0
        self.snapshot_folder = "bead_measurements"
        
        # Create snapshots folder if it doesn't exist
        if not os.path.exists(self.snapshot_folder):
            os.makedirs(self.snapshot_folder)
        
        if not self.cap.isOpened():
            print("❌ Cannot open camera")
            exit()
            
        print("🎯 Bead Measurement Tool Started!")
        print("📏 CALIBRATION: Press 'c' and select reference object")
        print("📐 MEASURE: Press 'm' to measure bead")
        print("📸 SNAP: Press 's' to save picture with measurements")
        print("❌ QUIT: Press 'q' to exit")
        
    def calibrate(self, frame):
        """Manual calibration using a reference object"""
        print("\n📏 CALIBRATION INSTRUCTIONS:")
        print("1. Place a reference object of known size (coin, ruler, etc.)")
        print("2. Draw a rectangle around the WIDTH of the reference object")
        print("3. Enter the actual width in centimeters")
        
        # Show instructions on frame
        instructions_frame = frame.copy()
        cv2.putText(instructions_frame, "Draw rectangle around REFERENCE OBJECT", (50, 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(instructions_frame, "Press SPACE to confirm, ESC to cancel", (50, 80), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        roi = cv2.selectROI("CALIBRATION: Select Reference Object", instructions_frame, showCrosshair=True, fromCenter=False)
        cv2.destroyWindow("CALIBRATION: Select Reference Object")
        
        x, y, w, h = roi
        
        if w > 10 and h > 10:  # Minimum size validation
            # Get reference object width from user
            print(f"📏 Selected width: {w} pixels")
            try:
                ref_width = float(input("Enter the actual width of reference object in cm (e.g., 2.0 for USB port, 2.4 for coin): "))
                self.reference_object_width = ref_width
                self.ppm = w / self.reference_object_width
                self.calibration_done = True
                print(f"✅ Calibration complete: {self.ppm:.2f} pixels per cm")
                
                # Show calibration confirmation
                calibrated_frame = frame.copy()
                cv2.rectangle(calibrated_frame, (x, y), (x+w, y+h), (0, 255, 255), 3)
                cv2.putText(calibrated_frame, f"CALIBRATED: {self.ppm:.1f} px/cm", (x, y-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.putText(calibrated_frame, f"Reference: {self.reference_object_width} cm", (x, y-40), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                cv2.imshow("Calibration Complete", calibrated_frame)
                cv2.waitKey(2000)
                cv2.destroyWindow("Calibration Complete")
                
                return True
            except ValueError:
                print("❌ Invalid input. Please enter a valid number.")
                return False
        else:
            print("❌ Calibration cancelled or invalid selection")
            return False
    
    def measure_bead(self, frame):
        """Manual measurement of bead"""
        if not self.calibration_done:
            print("❌ Please calibrate first (press 'c')")
            return None, None, None, None
        
        print("\n📐 MEASUREMENT INSTRUCTIONS:")
        print("1. Draw a rectangle around the entire bead")
        print("2. Make sure to include the full diameter")
        
        # Show instructions on frame
        instructions_frame = frame.copy()
        cv2.putText(instructions_frame, "Draw rectangle around BEAD", (50, 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(instructions_frame, "Press SPACE to confirm, ESC to cancel", (50, 80), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        roi = cv2.selectROI("MEASURE: Select Bead", instructions_frame, showCrosshair=True, fromCenter=False)
        cv2.destroyWindow("MEASURE: Select Bead")
        
        x, y, w, h = roi
        
        if w > 5 and h > 5:  # Minimum size validation for beads
            print(f"✅ Measurement taken: {w} x {h} pixels")
            return x, y, w, h
        else:
            print("❌ Measurement cancelled or invalid selection")
            return None, None, None, None
    
    def calculate_real_world_size(self, width_px, height_px):
        """Convert pixel measurements to real-world units"""
        if not self.calibration_done or self.ppm is None:
            return None, None
            
        width_cm = width_px / self.ppm
        height_cm = height_px / self.ppm
        
        return width_cm, height_cm
    
    def take_snapshot(self, frame, x, y, w, h):
        """Take a snapshot with clear measurements displayed at the bottom"""
        snapshot = frame.copy()
        
        # Draw bounding box around bead (thicker line for visibility)
        cv2.rectangle(snapshot, (x, y), (x + w, y + h), (0, 255, 0), 3)
        
        # Add crosshair in the center of the bead for better focus
        center_x, center_y = x + w//2, y + h//2
        cv2.drawMarker(snapshot, (center_x, center_y), (255, 0, 0), cv2.MARKER_CROSS, 20, 2)
        
        # Calculate real-world size
        width_cm, height_cm = self.calculate_real_world_size(w, h)
        
        # Create measurement display at the BOTTOM of the image
        display_y = snapshot.shape[0] - 100  # Position at bottom
        
        # Draw semi-transparent background for measurements at bottom
        overlay = snapshot.copy()
        cv2.rectangle(overlay, (0, display_y), (snapshot.shape[1], snapshot.shape[0]), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.8, snapshot, 0.2, 0, snapshot)
        
        # Draw border around measurement area
        cv2.rectangle(snapshot, (0, display_y), (snapshot.shape[1], snapshot.shape[0]), (255, 255, 255), 2)
        
        # Display measurements in clear, large text at bottom
        if width_cm is not None and height_cm is not None:
            # Center the text horizontally
            text_x = snapshot.shape[1] // 2 - 200
            
            # Main measurement display
            cv2.putText(snapshot, "BEAD MEASUREMENTS", (text_x, display_y + 25), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            
            cv2.putText(snapshot, f"WIDTH  = {width_cm:.2f} cm", (text_x, display_y + 55), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 3)
            
            cv2.putText(snapshot, f"HEIGHT = {height_cm:.2f} cm", (text_x + 400, display_y + 55), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 255), 3)
            
            # Add pixel values as reference
            cv2.putText(snapshot, f"Pixel size: {w} x {h}", (text_x, display_y + 85), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        else:
            text_x = snapshot.shape[1] // 2 - 150
            cv2.putText(snapshot, "CALIBRATION REQUIRED", (text_x, display_y + 40), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        
        # Add timestamp at bottom right
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(snapshot, f"Measured: {timestamp}", (snapshot.shape[1] - 300, display_y + 85), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        # Save the snapshot
        self.snapshot_count += 1
        filename = f"{self.snapshot_folder}/bead_{self.snapshot_count:03d}.jpg"
        cv2.imwrite(filename, snapshot)
        print(f"📸 Snapshot saved: {filename}")
        
        # Show confirmation
        cv2.imshow("Bead Snapshot - Press any key", snapshot)
        cv2.waitKey(0)
        cv2.destroyWindow("Bead Snapshot - Press any key")
        
        return snapshot
    
    def draw_live_display(self, frame, measurement_data=None):
        """Draw the live display with instructions"""
        display_frame = frame.copy()
        
        # Header background
        cv2.rectangle(display_frame, (0, 0), (frame.shape[1], 120), (0, 0, 0), -1)
        
        # Title
        cv2.putText(display_frame, "BEAD MEASUREMENT TOOL", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        
        # Calibration status
        cal_status = "CALIBRATED" if self.calibration_done else "NOT CALIBRATED"
        cal_color = (0, 255, 0) if self.calibration_done else (0, 0, 255)
        cv2.putText(display_frame, f"Calibration: {cal_status}", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, cal_color, 2)
        
        if self.calibration_done:
            cv2.putText(display_frame, f"Scale: {self.ppm:.1f} px/cm", (10, 85), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Display current measurement if available
        if measurement_data:
            x, y, w, h, width_cm, height_cm = measurement_data
            cv2.rectangle(display_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # Add center marker
            center_x, center_y = x + w//2, y + h//2
            cv2.drawMarker(display_frame, (center_x, center_y), (255, 0, 0), cv2.MARKER_CROSS, 15, 2)
            
            # Show live measurements
            info_x, info_y = frame.shape[1] - 350, 50
            cv2.rectangle(display_frame, (info_x-10, 30), (frame.shape[1]-10, 120), (0, 0, 0), -1)
            cv2.rectangle(display_frame, (info_x-10, 30), (frame.shape[1]-10, 120), (255, 255, 255), 1)
            
            cv2.putText(display_frame, "CURRENT BEAD MEASUREMENT:", (info_x, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            cv2.putText(display_frame, f"Width: {w}px ({width_cm:.2f}cm)", (info_x, 70), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            cv2.putText(display_frame, f"Height: {h}px ({height_cm:.2f}cm)", (info_x, 90), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)
        
        # Instructions at bottom
        instructions = [
            "CONTROLS:",
            "'c' - Calibrate with reference object",
            "'m' - Measure bead", 
            "'s' - Take snapshot",
            "'q' - Quit"
        ]
        
        for i, instruction in enumerate(instructions):
            cv2.putText(display_frame, instruction, (10, frame.shape[0] - 100 + i*20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        return display_frame
    
    def run(self):
        """Main application loop"""
        current_measurement = None
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("❌ Failed to grab frame")
                break
            
            # Draw the live display
            display_frame = self.draw_live_display(frame, current_measurement)
            cv2.imshow("Bead Measurement Tool", display_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('c'):
                # Calibrate
                success = self.calibrate(frame.copy())
                if success:
                    current_measurement = None  # Reset measurement after calibration
            elif key == ord('m'):
                # Measure bead
                if not self.calibration_done:
                    print("❌ Please calibrate first (press 'c')")
                else:
                    x, y, w, h = self.measure_bead(frame.copy())
                    if x is not None:
                        width_cm, height_cm = self.calculate_real_world_size(w, h)
                        current_measurement = (x, y, w, h, width_cm, height_cm)
                        print(f"📐 Bead Measurement: Width = {width_cm:.2f} cm, Height = {height_cm:.2f} cm")
            elif key == ord('s'):
                # Take snapshot
                if current_measurement:
                    x, y, w, h, width_cm, height_cm = current_measurement
                    self.take_snapshot(frame.copy(), x, y, w, h)
                else:
                    print("❌ No measurement available. Please measure first (press 'm')")
            
        self.cap.release()
        cv2.destroyAllWindows()
        print("✅ Application closed")

# Usage
if __name__ == "__main__":
    print("🎯 Starting Bead Measurement Tool...")
    print("💡 Tip: Use a coin (2.4cm) or credit card (8.5cm) as reference for calibration")
    measurer = BeadMeasurer(camera_index=0)  # Changed from 2 to 0
    measurer.run()
