import cv2

# Open the camera (use your external camera index, e.g., 2)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Cannot open camera")
    exit()

print("Press 's' to select the region around your object and measure it.")
while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to grab frame")
        break

    cv2.imshow("Camera Feed - Press 's' to select ROI", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('s'):
        # Pause and let user draw rectangle
        roi = cv2.selectROI("Select Object", frame, showCrosshair=True)
        x, y, w, h = roi
        print(f"ROI selected: x={x}, y={y}, width={w}, height={h}")

        # Draw green rectangle for confirmation
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.imshow("Object Selected", frame)

        # Calculate width and height in pixels
        print(f"Object size (pixels): width={w}, height={h}")

        cv2.waitKey(0)
        break

    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
