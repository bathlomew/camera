import cv2
import os
import glob

# --- Configuration ---
# Path to your images and where labels will be saved
BASE_DIR = "camera_training"
IMAGE_DIR = os.path.join(BASE_DIR, "images/test")
LABEL_DIR = os.path.join(BASE_DIR, "labels/test")
CLASS_NAME = 'weld_bead'
CLASS_ID = 0 # YOLO class ID starts at 0

# --- Global Variables for Mouse Tracking ---
ref_point = [] # To store the (x, y) coordinates of the two clicks
cropping = False # Flag to track if we are currently drawing a box
current_img = None # Stores the current image being displayed
img_w, img_h = 0, 0 # Stores the dimensions of the current image

# --- YOLO Conversion Function ---
def convert_to_yolo_format(x_start, y_start, x_end, y_end, img_w, img_h):
    """Converts pixel coordinates to normalized YOLO format."""
    # Ensure coordinates are in order (top-left, bottom-right)
    x1 = min(x_start, x_end)
    y1 = min(y_start, y_end)
    x2 = max(x_start, x_end)
    y2 = max(y_start, y_end)
    
    # Calculate center, width, and height in pixels
    w_pixel = x2 - x1
    h_pixel = y2 - y1
    x_center_pixel = x1 + w_pixel / 2
    y_center_pixel = y1 + h_pixel / 2

    # Normalize coordinates (0 to 1)
    x_center_norm = x_center_pixel / img_w
    y_center_norm = y_center_pixel / img_h
    w_norm = w_pixel / img_w
    h_norm = h_pixel / img_h
    
    # Format as a YOLO label string
    return f"{CLASS_ID} {x_center_norm:.6f} {y_center_norm:.6f} {w_norm:.6f} {h_norm:.6f}\n"

# --- Mouse Callback Function ---
def click_and_crop(event, x, y, flags, param):
    """Handles mouse clicks to define bounding box corners."""
    global ref_point, cropping, current_img, img_w, img_h

    if event == cv2.EVENT_LBUTTONDOWN:
        # First click: start drawing
        ref_point = [(x, y)]
        cropping = True
        
    elif event == cv2.EVENT_LBUTTONUP:
        # Second click: stop drawing and process
        ref_point.append((x, y))
        cropping = False
        
        # Draw the final rectangle on the image display
        cv2.rectangle(current_img, ref_point[0], ref_point[1], (0, 255, 0), 2)
        cv2.imshow("Annotator", current_img)

        # Convert to YOLO format and print
        yolo_line = convert_to_yolo_format(
            ref_point[0][0], ref_point[0][1], ref_point[1][0], ref_point[1][1], img_w, img_h
        )
        print(f"✅ BBox Added: {yolo_line.strip()}")
        
        # Save the line to the current label file (append mode)
        label_filepath = param['label_path']
        with open(label_filepath, 'a') as f:
            f.write(yolo_line)
        
        # Reset points for the next box on the same image
        ref_point = []


# --- Main Annotation Loop ---
def main_annotator():
    global current_img, img_w, img_h
    
    # Ensure directories exist
    os.makedirs(LABEL_DIR, exist_ok=True)
    if not os.path.exists(IMAGE_DIR):
        print(f"❌ Error: Image directory not found: {IMAGE_DIR}")
        return

    # Get a list of all images to annotate
    image_paths = sorted(glob.glob(os.path.join(IMAGE_DIR, "*.jpg"))) # Adjust extension if needed

    if not image_paths:
        print(f"⚠️ No images found in: {IMAGE_DIR}")
        return

    cv2.namedWindow("Annotator")
    cv2.setMouseCallback("Annotator", click_and_crop, param={'label_path': None})

    print("\n--- Starting Manual YOLO Labeler ---")
    print("INSTRUCTIONS:")
    print("  1. Click and drag to draw a bounding box around a weld bead.")
    print("  2. Repeat for all beads in the image.")
    print("  3. Press 'n' to move to the NEXT image (saves all boxes).")
    print("  4. Press 'r' to RESTART labeling for the current image.")
    print("  5. Press 'q' to QUIT and exit.")

    for i, image_path in enumerate(image_paths):
        filename = os.path.basename(image_path)
        base_name = os.path.splitext(filename)[0]
        label_filepath = os.path.join(LABEL_DIR, f"{base_name}.txt")
        
        print(f"\n--- Annotating {i+1}/{len(image_paths)}: {filename} ---")
        
        # Load the image and get dimensions
        img = cv2.imread(image_path)
        if img is None:
            print(f"Skipping corrupt image: {filename}")
            continue

        img_h, img_w = img.shape[:2]
        current_img = img.copy()
        
        # Pass the label path to the mouse handler for saving
        cv2.setMouseCallback("Annotator", click_and_crop, param={'label_path': label_filepath})

        # Clear existing label file (Start fresh for this image)
        if os.path.exists(label_filepath):
             os.remove(label_filepath)
             print(f"Deleted old label file: {label_filepath}")


        while True:
            # Display the image (or the copy with drawn boxes)
            cv2.imshow("Annotator", current_img)
            
            # Wait for key press
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('n'): # 'n' for next image
                break
            
            elif key == ord('r'): # 'r' for restart current image
                print("\nRestarting annotation for current image...")
                # Clear the drawing and label file
                current_img = img.copy() 
                if os.path.exists(label_filepath):
                    os.remove(label_filepath)
                cv2.imshow("Annotator", current_img)
            
            elif key == ord('q'): # 'q' for quit
                print("Exiting application.")
                cv2.destroyAllWindows()
                return

    cv2.destroyAllWindows()
    print("\nAnnotation complete for all images!")

if __name__ == "__main__":
    main_annotator()
