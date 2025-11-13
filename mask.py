import cv2
import numpy as np
import matplotlib.pyplot as plt

# --- Configuration ---
# NOTE: The path 'images/beads.jpg' is a local filesystem path and is not accessible.
# We are using an available uploaded image file name instead.
INPUT_IMAGE = "11.11.2025_02.24.13_REC.jpg"
# Threshold value (pixels above this value will be 0 (black) in the mask)
THRESHOLD_VALUE = 120
# --- End Configuration ---

def generate_and_display_mask(image_path, threshold):
    """
    Loads an image, applies a binary inverse threshold to create a mask,
    and displays the original image and the generated mask side-by-side.
    """
    print(f"Loading image: {image_path}...")

    # Load the image in color
    # The image path is expected to be a file name of an uploaded file.
    img = cv2.imread(image_path)

    if img is None:
        print(f"ERROR: Could not load image from '{image_path}'.")
        print("The script will generate a simple placeholder mask instead.")
        # Create a simple dummy image and mask for demonstration if load fails
        img = np.zeros((300, 450, 3), dtype=np.uint8)
        cv2.putText(img, "Image Load Failed", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Create a contrasting placeholder mask
        mask = np.zeros((300, 450), dtype=np.uint8)
        mask[75:225, 100:350] = 255 # White rectangle on a black background
    else:
        # 1. Convert the image to grayscale
        gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # 2. Apply a binary inverse threshold to create the mask
        # cv2.THRESH_BINARY_INV means:
        #   - Pixels in the gray_img > THRESHOLD_VALUE become 0 (black).
        #   - Pixels <= THRESHOLD_VALUE become 255 (white).
        # This is useful for segmenting dark objects on a lighter background (like text on paper).
        _, mask = cv2.threshold(gray_img, threshold, 255, cv2.THRESH_BINARY_INV)

    # Convert BGR to RGB for correct display with matplotlib
    if img is not None and len(img.shape) == 3:
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    else:
        img_rgb = img 

    # --- Displaying the results ---
    plt.figure(figsize=(12, 6))

    plt.subplot(1, 2, 1)
    if 'img_rgb' in locals() and img_rgb is not None:
        plt.imshow(img_rgb)
    plt.title('Original Image')
    plt.axis('off')

    plt.subplot(1, 2, 2)
    # Use 'gray' colormap to display the mask correctly (white/black)
    plt.imshow(mask, cmap='gray')
    plt.title(f'Generated Binary Mask (Threshold: {threshold})')
    plt.axis('off')

    plt.show()


if __name__ == "__main__":
    generate_and_display_mask(INPUT_IMAGE, THRESHOLD_VALUE)

    # Optional: How to apply the mask to the original image
    # Note: This is an extra step for demonstration
    try:
        img = cv2.imread(INPUT_IMAGE)
        if img is not None:
            gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            _, mask = cv2.threshold(gray_img, THRESHOLD_VALUE, 255, cv2.THRESH_BINARY_INV)

            # Apply the mask: only the white areas of the mask are visible in the result
            masked_result = cv2.bitwise_and(img, img, mask=mask)
            masked_result_rgb = cv2.cvtColor(masked_result, cv2.COLOR_BGR2RGB)

            plt.figure(figsize=(6, 6))
            plt.imshow(masked_result_rgb)
            plt.title('Masked Result (Original Image + Mask)')
            plt.axis('off')
            plt.show()
    except Exception as e:
        print(f"Could not perform final masking operation: {e}")
