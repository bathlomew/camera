import cv2

def list_cameras(max_index=10):
    available = []
    print("🔍 Scanning for connected cameras...\n")
    
    for i in range(max_index):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                print(f"✅ Camera found at index: {i}")
                available.append(i)
        cap.release()
    
    if not available:
        print("❌ No cameras detected.")
    else:
        print("\n✅ Available camera indexes:", available)

    return available

list_cameras()
