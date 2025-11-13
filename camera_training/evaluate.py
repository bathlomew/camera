# Inside evaluate.py

from ultralytics import YOLO
import os

# 1. Configuration
MODEL_PATH = '/home/bathlomew/camera/camera_training/weld_bead_detector/v1_small_data_run2/weights/best.pt'

# ⚠️ NOW USE YOUR EXISTING FILE ⚠️
DATA_YAML_PATH = 'data.yaml' 

# 2. Load the model
try:
    model = YOLO(MODEL_PATH)
except Exception as e:
    print(f"❌ ERROR: Failed to load model. Check MODEL_PATH. Error: {e}")
    exit()

print("--- Running Model Evaluation for a Single Image ---")

# 3. Run validation/evaluation on the 'test' split defined in data.yaml
# This will now use the single image you linked to 'test: images/test'
metrics = model.val(
    data=DATA_YAML_PATH, 
    split='test' 
)

# ... (rest of the printing code) ...
