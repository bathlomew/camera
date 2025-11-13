from ultralytics import YOLO

# ... (other imports and configuration) ...

# --- Configuration ---
DATA_YAML_PATH = 'data.yaml' 
MODEL_NAME = 'yolov8n.pt'  
EPOCHS = 100               # Increased epochs
IMG_SIZE = 640             
PROJECT_NAME = 'weld_bead_detector' 
EXPERIMENT_NAME = 'v1_small_data_run'

# ... (rest of the script) ...

# 2. Start the training process
results = model.train(
    data=DATA_YAML_PATH,        
    epochs=EPOCHS,              
    imgsz=IMG_SIZE,             
    batch=4,                   # 👈 Set to a very small number (1, 2, or 4)
    project=PROJECT_NAME,       
    name=EXPERIMENT_NAME,       
)
# ...
