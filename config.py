# config.py
SIGNS = ["hello", "good", "peace", "ok", "stop"]
NUM_CLASSES    = len(SIGNS)
IMG_SIZE       = 64
SEQ_LEN        = 1
DATA_DIR       = "data"
MODEL_PATH     = "model.pth"
CLIPS_PER_SIGN = 60
EPOCHS         = 40
BATCH_SIZE     = 8
LEARNING_RATE  = 0.001
CONFIDENCE     = 0.75
SPEAK_FRAMES   = 4