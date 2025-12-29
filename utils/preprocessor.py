# utils/preprocessor.py
from typing import Tuple
import numpy as np
from PIL import Image

# Set this to whatever size your model expects (common: 224, 256)
TARGET_SIZE = (224, 224)

def preprocess_image(pil_image: Image.Image, target_size: Tuple[int,int]=TARGET_SIZE):
    """
    Convert a PIL.Image to a numpy batch suitable for model.predict:
      - resize to target_size
      - convert to RGB
      - scale to [0,1] (if your model expects different normalization, change here)
      - add batch dimension -> shape (1, H, W, 3)
    """
    img = pil_image.convert("RGB")
    img = img.resize(target_size, Image.BILINEAR)
    arr = np.asarray(img).astype("float32") / 255.0
    # If your model was trained with mean subtraction or other normalization,
    # apply it here (e.g., arr = (arr - mean) / std)
    arr = np.expand_dims(arr, axis=0)
    return arr
