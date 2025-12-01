import os
from PIL import Image
import torch
import torchvision.transforms as T
import numpy as np

def save_image_tensor(tensor, path):
    """
    tensor: torch.Tensor HxWxC in [-1,1] or CxHxW
    """
    if tensor.ndim == 3 and tensor.shape[0] <= 4:  # CxHxW
        tensor = tensor.permute(1,2,0)
    arr = tensor.detach().cpu().numpy()
    arr = (arr + 1.0) * 127.5
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    im = Image.fromarray(arr)
    im.save(path)
