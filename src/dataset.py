import os
from PIL import Image
from pathlib import Path
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T

class PairedRGBIRDataset(Dataset):
    """
    Loads aligned RGB and IR pairs.
    IR images are converted to single-channel and expanded to 3 channels,
    because diffusion backbones often expect 3-channel targets.
    """

    def __init__(self, rgb_dir, ir_dir, resolution=512):
        self.rgb_dir = Path(rgb_dir)
        self.ir_dir = Path(ir_dir)
        self.rgb_paths = sorted([p for p in self.rgb_dir.iterdir() if p.suffix.lower() in [".png", ".jpg", ".jpeg"]])
        self.ir_paths = sorted([p for p in self.ir_dir.iterdir() if p.suffix.lower() in [".png", ".jpg", ".jpeg"]])
        assert len(self.rgb_paths) == len(self.ir_paths), "RGB and IR counts must match and be aligned"
        self.resolution = resolution

        self.rgb_transform = T.Compose([
            T.Resize((resolution, resolution)),
            T.ToTensor(),  # [0,1]
            T.Normalize([0.5]*3, [0.5]*3)
        ])
        self.ir_transform = T.Compose([
            T.Resize((resolution, resolution)),
            T.Grayscale(num_output_channels=1),
            T.ToTensor(),
            T.Normalize([0.5], [0.5])
        ])

    def __len__(self):
        return len(self.rgb_paths)

    def __getitem__(self, idx):
        rgb_path = self.rgb_paths[idx]
        ir_path = self.ir_paths[idx]
        # optional: validate same filename
        if rgb_path.name != ir_path.name:
            # you can still proceed if order is correct, but warn
            # For safety, prefer aligned filenames.
            pass

        rgb = Image.open(rgb_path).convert("RGB")
        ir = Image.open(ir_path).convert("L")

        rgb_t = self.rgb_transform(rgb)        # 3 x H x W
        ir_t = self.ir_transform(ir)          # 1 x H x W
        # replicate IR to 3 channels to match model's expected channels
        ir3 = ir_t.repeat(3, 1, 1)

        return {
            "rgb": rgb_t,        # conditioning image as tensor [-1,1]
            "ir": ir3            # target image as tensor [-1,1]
        }
