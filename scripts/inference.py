"""
Simple inference: accepts an RGB image, produces predicted IR.

Usage:
python scripts/inference.py --config configs/config.yaml --input_image example_rgb.png --output outputs/predicted_ir.png
"""
import argparse
import yaml
from pathlib import Path
from PIL import Image
import torch
from diffusers import DiffusionPipeline, ControlNetModel
from src.utils import save_image_tensor
import torchvision.transforms as T

def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def preprocess(image_path, resolution):
    img = Image.open(image_path).convert("RGB")
    t = T.Compose([
        T.Resize((resolution, resolution)),
        T.ToTensor(),
        T.Normalize([0.5]*3, [0.5]*3)
    ])
    return t(img).unsqueeze(0)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--input_image", required=True)
    parser.add_argument("--output", default="outputs/predicted_ir.png")
    args = parser.parse_args()
    conf = load_config(args.config)

    pipe = DiffusionPipeline.from_pretrained(conf["model"]["pretrained_pipeline"], torch_dtype=torch.float16).to("cuda")
    # if you fine-tuned unet/controlnet you should load those weights into pipe.unet / pipe.controlnet
    # e.g. pipe.unet = UNet2DConditionModel.from_pretrained("outputs/rgb2ir/final/unet")
    # and if controlnet used: pipe.controlnet = ControlNetModel.from_pretrained("outputs/rgb2ir/final/controlnet")

    # If you saved checkpoints, change load paths accordingly:
    final_unet_path = Path(conf["training"]["output_dir"]) / "final" / "unet"
    final_controlnet_path = Path(conf["training"]["output_dir"]) / "final" / "controlnet"

    if final_unet_path.exists():
        print("Loading fine-tuned U-Net from", final_unet_path)
        pipe.unet = pipe.unet.from_pretrained(str(final_unet_path))
    if final_controlnet_path.exists():
        print("Loading fine-tuned ControlNet from", final_controlnet_path)
        pipe.controlnet = ControlNetModel.from_pretrained(str(final_controlnet_path)).to(pipe.device)

    rgb_tensor = preprocess(args.input_image, conf["training"]["resolution"]).to(pipe.device)

    # The pipeline expects a PIL image for `image` argument (image-to-image pipelines).
    # Many pre-trained pipelines accept `image`+`control_image`. To be safe, convert tensor -> PIL:
    rgb_pil = T.ToPILImage()( (rgb_tensor.squeeze(0).cpu() * 0.5 + 0.5) )

    out = pipe(
        image=rgb_pil,
        control_image=rgb_pil if hasattr(pipe, "controlnet") and pipe.controlnet is not None else None,
        num_inference_steps=conf["training"]["num_inference_steps"],
        guidance_scale=conf["training"]["guidance_scale"]
    )

    # result is a list of PIL images (RGB). IR is usually single-channel; we saved 3-channel IR training targets.
    result_pil = out.images[0].convert("RGB")
    # Convert to grayscale to mimic IR if you want:
    result_ir = result_pil.convert("L")
    result_ir.save(args.output)
    print("Saved to", args.output)

if __name__ == "__main__":
    main()
