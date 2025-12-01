"""
Simple utility to check alignment, optionally resize and copy to data/ directories.
"""
import argparse
from pathlib import Path
from PIL import Image
import shutil

def prepare(rgb_dir, ir_dir, out_rgb, out_ir, size=512):
    rgb_dir = Path(rgb_dir)
    ir_dir = Path(ir_dir)
    out_rgb = Path(out_rgb)
    out_ir = Path(out_ir)
    out_rgb.mkdir(parents=True, exist_ok=True)
    out_ir.mkdir(parents=True, exist_ok=True)

    rgb_files = sorted([p for p in rgb_dir.iterdir() if p.suffix.lower() in [".png", ".jpg", ".jpeg"]])
    ir_files = sorted([p for p in ir_dir.iterdir() if p.suffix.lower() in [".png", ".jpg", ".jpeg"]])

    assert len(rgb_files) == len(ir_files), "Counts differ. Ensure aligned pairs."

    for r, i in zip(rgb_files, ir_files):
        assert r.name == i.name, f"Filename mismatch: {r.name} != {i.name} (you can rename to align)"
        im_r = Image.open(r).convert("RGB").resize((size, size), Image.LANCZOS)
        im_i = Image.open(i).convert("L").resize((size, size), Image.LANCZOS)
        im_r.save(out_rgb / r.name)
        im_i.save(out_ir / i.name)
    print("Prepared dataset:", len(rgb_files), "pairs")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rgb_dir", required=True)
    parser.add_argument("--ir_dir", required=True)
    parser.add_argument("--out_rgb", default="data/rgb")
    parser.add_argument("--out_ir", default="data/ir")
    parser.add_argument("--size", type=int, default=512)
    args = parser.parse_args()
    prepare(args.rgb_dir, args.ir_dir, args.out_rgb, args.out_ir, args.size)
