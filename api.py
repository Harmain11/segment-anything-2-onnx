from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image
import numpy as np
from sam2.build_sam import build_sam2
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
import matplotlib.pyplot as plt
import torch
import os

app = FastAPI()

# Initialize the model
checkpoint = "checkpoints/sam2.1_hiera_tiny.pt"
model_cfg = "sam2_configs/sam2_hiera_t.yaml"
device = "cuda" if torch.cuda.is_available() else "cpu"

sam2 = build_sam2(model_cfg, checkpoint, device=device)
mask_generator = SAM2AutomaticMaskGenerator(sam2)

# API endpoint for segmentation
@app.post("/segment")
async def segment_image(file: UploadFile = File(...)):
    try:
        # Read the uploaded file
        image = Image.open(file.file).convert("RGB")
        image_np = np.array(image)

        # Generate segmentation masks
        result = mask_generator.generate(image_np)

        # Prepare masks to display
        masks = [mask['segmentation'] for mask in result]
        mask_preview = []

        for i, mask in enumerate(masks):
            plt.figure(figsize=(4, 4))
            plt.imshow(mask, cmap="gray")
            plt.title(f"Segment {i+1}")
            plt.axis("off")
            img_path = f"/content/segment_{i+1}.png"
            plt.savefig(img_path, bbox_inches="tight")
            mask_preview.append(img_path)
            plt.close()

        return {"segments": len(masks), "preview_paths": mask_preview}
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)

# API endpoint for colorization
@app.post("/colorize")
async def colorize_segment(segment_index: int, color: str, file: UploadFile = File(...)):
    try:
        # Read the uploaded file
        image = Image.open(file.file).convert("RGB")
        image_np = np.array(image)

        # Generate segmentation masks
        result = mask_generator.generate(image_np)
        masks = [mask['segmentation'] for mask in result]

        if segment_index >= len(masks):
            return JSONResponse(content={"error": "Invalid segment index."}, status_code=400)

        # Extract RGB values
        rgb_color = tuple(map(int, color.split(",")))

        # Apply overlay
        mask = masks[segment_index]
        alpha = 0.5
        for c in range(3):  # Loop through RGB channels
            image_np[:, :, c] = np.where(
                mask, (1 - alpha) * image_np[:, :, c] + alpha * rgb_color[c], image_np[:, :, c]
            )

        # Save the result
        result_path = "/content/colored_segment.png"
        Image.fromarray(image_np).save(result_path)

        return {"message": "Color applied successfully.", "result_path": result_path}
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)
