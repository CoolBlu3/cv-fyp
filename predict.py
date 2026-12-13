import os

import cv2
import torch
import numpy as np
import segmentation_models_pytorch as smp
from PIL import Image, ImageOps

from utils import get_device

def run_prediction():
    # 1. Set the device (uses Mac GPU if available)
    device = get_device()
    print(f"Using device: {device}")

    # 2. Re-create the exact same model architecture
    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,  # No need for ImageNet weights because we are loading yours
        in_channels=3,
        classes=1,             # Binary segmentation
    ).to(device)

    # 3. Load your saved weights into the model
    model.load_state_dict(torch.load("best_model.pth", map_location=device))
    
    # 4. Put model into evaluation mode (turns off training-specific behavior)
    model.eval()

    preprocessing_fn = smp.encoders.get_preprocessing_fn("resnet34", "imagenet")

    # 5. Pick a test image from your dataset (or any new road photo)
    # Change this path to point to any image you want to test
    test_image_path = "./CRACK500/testcrop/testcrop/20160415_191330_1281_721.jpg" 

    try:
        pil_img = Image.open(test_image_path)
        pil_img = ImageOps.exif_transpose(pil_img)  # Auto-rotates image correctly
        image_rgb = np.array(pil_img.convert('RGB')) # Convert directly to RGB
    except Exception as e:
        print(f"Error loading image: {e}")
        return

    # 5. Get height & width AFTER rotation so dimensions match
    h, w, _ = image_rgb.shape

    # 6. Preprocess image
    img_resized = cv2.resize(image_rgb, (512, 512))
    img_preprocessed = preprocessing_fn(img_resized)
    
    img_tensor = torch.tensor(img_preprocessed, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to(device)

    # 7. Run prediction
    with torch.no_grad():
        with torch.autocast(device_type="mps", dtype=torch.float16):
            output = model(img_tensor)
            preds = torch.sigmoid(output)
            
        # Threshold at 0.3 to catch faint crack lines
        pred_mask = (preds > 0.3).float()

    # 8. Post-process mask
    pred_mask_np = pred_mask.squeeze().cpu().numpy() * 255
    pred_mask_np = pred_mask_np.astype(np.uint8)
    pred_mask_resized = cv2.resize(pred_mask_np, (w, h))

    # 7. Create Red Overlay Image on Original Photo
    overlay_rgb = image_rgb.copy()
    # Highlight predicted crack pixels in RED
    overlay_rgb[pred_mask_resized > 127] = [255, 0, 0]

    # Blend original photo and overlay (70% original, 30% highlight)
    blended = cv2.addWeighted(image_rgb, 0.7, overlay_rgb, 0.3, 0)

    # Convert RGB back to BGR for OpenCV saving
    blended_bgr = cv2.cvtColor(blended, cv2.COLOR_RGB2BGR)

    # 8. Save Outputs
    os.makedirs("figures/predict", exist_ok=True)
    cv2.imwrite("figures/predict/predicted_mask_bw.png", pred_mask_resized)
    cv2.imwrite("figures/predict/predicted_overlay.png", blended_bgr)

    print("Success! Output files saved:")
    print("  - Binary Mask: 'figures/predict/predicted_mask_bw.png'")
    print("  - Red Overlay: 'figures/predict/predicted_overlay.png'")

if __name__ == "__main__":
    run_prediction()