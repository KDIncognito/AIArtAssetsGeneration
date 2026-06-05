import os
import cv2
import numpy as np

# --- CONFIGURATION ---
INPUT_DIR = "/Users/bhargavasreekrishnaduttavasanthavada/Documents/Art work/duc duc geese/grouped_collections"
OUTPUT_DIR = "/Users/bhargavasreekrishnaduttavasanthavada/Documents/Art work/duc duc geese/high_res_assets"

SCALE_FACTOR = 2.0  # 2.0 = Double the resolution (2x), 4.0 = Quadruple (4x)
SHARPEN_STRENGTH = 0.4  # Subtle sharpening to pop on iPhone screens (0.0 to 1.0)


def upscale_game_asset(image_path, scale_factor, sharpen_strength):
    """
    Upscales assets with adaptive unsharp masking and safe alpha scaling
    to preserve pixel-perfect clarity on Retina displays.
    """
    img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None

    h, w = img.shape[0], img.shape[1]
    new_dim = (int(w * scale_factor), int(h * scale_factor))

    # Handle 4-Channel (RGBA) images cleanly
    if len(img.shape) == 3 and img.shape[2] == 4:
        bgr = img[:, :, :3]
        alpha = img[:, :, 3]
        
        # 1. Scale color with Lanczos4 (sharp details)
        resized_bgr = cv2.resize(bgr, new_dim, interpolation=cv2.INTER_LANCZOS4)
        
        # 2. Scale alpha with Cubic to prevent Lanczos ringing/halo defects
        resized_alpha = cv2.resize(alpha, new_dim, interpolation=cv2.INTER_CUBIC)
        resized_alpha = np.clip(resized_alpha, 0, 255).astype(np.uint8)
        
        # 3. Dynamic Unsharp Masking: Adjust radius (Sigma) to match the new scale
        adaptive_sigma = 0.5 * scale_factor
        blurred = cv2.GaussianBlur(resized_bgr, (0, 0), sigmaX=adaptive_sigma)
        
        # Standard blending math: Base * (1 + strength) - Blurred * strength
        sharpened_bgr = cv2.addWeighted(resized_bgr, 1.0 + sharpen_strength, blurred, -sharpen_strength, 0)
        
        final_img = cv2.merge([sharpened_bgr, resized_alpha])
    else:
        # No alpha channel: process structural image array directly
        resized = cv2.resize(img, new_dim, interpolation=cv2.INTER_LANCZOS4)
        adaptive_sigma = 0.5 * scale_factor
        blurred = cv2.GaussianBlur(resized, (0, 0), sigmaX=adaptive_sigma)
        final_img = cv2.addWeighted(resized, 1.0 + sharpen_strength, blurred, -sharpen_strength, 0)

    return final_img


def process_upscaling():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    valid_extensions = ('.png', '.jpg', '.jpeg')
    files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(valid_extensions)]
    
    if not files:
        print("No images found to upscale.")
        return

    print(f"Deploying iOS Retina Compiler across {len(files)} asset(s)...")

    for filename in files:
        input_path = os.path.join(INPUT_DIR, filename)
        
        # Force the output to PNG to safeguard transparency containers
        base_name = os.path.splitext(filename)[0]
        output_path = os.path.join(OUTPUT_DIR, f"{base_name}.png")
        
        high_res_img = upscale_game_asset(input_path, SCALE_FACTOR, SHARPEN_STRENGTH)
        
        if high_res_img is not None:
            cv2.imwrite(output_path, high_res_img)
            print(f"  ✨ Retina Ready: {base_name}.png ({high_res_img.shape[1]}x{high_res_img.shape[0]})")

    print(f"\n🚀 High-resolution assets successfully compiled into: {OUTPUT_DIR}")


if __name__ == "__main__":
    process_upscaling()