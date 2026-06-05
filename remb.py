
# --- CONFIGURATION ---
SRC_DIR = "/Users/bhargavasreekrishnaduttavasanthavada/Documents/Art work/duc duc geese/Foreground"
DST_DIR = "/Users/bhargavasreekrishnaduttavasanthavada/Documents/Art work/duc duc geese/fg_png"
import os
import cv2
import numpy as np
from rembg import remove

def extract_from_black_backdrop(img):
    """
    Pure mathematical soft-matte extraction optimized specifically 
    for assets on dark/black studio backgrounds.
    """
    # Grab the exact shade of the black background from the top-left corner
    # to account for any slight studio lighting gradients.
    bg_color = img[0, 0, :].astype(np.int32)
    
    # If the corner isn't actually dark, default to pure black
    if np.mean(bg_color) > 40:
        bg_color = np.array([0, 0, 0], dtype=np.int32)

    # Calculate absolute maximum distance from the black canvas across channels
    diff = np.abs(img.astype(np.int32) - bg_color)
    dist = np.max(diff, axis=2)
    
    # Precise clipping boundaries tailored for black JPEG compression artifacts
    low_clip = 20   
    high_clip = 50  
    
    # Generate the initial alpha mask
    alpha = np.zeros_like(dist, dtype=np.uint8)
    alpha[dist > high_clip] = 255
    
    mid_mask = (dist >= low_clip) & (dist <= high_clip)
    if np.any(mid_mask):
        alpha[mid_mask] = ((dist[mid_mask] - low_clip) / (high_clip - low_clip) * 255).astype(np.uint8)
        
    # Smooth out the transition edges slightly
    final_mask = cv2.GaussianBlur(alpha, (3, 3), 0)
    
    # --- COLOR DECONTAMINATION LAYER ---
    # Reverses the blending effect where the black background bled into the asset edges
    alpha_norm = final_mask.astype(np.float32) / 255.0
    alpha_3d = np.expand_dims(alpha_norm, axis=2)
    
    # Prevent division-by-zero on fully transparent pixels
    alpha_safe = np.where(alpha_3d < 0.05, 1.0, alpha_3d)
    bg_color_3d = bg_color.reshape(1, 1, 3).astype(np.float32)
    img_float = img.astype(np.float32)
    
    # Mathematically extract the trapped dark pigment out of the boundary pixels
    decontaminated = (img_float - (1.0 - alpha_3d) * bg_color_3d) / alpha_safe
    working_img = np.clip(decontaminated, 0, 255).astype(np.uint8)
    
    # Split out the cleaned channels and merge with the alpha map
    b, g, r = cv2.split(working_img)
    output_img = cv2.merge([b, g, r, final_mask])
    
    return output_img


def process_images_main(src_dir, dst_dir):
    if not os.path.exists(src_dir):
        print(f"Error: Source directory '{src_dir}' does not exist.")
        return
    os.makedirs(dst_dir, exist_ok=True)
    
    valid_extensions = ('.jpg', '.jpeg', '.png')
    files = [f for f in os.listdir(src_dir) if f.lower().endswith(valid_extensions)]
    
    if not files:
        print("No valid images found in the input directory.")
        return
        
    print(f"Processing {len(files)} asset(s) using the Black Matte Pipeline...\n")
    for filename in files:
        src_path = os.path.join(src_dir, filename)
        dst_path = os.path.join(dst_dir, f"{os.path.splitext(filename)[0]}.png")
        
        img = cv2.imread(src_path)
        if img is None:
            continue
            
        output_img = extract_from_black_backdrop(img)
        print(f" 🟢 Cleansed: '{filename}'")
        cv2.imwrite(dst_path, output_img)

if __name__ == "__main__":
    process_images_main(SRC_DIR, DST_DIR)