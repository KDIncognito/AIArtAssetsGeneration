import os
import argparse
import cv2
import numpy as np

# Hardcoded paths for input and output directories
SRC_DIR = "/Users/bhargavasreekrishnaduttavasanthavada/Documents/Art work/duc duc geese/input_test"
DST_DIR = "/Users/bhargavasreekrishnaduttavasanthavada/Documents/Art work/duc duc geese/output_test"


def find_most_abundant_green(img):
    """
    Finds the chroma key green color that is most abundant in the image.
    Green is identified in HSV color space with a wide net.
    Returns the BGR color tuple, or None if no green pixels are found.
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # Define a very wide range for green in HSV space to catch any shade.
    # Hue: 25-95 covers yellow-green, grass green, forest green, neon, and mint/teal.
    # Saturation: >= 15 (covers very pale, desaturated greens).
    # Value: >= 15 (covers very dark, shadowed greens).
    lower_green = np.array([25, 15, 15])
    upper_green = np.array([95, 255, 255])
    
    mask = cv2.inRange(hsv, lower_green, upper_green)
    green_pixels = img[mask > 0]
    
    if len(green_pixels) == 0:
        return None
        
    # Count occurrences of each unique BGR color.
    colors, counts = np.unique(green_pixels, axis=0, return_counts=True)
    most_abundant_idx = np.argmax(counts)
    most_abundant_bgr = colors[most_abundant_idx]
    
    return tuple(map(int, most_abundant_bgr))

def remove_chroma_key(img, chroma_key_bgr, tolerance=10):
    """
    Removes the specified chroma key color and all contiguous pixels of similar color
    using a BGR flood fill, then drops any contiguous bright green halo pixels, and
    finally trims the border by 3 pixels.
    Returns a BGRA image with transparent background.
    """
    h, w = img.shape[:2]
    # Convert image to BGRA (adds alpha channel)
    bgra = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    
    # --- Phase 1: Identify Primary Chroma Key Background ---
    # Create mask required by cv2.floodFill (size H+2, W+2)
    initial_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    
    # Find all pixels that exactly match the chroma_key_bgr to seed the flood fill
    exact_match = (img[:, :, 0] == chroma_key_bgr[0]) & \
                  (img[:, :, 1] == chroma_key_bgr[1]) & \
                  (img[:, :, 2] == chroma_key_bgr[2])
    
    ys, xs = np.where(exact_match)
    
    # Prepare floodFill parameters with FIXED_RANGE flag for BGR image
    lo_diff = (tolerance, tolerance, tolerance)
    up_diff = (tolerance, tolerance, tolerance)
    flags = 8 | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE | (255 << 8)
    
    for y, x in zip(ys, xs):
        if initial_mask[y + 1, x + 1] == 0:
            cv2.floodFill(
                img, 
                initial_mask, 
                seedPoint=(x, y), 
                newVal=255, 
                loDiff=lo_diff, 
                upDiff=up_diff, 
                flags=flags
            )
            
    initial_removal_mask = initial_mask[1:-1, 1:-1]
    
    # --- Phase 2: Identify Contiguous Bright Green Halo ---
    # Create mask of any shade of bright green in HSV
    # Hue: 30-90 covers the green range
    # Saturation & Value >= 50 covers bright/vibrant colors
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lower_bright_green = np.array([30, 50, 50])
    upper_bright_green = np.array([90, 255, 255])
    bright_green_mask = cv2.inRange(hsv, lower_bright_green, upper_bright_green)
    
    # Combine primary background and all bright green areas
    halo_search_mask = cv2.bitwise_or(initial_removal_mask, bright_green_mask)
    
    # Run flood fill on the combined mask, starting from the original seeds,
    # to find all contiguous bright green pixels touching the background.
    final_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    flags_binary = 8 | cv2.FLOODFILL_MASK_ONLY | (255 << 8)
    
    for y, x in zip(ys, xs):
        if final_mask[y + 1, x + 1] == 0:
            cv2.floodFill(
                halo_search_mask,
                final_mask,
                seedPoint=(x, y),
                newVal=255,
                loDiff=0,
                upDiff=0,
                flags=flags_binary
            )
            
    final_removal_mask = final_mask[1:-1, 1:-1]
    
    # --- Phase 3: Morphological Trim ---
    # Dilate the final removal mask to expand the background by 3 pixels
    # (eroding/trimming the foreground boundary by 3 pixels).
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    removal_mask_dilated = cv2.dilate(final_removal_mask, kernel, iterations=3)
    
    # Set alpha channel to 0 for all pixels identified by the dilated removal mask
    bgra[removal_mask_dilated > 0, 3] = 0
    
    return bgra

def extract_background(original_img, processed_img):
    """
    Creates a BGRA image containing only the pixels that were removed (made transparent)
    in processed_img, using colors from original_img.
    """
    h, w = original_img.shape[:2]
    bgra_bg = np.zeros((h, w, 4), dtype=np.uint8)
    
    # Identify pixels that are NOT within the boundaries of the resultant image
    # (i.e., where processed_img's alpha channel is 0)
    removed_pixels = (processed_img[:, :, 3] == 0)
    
    # Copy colors from the original image for these removed pixels
    bgra_bg[removed_pixels, :3] = original_img[removed_pixels]
    # Set their alpha to 255 (fully opaque)
    bgra_bg[removed_pixels, 3] = 255
    
    return bgra_bg

def refill_boundary(original_img, processed_img, iterations=3):
    """
    Iteratively restores pixels from the original image back into the processed
    foreground image. Only operates in the vertical band between 50% and 75% of
    the image height. Each iteration expands the opaque foreground boundary by
    1 pixel, re-filling trimmed pixels from the original image.
    
    Args:
        original_img: The original BGR image (3 channels).
        processed_img: The processed BGRA image (4 channels) with transparency.
        iterations: Number of times to repeat the refill process (default: 3).
    
    Returns:
        The modified BGRA image with restored boundary pixels.
    """
    result = processed_img.copy()
    h, w = result.shape[:2]
    
    # Define the constrained Y region: 50% to 75% of image height
    y_start = h // 2
    y_end = (3 * h) // 4
    
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    
    for i in range(iterations):
        # Extract the alpha channel for the constrained region only
        alpha_region = result[y_start:y_end, :, 3]
        
        # Create an opaque mask (255 where pixels are opaque)
        opaque_mask = (alpha_region > 0).astype(np.uint8) * 255
        
        # Dilate the opaque mask by 1 pixel to grow the boundary outward
        dilated_opaque = cv2.dilate(opaque_mask, kernel, iterations=1)
        
        # Find newly added pixels (dilated minus original opaque area)
        new_pixels = (dilated_opaque > 0) & (alpha_region == 0)
        
        # For each newly added pixel, copy the color from the original image
        # and set alpha to 255 (fully opaque)
        ys_local, xs_local = np.where(new_pixels)
        for y_local, x in zip(ys_local, xs_local):
            y_global = y_start + y_local
            result[y_global, x, :3] = original_img[y_global, x]
            result[y_global, x, 3] = 255
        
        print(f"    Refill iteration {i + 1}: restored {len(ys_local)} pixels in Y range [{y_start}, {y_end}]")
    
    return result

def process_images(src_dir, dst_dir, tolerance=10):
    """
    Processes all images in the source directory, removing chroma key green backgrounds,
    saving the transparent layers and the separated backgrounds to the destination directory.
    """
    if not os.path.exists(src_dir):
        print(f"Error: Source directory '{src_dir}' does not exist.")
        return
        
    os.makedirs(dst_dir, exist_ok=True)
    
    # Supported image extensions (strictly .jpg and .jpeg)
    valid_extensions = ('.jpg', '.jpeg')
    
    files = [f for f in os.listdir(src_dir) if f.lower().endswith(valid_extensions)]
    
    if not files:
        print(f"No valid images found in source directory '{src_dir}'.")
        return
        
    print(f"Found {len(files)} image(s) in '{src_dir}'. Starting process...")
    
    for filename in files:
        src_path = os.path.join(src_dir, filename)
        # We always save as PNG to support alpha transparency
        name_without_ext = os.path.splitext(filename)[0]
        dst_path = os.path.join(dst_dir, f"{name_without_ext}.png")
        dst_bg_path = os.path.join(dst_dir, f"{name_without_ext}_background.png")
        
        print(f"Processing '{filename}'...")
        
        # Open image
        img = cv2.imread(src_path)
        if img is None:
            print(f"  Warning: Could not open/read '{filename}'. Skipping.")
            continue
            
        # Find most abundant green
        chroma_green = find_most_abundant_green(img)
        if chroma_green is None:
            print(f"  Warning: No chroma key green found in '{filename}'. Skipping.")
            continue
            
        print(f"  Most abundant chroma key green (BGR): {chroma_green}")
        
        # Remove chroma key
        processed_img = remove_chroma_key(img, chroma_green, tolerance)
        
        # Refill boundary pixels from original image in the Y=[50%, 75%] region, 3 iterations
        print(f"  Running boundary refill (3 iterations, Y=[50%, 75%])...")
        processed_img = refill_boundary(img, processed_img, iterations=3)
        
        # Extract background (the removed pixels)
        background_img = extract_background(img, processed_img)
        
        # Save foreground image
        cv2.imwrite(dst_path, processed_img)
        print(f"  Saved transparent foreground image to '{dst_path}'")
        
        # # Save background image
        # cv2.imwrite(dst_bg_path, background_img)
        # print(f"  Saved transparent background image to '{dst_bg_path}'")
        
    print("Process complete!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Find and remove the most abundant chroma key green background from images."
    )
    parser.add_argument(
        "--tolerance", "-t",
        type=int,
        default=10,
        help="Color tolerance for flood fill color matching (default: 10)"
    )
    
    args = parser.parse_args()
    process_images(SRC_DIR, DST_DIR, args.tolerance)
