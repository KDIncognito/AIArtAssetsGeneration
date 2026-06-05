import os
import cv2
import numpy as np
import shutil

# --- CONFIGURATION ---
# Define your separate asset source directories
BG_DIR = "/Users/bhargavasreekrishnaduttavasanthavada/Documents/Art work/duc duc geese/Skies"
MG_DIR = "/Users/bhargavasreekrishnaduttavasanthavada/Documents/Art work/duc duc geese/mg_png"
FG_DIR = "/Users/bhargavasreekrishnaduttavasanthavada/Documents/Art work/duc duc geese/fg_png"

# --- NEW DIRECTORY SETUP ---
COMPS_DIR = "/Users/bhargavasreekrishnaduttavasanthavada/Documents/Art work/duc duc geese/collections_previews"
LAYERS_DIR = "/Users/bhargavasreekrishnaduttavasanthavada/Documents/Art work/duc duc geese/grouped_collections"

# Weights to prioritize brightness and contrast over minor color shifts
WEIGHTS = np.array([1.5, 1.5, 1.2, 1.5])


def extract_features(image_path):
    """
    Extracts LAB color space features. Automatically detects if an alpha
    channel exists and uses it as a mask to ignore transparency.
    """
    img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None

    mask = None
    if len(img.shape) == 3 and img.shape[2] == 4:
        mask = img[:, :, 3]
        bgr = img[:, :, :3]
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    else:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)

    l_channel, a_channel, b_channel = cv2.split(lab)

    if mask is not None:
        if cv2.countNonZero(mask) == 0:
            return [0, 0, 128, 128]
        mean_l, std_l = cv2.meanStdDev(l_channel, mask=mask)
        mean_a, _ = cv2.meanStdDev(a_channel, mask=mask)
        mean_b, _ = cv2.meanStdDev(b_channel, mask=mask)
    else:
        mean_l, std_l = cv2.meanStdDev(l_channel)
        mean_a, _ = cv2.meanStdDev(a_channel)
        mean_b, _ = cv2.meanStdDev(b_channel)

    return [float(mean_l[0][0]), float(std_l[0][0]), float(mean_a[0][0]), float(mean_b[0][0])]


def scan_directory(directory_path):
    """Scans a directory and indexes all images with their feature vectors."""
    pool = []
    if not os.path.exists(directory_path):
        print(f"Warning: Directory '{directory_path}' does not exist.")
        return pool

    valid_extensions = ('.png', '.jpg', '.jpeg')
    for filename in os.listdir(directory_path):
        if filename.lower().endswith(valid_extensions):
            full_path = os.path.join(directory_path, filename)
            features = extract_features(full_path)
            if features is not None:
                pool.append({
                    'filename': filename,
                    'path': full_path,
                    'vector': np.array(features) * WEIGHTS
                })
    return pool


def find_and_remove_best_match(target_vector, layer_pool):
    """Finds the closest matching asset in a pool, returns it, and removes it from the pool."""
    if not layer_pool:
        return None

    best_index = -1
    lowest_distance = float('inf')

    for i, asset in enumerate(layer_pool):
        distance = np.linalg.norm(target_vector - asset['vector'])
        if distance < lowest_distance:
            lowest_distance = distance
            best_index = i

    if best_index != -1:
        return layer_pool.pop(best_index)
    return None


def generate_composite_preview(bg_path, mg_path, fg_path, output_path):
    """
    Reads layers, normalizes them into BGRA color matrices, resizes elements 
    to match the base frame size, and alpha blends them into a single frame.
    """
    bg = cv2.imread(bg_path, cv2.IMREAD_UNCHANGED)
    if bg is None:
        return

    h, w = bg.shape[0], bg.shape[1]

    def convert_to_bgra(image):
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if image.shape[2] == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
        return image

    composite = convert_to_bgra(bg).astype(np.float32)

    for layer_path in [mg_path, fg_path]:
        if not layer_path or not os.path.exists(layer_path):
            continue
            
        layer_img = cv2.imread(layer_path, cv2.IMREAD_UNCHANGED)
        if layer_img is None:
            continue
            
        layer_bgra = convert_to_bgra(layer_img)
        if layer_bgra.shape[0] != h or layer_bgra.shape[1] != w:
            layer_bgra = cv2.resize(layer_bgra, (w, h), interpolation=cv2.INTER_AREA)

        src_bgr = layer_bgra[:, :, :3].astype(np.float32)
        src_alpha = (layer_bgra[:, :, 3].astype(np.float32) / 255.0)[:, :, np.newaxis]
        
        dst_bgr = composite[:, :, :3]
        
        composite[:, :, :3] = src_bgr * src_alpha + dst_bgr * (1.0 - src_alpha)
        composite[:, :, 3] = np.maximum(composite[:, :, 3], layer_bgra[:, :, 3])

    cv2.imwrite(output_path, composite.astype(np.uint8))


def build_collections():
    # Initialize both distinct storage zones
    os.makedirs(COMPS_DIR, exist_ok=True)
    os.makedirs(LAYERS_DIR, exist_ok=True)

    print("Analyzing asset libraries and reading color profiles...")
    bg_pool = scan_directory(BG_DIR)
    mg_pool = scan_directory(MG_DIR)
    fg_pool = scan_directory(FG_DIR)

    print(f"\nLoaded: {len(bg_pool)} Backgrounds, {len(mg_pool)} Midgrounds, {len(fg_pool)} Foregrounds.")
    print("Matching lighting environments...\n")

    collection_idx = 1

    for bg in bg_pool:
        print(f"--- Creating Collection {collection_idx} ---")
        print(f"Base Background: {bg['filename']}")

        best_mg = find_and_remove_best_match(bg['vector'], mg_pool)
        best_fg = find_and_remove_best_match(bg['vector'], fg_pool)

        mg_path = best_mg['path'] if best_mg else None
        fg_path = best_fg['path'] if best_fg else None

        # ROUTE A: Save the altogether composite scene to the previews directory
        preview_filename = f"collection_{collection_idx}.png"
        preview_dest_path = os.path.join(COMPS_DIR, preview_filename)
        generate_composite_preview(bg['path'], mg_path, fg_path, preview_dest_path)
        print(f"  📸 Saved scene composition  ➡️ {preview_dest_path}")

        # ROUTE B: Save individual layers to the layers directory as raw PNGs
        def save_layer_as_png(asset, layer_tag):
            if asset is None:
                print(f"  Missing matching asset for layer: {layer_tag}")
                return
            
            new_filename = f"collection_{collection_idx}_{layer_tag}.png"
            dest_path = os.path.join(LAYERS_DIR, new_filename)
            
            asset_img = cv2.imread(asset['path'], cv2.IMREAD_UNCHANGED)
            if asset_img is not None:
                cv2.imwrite(dest_path, asset_img)
                print(f"  📄 Saved individual layer  ➡️ {dest_path}")

        save_layer_as_png(bg, "bg")
        save_layer_as_png(best_mg, "mg")
        save_layer_as_png(best_fg, "fg")
        
        print(f"Collection {collection_idx} processing complete.\n")
        collection_idx += 1

    print("🎉 Organization pipeline complete!")
    print(f" 📁 Previews location: {COMPS_DIR}")
    print(f" 📁 Layers location:   {LAYERS_DIR}")


if __name__ == "__main__":
    build_collections()