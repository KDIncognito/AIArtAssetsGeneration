import os
import sys
import types
import signal
import time
import torch
import gradio as gr
from PIL import Image
import numpy as np

# ==========================================
# RUNTIME ENVIRONMENT & HARDWARE PATCH
# ==========================================
try:
    from torchvision.transforms import functional as F
    mock_module = types.ModuleType("torchvision.transforms.functional_tensor")
    mock_module.rgb_to_grayscale = F.rgb_to_grayscale
    sys.modules["torchvision.transforms.functional_tensor"] = mock_module
except ImportError:
    pass

from realesrgan import RealESRGANer
from basicsr.archs.rrdbnet_arch import RRDBNet

if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

TARGET_DPI = 460
MODEL_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
CONTAINER_ROOT = "/host_root"

def initialize_upscaler():
    model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    upscaler = RealESRGANer(scale=4, model_path=MODEL_URL, model=model, tile=200, tile_pad=32, pre_pad=0, device=device, half=False)
    return upscaler, device.type

print("Warming up engine weights...")
upscaler, dev_type = initialize_upscaler()

# Try loading rembg cleanly
try:
    from rembg import remove as rembg_remove
    REMBG_AVAILABLE = True
except ImportError:
    REMBG_AVAILABLE = False

# ==========================================
# AUTOMATED PATH CALCULATOR
# ==========================================
OUTPUT_ROOT = "/host_home/Downloads"

def find_host_downloads_dir():
    # This now opens the folder inside the Docker tunnel path
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    return OUTPUT_ROOT

# ==========================================
# UPSCALING ENGINE LOGIC
# ==========================================
def process_upscale_pipeline(uploaded_files, progress=gr.Progress()):
    if not uploaded_files:
        return "❌ Error: Please select files to upscale."
        
    host_downloads = find_host_downloads_dir()
    timestamp_folder = f"output_{int(time.time())}"
    target_output_dir = os.path.join(host_downloads, timestamp_folder)
    
    os.makedirs(target_output_dir, exist_ok=True)
    total = len(uploaded_files)
    success_count = 0

    for idx, temp_file_obj in enumerate(uploaded_files):
        temp_path = temp_file_obj.name
        filename = getattr(temp_file_obj, 'orig_name', os.path.basename(temp_path))
        progress(idx / total, desc=f"AI Reconstruction {idx+1}/{total}")
        
        output_path = os.path.join(target_output_dir, filename)

        try:
            img = Image.open(temp_path)
            
            # --- TRANSPARENCY PRESERVATION PIPELINE ---
            if img.mode == 'RGBA':
                # 1. Separate alpha mask from the color data
                r, g, b, a = img.split()
                img_rgb = Image.merge('RGB', (r, g, b))
                
                # 2. Upscale color data
                img_ndarray = np.array(img_rgb)
                output_rgb, _ = upscaler.enhance(img_ndarray, outscale=4)
                final_rgb = Image.fromarray(output_rgb)
                
                # 3. Upscale alpha mask separately (AI requires a 3-channel image input)
                a_rgb = Image.merge('RGB', (a, a, a))
                a_ndarray = np.array(a_rgb)
                output_a, _ = upscaler.enhance(a_ndarray, outscale=4)
                final_a = Image.fromarray(output_a).convert('L') # Convert back to grayscale
                
                # 4. Merge pristine sharp layers back into a high-res RGBA PNG
                final_img = Image.merge('RGBA', (final_rgb.split()[0], final_rgb.split()[1], final_rgb.split()[2], final_a))
            else:
                # Standard fallback for classic non-transparent images
                img_rgb = img.convert('RGB')
                img_ndarray = np.array(img_rgb)
                output, _ = upscaler.enhance(img_ndarray, outscale=4)
                final_img = Image.fromarray(output)
            # ------------------------------------------
            
            # Smart file type handling based on your extension
            if filename.lower().endswith(('.jpg', '.jpeg')):
                if final_img.mode == 'RGBA':
                    final_img = final_img.convert('RGB')
                final_img.save(output_path, dpi=(TARGET_DPI, TARGET_DPI), quality=98, optimize=True)
            else:
                # This block now completely locks in your transparency layers
                final_img.save(output_path, dpi=(TARGET_DPI, TARGET_DPI), optimize=True)
                
            success_count += 1
        except Exception as e:
            print(f"Upscale failure on {filename}: {e}")

    return f"🎉 Processed {success_count}/{total} images.\n📂 Saved inside Downloads to folder: {timestamp_folder}"

# ==========================================
# AUTOMATED AI BACKGROUND REMOVAL MODULE
# ==========================================
def execute_ai_bg_removal(img_path, session_dir, file_paths, current_idx):
    if not REMBG_AVAILABLE:
        return None, "❌ Error: 'rembg' package is not installed in the container environment. Please update requirements.txt."
    if not img_path or not session_dir:
        return None, "❌ Error: Pipeline session contextual targets missing."
        
    try:
        os.makedirs(session_dir, exist_ok=True)
        input_img = Image.open(img_path)
        
        # Execute U-2-Net semantic silhouette segmentation
        output_img = rembg_remove(input_img)
        
        # Save output strictly as an optimized PNG transparency asset
        orig_filename = os.path.basename(file_paths[current_idx])
        base_name, _ = os.path.splitext(orig_filename)
        output_path = os.path.join(session_dir, f"{base_name}.png")
        
        output_img.save(output_path, optimize=True)
        
        status_update = f"✨ Magic Cut Success! Background isolated flawlessly via semantic AI. Saved to:\n📂 {os.path.basename(session_dir)}/{base_name}.png"
        return output_img, status_update
    except Exception as e:
        return None, f"❌ Operational loop execution error: {e}"

# ==========================================
# SESSIONS SYSTEM INTERFACE WRAPPERS
# ==========================================
def load_removal_session(uploaded_files):
    if not uploaded_files:
        return [], 0, None, "No active file context loaded.", ""
    host_downloads = find_host_downloads_dir()
    session_folder_name = f"bg_removal_{int(time.time())}"
    session_dir_path = os.path.join(host_downloads, session_folder_name)
    file_paths = [f.name for f in uploaded_files]
    status_msg = f"🟢 Session Started! Directory: {session_folder_name}\nEditing 1 of {len(file_paths)}: {os.path.basename(file_paths[0])}"
    return file_paths, 0, file_paths[0], status_msg, session_dir_path

def navigate_session(direction, file_paths, current_idx, session_dir):
    if not file_paths:
        return current_idx, None, "❌ Error: Upload assets to initiate context loop.", ""
    new_idx = current_idx + direction
    if new_idx < 0 or new_idx >= len(file_paths):
        return current_idx, file_paths[current_idx], f"⚠️ Bound reached. Editing {current_idx+1} of {len(file_paths)}: {os.path.basename(file_paths[current_idx])}", session_dir
    img_path = file_paths[new_idx]
    status_msg = f"Editing {new_idx+1} of {len(file_paths)}: {os.path.basename(img_path)}\n📂 Output Directory: {os.path.basename(session_dir)}"
    return new_idx, img_path, status_msg, session_dir

def kill_server():
    os.kill(os.getpid(), signal.SIGINT)
    return "Application environment terminated."

# ==========================================
# INTERACTIVE APPLICATION INTERFACE
# ==========================================
with gr.Blocks(title="AI Asset Engine Workspace", theme=gr.themes.Default(primary_hue="blue")) as demo:
    gr.Markdown("# 📱 Retina Asset Engine Suite")
    gr.Markdown(f"Hardware Compute Platform: **{dev_type.upper()} Mode**")
    
    session_file_paths = gr.State([])
    session_index_pointer = gr.State(0)
    session_directory_target = gr.State("")

    with gr.Tabs():
        # --- TAB ONE: RECONSTRUCTION ---
        with gr.TabItem("🤖 AI Scale Engine"):
            gr.Markdown("### Bulk Resolution Upscaling Pipeline")
            upscale_drop = gr.File(file_count="multiple", file_types=["image"], label="Upload bulk production frames")
            upscale_btn = gr.Button("Execute Real-ESRGAN (4x)", variant="primary")
            upscale_logs = gr.Textbox(label="Upscale Logs Output", lines=3)
            upscale_btn.click(fn=process_upscale_pipeline, inputs=[upscale_drop], outputs=upscale_logs)

        # --- TAB TWO: AUTOMATED INTERACTIVE MASKING ---
        with gr.TabItem("🎨 Manual Background Removal"):
            gr.Markdown("### Semantic AI Silhouette Segmenter")
            
            with gr.Row():
                with gr.Column(scale=2):
                    removal_drop = gr.File(file_count="multiple", file_types=["image"], label="Drag & Drop Session Source Batch")
                    session_status = gr.Textbox(label="Photos Session Status Indicators", value="Waiting for active queue load setup...", interactive=False)
                    
                    with gr.Row():
                        prev_btn = gr.Button("◀ Previous Image")
                        next_btn = gr.Button("Next Image ▶")
                        
                with gr.Column(scale=3):
                    interactive_canvas = gr.Image(type="filepath", label="Active Workspace Target View", interactive=False)
                    strip_bg_btn = gr.Button("🔮 Run Magic Background Removal", variant="primary")
                    mask_canvas_output = gr.Image(label="Processed Transformed Alpha Layer Review Output")

            # Setup interactive layout hooks mapping
            removal_drop.upload(
                fn=load_removal_session,
                inputs=[removal_drop],
                outputs=[session_file_paths, session_index_pointer, interactive_canvas, session_status, session_directory_target]
            )
            prev_btn.click(
                fn=navigate_session,
                inputs=[gr.Number(-1, visible=False), session_file_paths, session_index_pointer, session_directory_target],
                outputs=[session_index_pointer, interactive_canvas, session_status, session_directory_target]
            )
            next_btn.click(
                fn=navigate_session,
                inputs=[gr.Number(1, visible=False), session_file_paths, session_index_pointer, session_directory_target],
                outputs=[session_index_pointer, interactive_canvas, session_status, session_directory_target]
            )
            strip_bg_btn.click(
                fn=execute_ai_bg_removal,
                inputs=[interactive_canvas, session_directory_target, session_file_paths, session_index_pointer],
                outputs=[mask_canvas_output, session_status]
            )

    shutdown_btn = gr.Button("🛑 System Shutdown Workspace", variant="stop")
    shutdown_btn.click(fn=kill_server, outputs=gr.Textbox(visible=False))

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, quiet=True)