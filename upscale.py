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
# RUNTIME ENVIRONMENT PATCH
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

TARGET_DPI = 460
MODEL_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
CONTAINER_ROOT = "/host_root"

def initialize_upscaler():
    model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    upscaler = RealESRGANer(scale=4, model_path=MODEL_URL, model=model, tile=400, tile_pad=10, pre_pad=0, device=device)
    return upscaler, device.type

print("Warming up engine weights...")
upscaler, dev_type = initialize_upscaler()

# ==========================================
# AUTOMATED PATH CALCULATOR
# ==========================================
CONTAINER_HOME = "/host_home"

def find_host_downloads_dir():
    """
    Directly routes to the Downloads folder inside the mounted host home directory.
    Works flawlessly across both macOS (~/Downloads) and Windows (C:\\Users\\Name\\Downloads).
    """
    # Standard macOS path layout or direct Windows home mapping layout
    direct_downloads = os.path.join(CONTAINER_HOME, "Downloads")
    if os.path.exists(direct_downloads):
        return direct_downloads

    # Fallback backup check in case of custom system username nesting structures
    if os.path.exists(CONTAINER_HOME):
        for sub_item in os.listdir(CONTAINER_HOME):
            potential_nested_download = os.path.join(CONTAINER_HOME, sub_item, "Downloads")
            if os.path.exists(potential_nested_download):
                return potential_nested_download
                
    return CONTAINER_HOME

# ==========================================
# PROCESSING ENGINES
# ==========================================
def process_uploaded_files(uploaded_files, progress=gr.Progress()):
    if not uploaded_files:
        return "❌ Error: Please drag and drop or select some files to upscale."
        
    # Get physical downloads location on host machine
    host_downloads = find_host_downloads_dir()
    
    # Generate timestamp directory name: output_timeinseconds
    timestamp_folder = f"output_{int(time.time())}"
    target_output_dir = os.path.join(host_downloads, timestamp_folder)
    
    try:
        os.makedirs(target_output_dir, exist_ok=True)
    except Exception as e:
        return f"❌ Error: Cannot write to host system folder paths. Reason: {e}"

    progress(0, desc="Warming up neural layers...")
    total = len(uploaded_files)
    success_count = 0

    for idx, temp_file_obj in enumerate(uploaded_files):
        temp_path = temp_file_obj.name
        filename = getattr(temp_file_obj, 'orig_name', os.path.basename(temp_path))
        
        progress(idx / total, desc=f"AI Reconstruction {idx+1}/{total}: {filename}")
        output_path = os.path.join(target_output_dir, filename)

        try:
            img = Image.open(temp_path).convert('RGB')
            img_ndarray = np.array(img)
            
            output, _ = upscaler.enhance(img_ndarray, outscale=4)
            final_img = Image.fromarray(output)
            
            if filename.lower().endswith(('.jpg', '.jpeg')):
                final_img.save(output_path, dpi=(TARGET_DPI, TARGET_DPI), quality=98, optimize=True)
            else:
                final_img.save(output_path, dpi=(TARGET_DPI, TARGET_DPI), optimize=True)
            success_count += 1
        except Exception as e:
            print(f"Failed asset execution processing logic on {filename}: {e}")

    # Generate user-friendly feedback text by cleaning internal container paths
    readable_dest = target_output_dir.replace(CONTAINER_ROOT, "").lstrip("/")
    return f"🎉 Success! Processed {success_count}/{total} images smoothly.\n\nYour assets have been saved to a fresh directory inside your local Downloads folder:\n📂 {timestamp_folder}"

def kill_server():
    print("Kill signal received via Web UI. Exiting...")
    os.kill(os.getpid(), signal.SIGINT)
    return "Application environment terminated. You can safely close this browser window."

# ==========================================
# INTERACTIVE LAYOUT CONFIGURATION
# ==========================================
with gr.Blocks(title="AI Asset Engine", theme=gr.themes.Default(primary_hue="blue")) as demo:
    gr.Markdown("# 📱 Bulk Retina Display Image Upscaler")
    gr.Markdown(f"Hardware Compute Backend: **{dev_type.upper()} Mode**")
    gr.Markdown("⚡ *Drop your images below. Output directories will automatically compile within your local machine's native Downloads workspace.*")
    
    file_drop = gr.File(
        file_count="multiple", 
        file_types=["image"], 
        label="📥 Drag & Drop Images Here (Up to 100 files)",
    )
    
    with gr.Row():
        run_btn = gr.Button("🚀 Execute Real-ESRGAN Upscaler", variant="primary", scale=4)
        shutdown_btn = gr.Button("🛑 Shut Down App", variant="stop", scale=1)
        
    output_log = gr.Textbox(label="Execution Summary Status Updates", lines=5)

    run_btn.click(fn=process_uploaded_files, inputs=[file_drop], outputs=output_log)
    shutdown_btn.click(fn=kill_server, outputs=output_log)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, quiet=True)