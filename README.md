
## Before you proceed
This application was created for my personal use, and I am putting it out there for anyone who might want to avoid using expensive AI models or AI subscriptions to upscale images or remove backgrounds from images. AI was used in the development process of this program. Please use it with caution and responsibility.


# AI Art Asset Engine

Dockerized tool that **4× upscales images** using Real-ESRGAN and **removes backgrounds** using U²-Net — all through a browser UI powered by Gradio.

Upload images, hit a button, get high-resolution print-ready assets (460 DPI) dropped straight into your Windows Downloads folder. Supports batch processing, transparency preservation (RGBA PNGs), and JPEG quality output.

---

## What It Does

| Feature | How It Works |
|---|---|
| **4× AI Upscaling** | Real-ESRGAN (RRDB architecture) reconstructs detail at 4× the original resolution. Processes bulk batches with a progress bar. |
| **Background Removal** | U²-Net semantic segmentation (via `rembg`) isolates subjects and exports transparent PNGs. Includes a session-based navigator to step through images one by one. |
| **Transparency Preservation** | RGBA images get their color and alpha channels upscaled independently, then merged — no transparency loss. |
| **Output** | Timestamped folders saved directly to your Downloads directory. JPEGs at 98% quality; PNGs optimized. All output at 460 DPI. |

---
<img width="960" height="510" alt="chroma" src="https://github.com/user-attachments/assets/f72bcfec-589b-4daf-8c60-a60ea8953fde" />

## System Requirements

| Requirement | Details |
|---|---|
| **OS** | Windows 10/11 |
| **GPU** | NVIDIA with CUDA support (see table below) |
| **CPU** | Any modern x86_64 processor (Intel or AMD) |
| **Software** | [Docker Desktop](https://www.docker.com/products/docker-desktop/) with [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) |
| **VRAM** | 4 GB minimum recommended |

### Supported NVIDIA GPU Architectures

The CUDA build targets these compute capabilities:

| Compute Capability | Architecture | Example GPUs |
|---|---|---|
| 5.2 | Maxwell | GTX 970, GTX 980 |
| 6.0 / 6.1 | Pascal | GTX 1060, GTX 1080, Tesla P100 |
| 7.0 / 7.5 | Volta / Turing | RTX 2060–2080, GTX 1660, Tesla V100 |
| 8.0 / 8.6 | Ampere | RTX 3060–3090, A100 |
| 8.9+ (PTX) | Ada Lovelace | RTX 4060–4090 |

> **Note:** PTX forward-compatibility means future architectures beyond Ada Lovelace should also work.

Falls back to CPU mode if no CUDA GPU is detected (significantly slower).

---

## Quick Start

**1. Clone**

```bash
git clone https://github.com/KDIncognito/AIArtAssetsGeneration.git
cd AIArtAssetsGeneration
```

**2. Build & Run**

```bash
docker compose up --build
```

This builds the CUDA 11.8 container, installs all dependencies, downloads model weights on first run, and starts the server.

**3. Open the UI**

Navigate to [http://localhost:7860](http://localhost:7860) in your browser.

**4. Use**

- **AI Scale Engine tab** → Drag & drop images → Click "Execute Real-ESRGAN (4x)" → Upscaled files appear in your `Downloads/output_<timestamp>/` folder.
- **Manual Background Removal tab** → Upload images → Navigate through them → Click "Run Magic Background Removal" → Transparent PNGs saved to `Downloads/bg_removal_<timestamp>/`.
<img width="960" height="510" alt="chroma 3" src="https://github.com/user-attachments/assets/b172c2a0-5b62-42b0-ac30-e3780dedfc96" />

**5. Stop**

Click the "System Shutdown Workspace" button in the UI, or `Ctrl+C` in the terminal.

---

## Tech Stack

| Component | Technology |
|---|---|
| AI Upscaling | [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) (RRDBNet, `x4plus` model) |
| Background Removal | [rembg](https://github.com/danielgatis/rembg) (U²-Net) |
| Deep Learning | PyTorch + CUDA 11.8, torchvision |
| Image Processing | Pillow, OpenCV, NumPy |
| Web UI | [Gradio](https://gradio.app/) |
| Containerization | Docker, NVIDIA Container Toolkit |
| Base Image | `nvidia/cuda:11.8.0-runtime-ubuntu22.04` |

---

## Project Structure

```
├── upscale.py            # Application: upscaling engine, background removal, Gradio UI
├── Dockerfile            # CUDA 11.8 container build with all ML dependencies
├── docker-compose.yml    # One-command launch with GPU passthrough + volume mount
├── requirements.txt      # Python dependency pins
└── LICENSE               # MIT
```

---
## License

MIT — see [LICENSE](LICENSE).
