FROM nvidia/cuda:11.8.0-runtime-ubuntu22.04

USER root
WORKDIR /app

# Install Python and UI video/image processing dependencies
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y \
    python3-pip python3-dev libgl1-mesa-glx libglib2.0-0 wget git && \
    rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir --upgrade pip setuptools wheel

# UNIVERSAL GPU ARCHITECTURE MAP (From GTX 970 up to the absolute latest RTX cards)
# 5.2 = Maxwell (GTX 970)
# 6.0/6.1 = Pascal (GTX 10-series)
# 7.0/7.5 = Turing (RTX 20-series, GTX 16-series)
# 8.0/8.6 = Ampere (RTX 30-series)
# 8.9 = Ada Lovelace (RTX 40-series)
# +PTX = Forward compatibility for future architectures (RTX 50-series/Blackwell)
ENV TORCH_CUDA_ARCH_LIST="5.2 6.0 6.1 7.0 7.5 8.0 8.6 8.9+PTX"

# Install a highly compatible CUDA 11.8 build of PyTorch
RUN pip3 install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Install dependencies using bypasses for legacy package configurations
RUN pip3 install --no-cache-dir gradio numpy Pillow
RUN pip3 install --no-cache-dir basicsr --no-build-isolation
RUN pip3 install --no-cache-dir realesrgan

COPY upscale.py .

EXPOSE 7860

ENTRYPOINT ["python3", "upscale.py"]