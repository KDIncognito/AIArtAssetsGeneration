# Use NVIDIA's official CUDA runtime as the base
FROM nvidia/cuda:11.8.0-runtime-ubuntu22.04

USER root
WORKDIR /app

# Install Python and UI video dependencies 
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y \
    python3-pip python3-dev libgl1-mesa-glx libglib2.0-0 wget && \
    rm -rf /var/lib/apt/lists/*

# Install the explicit CUDA-compiled version of PyTorch
RUN pip3 install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu118
RUN pip3 install --no-cache-dir realesrgan basicsr gradio

COPY upscale.py .

EXPOSE 7860

ENTRYPOINT ["python3", "upscale.py"]