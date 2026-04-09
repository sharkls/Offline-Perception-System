# 基础镜像使用 CUDA 11.1 + Ubuntu 20.04，满足环境要求
FROM nvidia/cuda:11.1.1-cudnn8-devel-ubuntu20.04

# 设置环境变量，避免交互式安装卡住
ENV DEBIAN_FRONTEND=noninteractive
ENV PATH="/usr/local/cuda/bin:${PATH}"
ENV LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH}"

# 1. 安装系统基础依赖和 Python 3.8
# opencv-python 通常需要 libgl1 和 libglib2.0-0
RUN apt-get update && apt-get install -y \
    python3.8 \
    python3.8-dev \
    python3-pip \
    git \
    wget \
    cmake \
    libgl1 \
    libglib2.0-0 \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# 创建 python 的软链接，方便使用
RUN ln -s /usr/bin/python3.8 /usr/bin/python

# 升级 pip
RUN python -m pip install --upgrade pip

# 2. 安装 PyTorch 1.10.0+cu111 (对应步骤 b)
RUN pip install torch==1.10.0+cu111 torchvision==0.11.0+cu111 torchaudio==0.10.0 -f https://download.pytorch.org/whl/torch_stable.html

# 3. 安装 sparse conv (对应步骤 d)
RUN pip install spconv-cu111

# 4. 安装 pytorch scatter (对应步骤 e)
# 使用与 PyTorch 1.10.0+cu111 对应的预编译版本
RUN pip install torch-scatter -f https://data.pyg.org/whl/torch-1.10.0+cu111.html

# 5. 安装 Waymo evaluation module (对应步骤 f)
# 注意：这可能会降级 protobuf，如果不兼容可能需要手动调整
RUN pip install waymo-open-dataset-tf-2-5-0

# 设置环境变量以支持 CUDA 扩展编译
# 强制构建 CUDA 扩展，即使构建环境没有 GPU
ENV FORCE_CUDA="1"
# 指定目标 GPU 架构，防止自动检测失败
ENV TORCH_CUDA_ARCH_LIST="6.0 6.1 7.0 7.5 8.0 8.6+PTX"

# 设置工作目录
WORKDIR /DetZero

# 6. 复制项目文件 (利用 .dockerignore 排除无关文件)
COPY . .

# 7. 安装其他依赖 (对应步骤 g)
RUN pip install -r requirements.txt

# 8. 编译各个模块 (对应步骤 h, i)
# 依次编译 utils, detection, tracking, refining
RUN cd utils && python setup.py develop
RUN cd detection && python setup.py develop
RUN cd tracking && python setup.py develop
RUN cd refining && python setup.py develop

# 默认命令
CMD ["/bin/bash"]
