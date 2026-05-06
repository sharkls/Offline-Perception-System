FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive \
    TZ=Asia/Shanghai \
    CONDA_DIR=/opt/conda \
    CONDA_ENV=bevformer \
    PIP_NO_CACHE_DIR=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FORCE_CUDA=1 \
    MMCV_WITH_OPS=1 \
    TORCH_CUDA_ARCH_LIST="6.0;6.1;7.0;7.5;8.0;8.6" \
    PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple/

RUN apt-get update && apt-get install -y --no-install-recommends \
    bash \
    build-essential \
    ca-certificates \
    curl \
    ffmpeg \
    gcc-10 \
    g++-10 \
    git \
    libglib2.0-0 \
    libgl1 \
    libjpeg-dev \
    libpng-dev \
    libsm6 \
    libxext6 \
    libxrender1 \
    ninja-build \
    pkg-config \
    wget && \
    ln -snf /usr/share/zoneinfo/${TZ} /etc/localtime && \
    echo ${TZ} > /etc/timezone && \
    rm -rf /var/lib/apt/lists/*

RUN wget -qO /tmp/miniconda.sh https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh && \
    bash /tmp/miniconda.sh -b -p ${CONDA_DIR} && \
    rm -f /tmp/miniconda.sh

ENV PATH=${CONDA_DIR}/bin:${PATH}
SHELL ["/bin/bash", "-lc"]

RUN conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main && \
    conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r && \
    conda config --system --set auto_update_conda false && \
    conda config --system --set remote_max_retries 10 && \
    conda config --system --set remote_connect_timeout_secs 30 && \
    conda config --system --set remote_read_timeout_secs 120 && \
    conda create -y -n ${CONDA_ENV} python=3.8 && \
    conda clean -afy

RUN for i in 1 2 3; do \
      conda install -y -n ${CONDA_ENV} -c conda-forge \
        cudatoolkit-dev=11.1 && break; \
      if [ "$i" -eq 3 ]; then exit 1; fi; \
      conda clean -afy; \
      sleep 5; \
    done && \
    conda clean -afy

ENV PATH=${CONDA_DIR}/envs/${CONDA_ENV}/bin:${PATH}
ENV CONDA_PREFIX=${CONDA_DIR}/envs/${CONDA_ENV}
ENV CUDA_HOME=${CONDA_DIR}/envs/${CONDA_ENV}
ENV LD_LIBRARY_PATH=/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu:${CONDA_DIR}/envs/${CONDA_ENV}/lib
ENV CC=gcc-10
ENV CXX=g++-10
ENV CUDAHOSTCXX=g++-10

WORKDIR /opt

COPY docker/requirements.txt /tmp/requirements.txt

RUN python -m pip install --upgrade pip wheel setuptools==59.5.0 && \
    python -m pip install -i ${PIP_INDEX_URL} \
      numpy==1.19.5 \
      Pillow==9.5.0 \
      typing-extensions==4.5.0 && \
    python -m pip install \
      -i ${PIP_INDEX_URL} \
      torch==1.9.1+cu111 \
      torchvision==0.10.1+cu111 \
      torchaudio==0.9.1 \
      -f https://download.pytorch.org/whl/torch_stable.html && \
    python -m pip install -i ${PIP_INDEX_URL} openmim && \
    python -m pip install \
      -i ${PIP_INDEX_URL} \
      mmcv-full==1.4.0 \
      -f https://download.openmmlab.com/mmcv/dist/cu111/torch1.9.0/index.html && \
    python -m pip install \
      -i ${PIP_INDEX_URL} \
      detectron2==0.6 \
      -f https://dl.fbaipublicfiles.com/detectron2/wheels/cu111/torch1.9/index.html && \
    python -m pip install -i ${PIP_INDEX_URL} mmdet==2.14.0 mmsegmentation==0.14.1 && \
    python -m pip install -i ${PIP_INDEX_URL} -r /tmp/requirements.txt

COPY third_party/mmdetection3d /opt/mmdetection3d

RUN cd /opt/mmdetection3d && \
    python -m pip install -i ${PIP_INDEX_URL} -e .

WORKDIR /workspace/BEVFormer
COPY . /workspace/BEVFormer

ENV PYTHONPATH=/workspace/BEVFormer

RUN echo "source ${CONDA_DIR}/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}" >> /root/.bashrc && \
    python -c "import torch, mmcv, mmdet, mmseg, mmdet3d; import detectron2; import projects.mmdet3d_plugin; print({'torch': torch.__version__, 'cuda': torch.version.cuda, 'mmcv': mmcv.__version__, 'mmdet': mmdet.__version__, 'mmseg': mmseg.__version__, 'mmdet3d': mmdet3d.__version__, 'detectron2': detectron2.__version__})"

CMD ["/bin/bash"]
