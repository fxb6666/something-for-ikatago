#!/bin/bash
set -eo pipefail
on_error(){ rc=$?; printf "\033[41;30m ERROR \033[0m %s\n" "${BASH_SOURCE[0]}: line ${BASH_LINENO[0]}: $BASH_COMMAND  (status: $rc)" >&2; }
trap on_error ERR

KATAGO_BACKEND=${1^^}
WEIGHT_FILE=$2
RELEASE_VERSION=v1.5.2
GPU_NAME=`nvidia-smi -q | grep "Product Name" | cut -d":" -f2 | tr -cd '[:alnum:]._-'`
#GPU_NAME=TeslaT4

ldconfig &>/dev/null

if [ "$KATAGO_BACKEND" == "AUTO" ]; then
  KATAGO_BACKEND="CUDA"
fi
if [ "$KATAGO_BACKEND" == "TRT" ]; then
  KATAGO_BACKEND="TENSORRT"
fi
echo "Using GPU: " $GPU_NAME
echo "Using Katago Backend: " $KATAGO_BACKEND
echo "Using Katago Weight: " $WEIGHT_FILE

source /etc/os-release
if [ "$VERSION_ID" == "22.04" ] && [ ! -f /etc/apt/sources.list.d/cuda-ubuntu2204-x86_64.list ]; then
  wget -q "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb" -O cuda-keyring.deb
elif [ "$VERSION_ID" == "24.04" ] && [ ! -f /etc/apt/sources.list.d/cuda-ubuntu2404-x86_64.list ]; then
  wget -q "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb" -O cuda-keyring.deb
fi
if [ -f ./cuda-keyring.deb ]; then
  dpkg -i cuda-keyring.deb
  rm -f cuda-keyring.deb
fi
apt-get update -qq -y || true

CUDA_VERSION=0
if ldconfig -p |grep 'libcudart\.so\.12' >/dev/null 2>&1; then
  CUDA_VERSION=12
elif ldconfig -p |grep 'libcudart\.so\.13' >/dev/null 2>&1; then
  CUDA_VERSION=13
fi

mkdir -p /content
cd /content
wget -T 10 -t 5 "https://github.com/fxb6666/something-for-ikatago/releases/download/$RELEASE_VERSION/work.zip" -O work.zip
unzip -qq -o work.zip
cd work

# download binaries
if [[ ! $KATAGO_BACKEND =~ ^TENSORRT$|^CUDA$ ]]; then
  echo -e "\e[1;33m\nWARN: KATAGO_BACKEND=\"$KATAGO_BACKEND\" is invalid. Changed to \"CUDA\".\e[0m\n"
  KATAGO_BACKEND="CUDA"
fi
if [[ $KATAGO_BACKEND == TENSORRT ]]; then
  if [[ $CUDA_VERSION == 12 ]]; then
    wget -T 10 -t 5 "https://github.com/lightvector/KataGo/releases/download/v1.19.0/katago-v1.19.0-trt10.2.0-cuda12.5-linux-x64.zip" -O ./katago.zip
  else
    wget -T 10 -t 5 "https://github.com/lightvector/KataGo/releases/download/v1.19.0/katago-v1.19.0-trt10.16.1-cuda13.2-linux-x64.zip" -O ./katago.zip
  fi
elif [[ $KATAGO_BACKEND == CUDA ]]; then
  if [[ $CUDA_VERSION == 12 ]]; then
    wget -T 10 -t 5 "https://github.com/lightvector/KataGo/releases/download/v1.19.0/katago-v1.19.0-cuda12.5-cudnn9.8.0-linux-x64.zip" -O ./katago.zip
  else
    wget -T 10 -t 5 "https://github.com/lightvector/KataGo/releases/download/v1.19.0/katago-v1.19.0-cuda13.2-cudnn9.24.0-linux-x64.zip" -O ./katago.zip
  fi
fi
unzip -od data/bins ./katago.zip
chmod 755 ./data/bins/katago
cp ./data/bins/gtp_human5k_example.cfg ./data/configs/human_gtp.cfg

# download weights
wget -q -T 10 -t 5 "https://github.com/fxb6666/something-for-ikatago/releases/download/$RELEASE_VERSION/kata-weights.py" -O kata-weights.py
python3 -u ./kata-weights.py "$WEIGHT_FILE" "$KATAGO_BACKEND"
wget --retry-on-host-error --retry-on-http-error=500 -T 10 -t 5 -c -O ./data/weights/human.bin.gz "https://media.katagotraining.org/uploaded/networks/models_extra/b18c384nbt-humanv0.bin.gz"

# install dependencies
if [ "$KATAGO_BACKEND" == "CUDA" ]; then
  if [[ $CUDA_VERSION == 12 ]]; then
    if ! ldconfig -p |grep 'libcudnn\.so\.9' &>/dev/null; then
      apt-get install -y --allow-change-held-packages --allow-downgrades libcudnn9-cuda-12=9.8.0.87-1
    fi
    if ! ldconfig -p |grep 'libcublas\.so\.12' &>/dev/null; then
      apt-get install -y libcublas-12-5
    fi
    if ! ldconfig -p |grep 'libnvrtc\.so\.12' &>/dev/null; then
      apt-get install -y cuda-nvrtc-12-5
    fi
  else
    if ! ldconfig -p |grep 'libcudnn\.so\.9' &>/dev/null; then
      apt-get install -y --allow-change-held-packages --allow-downgrades libcudnn9-cuda-13=9.24.0.43-1
    fi
    if ! ldconfig -p |grep 'libcublas\.so\.13' &>/dev/null; then
      apt-get install -y libcublas-13-2
    fi
    if ! ldconfig -p |grep 'libnvrtc\.so\.13' &>/dev/null; then
      apt-get install -y cuda-nvrtc-13-2
    fi
  fi
elif [ "$KATAGO_BACKEND" == "TENSORRT" ]; then
  if [[ $CUDA_VERSION == 12 ]]; then
    if ! dpkg-query -f '${Version}' -W libnvinfer10 2>/dev/null | grep -q '10\.2\.0'; then
      wget "https://developer.download.nvidia.cn/compute/cuda/repos/ubuntu2204/x86_64/libnvinfer10_10.2.0.19-1+cuda12.5_amd64.deb" -O libnvinfer10.deb
      wget "https://developer.download.nvidia.cn/compute/cuda/repos/ubuntu2204/x86_64/libnvonnxparsers10_10.2.0.19-1+cuda12.5_amd64.deb" -O libnvonnxparsers10.deb
      dpkg -i libnvinfer10.deb libnvonnxparsers10.deb
      rm -f libnvinfer10.deb libnvonnxparsers10.deb
    fi
  else
    apt-get install -y libnvinfer10=10.16.1.11-1+cuda13.2 libnvonnxparsers10=10.16.1.11-1+cuda13.2
  fi
  if [ "$GPU_NAME" == "TeslaT4" ] && env |grep "^COLAB" &>/dev/null; then
    wget -q -T 10 -t 5 "https://github.com/fxb6666/something-for-ikatago/releases/download/v1.5.0-file.1/trtcache.tar.xz" -O trtcache.tar.xz
    tar -C ~ -xf trtcache.tar.xz
  fi
fi
ldconfig &>/dev/null
apt-get -q clean

chmod 755 ./ikatago-server
