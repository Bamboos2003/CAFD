#!/usr/bin/env bash
set -euo pipefail

# Install dependencies inside an activated Python 3.10 environment.
cd "$(dirname "$0")/.."
python -m pip install 'pip==26.1.1' 'setuptools==81.0.0' 'wheel==0.47.0' 'packaging==26.0' 'ninja==1.13.0'
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 \
  -c requirements-lock.txt 'torch==2.7.0+cu128' 'torchvision==0.22.0+cu128'
DS_BUILD_OPS=0 python -m pip install --no-build-isolation -r requirements.txt
