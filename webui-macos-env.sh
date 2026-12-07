#!/bin/bash
####################################################################
#                          macOS defaults                          #
# Please modify webui-user.sh to change these instead of this file #
####################################################################

export install_dir="$HOME"
export COMMANDLINE_ARGS="--skip-torch-cuda-test --upcast-sampling --no-half-vae"
export TORCH_COMMAND="pip install torch torchvision"
export PYTORCH_ENABLE_MPS_FALLBACK=1

####################################################################
