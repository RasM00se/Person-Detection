#!/usr/bin/bash

# Graphics packages 
# Required: samna (imported by sinabs.backend.dynapcnn) loads samnagui, which needs libGLU
apt-get update -y \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y libxcb1 libgl1 libglu1-mesa

# Remove .gitconfig installed by the PyTorch container, which blocks the .gitconfig installed by vscode
rm /root/.gitconfig

# Install python deps
pip install snntorch tonic sinabs samna mlflow fvcore

# Install sinabs-exodus
# This compiles the wheel (skip if it takes lots of time)
# --no-build-isolation because it doesn't find system packages like torch otherwise
pip install sinabs-exodus --no-build-isolation