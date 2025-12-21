# Cascaded Diffusion Model (1024x1024)

A PyTorch implementation of a Cascaded Denoising Diffusion Probabilistic Model (DDPM) designed for high-resolution image generation.

This project implements a multi-stage pipeline to efficiently generate high-fidelity images by progressively increasing resolution, utilizing a patch-based approach for the final stage to optimize computational resources.

## Project Status: Work in Progress

This repository contains the complete model architecture and training pipeline code.

- **Codebase:** Implemented and ready for deployment.
- **Multi-GPU:** The code is designed and implemented for Multi-GPU training using `torch.distributed`.
- **Current State:** Training has not been started yet. Consequently, the codebase has not been fully tested at scale and may contain undiscovered bugs.

## Architecture Overview

The generation process is split into 3 Cascaded Stages to handle the high dimensionality of 1024x1024 images:

### Stage 1: Base Generation (Low Resolution)
- **Goal:** Generate the structural foundation of the image.
- **Method:** Standard DDPM.
- **Output:** Coarse resolution (e.g., 64x64).

### Stage 2: Super-Resolution (Intermediate)
- **Goal:** Upsample the base image and add intermediate details.
- **Method:** Conditional DDPM (Super-Resolution).
- **Output:** 256x256 resolution.

### Stage 3: Patch-Based Refinement (High Resolution)
- **Goal:** Generate fine details for the final 1024x1024 output.
- **Method:** Patch-Based Processing.
- **Details:** Instead of processing the full 1024x1024 image globally, this stage is trained on 256x256 crops (patches). It learns to refine a blurry or upsampled 256x256 patch into a sharp, high-frequency 256x256 patch. These patches are then assembled to form the final high-resolution image.

## Key Features

- **Multi-GPU Support:** Implemented using PyTorch DDP for scalable training.
- **Custom DDPM:** Built from scratch.
- **Memory Efficiency:** Patch-based approach in Stage 3 allows training high-resolution models on limited VRAM.
