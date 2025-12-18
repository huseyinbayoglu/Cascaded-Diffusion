# src/builder.py
import torch
from torch.utils.data import DataLoader
from accelerate import Accelerator
from loguru import logger

from src.dataset import WinterDataset
from src.modules import SR_UNet
from src.diffusion import GaussianDiffusion
from src.trainer import DiffusionTrainer
from src.config import Config


def build_trainer(config: Config) -> DiffusionTrainer:
    """
    Factory function to build the complete training pipeline.
    
    Args:
        config: Full Config object loaded from JSON
        
    Returns:
        DiffusionTrainer ready to train
    """
    
    # 1. Accelerator Setup
    accelerator = Accelerator(
        mixed_precision=config.trainer.mixed_precision,
        gradient_accumulation_steps=config.trainer.gradient_accumulate_every,
    )
    
    # 2. Dataset & DataLoader
    dataset = WinterDataset(config.data)
    
    if accelerator.is_main_process:
        logger.info(f"📁 Dataset loaded: {len(dataset)} images")
    
    dataloader = DataLoader(
        dataset, 
        batch_size=config.trainer.train_batch_size, 
        shuffle=True, 
        num_workers=config.trainer.num_workers,
        pin_memory=True,
        drop_last=True  # Important for consistent batch sizes
    )

    # 3. Model (SR_UNet)
    model = SR_UNet(
        dim=config.model.dim,
        image_size=config.model.image_size,
        in_channels=config.model.in_channels,
        out_channels=config.model.out_channels,
        dim_mults=config.model.dim_mults,
        has_attention=config.model.has_attention,
        num_res_blocks=config.model.num_res_blocks,
        norm_groups=config.model.norm_groups,
        dropout=config.model.dropout,
    )

    # 4. Diffusion (GaussianDiffusion)
    diffusion = GaussianDiffusion(
        beta_start=config.diffusion.beta_start,
        beta_end=config.diffusion.beta_end,
        timesteps=config.diffusion.timesteps,
        clip_min=config.diffusion.clip_min,
        clip_max=config.diffusion.clip_max,
        scheduled_type=config.diffusion.scheduled_type,
        device=accelerator.device,
    )

    # 5. Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.trainer.train_lr,
        betas=(0.9, 0.99),
    )

    # 6. Build Trainer (All stages use the same DiffusionTrainer)
    trainer = DiffusionTrainer(
        model=model,
        diffusion=diffusion,
        config=config,
        accelerator=accelerator,
        optimizer=optimizer,
        scheduler=None,  # Add LR scheduler if needed
        dataloader=dataloader,
    )
    
    if accelerator.is_main_process:
        logger.info(f"🎯 Stage: {config.data.stage.upper()}")
        logger.info(f"🖼️  Image Size: {config.model.image_size}")
        logger.info(f"📦 Batch Size: {config.trainer.train_batch_size}")
        logger.info(f"🔢 Model Params: {sum(p.numel() for p in model.parameters()):,}")
    
    return trainer