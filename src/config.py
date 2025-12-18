from __future__ import annotations
import dataclasses
import os
import pathlib
from typing import List, Optional, Tuple
import dataclasses_json

@dataclasses_json.dataclass_json
@dataclasses.dataclass
class DataConfig:
    """Dataset and augmentation settings"""
    dataset_dir: str    
    stage: str = "base"           # "base", "sr1", "sr2"          
    image_size: int = 64          # The dim that model works on
    channels: int = 3             
    
    # For SR models
    patch_size: int | None = None          # crop size for SR2
    random_crop: bool = False              # True for SR2
    low_res_size: int | None = None        # Condition image size
    condition_noise_level: float = 0.0     # Augmentation noise (0.1 for SR)

    @property
    def dataset_path(self) -> pathlib.Path:
        return pathlib.Path(self.dataset_dir)


@dataclasses_json.dataclass_json
@dataclasses.dataclass
class ModelConfig:
    """U-Net Architecture Settings"""
    image_size: int               # Base: 64, SR: 256
    in_channels: int              # Base: 3, SR: 6 (3 img + 3 cond)
    out_channels: int             # 3 (Noise)
    dim: int                     
    
    dim_mults: Tuple[int, ...] = (1, 2, 4, 8)
    has_attention: Tuple[bool, ...] = (False, False, True, True)
    num_res_blocks: int = 2
    dropout: float = 0.0
    norm_groups: int = 32
    
    # Init/Out dim opsiyonel override
    init_dim: int | None = None
    
    def __post_init__(self):
        # Tuple json'dan bazen list gelir, tuple'a zorlayalım
        self.dim_mults = tuple(self.dim_mults)
        self.has_attention = tuple(self.has_attention)


@dataclasses_json.dataclass_json
@dataclasses.dataclass
class DiffusionConfig:
    """DDPM/DDIM Settings"""
    timesteps: int = 1000
    loss_type: str = 'l1'         # 'l1' veya 'l2'
    objective: str = 'pred_noise' # 'pred_noise' veya 'pred_x0'
    beta_schedule: str = 'linear' # 'linear' or 'cosine' (cosine is recommended for SR)
    beta_start: float = 1e-4
    beta_end: float = 0.02
    clip_min: float = -1.0
    clip_max: float = 1.0   
    scheduled_type: str = "linear"
    device: str = "cuda"

@dataclasses_json.dataclass_json
@dataclasses.dataclass
class TrainerConfig:
    """Train loop configarutes"""
    log_dir: str
    
    # Hyperparameters
    train_batch_size: int = 32
    train_lr: float = 1e-4
    train_num_steps: int = 100000
    gradient_accumulate_every: int = 1
    mixed_precision: str = "fp16" # 'no', 'fp16', 'bf16'
    
    # EMA
    ema_decay: float = 0.995
    step_start_ema: int = 2000
    update_ema_every: int = 10
    
    # Saving & Logging
    save_and_sample_every: int = 1000
    num_workers: int = 4
    seed: int = 42
    
    # WandB
    wandb_enabled: bool = False
    wandb_project: str | None = None
    wandb_name: str | None = None

    @property
    def logging_dir(self) -> pathlib.Path:
        path = pathlib.Path(self.log_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def checkpoints_path(self) -> pathlib.Path:
        path = self.logging_dir / 'checkpoints'
        path.mkdir(parents=True, exist_ok=True)
        return path
    
    @property
    def sampled_path(self) -> pathlib.Path:
        path = self.logging_dir / 'sampled'
        path.mkdir(parents=True, exist_ok=True)
        return path


@dataclasses_json.dataclass_json
@dataclasses.dataclass
class Config:
    data: DataConfig          
    model: ModelConfig
    diffusion: DiffusionConfig
    trainer: TrainerConfig

    @staticmethod
    def load(file_path: str | pathlib.Path, encoding: str = "utf-8") -> Config:
        with open(file_path, 'r', encoding=encoding) as file:
            json_str = file.read()
            # from_json metodu dataclasses_json dekoratörü sayesinde gelir
            return Config.from_json(json_str)