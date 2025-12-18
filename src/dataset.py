import torch
import torch.nn.functional as F
from PIL import Image
import os
import glob
from src.config import DataConfig
from torch.utils.data import Dataset
import torchvision.transforms as T


class WinterDataset(Dataset):
    def __init__(self, config: DataConfig):
        # The pics in the dataset are 1024x1024 and winter landscapes images
        self.config = config
        self.samples = [(p, 0) for p in glob.glob(os.path.join(config.dataset_dir, "*.jpg"))]
        self.samples += [(p, 0) for p in glob.glob(os.path.join(config.dataset_dir, "*.png"))]
        self.loader = lambda path: Image.open(path).convert("RGB")

        # self.transform takes the high res 1024x1024 image and preprocesses it
        if self.config.stage == "sr2":
            # crop 256x256 patch from 1024x1024 image
            self.transform = T.Compose([
                T.RandomCrop(config.patch_size),
                T.ToTensor(),
                T.Lambda(lambda t: (t * 2) - 1)
            ])
        elif self.config.stage == "sr1":
            # resize to 256x256 
            self.transform = T.Compose([
                T.Resize((config.image_size, config.image_size)),
                T.ToTensor(),
                T.Lambda(lambda t: (t * 2) - 1)
            ])
        else: # "base"
            # resize to 64x64
            self.transform = T.Compose([
                T.Resize((config.image_size, config.image_size)),
                T.ToTensor(),
                T.Lambda(lambda t: (t * 2) - 1)
            ])
        
        if len(self.samples) == 0:
            raise RuntimeError(f"No images found in {config.dataset_dir}. Check path extension (jpg/png).")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        # 1. Load high res image
        img_path, _ = self.samples[index]
        hr_img = self.loader(img_path)
        hr_tensor = self.transform(hr_img)

        # BASE CASE
        if self.config.stage == "base":
            return hr_tensor # Returns (3, 64, 64) (c,h,w)

        # SR1 and SR2 Common Logic: Low Res Generation
        # SR1: 256 -> 64 -> 256
        # SR2: 256 -> 64 -> 256 (Patch üzerinden)
        lr_tensor = F.interpolate(hr_tensor.unsqueeze(0), size=(self.config.low_res_size, self.config.low_res_size), mode='bicubic', align_corners=False)
        # 256'e çıkar   
        lr_tensor = F.interpolate(lr_tensor, size=(self.config.image_size, self.config.image_size), mode='bicubic', align_corners=False)
        lr_tensor = lr_tensor.squeeze(0)

        # Augmentation (Sabit Gürültü)  
        if self.config.condition_noise_level > 0:
            lr_tensor += torch.randn_like(lr_tensor) * self.config.condition_noise_level

        return lr_tensor, hr_tensor


