import torch
import torch.nn as nn
import copy
from accelerate import Accelerator
from loguru import logger

from src.utils import update_ema 
from src.config import Config
from src.diffusion import GaussianDiffusion

from tqdm.auto import tqdm
import wandb
from torchvision.utils import save_image


class DiffusionTrainer(nn.Module):
    def __init__(self, model, diffusion, config: Config, accelerator: Accelerator, optimizer=None, scheduler=None, dataloader = None):
        """
        Args:
            model: SR_UNet instance
            diffusion: GaussianDiffusion instance
            config: Config instance
            accelerator: HuggingFace Accelerator instance
            optimizer:
        """
        super().__init__()
        
        self.model, self.optimizer, self.dataloader = accelerator.prepare(
            model, optimizer, dataloader
        )
        self.diffusion = diffusion
        self.config = config
        self.accelerator = accelerator
        self.scheduler = scheduler

        # EMA Network
        self.ema_model = copy.deepcopy(self.model)
        for param in self.ema_model.parameters():
            param.requires_grad = False
        self.ema_model.to(accelerator.device)
        
        # Step counter
        self.step = 0

    def train_step(self, batch):
        """
        Single training step with Gradient Accumulation support.
        """
        
        # --- Gradient Accumulation Context Manager ---
        # Bu satır sayesinde config'deki 'gradient_accumulate_every' ayarı çalışır.
        # Örneğin ayar 4 ise: 3 kere backward yapar, 4.de step atar.
        with self.accelerator.accumulate(self.model):
            
            # 1. Veriyi Ayıkla
            if isinstance(batch, (tuple, list)) and len(batch) == 2:
                low_res, high_res = batch
            else:
                high_res = batch
                low_res = None

            batch_size = high_res.shape[0]

            # 2. Zaman Adımı ve Gürültü
            t = torch.randint(0, self.config.diffusion.timesteps, (batch_size,), device=self.accelerator.device).long()
            noise = torch.randn_like(high_res)

            with self.accelerator.autocast():
                # 3. Forward Process
                x_t = self.diffusion.q_sample(x_start=high_res, t=t, noise=noise)

                # 4. Model Tahmini
                if low_res is not None:
                    pred_noise = self.model(x_t, t, low_res=low_res)
                else:
                    pred_noise = self.model(x_t, t)

                # 5. Loss Hesabı
                loss = torch.nn.functional.l1_loss(pred_noise, noise) if self.config.diffusion.loss_type == 'l1' else torch.nn.functional.mse_loss(pred_noise, noise)
           
            # 6. Backward (Accelerate handles scaling)
            self.accelerator.backward(loss)
            
            if self.accelerator.sync_gradients:
                self.accelerator.clip_grad_norm_(self.model.parameters(), 1.0)
                
            self.optimizer.step()
            if self.scheduler:
                self.scheduler.step()
            self.optimizer.zero_grad()

        # --- Context Manager Bitişi ---

        # 7. Step Artırma ve EMA (Sadece sync olduğunda yani step atıldığında)
        # accelerator.sync_gradients: Accumulation bitti ve optimizer.step() çalıştı mı?
        if self.accelerator.sync_gradients:
            self.step += 1
            if self.accelerator.is_main_process:
                if self.step % self.config.trainer.update_ema_every == 0:
                    update_ema(self.ema_model, self.model, self.config.trainer.ema_decay)

        return loss.item()
    
    def train(self):
        """Main training loop."""
        
        # 1. WandB Başlatma
        if self.config.trainer.wandb_enabled and self.accelerator.is_main_process:

            wandb.init(
                project=self.config.trainer.wandb_project,
                name=self.config.trainer.wandb_name,
                config=self.config.to_json() # Dataclass -> JSON
            )
        
        self.model.train()
        
        # Kaldığımız yerden devam ediyorsak progress bar'ı ayarla
        progress_bar = tqdm(
            total=self.config.trainer.train_num_steps,
            initial=self.step,
            disable=not self.accelerator.is_main_process,
            desc=f"Training {self.config.data.stage.upper()}"
        )
        
        while self.step < self.config.trainer.train_num_steps:
            for batch in self.dataloader:
                loss = self.train_step(batch)
                
                # Sadece gradyanlar senkronize olduğunda (Accumulation bittiğinde) loglama yap
                if self.accelerator.sync_gradients:
                    progress_bar.set_postfix(loss=f"{loss:.4f}", step=self.step)
                    progress_bar.update(1)
                    
                    if self.config.trainer.wandb_enabled and self.accelerator.is_main_process:
                        wandb.log({"loss": loss}, step=self.step)
                    
                    # --- SAVE & SAMPLE KISMI ---
                    if self.step > 0 and self.step % self.config.trainer.save_and_sample_every == 0:
                        self.save_checkpoint(f"checkpoint_{self.step}.pth")
                        
                        # Sadece ana process örnekleme yapsın (GPU çakışmasını önler)
                        if self.accelerator.is_main_process:
                            self.evaluate(batch) # Sample mantığını ayrı fonksiyon yaptım (Aşağıda)
                
                if self.step >= self.config.trainer.train_num_steps:
                    break
        
        # Final save
        self.save_checkpoint("checkpoint_final.pth")
        if self.config.trainer.wandb_enabled and self.accelerator.is_main_process:
            wandb.finish()
        
        logger.success("🎉 Training complete!")

    @torch.no_grad()
    def evaluate(self, batch):
        """
        Eğitim sırasında modelin durumunu görmek için örnekleme yapar.
        Hem Base hem SR modellerini destekler.
        """
        from torchvision.utils import make_grid, save_image
        import wandb

        # Batch'ten örnek condition çek (4 tane yeterli)
        num_samples = 4
        
        if self.config.data.stage == "base":
            # Base Model: Condition yok, rastgele gürültüden üretir
            condition = None
            high_res_real = batch[:num_samples] # Sadece kıyas için (gerçi base modelde şart değil)
        else:
            # SR Modelleri: Batch = (low_res, high_res)
            low_res, high_res = batch
            condition = low_res[:num_samples].to(self.accelerator.device)
            high_res_real = high_res[:num_samples].to(self.accelerator.device)

        # Modeli sample moduna al
        samples = self.sample(batch_size=num_samples, condition=condition)
        
        # Görselleştirme için [0, 1] aralığına çek (-1, 1'den)
        samples = (samples.clamp(-1, 1) + 1) / 2
        
        # Kayıt Yolu
        save_path = self.config.trainer.sampled_path / f"sample_{self.step}.png"

        if self.config.data.stage == "base":
            # Sadece üretilenleri kaydet
            save_image(samples, save_path, nrow=2)
            if self.config.trainer.wandb_enabled:
                wandb.log({"generated_images": [wandb.Image(save_path)]}, step=self.step)
        else:
            # SR Modeli ise: GİRDİ | ÇIKTI | GERÇEK yan yana olsun
            # Condition'ı da görselleştirilebilir hale getir
            condition_vis = (condition.clamp(-1, 1) + 1) / 2
            # Interpolate condition to match output size for visualization if needed (SR1 genelde uymaz)
            if condition_vis.shape[-1] != samples.shape[-1]:
                condition_vis = torch.nn.functional.interpolate(condition_vis, size=samples.shape[-1], mode='nearest')
            
            real_vis = (high_res_real.clamp(-1, 1) + 1) / 2
            
            # Grid oluştur: Üstte LowRes, Ortada Generated, Altta Ground Truth
            final_grid = torch.cat([condition_vis, samples, real_vis], dim=0)
            save_image(final_grid, save_path, nrow=num_samples) # Her satırda num_samples kadar
            
            if self.config.trainer.wandb_enabled:
                 wandb.log({"sr_comparison": [wandb.Image(save_path, caption="Top: Input | Mid: Output | Bot: Real")]}, step=self.step)

    @torch.no_grad()
    def sample(self, batch_size=16, condition=None):
        """
        Sample from the model.
        condition is necessary for SR models.
        """
        self.ema_model.eval()
        
        # Hedef Boyut (Model Config'den gelir)
        img_size = self.config.model.image_size
        shape = (batch_size, 3, img_size, img_size)

        # Condition kontrolü
        # Eğer SR modeli eğitiyorsak ve sample alırken condition vermezsek hata olur.
        if self.config.data.stage != "base" and condition is None:
             raise ValueError("SR modeli için sample alırken 'condition' (low_res) vermelisiniz!")

        # DDIM Sampling Çağrısı
        # accelerator.unwrap_model ile modelin ham haline erişiyoruz (DDP wrapper olmadan)
        unwrapped_model = self.accelerator.unwrap_model(self.ema_model)
        
        samples = self.diffusion.ddim_sample(
            model=unwrapped_model,
            shape=shape,
            condition=condition,
            ddim_steps=50, # Hız için 50 adım
            eta=0.0 # Deterministik
        )
        
        self.model.train() # Tekrar train moduna dön
        return samples

    def save_checkpoint(self, filename="checkpoint.pth"):
        """
        Modeli, EMA'yı ve Optimizer'ı kaydeder.
        """
        if not self.accelerator.is_main_process:
            return

        save_path = self.config.trainer.checkpoints_path / filename
        
        # Modeli wrap'ten çıkar (yoksa keylerde 'module.' öneki olur)
        unwrapped_model = self.accelerator.unwrap_model(self.model)
        unwrapped_ema = self.accelerator.unwrap_model(self.ema_model)

        checkpoint = {
            "model_state_dict": unwrapped_model.state_dict(),
            "ema_state_dict": unwrapped_ema.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "step": self.step,
            "config": self.config.to_json() # Config'i de içine gömmek hayat kurtarır
        }
        
        torch.save(checkpoint, save_path)
        logger.success(f"💾 Checkpoint saved: {save_path}")

    def load_checkpoint(self, path):
        """
        Checkpoint yükler.
        """
        logger.info(f"📂 Loading checkpoint from {path}")
        checkpoint = torch.load(path, map_location=self.accelerator.device)
        
        unwrapped_model = self.accelerator.unwrap_model(self.model)
        unwrapped_ema = self.accelerator.unwrap_model(self.ema_model)
        
        unwrapped_model.load_state_dict(checkpoint["model_state_dict"])
        unwrapped_ema.load_state_dict(checkpoint["ema_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.step = checkpoint["step"]