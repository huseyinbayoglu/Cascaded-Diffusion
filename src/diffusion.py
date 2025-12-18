import torch
import math

class GaussianDiffusion:
    """
    Gaussian diffusion utility

    Args:
    beta_start: Start value of the scheduled variance
    beta_end: End value of the scheduled variance
    timesteps: Number of time steps in the forward process
    scheduled_type:
    device = "cuda"
    """

    def __init__(self, beta_start=1e-4, beta_end=0.02, timesteps=1000,
                 clip_min = -1.0, clip_max = 1.0, scheduled_type = "linear", device = "cuda"):
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.timesteps = timesteps
        self.clip_max = clip_max
        self.clip_min = clip_min
        self.scheduled_type = scheduled_type
        self.device = device

        if self.scheduled_type == "linear":
            self.betas = self.get_linear_beta().to(self.device)
        elif self.scheduled_type == "cosine":
            self.betas = self.get_cosine_beta().to(self.device)
        else:
            raise ValueError("Use 'linear' or 'cosine' for scheduled_type ")

        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0).to(self.device)
        self.alphas_cumprod_prev = torch.cat(
            [torch.tensor([1.0], device=self.device), self.alphas_cumprod[:-1]], dim=0
        )


        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

        # Equation 7 and 8 in DDPM paper
        self.posterior_variance = (
            self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )

        self.posterior_log_variance_clipped = torch.log(
            self.posterior_variance.clamp(min=1e-20)
        )

        self.sqrt_recip_alphas_cumprod = torch.sqrt(1.0 / self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = torch.sqrt(1.0 / self.alphas_cumprod - 1)

    

        # posterior mean coefficients
        self.posterior_mean_coef1 = (
            self.betas * torch.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_mean_coef2 = (
            (1.0 - self.alphas_cumprod_prev) * torch.sqrt(self.alphas) / (1.0 - self.alphas_cumprod)
        )

    def _extract(self, a, t, x_shape):
        """
        Extract some coefficients at specified timesteps,
        then reshape to [batch_size, 1, 1, 1, 1, ...] for broadcasting purposes.

        Args:
            a: Tensor to extract from
            t: Timestep for which the coefficients are to be extracted
            x_shape: Shape of the current batched samples
        """
        batch_size = x_shape[0]
        # Move 'a' to same device as 't' for safety
        out = a.to(t.device).gather(-1, t)
        return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))
    
    # --- Forward Process ---
    def q_sample(self, x_start, t, noise=None):
        if noise is None:
            # Generate random noise
            noise = torch.randn_like(x_start)

        # x_t = mean + variance * noise
        # mean = sqrt(alpha_bar) * x_0
        # variance = sqrt(1 - alpha_bar)

        sqrt_alpha_cumprod_t = self._extract(self.sqrt_alphas_cumprod,t,x_start.shape)
        sqrt_one_minus_alpha_cumprod_t = self._extract(self.sqrt_one_minus_alphas_cumprod,t,x_start.shape)

        return sqrt_alpha_cumprod_t * x_start + sqrt_one_minus_alpha_cumprod_t * noise

    # For reverse
    def predict_start_from_noise(self, x_t, t, noise):
        """
        Modelin tahmin ettiği gürültüyü kullanarak x_0 (Temiz Resim) tahmini yapar.
        Formül: x_0 = (x_t - sqrt(1-alpha_bar) * noise) / sqrt(alpha_bar)
        """
        return (
            self._extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t
            - self._extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * noise
        )

    def q_posterior(self, x_start, x_t, t):
        """
        Geri gidiş dağılımının (posterior) ortalamasını (mean) ve varyansını hesaplar.
        q(x_{t-1} | x_t, x_0)
        """
        posterior_mean = (
            self._extract(self.posterior_mean_coef1, t, x_t.shape) * x_start
            + self._extract(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        posterior_variance = self._extract(self.posterior_variance, t, x_t.shape)
        posterior_log_variance_clipped = self._extract(self.posterior_log_variance_clipped, t, x_t.shape)

        return posterior_mean, posterior_variance, posterior_log_variance_clipped

    def p_mean_variance(self, model, x, t, clip_denoised=True):
        """
        Modeli kullanarak x_{t-1} için ortalama ve varyans tahmini yapar.
        1. Model gürültüyü tahmin eder.
        2. predict_start_from_noise ile x_0 tahmin edilir.
        3. q_posterior ile x_{t-1} dağılımı bulunur.
        """
        # Model tahmini (Gürültü)
        pred_noise = model(x, t)

        # x_0 tahmini
        x_recon = self.predict_start_from_noise(x, t=t, noise=pred_noise)

        if clip_denoised:
            x_recon = torch.clamp(x_recon, self.clip_min, self.clip_max)

        # Posterior (x_{t-1}) hesapla
        model_mean, posterior_variance, posterior_log_variance = self.q_posterior(
            x_start=x_recon, x_t=x, t=t
        )
        return model_mean, posterior_variance, posterior_log_variance

    def p_sample(self, model, x, t, clip_denoised=True):
        """
        Tek bir sampling adımı: x_t -> x_{t-1}
        """
        model_mean, _, model_log_variance = self.p_mean_variance(
            model, x=x, t=t, clip_denoised=clip_denoised
        )

        # Rastgele gürültü z (Langevin dynamics)
        noise = torch.randn_like(x)

        # t=0 ise gürültü ekleme (Son adım temiz olmalı)
        # Maske oluştur: t != 0 ise 1, t == 0 ise 0
        nonzero_mask = (t != 0).float().view(-1, *([1] * (len(x.shape) - 1)))

        return model_mean + nonzero_mask * torch.exp(0.5 * model_log_variance) * noise
    
    @torch.no_grad()
    def ddim_sample(self, model, shape, condition=None, ddim_steps=50, eta=0.0):
        """
        DDIM method for fast sampling 
        
        Args:
            model: Trained U-Net model
            shape: (Batch, Channels, Height, Width)
            condition: SR models for Low-Res input (None ise Base model gibi davranır)
            ddim_steps: Number of steps to generate
            eta: 0.0 -> Deterministic (DDIM), 1.0 -> DDPM
        """
        device = self.device
        b = shape[0]

        # 1. Adım Seçimi (Örn: 0, 20, 40... gibi atlayarak seçer)
        # [-1] ile diziyi ters çevirip (999 -> 0) listeliyoruz
        times = torch.linspace(0, self.timesteps - 1, steps=ddim_steps + 1).long().to(device)
        time_pairs = list(zip(reversed(times[:-1]), reversed(times[1:])))

        # 2. Başlangıç Gürültüsü
        img = torch.randn(shape, device=device)

        for i, (t, t_prev) in enumerate(time_pairs):
            # Batch için zaman tensörleri
            t_tensor = torch.full((b,), t, device=device, dtype=torch.long)
            
            # --- MODEL TAHMİNİ ---
            # SR modelleri için 'condition' parametresini modele gönderiyoruz
            if condition is not None:
                # SR Modeli: Input = x_t, Timestep = t, Condition = low_res
                # ModelConfig'de in_channels=6 ayarladığımız için model bunu concat yapıyor olmalı
                # VEYA modelin forward metodu 'low_res' argümanı alıyorsa:
                pred_noise = model(img, t_tensor, low_res=condition)
            else:
                # Base Model: Sadece x_t ve t
                pred_noise = model(img, t_tensor)

            # --- DDIM MATEMATİĞİ ---
            
            # Alpha değerlerini çek
            alpha_cumprod_t = self._extract(self.alphas_cumprod, t_tensor, img.shape)
            alpha_cumprod_t_prev = self._extract(self.alphas_cumprod, torch.full((b,), t_prev, device=device, dtype=torch.long), img.shape)

            # 1. x_0 (Temiz Resim) Tahmini
            # Bölme hatası olmasın diye epsilon (1e-8) ekliyoruz
            pred_x0 = (img - torch.sqrt(1 - alpha_cumprod_t) * pred_noise) / (torch.sqrt(alpha_cumprod_t) + 1e-8)
            
            # Clip (Piksellerin -1, 1 dışına taşmasını engelle)
            if self.clip_min is not None and self.clip_max is not None:
                pred_x0 = torch.clamp(pred_x0, self.clip_min, self.clip_max)

            # 2. Sigma (Varyans) Hesabı
            # eta=0 ise sigma=0 olur (Tam deterministik)
            sigma_t = eta * torch.sqrt(
                (1 - alpha_cumprod_t_prev) / (1 - alpha_cumprod_t) * (1 - alpha_cumprod_t / alpha_cumprod_t_prev)
            )

            # 3. x_{t-1} Yönü (Direction pointing to x_t)
            # Karekök içi negatif olmasın diye clamp(min=0) hayati önem taşır!
            pred_dir_xt = torch.sqrt(
                torch.clamp(1 - alpha_cumprod_t_prev - sigma_t**2, min=0)
            ) * pred_noise

            # 4. Bir sonraki adım (Update Step)
            noise = torch.randn_like(img) if eta > 0 else 0.
            img = torch.sqrt(alpha_cumprod_t_prev) * pred_x0 + pred_dir_xt + sigma_t * noise

        return img

    def get_linear_beta(self):
        # linear scheduled beta
        return torch.linspace(self.beta_start,self.beta_end,self.timesteps, dtype=torch.float32)

    def get_cosine_beta(self, s=0.008):
        # cosine scheduled beta as proposed in https://arxiv.org/abs/2102.09672
        # cosine scheduled beta better for low resolution
        steps = self.timesteps + 1
        x = torch.linspace(0,self.timesteps,steps,dtype=torch.float32).to(self.device)

        alphas_cumprod = torch.cos(((x / self.timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]

        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0.0001, 0.9999)
