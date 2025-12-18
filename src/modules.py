import torch 
import torch.nn as nn
import math
import copy 

class AttentionBlock(nn.Module):
    """Applies self-attention.

    Args:
        channels: Number of units in the dense layers
        groups: Number of groups to be used for GroupNormalization layer
    """
    def __init__(self, channels, groups=32):
        super().__init__()
        self.norm = nn.GroupNorm(groups, channels)
        
        self.q = nn.Conv2d(channels, channels, 1)
        nn.init.xavier_uniform_(self.q.weight)
        nn.init.zeros_(self.q.bias)
        
        self.k = nn.Conv2d(channels, channels, 1)
        nn.init.xavier_uniform_(self.k.weight)
        nn.init.zeros_(self.k.bias)
        
        self.v = nn.Conv2d(channels, channels, 1)
        nn.init.xavier_uniform_(self.v.weight)
        nn.init.zeros_(self.v.bias)
        
        self.proj = nn.Conv2d(channels, channels, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

        # define the scale
        self.scale = channels ** -0.5
    
    def forward(self, x):
        batch, channels, height, width = x.shape
        norm_x = self.norm(x)
        q = self.q(norm_x).view(batch, channels, -1).permute(0, 2, 1)
        k = self.k(norm_x).view(batch, channels, -1)
        v = self.v(norm_x).view(batch, channels, -1).permute(0, 2, 1)
        
        attn_score = torch.bmm(q, k) * self.scale
        attn_score = torch.softmax(attn_score, dim = -1)

        out = torch.bmm(attn_score, v)
        out = out.permute(0,2,1).view(batch, channels, height, width)

        out = self.proj(out)

        return x + out

class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim 
        self.half_dim = dim // 2

        emb_calc = math.log(10000) / (self.half_dim - 1)
        emb_tensor = torch.exp(torch.arange(self.half_dim, dtype = torch.float32) * -emb_calc)

        self.register_buffer("emb", emb_tensor)

    def forward(self, inputs): #t
        inputs = inputs.to(torch.float32)
        emb = inputs[:,None] * self.emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim = -1)
        return  emb
        
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_emb_dim, groups = 32, dropout=0.1):
        super().__init__()

        # Silu activation function
        self.activation = nn.SiLU()
        
        # -- First conv block --
        self.norm1 = nn.GroupNorm(groups, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        nn.init.xavier_uniform_(self.conv1.weight)
        nn.init.zeros_(self.conv1.bias)
        
        # -- Time embedding projection --
        # To align the time embedding with the image feature channels
        self.time_mlp = nn.Linear(time_emb_dim, out_channels)
        nn.init.xavier_uniform_(self.time_mlp.weight)
        nn.init.zeros_(self.time_mlp.bias)

        # -- Second conv block --
        self.norm2 = nn.GroupNorm(groups, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        nn.init.xavier_uniform_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

        # Shortcut (Skip connection)
        # If the in channels and out channels has different size use 1x1 conv layer (dense layer) to equal it
        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels,out_channels, kernel_size=1)
            nn.init.xavier_uniform_(self.shortcut.weight)
            nn.init.zeros_(self.shortcut.bias)
        else:
            # Use identity layer ( f(x) = x )
            self.shortcut = nn.Identity()
        
    def forward(self, x, t):
        """
        x: Image tensor (batch, channels, height, width)
        t: Time embedding tensor (batch, time_emb_dim)

        x -> normalized x -> conv1(x) -> activation -> time embedding -> conv2(x) -> activation -> shortcut(x)
        """
        
        # First block
        h = self.norm1(x)
        h = self.conv1(h)
        h = self.activation(h)
        
        # Time injection
        # The tensor t comes in with shape (Batch, time_emb_dim).
        # We pass it through the MLP to obtain (Batch, Out_Channels).
        t_emb = self.activation(t)
        t_emb = self.time_mlp(t_emb)
        t_emb = t_emb[:, :, None, None]
        h = h + t_emb 

        # Second block
        h = self.norm2(h)
        h = self.conv2(h)
        h = self.activation(h)

        # Shortcut
        return h + self.shortcut(x)

class DownSample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.op = nn.Conv2d(channels, channels, 3, padding=1, stride=2)     
        nn.init.xavier_uniform_(self.op.weight)
        nn.init.zeros_(self.op.bias)
    
    def forward(self, x):
        """
        x: Image tensor (batch, channels, height, width)
        """
        return self.op(x)

class UpSample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode='nearest')
        self.conv = nn.Conv2d(channels, channels, 3, 1, padding=1)  
        nn.init.xavier_uniform_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)
    
    def forward(self, x):
        """
        x: Image tensor (batch, channels, height, width)
        """
        x = self.upsample(x)
        x = self.conv(x)
        return x

class SR_UNet(nn.Module):
    """
    Tek ve Birleşik U-Net Modeli.
    Hem Base Model (Unconditional) hem de SR Model (Conditional) olarak çalışır.
    Farkı 'in_channels' ve forward metodundaki 'low_res' belirler.
    """
    def __init__(self, 
                 in_channels=3, # Config'den gelecek (Base=3, SR=6)
                 out_channels=3, 
                 image_size=64,
                 dim=64,
                 dim_mults=(1, 2, 4, 8),
                 has_attention=(False, False, True, True),
                 num_res_blocks=2, 
                 norm_groups=32,
                 dropout=0.1):
        super().__init__()

        self.in_channels = in_channels
        self.image_size = image_size
        self.has_attention = has_attention 
        
        # Gerçek genişlikleri hesapla
        widths = [dim * m for m in dim_mults]
        self.widths = widths

        # 1. Initial Convolution
        # DİKKAT: in_channels burada direkt kullanılıyor. 
        # Config dosyasında SR için 6 gönderdiğimiz için burası otomatik 6 alacak.
        self.init_conv = nn.Conv2d(in_channels, widths[0], kernel_size=3, padding=1)
        nn.init.xavier_uniform_(self.init_conv.weight)
        nn.init.zeros_(self.init_conv.bias)

        # Time Embedding
        time_dim = widths[0] * 4
        self.time_embed = TimeEmbedding(time_dim)

        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        # --- Dynamic Skip Channel Calculation ---
        skip_channels_stack = [widths[0]]
        for i in range(len(widths)):
            for _ in range(num_res_blocks):
                skip_channels_stack.append(widths[i])
            if i != len(widths) - 1:
                skip_channels_stack.append(widths[i])

        # --- DOWN BLOCKS ---
        self.down_blocks = nn.ModuleList()
        curr_channels = widths[0]

        for i in range(len(widths)):
            level_blocks = nn.ModuleList()
            out_ch = widths[i]

            for _ in range(num_res_blocks):
                level_blocks.append(ResidualBlock(curr_channels, out_ch, time_dim, norm_groups, dropout))
                if has_attention[i]:
                    level_blocks.append(AttentionBlock(out_ch, norm_groups))
                curr_channels = out_ch

            if i != len(widths) - 1:
                level_blocks.append(DownSample(curr_channels))
                # Downsample sonrası kanal sayısı değişmez (benim yazdığım DownSample'da)
                # Eğer değişseydi burada güncellerdik.

            self.down_blocks.append(level_blocks)

        # --- MIDDLE BLOCKS ---
        mid_channels = widths[-1]
        self.mid_block1 = ResidualBlock(mid_channels, mid_channels, time_dim, norm_groups, dropout)
        self.mid_attn = AttentionBlock(mid_channels, norm_groups)
        self.mid_block2 = ResidualBlock(mid_channels, mid_channels, time_dim, norm_groups, dropout)

        # --- UP BLOCKS ---
        self.up_blocks = nn.ModuleList()
        
        for i in reversed(range(len(widths))):
            level_blocks = nn.ModuleList()
            out_ch = widths[i]

            for _ in range(num_res_blocks + 1):
                skip_ch = skip_channels_stack.pop()
                level_blocks.append(ResidualBlock(curr_channels + skip_ch, out_ch, time_dim, norm_groups, dropout))
                
                if has_attention[i]:
                    level_blocks.append(AttentionBlock(out_ch, norm_groups))
                
                curr_channels = out_ch

            if i != 0:
                level_blocks.append(UpSample(curr_channels))

            self.up_blocks.append(level_blocks)

        # Final Output
        self.norm_out = nn.GroupNorm(norm_groups, widths[0])
        self.conv_out = nn.Conv2d(widths[0], out_channels, kernel_size=3, padding=1)
        nn.init.zeros_(self.conv_out.weight)

    def forward(self, x, t, low_res=None):
        """
        x: Noisy Image (Batch, 3, H, W)
        t: Timesteps (Batch,)
        low_res: Condition Image (Batch, 3, H, W) -> Sadece SR modelleri için
        """
        
        # Eğer SR modeli ise (low_res doluysa), birleştirme yap
        if low_res is not None:
            # Güvenlik Kontrolü
            if x.shape[2:] != low_res.shape[2:]:
                 raise ValueError(f"Shape Mismatch! x: {x.shape}, low_res: {low_res.shape}")
            
            # Kanal Birleştirme (3 + 3 = 6 Kanal)
            x = torch.cat([x, low_res], dim=1)
        
        # Base Model ise (low_res None), x olduğu gibi (3 Kanal) devam eder.
        # init_conv zaten config'e göre (3 veya 6) ayarlandığı için sorun çıkmaz.

        # 1. Init Conv
        x = self.init_conv(x)

        # 2. Time Embedding
        t = self.time_embed(t)
        t = self.time_mlp(t)

        skips = [x]

        # --- DOWN ---
        for i, level in enumerate(self.down_blocks):
            for block in level:
                if isinstance(block, ResidualBlock):
                    x = block(x, t)
                    if not self.has_attention[i]: skips.append(x)
                elif isinstance(block, AttentionBlock):
                    x = block(x)
                    skips.append(x)
                elif isinstance(block, DownSample):
                    x = block(x)
                    skips.append(x)

        # --- MID ---
        x = self.mid_block1(x, t)
        x = self.mid_attn(x)
        x = self.mid_block2(x, t)

        # --- UP ---
        for i, level in enumerate(self.up_blocks):
            for block in level:
                if isinstance(block, ResidualBlock):
                    skip = skips.pop()
                    x = torch.cat([x, skip], dim=1)
                    x = block(x, t)
                elif isinstance(block, AttentionBlock):
                    x = block(x)
                elif isinstance(block, UpSample):
                    x = block(x)

        x = self.norm_out(x)
        x = nn.SiLU()(x)
        x = self.conv_out(x)

        return x



