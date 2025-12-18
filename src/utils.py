import torch

def update_ema(ema_model, model, decay=0.995):
    """
    Exponential Moving Average.
    """
    with torch.no_grad():
        msd = model.state_dict()
        emsd = ema_model.state_dict()

        for name, param in ema_model.named_parameters():
            if param.requires_grad: # Sadece eğitilen parametreleri güncelle
                model_param = msd[name].to(param.device)
                
                # EMA Formülü: new_avg = decay * old_avg + (1-decay) * new_val
                param.data.mul_(decay).add_(model_param.data, alpha=1 - decay)
