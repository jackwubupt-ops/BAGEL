"""Loss for packed VAE tokens, including clean conditioning images."""


def packed_flow_mse(pred, target, timesteps, *, optimized):
    # PackedDataset emits one prediction per supervised latent, in packing
    # order. Clean conditioning latents have timestep 0 after the sigmoid.
    # Only the all-supervised case permits skipping the dynamic GPU mask.
    if not optimized or pred.shape[0] != target.shape[0]:
        target = target[timesteps > 0]
    if pred.shape != target.shape:
        raise ValueError(f"Packed flow shape mismatch: {pred.shape} vs {target.shape}")
    return (pred - target) ** 2
