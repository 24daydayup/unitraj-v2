import os
import math
import random
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from einops import rearrange, repeat
from utils.unitraj import RotaryEmbedding
from diffusion_train import PairDataset  # Import PairDataset from sibling file

# ==============================================================================
# 1. DiT Components (Modified from utils.unitraj to support AdaLN)
# ==============================================================================

class SparseMoE(nn.Module):
    """
    Sparse Mixture of Experts (MoE) Layer.
    Uses Top-K gating to select experts.
    """
    def __init__(self, hidden_size, num_experts=4, top_k=2, mlp_ratio=4.0):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        
        # Router (Gate)
        self.gate = nn.Linear(hidden_size, num_experts)
        
        # Experts
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_size, mlp_hidden_dim),
                nn.GELU(),
                nn.Linear(mlp_hidden_dim, hidden_size),
            ) for _ in range(num_experts)
        ])

    def forward(self, x):
        # x: [B, L, D]
        B, L, D = x.shape
        x_flat = x.reshape(-1, D) # [N, D]
        
        # Routing
        logits = self.gate(x_flat) # [N, E]
        weights = F.softmax(logits, dim=-1)
        
        # Top-K
        top_k_weights, top_k_indices = torch.topk(weights, self.top_k, dim=-1) # [N, K]
        top_k_weights = top_k_weights / (top_k_weights.sum(dim=-1, keepdim=True) + 1e-6) # Normalize
        
        # Execute Experts (Loop version for simplicity/compatibility)
        # (For production, use efficient scatter/gather kernels)
        out = torch.zeros_like(x_flat)
        
        for k in range(self.top_k):
            idx = top_k_indices[:, k] # [N]
            val = top_k_weights[:, k].unsqueeze(1) # [N, 1]
            
            for e_idx in range(self.num_experts):
                mask = (idx == e_idx)
                if mask.any():
                    expert_input = x_flat[mask]
                    expert_output = self.experts[e_idx](expert_input)
                    out[mask] += expert_output * val[mask]
                    
        return out.reshape(B, L, D)

def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

class DiTBlock(nn.Module):
    """
    Transformer Block with Adaptive Layer Norm (AdaLN) and optional MoE.
    Condition (t, c) is injected via AdaLN.
    """
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, use_moe=False, num_experts=4, **kwargs):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        
        if use_moe:
            self.mlp = SparseMoE(hidden_size, num_experts=num_experts, mlp_ratio=mlp_ratio)
        else:
            mlp_hidden_dim = int(hidden_size * mlp_ratio)
            self.mlp = nn.Sequential(
                nn.Linear(hidden_size, mlp_hidden_dim),
                nn.GELU(),
                nn.Linear(mlp_hidden_dim, hidden_size),
            )
            
        # adaLN modulation: predict 6 parameters (shift1, scale1, gate1, shift2, scale2, gate2)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

    def forward(self, x, c, rope_cos=None, rope_sin=None):
        # c is the conditioning embedding (time + context)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        
        # Attention Block
        x_norm = modulate(self.norm1(x), shift_msa, scale_msa)
        
        # Apply RoPE manually if using nn.MultiheadAttention or custom attention
        # For simplicity here, we use standard MHA. If RoPE is strictly needed as per unitraj.py,
        # we would integrate it. unitraj.py has a custom Attention with RoPE.
        # Let's assume standard PE for this demo or minimal RoPE integration if easy.
        # Given unitraj.py has RoPE, let's just stick to absolute PE for simplicity in this demo,
        # OR use the custom Attention from unitraj if we can inject AdaLN.
        # To keep it self-contained and robust, I'll use standard MHA here.
        
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + gate_msa.unsqueeze(1) * attn_out
        
        # MLP Block
        x_norm = modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(x_norm)
        return x

class FinalLayer(nn.Module):
    def __init__(self, hidden_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x

class TrajectoryDiT(nn.Module):
    """
    Diffusion Transformer for Trajectory Generation.
    Inputs:
        x: Noisy trajectory [B, L, 2]
        t: Timestep [B]
        y: Condition (e.g., coarse trajectory) [B, L, 2]
    """
    def __init__(self, input_dim=2, hidden_size=256, depth=6, num_heads=4, max_len=200, use_moe=True, context_dim=128):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        
        # Input Projection
        self.x_embedder = nn.Linear(input_dim, hidden_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, max_len, hidden_size))
        
        # Condition Projection (Coarse trajectory as condition)
        # We can treat coarse trajectory as a global condition or token-wise condition.
        # Here we encode it into a global vector for AdaLN.
        self.y_embedder = nn.Sequential(
            nn.Linear(input_dim * max_len, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

        # Context Projection
        self.context_embedder = nn.Sequential(
            nn.Linear(context_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        
        # Time Embedding
        self.t_embedder = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        
        # Blocks
        self.blocks = nn.ModuleList([
            DiTBlock(hidden_size, num_heads, use_moe=use_moe) for _ in range(depth)
        ])
        
        # Final Layer
        self.final_layer = FinalLayer(hidden_size, input_dim)
        
        self.initialize_weights()

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # Initialize pos_embed
        nn.init.normal_(self.pos_embed, std=0.02)

        # Zero-out adaLN modulation layers
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
        
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def get_timestep_embedding(self, t, dim):
        # t: [B] tensor of float/int
        # Sinusoidal embedding
        half_dim = dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device) * -emb)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        if dim % 2 == 1:  # zero pad
            emb = nn.functional.pad(emb, (0, 1, 0, 0))
        return emb

    def forward(self, x, t, coarse, context=None, mask=None):
        """
        x: [B, L, 2] (Noisy)
        t: [B] (Timestep 0-1 or 0-1000)
        coarse: [B, L, 2] (Condition)
        context: [B, T_ctx, C] or [B, C] (Optional context)
        """
        B, L, _ = x.shape
        
        # Embed Inputs
        x = self.x_embedder(x) + self.pos_embed[:, :L, :]
        
        # Embed Time
        t_emb = self.get_timestep_embedding(t * 1000, self.hidden_size) # Scale t to large range for sin/cos
        t_emb = self.t_embedder(t_emb)
        
        # Embed Condition
        # Flatten coarse for simple global conditioning
        # (Improvement: use Cross-Attention for token-wise conditioning)
        coarse_flat = coarse.reshape(B, -1)
        y_emb = self.y_embedder(coarse_flat)

        # Embed Context
        if context is not None:
            # If context is sequence [B, T, C], pool it or use it.
            # For simplicity, we mean pool it here to get global context if we use AdaLN.
            # (To use full sequence, we would need cross-attn in DiTBlock)
            if context.ndim == 3:
                context = context.mean(dim=1) # [B, C]
            ctx_emb = self.context_embedder(context)
            y_emb = y_emb + ctx_emb
        
        # Combine condition
        c = t_emb + y_emb
        
        # Blocks
        for block in self.blocks:
            x = block(x, c)
            
        # Final
        x = self.final_layer(x, c)
        return x

# ==============================================================================
# 2. Rectified Flow (Flow Matching) Training Logic
# ==============================================================================

def compute_spectral_loss(pred_v, target_v):
    """
    Compute Spectral Consistency Loss in Frequency Domain (FFT).
    Ensures global geometric consistency and reduces high-frequency jitter.
    Args:
        pred_v: [B, L, 2]
        target_v: [B, L, 2]
    """
    # FFT over the time dimension (L)
    # pred_v shape: [B, L, 2] -> permute to [B, 2, L] for rfft
    pred_fft = torch.fft.rfft(pred_v.permute(0, 2, 1), dim=-1)
    target_fft = torch.fft.rfft(target_v.permute(0, 2, 1), dim=-1)
    
    # L1 Loss on Amplitude and Phase
    loss_amp = torch.abs(pred_fft.abs() - target_fft.abs()).mean()
    loss_phase = torch.abs(pred_fft.angle() - target_fft.angle()).mean()
    
    return loss_amp + 0.1 * loss_phase

def train_flow(data_path, out_ckpt="dit_flow.pt", device="cuda", steps=10000, batch_size=256, lr=1e-4):
    if "cuda" in device:
        torch.cuda.empty_cache()
    
    # Setup Dataset
    ds = PairDataset(data_path)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=4, drop_last=True)
    
    # Model
    model = TrajectoryDiT(hidden_size=256, depth=6).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    
    print(f"Start training Flow Matching with DiT on {device}...")
    
    it = iter(dl)
    model.train()
    
    for step in range(1, steps + 1):
        try:
            coarse, gt, mask, attn, context = next(it)
        except StopIteration:
            it = iter(dl)
            coarse, gt, mask, attn, context = next(it)
            
        coarse = coarse.to(device)
        gt = gt.to(device)
        mask = mask.to(device)
        context = context.to(device)
        
        B = gt.shape[0]
        
        # 1. Sample t uniform [0, 1]
        t = torch.rand(B, device=device)
        
        # 2. Construct x_t (Rectified Flow / OT-path)
        # x_0 = Coarse Trajectory (Source), x_1 = GT Data (Target)
        # We learn the flow from Coarse -> GT directly.
        
        x_0 = coarse # Source
        x_1 = gt     # Target
        
        # Interpolate
        t_expand = t.reshape(B, 1, 1)
        x_t = (1 - t_expand) * x_0 + t_expand * x_1
        
        # Target Velocity
        target_v = x_1 - x_0
        
        # Masking (Optional: only train on unmasked/unknown regions?)
        # If mask=0 means "known/fixed", we shouldn't diffuse it?
        # Usually for global trajectory generation, we predict everything.
        # But complying with previous logic:
        unknown_mask = mask.unsqueeze(-1) # 1 where we need to predict
        
        # Predict Velocity
        pred_v = model(x_t, t, coarse, context=context)
        
        # Loss 1: MSE (Time Domain)
        loss_mse = ((pred_v - target_v) ** 2 * unknown_mask).mean()
        
        # Loss 2: Spectral Consistency (Frequency Domain)
        # Only apply on unmasked regions if possible, or global if mask is complex.
        # For simplicity, apply global spectral loss but weighted.
        # Ideally, we want the flow to be smooth.
        loss_spectral = compute_spectral_loss(pred_v * unknown_mask, target_v * unknown_mask)
        
        # Total Loss
        loss = loss_mse + 0.1 * loss_spectral
        
        opt.zero_grad()
        loss.backward()
        opt.step()
        
        if step % 100 == 0:
            print(f"Step {step}: Loss = {loss.item():.6f} (MSE={loss_mse.item():.6f}, Spectral={loss_spectral.item():.6f})")
            
        if step % 5000 == 0:
            torch.save(model.state_dict(), f"{out_ckpt}_{step}.pt")

    torch.save(model.state_dict(), out_ckpt)
    print("Training Done.")

@torch.no_grad()
def sample_flow(model, coarse, steps=10, device="cuda", context=None):
    """
    Generate trajectories using Euler solver for Flow Matching ODE.
    Args:
        model: Trained TrajectoryDiT
        coarse: Conditioning trajectory [B, L, 2]
        steps: Number of integration steps (e.g. 10 is often enough for Rectified Flow)
        context: Optional context [B, T, C]
    Returns:
        Traj: Generated trajectory [B, L, 2]
    """
    model.eval()
    B, L, _ = coarse.shape
    
    # Rectified Flow:
    # x_0 = Source (Coarse), x_1 = Target (Data)
    # At t=0, x = x_0 (Coarse).
    # But wait, Rectified Flow usually learns v(x, t) = x_1 - x_0.
    # So dx/dt = v.
    # So x_1 = x_0 + \int_0^1 v dt.
    # Initial state for ODE is x_0 = coarse.
    
    x = coarse.clone()
    
    dt = 1.0 / steps
    
    traj_steps = [x.clone()]
    
    for i in range(steps):
        t_value = i / steps
        t = torch.full((B,), t_value, device=device)
        
        # v = model(x_t, t, coarse, context)
        v = model(x, t, coarse, context=context)
        
        x = x + v * dt
        traj_steps.append(x.clone())
        
    return x, traj_steps

@torch.no_grad()
def estimate_uncertainty(model, coarse, context=None, steps=10, num_samples=8, device="cuda"):
    """
    Estimate uncertainty by adding noise to the initial condition (Coarse) and measuring variance.
    However, standard Rectified Flow is deterministic given Coarse.
    To get uncertainty, we can:
    1. Enable Dropout during inference (MC Dropout) - if model has dropout.
    2. Add noise to Coarse input: coarse_noisy = coarse + epsilon.
    3. If trained with stochastic interpolant (e.g. x_t = (1-t)x_0 + t x_1 + sigma * noise), we can sample noise.
    
    Since we used deterministic Rectified Flow (x_t = (1-t)x_0 + t x_1), the map x_0 -> x_1 is deterministic.
    BUT, Coarse itself might have uncertainty? No, Coarse is given.
    
    Best approach for "Uncertainty" in this specific framework without retraining:
    - Add small Gaussian noise to the conditioning 'coarse' trajectory to simulate "input sensitivity".
    - OR, more theoretically sound: 
      The Flow model is a deterministic transport. If we want uncertainty, we usually need a stochastic SDE sampler or
      we should have trained a conditional distribution p(x_1 | x_0).
      
    For now, let's implement Input Perturbation-based Uncertainty:
    We perturb x_0 slightly and see how much x_1 changes. Large change = Unstable/Uncertain.
    
    Args:
        num_samples: Number of perturbed samples per input.
    """
    B, L, D = coarse.shape
    
    # Repeat inputs: [B * K, L, D]
    coarse_repeated = coarse.repeat_interleave(num_samples, dim=0)
    if context is not None:
        if context.ndim == 3: # [B, T, C]
            context_repeated = context.repeat_interleave(num_samples, dim=0)
        else: # [B, C]
            context_repeated = context.repeat_interleave(num_samples, dim=0)
    else:
        context_repeated = None
        
    # Add perturbation to initial condition (Simulating Aleatoric uncertainty in latent space?)
    # Or just rely on the fact that if we had trained with noise, we could sample noise.
    # Since we didn't, let's assume we want to measure "Sensitivity".
    # perturbation = torch.randn_like(coarse_repeated) * 0.01 
    # x_init = coarse_repeated + perturbation
    
    # Actually, for Flow Matching, if we want to model distribution p(x|c), we usually map Gaussian N(0,I) to Data.
    # But here we map Coarse -> Data. This is Image-to-Image translation style.
    # To get diversity, we should have trained with x_t = (1-t)x_0 + t x_1 + sigma*W_t.
    # Since we strictly used x_t = (1-t)x_0 + t x_1, the model is ODE.
    
    # HACK: We can inject noise at each step (SDE solver) if the vector field supports it.
    # But simpler: use MC Dropout if available. (We don't have dropout in DiTBlock currently).
    
    # Alternative:
    # Just return 0 uncertainty if model is deterministic. 
    # User asked to "Add Uncertainty Quantification".
    # Let's enable Dropout in DiT if possible? No dropout arg.
    
    # Let's use Input Perturbation as a proxy for robustness/uncertainty.
    noise_scale = 0.05
    x_init = coarse_repeated + torch.randn_like(coarse_repeated) * noise_scale
    
    # Run sampling
    final_samples, _ = sample_flow(model, x_init, steps=steps, device=device, context=context_repeated)
    
    # Reshape to [B, K, L, D]
    final_samples = final_samples.view(B, num_samples, L, D)
    
    # Compute Stats
    mean_traj = final_samples.mean(dim=1) # [B, L, D]
    std_traj = final_samples.std(dim=1)   # [B, L, D]
    
    # Uncertainty Score: Mean std over time and dimensions
    uncertainty_score = std_traj.mean(dim=(1, 2)) # [B]
    
    return mean_traj, std_traj, uncertainty_score


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", type=str, default="data")
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--mode", type=str, default="train", choices=["train", "sample"])
    parser.add_argument("--ckpt", type=str, default="dit_flow.pt")
    args = parser.parse_args()
    
    if args.mode == "train":
        train_flow(args.path, steps=args.steps)
    else:
        # Simple sampling demo
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = TrajectoryDiT(hidden_size=256, depth=6).to(device)
        if os.path.exists(args.ckpt):
            model.load_state_dict(torch.load(args.ckpt, map_location=device))
            print(f"Loaded checkpoint {args.ckpt}")
        
        # Dummy data for demo
        coarse = torch.randn(4, 200, 2).to(device) # Random coarse path
        final_traj, steps = sample_flow(model, coarse, steps=10, device=device)
        print("Sampled trajectory shape:", final_traj.shape)

