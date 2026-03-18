#!/usr/bin/env python
"""
联合训练脚本 (Joint Training Script)
同时优化 Unitraj (Encoder-Decoder) 和 Flow Matching (Rectified Flow) 模型。
Unitraj 提供粗糙轨迹 (Source) 和上下文特征 (Context)，Flow Matching 负责精细化 (Refinement)。
"""

import os
import argparse
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader
from utils.unitraj import UniTraj
from diffusion_dit_flow import TrajectoryDiT, compute_spectral_loss, estimate_uncertainty
from utils.dataset import TrajectoryDataset, Normalize

def get_mask_indices_list(mask_tensor, patch_size=2):
    """
    Convert boolean mask tensor [B, L] to list of index arrays for Unitraj.
    """
    mask_indices_list = []
    mask_np = mask_tensor.cpu().numpy().astype(bool)
    B, L = mask_np.shape
    if L % patch_size == 0:
        token_mask = mask_np.reshape(B, L // patch_size, patch_size).any(axis=-1)
    else:
        token_len = int(np.ceil(L / patch_size))
        pad_len = token_len * patch_size - L
        padded = np.pad(mask_np, ((0, 0), (0, pad_len)), constant_values=False)
        token_mask = padded.reshape(B, token_len, patch_size).any(axis=-1)
    for i in range(B):
        indices = np.where(token_mask[i])[0]
        mask_indices_list.append(indices.astype(np.int64))
    return mask_indices_list

def main():
    parser = argparse.ArgumentParser(description="Joint Training of Unitraj and Flow Matching")
    # Data params
    parser.add_argument("--data_path", type=str, required=True, help="Path to raw dataset (.pkl)")
    parser.add_argument("--unitraj_ckpt", type=str, default="", help="Path to pre-trained Unitraj checkpoint (optional)")
    parser.add_argument("--output_dir", type=str, default="checkpoints/joint_train", help="Output directory")
    
    # Model params
    parser.add_argument("--hidden_size", type=int, default=256, help="Flow model hidden size")
    parser.add_argument("--depth", type=int, default=6, help="Flow model depth")
    
    # Training params
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    parser.add_argument("--lr_unitraj", type=float, default=1e-5, help="Learning rate for Unitraj (Backbone)")
    parser.add_argument("--lr_flow", type=float, default=2e-4, help="Learning rate for Flow Matching (Head)")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="Weight decay")
    parser.add_argument("--aux_loss_weight", type=float, default=0.5, help="Weight for Unitraj reconstruction loss")
    parser.add_argument("--gpu", type=str, default="0", help="GPU ID")
    parser.add_argument("--num_workers", type=int, default=8, help="DataLoader workers")
    
    args = parser.parse_args()
    
    # Setup Device
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # -----------------------------------------------------------------------------
    # 1. Load Data
    # -----------------------------------------------------------------------------
    print(f"Loading dataset from {args.data_path}...")
    normaliser = Normalize()
    dataset = TrajectoryDataset(
        data_path=args.data_path,
        max_len=200,
        transform=normaliser,
        mask_ratio=0.5  # Masking is handled by dataset
    )
    
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True
    )
    print(f"Dataset loaded. {len(dataset)} samples.")
    
    # -----------------------------------------------------------------------------
    # 2. Initialize Models
    # -----------------------------------------------------------------------------
    # Unitraj
    print("Initializing Unitraj...")
    unitraj_model = UniTraj(
        trajectory_length=200,
        patch_size=2,
        embedding_dim=128,
        encoder_layers=8,
        encoder_heads=4,
        decoder_layers=8,
        decoder_heads=4,
        mask_ratio=0.5
    ).to(device)
    
    if args.unitraj_ckpt and os.path.exists(args.unitraj_ckpt):
        print(f"Loading Unitraj weights from {args.unitraj_ckpt}...")
        checkpoint = torch.load(args.unitraj_ckpt, map_location=device, weights_only=True)
        # Handle state dict keys if needed
        state_dict = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint
        # Remove 'module.' prefix if present
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith('module.'):
                new_state_dict[k[7:]] = v
            else:
                new_state_dict[k] = v
        unitraj_model.load_state_dict(new_state_dict, strict=False)
    else:
        print("Warning: No Unitraj checkpoint provided. Training from scratch (not recommended for Joint Training).")

    # Flow Matching (DiT)
    print(f"Initializing Flow Matching (DiT) [Hidden={args.hidden_size}, Depth={args.depth}]...")
    flow_model = TrajectoryDiT(
        input_dim=2,
        hidden_size=args.hidden_size,
        depth=args.depth,
        num_heads=8,
        context_dim=128 # Matches Unitraj embedding dim
    ).to(device)
    
    # -----------------------------------------------------------------------------
    # 3. Optimization Setup (Differential Learning Rates)
    # -----------------------------------------------------------------------------
    param_groups = [
        {'params': unitraj_model.parameters(), 'lr': args.lr_unitraj},
        {'params': flow_model.parameters(), 'lr': args.lr_flow}
    ]
    
    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    # -----------------------------------------------------------------------------
    # 4. Training Loop
    # -----------------------------------------------------------------------------
    print("Starting Joint Training...")
    
    for epoch in range(1, args.epochs + 1):
        unitraj_model.train()
        flow_model.train()
        
        total_loss = 0
        total_flow_loss = 0
        total_aux_loss = 0
        
        pbar = tqdm(loader, desc=f"Epoch {epoch}/{args.epochs}")
        
        for batch in pbar:
            # Prepare Inputs
            # Trajectory: [B, 2, L] for Unitraj
            traj = batch["trajectory"].to(device) 
            intervals = batch["intervals"].to(device)
            att_mask = batch["attention_mask"].to(device)
            mask_tensor = batch["mask"].to(device) # [B, L] Boolean mask (1=masked)
            
            B, _, L = traj.shape
            
            # Unitraj Forward
            # Convert mask tensor to list of indices for Unitraj
            mask_indices = get_mask_indices_list(mask_tensor)
            
            # Run Unitraj to get Coarse Prediction and Context
            # Note: Unitraj returns coarse_pred as [B, 2, L]
            coarse_pred, _, context = unitraj_model(
                traj, 
                intervals, 
                mask_indices=mask_indices, 
                return_context=True
            )
            
            # --- Auxiliary Loss (Unitraj Reconstruction) ---
            # Only compute loss on MASKED regions to encourage reconstruction
            # Transpose mask for broadcasting: [B, 1, L]
            mask_broadcast = mask_tensor.unsqueeze(1) 
            
            # Unitraj output is [B, 2, L], GT is [B, 2, L]
            loss_aux = ((coarse_pred - traj) ** 2 * mask_broadcast).sum() / (mask_broadcast.sum() + 1e-6)
            
            # --- Flow Matching (Rectified Flow) ---
            # Source: Coarse Prediction (Unitraj Output)
            # Target: Ground Truth
            # Flow model expects [B, L, 2]
            
            x_0 = coarse_pred.transpose(1, 2) # [B, L, 2]
            x_1 = traj.transpose(1, 2)        # [B, L, 2]
            
            # Sample time t
            t = torch.rand(B, device=device)
            
            # Interpolate (Rectified Flow)
            t_expand = t.view(B, 1, 1)
            x_t = (1 - t_expand) * x_0 + t_expand * x_1
            
            # Target Velocity
            target_v = x_1 - x_0
            
            # Mask for Flow Loss
            # We only care about refining the MASKED regions
            # Although Flow Matching can refine everything, refining known past is trivial (0 velocity)
            # Let's trust the mask.
            flow_mask = mask_tensor.unsqueeze(-1) # [B, L, 1]
            
            # Forward Flow Model
            # Condition on x_0 (Coarse) and Context (from Unitraj)
            # Note: Context [B, T, C], Coarse [B, L, 2], x_t [B, L, 2]
            # Ensure context shape matches DiT expectations. 
            # Unitraj context is [B, T, C] where T = num_tokens (L // patch_size).
            # DiT expects context [B, T_ctx, C] or [B, C].
            # Our DiT implementation handles sequence context by pooling if ndim=3.
            # So passing [B, T, C] is fine.
            pred_v = flow_model(x_t, t, coarse=x_0, context=context)
            
            # 2025-03-16: Fix Potential Shape Mismatch in Loss
            # pred_v: [B, L, 2], target_v: [B, L, 2], flow_mask: [B, L, 1]
            # Ensure all shapes align
            
            # Flow Loss (MSE + Spectral)
            loss_flow_mse = ((pred_v - target_v) ** 2 * flow_mask).mean()
            # Spectral loss can be expensive, maybe optional? kept it for now.
            loss_spectral = compute_spectral_loss(pred_v * flow_mask, target_v * flow_mask)
            
            loss_flow = loss_flow_mse + 0.1 * loss_spectral
            
            # --- Total Loss ---
            loss = loss_flow + args.aux_loss_weight * loss_aux
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            
            # Gradient Clipping (Important for Joint Training)
            torch.nn.utils.clip_grad_norm_(unitraj_model.parameters(), 1.0)
            torch.nn.utils.clip_grad_norm_(flow_model.parameters(), 1.0)
            
            optimizer.step()
            
            # Logging
            total_loss += loss.item()
            total_flow_loss += loss_flow.item()
            total_aux_loss += loss_aux.item()
            
            pbar.set_postfix({
                "Loss": f"{loss.item():.4f}", 
                "Flow": f"{loss_flow.item():.4f}", 
                "Aux": f"{loss_aux.item():.4f}"
            })
            
        # End of Epoch
        avg_loss = total_loss / len(loader)
        avg_flow = total_flow_loss / len(loader)
        avg_aux = total_aux_loss / len(loader)
        
        print(f"Epoch {epoch} Summary: Loss={avg_loss:.4f} (Flow={avg_flow:.4f}, Aux={avg_aux:.4f})")
        
        # --- Evaluation: Uncertainty Quantification ---
        # Run on a small batch to estimate uncertainty
        # Run evaluation at the end of every 5th epoch, AND the very last epoch.
        # Ensure we don't run it if epochs < 5 unless it is the last epoch.
        if (epoch % 5 == 0) or (epoch == args.epochs):
            print("Running Uncertainty Quantification on last batch...")
            unitraj_model.eval()
            flow_model.eval()
            with torch.no_grad():
                # Use the last batch from training loop
                # coarse_pred [B, 2, L], context [B, T, C]
                # flow model expects [B, L, 2]
                
                # Sample uncertainty (perturbing coarse input)
                coarse_input = coarse_pred.transpose(1, 2) # [B, L, 2]
                
                # Only use first 8 samples to save time
                small_batch_coarse = coarse_input[:8]
                small_batch_context = context[:8]
                
                mean_traj, std_traj, uncertainty_scores = estimate_uncertainty(
                    flow_model, 
                    small_batch_coarse, 
                    context=small_batch_context, 
                    steps=10, 
                    num_samples=10, 
                    device=device
                )
                
                avg_uncertainty = uncertainty_scores.mean().item()
                print(f"  >> Average Prediction Uncertainty (Std Dev): {avg_uncertainty:.6f}")
                print(f"  >> Max Uncertainty: {uncertainty_scores.max().item():.6f}")
                
            unitraj_model.train()
            flow_model.train()
            
        scheduler.step()
        print(f"Epoch {epoch} LR: {[pg['lr'] for pg in optimizer.param_groups]}")
        
        # Save Checkpoint
        if epoch % 5 == 0 or epoch == args.epochs:
            ckpt_path = os.path.join(args.output_dir, f"joint_model_epoch{epoch}.pt")
            torch.save({
                'epoch': epoch,
                'unitraj_state_dict': unitraj_model.state_dict(),
                'flow_state_dict': flow_model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
            }, ckpt_path)
            print(f"Saved checkpoint to {ckpt_path}")

if __name__ == "__main__":
    main()
