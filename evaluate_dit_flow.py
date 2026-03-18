import os
import math
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import pandas as pd

# Reuse components
from utils.dataset import TrajectoryDataset, Normalize
from evaluate_gpt import load_pretrained_unitraj, make_completion_masks, denormalise, geodesic_mae_rmse
from diffusion_dit_flow import TrajectoryDiT, sample_flow

def evaluate_pipeline(args):
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Load Stage 1: UniTraj (Base Model)
    print("Loading Stage 1: UniTraj...")
    unitraj = load_pretrained_unitraj(args.unitraj_path, device, mask_ratio=0.0)
    
    # 2. Load Stage 2: DiT-Flow (Refiner)
    print("Loading Stage 2: DiT-Flow Refiner...")
    flow_model = TrajectoryDiT(hidden_size=256, depth=6).to(device)
    if os.path.exists(args.refiner_path):
        state_dict = torch.load(args.refiner_path, map_location=device)
        flow_model.load_state_dict(state_dict)
        print(f"Loaded Flow model from {args.refiner_path}")
    else:
        print(f"Warning: Flow model not found at {args.refiner_path}, using random weights for demo.")
    flow_model.eval()

    # 3. Prepare Data
    normaliser = Normalize()
    # Note: mask_ratio=0.0 because we manually mask later or use provided masks
    dataset = TrajectoryDataset(data_path=args.test_data, max_len=200, transform=normaliser, mask_ratio=0.0)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)

    results = []
    
    print(f"Running Two-Stage Pipeline (Steps={args.flow_steps})...")
    with torch.no_grad():
        for batch in tqdm(loader):
            traj = batch["trajectory"].to(device)        # [B, 2, L]
            att_mask = batch["attention_mask"].to(device)  # [B, L]
            intervals = batch["intervals"].to(device)    # [B, L]
            origin = batch["original"].to(device)        # [B, 2]
            B, _, L = traj.shape

            # Generate masks for evaluation (random masking as per evaluation protocol)
            comp_indices, comp_eval_masks = make_completion_masks(
                att_mask, args.mask_ratio, device, max_len=L
            )

            # ======================================================
            # Stage 1: Coarse Prediction (UniTraj)
            # ======================================================
            # UniTraj outputs [B, 2, L]
            pred_coarse, _, context = unitraj(traj, intervals, mask_indices=comp_indices, return_context=True)
            
            # Prepare for Refiner: [B, L, 2]
            coarse_input = pred_coarse.permute(0, 2, 1).clone()

            # ======================================================
            # Stage 2: Fine Refinement (DiT-Flow)
            # ======================================================
            # We use Coarse-to-Fine Flow Matching.
            # Start from 'coarse_input', flow to 'refined'.
            
            # Only refine unknown regions?
            # Standard Flow usually refines globally.
            # If we want to keep known points fixed, we can mask the update.
            # But let's let the model refine everything first, then enforce known constraints if needed.
            # For trajectory recovery, typically we enforce known points.
            
            refined_traj_flow, _ = sample_flow(
                flow_model, 
                coarse_input, 
                steps=args.flow_steps, 
                device=device,
                context=context
            )
            
            # Enforce known points (Inpainting)
            # Mask: 1 for unknown (to be predicted), 0 for known (keep GT)
            # comp_eval_masks is a list of arrays, need to stack
            unknown_mask_np = np.stack(comp_eval_masks, axis=0) # [B, L]
            unknown_mask = torch.tensor(unknown_mask_np, device=device, dtype=refined_traj_flow.dtype).unsqueeze(-1) # [B, L, 1]
            
            # refined = refined * mask + gt * (1 - mask)
            # Note: 'traj' is [B, 2, L], need [B, L, 2]
            gt_permuted = traj.permute(0, 2, 1)
            
            # Final output blends refined (where unknown) and GT (where known)
            # Actually, Stage 1 input 'traj' already has masked values set to 0 or noise?
            # No, 'traj' in dataloader is Ground Truth. 'comp_indices' tells us what to hide.
            # So we use GT for known parts.
            final_pred = refined_traj_flow * unknown_mask + gt_permuted * (1.0 - unknown_mask)
            
            final_pred = final_pred.permute(0, 2, 1) # Back to [B, 2, L]

            # ======================================================
            # Evaluation
            # ======================================================
            _, gt_dn = denormalise(traj, traj, origin, normaliser)
            pred_coarse_dn, _ = denormalise(pred_coarse, traj, origin, normaliser)
            pred_refined_dn, _ = denormalise(final_pred, traj, origin, normaliser)

            for b in range(B):
                mae_base, _ = geodesic_mae_rmse(gt_dn[b], pred_coarse_dn[b], comp_eval_masks[b])
                mae_ref, _ = geodesic_mae_rmse(gt_dn[b], pred_refined_dn[b], comp_eval_masks[b])
                
                if not math.isnan(mae_base) and not math.isnan(mae_ref):
                    results.append({
                        'base_mae': mae_base,
                        'refined_mae': mae_ref,
                        'improved': mae_ref < mae_base
                    })

    # --- Summary ---
    if not results:
        print("No valid results computed.")
        return

    df = pd.DataFrame(results)
    avg_base = df['base_mae'].mean()
    avg_ref = df['refined_mae'].mean()
    win_rate = df['improved'].mean() * 100

    print("\n" + "="*60)
    print("TWO-STAGE PIPELINE RESULTS")
    print(f"Flow Steps:                 {args.flow_steps}")
    print(f"Average MAE (Stage 1):      {avg_base:.2f} meters")
    print(f"Average MAE (Stage 2 Flow): {avg_ref:.2f} meters")
    print(f"Improvement Rate:           {win_rate:.1f}%")
    print("="*60)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--unitraj_path", type=str, required=True, help="Path to Stage 1 UniTraj model (.pt)")
    parser.add_argument("--refiner_path", type=str, required=True, help="Path to Stage 2 DiT-Flow model (.pt)")
    parser.add_argument("--test_data", type=str, default="data/worldtrace_testfull.pkl")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--mask_ratio", type=float, default=0.5)
    parser.add_argument("--flow_steps", type=int, default=10) # Fast sampling!
    parser.add_argument("--gpu", type=int, default=0)
    
    args = parser.parse_args()
    
    evaluate_pipeline(args)
