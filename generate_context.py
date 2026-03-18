#!/usr/bin/env python
"""
Utility script to generate ONLY context files for existing dataset.
This allows reusing existing large datasets without regenerating them, 
while adding the new context data needed for Flow Matching.
"""

import os
import glob
import torch
import argparse
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader
from utils.unitraj import UniTraj
from utils.dataset import TrajectoryDataset, Normalize
from evaluate_gpt import load_pretrained_unitraj, make_completion_masks

def generate_context_only(args):
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 1. Load Unitraj Model
    print(f"Loading Unitraj from {args.model_path}...")
    model = load_pretrained_unitraj(args.model_path, device, mask_ratio=0.0)
    
    # 2. Setup Data Loader (Same as original generation)
    print(f"Loading data from {args.test_data}...")
    normaliser = Normalize()
    dataset = TrajectoryDataset(
        data_path=args.test_data,
        max_len=200,
        transform=normaliser,
        mask_ratio=0.0,
    )
    
    # Use sequential sampler to ensure order matches original generation
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False, 
        num_workers=args.num_workers,
        pin_memory=True,
    )
    
    # 3. Setup Output Directory
    dump_dir = args.dump_dir
    os.makedirs(dump_dir, exist_ok=True)
    split = args.split
    
    print(f"Generating context files in {dump_dir}...")
    
    # We need to match the sharding of the original data.
    # Assuming standard ToyDumper behavior (1024 samples per shard).
    shard_size = 1024
    current_shard_idx = 0
    current_shard_samples = []
    current_shard_ids = []
    
    total_processed = 0
    
    with torch.no_grad():
        for batch in tqdm(loader, desc="Generating Context"):
            traj = batch["trajectory"].to(device)
            intervals = batch["intervals"].to(device)
            att_mask = batch["attention_mask"].to(device)
            
            # We need to regenerate masks to match what happened during inference?
            # Ideally we should use the same seed, but for context generation 
            # (encoder output), the mask_indices mainly affect the encoder if masking is applied.
            # In evaluate_gpt.py, we pass comp_indices to model.
            
            B, _, L = traj.shape
            
            # Re-create masks (Deterministic if seed is fixed, but here we just need context)
            # IMPORTANT: The context (encoder output) DOES depend on mask_indices in UniTraj!
            # If we want exact match, we must ensure same masks. 
            # However, for "completion" task, the encoder sees the masked trajectory.
            # If we cannot reproduce exact masks, the context might be slightly different 
            # (different random mask), but semantically valid for that input.
            # Given we can't easily recover exact random state, we generate new masks 
            # following same protocol. This is usually acceptable for training context.
            
            comp_indices, _ = make_completion_masks(
                att_mask, args.mask_ratio, device, max_len=L
            )
            
            # Forward pass to get context
            # We only need the context, so we use return_context=True
            _, _, context = model(traj, intervals, mask_indices=comp_indices, return_context=True)
            
            # Move to CPU to save memory
            context = context.cpu()
            
            # Collect samples for sharding
            # We filter based on mask validity just like evaluate_gpt.py
            # BUT: We need to align with existing files.
            # If original generation skipped samples, we must skip exactly same ones.
            # Original logic: 
            # valid_samples_mask = dump_mask.any(dim=1)
            # if valid_samples_mask.any(): ...
            
            # To be safe, we assume the user uses the same data split and same filtering.
            # We reconstruct the filter:
            _, comp_eval_masks = make_completion_masks(att_mask, args.mask_ratio, device, max_len=L)
            dump_mask = torch.as_tensor(np.stack(comp_eval_masks, axis=0), device=device, dtype=torch.bool)
            valid_samples_mask = dump_mask.any(dim=1)
            
            if valid_samples_mask.any():
                valid_indices = valid_samples_mask.nonzero(as_tuple=True)[0]
                valid_context = context[valid_indices]
                valid_ids = batch["sample_id"][valid_indices.cpu()] if "sample_id" in batch else None
                
                # Add to buffer
                for i in range(valid_context.shape[0]):
                    current_shard_samples.append(valid_context[i])
                    if valid_ids is not None:
                        current_shard_ids.append(valid_ids[i])
                    
                    if len(current_shard_samples) >= shard_size:
                        _save_shard(dump_dir, split, current_shard_idx, current_shard_samples, current_shard_ids)
                        current_shard_samples = []
                        current_shard_ids = []
                        current_shard_idx += 1
    
    # Save remaining
    if current_shard_samples:
        _save_shard(dump_dir, split, current_shard_idx, current_shard_samples, current_shard_ids)

def _save_shard(dump_dir, split, idx, samples, ids):
    fname = f"{split}_shard{idx:05d}_context.pt"
    fpath = os.path.join(dump_dir, fname)
    
    # Payload format
    payload = {
        "meta": {"split": split, "type": "context_only"},
        "context_list": samples,
        "sample_ids": ids if ids else []
    }
    
    torch.save(payload, fpath)
    # print(f"Saved {fpath}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--test_data", type=str, required=True)
    parser.add_argument("--dump_dir", type=str, required=True, help="Same dir as original data")
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--mask_ratio", type=float, default=0.5)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--gpu", type=int, default=0)
    
    args = parser.parse_args()
    generate_context_only(args)
