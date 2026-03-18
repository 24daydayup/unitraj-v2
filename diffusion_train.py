# diffusion_train.py (toy, single-file)
import os
import math
import random
import glob
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

class PairDataset(Dataset):
    def __init__(self, path):
        self.shard_paths = []
        if os.path.isdir(path):
            # Only load standard shards, not context shards
            # Context shards end with _context.pt
            all_pts = sorted(glob.glob(os.path.join(path, "*.pt")))
            self.shard_paths = [p for p in all_pts if not p.endswith("_context.pt")]
            
            if not self.shard_paths:
                raise ValueError(f"No .pt shards found in directory: {path}")
        else:
            self.shard_paths = [path]
        
        # 预先读取所有 shard 的大小，建立索引，而不是把数据全读进内存
        self.shard_lens = []
        self.total_len = 0
        print(f"Scanning {len(self.shard_paths)} shards...")
        
        # 为了加快启动，只读取 meta 信息或者假设每个 shard 大小固定
        # 这里为了稳妥，简单遍历一遍文件头（如果文件巨大可能需要优化，但 toy_io 默认 1024 一 shard，很快）
        for p in self.shard_paths:
            # 这里的加载还是会比较慢，更好的方式是在文件名里标记大小，或者单独存一个 index 文件
            # 既然是 toy_io，我们假设它不会特别巨大，但为了解决 OOM，我们不保留 data
            try:
                # 尝试只读取 header (torch.load 很难只读 header，但在 shard 较多时必须避免全读)
                # 临时策略：加载整个文件获取长度，然后释放
                # 优化：toy_io.py 写入时是 list of dict。
                # 实际上，如果 shard 很多，这里应该用 IterableDataset。
                # 鉴于用户可能是几十个 shard，我们先做个简单优化：
                # 仍然全读一遍获取长度，但不存 self.coarse/gt
                data = torch.load(p, map_location="cpu", weights_only=True)
                if isinstance(data, dict) and "samples" in data:
                    l = len(data["samples"])
                elif isinstance(data, dict) and "data" in data:
                     # 兼容旧格式
                     l = data["data"]["gt"].shape[0]
                else:
                    l = 0
                self.shard_lens.append(l)
                self.total_len += l
            except Exception as e:
                print(f"Error scanning {p}: {e}")
                self.shard_lens.append(0)

        print(f"Total samples: {self.total_len}")
        
        # 缓存最近使用的一个 shard，避免频繁 IO
        self.cache_idx = -1
        self.cache_data = None

    def _load_shard(self, shard_idx):
        if self.cache_idx == shard_idx:
            return self.cache_data
        
        p = self.shard_paths[shard_idx]
        obj = torch.load(p, map_location="cpu", weights_only=True)
        
        # Try to load corresponding context file
        # Naming convention: {split}_shard{idx}.pt -> {split}_shard{idx}_context.pt
        context_obj = None
        base_name = os.path.splitext(p)[0]
        context_path = f"{base_name}_context.pt"
        if os.path.exists(context_path):
            try:
                context_obj = torch.load(context_path, map_location="cpu", weights_only=True)
            except Exception as e:
                print(f"Warning: Failed to load context file {context_path}: {e}")
        
        coarse_list, gt_list, mask_list, attn_list, context_list = [], [], [], [], []
        
        def _as_T2(x: torch.Tensor) -> torch.Tensor:
            if x.ndim != 2: raise ValueError(f"Shape? {tuple(x.shape)}")
            if x.shape[-1] == 2: return x
            if x.shape[0] == 2: return x.transpose(0, 1)
            raise ValueError(f"Shape? {tuple(x.shape)}")

        def _as_mask(arr, length, fill_value=0.0):
            if arr is None:
                return torch.full((length,), fill_value, dtype=torch.float32)
            if torch.is_tensor(arr):
                tensor = arr.float()
            elif isinstance(arr, np.ndarray):
                tensor = torch.from_numpy(arr).float()
            elif isinstance(arr, (list, tuple)):
                tensor = torch.tensor(arr, dtype=torch.float32)
            else:
                raise ValueError("Unsupported mask format")
            if tensor.ndim == 2 and tensor.shape[-1] == 1:
                tensor = tensor.squeeze(-1)
            return tensor.float()

        if isinstance(obj, dict) and "samples" in obj:
            for i, s in enumerate(obj["samples"]):
                coarse_entry = _as_T2(s["pred"]).unsqueeze(0)
                gt_entry = _as_T2(s["gt"]).unsqueeze(0)
                seq_len = coarse_entry.shape[1]
                mask_entry = _as_mask(s.get("mask"), seq_len, fill_value=0.0).unsqueeze(0)
                attn_entry = _as_mask(s.get("attention_mask"), seq_len, fill_value=1.0).unsqueeze(0)
                
                # Load context if available, else zero placeholder
                # Check separate context file first
                context_entry = None
                if context_obj is not None and "context_list" in context_obj:
                    # Assume one-to-one mapping by index
                    if i < len(context_obj["context_list"]):
                        c = context_obj["context_list"][i]
                        if c is not None:
                            context_entry = c.unsqueeze(0).float()
                
                # Fallback to inline extra if not found in separate file
                if context_entry is None and "extra" in s and "context" in s["extra"]:
                     context_entry = s["extra"]["context"].unsqueeze(0).float()
                
                # If still None, use placeholder
                if context_entry is None:
                     # Placeholder: 128 dim is standard for Unitraj
                     context_entry = torch.zeros(1, 201, 128) 

                if attn_entry.shape[1] != seq_len:
                    attn_entry = torch.ones((1, seq_len), dtype=torch.float32)

                # 🔧 修复问题1：跳过无效mask的样本（全0mask或None导致的mask）
                if mask_entry.sum() == 0:
                    # print(f"⚠️ Warning: Skipping sample with empty mask (all zeros)")
                    continue  # 跳过这个样本

                # 确保mask和attention的乘积不为全0
                valid_region = mask_entry * attn_entry
                if valid_region.sum() == 0:
                    # print(f"⚠️ Warning: Skipping sample where mask*attention is all zeros")
                    continue

                coarse_list.append(coarse_entry)
                gt_list.append(gt_entry)
                mask_list.append(mask_entry)
                attn_list.append(attn_entry)
                context_list.append(context_entry)

            if not coarse_list:
                # Handle empty shard case by returning empty tensors or raising error
                # For simplicity, if a shard is fully filtered out, we might have issues.
                # But let's assume at least some data exists.
                # If truly empty, we should probably handle it upstream.
                # Here we just return empty tensors which might cause error in concat.
                # Let's handle it by returning None or similar? 
                # Better: return dummy data of size 0.
                coarse = torch.zeros(0, 200, 2)
                gt = torch.zeros(0, 200, 2)
                mask = torch.zeros(0, 200)
                attention = torch.zeros(0, 200)
                context = torch.zeros(0, 201, 128)
            else:
                 coarse = torch.cat(coarse_list, dim=0).float()
                 gt = torch.cat(gt_list, dim=0).float()
                 mask = torch.cat(mask_list, dim=0).float()
                 attention = torch.cat(attn_list, dim=0).float()
                 context = torch.cat(context_list, dim=0).float()
                 
        elif isinstance(obj, dict) and "data" in obj:
            coarse = obj["data"]["coarse"].float()
            gt = obj["data"]["gt"].float()
            mask = torch.zeros(coarse.shape[0], coarse.shape[1], dtype=torch.float32)
            attention = torch.ones_like(mask)
            context = torch.zeros(coarse.shape[0], 201, 128)
        else:
            raise ValueError("Unknown format")
            
        self.cache_idx = shard_idx
        self.cache_data = (coarse, gt, mask, attention, context)
        return coarse, gt, mask, attention, context

    def __len__(self): 
        return self.total_len
        
    def __getitem__(self, i):
        # 找到 i 对应的 shard
        # 简单的线性查找，因为 shard 数通常不多
        cum = 0
        for s_idx, l in enumerate(self.shard_lens):
            if i < cum + l:
                rel_i = i - cum
                c_shard, g_shard, m_shard, a_shard, ctx_shard = self._load_shard(s_idx)
                return c_shard[rel_i], g_shard[rel_i], m_shard[rel_i], a_shard[rel_i], ctx_shard[rel_i]
            cum += l
        raise IndexError(f"Index {i} out of range")

def make_beta_schedule(T, beta_start=1e-4, beta_end=0.02, device="cpu"):
    betas = torch.linspace(beta_start, beta_end, T, device=device)
    alphas = 1.0 - betas
    abar = torch.cumprod(alphas, dim=0)
    return betas, alphas, abar

class TrajectoryUNet(nn.Module):
    """
    Simple 1D UNet for Trajectory Diffusion.
    Downsampling: Conv1d stride=2
    Upsampling: nn.Upsample + Conv1d
    Time Embedding: Sinusoidal -> MLP -> Added to feature maps
    """
    def __init__(self, in_channels=6, out_channels=2, hidden_dims=[64, 128, 256], T_steps=100):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        # Time Embedding
        time_dim = hidden_dims[0] * 4
        self.time_mlp = nn.Sequential(
            nn.Linear(hidden_dims[0], time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        
        # Initial projection
        self.input_proj = nn.Conv1d(in_channels, hidden_dims[0], kernel_size=3, padding=1)

        # Encoder
        self.downs = nn.ModuleList()
        in_dim = hidden_dims[0]
        for h_dim in hidden_dims:
            self.downs.append(nn.ModuleList([
                ResnetBlock1D(in_dim, h_dim, time_dim),
                ResnetBlock1D(h_dim, h_dim, time_dim),
                nn.Conv1d(h_dim, h_dim, kernel_size=3, stride=2, padding=1) # Downsample
            ]))
            in_dim = h_dim

        # Middle
        mid_dim = hidden_dims[-1]
        self.mid_block1 = ResnetBlock1D(mid_dim, mid_dim, time_dim)
        self.mid_attn = Attention1D(mid_dim)
        self.mid_block2 = ResnetBlock1D(mid_dim, mid_dim, time_dim)

        # Decoder
        self.ups = nn.ModuleList()
        for h_dim in reversed(hidden_dims):
            self.ups.append(nn.ModuleList([
                nn.Sequential(
                    nn.Upsample(scale_factor=2, mode='nearest'),
                    nn.Conv1d(in_dim, h_dim, kernel_size=3, padding=1)
                ),
                ResnetBlock1D(h_dim + h_dim, h_dim, time_dim), # Skip connection (h_dim from up + h_dim from skip)
                ResnetBlock1D(h_dim, h_dim, time_dim),
            ]))
            in_dim = h_dim

        # Final projection
        self.final_conv = nn.Sequential(
            nn.GroupNorm(8, hidden_dims[0]),
            nn.SiLU(),
            nn.Conv1d(hidden_dims[0], out_channels, kernel_size=1)
        )

    def get_sinusoidal_encoding(self, t, dim):
        device = t.device
        half_dim = dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = t[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings

    def forward(self, x_t, coarse, t, mask=None, attention=None):
        """
        x_t: [B, T, 2]
        coarse: [B, T, 2]
        t: [B]
        """
        B, L, _ = x_t.shape
        if mask is None:
            mask = torch.zeros(B, L, 1, device=x_t.device, dtype=x_t.dtype)
        else:
            mask = mask.unsqueeze(-1).to(x_t.dtype)

        if attention is None:
            attention = torch.ones(B, L, 1, device=x_t.device, dtype=x_t.dtype)
        else:
            attention = attention.unsqueeze(-1).to(x_t.dtype)

        # Permute to [B, C, L]
        x = torch.cat([x_t, coarse, mask, attention], dim=-1).permute(0, 2, 1)
        
        # Time embedding
        t_emb = self.get_sinusoidal_encoding(t, self.input_proj.out_channels)
        t_emb = self.time_mlp(t_emb)

        h = self.input_proj(x)
        skips = []

        # Encoder
        for block1, block2, downsample in self.downs:
            h = block1(h, t_emb)
            h = block2(h, t_emb)
            skips.append(h)
            h = downsample(h)

        # Middle
        h = self.mid_block1(h, t_emb)
        h = self.mid_attn(h)
        h = self.mid_block2(h, t_emb)

        # Decoder
        for upsample, block1, block2 in self.ups:
            h = upsample(h)
            skip = skips.pop()
            
            # Handle shape mismatch due to odd lengths (padding)
            if h.shape[-1] != skip.shape[-1]:
                h = nn.functional.interpolate(h, size=skip.shape[-1], mode='nearest')
            
            h = torch.cat([h, skip], dim=1)
            h = block1(h, t_emb)
            h = block2(h, t_emb)

        out = self.final_conv(h)
        return out.permute(0, 2, 1) # [B, L, 2]

class ResnetBlock1D(nn.Module):
    def __init__(self, in_c, out_c, time_dim, dropout=0.1):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_c)
        self.conv1 = nn.Conv1d(in_c, out_c, kernel_size=3, padding=1)
        
        self.time_proj = nn.Linear(time_dim, out_c)
        
        self.norm2 = nn.GroupNorm(8, out_c)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_c, out_c, kernel_size=3, padding=1)

        self.shortcut = nn.Identity()
        if in_c != out_c:
            self.shortcut = nn.Conv1d(in_c, out_c, kernel_size=1)

    def forward(self, x, t_emb):
        h = self.conv1(nn.functional.silu(self.norm1(x)))
        
        # Add time embedding
        h += self.time_proj(nn.functional.silu(t_emb))[:, :, None]
        
        h = self.conv2(self.dropout(nn.functional.silu(self.norm2(h))))
        return h + self.shortcut(x)

class Attention1D(nn.Module):
    def __init__(self, dim, heads=4):
        super().__init__()
        self.norm = nn.GroupNorm(8, dim)
        self.qkv = nn.Conv1d(dim, dim * 3, 1)
        self.proj = nn.Conv1d(dim, dim, 1)
        self.heads = heads
        self.scale = (dim // heads) ** -0.5

    def forward(self, x):
        B, C, L = x.shape
        h = self.heads
        qkv = self.qkv(self.norm(x)).view(B, h, -1, L) # [B, h, 3*d_head, L]
        q, k, v = torch.chunk(qkv, 3, dim=2) # [B, h, d_head, L]
        
        attn = torch.einsum('bhdi,bhdj->bhij', q, k) * self.scale
        attn = attn.softmax(dim=-1)
        
        out = torch.einsum('bhij,bhdj->bhdi', attn, v)
        out = out.reshape(B, C, L)
        return x + self.proj(out)


def train(data_path, out_ckpt="diff_refiner.pt", device="cuda", steps=20000, batch_size=256, T_steps=100, lr=1e-4):
    # 针对 OOM 的优化建议：如果显存碎片严重，开启此选项
    if "cuda" in device:
        torch.cuda.empty_cache()
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    
    # 解析多 GPU
    if "," in device:
        # 兼容 "0,1,2" 或 "cuda:0,1,2" 格式
        dev_str = device.replace("cuda:", "")
        device_ids = [int(d.strip()) for d in dev_str.split(",") if d.strip().isdigit()]
        
        main_device = f"cuda:{device_ids[0]}"
        print(f"Using multi-GPU training on devices: {device_ids}, main device: {main_device}")
    else:
        device_ids = None
        main_device = device
        print(f"Using single device: {main_device}")
        
    ds = PairDataset(data_path)
    # 4卡训练建议增加 num_workers 和 batch_size
    actual_num_workers = 16 if device_ids and len(device_ids) >= 4 else 4
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=actual_num_workers, drop_last=True)

    model = TrajectoryUNet(T_steps=T_steps).to(main_device)
    if device_ids:
        model = nn.DataParallel(model, device_ids=device_ids)

    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    betas, alphas, abar = make_beta_schedule(T_steps, device=main_device)
    sqrt_abar = torch.sqrt(abar)
    sqrt_1m_abar = torch.sqrt(1 - abar)

    it = iter(dl)
    try:
        for step in range(1, steps + 1):
            try:
                coarse, gt, mask, attn, _ = next(it)
            except StopIteration:
                it = iter(dl)
                coarse, gt, mask, attn, _ = next(it)

            coarse = coarse.to(main_device)
            gt = gt.to(main_device)
            mask = mask.to(main_device)
            attn = attn.to(main_device)
            B = gt.shape[0]

            t = torch.randint(0, T_steps, (B,), device=main_device)
            residual = gt - coarse  # 残差（GT - Coarse）

            # 🔧 修复 train-inference 分布不匹配（CRITICAL FIX）
            # 训练时必须强制 unmasked 点的残差为 0，与推理时一致
            # 推理时：x = x * unknown_mask，所以 unmasked 点的残差始终为 0
            unknown_mask = (mask * attn).unsqueeze(-1)  # [B, L, 1]
            residual = residual * unknown_mask  # 强制 unmasked 点残差为 0

            # 🔧 验证数据范围：确保 residual 在合理范围内
            # 归一化坐标的 residual std 应该在 0.01 ~ 0.1 之间（只在 masked 区域）
            if step % 500 == 0:
                residual_std = residual.std().item()
                coarse_std = coarse.std().item()
                gt_std = gt.std().item()
                masked_ratio = unknown_mask.sum().item() / unknown_mask.numel()
                print(f"[DEBUG] step={step} | residual_std={residual_std:.6f} | coarse_std={coarse_std:.6f} | gt_std={gt_std:.6f} | masked_ratio={masked_ratio:.3f}")

            # 标准 DDPM 前向扩散过程
            eps = torch.randn_like(residual)  # 标准高斯噪声 N(0, I)，只在 masked 区域
            a = sqrt_abar[t].view(B, 1, 1)    # √ᾱ_t 
            b = sqrt_1m_abar[t].view(B, 1, 1) # √(1-ᾱ_t) 
            
            # 🔧 Expert Fix: 必须对 x_t 再次应用 mask。 
            # 否则 residual 虽然为0，但 eps 不为0，导致 unmasked 区域包含纯噪声，与推理时的全0不符。 
            x_t = (a * residual + b * eps) * unknown_mask 
 
            # 模型预测噪声（输入的 x_t 已经只在 masked 区域有信号） 
            eps_hat = model(x_t, coarse, t, mask=mask, attention=attn)

            # 计算损失（只在 masked 区域计算）
            loss_mask = unknown_mask  # [B, L, 1]
            loss = ((eps_hat - eps).pow(2) * loss_mask).sum() / loss_mask.sum().clamp_min(1e-6)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            if step % 200 == 0:
                print(f"step={step} loss={loss.item():.6f}")
            
            if step % 1000 == 0:
                ckpt_name = out_ckpt.replace(".pt", f"_step{step}.pt")
                # DataParallel wrap model.module
                save_model = model.module if isinstance(model, nn.DataParallel) else model
                torch.save({"model": save_model.state_dict(), "T_steps": T_steps, "step": step}, ckpt_name)
                print(f"Saved checkpoint: {ckpt_name}")

    except KeyboardInterrupt:
        print("\nTraining interrupted by user. Saving current weights...")

    save_model = model.module if isinstance(model, nn.DataParallel) else model
    torch.save({"model": save_model.state_dict(), "T_steps": T_steps}, out_ckpt)
    print("Final model saved:", out_ckpt)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=str, required=True)
    p.add_argument("--out", type=str, default="diff_refiner.pt")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--bs", type=int, default=256)
    p.add_argument("--T", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-4)
    args = p.parse_args()
    train(args.data, args.out, args.device, args.steps, args.bs, args.T, args.lr)
