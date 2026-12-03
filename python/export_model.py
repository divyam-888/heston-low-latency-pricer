"""
Offline Heston Differential ML Trainer & Binary Weight Exporter.

Generates:
  1. data/weights.bin      -- 64-byte-aligned folded float32 weights (35,200 bytes)
  2. data/golden_tests.bin -- 100 PyTorch ground-truth prices + Greeks (4,416 bytes)
"""

from __future__ import annotations

import math
import pathlib
import struct
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Constants matching our C++20 binary contract
# ---------------------------------------------------------------------------
WEIGHTS_MAGIC = 0x4853544E  # "HSTN"
GOLDEN_MAGIC = 0x474C444E   # "GLDN"
SCHEMA_VERSION = 1
ALIGNMENT = 64
LAYER_DIMS = [5, 64, 64, 64, 1]

# Fixed Heston structural parameters (live market inputs S, v0, K, T, r vary per tick)
HESTON_KAPPA = 2.0   # Mean-reversion speed of variance
HESTON_THETA = 0.04  # Long-run variance mean (20% vol -> 0.04 variance)
HESTON_XI = 0.30     # Volatility of variance ("vol of vol")
HESTON_RHO = -0.70   # Correlation between spot & variance shocks


def align_up(value: int, alignment: int = ALIGNMENT) -> int:
    """Round `value` up to the next multiple of power-of-2 `alignment`."""
    return (value + alignment - 1) & ~(alignment - 1)


def generate_heston_differential_dataset(
    num_samples: int,
    paths_per_sample: int = 64,
    num_steps: int = 40,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Simulate European Call prices & exact pathwise Greeks under the Heston SDE
    using Log-Euler Full Truncation + Antithetic Variates + PyTorch Autograd.

    Returns:
      x      : (N, 5) float32 inputs [S, v0, K, T, r]
      prices : (N, 1) float32 Monte Carlo call prices
      greeks : (N, 5) float32 pathwise derivatives [dC/dS, dC/dv0, dC/dK, dC/dT, dC/dr]
    """
    assert paths_per_sample % 2 == 0, "paths_per_sample must be even for antithetic variates"
    gen = torch.Generator().manual_seed(seed)

    # Sample realistic market input ranges
    S = 70.0 + 60.0 * torch.rand(num_samples, 1, generator=gen)       # Spot in [70, 130]
    v0 = 0.01 + 0.15 * torch.rand(num_samples, 1, generator=gen)      # Init var in [0.01, 0.16] (10%-40% vol)
    K = 80.0 + 40.0 * torch.rand(num_samples, 1, generator=gen)       # Strike in [80, 120]
    T = 0.15 + 1.85 * torch.rand(num_samples, 1, generator=gen)       # Maturity in [0.15, 2.0] yrs
    r = 0.00 + 0.10 * torch.rand(num_samples, 1, generator=gen)       # Rate in [0%, 10%]

    x = torch.cat([S, v0, K, T, r], dim=1).detach().requires_grad_(True)

    # Extract differentiable views
    S_0 = x[:, 0:1]
    v_t = x[:, 1:2].expand(num_samples, paths_per_sample)
    K_0 = x[:, 2:3]
    T_0 = x[:, 3:4]
    r_0 = x[:, 4:5]

    log_S = torch.log(S_0).expand(num_samples, paths_per_sample)
    dt = T_0 / float(num_steps)
    sqrt_dt = torch.sqrt(dt)
    sqrt_one_minus_rho2 = math.sqrt(1.0 - HESTON_RHO * HESTON_RHO)

    half_paths = paths_per_sample // 2

    for _ in range(num_steps):
        # Antithetic standard normals: pair +Z with -Z to cut MC variance sharply
        z1_half = torch.randn(num_samples, half_paths, generator=gen)
        z2_half = torch.randn(num_samples, half_paths, generator=gen)
        z1 = torch.cat([z1_half, -z1_half], dim=1)
        z2 = torch.cat([z2_half, -z2_half], dim=1)

        dw_s = z1 * sqrt_dt
        dw_v = (HESTON_RHO * z1 + sqrt_one_minus_rho2 * z2) * sqrt_dt

        # Full Truncation Euler: clamp variance >= 1e-6 so d/dv(sqrt(v)) never produces NaN
        v_pos = torch.clamp(v_t, min=1e-6)
        sqrt_v = torch.sqrt(v_pos)

        log_S = log_S + (r_0 - 0.5 * v_pos) * dt + sqrt_v * dw_s
        v_t = v_t + HESTON_KAPPA * (HESTON_THETA - v_pos) * dt + HESTON_XI * sqrt_v * dw_v

    S_T = torch.exp(log_S)
    payoff = torch.relu(S_T - K_0)
    discounted = torch.exp(-r_0 * T_0) * payoff
    prices = discounted.mean(dim=1, keepdim=True)

    # Extract all 5 exact pathwise Greeks simultaneously via reverse-mode AD
    (greeks,) = torch.autograd.grad(prices.sum(), x, create_graph=False)

    return x.detach(), prices.detach(), greeks.detach()


class HestonDiffMLP(nn.Module):
    """4-layer Softplus MLP: 5 -> 64 -> 64 -> 64 -> 1."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Linear(LAYER_DIMS[0], LAYER_DIMS[1]),
            nn.Linear(LAYER_DIMS[1], LAYER_DIMS[2]),
            nn.Linear(LAYER_DIMS[2], LAYER_DIMS[3]),
            nn.Linear(LAYER_DIMS[3], LAYER_DIMS[4]),
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.layers[:-1]:
            # threshold=20.0 matches our C++ Softplus clamp identically
            h = F.softplus(layer(h), beta=1.0, threshold=20.0)
        return self.layers[-1](h)


def train_differential_model(
    x: torch.Tensor,
    prices: torch.Tensor,
    greeks: torch.Tensor,
    epochs: int = 250,
    batch_size: int = 512,
    lambda_diff: float = 1.0,
) -> tuple[HestonDiffMLP, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Train HestonDiffMLP on normalized prices + normalized pathwise Greeks."""
    torch.manual_seed(42)

    # Compute standardization statistics
    x_mean = x.mean(dim=0)
    x_std = x.std(dim=0)
    y_mean = prices.mean(dim=0)
    y_std = prices.std(dim=0)

    x_norm = (x - x_mean) / x_std
    y_norm = (prices - y_mean) / y_std
    # Chain rule: d(y_norm)/d(x_norm) = (dC/dx) * (x_std / y_std)
    g_norm = greeks * (x_std / y_std)

    model = HestonDiffMLP()
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    n = x.shape[0]
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(n)
        epoch_loss = 0.0
        num_batches = 0

        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb = x_norm[idx].detach().requires_grad_(True)
            yb = y_norm[idx]
            gb = g_norm[idx]

            y_pred = model(xb)
            # create_graph=True lets loss.backward() differentiate through the Greek error
            (g_pred,) = torch.autograd.grad(y_pred.sum(), xb, create_graph=True)

            loss_price = F.mse_loss(y_pred, yb)
            loss_greeks = F.mse_loss(g_pred, gb)
            loss = loss_price + lambda_diff * loss_greeks

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += float(loss.item())
            num_batches += 1

        scheduler.step()
        if epoch in (1, 50, 150, epochs):
            print(f"  Epoch {epoch:3d}/{epochs} | Diff Loss: {epoch_loss / num_batches:.6f}")

    return model, x_mean, x_std, y_mean, y_std


def fold_normalization_into_model(
    model: HestonDiffMLP,
    x_mean: torch.Tensor,
    x_std: torch.Tensor,
    y_mean: torch.Tensor,
    y_std: torch.Tensor,
) -> HestonDiffMLP:
    """
    Algebraically fuse input/output standardization into Layer 0 and Layer 3
    so the exported model maps raw [S, v, K, T, r] -> raw dollar price directly.
    """
    folded = HestonDiffMLP()
    folded.load_state_dict(model.state_dict())

    with torch.no_grad():
        # Perform folding in float64 to minimize rounding noise, then cast to float32
        xm = x_mean.double()
        xs = x_std.double()
        ym = y_mean.double()
        ys = y_std.double()

        # Layer 0: W0 * ((x - xm) / xs) + b0 = (W0 / xs) * x + (b0 - W0 @ (xm / xs))
        w0 = folded.layers[0].weight.double()
        b0 = folded.layers[0].bias.double()
        folded.layers[0].weight.copy_((w0 / xs.unsqueeze(0)).float())
        folded.layers[0].bias.copy_((b0 - w0 @ (xm / xs)).float())

        # Layer 3: ys * (W3 * h + b3) + ym = (ys * W3) * h + (ys * b3 + ym)
        w3 = folded.layers[3].weight.double()
        b3 = folded.layers[3].bias.double()
        folded.layers[3].weight.copy_((w3 * ys).float())
        folded.layers[3].bias.copy_((b3 * ys + ym).float())

    return folded


def export_weights_binary(folded_model: HestonDiffMLP, out_path: pathlib.Path) -> None:
    """Serialize folded float32 weights into our 64-byte-aligned binary format."""
    payload = bytearray()

    for layer_idx, layer in enumerate(folded_model.layers):
        w_np = np.ascontiguousarray(layer.weight.detach().cpu().numpy(), dtype="<f4")
        b_np = np.ascontiguousarray(layer.bias.detach().cpu().numpy(), dtype="<f4")

        for name, arr in ((f"W{layer_idx}", w_np), (f"b{layer_idx}", b_np)):
            raw = arr.tobytes()
            padded_size = align_up(len(raw), ALIGNMENT)
            pad_len = padded_size - len(raw)
            offset = 64 + len(payload)
            print(
                f"  {name}: shape={str(arr.shape):<10s} raw={len(raw):5d}B "
                f"pad={pad_len:2d}B offset={offset:5d} (0x{offset:04x})"
            )
            payload.extend(raw)
            payload.extend(b"\x00" * pad_len)

    total_file_bytes = 64 + len(payload)
    header = struct.pack(
        "<4I5IIQ16s",
        WEIGHTS_MAGIC,
        SCHEMA_VERSION,
        len(folded_model.layers),
        ALIGNMENT,
        *LAYER_DIMS,
        0,                 # reserved0 (aligns uint64_t to offset 40)
        total_file_bytes,
        b"\x00" * 16,      # trailing header padding to 64 bytes
    )
    assert len(header) == 64, f"Header must be 64 bytes, got {len(header)}"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(header)
        f.write(payload)

    print(f"Wrote {out_path} ({total_file_bytes} bytes = {total_file_bytes / 1024:.3f} KiB)")


def export_golden_tests(
    folded_model: HestonDiffMLP,
    raw_model: HestonDiffMLP,
    x_mean: torch.Tensor,
    x_std: torch.Tensor,
    y_mean: torch.Tensor,
    y_std: torch.Tensor,
    out_path: pathlib.Path,
    num_cases: int = 100,
) -> None:
    """Export 100 ground-truth (x, price, greeks) cases from the exact exported float32 model."""
    gen = torch.Generator().manual_seed(999)

    S = 75.0 + 50.0 * torch.rand(num_cases, 1, generator=gen)
    v0 = 0.015 + 0.135 * torch.rand(num_cases, 1, generator=gen)
    K = 85.0 + 30.0 * torch.rand(num_cases, 1, generator=gen)
    T = 0.20 + 1.60 * torch.rand(num_cases, 1, generator=gen)
    r = 0.01 + 0.08 * torch.rand(num_cases, 1, generator=gen)

    x_test = torch.cat([S, v0, K, T, r], dim=1)
    # Make Case #0 a textbook ATM Call for instant human sanity checking
    x_test[0] = torch.tensor([100.0, 0.04, 100.0, 1.0, 0.05], dtype=torch.float32)

    # 1. Evaluate folded float32 model (exact ground truth for our C++ engine)
    x_folded = x_test.clone().detach().requires_grad_(True)
    p_folded = folded_model(x_folded)
    (g_folded,) = torch.autograd.grad(p_folded.sum(), x_folded)

    # 2. Cross-check against unfolded normalized model to prove folding accuracy
    x_unfolded = x_test.clone().detach().requires_grad_(True)
    p_unfolded = raw_model((x_unfolded - x_mean) / x_std) * y_std + y_mean
    (g_unfolded,) = torch.autograd.grad(p_unfolded.sum(), x_unfolded)

    max_p_diff = float((p_folded - p_unfolded).abs().max().item())
    max_g_diff = float((g_folded - g_unfolded).abs().max().item())
    print(f"Folding Parity Check | Max |Price diff|: {max_p_diff:.2e} | Max |Greek diff|: {max_g_diff:.2e}")

    # Sanity check Case #0 (ATM Call: S=100, v=0.04 [20% vol], K=100, T=1.0, r=0.05)
    # Textbook Black-Scholes ATM price is ~10.45, Delta ~0.637, dC/dv ~93.8
    p0 = float(p_folded[0, 0].item())
    g0 = [float(v) for v in g_folded[0].tolist()]
    print(
        f"Case #0 ATM Call [S=100, v=0.04, K=100, T=1, r=0.05] -> "
        f"Price={p0:.4f}, Delta={g0[0]:.4f}, dC/dv={g0[1]:.4f}, "
        f"dC/dK={g0[2]:.4f}, dC/dT={g0[3]:.4f}, dC/dr={g0[4]:.4f}"
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(struct.pack("<4I", GOLDEN_MAGIC, SCHEMA_VERSION, num_cases, 0))
        x_np = x_test.numpy()
        p_np = p_folded.detach().numpy()
        g_np = g_folded.detach().numpy()
        for i in range(num_cases):
            f.write(
                struct.pack(
                    "<5ff5f",
                    *x_np[i].tolist(),
                    float(p_np[i, 0]),
                    *g_np[i].tolist(),
                )
            )

    expected_size = 16 + num_cases * 44
    actual_size = out_path.stat().st_size
    assert actual_size == expected_size, f"Expected {expected_size}B, got {actual_size}B"
    print(f"Wrote {out_path} ({actual_size} bytes, {num_cases} test cases)")


def main() -> None:
    t0 = time.perf_counter()
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    data_dir = repo_root / "data"

    print("[1/4] Generating Heston Monte Carlo + pathwise Greeks dataset...")
    x, prices, greeks = generate_heston_differential_dataset(num_samples=4096)

    print("[2/4] Training 5->64->64->64->1 Softplus Differential Neural Network...")
    raw_model, x_mean, x_std, y_mean, y_std = train_differential_model(x, prices, greeks)

    print("[3/4] Folding normalization into Layer 0 & Layer 3 and exporting weights.bin...")
    folded_model = fold_normalization_into_model(raw_model, x_mean, x_std, y_mean, y_std)
    export_weights_binary(folded_model, data_dir / "weights.bin")

    print("[4/4] Exporting golden_tests.bin (100 verification vectors)...")
    export_golden_tests(
        folded_model, raw_model, x_mean, x_std, y_mean, y_std, data_dir / "golden_tests.bin"
    )

    print(f"Done in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()