"""
gan_wrappers.py
---------------
Wrappers for GAN-based minority (fraud) sample generation.

Two wrappers are provided:

1) CTGANMinority (SDV CTGAN)
   - Trains CTGAN on fraud rows and samples new fraud-like rows.

2) SMOTifiedGANMinority (SMOTE-guided GAN)
   - The discriminator uses real fraud rows as its real training examples.
   - Generator is *guided* by a "guidance" distribution (e.g., real fraud + SMOTE fraud),
     by taking a guidance row + noise as its input.
   - The discriminator is trained with:
       real = real_fraud
       fake = G(guidance_row, noise)
   - This matches: "SMOTE guides the generator, discriminator stays anchored to real minority".

Important assumptions:
- Input X is numeric (already encoded) and typically scaled/normalized.
- Encode categorical features before calling these wrappers.
"""

from __future__ import annotations
from typing import Optional
import numpy as np
import pandas as pd
from config import CFG
from data_prep import set_seed

# =========================
# 1) CTGAN (ready-made SDV)
# =========================

try:
    from ctgan import CTGAN  # SDV CTGAN
    _HAS_CTGAN = True
except Exception:
    CTGAN = None
    _HAS_CTGAN = False


class CTGANMinority:
    """
    Minimal wrapper over SDV CTGAN.
    Train on minority (fraud) rows only, then sample new minority rows.

    Interface:
      - fit_real_minority(X_min)
      - generate(n) -> np.ndarray

    Reads defaults from config.py (if present):
      CFG.ctgan_epochs, CFG.ctgan_batch_size, CFG.ctgan_generator_lr,
      CFG.ctgan_discriminator_lr, CFG.random_state
    """

    def __init__(self, epochs: Optional[int] = None, batch_size: Optional[int] = None, random_state: Optional[int] = None):
        if not _HAS_CTGAN:
            raise ImportError(
                "ctgan package is not available. Install it (pip install ctgan) or use SMOTifiedGANMinority."
            )

        self.epochs = int(epochs if epochs is not None else getattr(CFG, "ctgan_epochs", 50))
        cfg_bs = int(getattr(CFG, "ctgan_batch_size", 256))
        self.batch_size = int(batch_size if batch_size is not None else min(cfg_bs, 512))
        self.random_state = int(getattr(CFG, "random_state", 42) if random_state is None else random_state)

        self._cols: Optional[list[str]] = None

        self.ctg = CTGAN(
            epochs=self.epochs,
            batch_size=self.batch_size,
            pac=int(getattr(CFG, "ctgan_pac", 1)),
            verbose=bool(getattr(CFG, "ctgan_verbose", False)),
            cuda=bool(getattr(CFG, "ctgan_cuda", False)),
            generator_dim=tuple(getattr(CFG, "ctgan_generator_dim", (64, 64))),
            discriminator_dim=tuple(getattr(CFG, "ctgan_discriminator_dim", (64, 64))),
            generator_lr=float(getattr(CFG, "ctgan_generator_lr", 1e-4)),
            discriminator_lr=float(getattr(CFG, "ctgan_discriminator_lr", 1e-4)),
        )

    def fit_real_minority(self, X_min: np.ndarray, discrete_columns: Optional[list[str]] = None) -> None:
        """Train CTGAN on minority rows only."""
        if X_min is None or len(X_min) < 5:
            raise ValueError(f"Need at least 5 fraud samples for CTGAN, got {0 if X_min is None else len(X_min)}")

        X_min = np.asarray(X_min, dtype=float)
        self._cols = [f"f{i}" for i in range(X_min.shape[1])]
        df = pd.DataFrame(X_min, columns=self._cols)

        set_seed(self.random_state)

        if discrete_columns is None:
            discrete_columns = []

        self.ctg.fit(df, discrete_columns=discrete_columns)

    def generate(self, n: int) -> np.ndarray:
        """Generate n new minority samples."""
        if self._cols is None:
            raise RuntimeError("CTGANMinority.generate() called before training. Call fit_real_minority() first.")

        n = int(n)
        if n <= 0:
            return np.empty((0, len(self._cols)), dtype=float)

        set_seed(self.random_state)
        df = self.ctg.sample(n)
        return df[self._cols].to_numpy().astype(float)


# ==========================================
# 2) SMOTified GAN wrapper
# ==========================================

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    _HAS_TORCH = True
except Exception:
    torch = None
    nn = None
    optim = None
    _HAS_TORCH = False


class _MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class SMOTifiedGANMinority:
    """
    SMOTE-guided GAN for tabular numeric data (minimal PyTorch GAN).

    Training behavior:
    - Discriminator "real" examples are ONLY REAL fraud rows.
    - Generator input = concat(guidance_row, noise)
      where guidance_row comes from a guidance pool (e.g., real fraud + SMOTE fraud).
    - Discriminator trains:
        real = real_fraud
        fake = generated samples

    API:
      - fit_real_minority(X_real_fraud, X_guidance=None)
      - generate(n, X_guidance=None) -> np.ndarray

    Optional CFG defaults if present:
      guided_gan_epochs, guided_gan_batch_size, guided_gan_noise_dim,
      guided_gan_hidden_dim, guided_gan_lr, guided_gan_device, guided_gan_steps_per_epoch
    """

    def __init__(
        self,
        epochs: Optional[int] = None,
        batch_size: Optional[int] = None,
        noise_dim: Optional[int] = None,
        hidden_dim: Optional[int] = None,
        lr: Optional[float] = None,
        device: Optional[str] = None,
        steps_per_epoch: Optional[int] = None,
        random_state: Optional[int] = None,
    ):
        if not _HAS_TORCH:
            raise ImportError("PyTorch is not available. Install torch or use CTGANMinority.")

        self.epochs = int(epochs if epochs is not None else getattr(CFG, "guided_gan_epochs", 50))
        self.batch_size = int(batch_size if batch_size is not None else getattr(CFG, "guided_gan_batch_size", 256))
        self.noise_dim = int(noise_dim if noise_dim is not None else getattr(CFG, "guided_gan_noise_dim", 16))
        self.hidden_dim = int(hidden_dim if hidden_dim is not None else getattr(CFG, "guided_gan_hidden_dim", 128))
        self.lr = float(lr if lr is not None else getattr(CFG, "guided_gan_lr", 2e-4))
        self.steps_per_epoch = int(steps_per_epoch if steps_per_epoch is not None else getattr(CFG, "guided_gan_steps_per_epoch", 200))
        self.random_state = int(getattr(CFG, "random_state", 42) if random_state is None else random_state)

        cfg_device = getattr(CFG, "guided_gan_device", "cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(device if device is not None else cfg_device)

        self._d: Optional[nn.Module] = None
        self._g: Optional[nn.Module] = None
        self._feature_dim: Optional[int] = None

        self._guidance_pool: Optional[np.ndarray] = None

    def _build(self, feature_dim: int) -> None:
        self._feature_dim = int(feature_dim)

        g_in = self._feature_dim + self.noise_dim
        g_out = self._feature_dim

        d_in = self._feature_dim
        d_out = 1

        self._g = _MLP(g_in, g_out, hidden=self.hidden_dim, dropout=0.0).to(self.device)
        self._d = _MLP(d_in, d_out, hidden=self.hidden_dim, dropout=0.0).to(self.device)

    def fit_real_minority(self, X_real_fraud: np.ndarray, X_guidance: Optional[np.ndarray] = None) -> None:
        if X_real_fraud is None or len(X_real_fraud) < 5:
            raise ValueError(f"Need at least 5 REAL fraud samples, got {0 if X_real_fraud is None else len(X_real_fraud)}")

        X_real_fraud = np.asarray(X_real_fraud, dtype=np.float32)

        if X_guidance is None:
            X_guidance = X_real_fraud
        else:
            X_guidance = np.asarray(X_guidance, dtype=np.float32)
            if len(X_guidance) < 5:
                X_guidance = X_real_fraud

        if self._g is None or self._d is None or self._feature_dim != X_real_fraud.shape[1]:
            self._build(feature_dim=X_real_fraud.shape[1])

        self._guidance_pool = X_guidance.copy()

        set_seed(self.random_state)

        real = torch.from_numpy(X_real_fraud).to(self.device)
        guide = torch.from_numpy(X_guidance).to(self.device)

        g_opt = optim.Adam(self._g.parameters(), lr=self.lr, betas=(0.5, 0.9))
        d_opt = optim.Adam(self._d.parameters(), lr=self.lr, betas=(0.5, 0.9))

        bce = nn.BCEWithLogitsLoss()

        ones = torch.ones((self.batch_size, 1), device=self.device)
        zeros = torch.zeros((self.batch_size, 1), device=self.device)

        self._g.train()
        self._d.train()

        n_real = real.shape[0]
        n_guide = guide.shape[0]

        for _ep in range(self.epochs):
            for _ in range(self.steps_per_epoch):
                # ---- Train D ----
                idx_r = torch.randint(0, n_real, (self.batch_size,), device=self.device)
                x_real = real[idx_r]

                idx_g = torch.randint(0, n_guide, (self.batch_size,), device=self.device)
                x_guide = guide[idx_g]

                z = torch.randn((self.batch_size, self.noise_dim), device=self.device)
                g_in = torch.cat([x_guide, z], dim=1)
                x_fake = self._g(g_in).detach()

                d_real = self._d(x_real)
                d_fake = self._d(x_fake)

                d_loss = bce(d_real, ones) + bce(d_fake, zeros)

                d_opt.zero_grad(set_to_none=True)
                d_loss.backward()
                d_opt.step()

                # ---- Train G ----
                idx_g2 = torch.randint(0, n_guide, (self.batch_size,), device=self.device)
                x_guide2 = guide[idx_g2]

                z2 = torch.randn((self.batch_size, self.noise_dim), device=self.device)
                g_in2 = torch.cat([x_guide2, z2], dim=1)
                x_fake2 = self._g(g_in2)

                g_loss = bce(self._d(x_fake2), ones)

                g_opt.zero_grad(set_to_none=True)
                g_loss.backward()
                g_opt.step()

    def generate(self, n: int, X_guidance: Optional[np.ndarray] = None) -> np.ndarray:
        if self._g is None or self._feature_dim is None:
            raise RuntimeError("SMOTifiedGANMinority.generate() called before training. Call fit_real_minority() first.")

        n = int(n)
        if n <= 0:
            return np.empty((0, self._feature_dim), dtype=np.float32)

        if X_guidance is None:
            if self._guidance_pool is None:
                raise RuntimeError("No guidance pool available for generation.")
            X_guidance = self._guidance_pool
        else:
            X_guidance = np.asarray(X_guidance, dtype=np.float32)

        set_seed(self.random_state)

        self._g.eval()

        guide = torch.from_numpy(X_guidance).to(self.device)
        n_guide = guide.shape[0]

        out = []
        bs = min(self.batch_size, n)

        with torch.no_grad():
            remaining = n
            while remaining > 0:
                cur = min(bs, remaining)
                idx = torch.randint(0, n_guide, (cur,), device=self.device)
                x_guide = guide[idx]
                z = torch.randn((cur, self.noise_dim), device=self.device)
                g_in = torch.cat([x_guide, z], dim=1)
                x_fake = self._g(g_in)
                out.append(x_fake.detach().cpu().numpy())
                remaining -= cur

        return np.vstack(out).astype(np.float32)
