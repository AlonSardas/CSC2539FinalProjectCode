import torch
import torch.nn.functional as F


def _gaussian_kernel(sigma: float, size: int, dtype) -> torch.Tensor:
    """1D Gaussian kernel with radius about 3 sigma, at most size - 1 (reflect padding needs that)."""
    radius = min(max(1, int(3 * sigma)), size - 1)
    x = torch.arange(-radius, radius + 1, dtype=dtype)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def _blur(noise: torch.Tensor, sigma_x: float, sigma_y: float) -> torch.Tensor:
    """Separable Gaussian blur of an (Ny, Nx) array, widths in cells, with reflected borders."""
    Ny, Nx = noise.shape
    kx = _gaussian_kernel(sigma_x, Nx, noise.dtype)
    ky = _gaussian_kernel(sigma_y, Ny, noise.dtype)
    x = noise[None, None]
    x = F.conv2d(F.pad(x, (len(kx) // 2, len(kx) // 2, 0, 0), mode="reflect"), kx.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, len(ky) // 2, len(ky) // 2), mode="reflect"), ky.view(1, 1, -1, 1))
    return x[0, 0]


def sample_field_pattern(
    Ny: int = 10,
    Nx: int = 10,
    sigma_range: tuple[float, float] = (1.0, 3.0),
    threshold_std: float = 0.5,
    min_fraction: float = 0.15,
    soft_fraction: float = 0.0,
    tau_range: tuple[float, float] = (0.05, 1.0),
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """A random (Ny, Nx) knit/purl pattern in [-1, 1]: a smoothed random field, thresholded.

    The blur widths sigma_x, sigma_y (in cells) are drawn log-uniformly from sigma_range, independently,
    so unequal widths give stripes. The threshold is drawn from N(0, threshold_std) in units of the
    field's standard deviation, so the knit fraction varies. Patterns with less than min_fraction of
    either stitch (by sign) are redrawn.

    By default the pattern is exactly +1 / -1. With probability soft_fraction the threshold is soft
    instead, tanh((field - threshold) / tau) with tau drawn log-uniformly from tau_range, which gives
    values in between (a stitch with a fraction of the preferred curvature).
    """
    lo, hi = sigma_range
    while True:
        sigma_x, sigma_y = (lo * (hi / lo) ** torch.rand(2, generator=generator)).tolist()
        field = _blur(torch.randn(Ny, Nx, generator=generator), sigma_x, sigma_y)
        field = (field - field.mean()) / (field.std() + 1e-8)
        threshold = threshold_std * torch.randn((), generator=generator)
        if torch.rand((), generator=generator) < soft_fraction:
            tau_lo, tau_hi = tau_range
            tau = tau_lo * (tau_hi / tau_lo) ** torch.rand((), generator=generator)
            pattern = torch.tanh((field - threshold) / tau)
        else:
            pattern = torch.where(field > threshold, 1.0, -1.0)
        knit_fraction = (pattern > 0).float().mean()
        if min_fraction <= knit_fraction <= 1 - min_fraction:
            return pattern


def sample_field_patterns(n: int, Ny: int = 10, Nx: int = 10, seed: int = 0, **kwargs) -> torch.Tensor:
    """n random field patterns, shape (n, Ny, Nx). The same seed gives the same patterns."""
    generator = torch.Generator().manual_seed(seed)
    return torch.stack([sample_field_pattern(Ny, Nx, generator=generator, **kwargs) for _ in range(n)])
