import torch
import torch.nn.functional as F


def _gaussian_kernel(sigma: float, size: int, dtype) -> torch.Tensor:
    """1D Gaussian kernel with radius about 3 sigma, at most size - 1 (reflect padding needs that)."""
    radius = min(max(1, int(3 * sigma)), size - 1)
    x = torch.arange(-radius, radius + 1, dtype=dtype, device="cpu")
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


def _uniform(low_high: tuple[float, float], generator: torch.Generator | None) -> float:
    low, high = low_high
    return low + (high - low) * torch.rand((), generator=generator, device="cpu").item()


def sample_field_pattern(
    Ny: int = 10,
    Nx: int = 10,
    sigma_range: tuple[float, float] = (1.0, 3.0),
    mean_range: tuple[float, float] = (-0.3, 0.3),
    std_range: tuple[float, float] = (0.8, 1.0),
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """A random (Ny, Nx) stitch pattern with values in (-1, 1): tanh of a smooth random field.
    Always made on the CPU (the generator is a CPU one); move it to the device afterwards.

    White noise is blurred with Gaussian widths sigma_x, sigma_y (in cells), each uniform in
    sigma_range, then rescaled to mean 0 and std 1, and then to a random mean and std, drawn
    uniformly from mean_range and std_range. tanh of that field is the pattern.
    """
    sigma_x, sigma_y = _uniform(sigma_range, generator), _uniform(sigma_range, generator)
    field = _blur(torch.randn(Ny, Nx, generator=generator, device="cpu"), sigma_x, sigma_y)
    field = (field - field.mean()) / (field.std() + 1e-8)
    field = _uniform(mean_range, generator) + _uniform(std_range, generator) * field
    return torch.tanh(field)


def sample_field_patterns(n: int, Ny: int = 10, Nx: int = 10, seed: int = 0, **kwargs) -> torch.Tensor:
    """n random field patterns, shape (n, Ny, Nx). The same seed gives the same patterns."""
    generator = torch.Generator().manual_seed(seed)
    return torch.stack([sample_field_pattern(Ny, Nx, generator=generator, **kwargs) for _ in range(n)])
