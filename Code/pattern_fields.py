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


# The two pattern families. "tanh" is the first one (the benchmark fields_10x10_n10_seed10000_... and the runs before 2026-12-13 used it): the field
# is squashed into (-1, 1). "wide" is the default: the field itself, so values go beyond +-1, with wider ranges of blur, mean and std.
PATTERN_FAMILIES = {
    "tanh": dict(sigma_range=(1.0, 3.0), mean_range=(-0.3, 0.3), std_range=(0.8, 1.0), squash=True),
    "wide": dict(sigma_range=(0.5, 2.0), mean_range=(-0.5, 0.5), std_range=(0.3, 0.8), squash=False),
}
DEFAULT_FAMILY = "wide"


def sample_field_pattern(
    Ny: int = 10,
    Nx: int = 10,
    family: str = DEFAULT_FAMILY,
    generator: torch.Generator | None = None,
    **overrides,
) -> torch.Tensor:
    """A random (Ny, Nx) stitch pattern: a smooth random field.
    Always made on the CPU (the generator is a CPU one); move it to the device afterwards.

    White noise is blurred with Gaussian widths sigma_x, sigma_y (in cells), each uniform in sigma_range, then rescaled to
    mean 0 and std 1, and then to a random mean and std, drawn uniformly from mean_range and std_range. That field is the
    pattern; in the "tanh" family it is squashed by tanh into (-1, 1) (squash=True), in the "wide" family it is not, so a good
    part of the cells lie beyond +-1. The family (see PATTERN_FAMILIES) sets sigma_range, mean_range, std_range and squash;
    any of them can be overridden by a keyword.
    """
    settings = {**PATTERN_FAMILIES[family], **overrides}
    sigma_x, sigma_y = _uniform(settings["sigma_range"], generator), _uniform(settings["sigma_range"], generator)
    field = _blur(torch.randn(Ny, Nx, generator=generator, device="cpu"), sigma_x, sigma_y)
    field = (field - field.mean()) / (field.std() + 1e-8)
    field = _uniform(settings["mean_range"], generator) + _uniform(settings["std_range"], generator) * field
    return torch.tanh(field) if settings["squash"] else field


def snap(pattern: torch.Tensor) -> torch.Tensor:
    """Knit / purl: +1 where the value is >= 0, -1 where it is < 0."""
    return torch.where(pattern >= 0, 1.0, -1.0)


def sample_snapped_pattern(Ny: int = 10, Nx: int = 10, family: str = DEFAULT_FAMILY, generator: torch.Generator | None = None, **overrides) -> torch.Tensor:
    """A random (Ny, Nx) knit/purl pattern with exactly the values +1 and -1: the pattern of sample_field_pattern (same family,
    same random draws), snapped as the last step: +1 where it is >= 0 and -1 where it is < 0.
    """
    return snap(sample_field_pattern(Ny, Nx, family, generator=generator, **overrides))


def snapped_count(n: int, snap_fraction: float) -> int:
    """How many of n patterns are snapped: the fraction, rounded (a quarter of 8 is exactly 2, in every batch)."""
    return round(snap_fraction * n)


def sample_field_patterns(n: int, Ny: int = 10, Nx: int = 10, seed: int = 0, family: str = DEFAULT_FAMILY, snap_fraction: float = 0.0, **overrides) -> torch.Tensor:
    """n random patterns of the given family, shape (n, Ny, Nx). The same seed gives the same patterns.

    The first n - k are smooth fields, the last k = snapped_count(n, snap_fraction) are snapped to +1 / -1 (sample_snapped_pattern).
    """
    generator = torch.Generator().manual_seed(seed)
    k = snapped_count(n, snap_fraction)
    soft = [sample_field_pattern(Ny, Nx, family, generator=generator, **overrides) for _ in range(n - k)]
    snapped = [sample_snapped_pattern(Ny, Nx, family, generator=generator, **overrides) for _ in range(k)]
    return torch.stack(soft + snapped)
