import torch


def load_knit_pattern(path) -> torch.Tensor:
    """Read a knit/purl pattern file into a (Ny, Nx) tensor: K -> +1 (knit), P -> -1 (purl),
    the stitchData convention of the code of Niu et al.

    The pattern files in patterns/ come from https://github.com/jeffersontide/knitogami2024.

    Whitespace-separated K/P rows; lines starting with '#' (the tiling header) are
    ignored, so only the single patch written in the file is returned. The first line
    of the file is row 0, which is the lowest y.
    """
    rows = []
    with open(path) as f:
        for line in f:
            tokens = line.split()
            if not tokens or tokens[0] == "#":
                continue
            bad = [t for t in tokens if t not in ("K", "P")]
            if bad:
                raise ValueError(f"{path}: invalid stitch {bad[0]!r}, expected K or P")
            rows.append([1.0 if t == "K" else -1.0 for t in tokens])
    if not rows:
        raise ValueError(f"{path}: no pattern rows")
    if len({len(r) for r in rows}) != 1:
        raise ValueError(f"{path}: rows have different lengths")
    return torch.tensor(rows, dtype=torch.get_default_dtype())
