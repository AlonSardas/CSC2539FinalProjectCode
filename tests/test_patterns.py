import pytest
import torch

from neuralstitches.patterns import load_knit_pattern


def test_load_knit_pattern(tmp_path):
    path = tmp_path / "pattern.txt"
    path.write_text("# 4 2\nK K P\nP P K\n")  # header (tiling) is ignored
    pattern = load_knit_pattern(path)
    assert pattern.shape == (2, 3)  # (rows = Ny, columns = Nx)
    torch.testing.assert_close(pattern, torch.tensor([[-1.0, -1.0, 1.0], [1.0, 1.0, -1.0]]))


@pytest.mark.parametrize(
    "content, message",
    [
        ("K K P\nP K\n", "different lengths"),  # ragged rows
        ("K K P\nP X K\n", "invalid stitch 'X'"),  # not K or P
        ("# 4 2\n\n", "no pattern rows"),  # header only
    ],
)
def test_malformed_pattern_is_rejected(tmp_path, content, message):
    path = tmp_path / "pattern.txt"
    path.write_text(content)
    with pytest.raises(ValueError, match=message):
        load_knit_pattern(path)
