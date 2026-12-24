"""Store one tensor at three numeric types; print bytes and rounding error."""

import torch

x = torch.tensor([0.1, 1 / 3, 3.14159265, 1000.1, 70000.0], dtype=torch.float64)
print(f"{'type':10} {'bytes':>5}  {'max error (finite)':>20}  values")
for dtype in (torch.float32, torch.float16, torch.bfloat16):
    y = x.to(dtype)
    err = (y.to(torch.float64) - x).abs()
    finite = torch.isfinite(y)
    worst = float(err[finite].max())
    print(f"{str(dtype)[6:]:10} {y.numel() * y.element_size():>5}  {worst:>20.6f}  {y.tolist()}")
