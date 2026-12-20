"""Compare packed loss and gradients without importing the full training stack."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modeling" / "bagel"))
from flow_loss import packed_flow_mse


def check(device):
    for times in ([0.2, 0.6, 0.8], [0, 0.4, 0, 0.8], [0.0, 0.0, 0.5], [0.0, 0.0]):
        steps = torch.tensor(times, device=device)
        n = sum(t > 0 for t in times)
        pred = torch.randn(n, 16, device=device, requires_grad=True)
        target = torch.randn(len(times), 16, device=device, requires_grad=True)
        ref = (pred - target[steps > 0]) ** 2
        ref_grads = torch.autograd.grad(ref.sum(), (pred, target))
        for optimized in (False, True):
            out = packed_flow_mse(pred, target, steps, optimized=optimized)
            grads = torch.autograd.grad(out.sum(), (pred, target))
            torch.testing.assert_close(out, ref, rtol=0, atol=0)
            torch.testing.assert_close(grads, ref_grads, rtol=0, atol=0)
    print(f"{device}: 4 packed layouts passed, forward and backward")


if __name__ == "__main__":
    torch.manual_seed(17)
    check("cpu")
    if torch.cuda.is_available():
        check("cuda")
