"""Resume-equivalence against uninterrupted training (shuffle + augment + RNG)."""

from __future__ import annotations

import copy

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from fibroid.data import augment
from fibroid.experiment import atomic_torch_save
from fibroid.losses import DiceBCELoss
from fibroid.model import UNet
from fibroid.train import capture_rng, restore_rng


def _step(model, opt, criterion, loader, *, do_augment: bool):
    model.train()
    total = 0.0
    for images, targets in loader:
        if do_augment:
            images, targets = augment(images, targets)
        opt.zero_grad(set_to_none=True)
        loss = criterion(model(images), targets)
        loss.backward()
        opt.step()
        total += float(loss.detach())
    return total


def test_resume_matches_uninterrupted_with_saved_loader_generator(tmp_path):
    """Uninterrupted 4 epochs == 2 epochs + disk resume + 2 epochs.

    Checkpoint states are deep-copied / reloaded separately so optimizer tensors
    cannot alias across branches. DataLoader shuffle state and augment RNG are
    restored exactly; comparisons use torch.equal (no loosened tolerances).
    """
    seed = 123
    batch_size = 4
    criterion = DiceBCELoss()

    torch.manual_seed(seed)
    np.random.seed(seed)
    images = torch.randn(16, 1, 32, 32)
    targets = (torch.rand(16, 1, 32, 32) > 0.7).float()

    def make_loader(generator):
        return DataLoader(
            TensorDataset(images, targets),
            batch_size=batch_size,
            shuffle=True,
            generator=generator,
            drop_last=True,
        )

    # ----- uninterrupted reference -----
    torch.manual_seed(seed)
    np.random.seed(seed)
    g_ref = torch.Generator()
    g_ref.manual_seed(seed)
    ref = UNet(1, variant="standard")
    ref_opt = torch.optim.AdamW(ref.parameters(), lr=1e-3)
    ref_loader = make_loader(g_ref)
    for _ in range(4):
        _step(ref, ref_opt, criterion, ref_loader, do_augment=True)
    ref_weights = {k: v.detach().clone() for k, v in ref.state_dict().items()}

    # ----- two steps then checkpoint -----
    torch.manual_seed(seed)
    np.random.seed(seed)
    g = torch.Generator()
    g.manual_seed(seed)
    model = UNet(1, variant="standard")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loader = make_loader(g)
    for _ in range(2):
        _step(model, opt, criterion, loader, do_augment=True)

    ckpt_path = tmp_path / "last.pt"
    atomic_torch_save(
        {
            "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "optimizer": copy.deepcopy(opt.state_dict()),
            "rng": capture_rng(),
            "numpy_seed_state": np.random.get_state(),
            "loader_generator": g.get_state(),
        },
        ckpt_path,
    )

    # Diverge so resume must actually restore.
    _step(model, opt, criterion, loader, do_augment=True)

    # ----- resume from separately loaded deepcopies -----
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    resumed = UNet(1, variant="standard")
    resumed_opt = torch.optim.AdamW(resumed.parameters(), lr=1e-3)
    resumed.load_state_dict(copy.deepcopy(ckpt["model"]))
    resumed_opt.load_state_dict(copy.deepcopy(ckpt["optimizer"]))
    restore_rng(copy.deepcopy(ckpt["rng"]))
    np.random.set_state(ckpt["numpy_seed_state"])
    g2 = torch.Generator()
    g2.set_state(ckpt["loader_generator"])
    resume_loader = make_loader(g2)
    for _ in range(2):
        _step(resumed, resumed_opt, criterion, resume_loader, do_augment=True)

    for name, ref_p in ref_weights.items():
        got = resumed.state_dict()[name]
        assert torch.equal(got, ref_p), f"{name} mismatch after resume"
