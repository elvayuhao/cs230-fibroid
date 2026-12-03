"""Resume must restore CPU ByteTensor RNG even if a checkpoint was mapped to CUDA."""

import copy

import torch

from fibroid.train import capture_rng, restore_loader_generator, restore_rng


def test_restore_rng_accepts_cuda_mapped_byte_tensors():
    if not torch.cuda.is_available():
        # Still validate CPU path + .cpu() coercion API.
        state = capture_rng()
        bad = {"torch": state["torch"].clone(), "numpy": state["numpy"], "cuda": None}
        restore_rng(bad)
        return

    state = capture_rng()
    # Simulate the bug: torch.load(..., map_location=cuda) moved RNG bytes to GPU.
    poisoned = {
        "torch": state["torch"].to("cuda"),
        "numpy": state["numpy"],
        "cuda": [s.to("cuda") for s in state["cuda"]],
    }
    # Must not raise; set_rng_state requires CPU.
    restore_rng(poisoned)

    g = torch.Generator()
    g.manual_seed(0)
    gen_state = g.get_state().to("cuda")
    g2 = torch.Generator()
    restore_loader_generator(g2, gen_state)
    assert torch.equal(g2.get_state(), g.get_state().cpu())


def test_restore_rng_deepcopy_safe():
    state = capture_rng()
    restore_rng(copy.deepcopy(state))
