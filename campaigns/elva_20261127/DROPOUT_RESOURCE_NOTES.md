# Ordinary Dropout resource preparation — no launch approval

The existing authorization has6USD operating capacity and a separate10USD
buffer. A measured same-runtime real-data smoke and a reviewed bound are still
required before production. Do not use the observations below as a cloud cost
estimate, or skip full mask/input/checkpoint audit to make a timeout fit.

## Local code-path observation, 1 December 2026

One synthetic mask-only batch per arm, no MRI or model optimizer/forward:
arm64 laptop, PyTorch2.5.1,4CPUthreads; actual intended NCHW16x1x256x256,
standard channels32/64/128/256. Independent topology gives14ReLU layers and
243,269,632mask elements per batch. The largest layer is33,554,432elements,
within the independent auditor's existing67,108,864element allocation guard.

| Mask-only section | p0 control (seconds) | p.1 Dropout (seconds) |
|---|---:|---:|
| Keyed generation/count/hash | .413276 | .926264 |
| Separate full independent mask replay | .269395 | 1.210736 |

These are single local observations, not repeated benchmarks or x86/A10G
measurements. Full training also performs in-step keyed-mask verification,
actualforward/backward/optimizer, parent-input replay, validation, fullbest/final
export, checkpoint inspection and fullauditor replay/re-inference. CPU mask
work is substantial and must be included explicitly in the resource smoke.
Smoke weights cannot initialize production. No cloud call or charge occurred.

## Required future profile sections

- Hash-bound parent/cache/source/W0 loading and actual tensor inventory.
- Complete CPU parent-input preflight and its measured batch throughput.
- Representative real-data actual updates for each fixed arm including keyed
  mask generation, in-step verification, finite checks and optimizer work.
- Full-image resized-slice validation/inference and fullqualitative export.
- Independent mask/input replay and savedcheckpoint probability re-inference.
- Peak RSS/GPU memory, processed/output storage and commits/logging overhead.
- Same reviewed cloud environment/compute flags; startup plus cleanup/deadline
  headroom, no retries, immutable identity and separate full timeout reserve.

If the conservative production reserve cannot fit after the separately bounded
smoke, explain observed costs and a proposed new cumulative cap to the user
before requesting a numeric increase. Never silently use the10USDbuffer.

## Pure planner implemented

`dropout_resource_plan.py` is implemented and included in the265-test accepted
local suite. Its18focused tests pass. It requires separately reviewed actual
real-data timings of all workload sections, no reused smoke weights, matched
A10G/CPU4/RAM16GiB resources, RAM/storage headroom and a valid idle same ledger.
It returns a conservative timeout/reserve and an explicit operating shortfall;
it never reserves, launches or authorizes buffer spending. Hashes and the
preserved first arithmetic-fixture failure are documented in
`DROPOUT_AUDITOR_LOCAL_REVIEW.md`. NOreal-data smoke evidence was fabricated or
passed to this planner. Actual bound still unknown until separately reviewed
measurement. Three preflight passes perarm is a conservative allowance pending
final worker integration; current runner itself makes two.
