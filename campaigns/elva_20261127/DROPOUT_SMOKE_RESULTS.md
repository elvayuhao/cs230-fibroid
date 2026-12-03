# Ordinary Dropout resource smoke — completed 1 December 2026

This is **resource evidence, not the12-epoch experiment or an efficacy result**.

App ap-xvgTqwpplDj4TeRMCUy5tH / FunctionCall fc-01M8RA1HS2W8X9DHC4VZ9YPZFF stopped08:07:59UTC with zero tasks. Exact originalW0,204TRAIN/36validation/60unopenedtest, eight real updates per control/ordinaryDropout arm,291common-batch preflight per arm. Full cloud validation/export/re-inference covers72probabilityvolumes and1648montages, maximum re-inference difference0. No W&B upload, test pixels or smoke-weight reuse.

Main independently inspected both actual downloaded23MB checkpoints, originalW0/file/config/stream identities, all16saved batch masks,42frozenBNbuffers,50finite optimizer states with8steps each. Cloud inventory1750files checked for presence/size; local scalar/stream/source hashes reconciled against final inventory. Full cache/prediction replay is evidenced by the reviewed immutable cloud worker, not repeated on the laptop. Independent metadata/helper regressions45passed. Same-assistant supervisor review is not clinician review.

- Raw complete evidence SHA eeb02955207f19423c669c2c7bbe3c24a655295296cabae30afbc746bf01f303.
- Supervisor review SHA eb46c9a06eab3b13c1a27cd5ce45ae4ed863d53842273d29dcf705254920f5af.
- Review SHA9b63ba20ac76427db2d01804ef89e5ef4ce3806b845426c07f94e181a01aec07; launch archive SHA0597e3955b62cc203aa1ca5d29fbdbeeeb97a17196fb4b84f4fdb3753e3abc90.
- Exact measured runtime remains Python3.11.18/torch2.5.1+cu124/numpy2.1.3/NVIDIAA10, matching archived parent; no relaxed compatibility guard.

## Measured runtime and budget decision

Slowest observed actual update: control2.3045seconds; Dropout4.7807seconds. Independent actual-input/mask audit averages.7178/1.9383seconds per batch. CPU mask generation/replay is included, not GPU-only timing. Whole240case load69.33seconds and independent reload12.08seconds. PeakRAM7828.75MiB, GPU allocated4.72GB, projected full output2.76GB; cloud storage has headroom.

Conservative full paired compute/I/O extrapolation36485.41seconds (~10.14hours). Add separately enforced3060second private-network allowance (NOT measured upload timing):39545.41seconds (~10.99hours). Safety factor2 plus600seconds gives candidate hard timeout79740seconds (~22.15hours), plus300startup; reserve44.966667USD. This is a conservative allocation under the campaign policy, not provider invoice/current price or guaranteed duration. Cannot honestly promise completion tonight.

SAMEauthoritative ledger SHA3323fc47bd74390229a4406bcf53e20c72b85cf90d6d0ab78fece0dbff009ca3:85.666667settled/0reserved,4.333333operating+10buffer under100total. Full candidate shortfall40.633333 operating. **No production launch**. Previous125proposal superseded by measured150total proposal (additional50,140operating/10buffer); awaiting explicit numeric reply. Do not infer approval or spendbuffer. Future wrapper/launcher, complete production integration, refreshed tests, independent review, immutable archive and fresh reservation/identity checks are still required even after approval.

Existing native/LR/RSC/efficiency/texture/external outputs remain unchanged. Full production Dropout still pending; optional MeanTeacher follows only with separate review and resources. Counterfactual protected training remains scientifically gated.
