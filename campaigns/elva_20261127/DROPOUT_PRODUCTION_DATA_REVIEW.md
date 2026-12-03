# Fixed Dropout production data composition — local preparation

New Main-owned `dropout_production_data.py` binds exact known logical volumes
to independently fixed canonical input/own-output IDs, every parent evidence
path and original rawW0. It rejects child symlinks/aliases, verifies parent and
actual measured runtime before pixel decoding, hashes W0 before/after decode,
checks finite state, calls only the known immutable parent/cache loader, and
rechecks mounts after reads. No network/writes/optimizer/paid job. The cancelled
parent is still incomplete; only its completed control is bound.

Twelve synthetic guard tests passed,0failures/errors/skips. Report:
`run_outputs/dropout_production_data_20261201T0725_tests.xml`
SHA `fbde27285d87ebaf883019dbcf5945161a384c9ac56779c2f35ef942c1373573`.
Source SHA `890462eb947eb4aedc4e3ff155b05e6c1b8bd50e0983fe0e075c27f93c86cfef`.
Test SHA `d205d34d65c51fda5bf315efc12660395f0b72f2ac8a3b42d456a56065066ccb`.

Tests use only temporary synthetic directories/W0 and monkeypatch known loader
boundaries, never the real input volume. They verify legitimate mount aliases,
wrong volume, child symlinks, wrong W0/source, runtime-before-decode and changed
parent evidence. This is not actual container mount/runtime proof or full worker
review. Future immutable worker MUST measure environment/compute itself and
bind exact source/archive/config/output/deadline and resource evidence before
calling this helper. No user-supplied callback or path override is exposed.
