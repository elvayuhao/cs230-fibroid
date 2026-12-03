# Native checkpoint inspection helper — local preparation, not acceptance

This is a separate source inspection by the same assistant, not an independent
human or clinical review. No active execution file was changed. This helper
does not create `supervisor_acceptance.json`, train, reserve money, launch a
Modal function, upload MRI or publish a W&B run.

`inspect_native_checkpoints.py` first requires both-arm cloud artifact audit,
matching stopped app, settled existing ledger and complete metadata through
the separately tested result gate. Its default is a size plan. Download mode
accepts exactly four audited best/final checkpoint paths, at most256MiB each
and1GiB total, leaving5GiB free. Existing mismatches and partial downloads are
preserved; no overwrite or silent retry. Downloads remain in own ignored local
artifacts. No raw MRI/cache/probability-volume download is performed.

Inspection verifies exact original W0 file bytes before deserialization, then
each checkpoint's audited file and model digests, tensor names/shapes/dtypes/
finiteness, exact frozen BN buffers, initialization/config/epoch, stream hash,
RNG inventory, actual AdamW parameter/moment shapes and update counts. It reads
only the four saved checkpoints and original W0, and never runs an optimizer.
Original cloud audit remains responsible for full actual-input replay and all
best/final probability re-inference. A supervisor must still review the output
and source/runtime evidence before writing a separate acceptance record.

Validation: **111 focused tests passed** (27new checkpoint-helper tests plus
84existing result-gate/publication/qualitative-retrieval tests),0failures/errors/
skips,7.78s. Tests use actual tiny CPU optimizer tensors, malformed provenance,
BN/digest/optimizer mismatches, epoch-zero eligibility, bounded fake-volume
retrieval and retained failed downloads. No real checkpoint download was run.
The first command specified a nonexistent qualitative-test filename and ran
zero tests; its v1 report is retained. Corrected v2 passed77tests; final v3 added
the correctly named qualitative suite and passed111. These are not a rerun of
the517 launch tests or proof that current cloud artifacts are complete.

- Helper SHA256: `88d01ef90798449e3bd6420ed31411d901e4afd7e1c05bd763ae8479c4c2f86c`
- Test SHA256: `d3d84fc56e32a18fe1f13585d1651aab44a1081666dc932ae2eddec69d20447a`
- JUnit: `run_outputs/native_checkpoint_inspection_v3_tests.xml`
- JUnit SHA256: `755c74c73262858d91449e37762f54c508298ec4e6c35ee34c8d2b946749b19d`

Do not invoke retrieval or actual-inspection mode while native_detail_v1 remains
active or the full cloud audit is missing. No paid launch approval is implied.
