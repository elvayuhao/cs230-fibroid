# Native qualitative retrieval — prepared; no actual MRI retrieval yet

30 November 2026. Separate inspection by the same assistant. No training changes,
new paid call, public hosting, W&B image upload, or supervisor acceptance.

`sync_native_qualitative.py` is an isolated helper for the existing local Native
detail tab. It waits for the full two-arm cloud `NATIVE_AUDIT.json`; submission,
partial epochs, a completed single arm, or a claimed acceptance are insufficient.
The current live pilot correctly fails before any image/remote-API read because
its full audit does not yet exist.

## Scope and safe batching

- Select exactly one arm and best/final phase. Include that phase's complete
  validation montage manifest and the36 annotation-independent actual-input views.
- Verify launch/review/audit hashes, both12-epoch completion records, zero test
  pixels, validation identity, manifest hashes and each image's audited SHA256.
- The production command verifies remote/local audit parity and checks own remote
  output inventory only. No Modal function call or input-volume mutation.
- Dry-plan by default; `--download` retrieves at most256 images and512MiB per call,
  at most16MiB per image, always retaining at least5GiB local free space.
- Only selected JPEG/PNG images are allowed: no raw MRI, mmap arrays, probability
  archives, weights, other arms, arbitrary paths, symlinks or test images.
- Existing exact files are reused; mismatched files are preserved and rejected.
  Verified bytes must decode as JPEG/PNG. Writes use an exclusive temporary file
  and atomic no-overwrite hard link; only that invocation's temporary link is
  removed after success. Interrupted partials remain evidence, not silently retried.
- Planning reports cloud total, locally verified count, bytes selected and images
  still missing. Replanning skips exact existing files. The dashboard's existing
  partial-local counts remain honest; cloud and local completeness are different.
- A cloud artifact pass permits qualitative inspection, NOT supervisor acceptance
  or an efficacy claim. The helper writes no audit/acceptance/publication marker.

After full cloud audit, inspect a dry plan first, then use one bounded batch:

```text
.conda-env/bin/python campaigns/elva_20261127/sync_native_qualitative.py --arm reduced_detail --phase final
.conda-env/bin/python campaigns/elva_20261127/sync_native_qualitative.py --arm reduced_detail --phase final --download
```

Recheck disk and replan each subsequent batch; use the other arm/phase separately.
Rebuild the existing local dashboard after retrieval. Do not deploy or publicly
host it. Source MRI panels and actual model-input tiles retain distinct labels.

## Test evidence

- 34 new tests passed using synthetic4x4 colored JPEGs and a fake read-only volume,
  never medical images or external API writes.
- Combined suite121passed:34 retrieval +21 dashboard +16 metadata-sync +31 result
  gate +19 numerical-publisher tests. No failures/errors/skips. This is not a rerun
  of the517 production-launch tests.
- JUnit: `run_outputs/native_qualitative_preparation_tests.xml`.
- Helper SHA256 `7a0128adab77810a1de061fb6c3efb5d3ecf65c8a69e30eb4d6702c305d32b17`.
- New tests SHA256 `9ac7077b967dda94af3c65aec31b88b95e1675c41902df04b8ac48853549b244`.
- Guards cover absent/partial/changed audit, test overlap, changed manifests,
  missing/oversized files, failed outputs, disk shortage, path/symlink escape,
  corrupted streams, invalid image payloads, conflicting existing files and
  concurrent destination appearance. Exact-file replanning is idempotent.

All16 active execution hashes and original fibroid digest4014c054...4540 remain
unchanged. Retrieval targets are git-ignored. No actual qualitative images have
been downloaded for this pilot in this preparation turn.
