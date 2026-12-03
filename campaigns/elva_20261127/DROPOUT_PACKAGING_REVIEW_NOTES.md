# Additive Dropout packaging — independent review, not accepted

Main inspected the entire first helper and own tests. Own18 passed, but Main's
separate14case module reproduced **10 failures /4 passes**:
`run_outputs/dropout_packaging_supervisor_20261201T0945_tests.xml`.
All failures and reports must be retained. No real MRI, SDK call, ledger change,
paid job or production acceptance occurred. Cursor retains ONLY the same three
packaging files; Main's supervisor module is read-only to Cursor.

## Required repairs within the existing lease

1. `p.source_digest()` hashes the imported checkout, not `source_root/fibroid`.
   The staged fibroid tree may currently be missing, changed, extra, symlinked
   or dangling and still pass. Hash the actual candidate tree using the frozen
   name/NUL/bytes/NUL recipe. Reject symlinks (including directory aliases),
   missing and unexpected source, and recheck after the worker. Do not modify
   p, c or parent, and do not monkeypatch their validation for production.
2. The promised exact staged source set must reject extra importable campaign
   files, notably `campaigns/__init__.py`, the campaign initializer and unlisted
   Python modules. Checking only the supplied map does not detect those files.
   Keep the exact18 base map plus2 supplemental files. Runtime evidence JSON
   and generated __pycache__ are not additional Python execution sources.
3. The current staged diagnostic inserts a permissive fake `modal` module, so
   it does not actually block all Modal imports as requested. Replace it with
   an import blocker that raises on `modal` and every submodule, prove the
   blocker works, and assert no Modal module was loaded. Also check package
   roots (`fibroid`, campaign namespace packages) as well as child origins.
   Never import the real SDK. Diagnostic launcher sentinel remains diagnostic
   only; missing actual launcher still blocks real production verification.

Run both own and Main supervisor modules with new own-campaign JUnit/basetemp;
record actual counts. Existing wrapper test's old18 import failure is not waived
or changed by this local helper lease. No wrapper/image/launcher activation,
budget authority or paid launch. Future integration still needs separate scope.

Main added a separate real staged import diagnostic with a rejecting MetaPath
finder and package-root origin checks. First0947report failed because Main's
fixture removed the repository-nested conda standard library from sys.path;
that fixture alone was corrected to remove the checkout import root, retaining
the conda runtime. Original report retained. Corrected0948v2 passes1case, without
SDK imports, pixels or network. Main module now15cases total. This source-import
diagnostic does not resolve the10 actual staged-file validation failures.

Second Main pass (18cases,0951v2) independently confirms those10 repairs, but
finds3 remaining path-closure failures: extra symlink directories underneath
campaigns/fibroid and nested unlisted fibroid Python are ignored by flat glob
and rglob('*.py'). Refuse directory symlinks before recursion and unexpected
nested execution sources, without following aliases or broad copying. All18
Main tests remain unchanged/read-only;15pass/3fail report retained.
