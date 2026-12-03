"""Pure fail-closed guards for the SAME persistent $40 operating ledger."""
import math

CAP = 40.0
def preflight(ledger, job, reserve, output_exists=False):
    if not isinstance(ledger.get("entries"),list) or not isinstance(ledger.get("reservations"),list):
        raise RuntimeError("Existing ledger schema required; never reset caps")
    if output_exists:
        raise RuntimeError("Output already exists; no duplicate or implicit resume")
    for item in ledger["entries"] + ledger["reservations"]:
        if item.get("job") == job:
            raise RuntimeError("Job already present in ledger")
    if any(r.get("open") for r in ledger["reservations"]):
        raise RuntimeError("Existing open reservation; audit before new launch")
    spent = sum(float(e["estimated_usd"]) for e in ledger["entries"])
    if not all(math.isfinite(x) and x >= 0 for x in [spent,reserve]):
        raise RuntimeError("Nonfinite/negative budget")
    if abs(spent-float(ledger.get("estimated_spent_usd",-1))) > 1e-5:
        raise RuntimeError("Ledger summary disagrees with entries")
    if spent + reserve > CAP + 1e-8:
        raise RuntimeError("Operating cap would be exceeded")
    return CAP - spent - reserve
