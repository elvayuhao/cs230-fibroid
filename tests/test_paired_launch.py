import copy
import pytest
from campaigns.elva_20261127.launch_paired import check_review, PILOT, RESERVE


def records():
    review = {"status": "approved_for_new_pilot_only", "pilot": PILOT,
              "source_sha256": "source", "expected_manifest_sha256": "manifest",
              "test_report_sha256": "tests", "tests_passed": 150, "tests_failed": 0,
              "prior_v1_comparison_status": "BLOCKED", "reservation_max_usd": RESERVE}
    hold = {"resolved": False, "approved_repairs": {PILOT: {"source_sha256": "source", "review_sha256": "review"}}}
    return review, hold


def test_exact_repair_does_not_clear_legacy_hold():
    review, hold = records()
    check_review(review, hold, "manifest", "source", "review", "tests")
    assert hold["resolved"] is False


@pytest.mark.parametrize("key,value", [("pilot", "adaptive_v1"), ("status", "passed"),
    ("source_sha256", "changed"), ("test_report_sha256", "changed"), ("tests_passed", 149),
    ("tests_failed", 1), ("expected_manifest_sha256", "changed"),
    ("prior_v1_comparison_status", "PASSED"), ("reservation_max_usd", 4.)])
def test_stale_or_incorrect_review_is_rejected(key, value):
    review, hold = records(); review[key] = value
    with pytest.raises(RuntimeError, match="binding failed"):
        check_review(review, hold, "manifest", "source", "review", "tests")


@pytest.mark.parametrize("hold", [{}, {"resolved": True}, {"approved_repairs": {}},
    {"approved_repairs": {PILOT: {"source_sha256": "source", "review_sha256": "stale"}}}])
def test_generic_hold_clearance_cannot_authorize_new_pilot(hold):
    review, _ = records()
    with pytest.raises(RuntimeError, match="scoped repair"):
        check_review(review, copy.deepcopy(hold), "manifest", "source", "review", "tests")
