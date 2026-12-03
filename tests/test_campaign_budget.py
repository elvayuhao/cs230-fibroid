import pytest
from fibroid import modal_campaign as campaign


class FakeVolume:
    def commit(self):
        pass


def test_full_timeout_reservation_and_failure(monkeypatch, tmp_path):
    monkeypatch.setattr(campaign, "CAMPAIGN", tmp_path)
    monkeypatch.setattr(campaign, "out_vol", FakeVolume())
    seconds = campaign.CAMPAIGN_TIMEOUT_S + 300
    assert campaign.CAMPAIGN_TIMEOUT_S >= campaign.SMOKE_TIMEOUT_S + campaign.PILOT_TIMEOUT_S
    reserve = campaign._reserve("campaign", seconds)
    assert 7 < reserve["reserved_usd"] < 8
    assert campaign._load_ledger()["reserved_usd"] == reserve["reserved_usd"]
    campaign._settle("campaign", 3, "failed")
    ledger = campaign._load_ledger()
    assert ledger["reserved_usd"] == 0
    assert ledger["estimated_spent_usd"] == reserve["reserved_usd"]
    with pytest.raises(RuntimeError, match="budget gate"):
        campaign._reserve("too_expensive", 3600 * 50)
