from tests.test_paired_dashboard import build


def test_six_steps_not_falsely_completed(tmp_path,monkeypatch):
    data=build(tmp_path,monkeypatch)
    steps=data['research_steps']
    assert [r['step'] for r in steps]==list(range(1,7))
    assert 'Not trained' in steps[3]['status']
    assert 'not yet run' in steps[5]['status']
    assert 'no established' in steps[1]['status']
    assert 'counterfactual_qc' in data
