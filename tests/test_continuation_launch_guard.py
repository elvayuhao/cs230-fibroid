import importlib.util
import json
from pathlib import Path
import pytest

PATH=Path(__file__).resolve().parents[1]/'campaigns/elva_20261127/launch.py'
SPEC=importlib.util.spec_from_file_location('continuation_launcher',PATH)
launch=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(launch)

def test_only_terminal_zero_task_apps_are_allowed():
    launch.check_apps_idle([])
    launch.check_apps_idle([{'state':'stopped','tasks':'0'}])

@pytest.mark.parametrize('app',[
    {'state':'ephemeral (detached)','tasks':'1'},
    {'state':'stopped','tasks':'1'},
    {'state':'initializing','tasks':'0'},
    {'state':'stopped'},
])
def test_active_or_uncertain_app_fails_closed(app):
    with pytest.raises(RuntimeError,match='Active or uncertain'):
        launch.check_apps_idle([app])

def test_unresolved_scientific_hold_blocks_new_launch(tmp_path):
    launch.check_scientific_hold(tmp_path)
    hold=tmp_path/'CAMPAIGN_HOLD.json'
    for value in [{}, {'resolved':False}, {'resolved':'true'}]:
        hold.write_text(json.dumps(value))
        with pytest.raises(RuntimeError,match='scientific campaign hold'):
            launch.check_scientific_hold(tmp_path)
    hold.write_text(json.dumps({'resolved':True,'evidence':'review completed'}))
    launch.check_scientific_hold(tmp_path)
