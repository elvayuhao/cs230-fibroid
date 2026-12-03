"""Strict platform-matched initialization provenance; never weaken arm parity."""
from campaigns.elva_20261127.efficiency_runner import parameter_digest


def validate_reference(init, proof, review, launch):
    r=proof.get('reference',{})
    valid=(proof.get('status')=='fresh_cpu_reference_verified'
           and proof.get('command_exit_code')==0
           and proof.get('app_id')==launch['app_id']
           and proof.get('function_call_id')==launch['function_call_id']
           and isinstance(proof.get('container_id'),str) and proof['container_id'].startswith('ta-')
           and r.get('check')=='fresh_random_initialization_reference_no_data_no_optimizer'
           and r.get('seed')==0 and r.get('cuda_initialized') is False
           and r.get('source_sha256')==review['training_source_sha256']
           and r.get('runner_sha256')==review['runner_files']['efficiency_runner.py']
           and r.get('environment',{}).get('machine')=='x86_64'
           and r.get('environment',{}).get('torch')=='2.5.1+cu124'
           and init.get('pretrained') is False and init.get('seed')==0
           and init.get('sha256')==r.get('model_sha256')==parameter_digest(init['model']))
    if not valid:raise AssertionError('Platform-bound independent random initialization reference failed')
    return r['model_sha256']
