"""Bounded fixed-target transport for the separately reviewed $200 amendment.

No provider import or network on module import. No CLI or implicit execution.
This is NOT independent acceptance or a training launcher. Callers must finish
source review before composing NativeRunner with the one-shot IO lifecycle.
Only own-volume metadata reads and exact amendment/backups are representable.
"""
from __future__ import annotations

from contextlib import contextmanager
import base64
import json
import os
from pathlib import Path
import selectors
import subprocess
import sys
import time

from campaigns.elva_20261127 import amend_budget_200_20261202 as amendment

b = amendment.b
REPO = amendment.REPO
PYTHON = REPO / '.conda-env/bin/python'
CLI = REPO / '.conda-env/bin/modal'
SDK = REPO / '.conda-env/lib/python3.11/site-packages/modal/__init__.py'
CLI_SHA = '0f6532678dd00d7a3b62f95a4866ff2fb5a89082769eeed7776fffe9db354efb'
SDK_SHA = 'dcbc84dccd1b967bd49236382d2a5c57498ac7d2c13f89ad3931825a4ed4356a'
PROFILE = 'elvayu20'
VOLUME = 'umd-fibroid-elva-runs'
ENVIRONMENT = 'main'
AUTH = amendment.OUT / 'budget_authorization_200_20261202.json'
MAX_STREAM = 4*1024*1024
CALL_SECONDS = 40
TOTAL_SECONDS = 420
FORBIDDEN_OVERRIDES = ('MODAL_TOKEN_ID','MODAL_TOKEN_SECRET','MODAL_CONFIG_PATH',
    'MODAL_SERVER_URL','MODAL_OAUTH_REFRESH_TOKEN','MODAL_OAUTH_CLIENT_ID',
    'MODAL_OAUTH_CLIENT_SECRET','MODAL_OAUTH_JWT_KEY')
TARGETS = (amendment.LEDGER, amendment.PREFIX+'_ledger_before.json',
           amendment.PREFIX+'_ledger_after.json')


# Fresh child is isolated from the host module cache. Actual SDK identity is
# checked before resolving the one fixed volume; no App/Function/GPU APIs exist.
SDK_SCRIPT = r'''
import asyncio, base64, hashlib, io, json, math, os, sys, time
from pathlib import Path
LIMIT=1048576
ROOT=Path('/Users/elvayu/cs230-fibroid-elva')
SDK=ROOT/'.conda-env/lib/python3.11/site-packages/modal/__init__.py'
AUTH=ROOT/'campaigns/elva_20261127/run_outputs/budget_authorization_200_20261202.json'
LEDGER='/elva_campaign_20261116/BUDGET_LEDGER_runtime.json'
PREFIX='/elva_campaign_20261127/20261202_user_total_200'
TARGETS=(LEDGER,PREFIX+'_ledger_before.json',PREFIX+'_ledger_after.json')
def sha(x): return hashlib.sha256(x).hexdigest()
def require(x,m):
    if not x: raise RuntimeError(m)
require(os.environ.get('MODAL_PROFILE')=='elvayu20','Own profile required')
require(not any(k in os.environ for k in ('MODAL_TOKEN_ID','MODAL_TOKEN_SECRET',
        'MODAL_CONFIG_PATH','MODAL_SERVER_URL','MODAL_OAUTH_REFRESH_TOKEN',
        'MODAL_OAUTH_CLIENT_ID','MODAL_OAUTH_CLIENT_SECRET','MODAL_OAUTH_JWT_KEY')),
        'No alternate credential/config/server override')
require(SDK.is_file() and not any(p.is_symlink() for p in (SDK,*SDK.parents)),'Canonical SDK required')
require(sha(SDK.read_bytes())=='dcbc84dccd1b967bd49236382d2a5c57498ac7d2c13f89ad3931825a4ed4356a','SDK bytes changed')
request_raw=sys.stdin.buffer.read(4194305)
require(0<len(request_raw)<=4194304,'Bounded request required')
request=json.loads(request_raw)
require(type(request) is dict,'Request object required')
operation=request.get('operation')
if operation=='observe':
    require(set(request)=={'operation'},'Fixed observation request required')
elif operation=='read':
    require(set(request)=={'operation','path'} and request['path'] in TARGETS,'Fixed read target required')
elif operation=='upload':
    require(set(request)=={'operation','force','files','candidate_sha256'}
            and type(request['force']) is bool and type(request['files']) is list,'Fixed upload schema required')
    expected=[LEDGER] if request['force'] else list(TARGETS[1:])
    require([x.get('path') for x in request['files']]==expected,'Exact upload target order required')
    data=[]
    for item in request['files']:
        require(type(item) is dict and set(item)=={'path','data_base64','sha256'},'Exact upload member required')
        raw=base64.b64decode(item['data_base64'],validate=True)
        require(0<len(raw)<=LIMIT and sha(raw)==item['sha256'],'Bounded upload hash required')
        data.append((item['path'],raw))
    require(AUTH.is_file() and not any(p.is_symlink() for p in (AUTH,*AUTH.parents)),'Canonical approval required')
    require(sha(AUTH.read_bytes())=='46b55ff141fa0f9e05515e61f513b09e5ef5c86f9838e6b4afb9691106847e9e','Exact approval required')
    candidate=data[-1][1]
    require(sha(candidate)==request['candidate_sha256'],'Exact candidate binding required')
    if not request['force']:
        require(sha(data[0][1])=='050d3b43a660d64eacd0bdc06837f853052641a265ae119f1f658360f5fef485','Trusted raw backup required')
    obj=json.loads(candidate)
    require(obj['authorized_total_usd']==200 and obj['operating_cap_usd']==190
            and obj['buffer_usd']==10 and obj['authorization_amendments'][-1]['id']=='20261202_user_total_200',
            'Fixed authorized amendment only')
    bindings={
      'budget_v2.py':'63ee29f57577be974b9440e8721793c71222e9d4a755c452c03044ab23597fe2',
      'budget_v3.py':'09f7f214a016e40c065c9bdb38cba80f7f0034b1bae983e6369b8ea876a3bc77',
      'budget_v4.py':'6b197eadb5054b836d1d2e8edce26249093b9a861b5807372940f0884541cb77'}
    for name,digest in bindings.items():
        path=ROOT/'campaigns/elva_20261127'/name
        require(path.is_file() and not any(p.is_symlink() for p in (path,*path.parents)),
                'Canonical adapter source required')
        require(sha(path.read_bytes())==digest,'Budget adapter source drift')
    sys.path.insert(0,str(ROOT))
    from campaigns.elva_20261127 import budget_v2,budget_v3,budget_v4
    for module in (budget_v2,budget_v3,budget_v4):
        require(Path(module.__file__)==ROOT/'campaigns/elva_20261127'/Path(module.__file__).name,
                'Actual adapter module origin mismatch')
else:
    raise RuntimeError('Unknown operation')
import modal
require(modal.__version__=='1.6.3' and Path(modal.__file__)==SDK,'Actual SDK identity required')
from modal.client import _Client
from modal.volume import _Volume
from modal_proto import api_pb2
from google.protobuf.empty_pb2 import Empty
def fresh(value):
    stamp=value['observed_unix']
    require(type(stamp) in (int,float) and math.isfinite(stamp)
            and 0<=time.time()-stamp<=30,'Fresh idle observation required before upload dispatch')
async def main():
    client=await _Client.from_env()
    identity=await client._stub.WorkspaceNameLookup(Empty(),retry=None,timeout=3)
    require(identity.username=='elvayu20','Authenticated own workspace required')
    async def observe():
        stamp=time.time()  # Start, not completion, so a slow response expires.
        response=await client._stub.AppList(api_pb2.AppListRequest(environment_name='main'),
                                            retry=None,timeout=10)
        apps=[];seen=set()
        for item in response.apps:
            require(type(item.app_id) is str and item.app_id.startswith('ap-')
                    and 8<len(item.app_id)<=100 and item.app_id not in seen
                    and all(c.isascii() and (c.isalnum() or c=='-') for c in item.app_id),
                    'Unique bounded app identity required')
            seen.add(item.app_id)
            require(item.state==api_pb2.APP_STATE_STOPPED
                    and type(item.n_running_tasks) is int and item.n_running_tasks==0,
                    'Active/unknown app refused')
            apps.append(dict(app_id=item.app_id,state='stopped',tasks=item.n_running_tasks))
        raw=json.dumps(apps,sort_keys=True,separators=(',',':'))
        require(len(raw.encode())<=LIMIT,'Bounded actual app response required')
        result=dict(profile='elvayu20',environment='main',workspace=identity.username,
            identity_method='WorkspaceNameLookup+AppList:same_client',command_succeeded=True,
            observed_unix=stamp,raw_apps_utf8=raw,raw_apps_sha256=sha(raw.encode()),apps=apps)
        fresh(result)
        return result
    if operation=='observe':
        sys.stdout.write(json.dumps(await observe(),sort_keys=True,allow_nan=False))
        return
    # The exact client authenticated above also owns every volume request.
    volume=_Volume.from_name('umd-fibroid-elva-runs',environment_name='main',client=client)
    async def read(path):
        parts=[];size=0
        async for chunk in volume.read_file(path):
            require(type(chunk) is bytes,'Actual bytes required')
            size+=len(chunk);require(size<=LIMIT,'Remote data exceeds bound');parts.append(chunk)
        result=b''.join(parts);require(result,'Empty remote data');return result
    if operation=='read':
        sys.stdout.buffer.write(await read(request['path']))
        return
    observation=await observe()
    actual_prior=await read(LEDGER)
    require(sha(actual_prior)=='050d3b43a660d64eacd0bdc06837f853052641a265ae119f1f658360f5fef485','Remote prior drift')
    actual_candidate=(json.dumps(budget_v4.amendment(actual_prior,AUTH.read_bytes()),
                      ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    require(candidate==actual_candidate,'Actual trusted-history amendment bytes mismatch')
    fresh(observation)
    async with volume.batch_upload(force=request['force']) as batch:
        fresh(observation)  # Lazy SDK hydration must not consume the window.
        for path,raw in data: batch.put_file(io.BytesIO(raw),path)
        fresh(observation)  # Final host-controlled boundary before SDK __aexit__ upload.
    # SDK may retry its RPC internally. Host never retries/re-enters this child;
    # timeout/response loss remains an uncertain outcome requiring reconciliation.
    sys.stdout.write(json.dumps(dict(status='upload_returned_readback_still_required',
        mutation_observation=observation,candidate_sha256=sha(candidate)),sort_keys=True,allow_nan=False))
asyncio.run(main())
sys.stdout.flush()
'''


def request_bytes(value):
    raw = amendment.encoded(value)
    b.require(0 < len(raw) <= MAX_STREAM, 'Bounded request required')
    return raw


def canonical_file(path, expected):
    b.require(path.is_file() and not any(p.is_symlink() for p in (path, *path.parents)),
              'Canonical reviewed file required')
    b.require(b.digest(path.read_bytes()) == expected, 'Reviewed local dependency drift')


class NativeRunner:
    """Fixed transport runner; caller must review before invoking real commands.

    Streams stdin/stdout/stderr concurrently with strict byte/time bounds.
    Does not retry child failures or timeouts; a write timeout is ambiguous.
    """
    def run(self, argv, payload=b'', *, timeout=CALL_SECONDS, limit=MAX_STREAM):
        b.require(type(payload) is bytes and len(payload) <= MAX_STREAM, 'Bounded input bytes required')
        b.require(0 < timeout <= CALL_SECONDS and 0 < limit <= MAX_STREAM, 'Bounded child resource limits required')
        b.require(os.environ.get('MODAL_PROFILE') == PROFILE, 'Explicit own profile required')
        b.require(not any(k in os.environ for k in FORBIDDEN_OVERRIDES),
                  'Alternate credential/config override refused')
        canonical_file(CLI, CLI_SHA); canonical_file(SDK, SDK_SHA)
        allowed = (profile_command(), sdk_command(), branch_command())
        b.require(argv in allowed, 'Fixed command allowlist required')
        return stream_process(argv, payload, timeout=timeout, limit=limit)


def stream_process(argv, payload, *, timeout, limit):
    """Low-level pipe loop. NativeRunner restricts argv; local tests use inert children."""
    started=time.monotonic(); outputs={'stdout':bytearray(),'stderr':bytearray()}; offset=0
    process=subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, cwd=REPO, shell=False)
    selector=selectors.DefaultSelector()
    try:
        for name,stream in (('stdout',process.stdout),('stderr',process.stderr)):
            os.set_blocking(stream.fileno(),False);selector.register(stream,selectors.EVENT_READ,name)
        if payload:
            os.set_blocking(process.stdin.fileno(),False)
            selector.register(process.stdin,selectors.EVENT_WRITE,'stdin')
        else:
            process.stdin.close()
        while selector.get_map():
            b.require(time.monotonic()-started < timeout,'Bounded transport timed out; reconcile without retry')
            for key,_ in selector.select(timeout=.05):
                if key.data=='stdin':
                    count=os.write(key.fileobj.fileno(),payload[offset:offset+65536]);offset+=count
                    if offset==len(payload): selector.unregister(key.fileobj);key.fileobj.close()
                else:
                    chunk=os.read(key.fileobj.fileno(),65536)
                    if not chunk: selector.unregister(key.fileobj);continue
                    outputs[key.data].extend(chunk)
                    b.require(len(outputs[key.data])<=limit,'Bounded transport output exceeded limit')
        status=process.wait(timeout=max(.01,timeout-(time.monotonic()-started)))
        return dict(argv=list(argv), exit_code=status, stdout=bytes(outputs['stdout']),
                    stderr=bytes(outputs['stderr']), observed_unix=time.time())
    finally:
        primary=sys.exc_info()[1]
        cleanup=[]
        if process.poll() is None:
            try: process.kill()
            except BaseException as error: cleanup.append(error)
            try: process.wait(timeout=5)
            except BaseException as error: cleanup.append(error)
        try: selector.close()
        except BaseException as error: cleanup.append(error)
        for stream in (process.stdin,process.stdout,process.stderr):
            try: stream.close()
            except BaseException as error: cleanup.append(error)
        if cleanup:
            detail='Secondary transport cleanup errors: '+','.join(type(e).__name__ for e in cleanup)
            if primary is not None: primary.add_note(detail)
            else: raise RuntimeError(detail) from cleanup[0]


def profile_command(): return [str(CLI),'profile','current']
def apps_command(): return [str(CLI),'app','list','--json','--env',ENVIRONMENT]
def branch_command(): return ['git','branch','--show-current']
def sdk_command(): return [str(PYTHON),'-I','-B','-c',SDK_SCRIPT]


class Transport:
    """Fixed volume/observer composition; injected runner is explicit, never default."""
    def __init__(self, runner, *, prior_bytes, authorization_bytes):
        self.candidate=amendment.encoded(b.amendment(prior_bytes,authorization_bytes))
        self.prior=prior_bytes
        self.runner=runner
        self.started=time.monotonic()
        self.calls=[]

    def _call(self, argv, payload=b''):
        remaining=TOTAL_SECONDS-(time.monotonic()-self.started)
        b.require(remaining>0,'Overall amendment transport deadline; no retry')
        result=self.runner.run(argv,payload,timeout=min(CALL_SECONDS,remaining),limit=MAX_STREAM)
        self.calls.append(result)
        b.require(type(result) is dict and result.get('argv')==argv
                  and type(result.get('exit_code')) is int and result['exit_code']==0,
                  'Exact successful command result required; reconcile without retry')
        b.require(type(result.get('stdout')) is bytes and 0<len(result['stdout'])<=MAX_STREAM
                  and type(result.get('stderr')) is bytes and len(result['stderr'])<=MAX_STREAM,
                  'Actual bounded transport bytes required')
        stamp=result.get('observed_unix')
        b.require(type(stamp) in (int,float) and 0<=time.time()-stamp<=30,'Fresh actual command result required')
        return result

    def observe(self):
        b.require(self._call(branch_command())['stdout'].strip()==b'elva/cs230-uterine-fibroid',
                  'Own checkout branch required')
        b.require(self._call(profile_command())['stdout'].strip()==PROFILE.encode(),'Own profile required')
        raw=self._call(sdk_command(),request_bytes(dict(operation='observe')))['stdout']
        # A profile change between calls is not accepted as own-account evidence.
        b.require(self._call(profile_command())['stdout'].strip()==PROFILE.encode(),'Own profile after apps required')
        return amendment.idle(json.loads(raw),time.time())

    def read_file(self,path):
        b.require(path in TARGETS,'Fixed own-volume read target required')
        result=self._call(sdk_command(),request_bytes(dict(operation='read',path=path)))
        b.require(len(result['stdout'])<=amendment.LIMIT,'Ledger byte limit')
        yield result['stdout']

    @contextmanager
    def batch_upload(self,force):
        b.require(type(force) is bool,'Exact upload mode required')
        items=[]
        expected=[(amendment.LEDGER,self.candidate)] if force else [
            (TARGETS[1],self.prior),(TARGETS[2],self.candidate)]
        class Batch:
            def put_file(_, stream, path):
                raw=stream.read(amendment.LIMIT+1)
                b.require(len(items)<len(expected) and (path,raw)==expected[len(items)],
                          'Exact ordered trusted amendment bytes required')
                items.append(dict(path=path,data_base64=base64.b64encode(raw).decode(),sha256=b.digest(raw)))
        yield Batch()
        b.require(len(items)==len(expected),'Complete exact batch required')
        result=self._call(sdk_command(),request_bytes(dict(operation='upload',force=force,files=items,
            candidate_sha256=b.digest(self.candidate))))
        ack=json.loads(result['stdout'])
        b.require(type(ack) is dict and set(ack)=={'status','mutation_observation','candidate_sha256'}
                  and ack['status']=='upload_returned_readback_still_required'
                  and ack['candidate_sha256']==b.digest(self.candidate),
                  'Upload response unknown; actual ledger readback still required')
        # Do not reclassify a completed upload as unsubmitted if its response is
        # slow. Validate the child proof at its observation time; raw reply and
        # receipt are retained, and the independent exact-byte readback follows.
        observation=ack['mutation_observation']
        amendment.idle(observation,observation.get('observed_unix'))
