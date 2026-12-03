"""Distinct metadata-probe host: immutable gates, fresh reads, durable one-shot IDs.

Import/prepare never loads a provider SDK. submit is the REAL entry and requires
complete externally hash-bound evidence; it has no approval/skip/unlock switch.
exercise_synthetic uses a separately typed inert backend and labels every receipt
synthetic. No host path writes the remote ledger. Not launch-approved by existence.
"""
from __future__ import annotations

import argparse
import asyncio
import gzip
import hashlib
import importlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import selectors
import shutil
import subprocess
import sys
import tarfile
import time
import uuid
import xml.etree.ElementTree as ET

from campaigns.elva_20261127 import dropout_runtime_probe_package as package
from campaigns.elva_20261127 import dropout_runtime_probe_worker as worker
from campaigns.elva_20261127 import dropout_runtime_probe_wrapper as wrapper

REPO = Path('/Users/elvayu/cs230-fibroid-elva')
OUT = REPO/'campaigns/elva_20261127/run_outputs'
ATTEMPT = OUT/'dropout_runtime_probe_v1_host_attempt'
HOST_REL = 'campaigns/elva_20261127/dropout_runtime_probe_host.py'
TEST_REL = 'tests/test_dropout_runtime_probe_host.py'
WRAPPER_SHA = 'ce6a7cc941ff65f81b0b2b2044a5a2b984e73620f5af472fe6129260c38e0b0c'
SDK_VERSION = '1.6.3'
BRANCH = 'elva/cs230-uterine-fibroid'
PROFILE = 'elvayu20'
ENVIRONMENT = 'main'
LEDGER_REL = '/elva_campaign_20261116/BUDGET_LEDGER_runtime.json'
PARENT_REL = '/elva_campaign_20261127'
OBSERVATION_SECONDS = 120
MAX_READ = 4*1024**2
SERVER_URL = 'https://api.modal.com,https://api.modal2.com'
FROZEN_REVIEW_REL = 'campaigns/elva_20261127/run_outputs/ordinary_dropout_v1_source_review_20261202.json'
FROZEN_REVIEW_SHA = 'e0a8a7e2e99a00ac714aa473e5fc1336460fc9063134482c1f38ebc44b1f80f6'


def require(ok, message):
    if not ok: raise ValueError(message)


def raw_json(value):
    return (json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()


def local_file(path,limit=MAX_READ):
    path=worker.canonical(Path(path))
    require(path.is_relative_to(REPO), 'Local evidence must remain in own checkout')
    return worker.read(path,limit)


def source_values(root):
    root=worker.canonical(Path(root))
    expected={**package.FILES,**worker.FIXED_EXTRA,worker.WORKER_REL:wrapper.WORKER_SHA}
    values={n:worker.read(root/n) for n in expected}
    require(len(expected)==49 and all(worker.sha(values[n])==digest for n,digest in expected.items()),'Fixed49source bytes changed')
    require(sum(map(len,values.values()))<=MAX_READ,'Source closure too large')
    return values


def exact_tree(root,names):
    root=worker.canonical(root)
    directories={str(p) for name in names for p in Path(name).parents if str(p)!='.'}
    found=set()
    for path in root.rglob('*'):
        require(not path.is_symlink(),'Staged alias refused')
        rel=path.relative_to(root).as_posix()
        if path.is_file(): found.add(rel)
        else: require(path.is_dir() and rel in directories,'Unexpected staged directory/type')
    require(found==set(names),'Exact staged closure required')


def archive_matches(raw,values):
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream: plain=stream.read(2*MAX_READ+1)
    require(len(plain)<=2*MAX_READ,'Expanded archive too large')
    found=set()
    with tarfile.open(fileobj=io.BytesIO(plain),mode='r:') as tar:
        for member in tar:
            require(member.name in values and member.name not in found
                    and member.isfile() and member.size==len(values[member.name]),'Archive member/closure mismatch')
            require(tar.extractfile(member).read()==values[member.name],'Archive actual bytes mismatch')
            found.add(member.name)
    require(found==set(values),'Incomplete archive')


def prepare(destination):
    """Small offline immutable candidates; NEVER makes a launch/source review."""
    destination=Path(destination)
    require(destination.is_absolute() and destination.parent==OUT,'Fresh own-output direct child required')
    worker.canonical(OUT)
    require(not destination.exists() and not destination.is_symlink(),'Preparation identity already exists')
    require(shutil.disk_usage(REPO).free>=5*1024**3+16*1024**2,'Retain5GiB free')
    values=source_values(REPO)
    control={wrapper.WRAPPER_REL:local_file(REPO/wrapper.WRAPPER_REL)}
    require(worker.sha(next(iter(control.values())))==WRAPPER_SHA,'Recorded wrapper changed')
    host={n:local_file(REPO/n) for n in (HOST_REL,TEST_REL)}
    destination.mkdir()
    for directory,data in (('source',values),('control',control)):
        for name,raw in data.items():
            path=destination/directory/name; path.parent.mkdir(parents=True,exist_ok=True)
            wrapper.write_bytes_new(path,raw)
        exact_tree(destination/directory,data)
    digests={}
    for label,data in (('worker',values),('control',control),('host',host)):
        raw=package.archive_bytes(data)
        wrapper.write_bytes_new(destination/(label+'-source.tar.gz'),raw)
        archive_matches(worker.read(destination/(label+'-source.tar.gz')),data)
        digests[label]=worker.sha(raw)
    manifest=dict(schema='metadata_probe_host_preparation_v1',status='PREPARATION_ONLY',
        source_count=49,control_count=1,host_count=2,archive_sha256=digests,
        source_files={n:worker.sha(v) for n,v in values.items()},
        control_files={n:worker.sha(v) for n,v in control.items()},
        host_files={n:worker.sha(v) for n,v in host.items()},
        launch_approval=False,paid_job_submitted=False)
    wrapper.write_bytes_new(destination/'PREPARATION_ONLY.json',raw_json(manifest))
    require(source_values(REPO)==values and all(local_file(REPO/n)==v for n,v in {**host,**control}.items()),
            'Checkout changed during offline preparation')
    return manifest


def test_file_map():
    return {p.relative_to(REPO).as_posix():worker.sha(local_file(p))
            for p in sorted((REPO/'tests').rglob('*.py'))}


def validate_candidate(preparation,launch_review_path,expected_sha):
    """Actual bytes before remote observation, attempt or SDK activity."""
    root=worker.canonical(Path(preparation)); worker.canonical(OUT)
    require(root.parent==OUT,'Preparation must be a direct own-output child')
    review_raw=local_file(launch_review_path,65536)
    require(worker.valid_sha(expected_sha) and worker.sha(review_raw)==expected_sha,'External launch review SHA required')
    review=json.loads(review_raw)
    require(set(review)=={'schema','execution','job','status','files','sdk_binding'},'Exact launch review fields required')
    require(review['schema']=='metadata_probe_launch_review_v1' and review['execution']==worker.NAME
            and review['job']==worker.JOB and review['status']=='reviewed_for_one_metadata_dispatch',
            'New diagnostic launch review required')
    names={'worker-source.tar.gz','control-source.tar.gz','host-source.tar.gz','worker-review.json',
           'control-review.json','source-review.json','full-tests.xml','PREPARATION_ONLY.json'}
    require(set(review['files'])==names and all(worker.valid_sha(h) for h in review['files'].values()),
            'Complete exact launch evidence map required')
    raw={n:local_file(root/n) for n in names}
    require(all(worker.sha(raw[n])==h for n,h in review['files'].items()),'Launch evidence bytes changed')
    values=source_values(root/'source'); exact_tree(root/'source',values)
    require(source_values(REPO)==values,'Checkout/staged scientific bytes differ')
    controls={wrapper.WRAPPER_REL:local_file(root/'control'/wrapper.WRAPPER_REL)}
    exact_tree(root/'control',controls)
    require(worker.sha(controls[wrapper.WRAPPER_REL])==WRAPPER_SHA
            and controls[wrapper.WRAPPER_REL]==local_file(REPO/wrapper.WRAPPER_REL),'Frozen wrapper mismatch')
    hosts={n:local_file(REPO/n) for n in (HOST_REL,TEST_REL)}
    for label,data in (('worker',values),('control',controls),('host',hosts)):
        archive_matches(raw[label+'-source.tar.gz'],data)
    manifest=json.loads(raw['PREPARATION_ONLY.json'])
    require(manifest.get('status')=='PREPARATION_ONLY' and manifest.get('launch_approval') is False,
            'Preparation marker must stay honest')
    for key,data in (('source_files',values),('control_files',controls),('host_files',hosts)):
        require(manifest.get(key)=={n:worker.sha(v) for n,v in data.items()},'Preparation source map drift')
    for label in ('worker','control','host'):
        require(manifest.get('archive_sha256',{}).get(label)==worker.sha(raw[label+'-source.tar.gz']),
                'Preparation archive digest drift')
    scientific=worker.verify_review(raw['worker-review.json'],review['files']['worker-review.json'])
    require(scientific['source_files']=={n:worker.sha(v) for n,v in values.items()}
            and scientific['source_archive_sha256']==review['files']['worker-source.tar.gz'],
            'Worker review actual source mismatch')
    control=json.loads(raw['control-review.json'])
    expected_control=dict(schema='dropout_metadata_probe_control_review_v1',execution=worker.NAME,job=worker.JOB,
        worker_review_sha256=worker.sha(raw['worker-review.json']),source_archive_sha256=worker.sha(raw['worker-source.tar.gz']),
        wrapper_sha256=WRAPPER_SHA,full_test_report_sha256=worker.sha(raw['full-tests.xml']),
        source_review_sha256=worker.sha(raw['source-review.json']))
    require(control==expected_control,'Control review binding mismatch')
    require(scientific['full_test_report_sha256']==worker.sha(raw['full-tests.xml'])
            and scientific['source_review_sha256']==worker.sha(raw['source-review.json']),
            'Scientific review evidence mismatch')
    source_review=json.loads(raw['source-review.json'])
    require(set(source_review)=={'schema','status','execution','source_files','test_files','full_suite_command',
                                'full_test_report_sha256','frozen_failed_review_sha256'},'Exact source review required')
    require(source_review['schema']=='metadata_probe_source_review_v1'
            and source_review['status']=='review_passed' and source_review['execution']==worker.NAME,
            'Completed diagnostic source review required')
    require(source_review['source_files']=={n:worker.sha(v) for n,v in {**values,**controls,HOST_REL:hosts[HOST_REL]}.items()},
            'Actual complete source review closure required')
    require(source_review['test_files']==test_file_map(),'All current repository test bytes must be reviewed')
    require(source_review['full_suite_command']==['.conda-env/bin/python','-m','pytest','tests']
            and source_review['full_test_report_sha256']==worker.sha(raw['full-tests.xml']),
            'Actual full repository test binding required')
    tree=ET.fromstring(raw['full-tests.xml']); suites=list(tree.iter('testsuite')); cases=list(tree.iter('testcase'))
    require(suites and len(cases)>=2144 and len(cases)==scientific['tests_passed'],
            'Full repository report count incomplete')
    require(sum(int(s.attrib.get('tests','-1')) for s in suites)==len(cases)
            and all(int(s.attrib.get(k,'-1'))==0 for s in suites for k in ('failures','errors','skipped'))
            and not any(x.tag in ('failure','error','skipped') for t in cases for x in t),
            'Full report contains failed/skipped/unaccounted cases')
    require(len({(t.get('classname'),t.get('name')) for t in cases})==len(cases),'Duplicate JUnit cases refused')
    frozen_raw=local_file(REPO/FROZEN_REVIEW_REL)
    require(worker.sha(frozen_raw)==FROZEN_REVIEW_SHA
            and source_review['frozen_failed_review_sha256']==FROZEN_REVIEW_SHA,'Frozen failed review changed')
    frozen=json.loads(frozen_raw)['source_and_test_files_after']
    require(len(frozen)==188 and all(worker.sha(local_file(REPO/n))==h for n,h in frozen.items()),
            'Frozen failed execution files changed')
    binding=review['sdk_binding']
    require(set(binding)=={'version','origin','origin_sha256','cli_sha256'} and binding['version']==SDK_VERSION
            and worker.valid_sha(binding['origin_sha256']) and worker.valid_sha(binding['cli_sha256']),
            'Reviewed SDK/CLI binding required')
    require(worker.sha(local_file(REPO/'.conda-env/bin/modal'))==binding['cli_sha256'],
            'Actual read-only CLI bytes changed')
    require(Path(binding['origin'])==REPO/'.conda-env/lib/python3.11/site-packages/modal/__init__.py'
            and worker.sha(local_file(Path(binding['origin'])))==binding['origin_sha256'],
            'Actual read-only SDK origin/bytes changed')
    exact_tree(root,{**{'source/'+n:v for n,v in values.items()},
                     **{'control/'+n:v for n,v in controls.items()},**{n:b'' for n in names}})
    return dict(root=root,launch_review_raw=review_raw,launch_review_sha=expected_sha,review=review,
                raw=raw,scientific=scientific,control=control,values=values,hosts=hosts)


def bounded_command(argv,*,timeout=40,limit=MAX_READ):
    """Read-only fixed commands; stream limits enforced before buffering grows."""
    started=time.monotonic(); observed=time.time(); out={}; process=subprocess.Popen(argv,stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,stdin=subprocess.DEVNULL,cwd=str(REPO),shell=False)
    selector=selectors.DefaultSelector()
    primary=None
    try:
        for name,stream in (('stdout',process.stdout),('stderr',process.stderr)):
            selector.register(stream,selectors.EVENT_READ,name); out[name]=bytearray()
        while selector.get_map():
            require(time.monotonic()-started<timeout,'Read-only command timed out')
            for key,_ in selector.select(timeout=min(.1,timeout)):
                chunk=os.read(key.fileobj.fileno(),65536)
                if not chunk: selector.unregister(key.fileobj); continue
                out[key.data].extend(chunk)
                require(len(out[key.data])<=limit,'Read-only command output exceeded bound')
        code=process.wait(timeout=max(.01,timeout-(time.monotonic()-started)))
        return dict(argv=list(argv),exit_code=code,stdout=bytes(out['stdout']).decode('utf-8'),
                    stderr=bytes(out['stderr']).decode('utf-8'),observed_unix=observed)
    except BaseException as exc:
        primary=exc
        raise
    finally:
        errors=[]
        try:
            if process.poll() is None:
                process.kill(); process.wait(timeout=5)
        except BaseException as exc: errors.append(exc)
        for close in (selector.close,process.stdout.close,process.stderr.close):
            try: close()
            except BaseException as exc: errors.append(exc)
        if errors:
            target=primary or errors.pop(0)
            for exc in errors: target.add_note('Secondary read-only cleanup error: '+repr(exc)[:1000])
            if primary is None: raise target


def native_environment():
    # Reject presence, including empty values. Fail closed for future SDK keys,
    # credential/header/config/server overrides and remote/container auth mode.
    require(not any(k.startswith('MODAL_') and k not in ('MODAL_PROFILE','MODAL_ENVIRONMENT')
                    for k in os.environ), 'Alternate Modal environment override refused')
    require(os.environ.get('MODAL_PROFILE')==PROFILE
            and os.environ.get('MODAL_ENVIRONMENT',ENVIRONMENT)==ENVIRONMENT,
            'Explicit process-local own profile/main environment required')


def observation_operations():
    """Source-bound SDK operations, not CLI argv or fabricated CLI outputs."""
    return dict(profile=['WorkspaceNameLookup'],
        apps=['WorkspaceNameLookup','AppList',ENVIRONMENT],
        ledger=['WorkspaceNameLookup','Volume.read_file',wrapper.OUTPUT_NAME,ENVIRONMENT,LEDGER_REL],
        inventory=['WorkspaceNameLookup','Volume.iterdir',wrapper.OUTPUT_NAME,ENVIRONMENT,PARENT_REL,False])


class NativeSession:
    """One authenticated SDK client, on its SDK synchronizer loop, throughout.

    No SDK imports on construction. The initial read-only observation loads the
    reviewed SDK after all byte gates; the SAME client is then supplied to run.
    No asyncio.run-created client is moved to another/closed event loop.
    """
    def __init__(self,ctx): self.ctx=ctx; self.client=None; self.sdk=None

    def check_config(self):
        native_environment()
        require(not self.config.get('override_headers'), 'Resolved authentication headers override refused')
        require(self.config.get('server_url')==SERVER_URL, 'Resolved provider server override refused')

    async def authenticate(self,client=None):
        self.check_config()
        if client is None: client=await self.client_type.from_env()
        identity=await client._stub.WorkspaceNameLookup(self.Empty(),retry=None,timeout=3)
        require(identity.username==PROFILE,'Authenticated own workspace required')
        return client

    def connect(self):
        native_environment()
        if self.client is not None:
            self.check_config()
            return
        verify_native_origins()
        require(not any(n=='modal' or n.startswith('modal.') for n in sys.modules),
                'Fresh host SDK process required')
        binding=self.ctx['review']['sdk_binding']
        distribution=importlib.metadata.distribution('modal')
        origin=Path(distribution.locate_file('modal/__init__.py'))
        require(distribution.version==SDK_VERSION and str(origin)==binding['origin']
                and worker.sha(local_file(origin))==binding['origin_sha256'],'Installed SDK drift')
        sdk=importlib.import_module('modal')
        require(Path(sdk.__file__)==origin and sdk.__version__==SDK_VERSION,'Actual SDK origin/version mismatch')
        from modal.client import _Client
        from modal.volume import _Volume
        from modal.config import config
        from modal._utils.async_utils import synchronizer
        from modal_proto import api_pb2
        from google.protobuf.empty_pb2 import Empty
        self.sdk=sdk; self.client_type=_Client; self.volume_type=_Volume
        self.config=config; self.api=api_pb2; self.Empty=Empty
        self.check_config()  # before any client/credential/network operation
        # Installed synchronicity accepts function objects, not bound methods.
        # Keep client explicit so the SDK converts public Client back to _Client.
        async def auth(client=None):
            return await asyncio.wait_for(self.authenticate(client),timeout=40)
        async def read(client,kind):
            return await self.read_async(client,kind)
        self.blocking_auth=synchronizer.create_blocking(auth)
        self.blocking_read=synchronizer.create_blocking(read)
        self.client=self.blocking_auth()

    async def read_async(self,client,kind):
        started=time.time()  # response time cannot refresh a stale request
        async def operation():
            await self.authenticate(client)
            if kind=='profile': return PROFILE+'\n'
            if kind=='apps':
                response=await client._stub.AppList(self.api.AppListRequest(environment_name=ENVIRONMENT),
                                                     retry=None,timeout=10)
                result=[]; size=0
                for item in response.apps:
                    row=dict(app_id=item.app_id,
                        state='stopped' if item.state==self.api.APP_STATE_STOPPED else 'active_or_unknown',
                        tasks=item.n_running_tasks)
                    size+=len(raw_json(row)); require(size<=MAX_READ,'App response exceeds bound')
                    result.append(row)
                return json.dumps(result,sort_keys=True,allow_nan=False)
            volume=self.volume_type.from_name(wrapper.OUTPUT_NAME,environment_name=ENVIRONMENT,
                                               client=client,create_if_missing=False)
            if kind=='ledger':
                chunks=[]; size=0
                async for chunk in volume.read_file(LEDGER_REL):
                    require(type(chunk) is bytes,'Actual raw ledger bytes required')
                    size+=len(chunk); require(size<=MAX_READ,'Ledger read exceeds4MiB'); chunks.append(chunk)
                return b''.join(chunks).decode('utf-8')
            require(kind=='inventory','Fixed metadata operation required')
            result=[]; size=0
            async for entry in volume.iterdir(PARENT_REL,recursive=False):
                types={1:'file',2:'dir',3:'link',4:'fifo',5:'socket'}
                require(entry.type in types,'Unknown volume entry type')
                row=dict(filename=entry.path,type=types[entry.type],size=entry.size)
                size+=len(raw_json(row)); require(size<=MAX_READ,'Inventory exceeds bound')
                result.append(row)
            return json.dumps(result,sort_keys=True,allow_nan=False)
        raw=await asyncio.wait_for(operation(),timeout=40)
        require(len(raw.encode())<=MAX_READ and 0<=time.time()-started<=40,'Bounded fresh SDK read required')
        return dict(operation=observation_operations()[kind],exit_code=0,stdout=raw,stderr='',
                    observed_unix=started,workspace=PROFILE,identity_method='WorkspaceNameLookup:same_client')

    def read(self,kind):
        self.connect(); self.check_config()
        return self.blocking_read(self.client,kind)

    def reauthenticate(self):
        self.connect(); self.blocking_auth(self.client)


class NativeObserver:
    def __init__(self,session=None): self.session=session
    def collect(self):
        native_environment()
        require(type(self.session) is NativeSession,'Shared native client session required')
        result={}; record=OUT/('runtime_probe_readonly_observation_'+uuid.uuid4().hex+'.json')
        try:
            for key in observation_operations(): result[key]=self.session.read(key)
            result['profile_after']=self.session.read('profile')
        except BaseException as original:
            try:
                receipt(record,dict(schema='metadata_probe_readonly_observer_v1',status='read_failed',
                    observations=result,type=type(original).__name__,error=str(original)[:2000],
                    paid_job_submitted=False,ledger_written=False,runtime_gpu_observed=False))
            except BaseException as secondary:
                original.add_note('Secondary observation preservation error: '+repr(secondary)[:1000])
            raise
        receipt(record,dict(schema='metadata_probe_readonly_observer_v1',status='raw_unvalidated',
            observations=result,paid_job_submitted=False,ledger_written=False,runtime_gpu_observed=False))
        return result


class SyntheticObserver:
    """Explicit inert test boundary; never accepted by submit()."""
    def collect(self): raise NotImplementedError


def validate_observation(value,*,now,owned_app=None):
    require(set(value)=={'profile','apps','ledger','inventory','profile_after'},'Complete remote observations required')
    for key,item in value.items():
        operation=observation_operations()['profile' if key=='profile_after' else key]
        require(type(item) is dict and item.get('operation')==operation and type(item.get('exit_code')) is int
                and item['exit_code']==0 and item.get('workspace')==PROFILE
                and item.get('identity_method')=='WorkspaceNameLookup:same_client',
                'Authenticated same-client operation provenance/success required')
        require(type(item.get('stdout')) is str and item['stdout'].strip()
                and len(item['stdout'].encode())<=MAX_READ and type(item.get('stderr')) is str
                and len(item['stderr'].encode())<=MAX_READ,'Bounded nonblank raw output required')
        stamp=item.get('observed_unix')
        require(type(stamp) in (int,float) and 0<=now-stamp<=OBSERVATION_SECONDS,'Fresh observations required')
    require(value['profile']['stdout'].strip()==PROFILE and value['profile_after']['stdout'].strip()==PROFILE,
            'Own Modal profile required')
    apps=json.loads(value['apps']['stdout']); require(type(apps) is list,'Actual app array required')
    seen=set()
    for row in apps:
        require(type(row) is dict and all(k in row for k in ('app_id','state','tasks')),'Complete app rows required')
        app_id=row['app_id']; require(valid_id(app_id,'ap-') and app_id not in seen,'Unique valid app ID required')
        seen.add(app_id)
        require(type(row['state']) is str and str(row['tasks']).isdigit(),'Explicit app state/task count required')
        if app_id!=owned_app:
            require(row['state'].lower()=='stopped' and str(row['tasks'])=='0','Foreign active/unknown app blocks dispatch')
        else:
            require(str(row['tasks'])=='0','Owned app already has tasks before one-shot dispatch')
    ledger_raw=value['ledger']['stdout'].encode()
    wrapper.preflight_ledger(ledger_raw)
    listing=json.loads(value['inventory']['stdout']); require(type(listing) is list,'Successful directory array required')
    found=set()
    for row in listing:
        require(type(row) is dict and all(k in row for k in ('filename','type','size')),'Complete directory rows required')
        path=row['filename']; require(type(path) is str and not any(x in path for x in ('\\','..','\0','://')),
                                      'Canonical output listing path required')
        path=path.lstrip('/')
        require(path.startswith(PARENT_REL.lstrip('/')+'/') and '/' not in path[len(PARENT_REL):],
                'Exact direct child inventory required')
        require(path not in found,'Duplicate inventory entries refused'); found.add(path)
        require(row['type'] in ('dir','file','link','fifo','socket'),'Unknown directory entry type')
        require(type(row['size']) is int and row['size']>=0,'Directory size required')
    for name in (worker.NAME,worker.NAME+'_control'):
        require(PARENT_REL.lstrip('/')+'/'+name not in found,'Diagnostic output identity already exists')
    return worker.sha(ledger_raw)


def valid_id(value,prefix):
    return type(value) is str and value.startswith(prefix) and 8<len(value)<=100 \
        and all(c.isascii() and (c.isalnum() or c=='-') for c in value)


class NativeBackend:
    def __init__(self,session=None): self.session=session
    def build(self,ctx):
        native_environment()
        require(type(self.session) is NativeSession and self.session.ctx is ctx,'Shared reviewed native session required')
        self.session.reauthenticate()
        self.app,self.function=wrapper.build_app(self.session.sdk,ctx['root']/'source',
            ctx['root']/'control'/wrapper.WRAPPER_REL,ctx['scientific'],ctx['control'])
    def context(self):
        self.session.reauthenticate()
        return self.app.run(client=self.session.client,detach=True,interactive=False,environment_name=ENVIRONMENT)
    def app_id(self): return self.app.app_id
    def spawn(self,ctx):
        # Fresh same-client prespawn observations were durably checked by the
        # host. Do not add a network round-trip that could expire that evidence.
        self.session.check_config()
        return self.function.spawn(ctx['raw']['control-review.json'],
            ctx['review']['files']['control-review.json'],ctx['raw']['worker-review.json'],ctx['raw']['worker-source.tar.gz'])


class SyntheticBackend:
    """Typed inert boundary for tests; no default live loader or subclass unlock."""
    def build(self,ctx): raise NotImplementedError
    def context(self): raise NotImplementedError
    def app_id(self): raise NotImplementedError
    def spawn(self,ctx): raise NotImplementedError


def verify_native_origins():
    expected={worker:worker.WORKER_REL,wrapper:wrapper.WRAPPER_REL,package:worker.PACKAGE_REL,
              wrapper.budget:'campaigns/elva_20261127/budget_v4.py',
              wrapper.budget.v3:'campaigns/elva_20261127/budget_v3.py',
              wrapper.budget.v3.v2:'campaigns/elva_20261127/budget_v2.py'}
    require(Path(__file__).absolute()==REPO/HOST_REL,'Fixed own host source required')
    for module,name in expected.items():
        require(Path(module.__file__).absolute()==REPO/name,
                'Host dependency origin escaped own checkout')


def receipt(path,value):
    return wrapper.write_bytes_new(path,raw_json(value))


class OwnedAttempt:
    """Exclusive local claim; all observed inode/byte identities remain owned."""
    def __init__(self):
        worker.canonical(OUT)
        self.parent_identity=self.identity(OUT)
        require(ATTEMPT.parent==OUT and not ATTEMPT.exists() and not ATTEMPT.is_symlink(),
                'Host identity already claimed; never retry')
        ATTEMPT.mkdir()
        self.directory_identity=self.identity(ATTEMPT)
        self.records={}
        wrapper.sync_dir(OUT)  # Persist the directory entry BEFORE any provider build.
        self.verify()

    @staticmethod
    def identity(path):
        worker.canonical(path)
        stat=path.stat()
        return (stat.st_dev,stat.st_ino)

    def verify(self):
        require(self.identity(OUT)==self.parent_identity
                and self.identity(ATTEMPT)==self.directory_identity,'Owned attempt directory changed')
        for name,(identity,raw) in self.records.items():
            path=ATTEMPT/name
            require(self.identity(path)==identity and local_file(path)==raw
                    and self.identity(path)==identity,'Owned durable receipt changed: '+name)

    def write(self,name,value):
        self.verify()
        raw=raw_json(value); path=ATTEMPT/name
        identity=receipt(path,value)
        require(type(identity) is tuple and len(identity)==2
                and all(type(value) is int for value in identity), 'Owned receipt descriptor identity required')
        require(self.identity(path)==identity and local_file(path)==raw
                and self.identity(path)==identity,'Owned receipt readback identity changed')
        self.records[name]=(identity,raw)
        self.verify()


def _dispatch(preparation,review_path,expected_sha,backend,observer,now):
    real=type(backend) is NativeBackend and type(observer) is NativeObserver
    synthetic=isinstance(backend,SyntheticBackend) and isinstance(observer,SyntheticObserver)
    require(real or synthetic,'Unrecognized live/synthetic dependency composition')
    ctx=validate_candidate(preparation,review_path,expected_sha)
    require(shutil.disk_usage(REPO).free>=5*1024**3+16*1024**2,'Retain5GiB free')
    if real:
        native_environment()
        session=NativeSession(ctx)
        backend.session=session; observer.session=session
        branch=bounded_command(['git','branch','--show-current'],timeout=10,limit=1024)
        require(branch['exit_code']==0 and branch['stdout'].strip()==BRANCH,'Own checkout branch required')
    observed=observer.collect(); ledger_sha=validate_observation(observed,now=now())
    owned=OwnedAttempt()
    owner=uuid.uuid4().hex
    base=dict(execution=worker.NAME,job=worker.JOB,owner=owner,synthetic=synthetic,
              provider_activity_possible=real,launch_review_sha256=expected_sha)
    claim={**base,'status':'exclusive_attempt_claim','baseline_ledger_sha256':ledger_sha}
    owned.write('CLAIM.json',claim)
    owned.write('PREBUILD_OBSERVATION.json',{**base,'observations':observed})
    observed_app=None; observed_call=None; dispatch_started=False
    manager=None; entered=False; primary=None; secondary=[]
    try:
        owned.verify()
        backend.build(ctx)
        owned.verify()
        manager=backend.context()
        manager.__enter__(); entered=True
        observed_app=backend.app_id()
        owned.write('OBSERVED_APP_ID.json',{**base,'raw_id':str(observed_app)[:200],
                                           'raw_type':type(observed_app).__name__})
        require(valid_id(observed_app,'ap-'),'Invalid actual app ID')
        owned.write('APP_ID.json',{**base,'app_id':observed_app})
        fresh=observer.collect()
        validate_observation(fresh,now=now(),owned_app=observed_app)
        # Revalidate EVERY byte and actual test/source closure after build.
        current=validate_candidate(preparation,review_path,expected_sha)
        require(current['launch_review_raw']==ctx['launch_review_raw'],'Launch review changed during build')
        owned.verify()
        validate_observation(fresh,now=now(),owned_app=observed_app)
        owned.write('PRESPAWN_OBSERVATION.json',{**base,'owned_app_id':observed_app,'observations':fresh})
        owned.write('DISPATCH_STARTED.json',{**base,'app_id':observed_app,'status':'one_spawn_outcome_may_be_unknown'})
        owned.verify()
        validate_observation(fresh,now=now(),owned_app=observed_app)
        dispatch_started=True
        call=backend.spawn(ctx)  # Exactly once. Never .get(), cancel, retry or resume.
        observed_call=call.object_id
        owned.write('OBSERVED_CALL_ID.json',{**base,'raw_id':str(observed_call)[:200],
                                            'raw_type':type(observed_call).__name__})
        require(valid_id(observed_call,'fc-'),'Invalid actual FunctionCall ID')
        owned.write('FUNCTION_CALL_ID.json',{**base,'app_id':observed_app,'function_call_id':observed_call})
        owned.verify()  # Both durable, owned IDs precede context exit.
    except BaseException as exc:
        primary=exc
    finally:
        if entered:
            try:
                manager.__exit__(type(primary) if primary else None,primary,
                                 primary.__traceback__ if primary else None)
                # A truthy exit return must NOT suppress a submission/receipt failure.
            except BaseException as exc:
                if primary is None: primary=exc
                elif exc is not primary: secondary.append('context_exit:'+type(exc).__name__+':'+str(exc)[:1000])
    if primary is None:
        result={**base,'status':'synthetic_dispatch_pending_only' if synthetic else 'submitted_pending_cloud_audit',
                'app_id':observed_app,'function_call_id':observed_call,'training_complete':False,
                'supervisor_acceptance':False,'remote_ledger_written_by_host':False}
        try:
            owned.write('DISPATCH_RETURNED.json',result)
            return result
        except BaseException as exc: primary=exc
    if primary is not None:
        original=primary
        # app.run may fail after hydration; preserve any partial ID without ever retrying.
        if observed_app is None:
            try: observed_app=backend.app_id()
            except BaseException as exc: secondary.append('partial_app_id:'+repr(exc)[:1000])
        failure={**base,'status':'reconcile_without_retry','dispatch_started':dispatch_started,
                 'type':type(original).__name__,'error':str(original)[:2000],
                 'observed_app_id':str(observed_app)[:200] if observed_app is not None else None,
                 'observed_call_id':str(observed_call)[:200] if observed_call is not None else None,
                 'training_complete':False,'supervisor_acceptance':False,
                 'secondary_errors':list(secondary)}
        try: owned.write('SUBMISSION_FAILED_OR_UNCERTAIN.json',failure)
        except BaseException as exc: secondary.append('failure_receipt:'+repr(exc)[:1000])
        original.add_note('Observed diagnostic IDs: '+json.dumps({k:failure[k] for k in ('observed_app_id','observed_call_id')}))
        for error in secondary: original.add_note('Secondary persistence/identity error: '+error)
        raise original


def submit(preparation,launch_review_path,expected_sha):
    """REAL paid dispatch entry. Do not call until separately reviewed/authorized."""
    verify_native_origins()
    native_environment()
    return _dispatch(preparation,launch_review_path,expected_sha,NativeBackend(),NativeObserver(),time.time)


def exercise_synthetic(preparation,launch_review_path,expected_sha,*,backend,observer,now):
    require(isinstance(backend,SyntheticBackend) and isinstance(observer,SyntheticObserver),
            'Inert typed adapters required')
    return _dispatch(preparation,launch_review_path,expected_sha,backend,observer,now)


def main():
    parser=argparse.ArgumentParser(description='Reviewed one-shot metadata probe; never retries an identity')
    sub=parser.add_subparsers(dest='action',required=True)
    stage=sub.add_parser('prepare'); stage.add_argument('destination')
    live=sub.add_parser('submit'); live.add_argument('preparation'); live.add_argument('review'); live.add_argument('review_sha')
    args=parser.parse_args()
    result=prepare(args.destination) if args.action=='prepare' else submit(args.preparation,args.review,args.review_sha)
    print(json.dumps(result,sort_keys=True))


if __name__=='__main__': main()
