"""Phoenix Core local development engine. No CPU or GPU inference fallback."""
import argparse, contextlib, hashlib, json, os, subprocess, sys, tempfile, time, winreg
import threading
import flow, bonsai_core as bonsai
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/'Phoenix AI/experiments/209_intelligence'))
import route
from registry import H, E, L, V, TEXT, VISION, identify, sha
from route import core
import compat

LFM3 = route.P/'Models/lfm3-1.7b/model.safetensors'
VL = E/'214_lfm2_vl'
PHASE1 = ROOT/'phase1.json'
MODELS = {**bonsai.PATHS, 'lfm':TEXT, 'yolo':VISION, 'lfm3':LFM3,
          'lfm350':route.P/'Models/lfm25-350m/model.safetensors',
          'gemma':route.P/'Models/gemma4-e2b/model.safetensors',
          'vl':VL/'model/model.safetensors','denoise':E/'207_phoenix_core/twenty.xclbin'}
ADAPTERS = {'lfm350':'text.py', 'gemma':'gemma.py', 'vl':'multimodal.py', 'denoise':'denoise.py'}
CACHE = ROOT/'profiles'
LOGS = ROOT/'runs'
FLOW_EVIDENCE = {
    'gemma': ('207_phoenix_core/gemma-profile.json','a63ce5d59946fa5a5898db5185391e4fd13ebc86200f00ce10f8a84e1fedc55a'),
    'denoise': ('207_phoenix_core/vision-profile.json','2e8f7fe19a328e9f126964f1007ee4d6f91bd1f5577e1941b21dc856f75d9bed'),
    'vl': ('215_vl_reuse/data-20261218-151818/results.json','a745b3f84d89fd98400b8aae4de1fca6f6d722b7826a6ee51e9e07e15aa7bdc6'),
}


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def hardware():
    report = core.p.xrt('examine')
    if 'NPU Phoenix' not in report:
        raise RuntimeError('This build requires the Phoenix NPU')
    key = r'SYSTEM\CurrentControlSet\Control\Class\{f01a9d53-3ff6-48d2-9f97-c8a7004be10c}'
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,key) as group:
        for i in range(winreg.QueryInfoKey(group)[0]):
            name = winreg.EnumKey(group,i)
            if not name.isdigit():
                continue
            with winreg.OpenKey(group,name) as dev:
                if winreg.QueryValueEx(dev,'MatchingDeviceId')[0].lower()==r'pci\ven_1022&dev_1502':
                    return dict(driver=winreg.QueryValueEx(dev,'DriverVersion')[0],
                                xrt=hashlib.sha256(report.encode()).hexdigest())
    raise RuntimeError('Cannot identify the Phoenix driver')


def binding(model):
    if model in MODELS:
        return model,None
    path = Path(model).resolve(strict=True)
    # The binding check still hashes the weights.
    for name,installed in MODELS.items():
        if installed.is_file() and path.samefile(installed):
            return name,None
    if not path.is_file():
        raise ValueError('Unsupported model file')
    size=path.stat().st_size
    with path.open('rb') as f:
        prefix=f.read(9)
    if prefix.startswith(b'GGUF'):
        if size==153406304 and sha(path)==compat.Q4:
            return 'lfm',path
        if 500000000<size<2000000000 and sha(path)==compat.QAD:
            return 'lfm3',None
        raise ValueError('Unsupported GGUF quantization or checkpoint. No verified NPU mapping.')
    if prefix[8:]==b'{' and int.from_bytes(prefix[:8],'little')<=16000000:
        for name in ('lfm','lfm350','lfm3','gemma','vl'):
            installed=MODELS[name]
            if installed.is_file() and size==installed.stat().st_size and sha(path)==sha(installed):
                return name,None
        if size<=TEXT.stat().st_size+16000000:
            compat.check_layout(path)
            return 'lfm',path
        raise ValueError('No compatible NPU layout for this checkpoint')
    if size>TEXT.stat().st_size:
        raise ValueError('Unsupported model file')
    return identify(path)['model'],None


def resolve(model):
    return binding(model)[0]


def choose(name, plan):
    # Reuse the paired decision rule from 207. It labels the challenger "16".
    baseline, challenger = (16,8) if name=='lfm' else (20,16)
    def rows(t):
        if name=='lfm':
            return plan['performance'][str(t)]['rows']
        return [dict(read(V/'runs/yolo'/f'{i}-{t}'/'result.json')['rows'][0],ok=True)
                for i in range(5)]
    a,b = rows(baseline),rows(challenger)
    if len(a)!=5 or len(b)!=5 or any(r['ms']<=0 for r in a+b):
        raise ValueError('Invalid calibration evidence')
    result = core.decide(list(zip(a,b)))
    tiles = challenger if result['tiles']==16 else baseline
    if tiles!=plan['selected']:
        raise ValueError('Selection disagrees with the verified profile')
    return dict(tiles=tiles, baseline=baseline, challenger=challenger,
                challenger_median_saving=result['median_saving'], matched_pairs=len(a))


def allocation(name, selection):
    if name in FLOW_EVIDENCE:
        relative, digest = FLOW_EVIDENCE[name]
        report = E/relative
        if sha(report)!=digest:
            raise ValueError('Changed Flow calibration for '+name)
        saved = read(report)
        if name=='vl':
            selection['tiles'] = flow.image_width(saved)
            flow.stage('vl-image',selection['tiles'])
            flow.stage('vl',selection['decode_tiles'])
            return
        # Reuse the original matched-pair correctness and noise checks.
        measured = core.summarize(saved['model'],report.parent/'runs'/saved['path'],saved['key'])
        if measured!=saved:
            raise ValueError('Inconsistent calibration for '+name)
        selection['scenarios'] = {k:v['tiles'] for k,v in measured['scenarios'].items()}
        for width in selection['scenarios'].values():
            flow.stage(name,width)
    flow.stage(name,selection['tiles'])


def profile(name, host, cache, imported=None):
    source = PHASE1 if name in ADAPTERS else ROOT/'lfm3-188.json' if name=='lfm3' else H/(name+'-plan.json')
    plan = read(source)
    if name in ADAPTERS:
        plan = plan[name]
        for relative,digest in plan['bindings'].items():
            if sha(E.parent/relative)!=digest:
                raise ValueError(f'Changed {name} dependency: {relative}')
        selection = {k:v for k,v in plan.items() if k not in ('bindings','reference','bank')}
        fixture = plan['reference']
    elif name=='lfm3':
        for relative,digest in plan['bindings'].items():
            if sha(E.parent/relative)!=digest:
                raise ValueError('Changed LFM3 dependency: '+relative)
        selection = dict(tiles=20,context=1024,policy='fixed-188')
        fixture = plan['reference']
    elif (plan['model']!=name or plan['mode']!='performance'
            or route.bindings(name)!=plan['bindings']):
        raise ValueError('Model or device program changed. Revalidation required.')
    else:
        selection = choose(name,plan)
        fixture = plan['performance'][str(selection['tiles'])]['rows'][0]
    allocation(name,selection)
    files = [source,Path(__file__),ROOT/'worker.py',Path(flow.__file__),Path(core.__file__),Path(route.__file__),
             Path(core.p.__file__)]
    if name in ADAPTERS:
        files.append(ROOT/ADAPTERS[name])
        if name=='gemma':
            files.append(ROOT/'text.py')
    elif name=='lfm3':
        files.append(ROOT/'lfm3.py')
    elif name=='lfm':
        for relative,digest in read(PHASE1)['lfm_history'].items():
            if sha(E.parent/relative)!=digest:
                raise ValueError('Changed LFM history program: '+relative)
        selection['context']=4096
        files += [ROOT/'wide.py',E/'010_lfm25_npu_chat.py',E/'local_context.py',PHASE1]
    else:
        files += [ROOT/'vision.py',*[V/'runs/yolo'/f'{i}-{t}'/'result.json'
                                    for i in range(5) for t in (16,20)]]
    key=name
    if imported:
        spec,fixture=compat.imported(imported)
        key='lfm-'+spec['sha256']
        files.extend([Path(compat.__file__),E/'lfm25_checkpoint.py'])
        selection=dict(tiles=8,context=4096,checkpoint=spec,
                       reference_hash=hashlib.sha256(json.dumps(fixture).encode()).hexdigest())
    record = dict(model=name,mode='performance',hardware=host,source_hashes=[sha(f) for f in files],
                  **selection)
    path = cache/(key+'.json')
    try:
        saved=read(path)
        if imported:
            samples=saved.pop('calibration')
            flow.prefill_choice(samples)
        hit = saved==record
        if hit and imported:
            record.update(calibration=samples)
    except (FileNotFoundError,ValueError,KeyError,TypeError,AttributeError):
        hit = False
    return path, record, hit, fixture


def prepare(name, inputs, limit, temp):
    if not inputs or len(inputs)>8:
        raise ValueError('Provide 1 to 8 independent requests')
    if name in ('lfm3','lfm') or name in bonsai.PATHS:
        capacity = 4096 if name=='lfm' else 1024
        if type(limit) is not int or not 1<=limit<capacity:
            raise ValueError(f'Output limit must be between 1 and {capacity-1}')
        jobs = []
        for item in inputs:
            if isinstance(item,str):
                item = dict(messages=[dict(role='user',content=item)],reset=True)
            allowed={'messages','reset','resume'} if name=='lfm3' else {'messages','reset'}
            if not isinstance(item,dict) or set(item)-allowed:
                raise ValueError('Expected a prompt or a conversation')
            messages = item.get('messages')
            if not isinstance(messages,list) or not messages or any(
                    not isinstance(m,dict) or m.get('role') not in ('system','user','assistant')
                    or not isinstance(m.get('content'),str) or not m['content'].strip()
                    for m in messages):
                raise ValueError('Invalid conversation messages')
            if sum(len(m['content']) for m in messages)>32768:
                raise ValueError('Conversation exceeds input limit')
            jobs.append(dict(item,limit=limit))
        return jobs
    if name in ('lfm350','gemma'):
        maximum = {'lfm350':255,'gemma':48}[name]
        if (type(limit) is not int or not 1<=limit<=maximum or
                any(not isinstance(s,str) or not s.strip() or len(s)>1024 for s in inputs)):
            raise ValueError(f'Expected short prompts and an output limit from 1 to {maximum}')
        return [dict(prompt=s,limit=limit) for s in inputs]
    import numpy as np
    if name=='denoise':
        jobs = []
        for i,path in enumerate(inputs):
            path = Path(path)
            if path.suffix.lower()!='.npy' or path.stat().st_size>100000:
                raise ValueError('Expected a packed patch file')
            patches = np.load(path,allow_pickle=False,mmap_mode='r')
            if patches.dtype!=np.int8 or patches.shape not in ((16,4,16,16),(80,4,16,16)):
                raise ValueError('Expected 16 or 80 packed INT8 patches')
            target=temp/f'{i}.npy'
            np.save(target,patches,allow_pickle=False)
            jobs.append(dict(pixels=str(target),patch_count=len(patches)))
        return jobs
    from PIL import Image,ImageOps
    jobs = []
    for i,path in enumerate(inputs):
        if name=='vl':
            if type(limit) is not int or not 1<=limit<256:
                raise ValueError('Expected an output limit from 1 to 255')
            if isinstance(path,str):
                prompt, path = path, None
            elif isinstance(path,dict) and set(path)=={'image','prompt'} and path['image']:
                prompt, path = path['prompt'], path['image']
            else:
                raise ValueError('Expected an image and question or a follow-up')
            if (not isinstance(prompt,str) or not prompt.strip() or len(prompt)>4096
                    or '<|' in prompt or '<image>' in prompt):
                raise ValueError('Expected a plain visual question')
            job = dict(prompt=prompt,limit=limit)
            jobs.append(job)
            if path is None:
                continue
        with Image.open(path) as img:
            if img.width*img.height>24000000:
                raise ValueError('Image exceeds 24 megapixels')
            if name=='vl':
                rgb=img.convert('RGB').resize((256,256),Image.Resampling.BICUBIC)
                target=temp/f'{i}.npy'
                np.save(target,np.asarray(rgb),allow_pickle=False)
                job['pixels']=str(target)
                continue
            rgb = ImageOps.pad(img.convert('RGB'),(640,640),color=(114,114,114))
        target = temp/f'{i}.npy'
        np.save(target,np.rint(np.asarray(rgb)*(64/255)).clip(-128,127).astype('i1'))
        jobs.append(dict(pixels=str(target)))
    return jobs


def reference(name, row):
    if name=='vl':
        return dict(row,pixels=str(VL/'fixtures/bus-rgb.npy'))
    if name=='denoise':
        return dict(row,pixels=str(E/'207_phoenix_core/examples/full.npy'),patch_count=80)
    if name in ADAPTERS:
        return dict(row)
    if name=='lfm3':
        return dict(row,reset=True)
    if name=='lfm':
        fixture = read(L/'results.json')['8'][0]
        if row['ids']!=fixture['ids']:
            raise ValueError('Reference mismatch')
        return dict(messages=[dict(role='user',content=fixture['prompt'])],reset=True,
                    limit=len(row['ids']),expected=row['ids'])
    return dict(pixels=str(V/'yolo-bus.npy'),expected=row['sha'])


def plan(model, cache, *, resolved=None):
    name,imported = resolved or binding(model)
    if name in bonsai.PATHS:
        host=hardware()
        files=[ROOT/'bonsai_core.py',ROOT/'flow.py',bonsai.LAB/'ternary.py',bonsai.LAB/'ternary_model.py',
               *sorted(bonsai.LAB.glob('*.xclbin')),*sorted(bonsai.LAB.glob('*.bin'))]
        files.extend(bonsai.optimizer.FILES)
        resident=bonsai.bonsai_resident.available(name)
        if resident:files.extend(bonsai.bonsai_resident.files(name))
        revision=hashlib.sha256(json.dumps([host,bonsai.FILES[name],[sha(f) for f in files]],sort_keys=True).encode()).hexdigest()
        path=cache/(name+'-'+revision+'.json')
        evidence=('225' if name=='bonsai2' else '226') if resident else '219/220/221'
        record=dict(model=name,tiles=16,auxiliary_tiles=8,evidence=evidence,device='Phoenix NPU1')
        return path,record,dict(record,cache='hit' if path.exists() else 'miss'),None
    path, record, hit, row = profile(name,hardware(),cache,imported)
    summary = {k:v for k,v in record.items() if k!='source_hashes'}
    # Reuse observed worker peaks, without allocating buffers during inspection.
    archive=ROOT/'qa/phase2-20261219-023938'/(name+'.json')
    if imported and record['checkpoint']['sha256']==compat.Q4:
        archive=ROOT/'qa/live-20261219-030144/imported.json'
    if archive.is_file():
        summary['worker_peak_estimate_mib']=round(max(
            r['peak_worker_mib'] if 'peak_worker_mib' in r else r['memory_mib']
            for r in read(archive)),1)
    summary.update(cache='hit' if hit else 'miss')
    if name not in ADAPTERS:
        summary['evidence']={'lfm':'209','yolo':'208','lfm3':'188'}[name]
    if imported:
        summary['evidence']='072/212' if record['checkpoint']['sha256']==compat.Q4 else 'local reference'
        summary['prefill']=flow.prefill_choice(record['calibration']) if hit else 'calibrate'
        return path,record,summary,None if hit else row
    return path,record,summary,None if hit else reference(name,row)


@contextlib.contextmanager
def performance():
    with contextlib.redirect_stdout(sys.stderr):
        lease = contextlib.ExitStack()
        lease.enter_context(core.performance())
    try:
        yield
    finally:
        with contextlib.redirect_stdout(sys.stderr):
            lease.close()


class Session:
    """Own a single model and its Performance-mode lease until close or failure."""
    def __init__(self, model, *, cache=CACHE):
        self.model, self.cache = model, cache
        self.stack = contextlib.ExitStack()
        self.proc = None
        self.image_key = None
        self.closed = False
        self.count = 0
        self.history = []
        self.lock = threading.Lock()
        self.on_text = None
        self.on_breath = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if not self.closed:
            self.closed = True
            self.history.clear()
            self.stack.close()

    def _stop(self):
        proc, self.proc = self.proc, None
        if proc is None:
            return
        try:
            proc.stdin.close()
            proc.wait(timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            proc.kill()
            proc.wait()
            raise
        finally:
            proc.stdout.close()
        if proc.returncode and sys.exc_info()[0] is None:
            raise RuntimeError(f'Worker exited with status {proc.returncode}')

    def _start(self):
        self.folder = LOGS/str(time.time_ns())
        self.folder.mkdir(parents=True)
        # Limit redirection to the power helper, never the caller's interactive loop.
        self.stack.enter_context(performance())
        self.log = self.stack.enter_context((self.folder/'worker.log').open('w',encoding='utf8'))
        self.stack.callback(self._stop)

    def _launch(self,name,tiles):
        self._stop()
        extra=[]
        if name in bonsai.PATHS:extra=[self.path]
        if 'checkpoint' in self.record:
            extra=[self.imported,self.record['checkpoint']['sha256'],self.summary['prefill']]
        self.proc = subprocess.Popen(
            [core.p.PYTHON,'-B','-X','utf8',ROOT/'worker.py',self.folder,
             name,str(tiles),*extra],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,
            encoding='utf8',creationflags=subprocess.CREATE_NO_WINDOW)

    def _visual(self,jobs,temp):
        # The verified partitions overlap. Finish the image worker before opening
        # the resident decoder. Only the decoder holds the most recent image.
        rows=[]
        load=peak=0
        for job in jobs:
            image=None
            key=sha(Path(job['pixels'])) if 'pixels' in job else None
            decision=flow.schedule(self.record,job,key,self.image_key)
            steps=decision['stages']
            request={k:v for k,v in job.items() if k in ('prompt','limit','expected')}
            if decision['scenario']!='follow-up':
                request['reset']=True
                if steps[0]['program']=='vl-image':
                    self._launch('vl-image',steps[0]['tiles'])
                    target=temp/'features.npy'
                    image=self._send([dict(pixels=job['pixels'],target=str(target))])
                    projected=image['rows'][0]
                    if 'image_sha' in job and projected['sha']!=job['image_sha']:
                        raise ValueError('Image feature verification failed')
                    request.update(features=str(target),digest=projected['sha'])
                    self._launch('vl',steps[-1]['tiles'])
                    self.image_key=key
                    peak=max(peak,image['peak_worker_mib'])
                    load+=image['load_s']
            result=self._send([request])
            peak=max(peak,result['peak_worker_mib'])
            load+=result['load_s']
            row=result['rows'][0]
            row.update(image_cached=image is None,vision_ms=0,calls=0,flow=flow.completed(decision,row))
            if image:
                row.update(vision_ms=projected['ms'],calls=projected['calls'],
                           vision_peak_mib=image['peak_worker_mib'],vision_columns=image['columns'])
                row['ms']+=projected['ms']
                row['first_ms']+=projected['ms']
            rows.append(row)
        return dict(result,rows=rows,load_s=load,peak_worker_mib=peak)

    def _dispatch(self,jobs):
        plans = [flow.schedule(self.record,job) for job in jobs]
        stage = plans[0]['stages'][0]
        if any(p['stages']!=[stage] for p in plans) or stage['tiles']!=self.record['tiles']:
            raise ValueError('Incompatible resident layouts')
        if self.proc is None:
            self._launch(stage['program'],stage['tiles'])
        result = self._send(jobs)
        for row,decision in zip(result['rows'],plans,strict=True):
            row['flow']=flow.completed(decision,row)
        return result

    def _send(self,jobs):
        proc = self.proc
        seconds=60+(120 if self.record['model'] in ('lfm3','lfm') else 45)*len(jobs)
        if self.record['model'] in bonsai.PATHS:
            seconds=120+sum((len(j.get('tokens',[])) or bonsai.CAPACITY)+j['limit'] for j in jobs)*8
        timer = threading.Timer(seconds,proc.kill)
        timer.daemon = True
        timer.start()
        try:
            proc.stdin.write(json.dumps(jobs)+'\n')
            proc.stdin.flush()
            for line in proc.stdout:
                if line.startswith('BREATH '):
                    if self.on_breath:self.on_breath(json.loads(line[7:]))
                    continue
                if line.startswith('DELTA '):
                    if self.on_text is None:
                        raise RuntimeError('Unexpected streaming response')
                    self.on_text(json.loads(line[6:]))
                    continue
                if line.startswith('RESULT '):
                    result = json.loads(line[7:])
                    if result['pid']!=proc.pid or len(result['rows'])!=len(jobs):
                        raise RuntimeError('Invalid worker response')
                    return result
                self.log.write(line)
                self.log.flush()
            errors = (self.folder/'worker.log').read_text(encoding='utf8').splitlines()
            raise RuntimeError(errors[-1] if errors else 'NPU worker stopped responding')
        finally:
            timer.cancel()

    def run(self,inputs,limit=16):
        return self._locked(inputs,limit)

    def chat(self,messages,limit,*,on_text=None):
        """Accept a complete text transcript. Never infer missing conversation history."""
        bonsai_chat=self.model in bonsai.PATHS
        maximum=bonsai.CAPACITY-1 if bonsai_chat else {'lfm':4095,'lfm350':255,'gemma':48}.get(self.model)
        if not maximum or type(limit)!=int or not 1<=limit<=maximum:
            raise ValueError('Unsupported model or output budget')
        job=prepare(self.model if bonsai_chat else 'lfm',[dict(messages=messages,reset=len(messages)==1)],limit,None)[0]
        job.update(stream=on_text is not None,client=True)
        if self.model in ('lfm350','gemma'):
            job['prompt']='\n'.join(m['content'] for m in messages)
        result=self._locked(None,limit,job,on_text)
        if 'input_error' in result['rows'][0]:
            raise ValueError(result['rows'][0]['input_error'])
        return result

    def generate_ids(self,ids,limit,*,reset=False,on_text=None):
        """LFM3 bridge entry point for already templated chat or completion tokens."""
        vocab=248320 if self.model in bonsai.PATHS else 128000
        if (self.model not in ('lfm3',*bonsai.PATHS) or not isinstance(ids,list) or not 0<len(ids)<1024 or
                any(type(i)!=int or not 0<=i<vocab for i in ids) or
                type(limit)!=int or not 0<limit<=1024-len(ids)):
            raise ValueError('Invalid token input or output budget')
        job=dict(tokens=list(ids),limit=limit,reset=bool(reset),stream=on_text is not None)
        return self._locked(None,limit,job,on_text)

    def _locked(self,inputs,limit,token_job=None,on_text=None):
        if not self.lock.acquire(blocking=False):
            raise RuntimeError('Session busy')
        try:
            if self.closed:
                raise RuntimeError('Session closed')
            self.on_text=on_text
            return self._request(inputs,limit,token_job)
        except BaseException:
            self.close()
            raise
        finally:
            self.on_text=None
            self.lock.release()

    def ask(self,prompt,limit=96,*,image=None):
        """Append one LFM or visual turn. Use run with a full LFM transcript for edits."""
        if resolve(self.model)=='vl':
            item = dict(image=image,prompt=prompt) if image is not None else prompt
            return self.run([item],limit)
        if image is not None:
            raise ValueError('Images require the vl model')
        if resolve(self.model) not in ('lfm3','lfm',*bonsai.PATHS):
            raise ValueError('Conversation mode requires lfm, lfm3 or vl')
        messages = self.history+[dict(role='user',content=prompt)]
        result = self.run([dict(messages=messages,reset=not self.history)],limit)
        self.history = messages+[dict(role='assistant',content=result['rows'][0]['text'])]
        return result

    def _request(self,inputs,limit,token_job=None):
        start = time.perf_counter()
        if self.proc is None:
            resolved=binding(self.model)
            self.imported=resolved[1]
            self.path,self.record,self.summary,self.check = plan(self.model,self.cache,resolved=resolved)
        summary = dict(self.summary,planning_ms=(time.perf_counter()-start)*1000,
                       reused=bool(self.count),request=self.count+1)
        if self.count:
            summary['cache']='resident'
        with tempfile.TemporaryDirectory() as tmp:
            jobs = [token_job] if token_job is not None else prepare(self.record['model'],inputs,limit,Path(tmp))
            visual = self.record['model']=='vl'
            if visual and self.image_key is None and 'pixels' not in jobs[0]:
                raise ValueError('Start the conversation with an image')
            same_reference=(self.check is not None and self.record['model']=='lfm3'
                            and len(jobs)==1 and dict(jobs[0],expected=self.check['expected'])==self.check)
            if same_reference:
                jobs[0]=self.check
            elif self.check:
                jobs.insert(0,self.check)
                if self.record['model'] in ('lfm3','lfm'):
                    jobs[1]['reset'] = True
            if self.proc is None:
                self._start()
            result = self._visual(jobs,Path(tmp)) if visual else self._dispatch(jobs)
        if self.check:
            check = result['rows'][0] if same_reference else result['rows'].pop(0)
            if check.get('ids',check.get('sha'))!=self.check['expected']:
                raise ValueError('Output differs from verified reference')
            if self.imported:
                self.record['calibration']=check['calibration']
                summary['prefill']=self.summary['prefill']=flow.prefill_choice(check['calibration'])
            self.cache.mkdir(parents=True,exist_ok=True)
            pending = self.path.with_suffix(f'.{os.getpid()}.pending')
            pending.write_text(json.dumps(self.record,indent=2))
            pending.replace(self.path)
            summary['verification_ms'] = 0 if same_reference else check['ms']
            self.check = None
        self.count += 1
        summary.update(result,wall_s=time.perf_counter()-start)
        metrics = dict(summary,rows=[{k:v for k,v in r.items() if k in
                       ('ms','first_ms','decode_tps','calls','flow','timing_ms','dominant','strategy','exact','calibration_hit','matrix_group','vector_group','prefix_source',
                        'prefill_batch_tokens','adaptive_steps','cache_read_tokens')} for r in result['rows']])
        (self.folder/f'metrics-{self.count}.json').write_text(json.dumps(metrics,indent=2))
        return summary


def run(model, inputs, limit=16, *, cache=CACHE, inspect=False):
    start = time.perf_counter()
    if inspect:
        summary = plan(model,cache)[2]
        if inputs:
            with tempfile.TemporaryDirectory() as tmp:
                jobs = prepare(summary['model'],inputs,limit,Path(tmp))
                summary['preview'] = []
                current = None
                for job in jobs:
                    key = sha(Path(job['pixels'])) if summary['model']=='vl' and 'pixels' in job else None
                    summary['preview'].append(flow.schedule(summary,job,key,current))
                    current = key or current
        return dict(summary, planning_ms=(time.perf_counter()-start)*1000)
    with Session(model,cache=cache) as session:
        result = session.run(inputs,limit)
    return dict(result,wall_s=time.perf_counter()-start)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',help=', '.join(MODELS)+' or a verified model path')
    parser.add_argument('inputs',nargs='*',help='short prompts or image files')
    parser.add_argument('--limit',type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--inspect',action='store_true',help='show plan without starting inference')
    mode.add_argument('--resident',action='store_true',help='one prompt or image path per line until /quit or EOF')
    args = parser.parse_args()
    try:
        name = resolve(args.model)
        chat = name=='lfm3'
        if name=='vl' and (args.inputs or not args.inspect):
            if len(args.inputs)!=2:
                parser.error('vl takes IMAGE and "question". Use --resident for follow-ups.')
            args.inputs=[dict(image=args.inputs[0],prompt=args.inputs[1])]
        if args.limit is None:
            args.limit = 96 if chat else 16
        if args.resident:
            with Session(args.model) as session:
                if args.inputs:
                    if chat and len(args.inputs)!=1:
                        parser.error('Resident LFM3 takes one starting prompt')
                    initial = session.ask(args.inputs[0],args.limit) if chat else session.run(args.inputs,args.limit)
                    print(json.dumps(initial),flush=True)
                for line in sys.stdin:
                    if line.strip()=='/quit':
                        break
                    if chat and line.strip()=='/new':
                        session.history.clear()
                        continue
                    if line.strip():
                        prompt = line.rstrip('\r\n')
                        result = session.ask(prompt,args.limit) if chat else session.run([prompt],args.limit)
                        print(json.dumps(result),flush=True)
        else:
            print(json.dumps(run(args.model,args.inputs,args.limit,inspect=args.inspect),indent=2))
    except Exception as exc:
        parser.exit(1,f'Phoenix Core rejected the request. {exc}\n')
