"""Host policy. No model, filesystem tools, network access or authority from a prompt."""
import hashlib
from contextlib import closing,contextmanager
import json
import os
from pathlib import Path
import sqlite3
import statistics
import time

MODES=('guided','assisted','independent')


def forecast(capacity,used,reply,*,tools=0,step=0,margin=None):
    if margin is None: margin=min(128,max(16,capacity//32))
    if any(type(n)!=int or n<0 for n in (capacity,used,reply,tools,step,margin)) or not capacity or not reply:
        raise ValueError('Unknown or invalid token budget')
    available=capacity-used-reply-tools-step-margin
    level='red' if available<0 else 'orange' if available*5<=capacity else 'green'
    return dict(capacity=capacity,input=used,reserved_reply=reply,tools=tools,step=step,
                margin=margin,available=max(0,available),shortfall=max(0,-available),level=level,
                action={'red':'hold','orange':'protect context','green':'answer'}[level],estimated=False)


def check_window(capacity,used,limit,notice):
    info=forecast(capacity,used,limit)
    notice(info)
    if info['shortfall']:
        raise ValueError(f"Phoenix Breath held this request. Shorten the input or reply by {info['shortfall']} tokens.")


def documents(items):
    if not isinstance(items,list) or len(items)>64:
        raise ValueError('Provide at most 64 evidence records')
    unique={}
    for row in items:
        if not isinstance(row,dict) or set(row)-{'source','text','optional'}:
            raise ValueError('Invalid evidence fields')
        source,text,optional=row.get('source'),row.get('text'),row.get('optional',False)
        if (not isinstance(source,str) or not source.strip() or len(source)>160 or
            any(c in source for c in '\n\r[]') or not isinstance(text,str) or not text.strip() or type(optional)!=bool):
            raise ValueError('Invalid evidence')
        key=(source,text)
        unique[key]=optional and unique.get(key,True)
    return [(f'[{s}]\n{t}\n\n',optional) for (s,t),optional in unique.items()]


def classify(messages,docs):
    if docs:return 'retrieval'
    if len(messages)>1:return 'conversation'
    if messages[-1]['content'].strip().lower().strip('!.?, ') in ('hi','hey','hello','good morning'):
        return 'greeting'
    return 'direct'


def recommend(samples):
    """Paired, verified outcomes only. Missing checks or latency regressions veto promotion."""
    if len(samples)<6 or len({r['case'] for r in samples})<3:return 'guided'
    if any(any(r.get(check) is not True for check in ('passed','baseline_passed','constraints','permissions','complete'))
           or any(type(r.get(metric)) not in (int,float) or not 0<r[metric]<float('inf')
               for metric in ('ms','input','base_ms','base_input')) for r in samples):return 'guided'
    def ratio(key):
        return statistics.median(r[key]/max(r['base_'+key],1e-9) for r in samples)
    t,u=ratio('ms'),ratio('input')
    if max(t,u)>1.05 or min(t,u)>.90:return 'guided'
    if max(r['ms'] for r in samples)>1.05*max(r['base_ms'] for r in samples):return 'guided'
    modes={r['mode'] for r in samples}
    return modes.pop() if len(modes)==1 and modes.issubset(MODES) else 'guided'


class Evidence:
    """Only counters survive a restart. One local database per installation, no prompt text."""
    def __init__(self,folder):
        folder.mkdir(parents=True,exist_ok=True)
        self.db=folder/'intelligence.sqlite'
        with self.connect() as c:
            c.execute('CREATE TABLE IF NOT EXISTS history (k TEXT, mode TEXT, runs INTEGER, errors INTEGER, ms REAL, inputs INTEGER, peak REAL, PRIMARY KEY(k,mode))')
            c.execute('CREATE TABLE IF NOT EXISTS reviewed (k TEXT PRIMARY KEY, mode TEXT, evidence TEXT)')

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.db,timeout=2)) as db,db:
            yield db

    def reviewed(self,key):
        with self.connect() as c:
            row=c.execute('SELECT mode FROM reviewed WHERE k=?',(key,)).fetchone()
        return row[0] if row and row[0] in MODES else 'guided'

    def approve(self,key,samples):
        # Local maintenance operation only. No HTTP route can authorize a promotion.
        mode=recommend(samples)
        if not all(r.get('key')==key for r in samples):raise ValueError('Mismatched evidence')
        with self.connect() as c:
            digest=hashlib.sha256(json.dumps(samples,sort_keys=True).encode()).hexdigest()
            c.execute('INSERT OR REPLACE INTO reviewed VALUES (?,?,?)',(key,mode,digest))
        return mode

    def record(self,key,mode,ok,elapsed,inputs,peak):
        with self.connect() as c:
            c.execute('''INSERT INTO history VALUES (?,?,1,?,?,?,?) ON CONFLICT(k,mode) DO UPDATE SET
                runs=runs+1, errors=errors+excluded.errors, ms=ms+excluded.ms,
                inputs=inputs+excluded.inputs,peak=max(peak,excluded.peak)''',
                (key,mode,int(not ok),elapsed,inputs,peak))
            if not ok and mode!='guided':
                c.execute("UPDATE reviewed SET mode='guided' WHERE k=?",(key,))

    def clear(self):
        with self.connect() as c:
            c.execute('DELETE FROM history')
            c.execute('DELETE FROM reviewed')


class Intelligence:
    def __init__(self,name,weights,folder,*,evaluation=None):
        self.name=name
        st=weights.stat()
        self.revision=f'{name}/{st.st_size}-{st.st_mtime_ns}/text-v1'
        self.store=Evidence(Path(os.environ['PHOENIX_QA_PROFILE']) if os.getenv('PHOENIX_QA_PROFILE') else folder)
        self.evaluation=evaluation
        self.notice=None
        self.latest={'state':'idle','worker':name}

    def publish(self,**values):
        self.latest={**self.latest,**values}
        if self.notice:self.notice(self.latest)

    def measure(self,info):
        self.publish(**info,state='held' if info['shortfall'] else 'active')

    def run(self,messages,options,generate):
        start=time.perf_counter()
        if options is None:options={}
        if not isinstance(options,dict) or set(options)-{'evidence','max_autonomy','role'}:
            raise ValueError('Unsupported Phoenix option')
        role=options.get('role','chat')
        if role not in ('chat','gatekeeper','writer','reviewer','edge_cases','root_cause'):
            raise ValueError('Unsupported worker role')
        records=options.get('evidence',[])
        docs=documents(records)
        cap=options.get('max_autonomy','independent')
        if cap not in MODES:raise ValueError('Invalid autonomy ceiling')
        if not messages or not isinstance(messages[-1].get('content'),str):
            raise ValueError('Missing final message')
        if docs and messages[-1]['role']!='user':
            raise ValueError('Evidence requires a final user request')
        task=classify([m for m in messages if m['role']!='system'] or messages,docs)
        key=self.revision+'/'+task+('' if role=='chat' else '/'+role)
        allowed=self.evaluation or self.store.reviewed(key)
        mode=MODES[min(MODES.index(cap),MODES.index(allowed))]
        self.latest=dict(worker=self.name,role=role,task=task,mode=mode,workers=1,profile=key,
                         state='planning',duplicates=len(records)-len(docs),evaluation=bool(self.evaluation))
        # Never mutate or elide any element of the transcript. Only the caller's
        # separately marked optional evidence can be shed, in complete units.
        required=[text for text,opt in docs if not opt]
        full=[text for text,_ in docs]
        choices=[required] if mode=='independent' else [full]
        if mode=='assisted' and required!=full:choices.append(required)
        try:
            for index,parts in enumerate(choices):
                brief=[*messages[:-1],dict(messages[-1],content=''.join(parts)+messages[-1]['content'])]
                if role!='chat' and mode!='guided':
                    guidance=('Choose the order of the permitted steps. Check against the supplied acceptance criteria.'
                              if mode=='assisted' else
                              'Choose your own approach within the stated limits. Verify the final result against the evidence.')
                    # Never replace the system policy, user request or permission boundaries.
                    if brief[0]['role']=='system':
                        brief[0]=dict(brief[0],content=brief[0]['content']+' '+guidance)
                    else:
                        brief.insert(0,dict(role='system',content=guidance))
                self.publish(omitted=len(full)-len(parts),retries=index)
                try:
                    result=generate(brief)
                    break
                except ValueError:
                    if self.latest['state']!='held' or index+1==len(choices):raise
            cached=result.get('cache_read_tokens',0)
            used=result['prompt_tokens']
            complete=bool(result['response'].strip()) and result.get('generation_stop')=='eos'
            elapsed=(time.perf_counter()-start)*1000
            peak=result.get('peak_worker_mib',0)
            self.publish(state='complete' if complete else 'incomplete',uncached=used-cached,
                cached=cached,generated=result['generated_tokens'],elapsed_ms=round(elapsed,2),
                peak_worker_mib=peak,action='finished' if complete else 'check completion')
            if not self.evaluation:self.store.record(key,mode,complete,elapsed,used-cached,peak)
            return dict(result,breath=self.latest)
        except Exception:
            if self.latest['state']!='held':self.publish(state='failed',action='check request')
            if not self.evaluation:self.store.record(key,mode,False,(time.perf_counter()-start)*1000,0,0)
            raise
