"""Portable LFM3 chat protocol adapter for Phoenix AI and the Bionic text bridge."""
import os
import sys
from types import SimpleNamespace
import engine
from intelligence import Intelligence,check_window
from tokenizers import Tokenizer

app=engine.route.P/'App'
os.environ.update(PHOENIX_MODEL_DIR=str(app.parent/'Models'),
                  PHOENIX_NPU_PROGRAMS=str(engine.LFM3.parent/'npu-programs'),
                  NPU_CHAT_X8_MODEL='lfm25-230m')
sys.path.insert(0,str(app/'experiments'))
from lfm3_x8_chat import FusedChat,render_chat
from local_context import response_budget


# CLI alias, public ID, Core binding and compiled context.
MODELS={
    **{name:(name+'b-ptq-npu',name,engine.bonsai.CAPACITY) for name in engine.bonsai.PATHS},
    'auto':('phoenix-auto-npu','auto',1024),
    '230m':('lfm2.5-230m-npu','lfm',4096),
    '350m':('lfm2.5-350m-npu','lfm350',256),
    'lfm3':('lfm3-1.7b-npu','lfm3',1024),
    'gemma4':('gemma4-e2b-npu','gemma',256),
}


def transcript(messages):
    if not isinstance(messages,list):
        raise ValueError('Expected messages')
    clean=[]
    for item in messages:
        if not isinstance(item,dict) or item.get('images') or item.get('tool_calls'):
            raise ValueError('Text messages only')
        content=item.get('content')
        if isinstance(content,list):
            if not all(isinstance(x,dict) and x.get('type')=='text' and isinstance(x.get('text'),str) for x in content):
                raise ValueError('Text parts only')
            content=''.join(x['text'] for x in content)
        clean.append(dict(role=item.get('role'),content=content))
    return engine.prepare('lfm',[dict(messages=clean)],1,None)[0]['messages']


def chat_limit(capacity, requested):
    """Common per-turn maximum. The context guard still protects required input."""
    if type(requested) is not int or requested <= 0:
        raise ValueError('Invalid output limit')
    return min(requested, capacity//2)


def open_chat(alias,*,evaluation=None):
    if alias=='auto':
        return AutoChat(evaluation)
    _,binding,capacity=MODELS[alias]
    policy=Intelligence(binding,engine.MODELS[binding],engine.ROOT/'profiles',evaluation=evaluation)
    if binding in engine.bonsai.PATHS:
        chat=BonsaiChat(binding,capacity)
    else:
        chat=Chat(policy) if binding=='lfm3' else TextChat(binding,capacity)
    chat.policy=policy
    chat.session.on_breath=policy.measure
    return chat


class AutoChat:
    """Swap at a turn boundary only. Choose from the transcript, independent of the previous client."""
    capacity=1024
    def __init__(self,evaluation):
        self.evaluation=evaluation
        self.current=None
        self.alias=None
        self.policy=SimpleNamespace(latest=dict(state='idle',worker='auto'))
        self.session=SimpleNamespace(closed=False)

    def respond(self,messages,limit=96,on_text=None,*,options=None):
        if options is not None and not isinstance(options,dict):raise ValueError('Invalid Phoenix options')
        users=[m for m in messages if m['role']=='user']
        greeting=(len(users)==1 and users[0]['content'].strip().lower().strip('!.?, ') in
                  ('hi','hello','hey','good morning','good evening') and not (options or {}).get('evidence'))
        target='230m' if greeting else 'lfm3'
        if target!=self.alias:
            self.close()
            self.current=open_chat(target,evaluation=self.evaluation)
            self.policy=self.current.policy
            self.session=self.current.session
            self.alias=target
        # A rewritable LFM3 prefix cannot be streamed by HTTP.
        return self.current.respond(messages,limit,on_text=on_text if target=='230m' else None,options=options)

    def close(self):
        if self.current:self.current.close()
        self.current=self.alias=None


class TextChat:
    """Map Core's native text rows to the same client contract as LFM3."""
    def __init__(self,binding,capacity):
        self.session=engine.Session(binding)
        self.capacity=capacity
        self.maximum=48 if binding=='gemma' else capacity-1

    def respond(self,messages,limit=96,on_text=None,*,thinking=False,options=None):
        if thinking:
            raise ValueError('Thinking is unavailable in Core text mode')
        limit=chat_limit(self.capacity,limit)
        return self.policy.run(messages,options,lambda brief:self._answer(brief,limit,on_text))

    def _answer(self,messages,limit,on_text):
        callback=(lambda text:on_text(text,False)) if on_text else None
        result=self.session.chat(messages,min(limit,self.maximum),on_text=callback)
        row=result['rows'][0]
        ids=row['ids']
        if self.session.model=='lfm' and row['stopped_on_eos']:
            ids=ids[:-1]
        cached=row.get('cache_read_tokens',0)
        return dict(response=row['text'],generated_ids=ids,generated_tokens=len(ids),
                    prompt_tokens=row['input_tokens'],cache_read_tokens=cached,
                    prompt_tokens_processed=row['input_tokens']-cached,capacity=self.capacity,
                    time_to_first_token_s=row['first_ms']/1000,decode_tokens_per_s=row['decode_tps'],
                    generation_stop=row['generation_stop'],stopped_on_eos=row['stopped_on_eos'],peak_worker_mib=result['peak_worker_mib'],
                    flow=row['flow'],device='Phoenix NPU1')

    def close(self):
        self.session.close()


class BonsaiChat(TextChat):
    vocab_size=248320
    template=engine.bonsai.TEMPLATE
    render=staticmethod(engine.bonsai.render)
    def __init__(self,binding,capacity):
        super().__init__(binding,capacity)
        self.tokenizer=engine.bonsai.get_tokenizer(engine.bonsai.verify(binding))
        self.model=SimpleNamespace(cache_status='resident-on-demand')
        self.consumed=False

    def _answer(self,messages,limit,on_text):
        ids=self.tokenizer.encode(self.render(messages),add_special_tokens=False).ids
        callback=(lambda part:on_text(part,False)) if on_text else None
        return self.respond_ids(ids,limit,callback)

    def respond_ids(self,ids,limit,on_text=None):
        check_window(self.capacity,len(ids),limit,self.policy.measure)
        result=self.session.generate_ids(ids,limit,reset=not self.consumed,on_text=on_text)
        self.consumed=True
        row=result['rows'][0]
        return dict(response=row['text'],generated_ids=row['ids'],generated_tokens=len(row['ids']),
                    prompt_tokens=len(ids),prompt_tokens_processed=len(ids)-row['cache_read_tokens'],
                    cache_read_tokens=row['cache_read_tokens'],capacity=self.capacity,
                    time_to_first_token_s=row['first_ms']/1000,decode_tokens_per_s=row['decode_tps'],
                    stopped_on_eos=row['stopped_on_eos'],generation_stop=row['generation_stop'],
                    peak_worker_mib=result['peak_worker_mib'],flow=row['flow'],device='Phoenix NPU1')


class Chat:
    """Share upstream formatting and visible-text streaming. Inference stays inside Session."""
    capacity=1024
    encode=FusedChat.encode

    def __init__(self,policy=None):
        self.policy=policy or Intelligence('lfm3',engine.LFM3,engine.ROOT/'profiles')
        self.session=engine.Session('lfm3')
        try:
            fixture=engine.read(engine.ROOT/'lfm3-188.json')['reference']
            warm=self.session.run([dict(messages=fixture['messages'],reset=True)],fixture['limit'])
            row=warm['rows'][0]
            if row['ids']!=fixture['expected']:
                raise ValueError('Core startup verification failed')
            self.model=SimpleNamespace(cache_status=row['weight_cache'])
            self.tokenizer=Tokenizer.from_file(str(engine.LFM3.with_name('tokenizer.json')))
            self.think_token=self.tokenizer.token_to_id('<think>')
            self.consumed=[]
        except BaseException:
            self.close()
            raise

    def respond(self,messages,limit=96,on_text=None,*,options=None):
        limit=chat_limit(self.capacity,limit)
        return self.policy.run(messages,options,lambda brief:FusedChat.respond(self,brief,limit,on_text))

    def respond_ids(self,ids,limit,on_text=None):
        check_window(self.capacity,len(ids),limit,self.policy.measure)
        budget=response_budget(self.capacity,len(ids),limit)
        response=self.session.generate_ids(ids,budget,reset=not self.consumed,on_text=on_text)
        self.consumed=True
        row=response['rows'][0]
        return dict(row['reply'],flow=row['flow'],peak_worker_mib=response['peak_worker_mib'])

    def close(self):
        self.session.close()
