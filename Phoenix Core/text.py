"""The X8 text API already owns template handling, tokenization and NPU selection."""
import importlib
from time import perf_counter


def load(name,emit_delta=None,check_budget=None):
    if name=='gemma':
        from gemma import JoinedChat
        chat = JoinedChat()
    else:
        chat = importlib.import_module('010_lfm25_npu_chat').NPUChat(
            tiers=(64,256),log=lambda *_:None)

    def answer(job):
        chat.consumed.clear()
        chat.model.reset()
        start = perf_counter()
        ids = chat.encode(job.get('messages') or [dict(role='user',content=job['prompt'])])
        if job.get('client'):
            check_budget(chat.model.capacity,len(ids),job['limit'])
        if len(ids)+(1 if job.get('client') else job['limit'])>chat.model.capacity:
            raise ValueError('Prompt and answer must fit in 256 positions')
        row = chat.respond_ids(ids,job['limit'],on_text=emit_delta if job.get('stream') else None)
        if row['device']!='Phoenix NPU1':
            raise RuntimeError('Unexpected decoder provider')
        return dict(ids=row['generated_ids'],text=row['response'],input_tokens=len(ids),
                    stopped_on_eos=row['stopped_on_eos'],generation_stop=row['generation_stop'],
                    first_ms=1000*row['time_to_first_token_s'],
                    ms=1000*(perf_counter()-start),decode_tps=row['decode_tokens_per_s'],
                    weight_cache='hit' if name=='gemma' else 'native')
    return answer
