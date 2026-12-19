"""Content-based admission for existing local exports and compatible LFM2 weights."""
import json
from pathlib import Path
from registry import E, TEXT, sha

GGUF = E/'072_gguf_native'
LIB = E.parent/'cache/gemma-iron-env/Lib/site-packages'
Q4 = '7bbd90384d3deffe4c646ec9643b212802d32d4ce417c90a1ec9282100650062'
QAD = '43a7d09a0e9cba91b63eb7052488b9564569bddfd65754d2e426465e572a7452'
PINNED = {
    GGUF/'results.json':'e6e4b4720c1aaf5b819b622c7773a3f117f07195e6028822813470361235d6f2',
    GGUF/'checkpoint.py':'f33fc0040f2f6b92bbb659e6d62dd21a10b5011f96883bbe937f970942951c1e',
    LIB/'gguf/quants.py':'db403c3b2292d3f2c5cfef4109d4b5745f437b5599c7afc94d4b97feca7e9247',
}


def header(path):
    with path.open('rb') as f:
        n = int.from_bytes(f.read(8),'little')
        if not 0<n<=16000000:
            raise ValueError('Invalid safetensors header')
        data=json.loads(f.read(n))
    if not isinstance(data,dict):
        raise ValueError('Expected a safetensors tensor map')
    data.pop('__metadata__',None)
    return n+8,data


def check_layout(path):
    start, data = header(path)
    _, reference = header(TEXT)
    if data.keys()!=reference.keys():
        raise ValueError('Unsupported layers or tensor names for LFM2.5 230M')
    end=0
    for name,tensor in sorted(data.items(),key=lambda v:v[1]['data_offsets'][0]):
        ref=reference[name]
        lo,hi=tensor['data_offsets']
        a,b=ref['data_offsets']
        if (tensor['dtype']!='BF16' or tensor['shape']!=ref['shape'] or
                type(lo)!=int or type(hi)!=int or lo!=end or hi-lo!=b-a):
            raise ValueError('Unsupported precision, shape or offsets for '+name)
        end=hi
    if start+end!=path.stat().st_size:
        raise ValueError('Incomplete or trailing tensor data')


def imported(path):
    """Return a verified model-specific reference. Never load model-supplied scripts."""
    digest=sha(path)
    if digest==Q4:
        for file,expected in PINNED.items():
            if sha(file)!=expected:
                raise ValueError('Changed GGUF dependency '+file.name)
        archive=json.loads((GGUF/'results.json').read_text())
        answer=archive['gguf']['answers'][0]
        prompt=answer['prompt']
        ids=answer['reply']['generated_ids']+[7]
        fmt='gguf-q4_k_m'
    else:
        check_layout(path)
        side=path.with_suffix('.phoenix.json')
        if not side.is_file() or side.stat().st_size>16384:
            raise ValueError('Compatible BF16 layout requires a local .phoenix.json reference')
        ref=json.loads(side.read_text(encoding='utf8'))
        if (ref['sha256']!=digest or ref['tokenizer_sha256']!=sha(TEXT.with_name('tokenizer.json'))
                or ref['architecture']!='lfm25-230m'):
            raise ValueError('Model or tokenizer does not match the reference')
        prompt,ids=ref['prompt'],ref['expected']
        if (not isinstance(prompt,str) or not prompt.strip() or len(prompt.encode())>1024 or
                not isinstance(ids,list) or not 2<=len(ids)<=32 or
                any(type(i)!=int or not 0<=i<65536 for i in ids)):
            raise ValueError('Invalid reference prompt or token IDs')
        fmt='bf16'
    job=dict(messages=[dict(role='user',content=prompt)],expected=ids,limit=len(ids),reset=True)
    return dict(sha256=digest,format=fmt,architecture='lfm25-230m',
                bytes=path.stat().st_size,operations=['short-convolution','attention','feed-forward','selection']),job


def checkpoint(path, digest):
    if sha(path)!=digest:
        raise ValueError('Checkpoint changed after selection')
    if digest==Q4:
        import sys
        sys.path.append(str(LIB))
        from importlib import import_module
        return import_module('072_gguf_native.checkpoint').GGUFCheckpoint(path)
    from lfm25_checkpoint import BF16Checkpoint
    check_layout(path)
    return BF16Checkpoint(path)
