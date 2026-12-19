"""Phoenix NPU batch API. Each call owns a clean, bounded child process."""
from pathlib import Path
import hashlib
import importlib
import json
import os
import subprocess
import sys

HERE = Path(__file__).resolve().parent
APP = HERE.parent
MODELS = {"lfm230":"lfm25-230m", "lfm3":"lfm3-1.7b", "gemma":"gemma4-e2b"}


def answer(model, prompts, limit=32, gguf=None, *, native=False):
    if model not in MODELS or not 1<=len(prompts)<=4 or not all(isinstance(p,str) and p.strip() for p in prompts):
        raise ValueError("Use one to four nonempty prompts and a supported model.")
    if not 1<=limit<=1024 or (gguf and model!="lfm230"):
        raise ValueError("Use 1–1024 tokens. The GGUF loader supports only LFM 230M.")
    payload = dict(model=model,prompts=prompts,limit=limit,gguf=str(Path(gguf).resolve()) if gguf else None)
    python = APP/"runtime/python/python.exe"
    for force in ([True] if native else [False,True]):
        try:
            child = subprocess.run([str(python if python.exists() else sys.executable),"-E","-s","-B","-X","utf8",__file__],
                input=json.dumps(dict(payload,native=force)),capture_output=True,encoding="utf-8",
                timeout=120+len(prompts)*limit,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        except subprocess.TimeoutExpired as error:
            raise RuntimeError("NPU batch timed out. No partial responses were returned.") from error
        if child.returncode==42 and not force:
            continue
        if child.returncode:
            raise RuntimeError(child.stderr.strip().splitlines()[-1] if child.stderr.strip() else "NPU batch stopped.")
        result=json.loads(child.stdout)
        if force and not native:
            result["fallback"]="Shared execution failed. Replayed on a fresh native worker."
        return result


def load_chat(name, gguf, *, shared=False):
    import npu_direct as nd
    nd.require_phoenix()
    if name!="lfm230":
        module=importlib.import_module("lfm3_x8_chat" if name=="lfm3" else "gemma4_x8_chat")
        chat=module.FusedChat(lambda *args:None, **({"shared": shared} if name=="lfm3" else {}))
        if name=="lfm3":
            chat.model.blocked_token=chat.think_token if chat.think_token is not None else -1
        return chat
    checkpoint=None
    if gguf:
        path=Path(gguf)
        if path.stat().st_size!=153406304:
            raise ValueError("Expected the verified LFM2.5 230M Q4_K_M GGUF.")
        with path.open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!="7bbd90384d3deffe4c646ec9643b212802d32d4ce417c90a1ec9282100650062":
                raise ValueError("This GGUF revision has not been verified.")
        sys.path.insert(0,str(HERE/"npu_cohorts/reader.zip"))
        from phoenix_gguf import GGUFCheckpoint
        checkpoint=GGUFCheckpoint(path)
    chat=importlib.import_module("010_lfm25_npu_chat").NPUChat(log=lambda *args:None,checkpoint=checkpoint)
    if checkpoint and checkpoint.used!=set(checkpoint.tensors):
        raise ValueError("Incomplete GGUF weight mapping.")
    return chat


def resident(chat,inputs,limit,live):
    sessions=[chat.model]+[chat.model.new_session() for _ in inputs[1:]]
    live.extend(sessions)
    streams=[[] for _ in sessions]
    ended=[False]*len(inputs)
    for pos in range(max(map(len,inputs))+limit-1):
        for i,(m,ids) in enumerate(zip(sessions,inputs)):
            if ended[i] or len(streams[i])>=limit:
                continue
            predict=pos>=len(ids)-1
            value=m.step(ids[pos] if pos<len(ids) else streams[i][-1],select=predict)
            if predict:
                if chat.is_eos(value):ended[i]=True
                else:streams[i].append(value)
        if all(ended):break
    return streams,ended


def worker(model,prompts,limit,gguf,native):
    root=Path(os.environ.get("PHOENIX_MODEL_DIR") or (APP.parent/"Models" if (APP/"phoenix-compact.release").exists() else APP/"cache"))
    folder=root/MODELS[model]
    programs=APP/"cache/phoenix-portable-programs" if model=="lfm230" else folder/"npu-programs"
    os.environ.update(PHOENIX_MODEL_DIR=str(root),PHOENIX_NPU_PROGRAMS=str(programs),NPU_CHAT_X8_MODEL="lfm25-230m")
    import npu_direct as nd
    from local_context import response_budget
    import npu_shared
    chat=load_chat(model,gguf,shared=not native and not gguf and len(prompts)==4)
    live=[chat]
    inputs=[chat.encode([dict(role="user",content=p)]) for p in prompts]
    lengths=list(map(len,inputs))
    if any(response_budget(chat.model.capacity,n,limit)<limit for n in lengths):
        raise ValueError("The prompts and requested replies exceed this model's context.")
    mode="native"
    if not native and not gguf and npu_shared.eligible(model,folder,lengths,limit):
        mode="shared4"
        try:
            decoder=(npu_shared.Shared230 if model=="lfm230" else npu_shared.Shared3)(chat.model)
            streams,ended=npu_shared.generate(chat,inputs,limit,decoder)
        except Exception as error:
            print(error,file=sys.stderr)
            nd.finish(42)
    elif not native and model=="gemma" and len(inputs)>1:
        mode="resident"
        try:streams,ended=resident(chat,inputs,limit,live)
        except Exception as error:
            print(error,file=sys.stderr)
            nd.finish(42)
    else:
        streams,ended=[],[]
        for ids in inputs:
            chat.consumed=[]
            reply=chat.respond_ids(ids,limit)
            streams.append(reply["generated_ids"])
            ended.append(reply["stopped_on_eos"])
    replies=[]
    for tokens,complete in zip(streams,ended,strict=True):
        text=chat.tokenizer.decode(tokens)
        if model=="lfm3":
            from lfm_iron_chat import lfm3_visible_text
            text=lfm3_visible_text(text)
        replies.append(dict(response=text,tokens=tokens,complete=complete))
    print(json.dumps(dict(model=model,device="NPU",mode=mode,replies=replies,
        adaptive_steps=getattr(chat.model,"adaptive_steps",0))))
    nd.finish()


if __name__=="__main__":
    sys.path.insert(0,str(HERE))
    try:worker(**json.load(sys.stdin))
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}",file=sys.stderr,flush=True)
        os._exit(1)
