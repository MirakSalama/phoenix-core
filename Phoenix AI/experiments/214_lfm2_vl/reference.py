"""Offline oracle only, isolated from the XRT worker. Never used as an inference backend."""
import sys,os,json
from pathlib import Path
H=Path(__file__).resolve().parent
M=H/'model'
native='--bf16' in sys.argv
D=H/('bf16-control' if native else 'fixtures')
D.mkdir(exist_ok=True)
sys.path.insert(0,str(H/'oraclelib'))
os.environ.update(HF_HUB_OFFLINE='1',OMP_NUM_THREADS='4')
import torch
import numpy as np
from PIL import Image
from transformers import Lfm2VlForConditionalGeneration,AutoTokenizer
torch.set_num_threads(4)
torch.set_grad_enabled(False)
tok=AutoTokenizer.from_pretrained(M,local_files_only=True)
net=Lfm2VlForConditionalGeneration.from_pretrained(M,local_files_only=True,dtype=torch.bfloat16 if native else torch.float32,attn_implementation='eager').eval()
print(type(net),flush=True)
def save(name,v):
    np.save(D/(name+'.npy'),v.contiguous().to(torch.bfloat16).view(torch.uint16).numpy(),allow_pickle=False)

def hook(name):
    def capture(module,args,y):save(name,(y[0] if isinstance(y,tuple) else y)[0])
    return capture

def image(name):
    # Fixed grid, no padding or splitting. Follow the pinned HF H,W,RGB patch order.
    rgb=np.array(Image.open(H.parent/'208_vision_calibration'/(name+'.jpg')).convert('RGB').resize((256,256),Image.Resampling.BICUBIC))
    np.save(D/(name+'-rgb.npy'),rgb,allow_pickle=False)
    pixels=torch.tensor(rgb,dtype=torch.float32)/127.5-1
    pixels=pixels.view(16,16,16,16,3).permute(0,2,1,3,4).reshape(1,256,768)
    hooks=[]
    if name=='bus':
        tower=net.model.vision_tower.vision_model
        for k,mod in [('patch',tower.embeddings),('block',tower.encoder.layers[0]),('encoded',tower.post_layernorm)]:
            hooks.append(mod.register_forward_hook(hook(k)))
    y=net.model.get_image_features(pixel_values=pixels.to(net.dtype),spatial_shapes=torch.tensor([[16,16]]),pixel_attention_mask=torch.ones(1,256,dtype=torch.long))[0].reshape(64,1024)
    for h in hooks:h.remove()
    save(name,y)
    return y

def generate(ids,features):
    seq=list(ids)
    out=[]
    for i in range(12):
        tokens=torch.tensor([seq])
        vec=net.model.language_model.get_input_embeddings()(tokens)
        if features is not None:vec[tokens==396]=features
        y=net.model.language_model(inputs_embeds=vec,use_cache=False).last_hidden_state
        logits=net.lm_head(y[0,-1])
        if out==[41677]:print('period vs end',logits[[523,7]].tolist())
        t=logits.argmax().item()
        out.append(t);seq.append(t)
        if t==7:break
    return out

cases={}
def case(name,q,features=None,parent=None):
    if parent:
        root=cases[parent]
        assert root['answer'][-1]==7
        suffix=tok.encode('\n<|im_start|>user\n'+q+'<|im_end|>\n<|im_start|>assistant\n',add_special_tokens=False)
        ids=root['prompt']+root['answer']+suffix
    else:
        text=tok.apply_chat_template([dict(role='user',content=('<image>' if features is not None else '')+q)],tokenize=False,add_generation_prompt=True)
        if features is not None:
            text=text.replace('<image>',tok.image_start_token+tok.image_token*64+tok.image_end_token)
        ids=tok.encode(text,add_special_tokens=False)
        suffix=[]
    assert ids.count(396)==(64 if features is not None else 0)
    ans=generate(ids,features)
    cases[name]=dict(prompt=ids,question=q,parent=parent,suffix=suffix,answer=ans,reference=tok.decode(ans,skip_special_tokens=True))
    print(name,len(ids),ans,cases[name]['reference'],flush=True)
case('text','What is the capital of France? Reply with one word.')
for name in ('bus','dog'):
    y=image(name)
    case(name,'Which is in this image, a bus or a dog? Reply with one word.',y)
    case(name+'-follow','Is that a vehicle? Answer yes or no.',y,name)
(D/'cases.json').write_text(json.dumps(cases,indent=2))
