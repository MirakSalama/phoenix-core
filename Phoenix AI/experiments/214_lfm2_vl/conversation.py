"""Read a projected NPU image. No access to reference answers or vectors."""
import traceback
from device import VL,H,nd,sys,clock,Path,verify,json,mem,np,bf,os
def run(dest,source,name):
    start=clock()
    model=VL()
    load=clock()-start
    verify(dest,'start',[1,2,3,4])
    def encode(text):return model.tok.encode(text,add_special_tokens=False).ids
    tic=clock()
    q='Which is in this image, a bus or a dog? Reply with one word.'
    follow='Is that a vehicle? Answer yes or no.'
    ids=encode('<|startoftext|><|im_start|>user\n<|image_start|>'+'<image>'*64+'<|image_end|>'+q+'<|im_end|>\n<|im_start|>assistant\n')
    features=np.load(source/(name+'.npy'),allow_pickle=False).view(bf)
    a=model.answer(ids,features)
    a['turn_ms']=(clock()-tic)*1000
    assert a['ids'][-1]==7, 'incomplete first answer'
    tic=clock()
    suffix=encode('\n<|im_start|>user\n'+follow+'<|im_end|>\n<|im_start|>assistant\n')
    cached=model.answer([7]+suffix,None)
    cached['turn_ms']=(clock()-tic)*1000
    # Same conversation with the image embeddings retained but all decoder state reset.
    tic=clock()
    model.reset()
    replay=model.answer(ids+a['ids']+suffix,features)
    replay['turn_ms']=(clock()-tic)*1000
    verify(dest,'end',[1,2,3,4])
    row=dict(name=name,load_s=load,pid=os.getpid(),first=a,cached=cached,replay=replay,**mem())
    (dest/'conversation.json').write_text(json.dumps(row,indent=2))
    print(name,a['text'],cached['text'],replay['text'])
    nd.finish()
if __name__=='__main__':
    try:run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
    except BaseException:
        traceback.print_exc()
        nd.finish(1)
