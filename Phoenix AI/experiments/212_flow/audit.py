"""Offline accounting. Count scheduled buffers, never infer physical DDR traffic."""
from pathlib import Path
from collections import Counter
from math import ceil,prod
import json,statistics as st
import numpy as np

HERE=Path(__file__).resolve().parent
E=HERE.parent
PC=E.parents[1]/'Phoenix Core'
B=PC/'benchmarks'
V=E/'208_vision_calibration'
def read(path):
    return json.loads(path.read_text())
def resident(name):
    return read(B/'20261218-155323'/f'{name}-resident.json')[1:]
def totals(requests,wall):
    times=[r[wall]*1000 for r in requests]
    work=[r['rows'][0]['ms'] for r in requests]
    return dict(n=len(work),mean_ms=st.mean(times),mean_model_ms=st.mean(work),
                unexplained_ms=st.mean(times)-st.mean(work),five_percent_ms=st.mean(times)*.05)

def graph(tiles):
    # Mirror vision.Engine's fixed packet sizing. Shapes only, no model execution.
    cols=tiles//4
    packet=cols*144*4096
    shapes={'172':(640,640,3)}
    calls=Counter()
    detail=[]
    def simple(op,shape,width):
        calls[op]+=ceil(prod(shape)/(cols*144*width))
    with np.load(V/'yolo.npz') as arrays:
        for i,l in enumerate(read(V/'yolo.json')['layers']):
            before=calls.total()
            op=l['op']
            ins=[shapes[j] for j in l['inputs']]
            h,w,c=shape=ins[0]
            if op=='conv':
                y,k,_,d=arrays[l['w'][1:]].shape
                assert c==d
                h,w=ceil(h/l['step']),ceil(w/l['step'])
                shape=(h,w,y)
                depth=ceil(k*k*c/40)
                count=ceil(h*w/32)*ceil(y/32)
                calls[f'conv{k}x{k}']+=ceil(count/(cols*(144//depth)))
            elif op=='Add':
                simple(op,shape,1024)
            elif op=='MaxPool':
                simple(op,shape,96)
                if l['ratios'][0]!=1:simple('rescale',shape,1024)
            elif op=='Resize':
                shape=(h*2,w*2,c)
            elif op=='Concat':
                for item,r in zip(ins,l['ratios'],strict=True):
                    if r!=1:simple('rescale',item,1024)
                shape=(h,w,sum(item[2] for item in ins))
            elif op=='Slice':
                shape=(h,w,l['hi']-l['lo'])
            else:
                raise ValueError(op)
            shapes[l['out']]=shape
            detail.append(dict(layer=i,op=op,shape=shape,calls=calls.total()-before))
    calls['decode']=sum(ceil(n*n/(cols*144*8)) for n in (80,40,20))
    assert calls.total()==read(V/f'runs/yolo/0-{tiles}/result.json')['rows'][0]['calls']
    return dict(calls=calls.total(),counts=calls.most_common(),bytes_each_direction=packet*calls.total(),
                output_region_fraction=.25,stages_by_calls=sorted(detail,key=lambda l:-l['calls']))

def audit():
    lfm=resident('lfm')
    yolo=resident('yolo')
    turns=read(B/'lfm3-188/resident.json')
    assert {r['rows'][0]['input_tokens'] for r in lfm}=={23}
    metrics=totals(lfm,'elapsed_s')
    metrics.update(prompt_calls=23,batched_calls=5+2+1,unused_selections=22,
                   avoidable_table_schedule_bytes=22*65536*1024*2,
                   mean_first_ms=st.mean(r['rows'][0]['first_ms'] for r in lfm))
    metrics['necessary_prompt_fraction']=metrics['five_percent_ms']/metrics['mean_first_ms']
    camera=totals(yolo,'elapsed_s')
    camera['layouts']={t:graph(t) for t in (16,20)}
    assert all(r['rows'][0]['calls']==camera['layouts'][20]['calls'] for r in yolo)
    text=totals(turns[1:],'caller_s')
    text.update(first_plan_ms=turns[0]['planning_ms'],first_check_ms=turns[0]['verification_ms'])
    for group in ('fresh','live','checkpoint'):
        text[group]=totals([r for r in turns if r['rows'][0]['prefix_source']==group and r['reused']],'caller_s')
    result=dict(lfm=metrics,yolo=camera,lfm3=text)
    (HERE/'audit.json').write_text(json.dumps(result,indent=2))
    for k,r in result.items():
        print(k,*[round(r[m],2) for m in ['mean_ms','mean_model_ms','unexplained_ms','five_percent_ms']])
    for t,r in camera['layouts'].items():print(t,r['counts'],r['bytes_each_direction'],r['stages_by_calls'][0])
    print('LFM necessary prompt fraction',metrics['necessary_prompt_fraction'])

if __name__=='__main__':audit()
