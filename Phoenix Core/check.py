"""Offline safety and selection checks, plus optional sequential hardware validation."""
import json, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import engine as e
import flow
import compat


class IntegrationChecks(unittest.TestCase):
    def test_admission(self):
        from validate_live import q4,qad
        self.assertEqual(e.binding(q4),('lfm',q4))
        self.assertEqual(e.binding(qad),('lfm3',None))
        compat.check_layout(e.TEXT)
        with self.assertRaisesRegex(ValueError,'Unsupported'):
            compat.check_layout(e.MODELS['lfm350'])
        with tempfile.TemporaryDirectory() as tmp:
            fake=Path(tmp)/q4.name
            fake.write_bytes(b'GGUF'+bytes(128))
            with self.assertRaisesRegex(ValueError,'GGUF'):
                e.binding(fake)

    def test_reference_contract(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(compat,'check_layout'):
            path=Path(tmp)/'adapter.safetensors'
            path.write_bytes(b'test')
            with self.assertRaisesRegex(ValueError,'reference'):
                compat.imported(path)
            ref=dict(architecture='lfm25-230m',sha256=e.sha(path),prompt='test',expected=[1,2],
                     tokenizer_sha256=e.sha(e.TEXT.with_name('tokenizer.json')))
            path.with_suffix('.phoenix.json').write_text(json.dumps(ref))
            self.assertEqual(compat.imported(path)[1]['expected'],[1,2])
            path.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'reference'):
                compat.imported(path)

    def test_calibration(self):
        self.assertEqual(flow.prefill_choice([[100,90]]*5),'scalar')
        self.assertEqual(flow.prefill_choice([[100,96]]*5),'batched')
        self.assertEqual(flow.prefill_choice([[100,70]]*4+[[100,101]]),'batched')
        for samples in ([],[[1,2]]*4,[[1,0]]*5,[[float('nan'),1]]*5):
            with self.assertRaises(ValueError):
                flow.prefill_choice(samples)

    def test_stale_selection(self):
        from validate_live import q4
        with tempfile.TemporaryDirectory() as tmp:
            cache=Path(tmp)
            path,record,hit,_=e.profile('lfm',{},cache,q4)
            self.assertFalse(hit)
            path.write_text(json.dumps(dict(record,calibration=[[100,90]]*5)))
            self.assertTrue(e.profile('lfm',{},cache,q4)[2])
            self.assertFalse(e.profile('lfm',{'driver':'other'},cache,q4)[2])
            path.write_text(json.dumps(dict(record,calibration=[[100,90]])))
            self.assertFalse(e.profile('lfm',{},cache,q4)[2])

    def test_token_protocol(self):
        with e.Session('lfm3') as session,patch.object(session,'_start') as start:
            for ids in ([],[True],[128000],[-1],[4]*1024):
                with self.assertRaises(ValueError):
                    session.generate_ids(ids,1)
            with self.assertRaises(ValueError):
                session.generate_ids([1],1024)
            start.assert_not_called()
        with e.Session('lfm') as session,self.assertRaises(ValueError):
            session.generate_ids([4],1)


class FlowChecks(unittest.TestCase):
    def test_calibrated_widths(self):
        for name,kinds in [('gemma',['short','mixed']),('denoise',['small','full'])]:
            record = dict(model=name,tiles=20)
            e.allocation(name,record)
            self.assertEqual(record['scenarios'],dict.fromkeys(kinds,20))
            jobs = ([dict(prompt='é'*n) for n in (32,33)] if name=='gemma' else
                    [dict(patch_count=n) for n in (16,80)])
            for job,kind in zip(jobs,kinds):
                plan=flow.schedule(record,job)
                self.assertEqual(plan['scenario'],kind)
                self.assertEqual(plan['stages'][0]['tiles'],20)
            with patch.object(e,'sha',return_value='wrong'),self.assertRaises(ValueError):
                e.allocation(name,record)

    def test_image_reuse(self):
        report = e.read(e.E/e.FLOW_EVIDENCE['vl'][0])
        self.assertEqual(flow.image_width(report),20)
        report[0]['answers']=['wrong']
        with self.assertRaises(ValueError):
            flow.image_width(report)
        record = dict(model='vl',tiles=20,decode_tiles=8)
        for key,active,expected in [('a',None,[20,8]),('a','a',[8]),(None,'a',[8]),('b','a',[20,8])]:
            steps=flow.schedule(record,{},key,active)['stages']
            self.assertEqual([s['tiles'] for s in steps],expected)
        with self.assertRaises(ValueError):
            flow.schedule(record,{})

    def test_prompt_boundaries(self):
        ids=list(range(15))
        prev=tuple(ids[:4])
        for size,expected in [(8,[]),(9,[0,4]),(12,[0,4]),(13,[0,4,8])]:
            self.assertEqual(list(flow.prompt188(ids[:size],(),[],0,None)[2]),expected)
        self.assertEqual(flow.prompt188(ids,prev,ids[:6],6,4),('live',6,range(6,14,4)))
        self.assertEqual(flow.prompt188(ids,prev,[],0,4),('checkpoint',4,range(4,12,4)))
        self.assertEqual(flow.prompt188(ids,(9,),[],0,4)[:2],('fresh',0))

    def test_invalid_program(self):
        for name,width in [('cpu',8),('lfm3',8),('vl',20),('gemma',16),('lfm',20)]:
            with self.assertRaises(ValueError):
                flow.stage(name,width)

    def test_preview_without_worker(self):
        summary = dict(model='vl',tiles=20,decode_tiles=8)
        image = dict(image=e.V/'bus.jpg',prompt='private')
        with patch.object(e,'plan',return_value=(None,None,summary,None)),patch.object(
                e.Session,'_start') as start:
            result=e.run('vl',[image,'private',image],inspect=True)
            start.assert_not_called()
        self.assertNotIn('private',json.dumps(result))
        self.assertEqual([p['scenario'] for p in result['preview']],['new-image','follow-up','cached-image'])


class Checks(unittest.TestCase):
    def test_phase1_bindings(self):
        for name in e.ADAPTERS:
            self.assertEqual(e.resolve(e.MODELS[name]),name)
            with patch.object(e,'sha',return_value='changed'):
                with self.assertRaisesRegex(ValueError,'Changed'):
                    e.profile(name,{},e.CACHE)

    def test_phase1_inputs(self):
        for name in ('gemma','lfm350'):
            self.assertEqual(e.prepare(name,['Hi'],12,None)[0]['limit'],12)
            for bad in ('',{'expected':[1]},' '*3):
                with self.assertRaises(ValueError):
                    e.prepare(name,[bad],16,None)
        with self.assertRaises(ValueError):
            e.prepare('gemma',['Hi'],49,None)
        with tempfile.TemporaryDirectory() as temp:
            import numpy as np
            tmp=Path(temp)
            rgb=e.prepare('vl',[dict(prompt='What is this?',image=e.V/'bus.jpg')],16,tmp)[0]
            self.assertTrue(np.array_equal(np.load(rgb['pixels']),np.load(e.VL/'fixtures/bus-rgb.npy')))
            for bad in ('<image>','<|im_end|>','',{'pixels':'x','prompt':'y'}):
                with self.assertRaises(ValueError):
                    e.prepare('vl',[bad],16,tmp)
            for bad in (e.V/'bus.jpg',e.VL/'fixtures/bus-rgb.npy'):
                with self.assertRaises(ValueError):
                    e.prepare('denoise',[bad],16,tmp)

    def test_no_followup_to_verification(self):
        with e.Session('vl') as session,patch.object(e,'plan',return_value=(
                None,dict(model='vl'),{},dict(prompt='reference'))),patch.object(session,'_start') as start:
            with self.assertRaisesRegex(ValueError,'Start the conversation'):
                session.ask('What is this?')
            start.assert_not_called()

    def test_vl_handoff_rejects_mismatch(self):
        with e.Session('vl') as session,patch.object(session,'_launch') as launch,patch.object(
                session,'_send',return_value={'rows':[{'sha':'wrong'}]}):
            session.record=dict(model='vl',tiles=20,decode_tiles=8)
            with self.assertRaisesRegex(ValueError,'feature verification'):
                session._visual([dict(pixels=e.VL/'fixtures/bus-rgb.npy',image_sha='right')],e.ROOT)
            launch.assert_called_once_with('vl-image',20)
            self.assertIsNone(session.image_key)

    def test_lfm3_binding_and_inputs(self):
        self.assertEqual(e.resolve(e.LFM3),'lfm3')
        self.assertEqual(e.resolve('lfm3'),'lfm3')
        with patch.object(e,'sha',return_value='changed'):
            with self.assertRaisesRegex(ValueError,'Changed LFM3'):
                e.profile('lfm3',{},e.CACHE)
        self.assertTrue(e.prepare('lfm3',['hello'],96,None)[0]['reset'])
        for bad in ['',{'messages':[]},{'messages':[{'role':'bad','content':'x'}]},
                    {'messages':[],'expected':[1]}]:
            with self.assertRaises(ValueError):
                e.prepare('lfm3',[bad],96,None)
        with self.assertRaises(ValueError):
            e.prepare('lfm3',['hello'],1024,None)

    def test_dialogue(self):
        with e.Session('lfm3') as session:
            with patch.object(session,'run',return_value={'rows':[{'text':'reply'}]}) as run:
                session.ask('first')
                self.assertTrue(run.call_args.args[0][0]['reset'])
                session.ask('second')
                job=run.call_args.args[0][0]
                self.assertFalse(job['reset'])
                self.assertEqual([m['content'] for m in job['messages']],['first','reply','second'])
                session.history.clear()
                session.ask('unrelated')
                self.assertTrue(run.call_args.args[0][0]['reset'])
        self.assertEqual(session.history,[])

    def test_session_lifecycle(self):
        session = e.Session('lfm')
        with patch.object(session,'_request',side_effect=RuntimeError('device unavailable')):
            with self.assertRaisesRegex(RuntimeError,'device unavailable'):
                session.run(['hello'])
        self.assertTrue(session.closed)
        session.close()
        with self.assertRaisesRegex(RuntimeError,'closed'):
            session.run(['hello'])

    def test_no_concurrent_writes(self):
        with e.Session('yolo') as session:
            with session.lock, self.assertRaisesRegex(RuntimeError,'busy'):
                session.run(['bus.jpg'])
            self.assertFalse(session.closed)
            self.assertIsNone(session.proc)

    def test_profiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name,tiles in [('lfm',8),('yolo',20)]:
                cache = Path(tmp)
                host = {'driver':'a'}
                path,record,hit,_ = e.profile(name,host,cache)
                self.assertEqual(record['tiles'],tiles)
                self.assertFalse(hit)
                path.write_text(json.dumps(record))
                self.assertTrue(e.profile(name,host,cache)[2])
                self.assertFalse(e.profile(name,{'driver':'b'},cache)[2])
                path.write_text('{')
                self.assertFalse(e.profile(name,host,cache)[2])
                path.write_text(json.dumps(dict(record,tiles=4)))
                self.assertFalse(e.profile(name,host,cache)[2])
                with patch.object(e.route,'bindings',return_value={}):
                    with self.assertRaises(ValueError):
                        e.profile(name,host,cache)

    def test_unsupported(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp)/'model.safetensors'
            file.write_bytes((2).to_bytes(8,'little')+b'{}')
            with self.assertRaises(ValueError):
                e.resolve(file)
            self.assertEqual(e.resolve(e.H/'inputs/renamed.bin'),'yolo')
            with self.assertRaises(ValueError):
                e.prepare('lfm',[''],16,Path(tmp))

    def test_bad_output(self):
        plan = e.read(e.H/'lfm-plan.json')
        plan['performance']['8']['rows'][0]['ids'] = [42]
        with self.assertRaises(ValueError):
            e.choose('lfm',plan)


def live(names):
    initial = e.core.p.current_mode()
    for name in names:
        fixture = e.read(e.L/'results.json')['8'][0]
        inputs = [fixture['prompt'],'What is the capital of France?'] if name=='lfm' else [str(e.V/'bus.jpg')]
        with tempfile.TemporaryDirectory() as temp:
            baseline = e.read(e.H/(name+'-plan.json'))
            expected = baseline['performance'][str(baseline['selected'])]['rows'][0]
            key = 'ids' if name=='lfm' else 'sha'
            runs = []
            for phase in ['miss','hit']:
                result = e.run(name,inputs,cache=Path(temp))
                assert result['cache']==phase and result['tiles']==baseline['selected']
                assert result['rows'][0][key]==expected[key]
                assert e.core.p.current_mode()==initial
                runs.append(result)
                print(name,phase,round(result['wall_s'],2),result['tiles'],round(result['peak_worker_mib']),
                      round(result['rows'][0]['ms'],1),flush=True)
            assert [r[key] for r in runs[0]['rows']]==[r[key] for r in runs[1]['rows']]
            (e.ROOT/('qa-'+name+'.json')).write_text(json.dumps(runs,indent=2))
            print('PASS',name,flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Checks require assertions')
    if len(sys.argv)>1:
        live(sys.argv[1:])
    else:
        unittest.main()
