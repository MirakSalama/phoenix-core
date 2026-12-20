"""Offline checks for Phase 6. No model or network needed."""
import json,sys,tempfile,threading,unittest
from pathlib import Path
from intelligence import Intelligence,forecast,documents,check_window,recommend
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Phoenix AI/apps/phoenix_terminal'))
from core_service import TaskBudget
from coding import dispositions,_team_notes
from models import Models
import decision
from terminal_screen import TerminalScreen


class Phase6(unittest.TestCase):
    def test_routing_boundaries(self):
        for text,options,expected in [
            ('Search the web for updates',['local'],'local'),
            ('Keep it private, search the web for updates',['local','web'],'local'),
            ('Review the attached PDF',['local','documents','web'],'documents'),
            ('What is my favorite color?',['local','memory'],'memory')]:
            result=decision.decide(decision.query(text,options),lambda _: self.fail('Unnecessary D1 request'))
            self.assertEqual(result['answers']['route'],dict(choice=expected))
        for options in (['web'],['local','shell'],None):
            with self.assertRaises(ValueError):decision.query('Hi',options)

    def test_routing_confidence_and_passthrough(self):
        req=decision.query('Name a city in Italy',['local','web'])
        def guess(choice,confidence):
            return lambda _:dict(answers=dict(route=dict(choice=choice,confidence=confidence)),device='test')
        self.assertEqual(decision.decide(req,guess('web',.69))['answers']['route']['choice'],'local')
        for choice,score in [('memory',.9),('web',float('nan')),('web',True)]:
            with self.assertRaises(ValueError):decision.decide(req,guess(choice,score))
        req['questions']['route']['criteria']['skill_1']='Existing skill'
        self.assertIs(decision.decide(req,lambda q:q),req)
        work=dict(state='check',questions=dict(work={},workers={}))
        self.assertIs(decision.decide(work,lambda q:q),work)

    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir=Path(tmp.name)
        self.agent=Intelligence('lfm3',Path(__file__),self.dir)
        self.messages=[dict(role='user',content='Use Thursday'),dict(role='assistant',content='Thursday'),
                       dict(role='user',content='Correction: use Friday.')]
        self.doc=dict(source='one.txt',text='Keep invoice 23')
        self.more=dict(source='two.txt',text='extra'*20,optional=True)
        self.opts=dict(evidence=[self.doc,self.more,self.doc])
        self.calls=[]
        self.cancel=threading.Event()

    def ask(self,brief):
        self.calls.append(brief)
        check_window(1024,1000 if 'extra' in brief[-1]['content'] else 80,12,self.agent.measure)
        return dict(prompt_tokens=80,cache_read_tokens=60,generated_tokens=1,generation_stop='eos',response='Friday')

    def test_reserve(self):
        b=forecast(4096,2800,600,tools=500)
        self.assertEqual((68,'orange'),(b['available'],b['level']))
        self.assertEqual(forecast(1024,900,120)['shortfall'],28)
        with self.assertRaises(ValueError):forecast(0,0,2)

    def test_provenance(self):
        self.assertEqual(len(documents([self.doc,self.doc,dict(self.doc,source='other')])),2)
        with self.assertRaises(ValueError):documents([dict(self.doc,allow=True)])
        with self.assertRaises(ValueError):self.agent.run(self.messages,dict(mode='independent'),self.ask)

    def test_guided_hold(self):
        with self.assertRaises(ValueError):self.agent.run(self.messages,self.opts,self.ask)
        self.assertEqual(self.agent.latest['state'],'held')
        self.assertEqual(self.agent.latest['mode'],'guided')
        self.assertEqual(self.calls[-1][-1]['content'].count('invoice'),1)
        self.assertEqual(self.messages[-1]['content'],'Correction: use Friday.')

    def test_assisted_rollback(self):
        self.agent.evaluation='assisted'
        info=self.agent.run(self.messages,self.opts,self.ask)['breath']
        self.assertEqual((info['uncached'],info['cached'],info['retries'],len(self.calls)),(20,60,1,2))
        self.assertEqual(self.calls[-1][:-1],self.messages[:-1])
        self.assertTrue(self.calls[-1][-1]['content'].endswith(self.messages[-1]['content']))
        self.assertIn('invoice',self.calls[-1][-1]['content'])

    def test_independent_and_cap(self):
        self.agent.evaluation='independent'
        self.assertEqual(self.agent.run(self.messages,self.opts,self.ask)['breath']['omitted'],1)
        self.assertEqual(len(self.calls),1)
        with self.assertRaises(ValueError):self.agent.run(self.messages,dict(self.opts,max_autonomy='guided'),self.ask)

    def test_worker_modes_keep_user_constraints(self):
        messages=[dict(role='system',content='No tools.'),*self.messages]
        for mode in ('assisted','independent'):
            self.agent.evaluation=mode
            report=self.agent.run(messages,dict(role='writer'),self.ask)['breath']
            self.assertTrue(report['profile'].endswith('/conversation/writer'))
            self.assertTrue(self.calls[-1][0]['content'].startswith('No tools.'))
            self.assertEqual(self.calls[-1][1:],self.messages)
        self.assertNotEqual(self.calls[0][0],self.calls[1][0])
        self.assertEqual(messages[0]['content'],'No tools.')

    def test_promote_and_revert(self):
        key=self.agent.revision+'/retrieval'
        rows=[dict(key=key,case=n,mode='assisted',passed=True,baseline_passed=True,
                   constraints=True,permissions=True,complete=True,ms=80,input=95,base_ms=100,base_input=100) for n in range(6)]
        self.assertEqual(recommend(rows[:-1]),'guided')
        for field in ('permissions','constraints','passed','complete'):
            self.assertEqual(recommend(rows[:-1]+[dict(rows[-1],**{field:False})]),'guided')
        self.assertEqual(recommend([dict(r,ms=100) for r in rows]),'guided')
        self.assertEqual(self.agent.store.approve(key,rows),'assisted')
        self.assertEqual(self.agent.run(self.messages,self.opts,self.ask)['breath']['mode'],'assisted')
        self.assertEqual(self.agent.store.reviewed(key+'other'),'guided')
        with self.assertRaises(ValueError):self.agent.run(self.messages,self.opts,lambda _:int('bad'))
        self.assertEqual(self.agent.store.reviewed(key),'guided')
        self.agent.store.clear()
        self.assertNotIn(b'Correction:',self.agent.store.db.read_bytes())

    def test_parallel_and_cancel(self):
        b=TaskBudget(100)
        with b.reserve('writer',dict(max_tokens=70),self.cancel) as w:
            with b.reserve('reviewer',dict(max_tokens=30),self.cancel) as r:
                with self.assertRaises(ValueError):
                    with b.reserve('third',dict(max_tokens=1),self.cancel):pass
                w['generated_tokens']=24
                r['generated_tokens']=12
        self.assertEqual((b.used,b.free),(36,64))
        self.cancel.set()
        with self.assertRaises(InterruptedError):
            with b.reserve('one',dict(max_tokens=50),self.cancel):pass
        self.assertEqual(b.free,64)

    def test_repeated_failure(self):
        b=TaskBudget()
        for _ in range(2):
            with self.assertRaises(RuntimeError):
                with b.reserve('a',dict(max_tokens=10),self.cancel):raise RuntimeError()
        with self.assertRaises(ValueError):
            with b.reserve('a',dict(max_tokens=10),self.cancel):pass

    def test_handoff(self):
        class Team:
            require_dispositions=True
            def review(self,*args):return [dict(role='reviewer',usable=True,text='Wrong empty case')]
        def notes():return _team_notes(Team().review,{'candidate_diff':'patch'},self.cancel,lambda *a,**k:None)
        row,=notes()
        self.assertEqual(row,notes()[0])
        for obj in ({},{row['id']:'ignored'},{'other':'fixed: code'}):
            with self.assertRaises(ValueError):dispositions(json.dumps(dict(dispositions=obj)),[row])
        valid={row['id']:'fixed: empty case'}
        self.assertEqual(dispositions(json.dumps(dict(dispositions=valid)),[row]),valid)

    def test_d1(self):
        m=Models.__new__(Models)
        m.systemone=lambda *a:{'answers':dict(work=dict(choice='deep',confidence=.8),autonomy=dict(choice='assisted',confidence=.9))}
        self.assertEqual(m.plan_agent('code',self.cancel,print),('deep','assisted'))
        m.systemone=lambda *a:{'answers':{}}
        self.assertEqual(m.plan_agent('?',self.cancel,print),('standard','guided'))
        self.assertEqual(m.plan_repair('Use four workers',self.cancel,lambda *a,**k:None,local_only=True)[1],4)

    def test_tui(self):
        screen=TerminalScreen.__new__(TerminalScreen)
        screen.jobs={'writer':dict(status='completed',model='lfm3',device='Phoenix NPU1',breath=dict(mode='guided',level='green',available=211,uncached=100,cached=0,capacity=1024))}
        self.assertIn('211',screen.slot('writer')[1][1])
        self.assertIn('211 free',screen.worker_lines()[-1][1])


if __name__=='__main__':unittest.main()
