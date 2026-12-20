"""One loopback listener, one Core session. Model selection is fixed at startup."""
import argparse
import datetime
import hmac
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
from client import MODELS,open_chat,render_chat,engine,app,transcript
sys.path.append(str(app))


def advise(text,routes):
    """Only classify. Clients retain responsibility for tools, permissions and evidence."""
    from apps.phoenix_terminal import decision,transport
    query=decision.query(text,routes)
    started=time.perf_counter()
    result=transport.exchange("d1",dict(query=query),threading.Event(),lambda _:None)
    if not result.get("success"):
        raise RuntimeError("Shared D1 unavailable")
    data=result["data"]
    answer=data["answers"]["route"]
    if answer["choice"] not in routes:
        raise RuntimeError("Unexpected routing choice")
    return dict(route=answer["choice"],source=data["source"],device=data["device"],
                elapsed_ms=round(1000*(time.perf_counter()-started),2))


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args): pass

    def log_request(self,code='-',size='-'):
        # Route only. Omit prompts, query parameters and credentials.
        route=self.path.partition('?')[0]
        if route in ('/health','/v1/health'): return
        print(self.command,ascii(route[:80]),code,file=sys.stderr,flush=True)

    def send_json(self,obj,status=200):
        data=json.dumps(obj).encode()
        self.send_response(status)
        self.send_header('Content-Type','application/json')
        self.send_header('Content-Length',str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def fail(self,message,status=400):
        error=message if self.path.startswith('/api/') else dict(message=message,type='invalid_request_error')
        self.send_json(dict(error=error),status)

    def allowed(self):
        auth=self.headers.get('Authorization','').encode()
        return (self.headers.get('Host','').partition(':')[0] in ('localhost','127.0.0.1')
                and not self.headers.get('Origin') and (not self.server.keys or
                any(hmac.compare_digest(auth,k) for k in self.server.keys)))

    def do_GET(self):
        s=self.server
        path=self.path.partition('?')[0]
        if path in ('/health','/v1/health'):
            return self.send_json(dict(status='ok' if not s.chat.session.closed else 'failed',model=s.name))
        if not self.allowed(): return self.fail('Forbidden',403)
        if path=='/phoenix/status':
            return self.send_json(dict(model=s.name,active=s.lock.locked(),breath=s.chat.policy.latest))
        if path in ('/v1/models','/models','/api/v0/models'):
            model=dict(id=s.name,object='model',owned_by='phoenix-npu',created=s.created)
            if path.startswith('/api/'):
                model.update(type='llm',state='loaded',max_context_length=s.ctx,loaded_context_length=s.ctx)
            return self.send_json(dict(object='list',data=[model]))
        if path=='/api/tags':
            return self.send_json(dict(models=[dict(name=s.name,model=s.name,modified_at=s.modified)]))
        if path=='/slots':
            return self.send_json([dict(id=0,n_ctx=s.ctx,is_processing=s.lock.locked())])
        if path=='/props' and s.raw:
            return self.send_json(dict(model_path=str(s.model_path),total_slots=1,cache=s.chat.model.cache_status,
                default_generation_settings=dict(n_ctx=s.ctx,params=dict(temperature=0)),
                chat_template=getattr(s.chat,'template',None) or engine.LFM3.with_name('chat_template.jinja').read_text(encoding='utf8'),
                modalities=dict(vision=False,audio=False)))
        self.fail('Unsupported route',404)

    def do_POST(self):
        if not self.allowed(): return self.fail('Forbidden',403)
        self.connection.settimeout(60)
        self.started=False
        self.disconnected=False
        try:
            size=int(self.headers.get('Content-Length',0))
            if not 0<size<=1048576 or self.headers.get('Transfer-Encoding'):
                raise ValueError('Invalid payload size')
            req=json.loads(self.rfile.read(size))
            if not isinstance(req,dict): raise ValueError('Expected an object')
            self.route(self.path.partition('?')[0],req)
        except (ConnectionError,TimeoutError): return
        except (ValueError,TypeError,KeyError,OverflowError,RecursionError) as exc:
            if not self.started: self.fail(str(exc))
        except Exception:
            import traceback
            traceback.print_exc()
            if not self.started: self.fail('Core worker unavailable. No fallback.',503)

    def route(self,path,req):
        s=self.server
        chat=s.chat
        if path=='/phoenix/route':
            return self.send_json(advise(req['text'],req['routes']))
        if s.raw:
            if path=='/tokenize':
                return self.send_json(dict(tokens=chat.tokenizer.encode(req['content'],add_special_tokens=req.get('add_special',False)).ids))
            if path=='/detokenize':
                return self.send_json(dict(content=chat.tokenizer.decode(req['tokens'],skip_special_tokens=False)))
            if path=='/apply-template':
                return self.send_json(dict(prompt=getattr(chat,'render',render_chat)(transcript(req['messages']))))
        if req.get('model',req.get('name',s.name)) not in (s.name,s.name+':latest'):
            return self.fail('Model is not loaded',404)
        if path=='/api/show':
            return self.send_json(dict(capabilities=['completion'],model_info={'phoenix.context_length':s.ctx}))
        ollama=path in ('/api/generate','/api/chat')
        native=path in ('/completion','/completions')
        plain=path=='/v1/completions'
        if not (ollama or native or plain or path in ('/v1/chat/completions','/chat/completions','/api/v0/chat/completions')):
            return self.fail('Unsupported route',404)
        if (any(req.get(k) for k in ('tools','grammar','json_schema','image_data','logit_bias','n_probs',
                  'images','format','raw','suffix','logprobs','context','template','functions')) or
                req.get('response_format') not in (None,{'type':'text'}) or req.get('n',1)!=1):
            raise ValueError('Only single plain text generations are supported')
        options=(req.get('options') or {}) if ollama else req
        if not isinstance(options,dict): raise ValueError('Invalid options')
        limit=options.get('num_predict' if ollama else 'n_predict',req.get('max_completion_tokens',req.get('max_tokens',96)))
        if limit is None: limit=96
        if type(limit)!=int or (limit<=0 and not (native or ollama)):
            raise ValueError('Invalid output limit')
        unlimited=limit<=0
        limit=min(limit if limit>0 else s.ctx,s.ctx-1)
        stops=options.get('stop') or []
        if isinstance(stops,str): stops=[stops]
        if not isinstance(stops,list) or not all(isinstance(t,str) and t for t in stops):
            raise ValueError('Invalid stop')
        stream=req.get('stream',ollama)
        if type(stream)!=bool: raise ValueError('Invalid stream option')
        if native or plain:
            if not s.raw: raise ValueError('Raw completions require LFM3 or Bonsai')
            ids=req['prompt']
            if isinstance(ids,str): ids=chat.tokenizer.encode(ids,add_special_tokens=False).ids
        else:
            messages=req.get('messages')
            if path=='/api/generate':
                messages=[dict(role='user',content=req['prompt'])]
                if req.get('system'): messages.insert(0,dict(role='system',content=req['system']))
            messages=transcript(messages)
        if native or plain:
            if not isinstance(ids,list) or not 0<len(ids)<s.ctx or any(type(i)!=int or not 0<=i<getattr(chat,'vocab_size',128000) for i in ids):
                raise ValueError('Invalid tokens or context too long')
            limit=min(limit,s.ctx-len(ids))
            if unlimited:
                from local_context import response_budget
                limit=response_budget(chat.capacity,len(ids),limit)
        now=time.time_ns()
        base=dict(id=('cmpl-' if plain else 'chatcmpl-')+str(now),created=now//10**9,model=s.name,
                  object='text_completion' if plain else 'chat.completion.chunk' if stream else 'chat.completion')

        def emit(obj):
            # Drain the worker even when a streaming client cancels mid-generation.
            if self.disconnected: return
            try:
                if not self.started:
                    self.started=True
                    self.send_response(200)
                    self.send_header('Content-Type','application/x-ndjson' if ollama else 'text/event-stream')
                    self.end_headers()
                data=json.dumps(obj).encode() if obj is not None else b'[DONE]'
                self.wfile.write(data+b'\n' if ollama else b'data: '+data+b'\n\n')
                self.wfile.flush()
            except OSError: self.disconnected=True

        def packet(text,finish=None):
            if ollama:
                obj=dict(model=s.name,created_at=stamp(),done=finish is not None)
                if path=='/api/chat': obj.update(message=dict(role='assistant',content=text))
                else: obj.update(response=text)
                return obj
            if native: return dict(index=0,id_slot=0,content=text,tokens=[],stop=finish is not None)
            choice=dict(index=0,finish_reason=finish)
            if plain: choice.update(text=text)
            elif stream: choice.update(delta={} if finish else dict(role='assistant',content=text))
            else: choice.update(message=dict(role='assistant',content=text))
            return dict(base,choices=[choice])

        sent=[]
        def chunk(part):
            if part:
                sent.append(part)
                emit(packet(part))
        callback=chunk if stream and not stops else None
        phoenix=req.get('phoenix')
        routing=None
        if isinstance(phoenix,dict) and 'routes' in phoenix:
            if plain or native or messages[-1]['role']!='user':
                raise ValueError('Routing requires a user message')
            routing=advise(messages[-1]['content'],phoenix.pop('routes'))
        with s.lock:
            start=time.perf_counter_ns()
            if s.raw and (native or plain):
                if native and not req.get('cache_prompt'): chat.consumed=[]
                result=chat.policy.run([dict(role='user',content='')],None,
                    lambda _:chat.respond_ids(ids,limit,on_text=callback))
            elif s.raw and not hasattr(chat,'template'):
                # LFM3 can revise the entire visible prefix after a late closing
                # reasoning tag. HTTP streams cannot retract bytes like WinUI can.
                # Keep raw IDs for accounting, but emit only the final visible answer.
                result=chat.respond(messages,limit,options=req.get('phoenix'))
            else:
                result=chat.respond(messages,limit,on_text=(lambda part,replace: chunk(part)) if callback else None,
                                    options=req.get('phoenix'))
            duration=time.perf_counter_ns()-start
        text=result['response']
        cut=min([text.find(t) for t in stops if t in text]+[len(text)])
        reason='word' if cut<len(text) else 'eos' if result['stopped_on_eos'] else 'limit'
        text=text[:cut]
        if stream:
            prefix=''.join(sent)
            if not text.startswith(prefix): raise RuntimeError('Decoder changed emitted text')
            chunk(text[len(prefix):])
        finish='length' if reason=='limit' else 'stop'
        out=packet('' if stream else text,finish)
        n=result['generated_tokens']
        p=result['prompt_tokens_processed']
        total=result['prompt_tokens']
        ms=result['time_to_first_token_s']*1000
        rate=result['decode_tokens_per_s'] or 0
        if native:
            timings=dict(prompt_n=p,prompt_ms=ms,prompt_per_token_ms=ms/max(1,p),prompt_per_second=1000*p/max(ms,1),
                         predicted_n=n,predicted_per_second=rate,predicted_ms=1000*max(n-1,0)/max(rate,1),predicted_per_token_ms=1000/max(rate,1))
            out.update(stop_type=reason,tokens=result['generated_ids'] if reason!='word' else [],
                       tokens_predicted=n,tokens_evaluated=p,tokens_cached=result['cache_read_tokens'],timings=timings,truncated=False)
        elif ollama:
            out.update(done_reason=finish,total_duration=duration,prompt_eval_count=p,eval_count=n)
        else:
            out.update(usage=dict(prompt_tokens=total,completion_tokens=n,total_tokens=total+n))
            if path.startswith('/api/v0/'):
                out.update(stats=dict(tokens_per_second=rate,time_to_first_token=ms/1000))
        out['phoenix']=dict(device=result['device'],flow=result['flow'],breath=result['breath'],decode_tokens_per_s=rate,
                            time_to_first_token_s=ms/1000,cache_read_tokens=result['cache_read_tokens'],
                            generated_ids=result['generated_ids'] if reason!='word' else [])
        if routing is not None: out['phoenix']['routing']=routing
        if stream:
            emit(out)
            if not native and not ollama: emit(None)
        else: self.send_json(out)


def serve(alias,port,*,keys=(),model_path=None,context=None,shutdown_on_eof=False,evaluation=None):
    name,binding,capacity=MODELS[alias]
    with ThreadingHTTPServer(('127.0.0.1',port),Handler) as server:
        server.name=model_path.name if model_path else name
        server.keys=[('Bearer '+key).encode() for key in keys]
        server.lock=threading.Lock()
        server.created=int(time.time())
        server.modified=stamp()
        server.model_path=model_path or engine.MODELS.get(binding)
        server.ctx=context or capacity
        server.raw=binding=='lfm3' or binding in engine.bonsai.PATHS
        server.chat=open_chat(alias,evaluation=evaluation)
        try:
            if shutdown_on_eof:
                def watch():
                    sys.stdin.read()
                    server.shutdown()
                threading.Thread(target=watch,daemon=True).start()
            print('Phoenix Core ready',server.server_port,server.name,flush=True)
            server.serve_forever()
        finally:
            with server.lock:
                server.chat.close()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',choices=MODELS,default='230m')
    parser.add_argument('--host',choices=['127.0.0.1','localhost'],default='127.0.0.1')
    parser.add_argument('--port',type=int,default=8645)
    parser.add_argument('--api-key')
    parser.add_argument('--shutdown-on-eof',action='store_true')
    parser.add_argument('--evaluate-mode',choices=['guided','assisted','independent'],help='Offline QA only. No persistent learning.')
    args=parser.parse_args()
    serve(args.model,args.port,keys=[args.api_key] if args.api_key else [],shutdown_on_eof=args.shutdown_on_eof,
          evaluation=args.evaluate_mode)


if __name__=='__main__':
    main()
