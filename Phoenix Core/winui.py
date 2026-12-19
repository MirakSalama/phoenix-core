"""Opt-in Phoenix AI worker. Same newline-delimited protocol as the portable app."""
import contextlib
import json
import sys
import traceback
from client import open_chat
from gemma4_npu_chat import emit


def serve(chat):
    emit('ready',capacity=chat.capacity)
    for line in sys.stdin:
        job=json.loads(line)
        if job['kind']=='shutdown':break
        request=job['id']
        def forecast(info):
            if info['state'] in ('active','held'):
                emit('breath',id=request,breath=info)
        chat.policy.notice=forecast
        try:
            if job['kind']!='chat' or any(job.get(k) for k in ('tools','thinking','response_schema','stop','require_complete')):
                raise ValueError('Core preview supports plain text chat only.')
            # Leave space for the prompt. The desktop already owns continuation.
            limit=min(job.get('max_tokens',96),chat.capacity//2)
            result=chat.respond(job['messages'],limit,options=job.get('phoenix'),
                on_text=lambda text,replace:emit('chunk',id=request,text=text,replace=replace))
            emit('reply',id=request,**result)
        except ValueError as error:
            emit('error',id=request,text=str(error))

if __name__=='__main__':
    try:
        with contextlib.redirect_stdout(sys.stderr):
            chat=open_chat(sys.argv[1] if len(sys.argv)>1 else 'lfm3')
            try:
                serve(chat)
            finally:
                chat.close()
    except Exception as exc:
        traceback.print_exc()
        emit('fatal',text=str(exc))
        sys.exit(1)
