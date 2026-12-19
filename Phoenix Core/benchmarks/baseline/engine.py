"""Phoenix Core local development engine. No CPU or GPU inference fallback."""
import argparse, contextlib, hashlib, json, os, subprocess, sys, tempfile, time, winreg
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[2]/'Phoenix AI/experiments/209_intelligence'))
import route
from registry import H, E, L, V, TEXT, VISION, identify, sha
from route import core

MODELS = {'lfm':TEXT, 'yolo':VISION}
CACHE = ROOT/'profiles'
LOGS = ROOT/'runs'


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def hardware():
    report = core.p.xrt('examine')
    if 'NPU Phoenix' not in report:
        raise RuntimeError('This build requires the Phoenix NPU')
    key = r'SYSTEM\CurrentControlSet\Control\Class\{f01a9d53-3ff6-48d2-9f97-c8a7004be10c}'
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,key) as group:
        for i in range(winreg.QueryInfoKey(group)[0]):
            name = winreg.EnumKey(group,i)
            if not name.isdigit():
                continue
            with winreg.OpenKey(group,name) as dev:
                if winreg.QueryValueEx(dev,'MatchingDeviceId')[0].lower()==r'pci\ven_1022&dev_1502':
                    return dict(driver=winreg.QueryValueEx(dev,'DriverVersion')[0],
                                xrt=hashlib.sha256(report.encode()).hexdigest())
    raise RuntimeError('Cannot identify the Phoenix driver')


def resolve(model):
    path = MODELS[model] if model in MODELS else Path(model).resolve(strict=True)
    if not path.is_file() or path.stat().st_size > TEXT.stat().st_size:
        raise ValueError('Unsupported model file')
    # Fast path for the two installed files. The binding check still hashes the weights.
    for name,installed in MODELS.items():
        if path.samefile(installed):
            return name
    return identify(path)['model']


def choose(name, plan):
    # Reuse the paired decision rule from 207. It labels the challenger "16".
    baseline, challenger = (16,8) if name=='lfm' else (20,16)
    def rows(t):
        if name=='lfm':
            return plan['performance'][str(t)]['rows']
        return [dict(read(V/'runs/yolo'/f'{i}-{t}'/'result.json')['rows'][0],ok=True)
                for i in range(5)]
    a,b = rows(baseline),rows(challenger)
    if len(a)!=5 or len(b)!=5 or any(r['ms']<=0 for r in a+b):
        raise ValueError('Invalid calibration evidence')
    result = core.decide(list(zip(a,b)))
    tiles = challenger if result['tiles']==16 else baseline
    if tiles!=plan['selected']:
        raise ValueError('Selection disagrees with the verified profile')
    return dict(tiles=tiles, baseline=baseline, challenger=challenger,
                challenger_median_saving=result['median_saving'], matched_pairs=len(a))


def profile(name, host, cache):
    source = H/(name+'-plan.json')
    plan = read(source)
    if (plan['model']!=name or plan['mode']!='performance'
            or route.bindings(name)!=plan['bindings']):
        raise ValueError('Model or device program changed. Revalidation required.')
    files = [source,Path(__file__),ROOT/'worker.py',Path(core.__file__),Path(route.__file__),
             Path(core.p.__file__)]
    if name=='lfm':
        files += [ROOT/'wide.py',E/'010_lfm25_npu_chat.py',E/'local_context.py']
    else:
        files += [ROOT/'vision.py',*[V/'runs/yolo'/f'{i}-{t}'/'result.json'
                                    for i in range(5) for t in (16,20)]]
    record = dict(model=name,mode='performance',hardware=host,source_hashes=[sha(f) for f in files],
                  **choose(name,plan))
    path = cache/(name+'.json')
    try:
        hit = read(path)==record
    except (FileNotFoundError,ValueError):
        hit = False
    return path, record, hit, plan['performance'][str(record['tiles'])]['rows'][0]


def prepare(name, inputs, limit, temp):
    if not inputs or len(inputs)>8:
        raise ValueError('Provide 1 to 8 independent requests')
    if name=='lfm':
        if not 1<=limit<64 or any(not s.strip() or len(s)>1024 for s in inputs):
            raise ValueError('Expected short prompts and an output limit from 1 to 63')
        return [dict(prompt=s,limit=limit) for s in inputs]
    import numpy as np
    from PIL import Image,ImageOps
    jobs = []
    for i,path in enumerate(inputs):
        with Image.open(path) as img:
            if img.width*img.height>24000000:
                raise ValueError('Image exceeds 24 megapixels')
            rgb = ImageOps.pad(img.convert('RGB'),(640,640),color=(114,114,114))
        target = temp/f'{i}.npy'
        np.save(target,np.rint(np.asarray(rgb)*(64/255)).clip(-128,127).astype('i1'))
        jobs.append(dict(pixels=str(target)))
    return jobs


def reference(name, row):
    if name=='lfm':
        fixture = read(L/'results.json')['8'][0]
        if row['ids']!=fixture['ids']:
            raise ValueError('Reference mismatch')
        return dict(prompt=fixture['prompt'],limit=len(row['ids']),expected=row['ids'])
    return dict(pixels=str(V/'yolo-bus.npy'),expected=row['sha'])


def launch(folder, record, jobs):
    payload = dict(model=record['model'],tiles=record['tiles'],jobs=jobs)
    proc = subprocess.run([core.p.PYTHON,'-B','-X','utf8',ROOT/'worker.py',folder],
                          input=json.dumps(payload),capture_output=True,encoding='utf8',
                          timeout=60+45*len(jobs),creationflags=subprocess.CREATE_NO_WINDOW)
    logs,marker,out = proc.stdout.partition('RESULT ')
    (folder/'worker.log').write_text(logs+proc.stderr,encoding='utf8')
    if proc.returncode or not marker:
        raise RuntimeError((proc.stderr.strip().splitlines() or [f'NPU worker exit {proc.returncode}'])[-1])
    result = json.loads(out)
    if len(result['rows'])!=len(jobs):
        raise RuntimeError('Incomplete batch')
    return result


def run(model, inputs, limit=16, *, cache=CACHE, inspect=False):
    start = time.perf_counter()
    name = resolve(model)
    path, record, hit, row = profile(name,hardware(),cache)
    summary = {k:v for k,v in record.items() if k!='source_hashes'}
    summary.update(cache='hit' if hit else 'miss',evidence='209' if name=='lfm' else '208',
                   planning_ms=(time.perf_counter()-start)*1000)
    if inspect:
        return summary
    with tempfile.TemporaryDirectory() as tmp:
        jobs = prepare(name,inputs,limit,Path(tmp))
        if not hit:
            jobs.insert(0, reference(name,row))
        folder = LOGS/str(time.time_ns())
        folder.mkdir(parents=True)
        with contextlib.redirect_stdout(sys.stderr),core.performance():
            result = launch(folder,record,jobs)
    if not hit:
        check = result['rows'].pop(0)
        if check.get('ids',check.get('sha'))!=jobs[0]['expected']:
            raise ValueError('Output differs from verified reference')
        cache.mkdir(parents=True,exist_ok=True)
        pending = path.with_suffix(f'.{os.getpid()}.pending')
        pending.write_text(json.dumps(record,indent=2))
        pending.replace(path)
        summary['verification_ms'] = check['ms']
    summary.update(result,wall_s=time.perf_counter()-start)
    metrics = dict(summary,rows=[{k:v for k,v in r.items() if k in
                   ('ms','first_ms','decode_tps','calls')} for r in result['rows']])
    (folder/'metrics.json').write_text(json.dumps(metrics,indent=2))
    return summary


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',help='lfm, yolo or a verified checkpoint path')
    parser.add_argument('inputs',nargs='*',help='short prompts or image files')
    parser.add_argument('--limit',type=int,default=16)
    parser.add_argument('--inspect',action='store_true',help='show plan without starting inference')
    args = parser.parse_args()
    try:
        print(json.dumps(run(args.model,args.inputs,args.limit,inspect=args.inspect),indent=2))
    except Exception as exc:
        parser.exit(1,f'Phoenix Core rejected the request. {exc}\n')
