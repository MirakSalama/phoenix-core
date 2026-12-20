"""Phoenix Flow. Select only installed, verified Phoenix NPU programs."""
from statistics import median


def prefill_choice(samples):
    """Retain native batching unless scalar consistently clears the paired noise guard."""
    if not isinstance(samples,list) or len(samples)!=5 or any(
            not isinstance(pair,list) or len(pair)!=2 or
            any(type(x) not in (int,float) or not 0<x<60000 for x in pair) for pair in samples):
        raise ValueError('Invalid prefill calibration')
    gains=[1-scalar/batch for batch,scalar in samples]
    saving=median(gains)
    mad=median(abs(g-saving) for g in gains)
    return 'scalar' if saving>=.05 and saving>3*mad and min(gains)>0 else 'batched'

PROGRAMS = {
    **{name:{16:'ternary'} for name in ('bonsai2','bonsai4','bonsai9','bonsai27')},
    'lfm': {8:'batched-history', 16:'scalar-short'},
    'lfm350': {8:'native-prefill'},
    'lfm3': {20:'shared-int8'},
    'gemma': {20:'joined-int8'},
    'denoise': {20:'packed-luma'},
    'yolo': {16:'full-return', 20:'full-return'},
    'vl-image': {20:'reuse-projections'},
    'vl': {8:'visual-decode'},
}


def stage(program, tiles):
    if type(tiles) is not int or tiles not in PROGRAMS.get(program, {}):
        raise ValueError('No verified NPU program for this layout')
    return dict(program=program, tiles=tiles, strategy=PROGRAMS[program][tiles])


def image_width(rows):
    # 215 has only two scenes. Require the approved build to win on both,
    # including against 214, with identical features and both answers.
    cases = {(r['scene'], r['model'], r['tiles']): r for r in rows}
    if len(rows)!=8 or len(cases)!=8:
        raise ValueError('Incomplete visual comparisons')
    for scene in ('bus', 'dog'):
        best = cases[scene,215,20]
        for version, width in ((214,16),(214,20),(215,16)):
            other = cases[scene,version,width]
            if (not best['sha'] or not best['answers'] or best['sha']!=other['sha']
                    or best['answers']!=other['answers']
                    or not 0 < best['vision_s'] < other['vision_s']):
                raise ValueError('Unverified visual strategy')
    return 20


def classify(name, job, image_key=None, current=None):
    if name=='vl':
        if image_key is None:
            if current is None:
                raise ValueError('Start the conversation with an image')
            return 'follow-up'
        return 'cached-image' if image_key==current else 'new-image'
    if name=='denoise':
        return {16:'small', 80:'full'}[job['patch_count']]
    if name=='gemma':
        return 'short' if len(job['prompt'].encode('utf8'))<=64 else 'mixed'
    if name=='yolo':
        return 'detection'
    if name=='lfm350':
        return 'independent'
    if name not in ('lfm','lfm3') and not name.startswith('bonsai'):
        raise ValueError('Unsupported workload')
    if job.get('reset'):
        return 'independent'
    return 'resume' if job.get('resume') else 'conversation'


def schedule(record, job, image_key=None, current=None):
    name = record['model']
    kind = classify(name, job, image_key, current)
    if name=='vl':
        steps = [stage('vl',record['decode_tiles'])]
        if kind=='new-image':
            steps.insert(0, stage('vl-image',record['tiles']))
        workload = 'vision-language'
    else:
        width = record['scenarios'][kind] if 'scenarios' in record else record['tiles']
        steps = [stage(name,width)]
        workload = 'vision' if name in ('yolo','denoise') else 'text'
    return dict(workload=workload, scenario=kind, stages=steps)


def completed(decision, row):
    """Include the choices that can only be made with the resident token state."""
    stage = decision['stages'][-1]
    if stage['program'] in ('lfm3','lfm','vl'):
        stage['prefix'] = row.get('prefix_source') or ('live' if row.get('cache_read_tokens') else 'fresh')
    if stage['program'].startswith('bonsai'):
        if row.get('kernel'):stage['kernel']=row['kernel']
        stage.update(strategy=row['strategy'],dominant=row['dominant'],auxiliary_tiles=8,calibration_hit=row['calibration_hit'],
                     matrix_group=row['matrix_group'],vector_group=row['vector_group'])
    if 'prefill_batch_tokens' in row:
        stage['prefill'] = 'four-token' if row['prefill_batch_tokens'] else 'single-token'
    if 'adaptive_steps' in row:
        stage['history'] = 'adaptive' if row['adaptive_steps'] else 'standard'
    if 'prefill' in row:
        stage['prefill']=row['prefill']
        if row['prefill']=='scalar':
            stage['strategy']='scalar-history'
    return decision


def prompt188(ids, previous, consumed, cursor, checkpoint):
    """Plan after tokenization. Reserve the final prompt token for selection."""
    follows = previous and len(ids)>len(previous) and tuple(ids[:len(previous)])==previous
    if follows and 0<cursor==len(consumed)<len(ids) and ids[:cursor]==consumed:
        source, reused = 'live', cursor
    elif follows and checkpoint and 0<checkpoint<=len(previous):
        source, reused = 'checkpoint', checkpoint
    else:
        source, reused = 'fresh', 0
    eligible = len(ids)-reused-1
    batched = eligible//4*4 if eligible>=8 else 0
    return source, reused, range(reused,reused+batched,4)
