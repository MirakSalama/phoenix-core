"""One AC-powered batch. Use --probe for just the short 177 check."""
import argparse
import shutil
import ctypes as c
import json
from pathlib import Path
import subprocess
import sys
import time

H = Path(__file__).resolve().parent
E = H.parent
sys.path[:0] = [str(E/'150_parallel'), str(E/'158_conversations')]
from confirm import r


def ready():
    ac = (c.c_ubyte*12)()
    assert c.windll.kernel32.GetSystemPowerStatus(ac) and ac[0] == 1, 'AC required'
    assert r.idle(), 'NPU busy'
    ram = (c.c_ulonglong*8)()
    ram[0] = c.sizeof(ram)
    assert c.windll.kernel32.GlobalMemoryStatusEx(c.byref(ram))
    print('Free MiB, commit', ram[2] >> 20, ram[4] >> 20)
    assert ram[2] > 3.1*2**30 and ram[4] > 4.5*2**30, 'Insufficient free memory'


def run(probe, controls=None):
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    jobs = [('probe', H/'compare.py', 120)] if probe else [
        ('163', E/'163_full_int8/run.py', 210),
        ('176', H/'compare.py', 240),
        ('177', H/'compare.py', 420),
    ]
    if controls is not None:
        controls = (H/controls).resolve()
        if controls.parent != H or not controls.name.startswith("data-"):
            raise ValueError("Expected a baseline batch from this experiment")
        power = json.loads((controls/'power.json').read_text())
        assert power["initial"] == power["restored"] and power["idle"]
        jobs = jobs[-1:]
    for image in ([H] if probe else [E/'174_predictive', H]):
        for file in ('io_map.py', 'full.xclbin', 'body.bin', 'full.bin',
                     'verify2.bin', 'verify3.bin', 'verify4.bin'):
            assert (image/file).is_file(), image/file
    ready()
    folder = H/time.strftime(('probe-' if probe else 'data-')+'%Y%m%d-%H%M%S')
    folder.mkdir()
    print(folder.name, flush=True)
    if controls is not None:
        # Only run the changed program. Keep the two unaltered control
        # records and the power log from the original run for scoring.
        for name in ('163', '176'):
            for suffix in ('.json','-metrics.json'):
                shutil.copy2(controls/(name+suffix), folder/(name+suffix))
        (folder/'controls.json').write_text(json.dumps(dict(source=controls.name,power=power)))
    state = dict(initial=r.power.current_mode())
    try:
        if state['initial'] != 'performance':
            r.switch('performance', state)
        time.sleep(5)
        for name, script, timeout in jobs:
            ready()
            assert r.power.current_mode() == 'performance'
            with (folder/(name+'.log')).open('w') as log:
                subprocess.run([sys.executable, '-B', '-u', str(script), str(folder), name],
                               stdout=log, stderr=log, timeout=timeout, check=True,
                               creationflags=subprocess.CREATE_NO_WINDOW)
            print(name, 'finished', flush=True)
    finally:
        try:
            if r.power.current_mode() != state['initial']:
                r.switch(state['initial'], state)
        finally:
            time.sleep(4)
            state.update(restored=r.power.current_mode(), idle=r.idle())
            (folder/'power.json').write_text(json.dumps(state, indent=2))
            print(state)
            assert state['restored'] == state['initial'] and state['idle']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--probe', action='store_true')
    group.add_argument('--controls', help='Reuse the 163/176 controls from an earlier batch')
    args = parser.parse_args()
    run(args.probe, args.controls)
