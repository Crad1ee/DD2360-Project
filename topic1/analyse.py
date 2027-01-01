"""Verify the paired in-training profiles and export tables. Python 3.9+, no GPU."""
import csv
import hashlib
import io
import re
import sys
from pathlib import Path
from statistics import mean

from instrument import generate

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SITES = dict(qkv=12, proj=12, up=12, down=12, head=1)
PHASES = ('update', 'forward', 'clear', 'backward', 'optimizer')
METRICS = ['sm__inst_executed_pipe_tensor.sum', 'sm__throughput.avg.pct_of_peak_sustained_elapsed',
           'dram__throughput.avg.pct_of_peak_sustained_elapsed',
           'sm__warps_active.avg.pct_of_peak_sustained_active', 'launch__registers_per_thread']


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def projection(txt, mode):
    header = txt.index('Range,Style,')
    rows = list(csv.DictReader(io.StringIO(txt[header:].split('\n\n')[0])))
    times = {}
    for r in rows:
        key = r['Range'].lstrip(':')
        check(key not in times and key in (*SITES, *PHASES), f'Unexpected NVTX row {key}')
        count = 5 * SITES.get(key, 1)
        check(int(r['Range Instances']) == count, f'{key}: incorrect number of ranges')
        if key in SITES:
            check(int(r['Total GPU Ops']) == count * (3 if mode == 4 else 1),
                  f'{key}: missing GEMM or casts')
        times[key] = int(r['Total Proj Time (ns)']) / 5e6
        check(times[key] > 0, f'{key}: invalid duration')
    check(set(times) == set(SITES).union(PHASES), 'Incomplete NVTX tree')
    times['linear'] = sum(times[s] for s in SITES)
    check(times['linear'] < times['forward'] < times['update'], 'Bad projection nesting')
    return times


def kernels(txt, mode):
    start = txt.index('Time (%),Total Time (ns),Instances,')
    rows = list(csv.DictReader(io.StringIO(txt[start:])))
    selected = ('wmma_v4<','fp32_to_fp16') if mode else ('matmul_forward_kernel4(',)
    result = []
    for key in selected:
        hits = [r for r in rows if key in r['Name']]
        calls = sum(int(r['Instances']) for r in hits)
        check(calls == (490 if key == 'fp32_to_fp16' else 245), f'Wrong kernel count for {key}')
        result.append((mode,key.rstrip('(<'),calls//5,sum(int(r['Total Time (ns)']) for r in hits)/5e6))
    return result


def counters(txt, mode):
    kernel = 'wmma_v4<' if mode else 'matmul_forward_kernel4('
    check(kernel in txt and all(f'<{i},{n}>' in txt for i,n in enumerate(['update','forward','up'])),
          'Wrong NCU target')
    values = {}
    for name in METRICS:
        found = re.findall(r'^\s*' + re.escape(name) + r'\s+\S+\s+([\d,.]+)\s*$', txt, re.M)
        check(len(found) == 1, f'Missing or duplicated metric {name}')
        values[name] = float(found[0].replace(',', ''))
    check((values[METRICS[0]] > 0) == bool(mode), 'Unexpected Tensor instruction count')
    return values


def training(txt, mode, size=20):
    if size == 20:
        check('TOPIC1 kind=0 warm=5 limit=20' in txt, 'Not an unprofiled run')
        check(('FP16 WMMA V4' if mode else 'FP32 kernel4') in txt, 'Wrong backend')
    if size == 20:
        check(re.search(r'val_num_batches\s*\|\s*7\s*\|',txt), 'Expected seven validation batches')
    for field, value in [('batch size B',4), ('sequence length T',1024), ('num_layers L',12)]:
        check(re.search(re.escape(field)+r'\s*\|\s*'+str(value)+r'\s*\|', txt), field)
    rows = re.findall(r'^step\s+(\d+)/74: train loss ([\d.]+) \(([\d.]+) ms,', txt, re.M)
    check([int(i) for i,_,_ in rows] == list(range(1, size+1)), 'Wrong training window')
    times, losses = [float(t) for _,_,t in rows], [float(v) for _,v,_ in rows]
    reported = float(re.search(r'total average iteration time: ([\d.]+) ms',txt)[1])
    check(min(times) > 0 and abs(mean(times)-reported) < 2e-6, 'Mean time mismatch')
    return times, losses


def provenance(folder):
    env = (folder/'env.txt').read_text()
    hashes = dict((path, sha) for sha,path in re.findall(r'^([0-9a-f]{64})  (\S+)$',env,re.M))
    files = ['train_gpt2_fp32.cu','topic1/collect.sh','topic1/instrument.py','scripts/data.sh']
    files += [str(p.relative_to(ROOT)) for glob in ('llmc/*.h','dev/cuda/wmma*.cuh') for p in ROOT.glob(glob)]
    for name in files:
        check(hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == hashes[name], name)
    generated = generate((ROOT/'train_gpt2_fp32.cu').read_text())
    check(hashlib.sha256(generated.encode()).hexdigest() == hashes['build/topic1.cu'], 'Generated trainer')
    recorded = (ROOT/'results/env.txt').read_text().splitlines()
    checks = (folder/'data.txt').read_text().splitlines()
    for line in (HERE/'reference/data.sha256').read_text().splitlines():
        sha,name = line.split()
        match, = [l.split()[1] for l in recorded if l.startswith(sha+' ') and l.endswith(name)]
        check(match+': OK' in checks, 'Missing data check: '+name)
    if folder.resolve() == HERE/'t4':
        for line in (HERE/'manifest.sha256').read_text().splitlines():
            sha,name = line.split()
            check(hashlib.sha256((HERE/name).read_bytes()).hexdigest()==sha,'Evidence mismatch: '+name)
    return env


def run(folder, dest):
    env = provenance(folder)
    dest.mkdir(parents=True,exist_ok=True)
    def table(name, keys, data):
        with (dest/(name+'.csv')).open('w',newline='') as f:
            w = csv.writer(f,lineterminator='\n')
            w.writerow(keys.split())
            w.writerows(data)
    def read(n):
        return (folder/n).read_text()
    a,b = [projection(read(f'w{m}-stats.csv'),m) for m in (0,4)]
    work = kernels(read('w0-stats.csv'),0) + kernels(read('w4-stats.csv'),4)
    table('kernels','mode kernel launches_per_step ms_per_step',work)
    ca,cb = [counters(read(f'w{m}-ncu.txt'),m) for m in (0,4)]
    table('ranges','range calls_per_update kernel4_ms V4_ms kernel4_pct V4_pct saved_ms ratio',
          ([k,SITES.get(k,49 if k=='linear' else 1),a[k],b[k],100*a[k]/a['update'],
            100*b[k]/b['update'],a[k]-b[k],a[k]/b[k]] for k in (*SITES,'linear',*PHASES)))
    table('counters','metric kernel4 V4',([k,ca[k],cb[k]] for k in METRICS))
    runs = {tag:training(read(tag+'.txt'),int(tag[0])) for tag in ('0a','4a','4b','0b')}
    table('steps','run step ms loss', ([tag,i,t,v] for tag,(times,loss) in runs.items()
                                      for i,(t,v) in enumerate(zip(times,loss),1)))
    data = []
    for skip in [5,0,10]:
        avg = {k:mean(t[skip:]) for k,(t,_) in runs.items()}
        for s in ('a','b','pooled'):
            t0,t4 = [mean(avg[m+j] for j in ('ab' if s=='pooled' else s)) for m in '04']
            data.append([s,skip+1,20,t0,t4,4096000/t0,4096000/t4,100*(t0/t4-1)])
    table('timing','pair first last kernel4_ms V4_ms kernel4_tokens_s V4_tokens_s gain_pct',data)
    if 'Tesla T4' in env and folder.resolve() == HERE/'t4':
        ref = training((HERE/'reference/upstream.txt').read_text(),0,74)[1]
        delta = max(abs(x-y) for tag in ('0a','0b') for x,y in zip(runs[tag][1],ref))
        check(delta <= 1e-4, 'Upstream loss mismatch')
        print('Max absolute loss difference vs upstream T4, first 20 steps:',delta)
    f = a['linear']/a['update']
    prediction = a['update']/(a['update']-a['linear']+b['linear'])
    print('Linear ms/update:',a['linear'],b['linear'],'baseline fraction:',f)
    print('Fixed remainder speedup:',prediction,'ceiling:',1/(1-f))
    print('Pair A, B and pooled gains (%):',*[round(r[-1],3) for r in data[:3]])


if __name__ == '__main__':
    run(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'t4',
        Path(sys.argv[2]) if len(sys.argv)>2 else HERE/'tables')
