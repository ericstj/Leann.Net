r"""One predeclared alternating-order residual window; run inside the shared CPU mutex."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import statistics
import struct
import subprocess
import time

import run_benchmarks as baseline


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, separators=(',', ':')) + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--vcvars', required=True)
    parser.add_argument('--baseline-assembly', required=True)
    parser.add_argument('--output', default='windows-i7-13800h-residual.json')
    parser.add_argument('--work-directory', default=r'.bench-work\residual')
    args = parser.parse_args()
    root = baseline.ROOT
    plan_path = root / 'bench/results/windows-i7-13800h-residual-plan.json'
    plan = json.loads(plan_path.read_text())
    work = root / args.work_directory
    output = root / 'bench/results' / args.output
    if output.exists():
        raise RuntimeError('This fixed window already has results; refusing an outcome-seeking overwrite.')
    work.mkdir(exist_ok=False)
    assembly = root / 'bench/Leann.Net.Benchmarks/bin/Release/net10.0/Leann.Net.Benchmarks.dll'
    baseline.run(['dotnet', 'build', str(root / 'bench/Leann.Net.Benchmarks/Leann.Net.Benchmarks.csproj'),
                  '-c', 'Release', '--no-restore', '--nologo'])
    before_host = baseline.baseline_host(assembly, args.baseline_assembly)
    assert sha(before_host.parent / 'Leann.Net.dll') == plan['expectedBaselineAssemblySha256']
    env = os.environ.copy()
    env.update(plan['environment'])
    env.pop('LEANN_PROFILE_PASSES', None)
    results = dict(plan=plan, planSha256=sha(plan_path), measuredUtc=datetime.now(timezone.utc).isoformat(),
                   cpu='Intel Core i7-13800H', leannCommit=baseline.upstream.LEANN_COMMIT,
                   faissCommit=baseline.upstream.FAISS_COMMIT, sourceSha256=baseline.source_hashes(),
                   managedBeforeSha256=sha(before_host.parent / 'Leann.Net.dll'),
                   managedAfterSha256=sha(assembly.parent / 'Leann.Net.dll'),
                   benchmarkHostSha256=sha(assembly), compilerFlags='/O2 /std:c++17 /DNDEBUG; no OpenMP; scalar distance adapters',
                   workloads={}, blocks=[], profiles=[])
    for tier in plan['workloads']:
        name = tier['name']
        source = work / f'native-query-{tier["metric"]}.cpp'
        generated = baseline.native_benchmark_source(enable_pq=tier['metric'] == 'ip')
        generated = generated[:generated.rindex('int main(')] + (root / 'bench/native_query.cpp').read_text()
        source.write_text(generated)
        exe = source.with_suffix('.exe')
        baseline.run(f'call "{args.vcvars}" >nul && cl /nologo /EHsc /std:c++17 /O2 /DNDEBUG '
                     f'/I"{baseline.upstream.FAISS}" "{source}" /Fe:"{exe}" /Fo:"{source.with_suffix(".obj")}"', shell=True)
        prefix = root / tier['prefix']
        aux = work / 'pqaux.bin'
        if tier['metric'] == 'ip':
            supplied = json.loads(prefix.with_suffix('.pqdata.json').read_text())
            dims = len(supplied['centroid'])
            with aux.open('wb') as stream:
                stream.write(struct.pack('<II', dims, len(supplied['offsets']) - 1))
                stream.write(struct.pack(f'<{dims}f', *supplied['centroid']))
                stream.write(struct.pack(f'<{len(supplied["offsets"])}I', *supplied['offsets']))
                stream.write(struct.pack(f'<{dims*256}f', *(supplied['pivots'][row*dims+d] for d in range(dims) for row in range(256))))
                stream.write(struct.pack('<Q', len(supplied['codes'])))
                stream.write(bytes(supplied['codes']))
            reference = json.loads(prefix.with_suffix('.native-pq.json').read_text())[0]
        else:
            reference = json.loads(prefix.with_suffix('.native.json').read_text())
        results['workloads'][name] = dict(graphSha256=sha(prefix.with_suffix('.index')),
                                        nativeSourceSha256=sha(source), nativeExecutableSha256=sha(exe),
                                        referenceResults=reference['results'], referenceRecallAt10=reference['recallAt10'])
    save(output, results)

    def command(tier, implementation, destination, passes, control=None):
        prefix = root / tier['prefix']
        if implementation == 'native':
            return [str(work / f'native-query-{tier["metric"]}.exe'), str(tier['count']), str(tier['dimensions']),
                    str(prefix), str(destination), str(plan['warmupPasses']), str(passes), str(work / 'pqaux.bin')]
        host = before_host if implementation == 'before' else assembly
        values = ['dotnet', str(host), str(tier['count']), str(tier['dimensions']), str(prefix), 'query',
                  tier['metric'], str(destination), str(plan['warmupPasses']), str(passes)]
        return values + [str(control)] if control else values

    for block, order in enumerate(plan['blockOrders']):
        tiers = plan['workloads'] if block % 2 == 0 else list(reversed(plan['workloads']))
        for tier in tiers:
            entry = dict(block=block + 1, workload=tier['name'], order=order, runs={})
            results['blocks'].append(entry)
            for implementation in order:
                destination = work / f'{block+1}-{tier["name"]}-{implementation}.json'
                baseline.run(command(tier, implementation, destination, plan['measuredPassesPerBlock']), env=env)
                data = json.loads(destination.read_text())
                assert len(data['queryMs']) == plan['queries'] * plan['measuredPassesPerBlock']
                assert sha((root / tier['prefix']).with_suffix('.index')) == results['workloads'][tier['name']]['graphSha256']
                assert all(set(a) == set(b) for a, b in zip(data['results'], results['workloads'][tier['name']]['referenceResults']))
                if implementation != 'native':
                    assert not data['serverGc'] and not data['callbackInstrumented']
                entry['runs'][implementation] = dict(summary=baseline.summary(data['queryMs']), **data)
                save(output, results)
            before, after = entry['runs']['before'], entry['runs']['after']
            assert before['results'] == after['results']
            assert before['embeddingsPerQuery'] == after['embeddingsPerQuery']
            assert before['batchesPerQuery'] == after['batchesPerQuery']
            print(f'Block {block+1} {tier["name"]} {order}: ' + ', '.join(
                f'{kind}={entry["runs"][kind]["summary"]["medianMs"]:.6f}/{entry["runs"][kind]["summary"]["p95Ms"]:.6f}'
                for kind in ['native', 'before', 'after']), flush=True)

    trace = Path(os.environ['USERPROFILE']) / '.dotnet/tools/dotnet-trace.exe'
    for tier in plan['workloads']:
        for implementation in plan['profiling']['implementations']:
            label = f'{tier["name"]}-{implementation}'
            control = work / f'profile-{label}'
            destination = control.with_suffix('.json')
            target_command = command(tier, implementation, destination, plan['profiling']['measuredPasses'], control)
            target = subprocess.Popen(target_command, cwd=root, env=env)
            try:
                deadline = time.monotonic() + 30
                while not Path(str(control) + '.ready').exists():
                    if target.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError('Query-only profiling host failed before ready handshake.')
                    time.sleep(0.02)
                Path(str(control) + '.go').write_text('query phase starts before attach')
                trace_path = control.with_suffix('.nettrace')
                collected = subprocess.run([str(trace), 'collect', '--process-id', str(target.pid), '--duration', '00:00:03',
                                            '--profile', 'dotnet-sampled-thread-time', '--output', str(trace_path)],
                                           cwd=root, env=env, capture_output=True, text=True, check=True)
                query_still_running = not Path(str(control) + '.done').exists() and target.poll() is None
            finally:
                try:
                    target.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    target.kill()
                    target.wait()
                    raise
            if target.returncode != 0:
                raise RuntimeError('Query-only profiling host failed.')
            report = subprocess.check_output([str(trace), 'report', str(trace_path), 'topN', '-n', '35'], cwd=root, text=True)
            report_prefix = 'windows-i7-13800h' if args.output == 'windows-i7-13800h-residual.json' else Path(args.output).stem
            report_path = root / f'bench/results/{report_prefix}-query-profile-{label}.txt'
            report_path.write_text(report)
            data = json.loads(destination.read_text())
            assert data['callbackInstrumented']
            results['profiles'].append(dict(workload=tier['name'], implementation=implementation,
                                            traceEndedDuringQueryPhase=query_still_running,
                                            traceOutput=collected.stdout + collected.stderr,
                                            report=str(report_path.relative_to(root)),
                                            traceSha256=sha(trace_path), data=data))
            save(output, results)
            print(f'Query-only profile {label}: ended inside query phase={query_still_running}; '
                  f'callback {data["callbackMsPerQuery"]:.6f} ms, '
                  f'{data["callbackAllocatedBytesPerQuery"]:.2f}/{data["allocatedBytesPerQuery"]:.2f} bytes/query', flush=True)
    results['summary'] = {}
    for tier in plan['workloads']:
        blocks = [b for b in results['blocks'] if b['workload'] == tier['name']]
        results['summary'][tier['name']] = {
            implementation: dict(pooled=baseline.summary([sample for b in blocks for sample in b['runs'][implementation]['queryMs']]),
                                 blockMediansMs=[b['runs'][implementation]['summary']['medianMs'] for b in blocks],
                                 allocatedBytesPerQuery=None if implementation == 'native' else statistics.mean(b['runs'][implementation]['allocatedBytesPerQuery'] for b in blocks))
            for implementation in ['native', 'before', 'after']}
    results['completedUtc'] = datetime.now(timezone.utc).isoformat()
    save(output, results)
    print(json.dumps(results['summary'], indent=2), flush=True)


if __name__ == '__main__':
    main()
