r"""Matched supplied-table PQ benchmark: run the ENTIRE command inside the shared gate.

python bench\run_pq_benchmarks.py --vcvars <existing vcvars64.bat>
No installed FAISS/Python backend, training tools or model downloads are required.
"""
import argparse
from datetime import datetime, timezone
import json
import hashlib
import os
import platform
import subprocess

import run_benchmarks as baseline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--vcvars', required=True)
    parser.add_argument('--output', default='windows-i7-13800h-pq.json')
    parser.add_argument('--baseline-assembly')
    args = parser.parse_args()
    root = baseline.ROOT
    work = root / '.bench-work'
    work.mkdir(exist_ok=True)
    source = work / 'native_pq_bench.cpp'
    native = baseline.native_benchmark_source(enable_pq=True)
    native = native[:native.rindex('int main(')] + (root / 'bench/native_pq_bench.cpp').read_text()
    source.write_text(native)
    baseline.run(f'call "{args.vcvars}" >nul && cl /nologo /EHsc /std:c++17 /O2 /DNDEBUG '
                 f'/I"{baseline.upstream.FAISS}" "{source}" /Fe:"{work / "native_pq_bench.exe"}" '
                 f'/Fo:"{work / "native_pq_bench.obj"}"', shell=True)
    baseline.run(['dotnet', 'build', str(root / 'bench/Leann.Net.Benchmarks/Leann.Net.Benchmarks.csproj'),
                  '-c', 'Release', '--no-restore', '--nologo'])
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
               DOTNET_TieredCompilation='0', DOTNET_gcServer='0', DOTNET_gcConcurrent='0')
    env.pop('LEANN_PROFILE_PASSES', None)
    results = dict(leannCommit=baseline.upstream.LEANN_COMMIT, faissCommit=baseline.upstream.FAISS_COMMIT,
                   measuredUtc=datetime.now(timezone.utc).isoformat(),
                   cpu='Intel Core i7-13800H', os=platform.platform(), architecture=platform.machine(),
                   sdk=subprocess.check_output(['dotnet', '--version'], text=True).strip(),
                   threads=1, metric='negative inner product; padded normalized MIPS PQ approximation',
                   graphDegree=16, constructionComplexity=80, searchComplexity=64, k=10,
                   queryCount=32, warmupPasses=3, measuredPasses=5, chunks=8, seed=dict(levels=12345, insertion=789),
                   compilerFlags='/O2 /std:c++17 /DNDEBUG; no OpenMP; scalar float negative IP adapter',
                   pivotMethod='256 fixed two-point means after MIPS transform; no iterative trainer',
                   timingScope='queries only; source graph build, supplied-table/code preparation and import excluded', tiers=[])
    results['sourceSha256'] = baseline.source_hashes()
    results['managedAssemblySha256'] = hashlib.sha256((root / 'src/Leann.Net/bin/Release/net10.0/Leann.Net.dll').read_bytes()).hexdigest()
    results['nativeGeneratedSourceSha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
    if args.baseline_assembly:
        from pathlib import Path
        results['managedBaselineAssemblySha256'] = hashlib.sha256((Path(args.baseline_assembly).parent / 'Leann.Net.dll').read_bytes()).hexdigest()
    compiler = subprocess.run(f'call "{args.vcvars}" >nul && cl', shell=True, cwd=root, capture_output=True, text=True)
    results['compilerVersion'] = next((v for v in (compiler.stdout + compiler.stderr).splitlines() if 'Compiler Version' in v), 'MSVC')
    assembly = root / 'bench/Leann.Net.Benchmarks/bin/Release/net10.0/Leann.Net.Benchmarks.dll'
    before_host = baseline.baseline_host(assembly, args.baseline_assembly) if args.baseline_assembly else None
    for count, dimensions in [(256, 64), (1024, 64), (4096, 128)]:
        prefix = work / f'pq-{count}-{dimensions}'
        baseline.run([str(work / 'native_pq_bench.exe'), str(count), str(dimensions), str(prefix)], env=env)
        before = None
        if args.baseline_assembly:
            baseline.run(['dotnet', str(before_host), str(count), str(dimensions), str(prefix), 'pq'], env=env)
            before = json.loads(prefix.with_suffix('.managed-pq.json').read_text())
        baseline.run(['dotnet', str(assembly), str(count), str(dimensions), str(prefix), 'pq'], env=env)
        native = json.loads(prefix.with_suffix('.native-pq.json').read_text())
        managed = json.loads(prefix.with_suffix('.managed-pq.json').read_text())
        assert not managed['serverGc']
        tier = dict(count=count, dimensions=dimensions, graphBytes=managed['graphBytes'],
                    pqStorageBytes=managed['pqStorageBytes'], codeBytes=count*8,
                    vectorBytesPersisted=0, modes=[])
        for a, b in zip(native, managed['modes']):
            assert abs(a['ratio'] - b['ratio']) < 1e-6
            agreement = sum(len(set(x) & set(y)) for x, y in zip(a['results'], b['results'])) / 320
            mode = dict(pruningRatio=None if a['ratio'] < 0 else a['ratio'],
                        nativeQuery=baseline.summary(a['queryMs']), managedQuery=baseline.summary(b['queryMs']),
                        nativeRecallAt10=a['recallAt10'], managedRecallAt10=b['recallAt10'], top10SetAgreement=agreement,
                        nativeEmbeddingsPerQuery=a['embeddingsPerQuery'], managedEmbeddingsPerQuery=b['embeddingsPerQuery'],
                        nativeBatchesPerQuery=a['batchesPerQuery'], managedBatchesPerQuery=b['batchesPerQuery'],
                        managedAllocatedBytesPerQuery=b['allocatedBytesPerQuery'],
                        nativeQuerySamplesMs=a['queryMs'], managedQuerySamplesMs=b['queryMs'])
            tier['modes'].append(mode)
            if before is not None:
                previous = before['modes'][len(tier['modes']) - 1]
                mode['managedBefore'] = previous
                mode['managedBeforeQuery'] = baseline.summary(previous['queryMs'])
                assert previous['results'] == b['results']
                assert previous['embeddingsPerQuery'] == b['embeddingsPerQuery']
                assert previous['batchesPerQuery'] == b['batchesPerQuery']
            print(f'{count}x{dimensions} ratio={mode["pruningRatio"]}: native/managed median '
                  f'{mode["nativeQuery"]["medianMs"]:.6f}/{mode["managedQuery"]["medianMs"]:.6f} ms; '
                  f'recall {a["recallAt10"]:.4f}/{b["recallAt10"]:.4f}; agreement {agreement:.4f}', flush=True)
        results['managedRuntime'] = managed['runtime']
        results['managedSimd'] = managed['simd']
        results['tiers'].append(tier)
    output = root / 'bench/results' / args.output
    output.write_text(json.dumps(results, indent=2) + '\n')
    print(f'Wrote {output}')


if __name__ == '__main__':
    main()
