r"""Run only inside the shared port-validation mutex; all child processes are attached.

python bench\run_benchmarks.py --vcvars <existing vcvars64.bat>
No package/runtime installations. Builds Release and compiles extracted upstream
construction/traversal methods with the existing MSVC C++17 toolchain.
"""
import argparse
import contextlib
from datetime import datetime, timezone
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import platform
import statistics
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'eng'))
import generate_oracle as upstream


def native_benchmark_source(enable_pq=False):
    source = upstream.native_source((ROOT / 'eng/oracle_support.cpp').read_text(), enable_pq=enable_pq)
    hnsw = upstream.clean((upstream.FAISS / 'faiss/impl/HNSW.cpp').read_text())
    declarations = 'void search_neighbors_to_add(HNSW&,DistanceComputer&,std::priority_queue<NodeDistCloser>&,int,float,int,VisitedTable&,bool=false);\n'
    methods = '\n'.join(upstream.function(hnsw, signature) for signature in [
        'int HNSW::random_level(',
        'void HNSW::set_default_probas(',
        'int HNSW::cum_nb_neighbors(',
        'int HNSW::prepare_level_tab(',
        'HNSWStats greedy_update_nearest(',
        'void add_link(',
        'void add_link_pruned(',
        'static void random_shrink_neighbor_list(',
        'void search_neighbors_to_add(',
        'void HNSW::add_links_starting_from(',
        'void HNSW::add_with_locks('])
    source = source.replace('/* UPSTREAM_BUILD_METHODS */', declarations + methods)
    return '#define LEANN_BENCHMARK\n' + source + '\n' + (ROOT / 'bench/native_bench.cpp').read_text()


def run(command, **kwargs):
    subprocess.run(command, cwd=ROOT, check=True, **kwargs)


def summary(values):
    ordered = sorted(values)
    return dict(medianMs=statistics.median(ordered), p95Ms=ordered[math.ceil(0.95 * len(ordered)) - 1],
                queriesPerSecond=1000 * len(values) / sum(values))


def source_hashes():
    paths = sorted((ROOT / 'src/Leann.Net').glob('*.cs'))
    paths += sorted((ROOT / 'bench/Leann.Net.Benchmarks').glob('*.cs'))
    paths += sorted((ROOT / 'eng').glob('*.py')) + sorted((ROOT / 'eng').glob('*.cpp'))
    paths += sorted((ROOT / 'bench').glob('*.py')) + sorted((ROOT / 'bench').glob('*.cpp'))
    return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def baseline_host(current_assembly, original_assembly):
    host = ROOT / '.bench-work/baseline-host'
    shutil.copytree(current_assembly.parent, host, dirs_exist_ok=True)
    original = Path(original_assembly).parent
    for name in ['Leann.Net.dll', 'Leann.Net.pdb']:
        if (original / name).exists():
            shutil.copy2(original / name, host / name)
    return host / current_assembly.name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--vcvars', required=True)
    parser.add_argument('--compile-only', action='store_true')
    parser.add_argument('--output', default='windows-i7-13800h.json')
    parser.add_argument('--baseline-assembly')
    args = parser.parse_args()
    work = ROOT / '.bench-work'
    work.mkdir(exist_ok=True)
    source = work / 'native_bench.cpp'
    source.write_text(native_benchmark_source())
    command = (f'call "{args.vcvars}" >nul && cl /nologo /EHsc /std:c++17 /O2 /DNDEBUG '
               f'/I"{upstream.FAISS}" "{source}" /Fe:"{work / "native_bench.exe"}" '
               f'/Fo:"{work / "native_bench.obj"}"')
    run(command, shell=True)
    if args.compile_only:
        return
    run(['dotnet', 'build', str(ROOT / 'bench/Leann.Net.Benchmarks/Leann.Net.Benchmarks.csproj'), '-c', 'Release', '--no-restore', '--nologo'])
    environment = os.environ.copy()
    environment.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                       NUMEXPR_NUM_THREADS='1', DOTNET_TieredCompilation='0', DOTNET_gcServer='0', DOTNET_gcConcurrent='0')
    environment.pop('LEANN_PROFILE_PASSES', None)
    compiler_probe = subprocess.run(f'call "{args.vcvars}" >nul && cl', shell=True, cwd=ROOT, capture_output=True, text=True)
    compiler_version = next((line for line in (compiler_probe.stdout + compiler_probe.stderr).splitlines() if 'Compiler Version' in line), 'MSVC from supplied vcvars64.bat')
    print('Matched measured implementations: one caller thread; native OpenMP disabled; numerical thread limits=1.', flush=True)
    results = dict(leannCommit=upstream.LEANN_COMMIT, faissCommit=upstream.FAISS_COMMIT,
                   measuredUtc=datetime.now(timezone.utc).isoformat(),
                   cpu='Intel Core i7-13800H', os=platform.platform(), architecture=platform.machine(),
                   sdk=subprocess.check_output(['dotnet', '--version'], text=True).strip(),
                   threads=1, seed=dict(levels=12345, nativeInsertion=789, managed=12345),
                   graphDegree=16, constructionComplexity=80, searchComplexity=64, k=10,
                   queryCount=32, warmupPasses=3, measuredPasses=5, buildWarmups=1, buildRepetitions=3,
                   compilerFlags='/O2 /std:c++17 /DNDEBUG; no OpenMP; reference float L2 adapter', tiers=[])
    results['compilerVersion'] = compiler_version
    results['sourceSha256'] = source_hashes()
    results['managedAssemblySha256'] = hashlib.sha256((ROOT / 'src/Leann.Net/bin/Release/net10.0/Leann.Net.dll').read_bytes()).hexdigest()
    results['nativeGeneratedSourceSha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
    if args.baseline_assembly:
        results['managedBaselineAssemblySha256'] = hashlib.sha256((Path(args.baseline_assembly).parent / 'Leann.Net.dll').read_bytes()).hexdigest()
    spec = importlib.util.spec_from_file_location('upstream_csr', upstream.UPSTREAM / 'packages/leann-backend-hnsw/leann_backend_hnsw/convert_to_csr.py')
    csr = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = csr
    spec.loader.exec_module(csr)
    assembly = ROOT / 'bench/Leann.Net.Benchmarks/bin/Release/net10.0/Leann.Net.Benchmarks.dll'
    before_host = baseline_host(assembly, args.baseline_assembly) if args.baseline_assembly else None
    for count, dimensions in [(256, 64), (1024, 64), (4096, 128)]:
        prefix = work / f'{count}-{dimensions}'
        print(f'Tier {count} x {dimensions}: native construction/search, then managed construction/import/search.', flush=True)
        run([str(work / 'native_bench.exe'), str(count), str(dimensions), str(prefix)], env=environment)
        before = None
        if args.baseline_assembly:
            run(['dotnet', str(before_host), str(count), str(dimensions), str(prefix)], env=environment)
            before = json.loads(prefix.with_suffix('.managed.json').read_text())
        run(['dotnet', str(assembly), str(count), str(dimensions), str(prefix)], env=environment)
        native = json.loads(prefix.with_suffix('.native.json').read_text())
        managed = json.loads(prefix.with_suffix('.managed.json').read_text())
        # Actual upstream Python reader validates the .NET-exported compact layout.
        with contextlib.redirect_stdout(io.StringIO()):
            original = csr._read_hnsw_structure_from_file(str(prefix.with_suffix('.index')))
            exported = csr._read_hnsw_structure_from_file(str(prefix.with_suffix('.managed.index')))
            conversion_times = []
            for rep in range(-1, 3):
                start = time.perf_counter()
                assert csr.convert_hnsw_graph_to_csr(str(prefix.with_suffix('.original.index')), str(prefix.with_suffix('.converted.index')), True)
                if rep >= 0:
                    conversion_times.append((time.perf_counter() - start) * 1000)
            converted = csr._read_hnsw_structure_from_file(str(prefix.with_suffix('.converted.index')))
        assert original.compact_neighbors_data == exported.compact_neighbors_data
        assert original.compact_neighbors_data == converted.compact_neighbors_data
        assert original.compact_level_ptr.tolist() == exported.compact_level_ptr.tolist()
        assert original.compact_node_offsets_np.tolist() == exported.compact_node_offsets_np.tolist()
        agreement = sum(len(set(a) & set(b)) for a, b in zip(native['results'], managed['results'])) / 320
        native_graph_bytes = (original.compact_level_ptr.size + original.compact_node_offsets_np.size) * 8 + len(original.compact_neighbors_data) * 4 + original.levels_np.nbytes
        tier = dict(count=count, dimensions=dimensions, nativeQuery=summary(native['queryMs']),
                    managedQuery=summary(managed['queryMs']),
                    nativeBuildMedianMs=statistics.median(native['buildMs']),
                    managedBuildMedianMs=statistics.median(managed['buildMs']),
                    managedImportMedianMs=statistics.median(managed['loadMs']),
                    upstreamPythonCsrMedianMs=statistics.median(conversion_times),
                    nativeRecallAt10=native['recallAt10'], managedImportedRecallAt10=managed['recallAt10'],
                    managedOwnGraphRecallAt10=managed['ownRecallAt10'], top10SetAgreement=agreement,
                    nativeEmbeddingsPerQuery=native['embeddingsPerQuery'], managedEmbeddingsPerQuery=managed['embeddingsPerQuery'],
                    nativeBatchesPerQuery=native['batchesPerQuery'], managedBatchesPerQuery=managed['batchesPerQuery'],
                    nativeGraphBytes=native_graph_bytes, managedGraphBytes=managed['graphBytes'],
                    nativeGraphFileBytes=prefix.with_suffix('.index').stat().st_size,
                    managedFileIncludingDocumentsBytes=managed['persistedBytes'],
                    managedOwnGraphBytes=managed['ownGraphBytes'], graphEdges=managed['graphEdges'],
                    sourceTextBytes=managed['sourceTextBytes'], vectorBytesPersisted=0,
                    temporaryBuildVectorBytes=count * dimensions * 4,
                    managedAllocatedBytesPerQuery=managed['allocatedBytesPerQuery'],
                    managedWorkingSetSnapshotBytes=managed['workingSetBytes'],
                    nativeWorkingSetSnapshotBytes=native['workingSetBytes'],
                    nativeQuerySamplesMs=native['queryMs'], managedQuerySamplesMs=managed['queryMs'],
                    nativeBuildSamplesMs=native['buildMs'], managedBuildSamplesMs=managed['buildMs'],
                    pythonCsrSamplesMs=conversion_times)
        if before is not None:
            tier['managedBefore'] = before
            tier['managedBeforeQuery'] = summary(before['queryMs'])
            assert before['results'] == managed['results']
            assert before['embeddingsPerQuery'] == managed['embeddingsPerQuery']
            assert before['batchesPerQuery'] == managed['batchesPerQuery']
            assert before['ownGraphBytes'] == managed['ownGraphBytes']
            assert before['ownGraphSha256'] == managed['ownGraphSha256']
        results['managedSimd'] = managed['simd']
        results['managedRuntime'] = managed['runtime']
        assert not managed['serverGc']
        results['tiers'].append(tier)
    output = ROOT / 'bench/results' / args.output
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(results, indent=2) + '\n')
    print(f'Wrote {output}')
    for tier in results['tiers']:
        print(f"{tier['count']}x{tier['dimensions']}: native query median/p95 {tier['nativeQuery']['medianMs']:.6f}/{tier['nativeQuery']['p95Ms']:.6f} ms; managed {tier['managedQuery']['medianMs']:.6f}/{tier['managedQuery']['p95Ms']:.6f} ms; top10 agreement {tier['top10SetAgreement']:.3f}; recall {tier['nativeRecallAt10']:.3f}/{tier['managedImportedRecallAt10']:.3f}")


if __name__ == '__main__':
    main()
