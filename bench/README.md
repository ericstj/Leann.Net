# Native-source algorithm performance

Latest before/native/after results and profiling evidence are in
[Optimization measurements](#optimization-measurements). Earlier tables below
are preserved historical runs, not measurements of the optimized implementation.

This harness compares Leann.Net with **executed C++ functions extracted from the
exact pinned LEANN FAISS fork**, not a Python reconstruction, brute-force timing,
or the tiny correctness fixture. It runs real HNSW construction/pruning and
multilevel compact-graph traversal on deterministic synthetic vector workloads.
It is **not** an end-to-end LEANN Python/ZMQ, pretrained embedding, installed FAISS
wheel, optimized FAISS distance-kernel, or native-backend throughput claim.

## Source and execution boundary

- LEANN: `2eca0edb0a8d9be48ae9e9ce0dfde89841449f7d`.
- FAISS submodule: `f7082dc4e156adacc533518d30caf4276d6780a3`.
- Native construction executes original `HNSW.cpp` bodies:
  `random_level`, `set_default_probas`, `prepare_level_tab`, `add_with_locks`,
  `add_links_starting_from`, `search_neighbors_to_add`, `add_link`, and neighbor
  pruning. A small serial driver follows descending level buckets and seed-789
  shuffling; OpenMP lock calls are no-ops because there is one caller thread.
- Search executes original upper-layer `greedy_update_nearest`, no-PQ
  `HNSW_search.cpp::search_from_candidates`, minimax heap methods, actual
  `AuxIndexStructures.h::VisitedTable`, and upstream heap helpers. No active
  no-PQ traversal statements are rewritten. The inactive PQ branch is removed
  at extraction time, as in the correctness oracle generator.
- Native adapters provide ordinal-to-text lookup, deterministic embedding
  regeneration, scalar float squared L2, CSR access and a simple result collector.
  These are **not** FAISS's optimized `fvec` kernels or ZMQ transport. Managed
  search uses its public async API and SIMD tensor distances, validates/copies
  callback output, returns document matches and caches scalar distances per
  query. Native traversal can therefore request more repeated recomputations.
- A separate stage **executes upstream Python `convert_hnsw_graph_to_csr`**, with
  disk input/output and captured diagnostic output, on each full-sized graph.
  It is timed separately, not silently replaced by the fast native adapter in
  an alleged end-to-end upstream build measurement. Python imports are excluded.

## Matched workloads and measurement

Intel Core i7-13800H, Windows x64. Compiler/runtime versions and flags are in
`results/windows-i7-13800h.json`. Existing MSVC C++17 `/O2`, no OpenMP. One
synchronous caller thread per measured implementation; `OMP_NUM_THREADS`, MKL,
OpenBLAS and NumExpr thread limits are 1. Managed callbacks complete synchronously;
no thread-pool parallel work is launched. Workstation nonconcurrent GC and
`DOTNET_TieredCompilation=0` avoid a concurrent GC/tiered-JIT benchmark configuration.
Both implementations, their warmups and all repetitions are run sequentially
under one shared host validation-mutex acquisition.

- Tiers: 256 x 64, 1,024 x 64 and 4,096 x 128 float components.
- Same deterministic 32-cluster dataset and 32 held-out queries. A specified
  32-bit LCG generates components from an ordinal; both callbacks parse the same
  stored ordinal strings and regenerate the same vectors. There are no downloaded
  inputs, model inference, secret data, network calls or cached corpus vectors
  during measured search. This cheap callback is not representative of a large
  encoder's compute cost.
- M=16, construction ef=80; k=10, search ef=64, beam=1, no PQ/filter, relative
  distance stopping enabled. Native levels seed=12345 and insertion seed=789;
  managed seed=12345. Both use their source-compatible default pruning policy;
  the optional adapted high-degree census is **off**.
- Build: one warmup, three measured in-process builds; includes embedding
  generation, construction/pruning and final CSR conversion. Native uses a small
  CSR adapter; managed uses `BuildAsync`. I/O is excluded. Managed and native
  random generators differ, so their independently built graphs need not match;
  their recalls are reported separately and **no build speedup ratio is claimed**.
- Matched query: the managed index imports the **same native-built multilevel
  CSR graph**, not its own graph. Three full warmup passes, five measured passes
  of 32 queries = 160 observations per implementation/tier. Timings include
  traversal, on-demand callback generation, distance evaluation and result
  creation; exclude startup/JIT warmup, build/load, disk I/O, query generation,
  result logging and brute-force quality calculations. Query median/p95 are
  empirical samples; throughput is 160 divided by summed timed query intervals,
  not process-startup or mixed-workload throughput. Graph-result agreement and
  recall@10 against untimed exact scans accompany timings.
- Managed import is timed separately from an already read byte buffer. There is
  no native import timing or direct load-performance ratio.
- Graph bytes count actual array payloads: native 64-bit CSR pointers, neighbor
  IDs and separate levels; managed 32-bit CSR pointers and neighbor IDs. Metadata
  and document text are reported separately through file/payload sizes. Both
  persist **zero vector bytes**. Temporary full build matrices are reported as
  structural byte counts, not measured process memory.
- Managed allocations are current-thread bytes allocated inside measured
  `SearchAsync` calls, excluding recording the samples. Native allocation counts
  are not measured. Windows working-set snapshots are taken after measured
  searches; they include runtime/code, prior build allocator retention and other
  process state. They are **not** index-only memory, peak RSS or a cumulative
  memory estimate.
- The actual upstream Python reader checks every managed-exported graph against
  the native graph's offsets, pointers and neighbors. Native-import/managed-export
  validation is outside timed query intervals.

Raw per-query/build samples, medians, p95, throughput, callback work, recall,
agreement, allocation and storage figures are persisted in the results JSON.
These are small, clustered sanity workloads, not a broad ANN benchmark suite or
a scalability/real-corpus claim. Short query intervals and thermal/OS effects can
produce run-to-run variation; no global library speedup claim is warranted.

## Recorded results

Single-threaded run on the machine above; query columns show median / p95 in
milliseconds. Native-source and managed searches use the identical native graph.

| Documents x dimensions | Native query ms | Managed query ms | Native build median ms | Managed build median ms |
| --- | ---: | ---: | ---: | ---: |
| 256 x 64 | 0.06950 / 0.09940 | 0.08690 / 0.11610 | 6.3332 | 7.0000 |
| 1,024 x 64 | 0.09735 / 0.14430 | 0.10440 / 0.12440 | 38.6680 | 33.4883 |
| 4,096 x 128 | 0.12360 / 0.17590 | 0.15835 / 0.26770 | 230.8648 | 203.6568 |

Recall@10 was 1.0 for native, managed-imported and independently managed-built
graphs on every tier; native/managed imported top-10 set agreement was 1.0.
Those easy clustered workloads do not establish recall on a general corpus.
Native/managed recomputed embeddings per query averaged 129.91/107.44,
169.50/139.44 and 216.09/182.41; the scalar cache avoids repeated managed callback
work, but does not cache vectors. Native/managed graph-array payloads were
14,348/10,180, 66,436/49,796 and 353,700/287,172 bytes. Both persist zero vector
bytes; source-text payloads were separately 658, 2,986 and 15,274 UTF-8 bytes.

Upstream Python CSR conversion, timed separately with disk I/O, had medians
39.2595, 33.3045 and 66.3162 ms. It is not included in the native build column;
that column includes the native CSR adapter instead. Independently constructed
graphs differ, so the build columns are not a controlled graph-identical speed
comparison. See JSON for raw samples, import time, complete file sizes,
throughput, allocations and whole-process working-set snapshots.

## Reproduce

Initialize the pinned `.upstream` checkout and only its FAISS submodule as described
in the root README. Python with NumPy, .NET and existing Visual Studio C++ tools
are needed; the harness installs nothing and uses no alternative package feeds.
After standard solution restore, run with exclusive CPU access:

```powershell
python bench\run_benchmarks.py --vcvars "C:\Program Files\Microsoft Visual Studio\18\Canary\VC\Auxiliary\Build\vcvars64.bat"
```

On a shared validation host wrap that **entire** invocation with its shared named
mutex runner; do not acquire a second/nested mutex in the child process. The
script waits for every attached child and does not launch parallel measurements.
Generated executables, original/compact graph files and intermediate samples stay
in ignored `.bench-work`; only source and measurement results are tracked.

## Optional supplied-table PQ measurements

`run_pq_benchmarks.py` separately executes **the current pinned native PQ branch**
and managed proportional selection on identical native-built **inner-product**
graphs. Unlike the no-PQ extractor above, this extractor leaves the entire
`HNSW_search.cpp::search_from_candidates` body intact and executes the original
`pq.cpp` preprocessing/lookup/aggregation functions. An initialized native loader
receives supplied tables. The pinned public Python backend does not initialize
that loader, so this is not evidence that its `prune_ratio` flags enable PQ and
not an end-to-end Python backend benchmark.

The deterministic corpus, query seeds, three tiers, M16/efConstruction80,
efSearch64/k10/beam1, single-thread controls and 3 warmup/5 measured passes of 32
queries are as above. The metric here is **negative inner product**, not the L2
metric of the earlier result file. The native graph is built with that metric
and imported unchanged into managed code. Modes are no-PQ, proportional ratio
0.5 and proportional ratio 0.9. Filters are off; relative stopping is on.

Codebooks/codes are supplied deterministically, not produced by an upstream
trainer: corpus vectors are divided by a shared maximum norm and lifted with
`sqrt(1 - normSquared)` to the `D+1` dimensional unit MIPS sphere. Each of 256
pivot rows is a fixed two-point mean of transformed corpus ordinals `r` and
`(r+32) mod N`. Eight contiguous chunks share these rows; per-node/chunk codes
select the nearest pivot with the same float lookup arithmetic. The centering
vector is zero. The exact same float32 pivots, centroid, offsets and uint8 codes are passed
to both implementations; the managed side does not independently retrain them.
This is a fixed supplied-table fixture for the actual native algorithm, not a
claim about trained DiskANN artifacts or real embedding-model quality.

Native graph construction, brute-force quality scans, table/code preparation,
serialization/import and query generation are outside timed intervals. Query
times include padded query preprocessing, the full 256-per-chunk PQ lookup,
candidate selection, exact callback recomputation, distances and result creation.
Native exact distances use the scalar negative-IP adapter; managed uses its
public async API and SIMD tensor dot products. The scalar distance cache can
reduce repeated managed embedding calls. Both discard full construction vectors
before timed queries; only graph, source strings, pivots, centering vector,
chunk boundaries and byte codes remain as index/auxiliary inputs. No pretrained
encoder, ZMQ, PQ training cost or complete Python/native-library runtime is timed.

`results/windows-i7-13800h-pq.json` records raw samples, medians/p95, throughput,
recall, top-10 agreement, recomputation/batch counts, managed allocations and
graph/PQ/code payload bytes. Runtime, compiler and seed metadata are included.
The original `windows-i7-13800h.json` and its L2 timing table remain unchanged;
do not compare ratios across these different metrics/graphs.

Recorded query milliseconds, median / p95:

| Documents x dimensions | Pruning ratio | Native ms | Managed ms |
| --- | --- | ---: | ---: |
| 256 x 64 | Off | 0.08210 / 0.09520 | 0.09325 / 0.14240 |
| 256 x 64 | 0.5 | 0.12990 / 0.14750 | 0.20500 / 0.33180 |
| 256 x 64 | 0.9 | 0.12140 / 0.13820 | 0.22990 / 0.28780 |
| 1,024 x 64 | Off | 0.10560 / 0.11930 | 0.11460 / 0.20820 |
| 1,024 x 64 | 0.5 | 0.16070 / 0.23210 | 0.23635 / 0.31400 |
| 1,024 x 64 | 0.9 | 0.13980 / 0.18860 | 0.21770 / 0.31220 |
| 4,096 x 128 | Off | 0.10575 / 0.13040 | 0.12600 / 0.21880 |
| 4,096 x 128 | 0.5 | 0.15180 / 0.18000 | 0.29080 / 0.41030 |
| 4,096 x 128 | 0.9 | 0.13400 / 0.17810 | 0.26245 / 0.33360 |

Native and managed recall@10 and top-10 set agreement were all 1.0 on these easy
clustered inputs. PQ reduced recomputation but **increased latency** with these
cheap callbacks; this does not demonstrate a speedup or measure a real model.
For ratio 0.9 versus off, average native recomputations fell from 142.81 to 99.13,
174.25 to 109.84 and 184.50 to 125.16; managed counts fell from 113.69 to 80.41,
143.84 to 91.19 and 149.19 to 100.28. A 0.9 ratio is not a promise of 90% fewer
embedding calls: upper layers, entry evaluation and deferred candidates matter.

| Documents x dimensions | Graph arrays bytes | PQ auxiliary bytes | Of which code bytes |
| --- | ---: | ---: | ---: |
| 256 x 64 | 9,952 | 68,904 | 2,048 |
| 1,024 x 64 | 34,732 | 75,048 | 8,192 |
| 4,096 x 128 | 101,200 | 165,416 | 32,768 |

These are structural array payloads, not measured process memory. Codes are
already included in PQ auxiliary bytes; graph bytes exclude text/metadata.
Full document-vector bytes retained/persisted are zero. At the smallest tier,
the 68,904-byte PQ auxiliary payload alone exceeds the 65,536-byte full float
matrix it approximates; low storage is not guaranteed for small corpora.

Reproduce the **entire** following invocation inside the shared host mutex:

```powershell
python bench\run_pq_benchmarks.py --vcvars "C:\Program Files\Microsoft Visual Studio\18\Canary\VC\Auxiliary\Build\vcvars64.bat"
```

## Optimization measurements

The final matched runs are `results/windows-i7-13800h-optimized-final.json` and
`results/windows-i7-13800h-pq-optimized-final.json`. Original results, initial
before runs and intermediate SIMD/traversal runs remain available, including
losing measurements. Every native/before/after performance window was serialized
under the shared CPU mutex. The same seeds, float32 inputs, graph, PQ tables,
callback, query budgets, warmups, five measured passes and thread/GC/JIT settings
described above were retained. No numerical tolerances or recall requirements
were relaxed. Native remains **extracted source with scalar distance adapters**,
not an optimized FAISS installation, pretrained model or complete service.

The preserved pre-optimization library is run using the identical current
benchmark host/dependencies, then the current library is run on the same files.
Results assert identical before/after ordered hits, embedding and batch counts;
managed-built L2 graph SHA-256 also matches exactly. Both libraries' hashes,
source hashes and generated native source hashes accompany the raw samples.
All result-set agreement and recall@10 figures are 1.0 on these clustered inputs.
This establishes nothing about general-corpus ANN quality or universal speed.

Windows x64, i7-13800H, .NET **10.0.16**; SDK
11.0.100-preview.4.26208.110; MSVC `/O2 /std:c++17 /DNDEBUG`, no OpenMP.
Managed Vector128/Vector256 and AVX2 are supported; Vector512 is not. Runtime
tuning is unchanged: tiered compilation off, workstation nonconcurrent GC,
one caller and numerical-library thread limits 1. Guarded 128-bit and scalar
fallbacks were separately tested, not used to handicap the native comparison.

Query milliseconds are **median / p95**. Allocations are managed current-thread
bytes per query, rounded here; complete values and samples are in JSON.

| Workload | Managed before ms | Native ms | Managed after ms | Allocated bytes before → after |
| --- | ---: | ---: | ---: | ---: |
| L2 256 x 64 | .08385 / .10190 | .06345 / .07520 | .04660 / .05990 | 149,922 → 55,238 |
| L2 1,024 x 64 | .09375 / .15750 | .07520 / .08560 | .05730 / .06890 | 172,713 → 65,015 |
| L2 4,096 x 128 | .15330 / .22680 | .11040 / .15850 | .12300 / .18690 | 297,357 → 126,720 |
| IP 256 x 64, PQ off | .08750 / .09570 | .07535 / .08980 | .05370 / .07320 | 144,137 → 55,754 |
| IP 256 x 64, ratio .5 | .18830 / .23170 | .12495 / .13670 | .07170 / .08210 | 180,743 → 69,058 |
| IP 256 x 64, ratio .9 | .16550 / .21480 | .12020 / .13940 | .06310 / .07130 | 160,224 → 53,498 |
| IP 1,024 x 64, PQ off | .09845 / .10910 | .07185 / .08220 | .10200 / .13740 | 158,744 → 64,165 |
| IP 1,024 x 64, ratio .5 | .20655 / .22560 | .11450 / .13730 | .10815 / .17900 | 197,629 → 77,901 |
| IP 1,024 x 64, ratio .9 | .18605 / .25350 | .10590 / .11820 | .08950 / .13350 | 169,790 → 60,673 |
| IP 4,096 x 128, PQ off | .12275 / .15760 | .09555 / .11460 | .07955 / .12360 | 236,721 → 104,913 |
| IP 4,096 x 128, ratio .5 | .27845 / .38500 | .13405 / .17800 | .09960 / .12900 | 263,068 → 112,026 |
| IP 4,096 x 128, ratio .9 | .25725 / .33760 | .12210 / .16260 | .08930 / .13150 | 226,670 → 89,723 |

The final run is **not an across-the-board win**. L2 4,096 and IP 1,024 without PQ
remain behind native; the latter also regressed slightly versus managed before.
Some p95 comparisons lose despite better medians. An earlier complete matched run
(`*-optimized.json`) had managed median wins in all twelve cases, so the final
losses and substantial short-run variation are retained rather than selecting
that earlier table. Scheduling, frequency, JIT/code layout and GC can affect
these sub-millisecond windows; these data do not isolate one cause. No outliers
were removed, no tier/mode dropped, and the final losing run was not replaced.

Construction remains a separate measurement with different native/managed RNGs;
no cross-implementation graph-identical build-speed ratio is claimed:

| Documents x dimensions | Managed before build median ms | Native ms | Managed after ms |
| --- | ---: | ---: | ---: |
| 256 x 64 | 7.1508 | 5.2948 | 6.0339 |
| 1,024 x 64 | 28.8845 | 28.1516 | 29.5566 |
| 4,096 x 128 | 195.4491 | 196.6194 | 185.8369 |

An intermediate span-only distance entry showed slower managed builds at every
tier. Construction profiles (`*-build-profile-before.txt` / `*-after.txt`) still
showed `GraphBuilder.Find`, tensor distances, visited-set insertion and heap
maintenance dominating. Restoring the array entry for the construction delegate
removed the broad regression in the final run; the 1,024 tier still regressed.
This does not prove that the argument representation explains all timing changes.

### Profile evidence and fixed costs

`dotnet-trace` sampled the same 4,096 x 128 IP process, extending each mode to
500 passes (48,000 queries) **only for profiling**. The regular timing runs still
use five passes. `windows-i7-13800h-profile-before.txt` and `*-profile-after.txt`
contain exclusive/inclusive samples; ignored `.bench-work` holds raw nettraces.
Samples include startup, untimed exact scans and serialization, not query phases
alone; fractions are not standalone kernel speedups.

- Before: PQ `CreateLookup` **36.74%** exclusive, callback `Embed` 10.90%, LINQ
  stopping count 3.77%, minimax pop 3.69%, tensor distance aggregate 0.90%.
- After: PQ lookup **4.69%**, callback `Embed` 15.79%, validation 6.28%, minimax
  pop 4.01%, stopping count .82%, tensor aggregate 1.42%. `Buffer.MemmoveInternal`
  accounts for 18.80% and unresolved native symbols for 19.30%; those samples
  are not all attributed to GC or to removable library copies without evidence.

The implementation vectorizes **independent centroid rows**, keeping double
subtraction/squaring, float rounding and dimension-ordered addition exactly as
the source. Finite output is still checked. A scalar path and guarded 128/256-bit
paths remain. Contiguous minimax ID/distance arrays retain popped distances and
source tie/eviction behavior; SIMD comparison masks accelerate the stopping count.
Graph neighbor views avoid copies; query-local reusable gather/score buffers
replace per-batch trees and LINQ pipelines while preserving ordinal deduplication.
PQ keeps the same ordered pending set and proportional quota. Small sorted result
storage replaces repeated result-dictionary max scans.

Callback outputs are validated and scored directly without a second full-vector
copy. Cosine normalization uses transient pooled scratch, cleared on return;
source callback buffers are never modified. The index retains only scalar query
distances and the documented PQ codes/pivots, not document vectors. Cancellation
and asynchronous callbacks remain supported, with independent scratch per query.

Next steps for remaining gaps are stack/symbol resolution and allocation-origin
analysis around the callback/runtime memory traffic, plus a longer predeclared
alternating-order comparison for the noisy losing tiers. Changing the callback
to fill caller-owned buffers could remove its per-vector allocations, but would
be a separately matched workload/API experiment—not a claimed win on this one.
Construction's visited-set/heap costs are also still open. No validation checks,
query budgets, source settings or data were weakened to force a win.

### Reproduction and correctness

Keep the pre-optimization `Leann.Net.dll` (SHA-256 recorded in final JSON) in its
local `.bench-work\before-optimization` snapshot. The runners copy the current
benchmark host and substitute **only** that baseline library/PDB for the before
process; no baseline algorithm is reconstructed. Under one shared mutex:

```powershell
python bench\run_benchmarks.py --vcvars "C:\Program Files\Microsoft Visual Studio\18\Canary\VC\Auxiliary\Build\vcvars64.bat" --baseline-assembly .bench-work\before-optimization\Leann.Net.Benchmarks.dll --output windows-i7-13800h-optimized-final.json
python bench\run_pq_benchmarks.py --vcvars "C:\Program Files\Microsoft Visual Studio\18\Canary\VC\Auxiliary\Build\vcvars64.bat" --baseline-assembly .bench-work\before-optimization\Leann.Net.Benchmarks.dll --output windows-i7-13800h-pq-optimized-final.json
```

For profiling, set `LEANN_PROFILE_PASSES=500` and the same GC/tiering settings,
then run the benchmark executable directly through the installed profiler:

```powershell
$env:LEANN_PROFILE_PASSES='500'
$env:DOTNET_TieredCompilation='0'
$env:DOTNET_gcServer='0'
$env:DOTNET_gcConcurrent='0'
$trace = Join-Path $env:USERPROFILE '.dotnet\tools\dotnet-trace.exe'
& $trace collect --profile dotnet-sampled-thread-time -o .bench-work\after-optimization.nettrace -- dotnet bench\Leann.Net.Benchmarks\bin\Release\net10.0\Leann.Net.Benchmarks.dll 4096 128 .bench-work\pq-4096-128 pq
& $trace report .bench-work\after-optimization.nettrace topN -n 30
```

All 21 tests run with normal ISA dispatch, `DOTNET_EnableAVX=0`, and
`DOTNET_EnableHWIntrinsic=0`. This includes the unchanged 432 no-PQ and 576 PQ
native search cases, 1,500 additional executed-native minimax events (ties,
retained popped entries, eviction and growth), bitwise scalar/SIMD PQ lookup
checks, overflow rejection, asynchronous scratch growth, cosine input immutability,
cancellation and concurrent query isolation. Release build, format verification
and package generation use the standard root README commands, under the same gate.

## Longer alternating-order check of the two remaining losses

`results/windows-i7-13800h-residual-plan.json` fixes the sequence **before** its
single execution. `windows-i7-13800h-residual.json` retains every block, every
latency/allocation sample, ordered hits, work counts, graph/source/assembly
hashes, GC counts and the separate profiling runs. All prior tables and raw
results remain unchanged. Production source files and the current library DLL
are identical to the earlier final matrix, including DLL SHA-256
`f535e3ced5328b3f8ebbf82c2ca2dc55951ada6a6ec0aca505256ac5fa04ccb2`.

Each of six blocks uses a fresh process for native (**N**), pre-optimization
managed (**B**) and current managed (**A**), covering all six orders. Workload
order also alternates. Each process imports the same existing read-only native
graph, warms 20 passes and measures 200 passes of the same 32 queries: **6,400
samples per implementation/block**, or 38,400 per implementation/workload.
Construction, exact scans, graph loading and query generation are absent from
the measured phase. Threads, scalar-native adapters, deterministic float inputs,
metric, ef64/k10/beam1, relative stopping, disabled filters/PQ and runtime tuning
are unchanged. L2 uses default options as before; IP uses explicit no-PQ options.
Both managed libraries use the same new query-only host and callback; this
longer window is not a replacement run of the earlier short host.

Every before/after ordered hit and work count agrees. Native result sets match
the original exact-recall-1.0 reference for every query; graphs are unchanged.
Managed recomputation counts remain below native because of the existing scalar
cache: L2 182.40625 versus 216.09375 embeddings/query; IP 143.84375 versus 174.25.
No additional caching or budget change was introduced.

All per-block query milliseconds, **median / p95**, including the slower blocks:

| Workload | Block/order | Native ms | Managed before ms | Managed after ms |
| --- | --- | ---: | ---: | ---: |
| L2 4,096 x 128 | 1 N/B/A | .1629 / .2948 | .1688 / .2562 | .1090 / .1698 |
| L2 4,096 x 128 | 2 A/B/N | .1413 / .2184 | .1542 / .2334 | .1042 / .1620 |
| L2 4,096 x 128 | 3 B/N/A | .1265 / .1784 | .1580 / .2398 | .1050 / .1650 |
| L2 4,096 x 128 | 4 A/N/B | .1295 / .1829 | .1979 / .3619 | .1017 / .1579 |
| L2 4,096 x 128 | 5 N/A/B | .1741 / .3564 | .2027 / .3609 | .1337 / .2394 |
| L2 4,096 x 128 | 6 B/A/N | .1279 / .1821 | .1609 / .2528 | .1127 / .1800 |
| IP 1,024 x 64, off | 1 N/B/A | .0835 / .0956 | .0983 / .1183 | .0638 / .0744 |
| IP 1,024 x 64, off | 2 A/B/N | .0924 / .1138 | .1057 / .1612 | .0650 / .0741 |
| IP 1,024 x 64, off | 3 B/N/A | .0833 / .0915 | .1145 / .1709 | .0643 / .0753 |
| IP 1,024 x 64, off | 4 A/N/B | .0820 / .0936 | .1309 / .2631 | .0663 / .0767 |
| IP 1,024 x 64, off | 5 N/A/B | .0996 / .1539 | .0997 / .1179 | .0732 / .1109 |
| IP 1,024 x 64, off | 6 B/A/N | .0897 / .1239 | .1079 / .1522 | .0740 / .1077 |

| Workload | Pooled native ms | Pooled before ms | Pooled after ms | After throughput |
| --- | ---: | ---: | ---: | ---: |
| L2 4,096 x 128 | .1405 / .2536 | .1703 / .3056 | .1090 / .1877 | 8,314 queries/s |
| IP 1,024 x 64, off | .0862 / .1124 | .1064 / .1926 | .0666 / .0868 | 14,348 queries/s |

Current managed medians/p95 beat native and managed-before in every block.
Pooled current medians are 22.4%/22.7% lower than native, and 36.0%/37.4% lower
than managed-before for L2/IP respectively. The earlier losses and IP regression
therefore do **not** establish persistent regressions. Variation remains large:
L2 native/current block medians span .1265–.1741/.1017–.1337 ms; IP spans
.0820–.0996/.0638–.0740 ms. This window does not identify the cause of the earlier
short-run losses or guarantee future wins. It must not be combined with ten
older rows to claim a newly measured all-twelve win.

### Query-phase allocation and hotspot evidence

Four separate profiling runs use 4,000 passes (128,000 queries each), with
callback time/byte probes enabled **only** for these runs. `dotnet-trace` attaches
after graph loading, query generation and warmup, after a ready/go handshake;
its fixed three-second collection ends while the query loop is still running
in all four cases. No startup, construction, exact scan or JSON serialization
is in these traces. Raw traces remain in `.bench-work\residual`; tracked
`windows-i7-13800h-query-profile-*.txt` files contain the reports.

| Workload | Before total bytes/query | After total | Callback bytes (both) | After non-callback | Gen0 collections before → after per 6,400 queries |
| --- | ---: | ---: | ---: | ---: | ---: |
| L2 4,096 x 128 | 297,357.25 | 126,720.25 | 103,775.75 | 22,944.50 | 152 → 65 |
| IP 1,024 x 64, off | 158,743.75 | 64,164.50 | 44,297.75 | 19,866.75 | 81 → 33 |

Total allocations are unchanged in every unprofiled timing block; callback bytes
are measured directly inside the callback in separate runs. Thus **81.9%/69.0%**
of current L2/IP bytes are callback-owned arrays/iteration work, not an extra
full-vector copy retained by the index. The remainder includes traversal,
validation/async/result infrastructure; its exact allocation types are not
inferred from this subtraction. Gen1/Gen2 collections were zero in these runs.

Instrumented callback wall time averaged .07582→.05820 ms/query for L2 and
.02554→.02440 for IP; the current callback covers 45.8%/35.4% of the respective
whole query-loop elapsed means. These include observer overhead and possible
GC/scheduling pauses, and are **not** uninstrumented CPU percentages. The short
attached sample reports place 91–94% exclusive weight in the instrumented
callback and 4–8% in unresolved symbols. A Speedscope inspection of current L2
also finds individual 98–127 ms weighted intervals attributed there, so those
rollups are not treated as precise short-method CPU costs or grounds for another
SIMD rewrite. They do isolate the query phase, but not a justified removable
library hotspot. No claim is made that every remaining copy is necessary.

**Conclusion:** neither final losing query case nor the IP before/after
regression repeats in this predeclared longer window. Callback allocation/API
cost remains substantial, but changing the callback contract or weakening
validation would change this workload. No further production change or repeated
performance run is justified by this evidence; this follow-up ends here.

Original command (entire invocation held the shared mutex):

```powershell
python bench\run_residual_benchmarks.py --vcvars "C:\Program Files\Microsoft Visual Studio\18\Canary\VC\Auxiliary\Build\vcvars64.bat" --baseline-assembly .bench-work\before-optimization\Leann.Net.Benchmarks.dll
```

The runner refuses to overwrite results or reuse a work directory. For a
separately requested reproduction, preserve the snapshots and use fresh names
with `--output windows-i7-13800h-residual-local.json --work-directory .bench-work\residual-local`,
under the same shared mutex. The as-executed runner is also preserved alongside
its raw artifacts; subsequent CLI changes only add fresh-output guards/options.
