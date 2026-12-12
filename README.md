# Leann.Net

Unofficial, pure-managed `net10.0` port of the compact HNSW and selective
embedding-recomputation core of [LEANN](https://github.com/StarTrail-org/LEANN).
Package: `Leann.Net`; namespace: `LeannNet`. No Python, native library, model
download, server, or ONNX dependency is required at runtime.

This is not a full LEANN application port. It does **not** wrap a persistent
full-vector HNSW index. Build temporarily computes vectors, constructs and prunes
the graph, then discards **all** embeddings. Search evaluates only graph-discovered
documents through the caller's batch embedder. Persisted text is not encrypted.

## Use

```csharp
using LeannNet;

// Provide a deterministic batch callback, or use the standard .NET adapter below.
var embedder = new LeannEmbedder("my-model/exact-revision+preprocessing-v1", 384,
    (texts, cancellationToken) => EmbedBatchAsync(texts, cancellationToken));
// EmbedBatchAsync returns ValueTask<ReadOnlyMemory<float>[]> in input order.

var index = await LeannIndex.BuildAsync(
    [new("one", "Graph-based vector search"), new("two", "A document about cats")],
    embedder, new() { Metric = LeannMetric.Cosine });

var results = await index.SearchAsync("vector indexing", k: 2,
    new() { Complexity = 64, BeamWidth = 1 });

using (var output = File.Create("documents.leann"))
    index.Save(output);
using var input = File.OpenRead("documents.leann");
var loaded = LeannIndex.Load(input, embedder);
```

`EmbedBatchAsync` is your model/provider callback, not a built-in model. For a
fully runnable example with a transparent word-count embedder (not a pretrained
model):

```powershell
dotnet run --project examples\Leann.Net.Example -c Release
```

### Model2Vec.Net / Microsoft.Extensions.AI

`LeannEmbedder.FromGenerator(identity, dimensions, generator)` accepts any
`IEmbeddingGenerator<string, Embedding<float>>`, including Model2Vec.Net:

```csharp
using Model2VecNet; // Install Model2Vec.Net separately; not required by Leann.Net.

using var model = Model2VecModel.Load("path-to-model");
var embedder = LeannEmbedder.FromGenerator(
    "model2vec/my-model@exact-revision+tokenizer-v1", model.Dimension, model);
```

The caller owns the generator's lifetime. Model source licenses and checkpoint
licenses are distinct; obtain the model and review its terms separately.

## Graph construction and pruning

Pinned source: LEANN
[`2eca0edb0a8d9be48ae9e9ce0dfde89841449f7d`](https://github.com/StarTrail-org/LEANN/tree/2eca0edb0a8d9be48ae9e9ce0dfde89841449f7d),
including its FAISS fork
[`f7082dc4e156adacc533518d30caf4276d6780a3`](https://github.com/yichuan-w/faiss/tree/f7082dc4e156adacc533518d30caf4276d6780a3).

- Construction translates FAISS's level-bucket HNSW insertion, reciprocal links,
  bounded construction search and relative-neighborhood pruning. A neighbor is
  rejected when a previously selected neighbor is closer to it than the source.
  Lists below their capacity are left untouched, preserving degree.
- **Important upstream distinction:** the degree-based policy in the fork's
  `IndexHNSW.cpp` is experimental and disabled by hardcoded `prune=false` and
  `degree_based_prune=false`; the Python builder does not activate it.
  The default is **`HighDegreePreserving=false`**, matching the enabled pinned
  upstream policy. Opting into `new LeannBuildOptions { HighDegreePreserving = true }`
  explicitly activates a two-pass adaptation of that source-derived policy:
  first build a degree census, then rebuild using its top-2% degree threshold
  (including ties), preserving the full level-zero budget for hubs and using
  an initial forward-selection budget of 6 or 7 for other level-zero-only
  insertions. Physical link capacity is enforced separately, as in the source;
  reciprocal links can subsequently increase degree.
  The census pass replaces the fork's hardcoded external degree-distribution file.
- `HighDegreePreserving=false` omits this extra census/rebuild, retaining ordinary
  FAISS-style construction pruning; embeddings are still discarded.
  The optional census/rebuild is not an enabled upstream feature or a claim of
  upstream-default parity. Its random 6-or-7 choice uses .NET's seeded generator.
- The final node-offset, level-pointer and neighbor arrays use the upstream
  node-major, level-major CSR layout without unused slots. Offsets are managed
  32-bit integers rather than FAISS's 64-bit serialized offsets.
- Construction uses seeded .NET random numbers and a serial writer, not FAISS's
  random-number generator/OpenMP scheduler. Graphs are reproducible within this
  implementation, **not bitwise identical to FAISS-built graphs**.

Relevant sources in the pinned fork: `faiss/impl/HNSW.cpp`
(`shrink_neighbor_list`, `add_link`, `search_neighbors_to_add`,
`add_links_starting_from`), `faiss/IndexHNSW.cpp` (experimental degree policy),
and LEANN's `packages/leann-backend-hnsw/leann_backend_hnsw/convert_to_csr.py`.

## Search, storage and reproducibility

- Upper levels use greedy descent; level zero uses the fork's bounded minimax
  candidate queue, relative-distance stopping and sorted/deduplicated batched
  recomputation, with configurable beam width. This ports the **no-PQ** path of
  `faiss/impl/HNSW_search.cpp::search_from_candidates`.
  `NeighborBatchSize > 0` selects upstream's neighbor-budget batching instead
  of fixed beam width; duplicate neighbors across beam nodes count toward the
  budget before deduplication, exactly as upstream. `CheckRelativeDistance=false`
  selects upstream's expanded-node stopping budget instead. The pinned Python
  backend uses this alternative for certain OpenAI cosine models; the managed
  API exposes the explicit switch rather than guessing from an identity string.
  Optional supplied-table PQ pruning is described below; it is off by default.
- Query-local caches retain scalar distances only. Vectors are released after
  each evaluation batch. No shared embedding cache and no persisted anchor
  vectors are used; searches recompute again on subsequent calls.
  Optional PQ retains shared pivots and byte codes, not exact document vectors.
- `SearchAsync(ReadOnlyMemory<float>, ...)` accepts an already embedded query.
  Text queries use the same embedder. Results sort by ascending distance, then
  internal insertion ordinal on ties. Squared L2 is squared distance; inner
  product is **negative dot product**; cosine L2-normalizes vectors and also
  returns negative dot product, as the upstream FAISS cosine mapping does.
  Zero vectors remain zero. Inputs and outputs must be finite and dimensionally
  correct. Scalar reduction rounding can differ from native FAISS.
- `LeannSearchOptions.Filter` affects returned documents, not traversal, matching
  upstream selector behavior. It can therefore return fewer than `k` results.
- Save/load persists document IDs and complete source text, metric, dimensions,
  exact caller-provided embedder identity and CSR graph. There are **zero stored
  embeddings**. It uses a versioned Leann.Net format, not a FAISS-compatible file.
  Streams remain open. Load rejects wrong identity/dimensions, unsupported
  versions, truncated input and malformed graph edges/pointers. Current read
  limits: 10 million documents, 100 million integers per graph array, 16 MiB per
  UTF-8 string. Source text can dominate storage; no fixed savings are promised.
- Identity must include the model/checkpoint revision, tokenizer, pooling,
  normalization and all other preprocessing. Matching strings are enforced on
  load; the library cannot prove that a callback truthfully implements its
  identity. A changed embedder requires rebuilding. Do not mix providers between
  build and search or use stochastic embeddings.
- Indexes are immutable and can search concurrently. Callbacks and filter
  delegates must themselves be safe for concurrent calls. Callback failures and
  cancellation propagate; invalid batches fail rather than substitute vectors.
  Build temporarily retains all vectors and graph construction is serial.

## Native compact graph interchange

`SaveFaissCompact(Stream)` writes the pinned LEANN fork's vector-free compact
`IndexHNSWFlat` format (`IHNf`, CSR flag, 64-bit pointer arrays, `null` storage).
`LeannIndex.LoadFaissCompact(Stream, IEnumerable<LeannDocument>, LeannEmbedder,
LeannMetric)` imports it without rebuilding or recomputing corpus embeddings.
Both leave the stream open. This is the fork's format, not a promise of
compatibility with arbitrary stock FAISS versions or backends.

```csharp
using var graph = File.OpenRead("upstream.index");
// ordinalDocuments must follow the native passage/ids-file ordinal order.
var imported = LeannIndex.LoadFaissCompact(
    graph, ordinalDocuments, embedder, LeannMetric.Cosine);
```

Native files contain **no document text, external IDs or embedding identity**.
Supply these from the original passages/ID map and preserve the original model
metadata yourself. Unlike managed `Load`, native import cannot enforce identity;
it checks dimensions, count, metric and graph integrity only. Explicitly specify
cosine when appropriate because native files serialize it as inner product.
Managed save after import records the supplied identity and documents normally.
Export synthesizes valid capacity/probability metadata from the immutable graph;
it preserves adjacency and ordinals, not the original construction settings or
random state. Only compact graphs with **null embedding storage** are supported.

The upstream Python reader validates exported graphs in the performance harness;
tests import binary bytes generated by the actual pinned upstream CSR converter,
including metric/count/truncation/invalid-edge rejection and all supported metric
round trips. No full native library installation is needed for either direction.

## Optional supplied-table PQ pruning

**Pinned public-backend behavior:** Python `hnsw_backend.py::search` maps
`prune_ratio` and `pruning_strategy` to native search parameters, but neither its
builder nor loader calls `HNSW::load_pq_pruning_data`. In the pinned fork,
`perform_pq_pruning` additionally requires an initialized `pq_data_loader`.
Consequently, setting the Python flags alone does **not** enable PQ. Native
callers can initialize the loader explicitly. No-PQ remains the managed default.
The native path also requires a query-aware distance computer: the recomputing
`ZmqDistanceComputer` implements `get_query`, whereas the base method returns
null and the ordinary inner-product `NegativeDistanceComputer` does not override
it. Loading pivots alone does not make that non-recompute path usable for PQ.

`LeannPqData` accepts the loader's **supplied in-memory table boundary**, avoiding
a dependency on a DiskANN trainer or its versioned binary artifacts:

```csharp
// Obtain compatible tables/codes from your model's PQ pipeline, not the embedder.
var pq = new LeannPqData(embedder.Identity,
    centeringVector, chunkOffsets, rowMajor256Pivots, nodeMajorByteCodes);
var matches = await index.SearchAsync("vector indexing", 10, new()
{
    PqPruning = new LeannPqPruning(pq, PruningRatio: 0.5f)
});

using (var output = File.Create("documents.pq")) pq.Save(output);
using var pqInput = File.OpenRead("documents.pq");
var reloadedPq = LeannPqData.Load(pqInput);
// Reuse reloadedPq in search options; graph Save/Load does not include PQ tables.
```

The arrays are copied and immutable. They must have these source-defined layouts:

- Embedding dimension `D`; centering vector length **`D+1`**. There are exactly
  256 float32 pivot rows of `D+1` components (`tables_original` in `pq.cpp`).
  Internally the table is transposed, as in the native loader.
- Strictly increasing chunk offsets begin at 0 and end at `D+1`; unequal chunk
  widths are allowed. Each graph ordinal has one uint8 centroid ID per chunk,
  stored node-major. There are no retained full corpus embeddings.
- Query preprocessing appends a zero component, normalizes the padded query
  using the source's double-precision norm, subtracts the centroid and computes
  squared-L2 lookup distances. Chunk distances accumulate in source order.
  Exact selected-document scores remain negative inner product, or normalized
  negative inner product for cosine. This is the fork's **padded MIPS
  approximation**, not ordinary unpadded FAISS PQ and not generic L2 pruning.
- Supplied pivots/codes must already implement the matching MIPS/cosine
  transformation and centering. The library does not train, re-encode or infer
  the model transformation. Exact identity, embedding dimensions and ordinal
  count are enforced against the index; the caller must additionally guarantee
  the corpus revision and ordinal ordering. Matching counts cannot prove this.

`LeannPqPruning` selects exactly the source's **proportional** strategy:
`local_prune=false`, `send_neigh_times_ratio=1`. At level zero, each batch adds
unvisited discovered neighbors to a query-local ordered set of `(PQ distance,
ordinal)`. It selects up to `max(1, floor(newUniqueNeighborCount * (1-ratio)))`
from the **whole pending set**, not just the current batch. Selected entries are
removed and marked visited before exact recomputation. Others remain pending
and can be selected later; they are not permanently rejected or marked visited.
When graph traversal finishes, pending entries are not drained separately.
Upper-layer greedy descent and the entry candidate remain exact and unpruned;
filters remain result-only and do not bypass PQ selection.

The ratio must be finite and in `[0,1]`. Ratio 1 still selects at least one
pending entry per batch; it does not mean “reject everything.” Ratio 0 explicitly
enables PQ ordering while requesting all newly discovered neighbors, so it is
not a synonym for `PqPruning=null`. With neighbor-budget batching, the accumulated
budget truncates after each beam node's unseen-neighbor count is multiplied by
`1-ratio`, matching the native integer accumulator. Search can return fewer than
`k` results. A ratio is not a guarantee of total recomputation savings or recall.

Other native selection/rejection modes are intentionally not exposed:

| Source mode | Native behavior with initialized tables | Managed support |
| --- | --- | --- |
| `global` | Keeps a min-heap including duplicates/previously visited entries, selects a fraction of its size, then reinserts popped entries; visited entries consume selection quota. | Not implemented; not silently substituted. |
| `local` | Selects `floor(newUniqueNeighborCount * (1-ratio))` from the current batch; may select zero. Unselected nodes remain unvisited and may be rediscovered. Distance-only sort ties are not specified by a total ordinal order. | Not implemented. |
| `proportional` | Ordered deduplicated pending set, quota based on new unique neighbors, minimum one. | Implemented and native-oracle tested. |

No absolute PQ-distance threshold, probabilistic rejection, upper-level PQ,
generic L2 pruning, automatic codebook training or DiskANN binary-file import
is claimed. `LeannPqData.Save/Load` is a separately versioned managed format, not
the native pivot/code files. It leaves streams open; current limits include
one million padded dimensions, 100 million code bytes on load and 16 MiB identity.
Pivots can dominate storage for small corpora: auxiliary payload is
`4*257*(D+1) + 4*(chunkCount+1) + documentCount*chunkCount` bytes, excluding CLR
headers, identity, graph and source text. There is no blanket storage-saving claim.

`eng\generate_pq_oracle.py` compiles and executes the original `pq.cpp`
normalization, lookup and code aggregation functions plus the **complete,
PQ-enabled** `HNSW_search.cpp::search_from_candidates` body, with supplied
tables installed in the native loader's public fields. `pq-oracle.json` records
576 searches covering zero queries, tied codes, unequal chunks, ratios 0/0.5/1,
both stopping modes, beam/neighbor batching, filters and `k > complexity`.
Tests compare ordered results, distances and the exact callback ordinal sequence;
they also exercise table persistence, immutable copies, concurrent queries and
incompatible/malformed data. No native file loader, trainer, installed FAISS or
Python/ZMQ performance is implied. From the same developer prompt as below:
`python eng\generate_pq_oracle.py --compiler cl`.

Not included: ingestion/connectors, chat/RAG frameworks, ZMQ transport,
incremental mutation, native backends (DiskANN/FlashLib/IVF), product-quantization
training, disk-vector/anchor experiments, memory mapping, noncompact/quantized
native file import or model-specific OpenAI identity heuristics.

## Validation and building

Committed `tests/Leann.Net.Tests/oracle.json` is generated by **executing exact
pinned upstream C++ function bodies**, not by translating them into Python:
432 no-PQ search cases (three queries, three complexities, two beams, two result
counts including `k > complexity`, three batch budgets, both stopping modes,
filtered and unfiltered), five
relative-neighborhood pruning cases, minimax ties/eviction and the degree threshold.
Sixteen additional construction-policy cases execute the original disabled
policy branch with controlled on/off flags and random choices, then execute the
original neighbor-pruning function. These compare default-disabled and opted-in
budgets, threshold ties, upper-level exemptions, random-call counts and selected
neighbors. Public build tests verify the default equals explicitly disabling the
policy and that opting in changes graph storage while preserving tested searches.
The same generator executes upstream Python CSR conversion on a small graph.
Native tests use a fixed graph and local deterministic distances instead of ZMQ;
they do not establish end-to-end FAISS graph-construction or pretrained model
parity. Managed tests also exercise construction/rebuild, external-ID mapping,
upper layers, recomputation/cache scope, persistence, cosine/inner-product/L2,
concurrency, callback failures, cancellation and standard embedding adapters.

```powershell
dotnet build Leann.Net.sln -c Release
dotnet test Leann.Net.sln -c Release --no-build
dotnet format Leann.Net.sln --verify-no-changes --no-restore
dotnet pack src\Leann.Net\Leann.Net.csproj -c Release --no-build -o artifacts
```

To regenerate the oracle, clone upstream into ignored `.upstream`, check out
the recorded commit and initialize only its FAISS submodule. Python with NumPy
and an existing C++17 compiler are development-only requirements. From a Visual
Studio developer prompt run `python eng\generate_oracle.py --compiler cl`
(or `--compiler c++` on Unix). The generator verifies both revisions, extracts
the original bodies, removes only inactive PQ branches, compiles them against
upstream heap helpers and executes them with the small adapter in
`eng/oracle_support.cpp`. For experimental-policy cases the adapter additionally
executes the original conditional policy body with explicitly controlled flags;
it does not change the pinned source checkout. Distance calculation, result
collection, graph access and deterministic random input are small test adapters,
not an execution of the entire native runtime. No entire FAISS build or Python
FAISS package is needed. The standard embedding integration test uses a mock
`IEmbeddingGenerator`; no real Model2Vec checkpoint or cross-package inference
test is claimed.

MIT; upstream licenses and attribution are in [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).

Matched native-source algorithm performance measurements, scope and reproducible
commands are in [bench/README.md](bench/README.md). These are not pretrained
inference or end-to-end Python/ZMQ benchmarks.
The optimization comparison preserves before/after raw samples and source hashes,
including remaining slower cases; it does not claim universal dominance. PQ
lookup and minimax stopping use guarded SIMD without changing source rounding,
and query scratch does not retain document embeddings.
