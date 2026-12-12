using System.Diagnostics;
using System.Text;
using System.Text.Json;
using System.Security.Cryptography;
using LeannNet;

int count = int.Parse(args[0]);
int dimensions = int.Parse(args[1]);
string prefix = args[2];
long embeddings = 0;
long batches = 0;
float[] Embed(int id)
{
    var result = new float[dimensions];
    uint state = unchecked((uint)(id + 1) * 747796405u + 2891336453u);
    for (int d = 0; d < dimensions; d++)
    {
        state = unchecked(state * 1664525u + 1013904223u);
        float noise = ((state >> 8) & 65535u) / 65535f;
        result[d] = ((id % 32) * 17 + d * 13) % 31 / 8f + noise * 0.25f;
    }
    return result;
}
if (args.Length > 3 && args[3] == "pq")
{
    await PqBenchmark.RunAsync(count, dimensions, prefix, Embed);
    return;
}
if (args.Length > 3 && args[3] == "query")
{
    await QueryBenchmark.RunAsync(args, Embed);
    return;
}
var documents = Enumerable.Range(0, count).Select(i => new LeannDocument(i.ToString(), i.ToString())).ToArray();
var embedder = new LeannEmbedder("benchmark-lcg-v1", dimensions, (texts, cancellationToken) =>
{
    embeddings += texts.Count;
    batches++;
    return ValueTask.FromResult(texts.Select(t => (ReadOnlyMemory<float>)Embed(int.Parse(t))).ToArray());
});
var options = new LeannBuildOptions { GraphDegree = 16, ConstructionComplexity = 80, Metric = LeannMetric.SquaredL2 };
var buildTimes = new List<double>();
LeannIndex own = null!;
for (int rep = -1; rep < 3; rep++)
{
    long start = Stopwatch.GetTimestamp();
    own = await LeannIndex.BuildAsync(documents, embedder, options);
    double ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
    if (rep >= 0)
    {
        buildTimes.Add(ms);
    }
}
byte[] nativeBytes = File.ReadAllBytes(prefix + ".index");
using var ownGraphStream = new MemoryStream();
own.Save(ownGraphStream);
string ownGraphSha256 = Convert.ToHexString(SHA256.HashData(ownGraphStream.ToArray()));
var loadTimes = new List<double>();
LeannIndex imported = null!;
for (int rep = -1; rep < 3; rep++)
{
    using var stream = new MemoryStream(nativeBytes);
    long start = Stopwatch.GetTimestamp();
    imported = LeannIndex.LoadFaissCompact(stream, documents, embedder, LeannMetric.SquaredL2);
    double ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
    if (rep >= 0)
    {
        loadTimes.Add(ms);
    }
}
using (var exported = File.Create(prefix + ".managed.index"))
{
    imported.SaveFaissCompact(exported);
}
using var persistent = new MemoryStream();
imported.Save(persistent);
float[][] queries = Enumerable.Range(count, 32).Select(Embed).ToArray();
for (int warm = 0; warm < 3; warm++)
{
    foreach (var query in queries)
    {
        await imported.SearchAsync(query.AsMemory(), 10);
    }
}
embeddings = 0;
batches = 0;
long allocated = 0;
var timings = new List<double>();
var results = new List<int[]>();
for (int rep = 0; rep < 5; rep++)
{
    foreach (var query in queries)
    {
        long allocationStart = GC.GetAllocatedBytesForCurrentThread();
        long start = Stopwatch.GetTimestamp();
        var matches = await imported.SearchAsync(query.AsMemory(), 10);
        double ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        allocated += GC.GetAllocatedBytesForCurrentThread() - allocationStart;
        timings.Add(ms);
        if (rep == 0)
        {
            results.Add(matches.Select(m => int.Parse(m.Id)).ToArray());
        }
    }
}
long measuredEmbeddings = embeddings;
long measuredBatches = batches;
long workingSet = Process.GetCurrentProcess().WorkingSet64;
double Distance(float[] a, float[] b)
{
    float sum = 0;
    for (int d = 0; d < dimensions; d++)
    {
        float delta = a[d] - b[d];
        sum += delta * delta;
    }
    return sum;
}
double recall = 0;
double ownRecall = 0;
for (int q = 0; q < queries.Length; q++)
{
    var truth = Enumerable.Range(0, count).Select(id => (id, distance: Distance(queries[q], Embed(id))))
        .OrderBy(x => x.distance).ThenBy(x => x.id).Take(10).Select(x => x.id).ToHashSet();
    recall += results[q].Count(truth.Contains) / 320.0;
    var ownMatches = await own.SearchAsync(queries[q].AsMemory(), 10);
    ownRecall += ownMatches.Count(m => truth.Contains(int.Parse(m.Id))) / 320.0;
}
var output = new
{
    runtime = Environment.Version.ToString(),
    simd = new
    {
        vector128 = System.Runtime.Intrinsics.Vector128.IsHardwareAccelerated,
        vector256 = System.Runtime.Intrinsics.Vector256.IsHardwareAccelerated,
        vector512 = System.Runtime.Intrinsics.Vector512.IsHardwareAccelerated,
        avx2 = System.Runtime.Intrinsics.X86.Avx2.IsSupported,
    },
    serverGc = System.Runtime.GCSettings.IsServerGC,
    callerManagedThread = Environment.CurrentManagedThreadId,
    buildMs = buildTimes,
    loadMs = loadTimes,
    queryMs = timings,
    embeddingsPerQuery = (double)measuredEmbeddings / timings.Count,
    batchesPerQuery = (double)measuredBatches / timings.Count,
    allocatedBytesPerQuery = (double)allocated / timings.Count,
    workingSetBytes = workingSet,
    graphBytes = imported.GraphBytes,
    graphEdges = imported.EdgeCount,
    ownGraphBytes = own.GraphBytes,
    ownGraphSha256,
    persistedBytes = persistent.Length,
    sourceTextBytes = documents.Sum(d => Encoding.UTF8.GetByteCount(d.Text)),
    vectorBytesPersisted = 0,
    recallAt10 = recall,
    ownRecallAt10 = ownRecall,
    results,
};
File.WriteAllText(prefix + ".managed.json", JsonSerializer.Serialize(output, new JsonSerializerOptions { WriteIndented = true }));
