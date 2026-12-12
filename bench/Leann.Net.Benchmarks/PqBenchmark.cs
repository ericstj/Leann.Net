using System.Diagnostics;
using System.Text.Json;
using LeannNet;

internal static class PqBenchmark
{
    internal static async Task RunAsync(int count, int dimensions, string prefix, Func<int, float[]> embed)
    {
        float[] Floats(JsonElement e) => e.EnumerateArray().Select(v => v.GetSingle()).ToArray();
        using var supplied = JsonDocument.Parse(File.ReadAllText(prefix + ".pqdata.json"));
        var root = supplied.RootElement;
        var data = new LeannPqData("benchmark-lcg-v1", Floats(root.GetProperty("centroid")),
            root.GetProperty("offsets").EnumerateArray().Select(v => v.GetInt32()).ToArray(),
            Floats(root.GetProperty("pivots")), root.GetProperty("codes").EnumerateArray().Select(v => v.GetByte()).ToArray());
        long embeddings = 0, batches = 0;
        var embedder = new LeannEmbedder("benchmark-lcg-v1", dimensions, (texts, _) =>
        {
            embeddings += texts.Count;
            batches++;
            return ValueTask.FromResult(texts.Select(t => (ReadOnlyMemory<float>)embed(int.Parse(t))).ToArray());
        });
        var documents = Enumerable.Range(0, count).Select(i => new LeannDocument(i.ToString(), i.ToString())).ToArray();
        using var graph = File.OpenRead(prefix + ".index");
        var index = LeannIndex.LoadFaissCompact(graph, documents, embedder);
        float[][] queries = Enumerable.Range(count, 32).Select(embed).ToArray();
        float Distance(float[] a, float[] b)
        {
            float distance = 0;
            for (int d = 0; d < dimensions; d++) distance -= a[d] * b[d];
            return distance;
        }
        var truth = queries.Select(query => Enumerable.Range(0, count)
            .Select(n => (n, distance: Distance(query, embed(n)))).OrderBy(v => v.distance).ThenBy(v => v.n)
            .Take(10).Select(v => v.n).ToHashSet()).ToArray();
        var modes = new List<object>();
        int measuredPasses = int.TryParse(Environment.GetEnvironmentVariable("LEANN_PROFILE_PASSES"), out int passes) ? passes : 5;
        foreach (float ratio in new[] { -1f, 0.5f, 0.9f })
        {
            var options = new LeannSearchOptions { PqPruning = ratio < 0 ? null : new(data, ratio) };
            for (int warm = 0; warm < 3; warm++)
                foreach (var query in queries) await index.SearchAsync(query.AsMemory(), 10, options);
            embeddings = 0;
            batches = 0;
            long allocations = 0;
            var timings = new List<double>();
            var results = new List<int[]>();
            for (int rep = 0; rep < measuredPasses; rep++)
            {
                foreach (var query in queries)
                {
                    long allocated = GC.GetAllocatedBytesForCurrentThread();
                    long start = Stopwatch.GetTimestamp();
                    var matches = await index.SearchAsync(query.AsMemory(), 10, options);
                    double ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                    allocations += GC.GetAllocatedBytesForCurrentThread() - allocated;
                    timings.Add(ms);
                    if (rep == 0) results.Add(matches.Select(m => int.Parse(m.Text)).ToArray());
                }
            }
            modes.Add(new
            {
                ratio,
                queryMs = timings,
                embeddingsPerQuery = (double)embeddings / timings.Count,
                batchesPerQuery = (double)batches / timings.Count,
                allocatedBytesPerQuery = (double)allocations / timings.Count,
                recallAt10 = results.Select((ids, q) => ids.Count(truth[q].Contains) / 320.0).Sum(),
                results,
            });
        }
        File.WriteAllText(prefix + ".managed-pq.json", JsonSerializer.Serialize(new
        {
            modes,
            pqStorageBytes = data.StorageBytes,
            graphBytes = index.GraphBytes,
            pqChunkCount = data.ChunkCount,
            vectorBytesPersisted = 0,
            runtime = Environment.Version.ToString(),
            simd = new
            {
                vector128 = System.Runtime.Intrinsics.Vector128.IsHardwareAccelerated,
                vector256 = System.Runtime.Intrinsics.Vector256.IsHardwareAccelerated,
                vector512 = System.Runtime.Intrinsics.Vector512.IsHardwareAccelerated,
                avx2 = System.Runtime.Intrinsics.X86.Avx2.IsSupported,
            },
            serverGc = System.Runtime.GCSettings.IsServerGC,
        }, new JsonSerializerOptions { WriteIndented = true }));
    }
}
