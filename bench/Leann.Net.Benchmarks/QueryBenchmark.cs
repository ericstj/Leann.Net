using System.Diagnostics;
using System.Text.Json;
using LeannNet;

internal static class QueryBenchmark
{
    internal static async Task RunAsync(string[] args, Func<int, float[]> embed)
    {
        int count = int.Parse(args[0]);
        int dimensions = int.Parse(args[1]);
        string prefix = args[2];
        var metric = args[4] == "l2" ? LeannMetric.SquaredL2 : LeannMetric.InnerProduct;
        string outputPath = args[5];
        int warmupPasses = int.Parse(args[6]);
        int measuredPasses = int.Parse(args[7]);
        string? profileControl = args.Length > 8 ? args[8] : null;
        long embeddings = 0, batches = 0, callbackTicks = 0, callbackAllocations = 0;
        var embedder = new LeannEmbedder("benchmark-lcg-v1", dimensions, (texts, _) =>
        {
            long start = profileControl is null ? 0 : Stopwatch.GetTimestamp();
            long allocated = profileControl is null ? 0 : GC.GetAllocatedBytesForCurrentThread();
            embeddings += texts.Count;
            batches++;
            var result = texts.Select(t => (ReadOnlyMemory<float>)embed(int.Parse(t))).ToArray();
            if (profileControl is not null)
            {
                callbackTicks += Stopwatch.GetTimestamp() - start;
                callbackAllocations += GC.GetAllocatedBytesForCurrentThread() - allocated;
            }
            return ValueTask.FromResult(result);
        });
        var documents = Enumerable.Range(0, count).Select(i => new LeannDocument(i.ToString(), i.ToString())).ToArray();
        using var graph = File.OpenRead(prefix + ".index");
        var index = LeannIndex.LoadFaissCompact(graph, documents, embedder, metric);
        float[][] queries = Enumerable.Range(count, 32).Select(embed).ToArray();
        LeannSearchOptions? options = metric == LeannMetric.SquaredL2 ? null
            : new() { Complexity = 64, BeamWidth = 1, CheckRelativeDistance = true };
        for (int warm = 0; warm < warmupPasses; warm++)
        {
            foreach (var query in queries)
            {
                await index.SearchAsync(query.AsMemory(), 10, options);
            }
        }
        if (profileControl is not null)
        {
            File.WriteAllText(profileControl + ".ready", Environment.ProcessId.ToString());
            var wait = Stopwatch.StartNew();
            while (!File.Exists(profileControl + ".go"))
            {
                if (wait.Elapsed > TimeSpan.FromSeconds(30))
                {
                    throw new TimeoutException("Profiler coordinator did not release query phase.");
                }
                Thread.Sleep(10);
            }
        }
        embeddings = batches = callbackTicks = callbackAllocations = 0;
        int samples = checked(measuredPasses * queries.Length);
        var timings = new double[samples];
        var allocatedBytes = new long[samples];
        var results = new int[queries.Length][];
        long gen0 = GC.CollectionCount(0), gen1 = GC.CollectionCount(1), gen2 = GC.CollectionCount(2);
        int callerThread = Environment.CurrentManagedThreadId;
        int sample = 0;
        long phaseStart = Stopwatch.GetTimestamp();
        for (int rep = 0; rep < measuredPasses; rep++)
        {
            for (int q = 0; q < queries.Length; q++)
            {
                long allocated = GC.GetAllocatedBytesForCurrentThread();
                long start = Stopwatch.GetTimestamp();
                var matches = await index.SearchAsync(queries[q].AsMemory(), 10, options);
                timings[sample] = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                allocatedBytes[sample++] = GC.GetAllocatedBytesForCurrentThread() - allocated;
                if (rep == 0)
                {
                    results[q] = matches.Select(m => int.Parse(m.Id)).ToArray();
                }
            }
        }
        double phaseMs = Stopwatch.GetElapsedTime(phaseStart).TotalMilliseconds;
        if (callerThread != Environment.CurrentManagedThreadId)
        {
            throw new InvalidOperationException("Synchronous fixture unexpectedly changed managed thread.");
        }
        var output = new
        {
            queryMs = timings,
            queryAllocatedBytes = allocatedBytes,
            embeddingsPerQuery = (double)embeddings / samples,
            batchesPerQuery = (double)batches / samples,
            allocatedBytesPerQuery = allocatedBytes.Average(),
            callbackMsPerQuery = callbackTicks * 1000.0 / Stopwatch.Frequency / samples,
            callbackAllocatedBytesPerQuery = (double)callbackAllocations / samples,
            callbackInstrumented = profileControl is not null,
            queryPhaseMs = phaseMs,
            gcCollections = new[] { GC.CollectionCount(0) - gen0, GC.CollectionCount(1) - gen1, GC.CollectionCount(2) - gen2 },
            runtime = Environment.Version.ToString(),
            serverGc = System.Runtime.GCSettings.IsServerGC,
            results,
        };
        if (profileControl is not null)
        {
            File.WriteAllText(profileControl + ".done", "query phase ended");
        }
        File.WriteAllText(outputPath, JsonSerializer.Serialize(output));
    }
}
