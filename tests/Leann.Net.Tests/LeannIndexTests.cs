using System.Text;
using System.Text.Json;
using LeannNet;
using Microsoft.Extensions.AI;
using Xunit;

namespace Leann.Net.Tests;

public sealed class LeannIndexTests
{
    private static LeannEmbedder Embedder(float[][] vectors, Action<string[]>? onBatch = null, string identity = "synthetic/v1") =>
        new(identity, vectors[0].Length, (texts, token) =>
        {
            onBatch?.Invoke(texts.ToArray());
            return ValueTask.FromResult(texts.Select(t => (ReadOnlyMemory<float>)vectors[int.Parse(t)]).ToArray());
        });

    private static LeannDocument[] Documents(int count) => Enumerable.Range(0, count)
        .Select(i => new LeannDocument($"external:{i * 17 + 3}", i.ToString())).ToArray();

    [Fact]
    public async Task MatchesExecutedUpstreamNativeSearchAndPythonCsr()
    {
        using var oracle = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "oracle.json")));
        var root = oracle.RootElement;
        float[][] vectors = root.GetProperty("vectors").EnumerateArray()
            .Select(row => row.EnumerateArray().Select(v => v.GetSingle()).ToArray()).ToArray();
        List<int>[][] links = root.GetProperty("graph").EnumerateArray()
            .Select(row => new[] { row.EnumerateArray().Select(v => v.GetInt32()).ToList() }).ToArray();
        var index = LeannIndex.Compact(Documents(vectors.Length), links, 0, LeannMetric.SquaredL2, Embedder(vectors));
        var arrays = SavedGraph(index);
        var csr = root.GetProperty("csr");
        Assert.Equal(IntArray(csr.GetProperty("nodeOffsets")), arrays[0]);
        Assert.Equal(IntArray(csr.GetProperty("levelPointers")), arrays[1]);
        Assert.Equal(IntArray(csr.GetProperty("neighbors")), arrays[2]);

        foreach (var test in root.GetProperty("searches").EnumerateArray())
        {
            float[] query = test.GetProperty("query").EnumerateArray().Select(v => v.GetSingle()).ToArray();
            bool filtered = test.GetProperty("filtered").GetBoolean();
            var matches = await index.SearchAsync(query.AsMemory(), test.GetProperty("k").GetInt32(), new()
            {
                Complexity = test.GetProperty("ef").GetInt32(),
                BeamWidth = test.GetProperty("beam").GetInt32(),
                NeighborBatchSize = test.GetProperty("batchSize").GetInt32(),
                CheckRelativeDistance = test.GetProperty("relativeDistance").GetBoolean(),
                Filter = filtered ? d => int.Parse(d.Text) % 2 == 1 : null,
            });
            Assert.Equal(IntArray(test.GetProperty("ids")), matches.Select(m => int.Parse(m.Text)));
            float[] expected = test.GetProperty("distances").EnumerateArray().Select(v => v.GetSingle()).ToArray();
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.InRange(Math.Abs(matches[i].Distance - expected[i]), 0, 0.00002f);
            }
        }

        float[][] pruneVectors = root.GetProperty("pruneVectors").EnumerateArray()
            .Select(row => row.EnumerateArray().Select(v => v.GetSingle()).ToArray()).ToArray();
        foreach (var test in root.GetProperty("pruneCases").EnumerateArray())
        {
            var pruned = GraphBuilder.Prune(0, Enumerable.Range(1, pruneVectors.Length - 1).ToList(), test.GetProperty("capacity").GetInt32(),
                (a, b) => VectorDistance.Compute(pruneVectors[a], pruneVectors[b], LeannMetric.SquaredL2));
            Assert.Equal(IntArray(test.GetProperty("ids")), pruned.Order());
        }
        Assert.Equal(root.GetProperty("degreeThreshold").GetInt32(), GraphBuilder.DegreeThreshold(IntArray(root.GetProperty("degreeCensus"))));
        var queue = new MinimaxCandidates(3);
        queue.Push(0, 1);
        queue.Push(1, 1);
        queue.Push(2, 0.5f);
        var pops = new List<int> { queue.PopMin().Node };
        queue.Push(3, 0.8f);
        pops.Add(queue.PopMin().Node);
        queue.Push(4, 0.9f);
        pops.Add(queue.PopMin().Node);
        queue.Push(5, 0.9f);
        pops.Add(queue.PopMin().Node);
        Assert.Equal(IntArray(root.GetProperty("heapPops")), pops);
        Assert.Equal(root.GetProperty("heapCountBelow").GetInt32(), queue.CountBelow(0.9f));
    }

    [Fact]
    public void MinimaxArraysAndVectorizedStoppingMatchNativeTiesEvictionAndGrowth()
    {
        using var oracle = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "oracle.json")));
        foreach (var test in oracle.RootElement.GetProperty("heapCases").EnumerateArray())
        {
            var queue = new MinimaxCandidates(test.GetProperty("capacity").GetInt32());
            foreach (var action in test.GetProperty("events").EnumerateArray())
            {
                if (action.TryGetProperty("push", out var push))
                {
                    queue.Push(push[0].GetInt32(), push[1].GetSingle());
                }
                else
                {
                    var expected = action.GetProperty("pop");
                    Assert.Equal((expected[0].GetInt32(), expected[1].GetSingle()), queue.PopMin());
                }
                Assert.Equal(action.GetProperty("below").GetInt32(), queue.CountBelow(1.3125f));
                Assert.Equal(action.GetProperty("any").GetBoolean(), queue.Any);
            }
        }
    }

    [Theory]
    [InlineData(LeannMetric.InnerProduct)]
    [InlineData(LeannMetric.Cosine)]
    [InlineData(LeannMetric.SquaredL2)]
    public async Task BatchedScratchGrowsAcrossAsyncCallbacksWithoutMutatingVectors(LeannMetric metric)
    {
        float[][] vectors = Enumerable.Range(0, 96).Select(i => new float[] { i * 0.13f, 1 }).ToArray();
        int largest = 0;
        var evaluated = new List<string>();
        var embedder = new LeannEmbedder("scratch/v1", 2, async (texts, _) =>
        {
            await Task.Yield();
            largest = Math.Max(largest, texts.Count);
            evaluated.AddRange(texts);
            return texts.Select(t => (ReadOnlyMemory<float>)vectors[int.Parse(t)]).ToArray();
        });
        var graph = Enumerable.Range(0, 96).Select(n => new[] { Enumerable.Range(0, 96).Where(m => m != n).ToList() }).ToArray();
        var index = LeannIndex.Compact(Documents(96), graph, 0, metric, embedder);
        float[] query = [9.97f, 1];
        float[] preparedQuery = embedder.Prepare(query, metric);
        var expected = Enumerable.Range(0, 96).Select(n => (n, distance: VectorDistance.Compute(preparedQuery, embedder.Prepare(vectors[n], metric), metric)))
            .OrderBy(v => v.distance).ThenBy(v => v.n).Take(8).Select(v => Documents(96)[v.n].Id);
        var actual = await index.SearchAsync(query.AsMemory(), 8, new() { Complexity = 96, BeamWidth = 8 });
        Assert.Equal(expected, actual.Select(m => m.Id));
        Assert.True(largest > 64);
        Assert.Equal(evaluated.Count, evaluated.Distinct().Count());
        for (int n = 0; n < vectors.Length; n++) Assert.Equal(new float[] { n * 0.13f, 1 }, vectors[n]);
        var bad = new LeannEmbedder("scratch/v1", 2, (_, _) => ValueTask.FromResult(new ReadOnlyMemory<float>[] { new float[] { float.NaN, 0 } }));
        var invalid = LeannIndex.Compact(Documents(1), [[[]]], 0, metric, bad);
        await Assert.ThrowsAsync<ArgumentException>(() => invalid.SearchAsync(query.AsMemory(), 1));
    }

    [Fact]
    public async Task RecomputesOnlyDiscoveredNodesAndDoesNotCacheEmbeddingsAcrossQueries()
    {
        float[][] vectors = Enumerable.Range(0, 9).Select(i => new float[] { i, i * 0.1f }).ToArray();
        var batches = new List<string[]>();
        var embedder = Embedder(vectors, batches.Add);
        List<int>[][] graph = [[[1, 2]], [[0, 2]], [[0, 1]], [[4]], [[3]], [[]], [[]], [[]], [[]]];
        var index = LeannIndex.Compact(Documents(9), graph, 0, LeannMetric.SquaredL2, embedder);
        var matches = await index.SearchAsync(new float[] { 1.1f, 0.11f }.AsMemory(), 2);
        Assert.Equal("1", matches[0].Text);
        string[] evaluated = batches.SelectMany(b => b).ToArray();
        Assert.Equal(3, evaluated.Length);
        Assert.Equal(3, evaluated.Distinct().Count());
        Assert.DoesNotContain("3", evaluated);
        batches.Clear();
        await index.SearchAsync(new float[] { 1.1f, 0.11f }.AsMemory(), 2);
        Assert.Equal(3, batches.Sum(b => b.Length));
        Assert.Equal(0, index.StoredEmbeddingCount);
    }

    [Fact]
    public async Task BuildsDegreePreservingGraphAndRoundTripsExternalIds()
    {
        var random = new Random(85);
        float[][] vectors = Enumerable.Range(0, 240).Select(_ => Enumerable.Range(0, 24)
            .Select(_ => (float)random.NextDouble()).ToArray()).ToArray();
        var embedder = Embedder(vectors);
        var options = new LeannBuildOptions { Metric = LeannMetric.SquaredL2, GraphDegree = 16, ConstructionComplexity = 80, HighDegreePreserving = true };
        var index = await LeannIndex.BuildAsync(Documents(vectors.Length), embedder, options);
        var unpruned = await LeannIndex.BuildAsync(Documents(vectors.Length), embedder, options with { HighDegreePreserving = false });
        Assert.True(index.EdgeCount < unpruned.EdgeCount);
        Assert.True(index.GraphBytes < vectors.Length * vectors[0].Length * sizeof(float));
        using var stream = new MemoryStream();
        index.Save(stream);
        stream.Position = 0;
        var loaded = LeannIndex.Load(stream, embedder);
        foreach (int i in new[] { 0, 61, 177, 239 })
        {
            var matches = await loaded.SearchAsync(vectors[i].AsMemory(), 3, new() { Complexity = 240 });
            Assert.Equal(Documents(240)[i].Id, matches[0].Id);
            Assert.InRange(matches[0].Distance, 0, 0.000001f);
            Assert.Equal(await index.SearchAsync(vectors[i].AsMemory(), 3, new() { Complexity = 240 }), matches);
        }

        stream.Position = 0;
        Assert.Throws<ArgumentException>(() => LeannIndex.Load(stream, Embedder(vectors, identity: "different/revision")));
        stream.Position = 0;
        Assert.Throws<ArgumentException>(() => LeannIndex.Load(stream, new("synthetic/v1", 3, (_, _) => throw new Exception())));
    }

    [Fact]
    public async Task DefaultBuildDoesNotActivateExperimentalPruning()
    {
        var random = new Random(85);
        float[][] vectors = Enumerable.Range(0, 120).Select(_ => Enumerable.Range(0, 24)
            .Select(_ => (float)random.NextDouble()).ToArray()).ToArray();
        var embedder = Embedder(vectors);
        var baseline = await LeannIndex.BuildAsync(Documents(vectors.Length), embedder);
        var disabled = await LeannIndex.BuildAsync(Documents(vectors.Length), embedder,
            new() { HighDegreePreserving = false });
        var enabled = await LeannIndex.BuildAsync(Documents(vectors.Length), embedder,
            new() { HighDegreePreserving = true });
        using var baselineStream = new MemoryStream();
        using var disabledStream = new MemoryStream();
        baseline.Save(baselineStream);
        disabled.Save(disabledStream);
        Assert.Equal(disabledStream.ToArray(), baselineStream.ToArray());
        Assert.True(enabled.EdgeCount < baseline.EdgeCount);
        foreach (var index in new[] { baseline, enabled })
        {
            var matches = await index.SearchAsync(vectors[61].AsMemory(), 1, new() { Complexity = 120 });
            Assert.Equal(Documents(120)[61].Id, Assert.Single(matches).Id);
        }
    }

    [Fact]
    public void DefaultAndOptInPruningMatchExecutedNativeConstructionPolicyBranches()
    {
        using var oracle = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "oracle.json")));
        var root = oracle.RootElement;
        float[][] vectors = root.GetProperty("vectors").EnumerateArray()
            .Select(row => row.EnumerateArray().Select(v => v.GetSingle()).ToArray()).ToArray();
        foreach (var test in root.GetProperty("policyCases").EnumerateArray())
        {
            bool enabled = test.GetProperty("enabled").GetBoolean();
            int calls = 0;
            int capacity = GraphBuilder.ForwardCapacity(32, test.GetProperty("level").GetInt32(),
                enabled ? test.GetProperty("degree").GetInt32() : null, 10,
                () => { calls++; return test.GetProperty("randomBit").GetInt32(); });
            Assert.Equal(test.GetProperty("capacity").GetInt32(), capacity);
            Assert.Equal(test.GetProperty("randomCalls").GetInt32(), calls);
            var selected = GraphBuilder.Prune(0, Enumerable.Range(1, vectors.Length - 1).ToList(), capacity,
                (a, b) => VectorDistance.Compute(vectors[a], vectors[b], LeannMetric.SquaredL2));
            Assert.Equal(IntArray(test.GetProperty("ids")), selected.Order());
        }
    }

    [Fact]
    public async Task UpperLayersAndResultOnlyFiltersRemainTraversable()
    {
        float[][] vectors = [[0, 0], [1, 0], [2, 0], [3, 0]];
        List<int>[][] graph = [[[1], [2]], [[0, 2]], [[1, 3], [0]], [[2]]];
        var index = LeannIndex.Compact(Documents(4), graph, 0, LeannMetric.SquaredL2, Embedder(vectors));
        var results = await index.SearchAsync(new float[] { 3, 0 }.AsMemory(), 1, new() { Filter = d => d.Text == "3" });
        Assert.Equal("3", Assert.Single(results).Text);
        using var stream = new MemoryStream();
        index.Save(stream);
        stream.Position = 0;
        var loaded = LeannIndex.Load(stream, Embedder(vectors));
        Assert.Equal(results, await loaded.SearchAsync(new float[] { 3, 0 }.AsMemory(), 1, new() { Filter = d => d.Text == "3" }));
    }

    [Theory]
    [InlineData(LeannMetric.InnerProduct, -6)]
    [InlineData(LeannMetric.Cosine, -1)]
    [InlineData(LeannMetric.SquaredL2, 1)]
    public async Task MetricsUseUpstreamDistanceConventions(LeannMetric metric, float expected)
    {
        float[][] vectors = [[2, 0], [0, 2], [0, 0]];
        var index = await LeannIndex.BuildAsync(Documents(3), Embedder(vectors), new() { Metric = metric });
        var result = await index.SearchAsync(new float[] { 3, 0 }.AsMemory(), 1);
        Assert.Equal("0", Assert.Single(result).Text);
        Assert.InRange(Math.Abs(result[0].Distance - expected), 0, 0.000001f);
        await index.SearchAsync(new float[] { 0, 0 }.AsMemory(), 3);
        using var native = new MemoryStream();
        index.SaveFaissCompact(native);
        native.Position = 0;
        var restored = LeannIndex.LoadFaissCompact(native, Documents(3), Embedder(vectors), metric);
        Assert.Equal(result, await restored.SearchAsync(new float[] { 3, 0 }.AsMemory(), 1));
    }

    [Fact]
    public async Task ConcurrentSearchesAreIsolated()
    {
        float[][] vectors = Enumerable.Range(0, 30).Select(i => new float[] { i * 0.13f, i * 0.07f }).ToArray();
        var index = await LeannIndex.BuildAsync(Documents(30), Embedder(vectors), new() { Metric = LeannMetric.SquaredL2 });
        var results = await Task.WhenAll(Enumerable.Range(0, 30).Select(i => index.SearchAsync(vectors[i].AsMemory(), 1)));
        Assert.Equal(Documents(30).Select(d => d.Id), results.Select(r => Assert.Single(r).Id));
    }

    [Fact]
    public async Task StandardEmbeddingGeneratorSupportsTextSearchWithoutOwningItsLifetime()
    {
        using var generator = new TestGenerator();
        var embedder = LeannEmbedder.FromGenerator("generator/revision-1", 2, generator);
        var index = await LeannIndex.BuildAsync(Documents(4), embedder, new() { Metric = LeannMetric.Cosine });
        var result = await index.SearchAsync("3", 1);
        Assert.Equal("3", Assert.Single(result).Text);
        Assert.False(generator.Disposed);
    }

    private sealed class TestGenerator : IEmbeddingGenerator<string, Embedding<float>>
    {
        public bool Disposed { get; private set; }
        public object? GetService(Type serviceType, object? serviceKey = null) => null;
        public void Dispose() => Disposed = true;
        public Task<GeneratedEmbeddings<Embedding<float>>> GenerateAsync(IEnumerable<string> values,
            EmbeddingGenerationOptions? options = null, CancellationToken cancellationToken = default)
        {
            var result = new GeneratedEmbeddings<Embedding<float>>();
            foreach (string value in values)
            {
                result.Add(new(new float[] { int.Parse(value), 1 }));
            }
            return Task.FromResult(result);
        }
    }

    [Fact]
    public async Task RejectsInvalidCallbacksInputsAndCorruptPersistence()
    {
        var good = Embedder([[1, 0]]);
        await Assert.ThrowsAsync<ArgumentException>(() => LeannIndex.BuildAsync([new("same", "0"), new("same", "0")], good));
        await Assert.ThrowsAsync<InvalidOperationException>(() => LeannIndex.BuildAsync(Documents(1),
            new("bad-count", 2, (_, _) => ValueTask.FromResult(Array.Empty<ReadOnlyMemory<float>>()))));
        foreach (float[] wrong in new float[][] { [1], [float.NaN, 0], [float.PositiveInfinity, 0] })
        {
            await Assert.ThrowsAsync<ArgumentException>(() => LeannIndex.BuildAsync(Documents(1),
                new("bad-values", 2, (_, _) => ValueTask.FromResult(new ReadOnlyMemory<float>[] { wrong }))));
        }
        var error = new IOException("embedding provider failed");
        var fail = new LeannEmbedder("failure", 2, (_, _) => throw error);
        Assert.Same(error, await Assert.ThrowsAsync<IOException>(() => LeannIndex.BuildAsync(Documents(1), fail)));
        var imported = LeannIndex.Compact(Documents(1), [[[]]], 0, LeannMetric.SquaredL2, fail);
        Assert.Same(error, await Assert.ThrowsAsync<IOException>(() => imported.SearchAsync(new float[] { 1, 0 }.AsMemory(), 1)));
        var empty = await LeannIndex.BuildAsync([], good);
        Assert.Empty(await empty.SearchAsync(new float[] { 1, 0 }.AsMemory(), 1));
        using var stream = new MemoryStream();
        empty.Save(stream);
        stream.Position = 0;
        Assert.Equal(0, LeannIndex.Load(stream, good).Count);
        using var emptyNative = new MemoryStream();
        empty.SaveFaissCompact(emptyNative);
        emptyNative.Position = 0;
        Assert.Equal(0, LeannIndex.LoadFaissCompact(emptyNative, [], good).Count);
        byte[] truncated = stream.ToArray()[..^1];
        Assert.Throws<InvalidDataException>(() => LeannIndex.Load(new MemoryStream(truncated), good));
        Assert.Throws<InvalidDataException>(() => LeannIndex.Load(new MemoryStream(new byte[8]), good));
        var linked = LeannIndex.Compact(Documents(2), [[[1]], [[0]]], 0, LeannMetric.SquaredL2, good);
        using var linkedStream = new MemoryStream();
        linked.Save(linkedStream);
        byte[] corruptEdge = linkedStream.ToArray();
        BitConverter.GetBytes(int.MaxValue).CopyTo(corruptEdge, corruptEdge.Length - sizeof(int));
        Assert.Throws<InvalidDataException>(() => LeannIndex.Load(new MemoryStream(corruptEdge), good));
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => imported.SearchAsync(new float[] { 1, 0 }.AsMemory(), cancellationToken: new(true)));
        await Assert.ThrowsAsync<ArgumentOutOfRangeException>(() => empty.SearchAsync(new float[] { 1, 0 }.AsMemory(), 0));
        await Assert.ThrowsAsync<ArgumentOutOfRangeException>(() => empty.SearchAsync(new float[] { 1, 0 }.AsMemory(), 1, new() { NeighborBatchSize = -1 }));
    }

    private static int[] IntArray(JsonElement array) => array.EnumerateArray().Select(v => v.GetInt32()).ToArray();

    [Fact]
    public async Task ImportsActualUpstreamCompactGraphAndExportsEquivalentNativeLayout()
    {
        using var oracle = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "oracle.json")));
        float[][] vectors = oracle.RootElement.GetProperty("vectors").EnumerateArray()
            .Select(row => row.EnumerateArray().Select(v => v.GetSingle()).ToArray()).ToArray();
        byte[] source = Convert.FromBase64String(oracle.RootElement.GetProperty("faissCompactBase64").GetString()!);
        var documents = Documents(vectors.Length);
        var embedder = Embedder(vectors);
        using var input = new MemoryStream(source);
        var imported = LeannIndex.LoadFaissCompact(input, documents, embedder, LeannMetric.SquaredL2);
        using var output = new MemoryStream();
        imported.SaveFaissCompact(output);
        output.Position = 0;
        var reloaded = LeannIndex.LoadFaissCompact(output, documents, embedder, LeannMetric.SquaredL2);
        Assert.Equal(SavedGraph(imported).SelectMany(a => a), SavedGraph(reloaded).SelectMany(a => a));
        Assert.Equal(0, imported.StoredEmbeddingCount);
        var result = await reloaded.SearchAsync(vectors[7].AsMemory(), 1);
        Assert.Equal(documents[7].Id, Assert.Single(result).Id);
        Assert.True(output.CanRead);
        Assert.Throws<InvalidDataException>(() => LeannIndex.LoadFaissCompact(new MemoryStream(source), documents, embedder));
        Assert.Throws<ArgumentException>(() => LeannIndex.LoadFaissCompact(new MemoryStream(source), documents[..^1], embedder, LeannMetric.SquaredL2));
        Assert.Throws<InvalidDataException>(() => LeannIndex.LoadFaissCompact(new MemoryStream(source[..^1]), documents, embedder, LeannMetric.SquaredL2));
        byte[] bad = source.ToArray();
        BitConverter.GetBytes(int.MaxValue).CopyTo(bad, bad.Length - sizeof(int));
        Assert.Throws<InvalidDataException>(() => LeannIndex.LoadFaissCompact(new MemoryStream(bad), documents, embedder, LeannMetric.SquaredL2));
    }

    private static int[][] SavedGraph(LeannIndex index)
    {
        using var stream = new MemoryStream();
        index.Save(stream);
        stream.Position = 8;
        using var reader = new BinaryReader(stream, Encoding.UTF8, true);
        reader.ReadBytes(reader.ReadInt32());
        reader.ReadInt32();
        reader.ReadInt32();
        int count = reader.ReadInt32();
        reader.ReadInt32();
        for (int i = 0; i < count * 2; i++)
        {
            reader.ReadBytes(reader.ReadInt32());
        }
        var graph = Enumerable.Range(0, 3).Select(_ => Enumerable.Range(0, reader.ReadInt32()).Select(_ => reader.ReadInt32()).ToArray()).ToArray();
        Assert.Equal(stream.Length, stream.Position);
        return graph;
    }
}
