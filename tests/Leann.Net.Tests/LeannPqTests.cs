using System.Text.Json;
using LeannNet;
using Xunit;

namespace Leann.Net.Tests;

public sealed class LeannPqTests
{
    private static float[] Floats(JsonElement element) => element.EnumerateArray().Select(v => v.GetSingle()).ToArray();
    private static int[] Ints(JsonElement element) => element.EnumerateArray().Select(v => v.GetInt32()).ToArray();
    private static LeannPqData Data(JsonElement root, string identity = "pq-fixture/v1") => new(identity,
        Floats(root.GetProperty("centroid")), Ints(root.GetProperty("offsets")), Floats(root.GetProperty("pivots")),
        root.GetProperty("codes").EnumerateArray().Select(v => v.GetByte()).ToArray());

    [Fact]
    public async Task SuppliedPivotsAndProportionalPruningMatchExecutedNativePqPath()
    {
        using var oracle = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "pq-oracle.json")));
        var root = oracle.RootElement;
        var data = Data(root);
        foreach (var lookup in root.GetProperty("lookups").EnumerateArray())
        {
            var table = data.CreateLookup(Floats(lookup.GetProperty("query")));
            Assert.Equal(data.CreateLookup(Floats(lookup.GetProperty("query")), useSimd: false), table);
            var expected = Floats(lookup.GetProperty("distances"));
            for (int n = 0; n < expected.Length; n++)
                Assert.InRange(Math.Abs(data.Distance(n, table) - expected[n]), 0, 0.00002f);
        }
        float[][] vectors = root.GetProperty("vectors").EnumerateArray().Select(Floats).ToArray();
        var evaluated = new List<int>();
        var embedder = new LeannEmbedder("pq-fixture/v1", 3, (texts, _) =>
        {
            evaluated.AddRange(texts.Select(int.Parse));
            return ValueTask.FromResult(texts.Select(t => (ReadOnlyMemory<float>)vectors[int.Parse(t)]).ToArray());
        });
        var documents = Enumerable.Range(0, vectors.Length).Select(i => new LeannDocument($"external:{i}", i.ToString())).ToArray();
        var links = root.GetProperty("graph").EnumerateArray().Select(row => new[] { Ints(row).ToList() }).ToArray();
        var index = LeannIndex.Compact(documents, links, 0, LeannMetric.InnerProduct, embedder);
        using var storage = new MemoryStream();
        data.Save(storage);
        storage.Position = 0;
        var loaded = LeannPqData.Load(storage);
        bool pruned = false;
        foreach (var test in root.GetProperty("searches").EnumerateArray())
        {
            evaluated.Clear();
            bool filter = test.GetProperty("filtered").GetBoolean();
            var options = new LeannSearchOptions
            {
                Complexity = test.GetProperty("ef").GetInt32(),
                BeamWidth = test.GetProperty("beam").GetInt32(),
                NeighborBatchSize = test.GetProperty("batchSize").GetInt32(),
                CheckRelativeDistance = test.GetProperty("relativeDistance").GetBoolean(),
                Filter = filter ? d => int.Parse(d.Text) % 2 == 1 : null,
                PqPruning = new(loaded, test.GetProperty("ratio").GetSingle()),
            };
            var actual = await index.SearchAsync(Floats(test.GetProperty("query")).AsMemory(), test.GetProperty("k").GetInt32(), options);
            Assert.Equal(Ints(test.GetProperty("ids")), actual.Select(m => int.Parse(m.Text)));
            Assert.Equal(Ints(test.GetProperty("evaluated")), evaluated);
            var expected = Floats(test.GetProperty("distances"));
            for (int i = 0; i < expected.Length; i++)
                Assert.InRange(Math.Abs(actual[i].Distance - expected[i]), 0, 0.00002f);
            pruned |= evaluated.Count < vectors.Length && options.PqPruning.PruningRatio > 0;
        }
        Assert.True(pruned);
    }

    [Fact]
    public void VectorizedLookupPreservesScalarRoundingAndOverflowChecks()
    {
        var random = new Random(819);
        float Next() => MathF.ScaleB((float)(random.NextDouble() * 2 - 1), random.Next(-60, 60));
        for (int repeat = 0; repeat < 8; repeat++)
        {
            float[] pivots = Enumerable.Range(0, 256 * 19).Select(_ => Next()).ToArray();
            float[] center = Enumerable.Range(0, 19).Select(_ => Next()).ToArray();
            float[] query = Enumerable.Range(0, 18).Select(_ => Next()).ToArray();
            var data = new LeannPqData("rounding", center, [0, 1, 7, 19], pivots, [0, 1, 2]);
            Assert.Equal(data.CreateLookup(query, useSimd: false), data.CreateLookup(query));
        }
        float[] overflowing = Enumerable.Repeat(float.MaxValue, 512).ToArray();
        var invalid = new LeannPqData("overflow", new float[2], [0, 2], overflowing, [0]);
        Assert.Throws<ArgumentException>(() => invalid.CreateLookup(new float[] { 1 }));
        Assert.Throws<ArgumentException>(() => invalid.CreateLookup(new float[] { 1 }, useSimd: false));
    }

    [Fact]
    public async Task SuppliedBuffersAreCopiedAndPqQueryStateIsIsolated()
    {
        using var oracle = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "pq-oracle.json")));
        var root = oracle.RootElement;
        float[] centroid = Floats(root.GetProperty("centroid")), pivots = Floats(root.GetProperty("pivots"));
        int[] offsets = Ints(root.GetProperty("offsets"));
        byte[] codes = root.GetProperty("codes").EnumerateArray().Select(v => v.GetByte()).ToArray();
        var data = new LeannPqData("pq-fixture/v1", centroid, offsets, pivots, codes);
        Array.Fill(centroid, float.NaN);
        Array.Fill(pivots, float.NaN);
        Array.Clear(offsets);
        Array.Fill(codes, (byte)0);
        float[][] vectors = root.GetProperty("vectors").EnumerateArray().Select(Floats).ToArray();
        var embedder = new LeannEmbedder("pq-fixture/v1", 3, async (texts, _) =>
        {
            await Task.Yield();
            return texts.Select(t => (ReadOnlyMemory<float>)vectors[int.Parse(t)]).ToArray();
        });
        var documents = Enumerable.Range(0, vectors.Length).Select(i => new LeannDocument(i.ToString(), i.ToString())).ToArray();
        var graph = root.GetProperty("graph").EnumerateArray().Select(row => new[] { Ints(row).ToList() }).ToArray();
        var index = LeannIndex.Compact(documents, graph, 0, LeannMetric.InnerProduct, embedder);
        var cases = root.GetProperty("searches").EnumerateArray().Where(test => test.GetProperty("ratio").GetSingle() == 1)
            .Take(8).ToArray();
        await Task.WhenAll(cases.Select(async test =>
        {
            var matches = await index.SearchAsync(Floats(test.GetProperty("query")).AsMemory(), test.GetProperty("k").GetInt32(),
                new()
                {
                    Complexity = test.GetProperty("ef").GetInt32(),
                    BeamWidth = test.GetProperty("beam").GetInt32(),
                    NeighborBatchSize = test.GetProperty("batchSize").GetInt32(),
                    CheckRelativeDistance = test.GetProperty("relativeDistance").GetBoolean(),
                    PqPruning = new(data, 1),
                    Filter = test.GetProperty("filtered").GetBoolean() ? d => int.Parse(d.Text) % 2 == 1 : null,
                });
            Assert.Equal(Ints(test.GetProperty("ids")), matches.Select(m => int.Parse(m.Text)));
        }));
    }

    [Fact]
    public async Task RejectsIncompatiblePqAndMalformedSuppliedTablesWithoutChangingDefaultSearch()
    {
        using var oracle = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "pq-oracle.json")));
        var root = oracle.RootElement;
        var data = Data(root);
        float[][] vectors = root.GetProperty("vectors").EnumerateArray().Select(Floats).ToArray();
        var embedder = new LeannEmbedder("pq-fixture/v1", 3, (texts, _) =>
            ValueTask.FromResult(texts.Select(t => (ReadOnlyMemory<float>)vectors[int.Parse(t)]).ToArray()));
        var documents = Enumerable.Range(0, vectors.Length).Select(i => new LeannDocument(i.ToString(), i.ToString())).ToArray();
        var index = await LeannIndex.BuildAsync(documents, embedder);
        float[] query = [1.19f, 0.217f, -0.5f];
        var before = await index.SearchAsync(query.AsMemory(), 3);
        foreach (float invalid in new[] { -0.1f, 1.1f, float.NaN, float.PositiveInfinity })
            await Assert.ThrowsAsync<ArgumentOutOfRangeException>(() => index.SearchAsync(query.AsMemory(), 3,
                new() { PqPruning = new(data, invalid) }));
        await Assert.ThrowsAsync<ArgumentException>(() => index.SearchAsync(query.AsMemory(), 3,
            new() { PqPruning = new(Data(root, "wrong-model")) }));
        var smaller = await LeannIndex.BuildAsync(documents[..^1], embedder);
        await Assert.ThrowsAsync<ArgumentException>(() => smaller.SearchAsync(query.AsMemory(), 3, new() { PqPruning = new(data) }));
        var l2 = await LeannIndex.BuildAsync(documents, embedder, new() { Metric = LeannMetric.SquaredL2 });
        await Assert.ThrowsAsync<ArgumentException>(() => l2.SearchAsync(query.AsMemory(), 3, new() { PqPruning = new(data) }));
        var cosine = await LeannIndex.BuildAsync(documents, embedder, new() { Metric = LeannMetric.Cosine });
        Assert.NotEmpty(await cosine.SearchAsync(query.AsMemory(), 3, new() { PqPruning = new(data) }));
        Assert.Equal(before, await index.SearchAsync(query.AsMemory(), 3));
        Assert.Throws<ArgumentException>(() => new LeannPqData("id", new float[4], [0, 1, 1, 4], new float[1024], [0, 1, 2]));
        Assert.Throws<ArgumentException>(() => new LeannPqData("id", new float[4], [0, 1, 4], new float[1023], [0, 1]));
        Assert.Throws<ArgumentException>(() => new LeannPqData("id", new float[4], [0, 1, 4], new float[1024], [0]));
        var invalidPivots = new float[1024]; invalidPivots[10] = float.NaN;
        Assert.Throws<ArgumentException>(() => new LeannPqData("id", new float[4], [0, 4], invalidPivots, [0]));
        using var stream = new MemoryStream(); data.Save(stream);
        Assert.Throws<InvalidDataException>(() => LeannPqData.Load(new MemoryStream(stream.ToArray()[..^1])));
        Assert.Throws<InvalidDataException>(() => LeannPqData.Load(new MemoryStream(new byte[8])));
    }
}
