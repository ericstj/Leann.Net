using LeannNet;

// Small transparent bag-of-words embedder for the runnable example, not a pretrained model.
string[] vocabulary = ["cat", "dog", "graph", "vector"];
var embedder = new LeannEmbedder("example-word-counts/v1", vocabulary.Length, (texts, cancellationToken) =>
{
    cancellationToken.ThrowIfCancellationRequested();
    return ValueTask.FromResult(texts.Select(text => (ReadOnlyMemory<float>)vocabulary
        .Select(word => (float)text.Split(' ').Count(token => token.Equals(word, StringComparison.OrdinalIgnoreCase)))
        .ToArray()).ToArray());
});

LeannDocument[] documents = [
    new("pets", "cat dog cat"),
    new("search", "graph vector graph"),
    new("mixed", "cat vector"),
];
var index = await LeannIndex.BuildAsync(documents, embedder, new() { Metric = LeannMetric.Cosine });
using var storage = new MemoryStream();
index.Save(storage);
storage.Position = 0;
var loaded = LeannIndex.Load(storage, embedder);
foreach (var match in await loaded.SearchAsync("graph vector", k: 2))
{
    Console.WriteLine($"{match.Id}: distance={match.Distance:F4}; {match.Text}");
}
Console.WriteLine($"Graph: {loaded.GraphBytes} bytes; persisted embeddings: {loaded.StoredEmbeddingCount}");
