using System.Numerics;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace LeannNet;

/// <summary>Immutable compact graph. Embeddings exist only while building or evaluating a search batch.</summary>
public sealed partial class LeannIndex
{
    private readonly LeannDocument[] _documents;
    private readonly int[] _nodeOffsets;
    private readonly int[] _levelPointers;
    private readonly int[] _neighbors;
    private readonly int _entry;
    private readonly LeannEmbedder _embedder;

    private LeannIndex(LeannDocument[] documents, int[] nodeOffsets, int[] levelPointers,
        int[] neighbors, int entry, LeannMetric metric, LeannEmbedder embedder)
    {
        _documents = documents;
        _nodeOffsets = nodeOffsets;
        _levelPointers = levelPointers;
        _neighbors = neighbors;
        _entry = entry;
        Metric = metric;
        _embedder = embedder;
    }

    public int Count => _documents.Length;
    public int Dimensions => _embedder.Dimensions;
    public string EmbedderIdentity => _embedder.Identity;
    public LeannMetric Metric { get; }
    public int EdgeCount => _neighbors.Length;
    /// <summary>Bytes in the compact graph arrays, excluding CLR headers and source text.</summary>
    public long GraphBytes => ((long)_nodeOffsets.Length + _levelPointers.Length + _neighbors.Length) * sizeof(int);
    public int StoredEmbeddingCount => 0;

    public static async Task<LeannIndex> BuildAsync(IEnumerable<LeannDocument> documents, LeannEmbedder embedder,
        LeannBuildOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(documents);
        ArgumentNullException.ThrowIfNull(embedder);
        options ??= new();
        if (options.GraphDegree < 2 || options.GraphDegree > 32768 || options.ConstructionComplexity < options.GraphDegree ||
            options.EmbeddingBatchSize <= 0 || !Enum.IsDefined(options.Metric))
        {
            throw new ArgumentOutOfRangeException(nameof(options));
        }
        LeannDocument[] items = documents.ToArray();
        var ids = new HashSet<string>(StringComparer.Ordinal);
        foreach (var document in items)
        {
            ArgumentNullException.ThrowIfNull(document);
            ArgumentException.ThrowIfNullOrWhiteSpace(document.Id);
            ArgumentNullException.ThrowIfNull(document.Text);
            if (!ids.Add(document.Id))
            {
                throw new ArgumentException("Duplicate document id.", nameof(documents));
            }
        }
        var vectors = new List<float[]>(items.Length);
        foreach (var batch in items.Chunk(options.EmbeddingBatchSize))
        {
            vectors.AddRange(await embedder.GenerateAsync(batch.Select(d => d.Text).ToArray(), options.Metric, cancellationToken).ConfigureAwait(false));
        }
        cancellationToken.ThrowIfCancellationRequested();
        float[][] data = vectors.ToArray();
        var graph = new GraphBuilder(data, options, cancellationToken).Build();
        if (options.HighDegreePreserving && items.Length > 0)
        {
            int[] degrees = graph.Links.Select(l => l[0].Count).ToArray();
            graph = new GraphBuilder(data, options, cancellationToken).Build(degrees);
        }
        cancellationToken.ThrowIfCancellationRequested();
        return Compact(items, graph.Links, graph.Entry, options.Metric, embedder);
    }

    internal static LeannIndex Compact(LeannDocument[] documents, List<int>[][] links, int entry, LeannMetric metric, LeannEmbedder embedder)
    {
        var offsets = new List<int> { 0 };
        var pointers = new List<int>();
        var neighbors = new List<int>();
        foreach (var node in links)
        {
            foreach (var level in node)
            {
                pointers.Add(neighbors.Count);
                neighbors.AddRange(level);
            }
            pointers.Add(neighbors.Count);
            offsets.Add(pointers.Count);
        }
        return new(documents.ToArray(), offsets.ToArray(), pointers.ToArray(), neighbors.ToArray(), entry, metric, embedder);
    }

    private ReadOnlyMemory<int> Neighbors(int node, int level)
    {
        int pointer = _nodeOffsets[node] + level;
        int start = _levelPointers[pointer];
        return _neighbors.AsMemory(start, _levelPointers[pointer + 1] - start);
    }

    public async Task<IReadOnlyList<LeannMatch>> SearchAsync(string query, int k = 10,
        LeannSearchOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(query);
        var vector = await _embedder.GenerateAsync([query], Metric, cancellationToken).ConfigureAwait(false);
        return await SearchPreparedAsync(vector[0], k, options, cancellationToken).ConfigureAwait(false);
    }

    public Task<IReadOnlyList<LeannMatch>> SearchAsync(ReadOnlyMemory<float> query, int k = 10,
        LeannSearchOptions? options = null, CancellationToken cancellationToken = default) =>
        SearchPreparedAsync(_embedder.Prepare(query.Span, Metric), k, options, cancellationToken);

    private async Task<IReadOnlyList<LeannMatch>> SearchPreparedAsync(float[] prepared, int k,
        LeannSearchOptions? options, CancellationToken cancellationToken)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(k);
        options ??= new();
        if (options.Complexity <= 0 || options.BeamWidth <= 0 || options.NeighborBatchSize < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(options));
        }
        LeannPqData? pq = options.PqPruning?.Data;
        float selectRatio = 1;
        if (options.PqPruning is { } pruning)
        {
            ArgumentNullException.ThrowIfNull(pruning.Data);
            if (!float.IsFinite(pruning.PruningRatio) || pruning.PruningRatio < 0 || pruning.PruningRatio > 1)
            {
                throw new ArgumentOutOfRangeException(nameof(options), "PQ pruning ratio must be between zero and one.");
            }
            if (Metric == LeannMetric.SquaredL2 || pq!.Dimensions != Dimensions || pq.Count != Count ||
                pq.EmbedderIdentity != EmbedderIdentity)
            {
                throw new ArgumentException("PQ requires compatible padded MIPS tables, inner-product/cosine metric, exact identity and ordinal count.", nameof(options));
            }
            selectRatio = 1 - pruning.PruningRatio;
        }
        cancellationToken.ThrowIfCancellationRequested();
        if (Count == 0)
        {
            return Array.Empty<LeannMatch>();
        }
        // Only scalar distances are cached, never recomputed embeddings; this state is query-local.
        var distances = new Dictionary<int, float>();
        int[] missing = new int[32];
        float[] scores = new float[32];
        async ValueTask Evaluate(ReadOnlyMemory<int> nodes)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int count = 0;
            foreach (int node in nodes.Span)
            {
                if (!distances.ContainsKey(node))
                {
                    if (count == missing.Length)
                    {
                        Array.Resize(ref missing, missing.Length * 2);
                        Array.Resize(ref scores, scores.Length * 2);
                    }
                    missing[count++] = node;
                }
            }
            if (count == 0)
            {
                return;
            }
            var texts = new string[count];
            for (int i = 0; i < count; i++)
            {
                texts[i] = _documents[missing[i]].Text;
            }
            await _embedder.GenerateDistancesAsync(texts, prepared, Metric, scores.AsMemory(0, count), cancellationToken).ConfigureAwait(false);
            for (int i = 0; i < count; i++)
            {
                distances.Add(missing[i], scores[i]);
            }
        }

        int nearest = _entry;
        await Evaluate(new int[] { nearest }).ConfigureAwait(false);
        int maxLevel = _nodeOffsets[nearest + 1] - _nodeOffsets[nearest] - 2;
        for (int level = maxLevel; level > 0; level--)
        {
            while (true)
            {
                int previous = nearest;
                var neighbors = Neighbors(nearest, level);
                await Evaluate(neighbors).ConfigureAwait(false);
                foreach (int neighbor in neighbors.Span)
                {
                    if (distances[neighbor] < distances[nearest])
                    {
                        nearest = neighbor;
                    }
                }
                if (nearest == previous)
                {
                    break;
                }
            }
        }

        int ef = Math.Max(k, options.Complexity);
        var candidates = new MinimaxCandidates(ef);
        var visited = new HashSet<int> { nearest };
        var results = new List<(float Distance, int Node)>(Math.Min(k, 64));
        void AddResult(int node)
        {
            if (options.Filter is null || options.Filter(_documents[node]))
            {
                float distance = distances[node];
                if (pq is null)
                {
                    results.Add((distance, node));
                    return;
                }
                if (results.Count >= k && distance >= results[^1].Distance)
                {
                    return;
                }
                int position = results.BinarySearch((distance, node));
                results.Insert(~position, (distance, node));
                if (results.Count > k)
                {
                    results.RemoveAt(results.Count - 1);
                }
            }
        }
        candidates.Push(nearest, distances[nearest]);
        AddResult(nearest);
        int expanded = 0;
        float[]? lookup = pq?.CreateLookup(prepared);
        var pqCandidates = pq is null ? null : new SortedSet<(float Distance, int Node)>();
        int[] frontier = new int[64];
        while (candidates.Any)
        {
            int frontierCount = 0;
            int beamNodes = 0;
            int neighborCount = 0;
            while (candidates.Any && (options.NeighborBatchSize > 0
                ? beamNodes == 0 || neighborCount < options.NeighborBatchSize : beamNodes < options.BeamWidth))
            {
                var (node, distance) = candidates.PopMin();
                if (options.CheckRelativeDistance && candidates.CountBelow(distance) >= options.Complexity)
                {
                    break;
                }
                int unseen = 0;
                foreach (int neighbor in Neighbors(node, 0).Span)
                {
                    if (!visited.Contains(neighbor))
                    {
                        if (frontierCount == frontier.Length)
                        {
                            Array.Resize(ref frontier, frontier.Length * 2);
                        }
                        frontier[frontierCount++] = neighbor;
                        unseen++;
                    }
                }
                neighborCount = (int)(neighborCount + unseen * selectRatio);
                beamNodes++;
            }
            Array.Sort(frontier, 0, frontierCount);
            int unique = 0;
            for (int i = 0; i < frontierCount; i++)
            {
                if (i == 0 || frontier[i] != frontier[i - 1])
                {
                    frontier[unique++] = frontier[i];
                }
            }
            if (pq is not null && beamNodes > 0)
            {
                for (int i = 0; i < unique; i++)
                {
                    int node = frontier[i];
                    pqCandidates!.Add((pq.Distance(node, lookup!), node));
                }
                int toSelect = Math.Max(1, (int)(unique * selectRatio));
                unique = 0;
                while (unique < toSelect && pqCandidates!.Count > 0)
                {
                    var best = pqCandidates.Min;
                    pqCandidates.Remove(best);
                    frontier[unique++] = best.Node;
                }
            }
            else if (beamNodes == 0)
            {
                continue;
            }
            for (int i = 0; i < unique; i++)
            {
                visited.Add(frontier[i]);
            }
            await Evaluate(frontier.AsMemory(0, unique)).ConfigureAwait(false);
            for (int i = 0; i < unique; i++)
            {
                int node = frontier[i];
                AddResult(node);
                candidates.Push(node, distances[node]);
            }
            expanded += beamNodes;
            if (!options.CheckRelativeDistance && expanded > options.Complexity)
            {
                break;
            }
        }
        if (pq is null)
        {
            results.Sort();
        }
        var matches = new LeannMatch[Math.Min(k, results.Count)];
        for (int i = 0; i < matches.Length; i++)
        {
            var (distance, node) = results[i];
            matches[i] = new(_documents[node].Id, _documents[node].Text, distance);
        }
        return matches;
    }
}

// FAISS's bounded minimax queue retains popped distances for its relative-distance stopping rule.
internal sealed class MinimaxCandidates(int capacity)
{
    private int[] _ids = new int[Math.Min(capacity, 64)];
    private float[] _distances = new float[Math.Min(capacity, 64)];
    private int _count;
    private int _active;
    internal bool Any => _active > 0;

    private static bool Greater(float aDistance, int aNode, float bDistance, int bNode) =>
        aDistance > bDistance || (aDistance == bDistance && aNode > bNode);

    internal void Push(int node, float distance)
    {
        if (_count == capacity)
        {
            if (distance >= _distances[0])
            {
                return;
            }
            if (_ids[0] >= 0)
            {
                _active--;
            }
            _count--;
            int lastNode = _ids[_count];
            float lastDistance = _distances[_count];
            if (_count > 0)
            {
                int position = 0;
                while (position * 2 + 1 < _count)
                {
                    int child = position * 2 + 1;
                    if (child + 1 < _count && !Greater(_distances[child], _ids[child], _distances[child + 1], _ids[child + 1]))
                    {
                        child++;
                    }
                    if (Greater(lastDistance, lastNode, _distances[child], _ids[child]))
                    {
                        break;
                    }
                    _ids[position] = _ids[child];
                    _distances[position] = _distances[child];
                    position = child;
                }
                _ids[position] = lastNode;
                _distances[position] = lastDistance;
            }
        }
        if (_count == _ids.Length)
        {
            int size = (int)Math.Min(capacity, (long)_ids.Length * 2);
            Array.Resize(ref _ids, size);
            Array.Resize(ref _distances, size);
        }
        int index = _count++;
        while (index > 0)
        {
            int parent = (index - 1) / 2;
            if (!Greater(distance, node, _distances[parent], _ids[parent]))
            {
                break;
            }
            _ids[index] = _ids[parent];
            _distances[index] = _distances[parent];
            index = parent;
        }
        _ids[index] = node;
        _distances[index] = distance;
        _active++;
    }

    internal (int Node, float Distance) PopMin()
    {
        int best = -1;
        for (int i = _count - 1; i >= 0; i--)
        {
            if (_ids[i] >= 0 && (best < 0 || _distances[i] < _distances[best]))
            {
                best = i;
            }
        }
        if (best < 0)
        {
            return (-1, float.PositiveInfinity);
        }
        var item = (_ids[best], _distances[best]);
        _ids[best] = -1;
        _active--;
        return item;
    }
    internal int CountBelow(float distance)
    {
        int count = 0;
        int i = 0;
        ref float distances = ref MemoryMarshal.GetArrayDataReference(_distances);
        if (Vector256.IsHardwareAccelerated)
        {
            var threshold = Vector256.Create(distance);
            for (; i <= _count - Vector256<float>.Count; i += Vector256<float>.Count)
            {
                var below = Vector256.LessThan(Vector256.LoadUnsafe(ref distances, (nuint)i), threshold);
                count += BitOperations.PopCount(Vector256.ExtractMostSignificantBits(below));
            }
        }
        else if (Vector128.IsHardwareAccelerated)
        {
            var threshold = Vector128.Create(distance);
            for (; i <= _count - Vector128<float>.Count; i += Vector128<float>.Count)
            {
                var below = Vector128.LessThan(Vector128.LoadUnsafe(ref distances, (nuint)i), threshold);
                count += BitOperations.PopCount(Vector128.ExtractMostSignificantBits(below));
            }
        }
        for (; i < _count; i++)
        {
            if (_distances[i] < distance)
            {
                count++;
            }
        }
        return count;
    }
}
