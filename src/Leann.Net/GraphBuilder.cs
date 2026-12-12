namespace LeannNet;

// Managed translation of FAISS HNSW add_links_starting_from, add_link and shrink_neighbor_list.
internal sealed class GraphBuilder(float[][] vectors, LeannBuildOptions options, CancellationToken cancellationToken = default)
{
    private readonly List<int>[][] _links = new List<int>[vectors.Length][];
    private readonly Random _random = new(options.Seed);
    private int _entry = -1;
    private int _maxLevel = -1;

    internal (int Entry, List<int>[][] Links) Build(int[]? originalDegrees = null)
    {
        int threshold = originalDegrees is null ? 0 : DegreeThreshold(originalDegrees);
        Func<int> nextBit = () => _random.Next(2);
        for (int i = 0; i < vectors.Length; i++)
        {
            int level = Math.Min(31, (int)(-Math.Log(1 - _random.NextDouble()) / Math.Log(options.GraphDegree)));
            _links[i] = Enumerable.Range(0, level + 1).Select(_ => new List<int>()).ToArray();
        }

        // FAISS inserts preassigned levels in descending buckets to avoid dataset-order bias.
        foreach (var bucket in Enumerable.Range(0, vectors.Length).GroupBy(i => _links[i].Length).OrderByDescending(g => g.Key))
        {
            int[] order = bucket.ToArray();
            _random.Shuffle(order);
            foreach (int id in order)
            {
                cancellationToken.ThrowIfCancellationRequested();
                int cap = ForwardCapacity(options.GraphDegree, _links[id].Length - 1,
                    originalDegrees?[id], threshold, nextBit);
                Add(id, cap);
            }
        }
        return (_entry, _links);
    }

    internal static int DegreeThreshold(int[] degrees) => degrees.OrderDescending().ElementAt(Math.Max(0, (int)(degrees.Length * 0.02) - 1));

    internal static int ForwardCapacity(int graphDegree, int level, int? originalDegree, int threshold, Func<int> nextBit)
    {
        // The fork's ems budget applies to the insertion bucket, not the target layer.
        if (level > 0)
        {
            return int.MaxValue;
        }
        return originalDegree.HasValue && originalDegree.Value < threshold
            ? 6 + nextBit() : graphDegree * 2;
    }

    private float Distance(int a, int b) => VectorDistance.Compute(vectors[a], vectors[b], options.Metric);

    private void Add(int id, int cap)
    {
        int top = _links[id].Length - 1;
        if (_entry < 0)
        {
            _entry = id;
            _maxLevel = top;
            return;
        }
        int nearest = _entry;
        float distance = Distance(id, nearest);
        for (int level = _maxLevel; level > top; level--)
        {
            bool moved;
            do
            {
                moved = false;
                foreach (int neighbor in _links[nearest][level].ToArray())
                {
                    float d = Distance(id, neighbor);
                    if (d < distance)
                    {
                        distance = d;
                        nearest = neighbor;
                        moved = true;
                    }
                }
            } while (moved);
        }

        for (int level = Math.Min(top, _maxLevel); level >= 0; level--)
        {
            List<int> candidates = Find(id, nearest, level);
            List<int> selected = Prune(id, candidates, cap, Distance);
            // Upstream writes the selected max-heap from farthest to nearest.
            foreach (int neighbor in selected.OrderByDescending(n => Distance(id, n)).ThenByDescending(n => n))
            {
                AddLink(id, neighbor, level);
                AddLink(neighbor, id, level);
            }
        }
        if (top > _maxLevel)
        {
            _entry = id;
            _maxLevel = top;
        }
    }

    private List<int> Find(int query, int entry, int level)
    {
        var visited = new HashSet<int> { entry };
        var candidates = new PriorityQueue<int, (float, int)>();
        var results = new PriorityQueue<int, (float, int)>();
        float initial = Distance(query, entry);
        candidates.Enqueue(entry, (initial, entry));
        results.Enqueue(entry, (-initial, -entry));
        while (candidates.TryDequeue(out int current, out var priority))
        {
            if (priority.Item1 > -results.PeekPriority().Item1)
            {
                break;
            }
            foreach (int neighbor in _links[current][level])
            {
                if (!visited.Add(neighbor))
                {
                    continue;
                }
                float d = Distance(query, neighbor);
                if (results.Count < options.ConstructionComplexity || d < -results.PeekPriority().Item1)
                {
                    candidates.Enqueue(neighbor, (d, neighbor));
                    results.Enqueue(neighbor, (-d, -neighbor));
                    if (results.Count > options.ConstructionComplexity)
                    {
                        results.Dequeue();
                    }
                }
            }
        }
        return results.UnorderedItems.Select(x => x.Element).ToList();
    }

    private void AddLink(int source, int target, int level)
    {
        List<int> links = _links[source][level];
        if (links.Contains(target))
        {
            return;
        }
        links.Add(target);
        int capacity = options.GraphDegree * (level == 0 ? 2 : 1);
        if (links.Count > capacity)
        {
            _links[source][level] = Prune(source, links, capacity, Distance)
                .OrderByDescending(n => Distance(source, n)).ThenByDescending(n => n).ToList();
        }
    }

    internal static List<int> Prune(int query, List<int> candidates, int capacity, Func<int, int, float> distance)
    {
        if (candidates.Count < capacity)
        {
            return new(candidates);
        }
        var selected = new List<int>();
        foreach (int candidate in candidates.OrderBy(n => distance(query, n)).ThenBy(n => n))
        {
            float d = distance(query, candidate);
            if (selected.All(n => distance(n, candidate) >= d))
            {
                selected.Add(candidate);
                if (selected.Count == capacity)
                {
                    break;
                }
            }
        }
        return selected;
    }
}

internal static class PriorityQueueExtensions
{
    internal static TPriority PeekPriority<TElement, TPriority>(this PriorityQueue<TElement, TPriority> queue)
    {
        queue.TryPeek(out _, out TPriority? priority);
        return priority!;
    }
}
