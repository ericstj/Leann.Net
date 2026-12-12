using Microsoft.Extensions.AI;
using System.Numerics.Tensors;
using System.Buffers;

namespace LeannNet;

/// <summary>A reproducible batch embedder. Identity must include model revision and preprocessing.</summary>
public sealed class LeannEmbedder
{
    private readonly Func<IReadOnlyList<string>, CancellationToken, ValueTask<ReadOnlyMemory<float>[]>> _generate;

    public LeannEmbedder(string identity, int dimensions,
        Func<IReadOnlyList<string>, CancellationToken, ValueTask<ReadOnlyMemory<float>[]>> generate)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(identity);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(dimensions);
        ArgumentNullException.ThrowIfNull(generate);
        Identity = identity;
        Dimensions = dimensions;
        _generate = generate;
    }

    public string Identity { get; }
    public int Dimensions { get; }

    /// <summary>The generator remains owned by the caller and must support concurrent calls for concurrent searches.</summary>
    public static LeannEmbedder FromGenerator(string identity, int dimensions,
        IEmbeddingGenerator<string, Embedding<float>> generator)
    {
        ArgumentNullException.ThrowIfNull(generator);
        return new(identity, dimensions, async (texts, cancellationToken) =>
        {
            var result = await generator.GenerateAsync(texts, cancellationToken: cancellationToken).ConfigureAwait(false);
            return result.Select(e => e.Vector).ToArray();
        });
    }

    internal async ValueTask<float[][]> GenerateAsync(IReadOnlyList<string> texts, LeannMetric metric, CancellationToken token)
    {
        var result = await GenerateRawAsync(texts, token).ConfigureAwait(false);
        var prepared = new float[result.Length][];
        for (int i = 0; i < result.Length; i++)
        {
            prepared[i] = Prepare(result[i].Span, metric);
        }
        return prepared;
    }

    private async ValueTask<ReadOnlyMemory<float>[]> GenerateRawAsync(IReadOnlyList<string> texts, CancellationToken token)
    {
        token.ThrowIfCancellationRequested();
        var result = await _generate(texts, token).ConfigureAwait(false);
        if (result is null || result.Length != texts.Count)
        {
            throw new InvalidOperationException("Embedder returned an incorrect batch count.");
        }

        return result;
    }

    internal async ValueTask GenerateDistancesAsync(IReadOnlyList<string> texts, float[] query, LeannMetric metric,
        Memory<float> distances, CancellationToken token)
    {
        var result = await GenerateRawAsync(texts, token).ConfigureAwait(false);
        float[]? scratch = null;
        try
        {
            for (int i = 0; i < result.Length; i++)
            {
                ReadOnlySpan<float> vector = result[i].Span;
                Validate(vector);
                if (metric == LeannMetric.Cosine)
                {
                    float norm = TensorPrimitives.Norm(vector);
                    if (!float.IsFinite(norm))
                    {
                        throw new ArgumentException("Vector norm overflow.", nameof(vector));
                    }
                    if (norm > 0)
                    {
                        scratch ??= ArrayPool<float>.Shared.Rent(Dimensions);
                        var normalized = scratch.AsSpan(0, Dimensions);
                        TensorPrimitives.Divide(vector, norm, normalized);
                        distances.Span[i] = VectorDistance.Compute(query, normalized, metric);
                        continue;
                    }
                }
                distances.Span[i] = VectorDistance.Compute(query, vector, metric);
            }
        }
        finally
        {
            if (scratch is not null)
            {
                ArrayPool<float>.Shared.Return(scratch, clearArray: true);
            }
        }
    }

    private void Validate(ReadOnlySpan<float> vector)
    {
        if (vector.Length != Dimensions || vector.ContainsAnyExceptInRange(-float.MaxValue, float.MaxValue))
        {
            throw new ArgumentException("Vectors must have the declared dimensions and finite components.", nameof(vector));
        }

    }

    internal float[] Prepare(ReadOnlySpan<float> vector, LeannMetric metric)
    {
        Validate(vector);
        float[] copy = vector.ToArray();
        if (metric == LeannMetric.Cosine)
        {
            float norm = TensorPrimitives.Norm(copy);
            if (!float.IsFinite(norm))
            {
                throw new ArgumentException("Vector norm overflow.", nameof(vector));
            }
            if (norm > 0)
            {
                TensorPrimitives.Divide(copy, norm, copy);
            }
        }
        return copy;
    }
}

public enum LeannMetric { SquaredL2, InnerProduct, Cosine }

public sealed record LeannDocument(string Id, string Text);

public sealed record LeannMatch(string Id, string Text, float Distance);

public sealed record LeannBuildOptions
{
    public int GraphDegree { get; init; } = 32;
    public int ConstructionComplexity { get; init; } = 200;
    public int Seed { get; init; } = 12345;
    public int EmbeddingBatchSize { get; init; } = 128;
    public LeannMetric Metric { get; init; } = LeannMetric.InnerProduct;
    /// <summary>Opt into a two-pass adaptation of the upstream disabled experimental degree policy. Default is false.</summary>
    public bool HighDegreePreserving { get; init; }
}

public sealed record LeannSearchOptions
{
    public int Complexity { get; init; } = 64;
    public int BeamWidth { get; init; } = 1;
    /// <summary>Accumulate beam nodes until this many new neighbors are available. Zero uses BeamWidth instead.</summary>
    public int NeighborBatchSize { get; init; }
    /// <summary>Use the relative-distance stopping rule; false uses the upstream expanded-node budget instead.</summary>
    public bool CheckRelativeDistance { get; init; } = true;
    /// <summary>Optional supplied-table proportional PQ pruning. Null preserves the no-PQ default.</summary>
    public LeannPqPruning? PqPruning { get; init; }
    /// <summary>Result-only filter: excluded documents remain traversable for graph connectivity.</summary>
    public Func<LeannDocument, bool>? Filter { get; init; }
}

internal static class VectorDistance
{
    // Keep array arguments across the construction distance delegate; query batches use the span overload.
    internal static float Compute(float[] a, float[] b, LeannMetric metric)
    {
        float distance = metric == LeannMetric.SquaredL2
            ? TensorPrimitives.Distance(a, b) : -TensorPrimitives.Dot(a, b);
        if (metric == LeannMetric.SquaredL2)
        {
            distance *= distance;
        }
        if (!float.IsFinite(distance))
        {
            throw new ArgumentException("Vector distance overflow.");
        }
        return distance;
    }

    internal static float Compute(ReadOnlySpan<float> a, ReadOnlySpan<float> b, LeannMetric metric)
    {
        float distance = metric == LeannMetric.SquaredL2
            ? TensorPrimitives.Distance(a, b) : -TensorPrimitives.Dot(a, b);
        if (metric == LeannMetric.SquaredL2)
        {
            distance *= distance;
        }
        if (!float.IsFinite(distance))
        {
            throw new ArgumentException("Vector distance overflow.");
        }
        return distance;
    }
}
