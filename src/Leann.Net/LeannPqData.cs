using System.Text;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace LeannNet;

/// <summary>Immutable supplied PQ pivots and ordinal codes for the pinned fork's padded MIPS pruning path.</summary>
public sealed class LeannPqData
{
    private readonly float[] _tables;
    private readonly float[] _centroid;
    private readonly int[] _offsets;
    private readonly byte[] _codes;

    /// <param name="embedderIdentity">Exact model and preprocessing identity used to produce the graph and codes.</param>
    /// <param name="centroid">Centering vector in the upstream padded space: embedding dimensions plus one.</param>
    /// <param name="chunkOffsets">Strictly increasing dimension boundaries, starting at zero and ending at centroid length.</param>
    /// <param name="centroids">256 row-major pivots, each with centroid.Length components, as in upstream tables_original.</param>
    /// <param name="codes">Node-major byte codes: one centroid ID per chunk, in graph ordinal order.</param>
    public LeannPqData(string embedderIdentity, ReadOnlySpan<float> centroid, ReadOnlySpan<int> chunkOffsets,
        ReadOnlySpan<float> centroids, ReadOnlySpan<byte> codes)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(embedderIdentity);
        if (centroid.Length < 2 || centroid.Length > 1_000_000 ||
            centroids.Length != (long)centroid.Length * 256 ||
            chunkOffsets.Length < 2 || chunkOffsets[0] != 0 || chunkOffsets[^1] != centroid.Length ||
            centroid.ContainsAnyExceptInRange(-float.MaxValue, float.MaxValue) ||
            centroids.ContainsAnyExceptInRange(-float.MaxValue, float.MaxValue))
        {
            throw new ArgumentException("Expected 256 finite row-major pivots, a finite padded centroid and complete chunk boundaries.");
        }
        for (int i = 1; i < chunkOffsets.Length; i++)
        {
            if (chunkOffsets[i] <= chunkOffsets[i - 1])
            {
                throw new ArgumentException("PQ chunks must be nonempty and ordered.", nameof(chunkOffsets));
            }
        }
        if (codes.Length % (chunkOffsets.Length - 1) != 0)
        {
            throw new ArgumentException("PQ codes must contain one byte per node and chunk.", nameof(codes));
        }
        EmbedderIdentity = embedderIdentity;
        _centroid = centroid.ToArray();
        _offsets = chunkOffsets.ToArray();
        _codes = codes.ToArray();
        _tables = new float[centroids.Length];
        for (int row = 0; row < 256; row++)
        {
            for (int d = 0; d < centroid.Length; d++)
            {
                _tables[d * 256 + row] = centroids[row * centroid.Length + d];
            }
        }
    }

    public string EmbedderIdentity { get; }
    public int Dimensions => _centroid.Length - 1;
    public int ChunkCount => _offsets.Length - 1;
    public int Count => _codes.Length / ChunkCount;
    /// <summary>Array payload only; pivots are not corpus embeddings.</summary>
    public long StorageBytes => ((long)_tables.Length + _centroid.Length + _offsets.Length) * sizeof(int) + _codes.Length;

    internal float[] CreateLookup(ReadOnlySpan<float> query, bool useSimd = true)
    {
        var prepared = new float[_centroid.Length];
        double normSquared = 0;
        for (int d = 0; d < query.Length; d++)
        {
            normSquared += (double)query[d] * query[d];
        }
        float norm = (float)Math.Sqrt(normSquared);
        if (norm <= 0)
        {
            norm = 1;
        }
        for (int d = 0; d < prepared.Length; d++)
        {
            prepared[d] = (d < query.Length ? query[d] / norm : 0) - _centroid[d];
        }
        var lookup = new float[256 * ChunkCount];
        ref float tables = ref MemoryMarshal.GetArrayDataReference(_tables);
        ref float distances = ref MemoryMarshal.GetArrayDataReference(lookup);
        for (int chunk = 0; chunk < ChunkCount; chunk++)
        {
            for (int d = _offsets[chunk]; d < _offsets[chunk + 1]; d++)
            {
                int row = 0;
                if (useSimd && Vector256.IsHardwareAccelerated)
                {
                    var queryValue = Vector256.Create((double)prepared[d]);
                    for (; row < 256; row += Vector256<float>.Count)
                    {
                        var (lower, upper) = Vector256.Widen(Vector256.LoadUnsafe(ref tables, (nuint)(d * 256 + row)));
                        lower -= queryValue;
                        upper -= queryValue;
                        // Keep double subtraction/squaring, float rounding, and dimension-order addition from pq.cpp.
                        var squared = Vector256.Narrow(lower * lower, upper * upper);
                        var sum = Vector256.LoadUnsafe(ref distances, (nuint)(chunk * 256 + row)) + squared;
                        sum.StoreUnsafe(ref distances, (nuint)(chunk * 256 + row));
                    }
                }
                else if (useSimd && Vector128.IsHardwareAccelerated)
                {
                    var queryValue = Vector128.Create((double)prepared[d]);
                    for (; row < 256; row += Vector128<float>.Count)
                    {
                        var (lower, upper) = Vector128.Widen(Vector128.LoadUnsafe(ref tables, (nuint)(d * 256 + row)));
                        lower -= queryValue;
                        upper -= queryValue;
                        var squared = Vector128.Narrow(lower * lower, upper * upper);
                        var sum = Vector128.LoadUnsafe(ref distances, (nuint)(chunk * 256 + row)) + squared;
                        sum.StoreUnsafe(ref distances, (nuint)(chunk * 256 + row));
                    }
                }
                for (; row < 256; row++)
                {
                    double difference = (double)_tables[d * 256 + row] - prepared[d];
                    lookup[chunk * 256 + row] += (float)(difference * difference);
                }
            }
        }
        if (lookup.AsSpan().ContainsAnyExceptInRange(0, float.MaxValue))
        {
            throw new ArgumentException("PQ lookup distance overflow.");
        }
        return lookup;
    }

    internal float Distance(int node, float[] lookup)
    {
        float distance = 0;
        for (int chunk = 0; chunk < ChunkCount; chunk++)
        {
            distance += lookup[chunk * 256 + _codes[node * ChunkCount + chunk]];
        }
        if (!float.IsFinite(distance))
        {
            throw new ArgumentException("PQ distance overflow.");
        }
        return distance;
    }

    /// <summary>Save supplied PQ data separately from the graph; leaves the stream open. This is a managed format.</summary>
    public void Save(Stream stream)
    {
        ArgumentNullException.ThrowIfNull(stream);
        using var writer = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: true);
        writer.Write(0x5150454C);
        writer.Write(1);
        byte[] identity = Encoding.UTF8.GetBytes(EmbedderIdentity);
        if (identity.Length > 16_777_216)
        {
            throw new ArgumentException("Embedding identity exceeds 16 MiB.");
        }
        writer.Write(identity.Length);
        writer.Write(identity);
        writer.Write(_centroid.Length);
        writer.Write(ChunkCount);
        writer.Write(Count);
        foreach (float value in _centroid)
        {
            writer.Write(value);
        }
        foreach (int value in _offsets)
        {
            writer.Write(value);
        }
        for (int row = 0; row < 256; row++)
        {
            for (int d = 0; d < _centroid.Length; d++)
            {
                writer.Write(_tables[d * 256 + row]);
            }
        }
        writer.Write(_codes);
    }

    /// <summary>Load the managed PQ format. Query options validate identity, dimensions and ordinal count against the index.</summary>
    public static LeannPqData Load(Stream stream)
    {
        ArgumentNullException.ThrowIfNull(stream);
        using var reader = new BinaryReader(stream, Encoding.UTF8, leaveOpen: true);
        try
        {
            if (reader.ReadInt32() != 0x5150454C || reader.ReadInt32() != 1)
            {
                throw new InvalidDataException("Not a supported Leann.Net PQ table.");
            }
            int identityLength = reader.ReadInt32();
            if (identityLength < 0 || identityLength > 16_777_216)
            {
                throw new InvalidDataException("Invalid PQ identity length.");
            }
            byte[] identityBytes = reader.ReadBytes(identityLength);
            if (identityBytes.Length != identityLength)
            {
                throw new InvalidDataException("Truncated PQ identity.");
            }
            string identity = new UTF8Encoding(false, true).GetString(identityBytes);
            int dimensions = reader.ReadInt32(), chunks = reader.ReadInt32(), count = reader.ReadInt32();
            if (dimensions < 2 || dimensions > 1_000_000 || chunks < 1 || chunks > dimensions || count < 0 ||
                (long)count * chunks > 100_000_000)
            {
                throw new InvalidDataException("Invalid PQ dimensions or code count.");
            }
            long bytes = ((long)dimensions * 257 + chunks + 1) * sizeof(int) + (long)count * chunks;
            if (stream.CanSeek && bytes > stream.Length - stream.Position)
            {
                throw new InvalidDataException("Truncated PQ table.");
            }
            float[] centroid = new float[dimensions], pivots = new float[dimensions * 256];
            int[] offsets = new int[chunks + 1];
            for (int d = 0; d < centroid.Length; d++)
            {
                centroid[d] = reader.ReadSingle();
            }
            for (int c = 0; c < offsets.Length; c++)
            {
                offsets[c] = reader.ReadInt32();
            }
            for (int p = 0; p < pivots.Length; p++)
            {
                pivots[p] = reader.ReadSingle();
            }
            byte[] codes = reader.ReadBytes(count * chunks);
            if (codes.Length != count * chunks)
            {
                throw new InvalidDataException("Truncated PQ codes.");
            }
            return new(identity, centroid, offsets, pivots, codes);
        }
        catch (EndOfStreamException e)
        {
            throw new InvalidDataException("Truncated PQ table.", e);
        }
        catch (ArgumentException e)
        {
            throw new InvalidDataException("Invalid PQ table.", e);
        }
    }
}

/// <summary>Opt-in level-zero PQ pruning using upstream's proportional global-set selection.</summary>
public sealed record LeannPqPruning(LeannPqData Data, float PruningRatio = 0.5f);
