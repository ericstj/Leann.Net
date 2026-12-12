using System.Text;

namespace LeannNet;

public sealed partial class LeannIndex
{
    private const uint FaissHnswFlat = 0x664E4849;
    private const uint FaissNullStorage = 0x6C6C756E;

    /// <summary>Import pinned LEANN's vector-free compact FAISS HNSW format. Documents must follow FAISS ordinal order.</summary>
    /// <remarks>FAISS files contain no embedding identity or text. The caller must supply matching documents and embedder.
    /// Cosine must be specified explicitly because FAISS serializes it as inner product. The stream remains open.</remarks>
    public static LeannIndex LoadFaissCompact(Stream stream, IEnumerable<LeannDocument> documents,
        LeannEmbedder embedder, LeannMetric metric = LeannMetric.InnerProduct)
    {
        ArgumentNullException.ThrowIfNull(stream);
        ArgumentNullException.ThrowIfNull(documents);
        ArgumentNullException.ThrowIfNull(embedder);
        if (!Enum.IsDefined(metric))
        {
            throw new ArgumentOutOfRangeException(nameof(metric));
        }
        LeannDocument[] items = documents.ToArray();
        var ids = new HashSet<string>(StringComparer.Ordinal);
        foreach (var item in items)
        {
            if (item is null || string.IsNullOrWhiteSpace(item.Id) || item.Text is null || !ids.Add(item.Id))
            {
                throw new ArgumentException("Documents must have distinct nonempty ids and non-null text.", nameof(documents));
            }
        }
        try
        {
            using var reader = new BinaryReader(stream, Encoding.UTF8, leaveOpen: true);
            if (reader.ReadUInt32() != FaissHnswFlat)
            {
                throw new InvalidDataException("Only LEANN compact IndexHNSWFlat is supported.");
            }
            int dimensions = reader.ReadInt32();
            long count = reader.ReadInt64();
            reader.ReadInt64();
            reader.ReadInt64();
            bool trained = reader.ReadBoolean();
            int storedMetric = reader.ReadInt32();
            if (dimensions != embedder.Dimensions || count != items.Length)
            {
                throw new ArgumentException("FAISS dimensions/document count do not match the supplied embedder and documents.");
            }
            if (!trained || storedMetric != (metric == LeannMetric.SquaredL2 ? 1 : 0))
            {
                throw new InvalidDataException("FAISS metric is unsupported or does not match the explicitly supplied metric.");
            }
            int probabilityCount = ReadFaissLength(reader, 128);
            for (int i = 0; i < probabilityCount; i++)
            {
                if (!double.IsFinite(reader.ReadDouble()))
                {
                    throw new InvalidDataException("Invalid FAISS level probabilities.");
                }
            }
            int[] capacities = ReadFaissInts(reader, 129);
            int[] levels = ReadFaissInts(reader, 10_000_000);
            if (levels.Length != count || !reader.ReadBoolean())
            {
                throw new InvalidDataException("Only compact FAISS graphs are supported.");
            }
            int[] pointers = ReadFaissOffsets(reader);
            int[] offsets = ReadFaissOffsets(reader);
            int entry = reader.ReadInt32();
            int maxLevel = reader.ReadInt32();
            reader.ReadInt32();
            reader.ReadInt32();
            reader.ReadInt32();
            if (reader.ReadUInt32() != FaissNullStorage)
            {
                throw new InvalidDataException("FAISS storage must be pruned; full-vector and quantized storage are not supported.");
            }
            int[] neighbors = ReadFaissInts(reader, 100_000_000);
            if ((count == 0 ? entry != -1 || maxLevel != -1 : entry < 0 || entry >= count) ||
                offsets.Length != count + 1 || capacities.Length < 2 || capacities[0] != 0)
            {
                throw new InvalidDataException("Invalid FAISS graph metadata.");
            }
            ValidateGraph(items.Length, entry, offsets, pointers, neighbors);
            if (count > 0 && (maxLevel != levels[entry] - 1 || maxLevel + 2 > capacities.Length))
            {
                throw new InvalidDataException("FAISS entry level disagrees with graph levels.");
            }
            for (int node = 0; node < count; node++)
            {
                if (levels[node] != offsets[node + 1] - offsets[node] - 1)
                {
                    throw new InvalidDataException("FAISS node levels disagree with CSR offsets.");
                }
                for (int level = 0; level < levels[node]; level++)
                {
                    int degree = pointers[offsets[node] + level + 1] - pointers[offsets[node] + level];
                    if (capacities[level + 1] < capacities[level] || degree > capacities[level + 1] - capacities[level])
                    {
                        throw new InvalidDataException("FAISS graph exceeds declared neighbor capacity.");
                    }
                }
            }
            return new(items, offsets, pointers, neighbors, entry, metric, embedder);
        }
        catch (EndOfStreamException e)
        {
            throw new InvalidDataException("Truncated FAISS compact graph.", e);
        }
    }

    /// <summary>Export a vector-free compact FAISS HNSW graph. Source text, IDs and embedder identity must be saved separately.</summary>
    public void SaveFaissCompact(Stream stream)
    {
        ArgumentNullException.ThrowIfNull(stream);
        int maxLevel = Count == 0 ? -1 : _nodeOffsets[_entry + 1] - _nodeOffsets[_entry] - 2;
        int m = 2;
        var levels = new int[Count];
        for (int n = 0; n < Count; n++)
        {
            levels[n] = _nodeOffsets[n + 1] - _nodeOffsets[n] - 1;
            for (int level = 0; level < levels[n]; level++)
            {
                int degree = _levelPointers[_nodeOffsets[n] + level + 1] - _levelPointers[_nodeOffsets[n] + level];
                m = Math.Max(m, level == 0 ? (degree + 1) / 2 : degree);
            }
        }
        int levelCount = Math.Max(1, maxLevel + 1);
        using var writer = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: true);
        writer.Write(FaissHnswFlat);
        writer.Write(Dimensions);
        writer.Write((long)Count);
        writer.Write(0L);
        writer.Write(0L);
        writer.Write(true);
        writer.Write(Metric == LeannMetric.SquaredL2 ? 1 : 0);
        writer.Write((ulong)levelCount);
        for (int level = 0; level < levelCount; level++)
        {
            writer.Write(Math.Pow(m, -level) * (1 - 1.0 / m));
        }
        WriteFaissInts(writer, Enumerable.Range(0, levelCount + 1).Select(level => level == 0 ? 0 : (level + 1) * m).ToArray());
        WriteFaissInts(writer, levels);
        writer.Write(true);
        WriteFaissOffsets(writer, _levelPointers);
        WriteFaissOffsets(writer, _nodeOffsets);
        writer.Write(_entry);
        writer.Write(maxLevel);
        writer.Write(200);
        writer.Write(64);
        writer.Write(1);
        writer.Write(FaissNullStorage);
        WriteFaissInts(writer, _neighbors);
    }

    private static int ReadFaissLength(BinaryReader reader, int maximum)
    {
        ulong length = reader.ReadUInt64();
        if (length > (ulong)maximum)
        {
            throw new InvalidDataException("FAISS array exceeds supported limits.");
        }
        return (int)length;
    }

    private static int[] ReadFaissInts(BinaryReader reader, int maximum)
    {
        int length = ReadFaissLength(reader, maximum);
        CheckFaissBytes(reader, length, sizeof(int));
        int[] values = new int[length];
        for (int i = 0; i < length; i++)
        {
            values[i] = reader.ReadInt32();
        }
        return values;
    }

    private static int[] ReadFaissOffsets(BinaryReader reader)
    {
        int length = ReadFaissLength(reader, 100_000_000);
        CheckFaissBytes(reader, length, sizeof(ulong));
        int[] values = new int[length];
        for (int i = 0; i < length; i++)
        {
            ulong value = reader.ReadUInt64();
            if (value > int.MaxValue)
            {
                throw new InvalidDataException("FAISS graph exceeds managed 32-bit offsets.");
            }
            values[i] = (int)value;
        }
        return values;
    }

    private static void CheckFaissBytes(BinaryReader reader, int length, int elementSize)
    {
        var stream = reader.BaseStream;
        if (stream.CanSeek && length > (stream.Length - stream.Position) / elementSize)
        {
            throw new InvalidDataException("Truncated FAISS array.");
        }
    }

    private static void WriteFaissInts(BinaryWriter writer, int[] values)
    {
        writer.Write((ulong)values.Length);
        foreach (int value in values)
        {
            writer.Write(value);
        }
    }

    private static void WriteFaissOffsets(BinaryWriter writer, int[] values)
    {
        writer.Write((ulong)values.Length);
        foreach (int value in values)
        {
            writer.Write((ulong)value);
        }
    }
}
