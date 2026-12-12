using System.Text;

namespace LeannNet;

public sealed partial class LeannIndex
{
    /// <summary>Writes source documents, CSR graph, metric and embedding identity; no embeddings. Leaves the stream open.</summary>
    public void Save(Stream stream)
    {
        ArgumentNullException.ThrowIfNull(stream);
        using var writer = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: true);
        writer.Write(0x4E41454C);
        writer.Write(1);
        WriteText(writer, EmbedderIdentity);
        writer.Write(Dimensions);
        writer.Write((int)Metric);
        writer.Write(Count);
        writer.Write(_entry);
        foreach (var document in _documents)
        {
            WriteText(writer, document.Id);
            WriteText(writer, document.Text);
        }
        foreach (var array in new[] { _nodeOffsets, _levelPointers, _neighbors })
        {
            writer.Write(array.Length);
            foreach (int value in array)
            {
                writer.Write(value);
            }
        }
    }

    /// <summary>Loads the managed format, rejecting a different embedder identity or dimension. Leaves the stream open.</summary>
    public static LeannIndex Load(Stream stream, LeannEmbedder embedder)
    {
        ArgumentNullException.ThrowIfNull(stream);
        ArgumentNullException.ThrowIfNull(embedder);
        try
        {
            using var reader = new BinaryReader(stream, Encoding.UTF8, leaveOpen: true);
            if (reader.ReadInt32() != 0x4E41454C || reader.ReadInt32() != 1)
            {
                throw new InvalidDataException("Not a supported Leann.Net index.");
            }
            string identity = ReadText(reader);
            int dimensions = reader.ReadInt32();
            if (identity != embedder.Identity || dimensions != embedder.Dimensions)
            {
                throw new ArgumentException("The embedder identity and dimensions must match the saved index.", nameof(embedder));
            }
            var metric = (LeannMetric)reader.ReadInt32();
            int count = ReadLength(reader, 10_000_000);
            int entry = reader.ReadInt32();
            if (!Enum.IsDefined(metric) || (count == 0 ? entry != -1 : entry < 0 || entry >= count))
            {
                throw new InvalidDataException("Invalid index metadata.");
            }
            var documents = new LeannDocument[count];
            var ids = new HashSet<string>(StringComparer.Ordinal);
            for (int i = 0; i < count; i++)
            {
                string id = ReadText(reader);
                string text = ReadText(reader);
                if (string.IsNullOrWhiteSpace(id) || !ids.Add(id))
                {
                    throw new InvalidDataException("Invalid or duplicate document id.");
                }
                documents[i] = new(id, text);
            }
            int[][] arrays = new int[3][];
            for (int a = 0; a < arrays.Length; a++)
            {
                int length = ReadLength(reader, 100_000_000);
                if (stream.CanSeek && length > (stream.Length - stream.Position) / sizeof(int))
                {
                    throw new InvalidDataException("Truncated graph.");
                }
                arrays[a] = new int[length];
                for (int i = 0; i < length; i++)
                {
                    arrays[a][i] = reader.ReadInt32();
                }
            }
            ValidateGraph(count, entry, arrays[0], arrays[1], arrays[2]);
            return new(documents, arrays[0], arrays[1], arrays[2], entry, metric, embedder);
        }
        catch (EndOfStreamException e)
        {
            throw new InvalidDataException("Truncated Leann.Net index.", e);
        }
        catch (DecoderFallbackException e)
        {
            throw new InvalidDataException("Invalid UTF-8 metadata.", e);
        }
    }

    private static void ValidateGraph(int count, int entry, int[] offsets, int[] pointers, int[] neighbors)
    {
        if (offsets.Length != count + 1 || offsets[0] != 0 || offsets[^1] != pointers.Length ||
            (pointers.Length > 0 && (pointers[0] != 0 || pointers[^1] != neighbors.Length)) ||
            (count == 0 && (pointers.Length != 0 || neighbors.Length != 0)))
        {
            throw new InvalidDataException("Invalid CSR boundaries.");
        }
        for (int i = 1; i < pointers.Length; i++)
        {
            if (pointers[i] < pointers[i - 1] || pointers[i] > neighbors.Length)
            {
                throw new InvalidDataException("Invalid CSR pointers.");
            }
        }
        for (int n = 0; n < count; n++)
        {
            int levels = offsets[n + 1] - offsets[n] - 1;
            if (levels < 1 || levels > 32 || offsets[n + 1] > pointers.Length ||
                (entry >= 0 && levels > offsets[entry + 1] - offsets[entry] - 1))
            {
                throw new InvalidDataException("Invalid node levels.");
            }
            for (int level = 0; level < levels; level++)
            {
                var seen = new HashSet<int>();
                for (int p = pointers[offsets[n] + level]; p < pointers[offsets[n] + level + 1]; p++)
                {
                    int target = neighbors[p];
                    if (target < 0 || target >= count || target == n || !seen.Add(target) ||
                        offsets[target + 1] - offsets[target] - 1 <= level)
                    {
                        throw new InvalidDataException("Invalid graph edge.");
                    }
                }
            }
        }
    }

    private static int ReadLength(BinaryReader reader, int maximum)
    {
        int length = reader.ReadInt32();
        if (length < 0 || length > maximum)
        {
            throw new InvalidDataException("Index length exceeds format limits.");
        }
        return length;
    }

    private static void WriteText(BinaryWriter writer, string value)
    {
        byte[] bytes = Encoding.UTF8.GetBytes(value);
        if (bytes.Length > 16_777_216)
        {
            throw new ArgumentException("Index strings are limited to 16 MiB of UTF-8 data.", nameof(value));
        }
        writer.Write(bytes.Length);
        writer.Write(bytes);
    }

    private static string ReadText(BinaryReader reader)
    {
        int length = ReadLength(reader, 16_777_216);
        byte[] bytes = reader.ReadBytes(length);
        if (bytes.Length != length)
        {
            throw new InvalidDataException("Truncated text.");
        }
        return new UTF8Encoding(false, true).GetString(bytes);
    }
}
