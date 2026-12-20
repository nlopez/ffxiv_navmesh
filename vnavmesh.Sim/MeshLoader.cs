using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;

namespace vnavmesh.Sim;

public readonly record struct ZoneMeshEntry(string FileName, string FullPath, long SizeBytes);

/// <summary>
/// Indexes .navmesh cache files across prioritized directories and loads them through
/// a bounded LRU cache so memory stays controlled across large multi-zone runs.
/// </summary>
public sealed class MeshLoader
{
    private readonly record struct IndexedEntry(string FileName, string FullPath, long SizeBytes, uint Version, int Priority, DateTime LastWriteUtc);
    private sealed record CacheNode(string FullPath, Navmesh.Navmesh Mesh, double LoadMs);

    private readonly Dictionary<string, IndexedEntry> _byFileName = new(StringComparer.OrdinalIgnoreCase);
    private readonly LinkedList<CacheNode> _lru = new();
    private readonly Dictionary<string, LinkedListNode<CacheNode>> _lruMap = new(StringComparer.OrdinalIgnoreCase);
    private readonly int _keepCacheCount;

    public int IndexedCount => _byFileName.Count;
    public int CachedCount => _lru.Count;

    public MeshLoader(IEnumerable<(string Dir, int Priority)> meshDirs, int keepCacheCount = 4)
    {
        _keepCacheCount = Math.Max(0, keepCacheCount);

        foreach (var (dir, priority) in meshDirs)
        {
            if (!Directory.Exists(dir))
                continue;

            try
            {
                foreach (var fullPath in Directory.EnumerateFiles(dir, "*.navmesh", SearchOption.TopDirectoryOnly))
                {
                    var fi = new FileInfo(fullPath);
                    if (!fi.Exists || fi.Length < 8)
                        continue;

                    if (!TryReadValidHeader(fi.FullName, out uint version))
                        continue;

                    var fileName = fi.Name;
                    var candidate = new IndexedEntry(fileName, fi.FullName, fi.Length, version, priority, fi.LastWriteTimeUtc);

                    if (!_byFileName.TryGetValue(fileName, out var existing))
                    {
                        _byFileName[fileName] = candidate;
                    }
                    else if (candidate.Version > existing.Version
                             || (candidate.Version == existing.Version && candidate.Priority < existing.Priority)
                             || (candidate.Version == existing.Version && candidate.Priority == existing.Priority && candidate.LastWriteUtc > existing.LastWriteUtc))
                    {
                        _byFileName[fileName] = candidate;
                    }
                }
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine($"[warn] Failed indexing mesh dir '{dir}': {ex.Message}");
            }
        }
    }

    private static bool TryReadValidHeader(string fullPath, out uint version)
    {
        version = 0;
        try
        {
            using var fs = new FileStream(fullPath, FileMode.Open, FileAccess.Read, FileShare.Read);
            Span<byte> header = stackalloc byte[8];
            int totalRead = 0;
            while (totalRead < header.Length)
            {
                int n = fs.Read(header[totalRead..]);
                if (n <= 0)
                    return false;
                totalRead += n;
            }

            uint magic = BinaryPrimitives.ReadUInt32LittleEndian(header[..4]);
            version = BinaryPrimitives.ReadUInt32LittleEndian(header[4..8]);
            return magic == Navmesh.Navmesh.Magic
                && (version == Navmesh.Navmesh.Version
                    || version == Navmesh.Navmesh.LegacyVersion30
                    || version == Navmesh.Navmesh.LegacyVersion29
                    || version == Navmesh.Navmesh.LegacyVersion);
        }
        catch
        {
            return false;
        }
    }

    public string? ResolvePath(string cacheFileNameOrPath)
    {
        if (string.IsNullOrWhiteSpace(cacheFileNameOrPath))
            return null;

        var fileName = Path.GetFileName(cacheFileNameOrPath);
        if (!string.IsNullOrEmpty(fileName) && _byFileName.TryGetValue(fileName, out var entry))
            return entry.FullPath;

        if (File.Exists(cacheFileNameOrPath))
            return Path.GetFullPath(cacheFileNameOrPath);

        return null;
    }

    public List<ZoneMeshEntry> ListAllZoneMeshes(string? zoneFilter = null, int? maxZones = null)
    {
        IEnumerable<IndexedEntry> q = _byFileName.Values
            .Where(e => !(e.FileName.Equals("__0____.navmesh", StringComparison.OrdinalIgnoreCase) && e.SizeBytes < 2048));

        if (!string.IsNullOrWhiteSpace(zoneFilter))
            q = q.Where(e => e.FileName.Contains(zoneFilter, StringComparison.OrdinalIgnoreCase));

        q = q.OrderBy(e => e.FileName, StringComparer.OrdinalIgnoreCase);

        if (maxZones.HasValue && maxZones.Value > 0)
            q = q.Take(maxZones.Value);

        return q.Select(e => new ZoneMeshEntry(e.FileName, e.FullPath, e.SizeBytes)).ToList();
    }

    public (Navmesh.Navmesh Mesh, double LoadMs) Load(string fullPath)
    {
        var normalized = Path.GetFullPath(fullPath);

        if (_lruMap.TryGetValue(normalized, out var node))
        {
            _lru.Remove(node);
            _lru.AddFirst(node);
            return (node.Value.Mesh, 0.0);
        }

        var sw = Stopwatch.StartNew();
        using var fs = new FileStream(normalized, FileMode.Open, FileAccess.Read, FileShare.Read, bufferSize: 1 << 20);
        using var reader = new BinaryReader(fs);
        var mesh = Navmesh.Navmesh.Deserialize(reader, expectedCustomizationVersion: null);
        sw.Stop();
        double loadMs = sw.Elapsed.TotalMilliseconds;

        if (_keepCacheCount > 0)
        {
            while (_lru.Count >= _keepCacheCount && _lru.Last != null)
            {
                var victim = _lru.Last;
                _lru.RemoveLast();
                _lruMap.Remove(victim.Value.FullPath);
            }

            var newNode = new LinkedListNode<CacheNode>(new CacheNode(normalized, mesh, loadMs));
            _lru.AddFirst(newNode);
            _lruMap[normalized] = newNode;
        }

        return (mesh, loadMs);
    }

    public void ClearCache()
    {
        _lru.Clear();
        _lruMap.Clear();
    }
}
