using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Numerics;

namespace Navmesh.Organic;

public sealed class PheromoneGrid
{
    public const float CellSizeXZ = 4.0f;
    public const float CellSizeY = 6.0f;
    private const int MaxEntries = 4096;
    private const float MaxHeat = 4.0f;
    private const float MinSurvivingHeat = 0.01f;

    private struct CellEntry
    {
        public float Heat;
        public long TimestampTicks;
    }

    private readonly object _lock = new();
    private readonly Dictionary<long, CellEntry> _cells = new();
    private readonly long[] _ringKeys = new long[MaxEntries];
    private int _ringHead;
    private int _ringCount;

    public void Clear()
    {
        lock (_lock)
        {
            _cells.Clear();
            _ringHead = 0;
            _ringCount = 0;
        }
    }

    public void Deposit(Vector3 pos, float amount, float decaySeconds)
    {
        DepositAtTimestamp(pos, amount, decaySeconds, Stopwatch.GetTimestamp());
    }

    public void DepositPath(IReadOnlyList<Vector3> points, float spacing = 3.5f, float amount = 0.7f, float decaySeconds = 120f)
    {
        if (points.Count == 0 || amount <= 0f)
            return;

        long now = Stopwatch.GetTimestamp();
        if (points.Count == 1)
        {
            DepositAtTimestamp(points[0], amount, decaySeconds, now);
            return;
        }

        float invSpacing = 1f / MathF.Max(0.5f, spacing);
        DepositAtTimestamp(points[0], amount, decaySeconds, now);
        for (int i = 1; i < points.Count; ++i)
        {
            var a = points[i - 1];
            var b = points[i];
            var delta = b - a;
            float dist = delta.Length();
            if (dist < 0.25f)
                continue;

            int steps = Math.Max(1, (int)MathF.Ceiling(dist * invSpacing));
            for (int s = 1; s <= steps; ++s)
            {
                float t = (float)s / steps;
                DepositAtTimestamp(a + delta * t, amount, decaySeconds, now);
            }
        }
    }

    internal void DepositAtTimestamp(Vector3 pos, float amount, float decaySeconds, long timestampTicks)
    {
        if (amount <= 0f)
            return;

        var (cx, cy, cz) = Quantize(pos);
        float invDecay = 1f / MathF.Max(1f, decaySeconds);
        float splash = amount * 0.35f;

        lock (_lock)
        {
            AddHeatLocked(PackKey(cx, cy, cz), amount, invDecay, timestampTicks);
            AddHeatLocked(PackKey(cx - 1, cy, cz), splash, invDecay, timestampTicks);
            AddHeatLocked(PackKey(cx + 1, cy, cz), splash, invDecay, timestampTicks);
            AddHeatLocked(PackKey(cx, cy, cz - 1), splash, invDecay, timestampTicks);
            AddHeatLocked(PackKey(cx, cy, cz + 1), splash, invDecay, timestampTicks);
        }
    }

    public PheromoneSnapshot CreateSnapshot(float decaySeconds)
        => CreateSnapshotAtTimestamp(decaySeconds, Stopwatch.GetTimestamp());

    internal PheromoneSnapshot CreateSnapshotAtTimestamp(float decaySeconds, long nowTicks)
    {
        float invDecay = 1f / MathF.Max(1f, decaySeconds);
        Dictionary<long, float>? copy = null;
        List<long>? expired = null;

        lock (_lock)
        {
            if (_cells.Count == 0)
                return PheromoneSnapshot.Empty;

            foreach (var (key, entry) in _cells)
            {
                float elapsedSec = (float)(nowTicks - entry.TimestampTicks) / Stopwatch.Frequency;
                float heat = elapsedSec > 0f ? entry.Heat * MathF.Exp(-elapsedSec * invDecay) : entry.Heat;
                if (heat < MinSurvivingHeat)
                {
                    expired ??= [];
                    expired.Add(key);
                    continue;
                }

                copy ??= new Dictionary<long, float>(_cells.Count);
                copy[key] = 1f - MathF.Exp(-heat * 0.65f);
            }

            if (expired != null)
            {
                foreach (var k in expired)
                    _cells.Remove(k);
            }
        }

        return copy == null || copy.Count == 0 ? PheromoneSnapshot.Empty : new PheromoneSnapshot(copy);
    }

    private void AddHeatLocked(long key, float amount, float invDecay, long nowTicks)
    {
        if (_cells.TryGetValue(key, out var existing))
        {
            float elapsedSec = (float)(nowTicks - existing.TimestampTicks) / Stopwatch.Frequency;
            float decayed = elapsedSec > 0f ? existing.Heat * MathF.Exp(-elapsedSec * invDecay) : existing.Heat;
            _cells[key] = new CellEntry
            {
                Heat = MathF.Min(MaxHeat, decayed + amount),
                TimestampTicks = nowTicks
            };
            return;
        }

        if (_ringCount >= MaxEntries)
        {
            long evictKey = _ringKeys[_ringHead];
            _cells.Remove(evictKey);
        }
        else
        {
            _ringCount++;
        }

        _ringKeys[_ringHead] = key;
        _ringHead = (_ringHead + 1) % MaxEntries;
        _cells[key] = new CellEntry
        {
            Heat = MathF.Min(MaxHeat, amount),
            TimestampTicks = nowTicks
        };
    }

    internal static (int cx, int cy, int cz) Quantize(Vector3 pos)
        => ((int)MathF.Floor(pos.X / CellSizeXZ), (int)MathF.Floor(pos.Y / CellSizeY), (int)MathF.Floor(pos.Z / CellSizeXZ));

    internal static long PackKey(int cx, int cy, int cz)
    {
        const long bias = 1L << 20;
        long ux = (cx + bias) & 0x1FFFFFL;
        long uy = (cy + bias) & 0x1FFFFFL;
        long uz = (cz + bias) & 0x1FFFFFL;
        return (ux << 42) | (uy << 21) | uz;
    }

    internal static long PackKey(Vector3 pos)
    {
        var (cx, cy, cz) = Quantize(pos);
        return PackKey(cx, cy, cz);
    }
}

public readonly struct PheromoneSnapshot
{
    public static readonly PheromoneSnapshot Empty = new(null);

    private readonly Dictionary<long, float>? _heat;

    public bool IsEmpty => _heat == null || _heat.Count == 0;

    internal PheromoneSnapshot(Dictionary<long, float>? heat)
    {
        _heat = heat;
    }

    public float Sample(Vector3 pos)
    {
        if (_heat == null || _heat.Count == 0)
            return 0f;
        return _heat.TryGetValue(PheromoneGrid.PackKey(pos), out var h) ? h : 0f;
    }
}
