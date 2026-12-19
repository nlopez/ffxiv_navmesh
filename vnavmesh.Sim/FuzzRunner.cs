using DotRecast.Detour;
using Navmesh;
using Navmesh.NavVolume;
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Numerics;
using System.Threading;

namespace vnavmesh.Sim;

public sealed class FuzzCaseRecord
{
    public string Zone { get; set; } = "";
    public string Category { get; set; } = "";
    public bool TightStart { get; set; }
    public float[] From { get; set; } = [];
    public float[] To { get; set; } = [];
    public bool Reached { get; set; }
    public double ElapsedMs { get; set; }
    public int WaypointCount { get; set; }
    public string Stage { get; set; } = "";
    public bool Passed { get; set; }
    public List<string> Failures { get; set; } = [];
    public List<string> Warnings { get; set; } = [];
    public string SimOutcome { get; set; } = "";
    public bool SimPassed { get; set; } = true;
    public float MinFlightEsdf { get; set; } = -1f;
    public float EndDeltaY { get; set; }
    public float Severity { get; set; }
}

public sealed class FuzzCategoryStats
{
    public string Category { get; set; } = "";
    public int Total { get; set; }
    public int Passed { get; set; }
    public int Failed { get; set; }
    public int SimFailed { get; set; }
    public double AvgMs { get; set; }
}

public sealed class FuzzSummary
{
    public int ZonesScanned { get; set; }
    public int ZonesSkippedNoVolume { get; set; }
    public int TotalQueries { get; set; }
    public int PassedQueries { get; set; }
    public int FailedQueries { get; set; }
    public int SimTotal { get; set; }
    public int SimPassed { get; set; }
    public int SimFailed { get; set; }
    public double LatencyP50Ms { get; set; }
    public double LatencyP95Ms { get; set; }
    public double LatencyP99Ms { get; set; }
    public double LatencyMaxMs { get; set; }
    public List<FuzzCategoryStats> CategoryBreakdown { get; set; } = [];
    public Dictionary<string, int> FailureCounts { get; set; } = new(StringComparer.OrdinalIgnoreCase);
    public Dictionary<string, int> StageCounts { get; set; } = new(StringComparer.OrdinalIgnoreCase);
    public Dictionary<string, int> SimOutcomeCounts { get; set; } = new(StringComparer.OrdinalIgnoreCase);
    public List<FuzzCaseRecord> WorstFailures { get; set; } = [];
}

public static class FuzzRunner
{
    private static readonly string[] Categories =
    [
        "OpenAir",
        "Covered",
        "TightEsdf",
        "CliffEdge",
        "SmallIsland",
        "SolidAdjacent",
    ];

    private sealed class PointPools
    {
        public List<Vector3> OpenAir { get; } = [];
        public List<Vector3> Covered { get; } = [];
        public List<Vector3> TightEsdf { get; } = [];
        public List<Vector3> CliffEdge { get; } = [];
        public List<Vector3> SmallIsland { get; } = [];
        public List<Vector3> SolidAdjacent { get; } = [];

        public List<Vector3> Get(string category) => category switch
        {
            "OpenAir" => OpenAir,
            "Covered" => Covered,
            "TightEsdf" => TightEsdf,
            "CliffEdge" => CliffEdge,
            "SmallIsland" => SmallIsland,
            "SolidAdjacent" => SolidAdjacent,
            _ => OpenAir,
        };
    }

    private readonly record struct WalkablePoly(DtMeshTile Tile, DtPoly Poly, long PolyRef);

    internal static int StableHash32(string s)
    {
        unchecked
        {
            uint hash = 2166136261u;
            for (int i = 0; i < s.Length; ++i)
            {
                hash ^= char.ToLowerInvariant(s[i]);
                hash *= 16777619u;
            }
            return (int)hash;
        }
    }

    public static FuzzSummary Run(SimOptions opts, MeshLoader loader)
    {
        var summary = new FuzzSummary();
        var entries = loader.ListAllZoneMeshes(opts.ZoneFilter, maxZones: null);
        int targetZones = opts.MaxZones.HasValue && opts.MaxZones.Value > 0 ? opts.MaxZones.Value : int.MaxValue;
        string targetStr = targetZones == int.MaxValue ? entries.Count.ToString() : targetZones.ToString();
        var cfg = NavRuntime.GetOrganicConfig();
        var origCfgProvider = NavRuntime.GetOrganicConfig;
        NavRuntime.GetOrganicConfig = () => cfg;

        Console.WriteLine($"[fuzz] Fuzzing up to {(targetZones == int.MaxValue ? entries.Count : targetZones)} flyable zone(s) (candidates={entries.Count}), {opts.PairsPerZone} pairs/zone (seed={opts.Seed})...");

        var allLatencies = new List<double>();
        var catAccum = new Dictionary<string, (int Total, int Passed, int Failed, int SimFailed, double SumMs)>(StringComparer.OrdinalIgnoreCase);
        foreach (var c in Categories)
            catAccum[c] = (0, 0, 0, 0, 0.0);

        var allFailures = new List<FuzzCaseRecord>();

        try
        {
            foreach (var entry in entries)
            {
                Navmesh.Navmesh mesh;
                double loadMs;
                try
                {
                    (mesh, loadMs) = loader.Load(entry.FullPath);
                }
                catch (Exception ex)
                {
                    Console.Error.WriteLine($"[warn] Failed loading '{entry.FileName}': {ex.Message}");
                    continue;
                }

                if (mesh.Volume == null)
                {
                    summary.ZonesSkippedNoVolume++;
                    if (opts.Verbose)
                        Console.WriteLine($"[fuzz] Skip {entry.FileName} (no volume)");
                    continue;
                }

                int zoneSeed = opts.Seed ^ StableHash32(entry.FileName);
                var rng = new Random(zoneSeed);
                var query = new NavmeshQuery(mesh);

                var pools = BuildPointPools(mesh, query, rng);
                if (pools.OpenAir.Count == 0 && pools.Covered.Count == 0 && pools.TightEsdf.Count == 0)
                {
                    if (opts.Verbose)
                        Console.WriteLine($"[fuzz] Skip {entry.FileName} (no walkable points)");
                    continue;
                }

                var pairs = GeneratePairs(pools, opts.PairsPerZone, rng);
                if (pairs.Count == 0)
                {
                    if (opts.Verbose)
                        Console.WriteLine($"[fuzz] Skip {entry.FileName} (no valid pairs)");
                    continue;
                }

                summary.ZonesScanned++;
                int zonePass = 0;
                int zoneTotal = 0;
                double zoneSumMs = 0.0;

                if (opts.Verbose)
                {
                    Console.WriteLine($"[fuzz] {entry.FileName} ({loadMs:F0}ms): pools OA={pools.OpenAir.Count} COV={pools.Covered.Count} TE={pools.TightEsdf.Count} CE={pools.CliffEdge.Count} SI={pools.SmallIsland.Count} SA={pools.SolidAdjacent.Count} -> {pairs.Count} pairs");
                }

                foreach (var (category, tightStart, from, to) in pairs)
                {
                    var sw = Stopwatch.StartNew();
                    var res = query.PathfindVolumeWithMeta(
                        from, to,
                        useRaycast: true,
                        useStringPulling: true,
                        CancellationToken.None,
                        avoidCenter: null,
                        avoidRadius: 0f,
                        range: 0f);
                    sw.Stop();

                    double elapsedMs = sw.Elapsed.TotalMilliseconds;
                    string stage = string.IsNullOrEmpty(query.LastVolumeStage) ? "unknown" : query.LastVolumeStage;
                    bool reached = query.LastVolumeReachedGoal && res.Waypoints.Count > 0;
                    IReadOnlyList<Vector3>? rawPts = query.LastVolumeRawPoints.Count > 0 ? query.LastVolumeRawPoints : null;

                    var inv = PathInvariants.Evaluate(
                        mesh, query, from, to, flying: true, range: 0f,
                        res.Waypoints, rawPts, reached, elapsedMs, stage);

                    KinematicSimResult? sim = null;
                    if (res.Waypoints.Count > 0)
                    {
                        sim = KinematicSimRunner.Simulate(mesh, query, from, to, res.Waypoints, cfg);
                        summary.SimTotal++;
                        if (sim.Passed) summary.SimPassed++;
                        else summary.SimFailed++;
                        summary.SimOutcomeCounts[sim.Outcome] = summary.SimOutcomeCounts.TryGetValue(sim.Outcome, out var soc) ? soc + 1 : 1;
                    }

                    bool combinedPass = inv.Passed && (sim == null || sim.Passed);
                    var allTags = new List<string>(inv.Failures);
                    if (sim != null)
                    {
                        foreach (var sf in sim.Flags)
                        {
                            allTags.Add(sf);
                            summary.FailureCounts[sf] = summary.FailureCounts.TryGetValue(sf, out var sfc) ? sfc + 1 : 1;
                        }
                    }

                    foreach (var f in inv.Failures)
                        summary.FailureCounts[f] = summary.FailureCounts.TryGetValue(f, out var fc) ? fc + 1 : 1;
                    summary.StageCounts[stage] = summary.StageCounts.TryGetValue(stage, out var sc) ? sc + 1 : 1;

                    allLatencies.Add(elapsedMs);
                    summary.TotalQueries++;
                    zoneTotal++;
                    zoneSumMs += elapsedMs;
                    if (combinedPass)
                    {
                        summary.PassedQueries++;
                        zonePass++;
                    }
                    else summary.FailedQueries++;

                    var ca = catAccum[category];
                    catAccum[category] = (
                        ca.Total + 1,
                        ca.Passed + (combinedPass ? 1 : 0),
                        ca.Failed + (combinedPass ? 0 : 1),
                        ca.SimFailed + (sim != null && !sim.Passed ? 1 : 0),
                        ca.SumMs + elapsedMs);

                    if (!combinedPass)
                    {
                        float severity =
                            allTags.Count * 10f +
                            (allTags.Contains("NOT_REACHED") ? 50f : 0f) +
                            (allTags.Contains("SIM_SNAG_STALL") ? 45f : 0f) +
                            (allTags.Contains("SIM_HOVER_ON_STOP") ? 35f : 0f) +
                            (allTags.Contains("FLIGHT_HIT_SOLID") ? 35f : 0f) +
                            (allTags.Contains("FLIGHT_LOS_BROKEN") ? 30f : 0f) +
                            (allTags.Contains("FLIGHT_LOW_ESDF") ? 20f : 0f) +
                            (allTags.Contains("SMOOTHER_BROKE_CLEARANCE") ? 28f : 0f) +
                            (allTags.Contains("SIM_WRONG_ELEV_LAND") ? 25f : 0f) +
                            (float)Math.Min(40.0, elapsedMs / 50.0);

                        allFailures.Add(new FuzzCaseRecord
                        {
                            Zone = entry.FileName,
                            Category = category,
                            TightStart = tightStart,
                            From = [MathF.Round(from.X, 2), MathF.Round(from.Y, 2), MathF.Round(from.Z, 2)],
                            To = [MathF.Round(to.X, 2), MathF.Round(to.Y, 2), MathF.Round(to.Z, 2)],
                            Reached = reached,
                            ElapsedMs = Math.Round(elapsedMs, 2),
                            WaypointCount = res.Waypoints.Count,
                            Stage = stage,
                            Passed = false,
                            Failures = allTags,
                            Warnings = inv.Warnings,
                            SimOutcome = sim?.Outcome ?? (reached ? "n/a" : "NOT_REACHED"),
                            SimPassed = sim?.Passed ?? false,
                            MinFlightEsdf = float.IsNaN(inv.MinFlightEsdf) ? -1f : MathF.Round(inv.MinFlightEsdf, 3),
                            EndDeltaY = MathF.Round(inv.EndDeltaY, 3),
                            Severity = MathF.Round(severity, 2),
                        });
                    }
                }

                double zoneAvgMs = zoneTotal > 0 ? zoneSumMs / zoneTotal : 0.0;
                Console.WriteLine($"[fuzz] {summary.ZonesScanned}/{targetStr} {entry.FileName} pass={zonePass}/{zoneTotal} avgMs={zoneAvgMs:F1}");

                if (summary.ZonesScanned >= targetZones)
                    break;
            }
        }
        finally
        {
            NavRuntime.GetOrganicConfig = origCfgProvider;
        }

        if (allLatencies.Count > 0)
        {
            allLatencies.Sort();
            summary.LatencyP50Ms = Math.Round(Percentile(allLatencies, 0.50), 2);
            summary.LatencyP95Ms = Math.Round(Percentile(allLatencies, 0.95), 2);
            summary.LatencyP99Ms = Math.Round(Percentile(allLatencies, 0.99), 2);
            summary.LatencyMaxMs = Math.Round(allLatencies[^1], 2);
        }

        foreach (var c in Categories)
        {
            var ca = catAccum[c];
            summary.CategoryBreakdown.Add(new FuzzCategoryStats
            {
                Category = c,
                Total = ca.Total,
                Passed = ca.Passed,
                Failed = ca.Failed,
                SimFailed = ca.SimFailed,
                AvgMs = ca.Total > 0 ? Math.Round(ca.SumMs / ca.Total, 2) : 0.0,
            });
        }

        summary.WorstFailures = allFailures
            .OrderByDescending(f => f.Severity)
            .ThenByDescending(f => f.ElapsedMs)
            .Take(20)
            .ToList();

        PrintSummary(summary);
        return summary;
    }

    private static PointPools BuildPointPools(Navmesh.Navmesh mesh, NavmeshQuery query, Random rng)
    {
        var pools = new PointPools();
        var navMesh = mesh.Mesh;
        var volume = mesh.Volume!;
        var esdf = mesh.Esdf;

        var walkable = new List<WalkablePoly>(4096);
        int maxTiles = navMesh.GetMaxTiles();
        for (int ti = 0; ti < maxTiles; ++ti)
        {
            var tile = navMesh.GetTile(ti);
            if (tile?.data?.header == null || tile.data.polys == null)
                continue;

            long baseRef = navMesh.GetPolyRefBase(tile);
            int polyCount = tile.data.header.polyCount;
            for (int pi = 0; pi < polyCount; ++pi)
            {
                var poly = tile.data.polys[pi];
                if (poly == null || poly.vertCount < 3)
                    continue;
                if (poly.GetPolyType() == DtPolyTypes.DT_POLYTYPE_OFFMESH_CONNECTION)
                    continue;
                if ((poly.flags & Navmesh.Navmesh.FLAG_UNREACHABLE) != 0)
                    continue;

                walkable.Add(new WalkablePoly(tile, poly, baseRef | (uint)pi));
            }
        }

        if (walkable.Count == 0)
            return pools;

        // Shuffle deterministically
        int maxInspect = Math.Min(walkable.Count, 2500);
        const int targetPerPool = 40;
        var islandCache = new Dictionary<long, bool>();

        for (int i = 0; i < maxInspect; ++i)
        {
            bool allFull =
                pools.OpenAir.Count >= targetPerPool &&
                pools.Covered.Count >= targetPerPool &&
                pools.TightEsdf.Count >= targetPerPool &&
                pools.CliffEdge.Count >= targetPerPool &&
                pools.SmallIsland.Count >= targetPerPool;
            if (allFull)
                break;

            int j = rng.Next(i, walkable.Count);
            (walkable[i], walkable[j]) = (walkable[j], walkable[i]);
            var wp = walkable[i];
            var p = ZoneAuditRunner.SamplePolyInteriorPoint(wp.Tile, wp.Poly, rng);

            // Check SmallIsland (BFS <= 15 connected polys)
            bool isSmallIsland;
            if (!islandCache.TryGetValue(wp.PolyRef, out isSmallIsland))
            {
                isSmallIsland = CheckSmallIslandAndCache(navMesh, wp.PolyRef, maxPolys: 15, islandCache);
            }
            if (isSmallIsland && pools.SmallIsland.Count < targetPerPool)
                pools.SmallIsland.Add(p);

            // Check Covered (solid voxel between 1.5m and 12m)
            bool covered = ZoneAuditRunner.IsCoveredOverhead(volume, p);
            if (covered && pools.Covered.Count < targetPerPool)
                pools.Covered.Add(p);

            // Check ESDF at p + (0, 1.5, 0)
            float esdfDist = float.NaN;
            bool hasEsdf = esdf != null && esdf.Has3D && esdf.Sample3DDistance(p + new Vector3(0f, 1.5f, 0f), out esdfDist);

            if (hasEsdf && esdfDist >= 0.15f && esdfDist <= 1.35f && pools.TightEsdf.Count < targetPerPool)
                pools.TightEsdf.Add(p);

            // Check OpenAir (clear overhead >= 14m, Esdf3D >= 1.5m or no esdf, not isolated island)
            if (!covered && !isSmallIsland && pools.OpenAir.Count < targetPerPool)
            {
                bool clear14 = true;
                for (float dy = 1.5f; dy <= 14.0f; dy += 1.5f)
                {
                    var (vox, empty) = volume.FindLeafVoxel(new Vector3(p.X, p.Y + dy, p.Z));
                    if (vox != VoxelMap.InvalidVoxel && !empty)
                    {
                        clear14 = false;
                        break;
                    }
                }
                if (clear14 && (!hasEsdf || esdfDist >= 1.5f))
                    pools.OpenAir.Add(p);
            }

            // Check CliffEdge (unlinked exterior edge poly.neis[e] == 0)
            if (pools.CliffEdge.Count < targetPerPool)
            {
                if (TrySampleCliffEdgePoint(wp.Tile, wp.Poly, query, out var cliffPt))
                    pools.CliffEdge.Add(cliffPt);
            }
        }

        // Build SolidAdjacent pool by nudging OpenAir/TightEsdf points toward nearby solid geometry
        var seeds = new List<Vector3>(pools.TightEsdf.Count + pools.OpenAir.Count);
        seeds.AddRange(pools.TightEsdf);
        seeds.AddRange(pools.OpenAir);
        for (int i = 0; i < seeds.Count && pools.SolidAdjacent.Count < targetPerPool; ++i)
        {
            var s = seeds[i];
            if (TryMakeSolidAdjacent(volume, esdf, s, out var adj))
                pools.SolidAdjacent.Add(adj);
        }

        return pools;
    }

    private static bool CheckSmallIslandAndCache(DtNavMesh navMesh, long startRef, int maxPolys, Dictionary<long, bool> cache)
    {
        var visited = new HashSet<long> { startRef };
        var queue = new Queue<long>();
        queue.Enqueue(startRef);

        while (queue.Count > 0 && visited.Count <= maxPolys)
        {
            long curRef = queue.Dequeue();
            navMesh.GetTileAndPolyByRefUnsafe(curRef, out var tile, out var poly);
            if (tile?.polyLinks == null || poly == null)
                continue;

            int linkIdx = tile.polyLinks[poly.index];
            while (linkIdx != DtNavMesh.DT_NULL_LINK)
            {
                var link = tile.links[linkIdx];
                long neiRef = link.refs;
                if (neiRef != 0 && visited.Add(neiRef))
                {
                    if (visited.Count > maxPolys)
                        break;
                    queue.Enqueue(neiRef);
                }
                linkIdx = link.next;
            }
        }

        bool isSmall = visited.Count <= maxPolys;
        foreach (var r in visited)
            cache[r] = isSmall;
        return isSmall;
    }

    private static bool TrySampleCliffEdgePoint(DtMeshTile tile, DtPoly poly, NavmeshQuery query, out Vector3 cliffPt)
    {
        cliffPt = default;
        var verts = tile.data.verts;
        int n = poly.vertCount;

        // Compute centroid to determine inward direction
        Vector3 centroid = Vector3.Zero;
        for (int i = 0; i < n; ++i)
        {
            int vi = poly.verts[i] * 3;
            centroid += new Vector3(verts[vi], verts[vi + 1], verts[vi + 2]);
        }
        centroid /= n;

        for (int e = 0; e < n; ++e)
        {
            if (poly.neis[e] != 0)
                continue;

            int v0i = poly.verts[e] * 3;
            int v1i = poly.verts[(e + 1) % n] * 3;
            var a = new Vector3(verts[v0i], verts[v0i + 1], verts[v0i + 2]);
            var b = new Vector3(verts[v1i], verts[v1i + 1], verts[v1i + 2]);
            var mid = (a + b) * 0.5f;

            var toCenterXZ = new Vector2(centroid.X - mid.X, centroid.Z - mid.Z);
            float len = toCenterXZ.Length();
            if (len < 0.25f)
                continue;
            var inwardXZ = toCenterXZ / len;

            var inside = new Vector3(mid.X + inwardXZ.X * 0.4f, mid.Y, mid.Z + inwardXZ.Y * 0.4f);
            var outside = new Vector3(mid.X - inwardXZ.X * 2.5f, mid.Y, mid.Z - inwardXZ.Y * 2.5f);

            var outFloor = query.FindPointOnFloor(new Vector3(outside.X, outside.Y + 1.0f, outside.Z), halfExtentXZ: 1.0f, allowUnreachable: true);
            if (!outFloor.HasValue || mid.Y - outFloor.Value.Y > 4.0f)
            {
                cliffPt = inside;
                return true;
            }
        }

        return false;
    }

    private static bool TryMakeSolidAdjacent(VoxelMap volume, Navmesh.Gpu.EsdfField? esdf, Vector3 p, out Vector3 adj)
    {
        adj = default;

        // First try ESDF negative gradient nudge by 0.5m
        var samplePt = p + new Vector3(0f, 1.0f, 0f);
        if (esdf != null && esdf.Has3D && esdf.Sample3D(samplePt, out float d, out var grad) && d <= 2.0f)
        {
            var gradXZ = new Vector2(grad.X, grad.Z);
            float glen = gradXZ.Length();
            if (glen > 1e-3f)
            {
                var dir = -gradXZ / glen;
                adj = new Vector3(p.X + dir.X * 0.5f, p.Y, p.Z + dir.Y * 0.5f);
                return true;
            }
        }

        // Fallback: probe 8 XZ directions within 1.5m for a solid voxel
        for (int k = 0; k < 8; ++k)
        {
            float ang = k * (MathF.PI * 0.25f);
            float dx = MathF.Cos(ang);
            float dz = MathF.Sin(ang);
            for (float r = 0.5f; r <= 1.5f; r += 0.5f)
            {
                var probe = new Vector3(p.X + dx * r, p.Y + 0.8f, p.Z + dz * r);
                var (vox, empty) = volume.FindLeafVoxel(probe);
                if (vox != VoxelMap.InvalidVoxel && !empty)
                {
                    adj = new Vector3(p.X + dx * MathF.Min(r, 0.5f), p.Y, p.Z + dz * MathF.Min(r, 0.5f));
                    return true;
                }
            }
        }

        return false;
    }

    private static List<(string Category, bool TightStart, Vector3 From, Vector3 To)> GeneratePairs(
        PointPools pools, int pairsPerZone, Random rng)
    {
        var pairs = new List<(string, bool, Vector3, Vector3)>(pairsPerZone);
        if (pairsPerZone <= 0)
            return pairs;

        var fallbackPool = pools.OpenAir.Count > 0 ? pools.OpenAir
            : pools.Covered.Count > 0 ? pools.Covered
            : pools.TightEsdf;

        var startTightPool = new List<Vector3>(pools.TightEsdf.Count + pools.Covered.Count);
        startTightPool.AddRange(pools.TightEsdf);
        startTightPool.AddRange(pools.Covered);

        int basePerCat = pairsPerZone / Categories.Length;
        int rem = pairsPerZone % Categories.Length;

        for (int ci = 0; ci < Categories.Length; ++ci)
        {
            string cat = Categories[ci];
            int count = basePerCat + (ci < rem ? 1 : 0);
            var targetPool = pools.Get(cat);
            if (targetPool.Count == 0)
                continue;

            for (int k = 0; k < count; ++k)
            {
                bool useTightStart = startTightPool.Count > 0 && rng.NextDouble() < 0.10;
                var startPool = useTightStart ? startTightPool : fallbackPool;
                if (startPool.Count == 0)
                    startPool = targetPool;

                var to = targetPool[rng.Next(targetPool.Count)];
                Vector3 from = startPool[rng.Next(startPool.Count)];

                // Prefer pairs separated by >= 25m
                float bestDist = Vector3.Distance(from, to);
                for (int attempt = 0; attempt < 12 && bestDist < 25f; ++attempt)
                {
                    var cand = startPool[rng.Next(startPool.Count)];
                    float d = Vector3.Distance(cand, to);
                    if (d > bestDist)
                    {
                        from = cand;
                        bestDist = d;
                    }
                }

                if (bestDist < 1.0f)
                    continue;

                pairs.Add((cat, useTightStart, from, to));
            }
        }

        return pairs;
    }

    private static double Percentile(List<double> sorted, double p)
    {
        if (sorted.Count == 0) return 0.0;
        if (sorted.Count == 1) return sorted[0];
        double idx = p * (sorted.Count - 1);
        int lo = (int)Math.Floor(idx);
        int hi = Math.Min(sorted.Count - 1, lo + 1);
        return sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
    }

    private static void PrintSummary(FuzzSummary summary)
    {
        Console.WriteLine();
        Console.WriteLine("=== ADVERSARIAL FUZZ SUMMARY ===");
        double passPct = summary.TotalQueries > 0 ? 100.0 * summary.PassedQueries / summary.TotalQueries : 0.0;
        Console.WriteLine($"Zones fuzzed: {summary.ZonesScanned} (skipped no volume: {summary.ZonesSkippedNoVolume})");
        Console.WriteLine($"Queries:      {summary.PassedQueries}/{summary.TotalQueries} PASS ({passPct:F1}%), {summary.FailedQueries} FAIL");
        Console.WriteLine($"KinematicSim: {summary.SimPassed}/{summary.SimTotal} PASS, {summary.SimFailed} FAIL");
        Console.WriteLine($"Latency (ms): p50={summary.LatencyP50Ms:F2}  p95={summary.LatencyP95Ms:F2}  p99={summary.LatencyP99Ms:F2}  max={summary.LatencyMaxMs:F2}");

        Console.WriteLine();
        Console.WriteLine("=== BY ADVERSARIAL CATEGORY ===");
        Console.WriteLine($"{"Category",-16} {"Total",6} {"Pass",6} {"Fail",6} {"Pass%",7} {"SimFail",8} {"AvgMs",8}");
        Console.WriteLine(new string('-', 66));
        foreach (var c in summary.CategoryBreakdown)
        {
            double pct = c.Total > 0 ? 100.0 * c.Passed / c.Total : 0.0;
            Console.WriteLine($"{c.Category,-16} {c.Total,6} {c.Passed,6} {c.Failed,6} {pct,6:F1}% {c.SimFailed,8} {c.AvgMs,8:F1}");
        }

        if (summary.StageCounts.Count > 0)
        {
            Console.WriteLine();
            Console.WriteLine("Winning stages:");
            foreach (var kv in summary.StageCounts.OrderByDescending(x => x.Value))
                Console.WriteLine($"  {kv.Key,-24} {kv.Value}");
        }

        if (summary.FailureCounts.Count > 0)
        {
            Console.WriteLine();
            Console.WriteLine("Failure tags:");
            foreach (var kv in summary.FailureCounts.OrderByDescending(x => x.Value))
                Console.WriteLine($"  {kv.Key,-28} {kv.Value}");
        }

        if (summary.WorstFailures.Count > 0)
        {
            Console.WriteLine();
            Console.WriteLine("=== TOP 20 WORST REPRODUCIBLE FAILURES ===");
            for (int i = 0; i < summary.WorstFailures.Count; ++i)
            {
                var f = summary.WorstFailures[i];
                Console.WriteLine($"  {i + 1,2}. [{f.Category}{(f.TightStart ? ",tightStart" : "")}] {f.Zone}  {f.ElapsedMs:F1}ms  stage={f.Stage}");
                Console.WriteLine($"      from=({f.From[0]:F2},{f.From[1]:F2},{f.From[2]:F2}) to=({f.To[0]:F2},{f.To[1]:F2},{f.To[2]:F2})");
                Console.WriteLine($"      failures=[{string.Join(",", f.Failures)}] sim={f.SimOutcome} minEsdf={f.MinFlightEsdf:F2} endDy={f.EndDeltaY:F2}");
            }
        }
    }
}
