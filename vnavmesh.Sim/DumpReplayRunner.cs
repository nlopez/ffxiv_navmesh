using Navmesh;
using Navmesh.Movement;
using Navmesh.Organic;
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Text.Json;
using System.Threading;

namespace vnavmesh.Sim;

public sealed class ReplayedQueryRecord
{
    public string DumpFile { get; set; } = "";
    public string DumpedAtUtc { get; set; } = "";
    public int TerritoryId { get; set; }
    public string CacheFile { get; set; } = "";
    public bool IsTerminal { get; set; }
    public string Kind { get; set; } = "";
    public bool Flying { get; set; }
    public float Range { get; set; }
    public float[] From { get; set; } = [];
    public float[] To { get; set; } = [];

    // Recorded (old) metrics
    public bool OldReached { get; set; }
    public double OldElapsedMs { get; set; }
    public int OldFinalCount { get; set; }

    // Replayed (new) metrics
    public bool NewReached { get; set; }
    public double NewElapsedMs { get; set; }
    public int NewFinalCount { get; set; }
    public string Stage { get; set; } = "";
    public bool Passed { get; set; }
    public List<string> Failures { get; set; } = [];
    public List<string> Warnings { get; set; } = [];
    public float MinFlightEsdf { get; set; }
    public float EndDeltaY { get; set; }
    public float EndDist3D { get; set; }
    public float FinalApproachAglAt3_5m { get; set; }

    // Kinematic simulator metrics (for query.volume with Volume != null)
    public bool SimRan { get; set; }
    public bool HoverOnStop { get; set; }
    public bool SnagStall { get; set; }
    public bool WrongElevLand { get; set; }
    public string SimOutcome { get; set; } = "";
    public float SimAglAtCallerStop { get; set; } = -1f;
    public float SimFinalAgl { get; set; } = -1f;
    public float SimMaxStallSec { get; set; }
}

public sealed class ReplaySummary
{
    public int DumpsScanned { get; set; }
    public int DumpsLoaded { get; set; }
    public int MissingMeshDumps { get; set; }
    public int MissingMeshQueries { get; set; }
    public int SkippedPreWrapQueries { get; set; }
    public int TotalQueries { get; set; }
    public int PassedQueries { get; set; }
    public int FailedQueries { get; set; }
    public int TerminalTotal { get; set; }
    public int TerminalPassed { get; set; }
    public int TerminalFailed { get; set; }
    public int SimTotal { get; set; }
    public int SimPassed { get; set; }
    public int SimHoverOnStop { get; set; }
    public int SimSnagStall { get; set; }
    public int SimWrongElevLand { get; set; }
    public double LatencyP50Ms { get; set; }
    public double LatencyP95Ms { get; set; }
    public double LatencyP99Ms { get; set; }
    public double LatencyMaxMs { get; set; }
    public Dictionary<string, int> FailureCounts { get; set; } = new(StringComparer.OrdinalIgnoreCase);
    public Dictionary<string, int> WarningCounts { get; set; } = new(StringComparer.OrdinalIgnoreCase);
    public Dictionary<string, int> StageCounts { get; set; } = new(StringComparer.OrdinalIgnoreCase);
    public Dictionary<string, int> SimOutcomeCounts { get; set; } = new(StringComparer.OrdinalIgnoreCase);
    public List<ReplayedQueryRecord> Results { get; set; } = [];
}

public static class DumpReplayRunner
{
    private sealed record DumpQueryEvent(
        string DumpFile,
        string DumpedAtUtc,
        int QueryIndex,
        bool IsTerminal,
        int TerritoryId,
        string CachePath,
        OrganicConfigSnapshot OrganicConfig,
        string Kind,
        Vector3 From,
        Vector3 To,
        bool Flying,
        float Range,
        Vector3? AvoidCenter,
        float AvoidRadius,
        bool OldReached,
        double OldElapsedMs,
        int OldFinalCount);

    public static ReplaySummary Run(SimOptions opts, MeshLoader loader)
    {
        var summary = new ReplaySummary();
        var defaultCfg = NavRuntime.GetOrganicConfig();
        var origConfigProvider = NavRuntime.GetOrganicConfig;
        var dumpFiles = opts.DiscoverDumpFiles();

        Console.WriteLine($"[replay] Found {dumpFiles.Count} dump file(s), {loader.IndexedCount} indexed mesh(es).");
        if (dumpFiles.Count == 0)
        {
            Console.WriteLine("[replay] No dump files found.");
            return summary;
        }

        // Parse all dumps and track per-event zone context across ring-buffer zone transitions
        var allQueries = new List<DumpQueryEvent>();
        var loadedDumps = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var missingMeshDumpSet = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        foreach (var path in dumpFiles)
        {
            summary.DumpsScanned++;
            try
            {
                var (queries, skippedPreWrap) = ParseDumpFile(path, defaultCfg, opts.TerminalOnly);
                summary.SkippedPreWrapQueries += skippedPreWrap;

                foreach (var q in queries)
                {
                    if (!string.IsNullOrWhiteSpace(opts.ZoneFilter))
                    {
                        var cacheName = Path.GetFileName(q.CachePath);
                        bool matches = cacheName.Contains(opts.ZoneFilter, StringComparison.OrdinalIgnoreCase)
                            || q.TerritoryId.ToString().Contains(opts.ZoneFilter, StringComparison.OrdinalIgnoreCase);
                        if (!matches)
                            continue;
                    }
                    allQueries.Add(q);
                }
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine($"[warn] Failed parsing dump '{path}': {ex.Message}");
            }
        }

        // Group queries by resolved mesh path to maximize LRU cache hits and ensure exact zone matching
        var byMesh = new Dictionary<string, List<DumpQueryEvent>>(StringComparer.OrdinalIgnoreCase);
        var missingWarned = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        foreach (var q in allQueries)
        {
            var resolved = loader.ResolvePath(q.CachePath);
            if (resolved == null)
            {
                summary.MissingMeshQueries++;
                missingMeshDumpSet.Add(q.DumpFile);
                var cacheName = Path.GetFileName(q.CachePath);
                if (missingWarned.Add(cacheName))
                    Console.WriteLine($"[warn] Missing mesh '{cacheName}' (zone {q.TerritoryId})");
                continue;
            }
            if (!byMesh.TryGetValue(resolved, out var list))
            {
                list = [];
                byMesh[resolved] = list;
            }
            list.Add(q);
        }

        summary.MissingMeshDumps = missingMeshDumpSet.Count;

        var orderedGroups = byMesh.OrderBy(kv => kv.Key, StringComparer.OrdinalIgnoreCase).ToList();
        if (opts.MaxZones.HasValue && opts.MaxZones.Value > 0)
            orderedGroups = orderedGroups.Take(opts.MaxZones.Value).ToList();

        var allLatencies = new List<double>();
        var terminalRows = new List<ReplayedQueryRecord>();

        try
        {
            foreach (var (meshPath, queries) in orderedGroups)
            {
                Navmesh.Navmesh mesh;
                double loadMs;
                try
                {
                    (mesh, loadMs) = loader.Load(meshPath);
                }
                catch (Exception ex)
                {
                    Console.Error.WriteLine($"[error] Failed loading mesh '{meshPath}': {ex.Message}");
                    continue;
                }

                var query = new NavmeshQuery(mesh);
                if (opts.Verbose)
                    Console.WriteLine($"[replay] Loaded {Path.GetFileName(meshPath)} in {loadMs:F1}ms ({queries.Count} query(ies))");

                foreach (var ev in queries)
                {
                    loadedDumps.Add(ev.DumpFile);
                    var cfg = ev.OrganicConfig;
                    NavRuntime.GetOrganicConfig = () => cfg;

                    PathQueryResult res;
                    string stage;
                    bool reached;
                    IReadOnlyList<Vector3>? rawPts = null;

                    var sw = Stopwatch.StartNew();
                    if (ev.Flying)
                    {
                        res = query.PathfindVolumeWithMeta(
                            ev.From, ev.To,
                            useRaycast: true,
                            useStringPulling: true,
                            CancellationToken.None,
                            ev.AvoidCenter,
                            ev.AvoidRadius,
                            ev.Range);
                        sw.Stop();
                        stage = string.IsNullOrEmpty(query.LastVolumeStage) ? "unknown" : query.LastVolumeStage;
                        reached = query.LastVolumeReachedGoal && res.Waypoints.Count > 0;
                        rawPts = query.LastVolumeRawPoints.Count > 0 ? query.LastVolumeRawPoints : null;
                    }
                    else
                    {
                        var filter = ev.AvoidRadius > 0 && ev.AvoidCenter is { } center && NavmeshQuery.SegmentEntersAvoid(ev.From, ev.To, center, ev.AvoidRadius)
                            ? new NavmeshQuery.AvoidRadiusFilter(center, ev.AvoidRadius)
                            : null;
                        res = query.PathfindMeshWithMeta(
                            ev.From, ev.To,
                            useRaycast: true,
                            useStringPulling: true,
                            ev.Range,
                            CancellationToken.None,
                            filter,
                            cameraForwardYaw: null,
                            ev.AvoidCenter,
                            ev.AvoidRadius);
                        sw.Stop();
                        stage = "mesh";
                        reached = res.Waypoints.Count > 0;
                    }

                    double elapsedMs = sw.Elapsed.TotalMilliseconds;
                    var inv = PathInvariants.Evaluate(
                        mesh, query, ev.From, ev.To, ev.Flying, ev.Range,
                        res.Waypoints, rawPts, reached, elapsedMs, stage);

                    KinematicSimResult? sim = null;
                    if (ev.Kind == "query.volume" && res.Waypoints.Count > 0 && mesh.Volume != null)
                    {
                        sim = KinematicSimRunner.Simulate(mesh, query, ev.From, ev.To, res.Waypoints, cfg);
                        summary.SimTotal++;
                        if (sim.Passed) summary.SimPassed++;
                        if (sim.HoverOnStop) summary.SimHoverOnStop++;
                        if (sim.SnagStall) summary.SimSnagStall++;
                        if (sim.WrongElevLand) summary.SimWrongElevLand++;
                        summary.SimOutcomeCounts[sim.Outcome] = summary.SimOutcomeCounts.TryGetValue(sim.Outcome, out var soc) ? soc + 1 : 1;
                    }

                    allLatencies.Add(elapsedMs);
                    summary.TotalQueries++;
                    if (inv.Passed) summary.PassedQueries++;
                    else summary.FailedQueries++;

                    if (ev.IsTerminal)
                    {
                        summary.TerminalTotal++;
                        if (inv.Passed) summary.TerminalPassed++;
                        else summary.TerminalFailed++;
                    }

                    summary.StageCounts[stage] = summary.StageCounts.TryGetValue(stage, out var sc) ? sc + 1 : 1;
                    foreach (var f in inv.Failures)
                        summary.FailureCounts[f] = summary.FailureCounts.TryGetValue(f, out var fc) ? fc + 1 : 1;
                    foreach (var w in inv.Warnings)
                        summary.WarningCounts[w] = summary.WarningCounts.TryGetValue(w, out var wc) ? wc + 1 : 1;

                    var rec = new ReplayedQueryRecord
                    {
                        DumpFile = ev.DumpFile,
                        DumpedAtUtc = ev.DumpedAtUtc,
                        TerritoryId = ev.TerritoryId,
                        CacheFile = Path.GetFileName(meshPath),
                        IsTerminal = ev.IsTerminal,
                        Kind = ev.Kind,
                        Flying = ev.Flying,
                        Range = ev.Range,
                        From = [ev.From.X, ev.From.Y, ev.From.Z],
                        To = [ev.To.X, ev.To.Y, ev.To.Z],
                        OldReached = ev.OldReached,
                        OldElapsedMs = ev.OldElapsedMs,
                        OldFinalCount = ev.OldFinalCount,
                        NewReached = reached,
                        NewElapsedMs = Math.Round(elapsedMs, 2),
                        NewFinalCount = res.Waypoints.Count,
                        Stage = stage,
                        Passed = inv.Passed,
                        Failures = inv.Failures,
                        Warnings = inv.Warnings,
                        MinFlightEsdf = float.IsNaN(inv.MinFlightEsdf) ? -1f : MathF.Round(inv.MinFlightEsdf, 3),
                        EndDeltaY = MathF.Round(inv.EndDeltaY, 3),
                        EndDist3D = MathF.Round(inv.EndDist3D, 3),
                        FinalApproachAglAt3_5m = float.IsNaN(inv.FinalApproachAglAt3_5m) ? -1f : MathF.Round(inv.FinalApproachAglAt3_5m, 3),
                        SimRan = sim != null,
                        HoverOnStop = sim?.HoverOnStop ?? false,
                        SnagStall = sim?.SnagStall ?? false,
                        WrongElevLand = sim?.WrongElevLand ?? false,
                        SimOutcome = sim?.Outcome ?? "",
                        SimAglAtCallerStop = sim != null && !float.IsNaN(sim.AglAtCallerStop) ? MathF.Round(sim.AglAtCallerStop, 3) : -1f,
                        SimFinalAgl = sim != null && !float.IsNaN(sim.FinalAgl) ? MathF.Round(sim.FinalAgl, 3) : -1f,
                        SimMaxStallSec = sim?.MaxStallSec ?? 0f,
                    };

                    summary.Results.Add(rec);
                    if (ev.IsTerminal)
                        terminalRows.Add(rec);

                    if (opts.Verbose && (!inv.Passed || ev.IsTerminal || (sim != null && !sim.Passed)))
                    {
                        var tag = inv.Passed ? "PASS" : $"FAIL({string.Join(",", inv.Failures)})";
                        var simStr = sim != null ? $" sim={sim.Outcome}" : "";
                        Console.WriteLine($"  [{tag}] {ev.DumpFile}#{ev.QueryIndex} {ev.Kind} zone={ev.TerritoryId} stage={stage} {elapsedMs:F1}ms wp={res.Waypoints.Count}{simStr}");
                    }
                }
            }
        }
        finally
        {
            NavRuntime.GetOrganicConfig = origConfigProvider;
        }

        summary.DumpsLoaded = loadedDumps.Count;

        if (allLatencies.Count > 0)
        {
            allLatencies.Sort();
            summary.LatencyP50Ms = Math.Round(Percentile(allLatencies, 0.50), 2);
            summary.LatencyP95Ms = Math.Round(Percentile(allLatencies, 0.95), 2);
            summary.LatencyP99Ms = Math.Round(Percentile(allLatencies, 0.99), 2);
            summary.LatencyMaxMs = Math.Round(allLatencies[^1], 2);
        }

        PrintSummary(summary, terminalRows);
        return summary;
    }

    private static void PrintSummary(ReplaySummary summary, List<ReplayedQueryRecord> terminalRows)
    {
        Console.WriteLine();
        Console.WriteLine("=== TERMINAL QUERIES (1 row per dump) ===");
        Console.WriteLine($"{"#",-3} {"Zone",-5} {"Dump",-32} {"Old (ok/ms/n)",-16} {"New (ok/ms/n)",-16} {"Stage",-18} {"Sim",-18} {"Result"}");
        Console.WriteLine(new string('-', 138));

        var orderedTerminals = terminalRows.OrderBy(r => r.DumpedAtUtc, StringComparer.OrdinalIgnoreCase).ToList();
        for (int i = 0; i < orderedTerminals.Count; ++i)
        {
            var r = orderedTerminals[i];
            string oldStr = $"{(r.OldReached ? "Y" : "N")}/{r.OldElapsedMs,6:F1}/{r.OldFinalCount}";
            string newStr = $"{(r.NewReached ? "Y" : "N")}/{r.NewElapsedMs,6:F1}/{r.NewFinalCount}";
            string dumpShort = r.DumpFile.Length > 30 ? r.DumpFile[..30] : r.DumpFile;
            string simStr = r.SimRan ? (r.SimOutcome.Length > 16 ? r.SimOutcome[..16] : r.SimOutcome) : "-";
            string resStr = r.Passed
                ? (r.Warnings.Count > 0 ? $"PASS (w:{string.Join(",", r.Warnings)})" : "PASS")
                : $"FAIL ({string.Join(",", r.Failures)})";
            Console.WriteLine($"{i + 1,-3} {r.TerritoryId,-5} {dumpShort,-32} {oldStr,-16} {newStr,-16} {r.Stage,-18} {simStr,-18} {resStr}");
        }

        Console.WriteLine();
        Console.WriteLine("=== AGGREGATE REPLAY SUMMARY ===");
        Console.WriteLine($"Dumps scanned: {summary.DumpsScanned}, loaded: {summary.DumpsLoaded}, missing mesh dumps: {summary.MissingMeshDumps}");
        Console.WriteLine($"Queries skipped (pre-wrap ring buffer): {summary.SkippedPreWrapQueries}, missing mesh queries: {summary.MissingMeshQueries}");
        double passPct = summary.TotalQueries > 0 ? 100.0 * summary.PassedQueries / summary.TotalQueries : 0.0;
        double termPct = summary.TerminalTotal > 0 ? 100.0 * summary.TerminalPassed / summary.TerminalTotal : 0.0;
        Console.WriteLine($"All queries:      {summary.PassedQueries}/{summary.TotalQueries} PASS ({passPct:F1}%), {summary.FailedQueries} FAIL");
        Console.WriteLine($"Terminal queries: {summary.TerminalPassed}/{summary.TerminalTotal} PASS ({termPct:F1}%), {summary.TerminalFailed} FAIL");
        Console.WriteLine($"Latency (ms):     p50={summary.LatencyP50Ms:F2}  p95={summary.LatencyP95Ms:F2}  p99={summary.LatencyP99Ms:F2}  max={summary.LatencyMaxMs:F2}");

        if (summary.SimTotal > 0)
        {
            double simPct = 100.0 * summary.SimPassed / summary.SimTotal;
            Console.WriteLine($"Kinematic sim:    {summary.SimPassed}/{summary.SimTotal} PASS ({simPct:F1}%)  HoverOnStop={summary.SimHoverOnStop}  SnagStall={summary.SimSnagStall}  WrongElevLand={summary.SimWrongElevLand}");
        }

        if (summary.StageCounts.Count > 0)
        {
            Console.WriteLine("Stages:");
            foreach (var kv in summary.StageCounts.OrderByDescending(x => x.Value))
                Console.WriteLine($"  {kv.Key,-22} {kv.Value}");
        }

        if (summary.FailureCounts.Count > 0)
        {
            Console.WriteLine("Failures:");
            foreach (var kv in summary.FailureCounts.OrderByDescending(x => x.Value))
                Console.WriteLine($"  {kv.Key,-28} {kv.Value}");
        }

        if (summary.WarningCounts.Count > 0)
        {
            Console.WriteLine("Warnings:");
            foreach (var kv in summary.WarningCounts.OrderByDescending(x => x.Value))
                Console.WriteLine($"  {kv.Key,-28} {kv.Value}");
        }

        if (summary.SimOutcomeCounts.Count > 0)
        {
            Console.WriteLine("Sim outcomes:");
            foreach (var kv in summary.SimOutcomeCounts.OrderByDescending(x => x.Value))
                Console.WriteLine($"  {kv.Key,-34} {kv.Value}");
        }
    }

    private static double Percentile(List<double> sorted, double p)
    {
        if (sorted.Count == 0) return 0.0;
        if (sorted.Count == 1) return sorted[0];
        double idx = p * (sorted.Count - 1);
        int lo = (int)Math.Floor(idx);
        int hi = Math.Min(sorted.Count - 1, lo + 1);
        double frac = idx - lo;
        return sorted[lo] + (sorted[hi] - sorted[lo]) * frac;
    }

    private static (List<DumpQueryEvent> Queries, int SkippedPreWrap) ParseDumpFile(
        string path, OrganicConfigSnapshot defaultCfg, bool terminalOnly)
    {
        using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        using var doc = JsonDocument.Parse(fs);
        var root = doc.RootElement;

        string fileName = Path.GetFileName(path);
        string dumpedAtUtc = GetString(root, "DumpedAtUtc");
        int topTerritoryId = 0;
        string topCachePath = "";
        if (root.TryGetProperty("Zone", out var zoneElem))
        {
            topTerritoryId = GetInt(zoneElem, "TerritoryId");
            topCachePath = GetString(zoneElem, "CachePath");
        }

        var cfg = defaultCfg;
        if (root.TryGetProperty("Config", out var cfgElem) && cfgElem.TryGetProperty("Organic", out var orgElem))
            cfg = ParseOrganicConfig(orgElem, defaultCfg);

        var rawQueries = new List<DumpQueryEvent>();
        int skippedPreWrap = 0;

        if (root.TryGetProperty("Events", out var eventsElem) && eventsElem.ValueKind == JsonValueKind.Array)
        {
            // Check whether the ring buffer contains any zone.loaded events at all
            bool hasAnyZoneLoaded = false;
            foreach (var ev in eventsElem.EnumerateArray())
            {
                if (GetString(ev, "Kind") == "zone.loaded")
                {
                    hasAnyZoneLoaded = true;
                    break;
                }
            }

            string? activeCacheFile = null;
            int activeTerritoryId = 0;
            int qi = 0;

            foreach (var ev in eventsElem.EnumerateArray())
            {
                string kind = GetString(ev, "Kind");
                if (kind == "zone.loaded")
                {
                    if (ev.TryGetProperty("Data", out var zdata))
                    {
                        var cp = GetString(zdata, "cachePath");
                        if (!string.IsNullOrWhiteSpace(cp))
                            activeCacheFile = Path.GetFileName(cp);
                        activeTerritoryId = GetInt(zdata, "territoryId");
                    }
                    continue;
                }

                if (kind is not ("query.volume" or "query.mesh"))
                    continue;
                if (!ev.TryGetProperty("Data", out var data))
                    continue;
                if (!TryGetVec3(data, "from", out var from) || !TryGetVec3(data, "to", out var to))
                    continue;

                string queryCacheFile;
                int queryTerritoryId;
                if (activeCacheFile != null)
                {
                    queryCacheFile = activeCacheFile;
                    queryTerritoryId = activeTerritoryId;
                }
                else if (!hasAnyZoneLoaded && !string.IsNullOrWhiteSpace(topCachePath))
                {
                    queryCacheFile = Path.GetFileName(topCachePath);
                    queryTerritoryId = topTerritoryId;
                }
                else
                {
                    // Ring buffer wrapped and dropped the earlier zone.loaded event: skip to avoid wrong-zone replay
                    skippedPreWrap++;
                    qi++;
                    continue;
                }

                bool flying = data.TryGetProperty("flying", out var fElem) && fElem.ValueKind == JsonValueKind.True
                    || kind == "query.volume";
                float range = GetFloat(data, "range", 0f);
                Vector3? avoidCenter = TryGetVec3(data, "avoidCenter", out var ac) ? ac : null;
                float avoidRadius = GetFloat(data, "avoidRadius", 0f);
                bool oldReached = GetBool(data, "reachedGoal", false);
                double oldMs = GetDouble(data, "elapsedMs", 0.0);
                int oldCount = GetInt(data, "finalCount", 0);

                rawQueries.Add(new DumpQueryEvent(
                    fileName, dumpedAtUtc, qi, IsTerminal: false,
                    queryTerritoryId, queryCacheFile, cfg,
                    kind, from, to, flying, range, avoidCenter, avoidRadius,
                    oldReached, oldMs, oldCount));
                qi++;
            }
        }

        if (rawQueries.Count > 0)
        {
            rawQueries[^1] = rawQueries[^1] with { IsTerminal = true };
            if (terminalOnly)
                rawQueries = [rawQueries[^1]];
        }

        return (rawQueries, skippedPreWrap);
    }

    private static OrganicConfigSnapshot ParseOrganicConfig(JsonElement e, OrganicConfigSnapshot d) => new(
        EnableOrganicMovement: GetBool(e, "EnableOrganicMovement", d.EnableOrganicMovement),
        RandomnessMultiplier: GetFloat(e, "RandomnessMultiplier", d.RandomnessMultiplier),
        EnableSimplexPheromone: GetBool(e, "EnableSimplexPheromone", d.EnableSimplexPheromone),
        SimplexAmplitude: GetFloat(e, "SimplexAmplitude", d.SimplexAmplitude),
        SimplexWavelength: GetFloat(e, "SimplexWavelength", d.SimplexWavelength),
        PheromoneWeight: GetFloat(e, "PheromoneWeight", d.PheromoneWeight),
        PheromoneDecaySeconds: GetFloat(e, "PheromoneDecaySeconds", d.PheromoneDecaySeconds),
        EnableHomotopySampling: GetBool(e, "EnableHomotopySampling", d.EnableHomotopySampling),
        HomotopyPenalty: GetFloat(e, "HomotopyPenalty", d.HomotopyPenalty),
        HomotopyLengthTolerance: GetFloat(e, "HomotopyLengthTolerance", d.HomotopyLengthTolerance),
        HomotopyTemperature: GetFloat(e, "HomotopyTemperature", d.HomotopyTemperature),
        HomotopyCameraBias: GetFloat(e, "HomotopyCameraBias", d.HomotopyCameraBias),
        EnableElasticRelaxation: GetBool(e, "EnableElasticRelaxation", d.EnableElasticRelaxation),
        PortalMargin: GetFloat(e, "PortalMargin", d.PortalMargin),
        ElasticCurvatureWeight: GetFloat(e, "ElasticCurvatureWeight", d.ElasticCurvatureWeight),
        ElasticDriftWeight: GetFloat(e, "ElasticDriftWeight", d.ElasticDriftWeight),
        ElasticDriftSigma: GetFloat(e, "ElasticDriftSigma", d.ElasticDriftSigma),
        EnableRawPathRelaxation: GetBool(e, "EnableRawPathRelaxation", d.EnableRawPathRelaxation),
        EnableTerrainDesirePath: GetBool(e, "EnableTerrainDesirePath", d.EnableTerrainDesirePath),
        TerrainClearanceWeight: GetFloat(e, "TerrainClearanceWeight", d.TerrainClearanceWeight),
        TerrainRoughnessWeight: GetFloat(e, "TerrainRoughnessWeight", d.TerrainRoughnessWeight),
        EnableLedgeDropLinks: GetBool(e, "EnableLedgeDropLinks", d.EnableLedgeDropLinks),
        EnableOrganicSteering: GetBool(e, "EnableOrganicSteering", d.EnableOrganicSteering),
        SaccadicCameraLeadMs: GetFloat(e, "SaccadicCameraLeadMs", d.SaccadicCameraLeadMs),
        ChordDeadbandDeg: GetFloat(e, "ChordDeadbandDeg", d.ChordDeadbandDeg),
        EnableArrivalDispersion: GetBool(e, "EnableArrivalDispersion", d.EnableArrivalDispersion),
        ExactTargetJitter: GetFloat(e, "ExactTargetJitter", d.ExactTargetJitter),
        EnableAnisotropicFlight: GetBool(e, "EnableAnisotropicFlight", d.EnableAnisotropicFlight),
        FlightCruiseClearance: GetFloat(e, "FlightCruiseClearance", d.FlightCruiseClearance),
        FlightGroundPenaltyWeight: GetFloat(e, "FlightGroundPenaltyWeight", d.FlightGroundPenaltyWeight),
        FlightCeilingPenaltyWeight: GetFloat(e, "FlightCeilingPenaltyWeight", d.FlightCeilingPenaltyWeight),
        EnableFlightSmoothing: GetBool(e, "EnableFlightSmoothing", d.EnableFlightSmoothing),
        EnableGpuVoxelization: GetBool(e, "EnableGpuVoxelization", d.EnableGpuVoxelization),
        GpuCellSize: GetFloat(e, "GpuCellSize", d.GpuCellSize),
        GpuCellHeight: GetFloat(e, "GpuCellHeight", d.GpuCellHeight),
        EnableAnticipatoryCurbJump: GetBool(e, "EnableAnticipatoryCurbJump", d.EnableAnticipatoryCurbJump),
        EnableEsdfWallRepulsion: GetBool(e, "EnableEsdfWallRepulsion", d.EnableEsdfWallRepulsion),
        EsdfGroundRepulsionRadius: GetFloat(e, "EsdfGroundRepulsionRadius", d.EsdfGroundRepulsionRadius),
        EsdfGroundRepulsionWeight: GetFloat(e, "EsdfGroundRepulsionWeight", d.EsdfGroundRepulsionWeight),
        EsdfFlightRepulsionRadius: GetFloat(e, "EsdfFlightRepulsionRadius", d.EsdfFlightRepulsionRadius),
        EsdfFlightRepulsionWeight: GetFloat(e, "EsdfFlightRepulsionWeight", d.EsdfFlightRepulsionWeight),
        EnableDynamicEntityAvoidance: GetBool(e, "EnableDynamicEntityAvoidance", d.EnableDynamicEntityAvoidance),
        DynamicEntityPersonalSpace: GetFloat(e, "DynamicEntityPersonalSpace", d.DynamicEntityPersonalSpace),
        DynamicEntityAvoidanceWeight: GetFloat(e, "DynamicEntityAvoidanceWeight", d.DynamicEntityAvoidanceWeight),
        DynamicEntityMaxDeflection: GetFloat(e, "DynamicEntityMaxDeflection", d.DynamicEntityMaxDeflection),
        AvoidPlayersAtGatheringNodes: GetBool(e, "AvoidPlayersAtGatheringNodes", d.AvoidPlayersAtGatheringNodes),
        AvoidPlayersAtInteractables: GetBool(e, "AvoidPlayersAtInteractables", d.AvoidPlayersAtInteractables));

    private static string GetString(JsonElement e, string prop)
        => e.TryGetProperty(prop, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() ?? "" : "";

    private static bool GetBool(JsonElement e, string prop, bool fallback)
        => e.TryGetProperty(prop, out var v) && v.ValueKind is JsonValueKind.True or JsonValueKind.False ? v.GetBoolean() : fallback;

    private static int GetInt(JsonElement e, string prop, int fallback = 0)
        => e.TryGetProperty(prop, out var v) && v.ValueKind == JsonValueKind.Number && v.TryGetInt32(out var i) ? i : fallback;

    private static float GetFloat(JsonElement e, string prop, float fallback)
        => e.TryGetProperty(prop, out var v) && v.ValueKind == JsonValueKind.Number ? (float)v.GetDouble() : fallback;

    private static double GetDouble(JsonElement e, string prop, double fallback)
        => e.TryGetProperty(prop, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetDouble() : fallback;

    private static bool TryGetVec3(JsonElement e, string prop, out Vector3 vec)
    {
        vec = default;
        if (!e.TryGetProperty(prop, out var arr) || arr.ValueKind != JsonValueKind.Array || arr.GetArrayLength() < 3)
            return false;
        vec = new Vector3((float)arr[0].GetDouble(), (float)arr[1].GetDouble(), (float)arr[2].GetDouble());
        return true;
    }
}
