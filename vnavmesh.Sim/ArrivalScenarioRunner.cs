using Navmesh;
using Navmesh.Movement;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using System.Threading;

namespace vnavmesh.Sim;

/// <summary>
/// Regression scenarios for range arrivals next to interactable objects (gathering nodes, NPCs, event objects,
/// aetherytes). Reproduces vnav_dump_20261220_063427: a gatherer asked for PathfindAndMoveCloseTo(floorPoint, 2.5)
/// where floorPoint sat 2.35y from a Central Shroud mining node; dispersion parked us 4.05y from the node and the
/// caller re-issued the same request forever.
///
/// Checks, per anchor kind and per flight/ground:
///   1. stop point - wherever FollowPath would stop (dispersed spot, pinned point, or first point within range) is
///      never farther from the anchor than the caller's point;
///   2. repeat escalation - a caller repeating the request while we idle "within range" gets walked to the exact
///      point, then to a stand spot just outside the anchor hitbox.
/// Runs with dispersion on and off. A no-anchor control run shows the unconstrained behaviour still stops farther
/// from the object than the caller's point (proves the scenario reproduces the dump).
/// </summary>
public static class ArrivalScenarioRunner
{
    private sealed record Scenario(
        string Name,
        string ZoneFilter,
        Vector3 Node,
        Vector3 FloorPoint,
        float Range,
        Vector3 FlightStart,
        Vector3 GroundStart,
        Vector3 StoppedAt);

    private sealed record AnchorCase(string Label, ArrivalAnchorKind Kind, float Hitbox);

    public sealed class CaseResult
    {
        public string Scenario { get; set; } = "";
        public string Anchor { get; set; } = "";
        public string Mode { get; set; } = "";
        public bool Dispersion { get; set; }
        public int Trials { get; set; }
        public int Dispersed { get; set; }
        public int BandViolations { get; set; }
        public float MaxEndAnchorDist { get; set; }
        public float AllowedEndAnchorDist { get; set; }
        public int ControlDispersed { get; set; }
        public int ControlFartherThanPoint { get; set; }
        public float ControlMaxEndAnchorDist { get; set; }
        public int EscalationRequests { get; set; }
        public int EscalationLevel { get; set; }
        public float EscalationFinalAnchorDist { get; set; }
        public float EscalationAllowedAnchorDist { get; set; }
        public bool Passed { get; set; }
        public List<string> Failures { get; set; } = [];
    }

    public sealed class Summary
    {
        public int Cases { get; set; }
        public int Passed { get; set; }
        public int Failed { get; set; }
        public int Skipped { get; set; }
        public List<CaseResult> Results { get; set; } = [];
    }

    private static readonly Scenario[] Scenarios =
    [
        new("central-shroud-mining-node-20261220",
            ZoneFilter: "w1f1_level_w1f1__11F43",
            Node: new(291.211f, 64.676f, -255.492f),
            FloorPoint: new(290.5f, 63.375f, -253.25f),
            Range: 2.5f,
            FlightStart: new(226.994f, 93.568f, -237.002f),
            GroundStart: new(274.728f, 65.968f, -246.48f),
            StoppedAt: new(289.332f, 63.358f, -251.903f)),
    ];

    // Same geometry, every anchor kind the plugin classifies: shows the fix is not mining-specific.
    private static readonly AnchorCase[] Anchors =
    [
        new("mining-node", ArrivalAnchorKind.GatheringPoint, 0.5f),
        new("botany-node", ArrivalAnchorKind.GatheringPoint, 0.5f),
        new("event-npc", ArrivalAnchorKind.InteractableNpc, 0.5f),
        new("event-obj", ArrivalAnchorKind.InteractableObject, 1.0f),
        new("aetheryte", ArrivalAnchorKind.Aetheryte, 1.5f),
    ];

    public static Summary Run(SimOptions opts, MeshLoader loader, int trials = 120)
    {
        var summary = new Summary();
        var origCfgProvider = NavRuntime.GetOrganicConfig;
        // Defaults (randomness 1.0) disperse at least as hard as the dump's 0.45, so this is the harsher setting.
        var dispersionCfg = origCfgProvider();
        var noDispersionCfg = dispersionCfg with { EnableArrivalDispersion = false };
        var cfg = dispersionCfg;
        NavRuntime.GetOrganicConfig = () => cfg;

        try
        {
            foreach (var sc in Scenarios)
            {
                if (!string.IsNullOrWhiteSpace(opts.ZoneFilter) && !sc.ZoneFilter.Contains(opts.ZoneFilter, StringComparison.OrdinalIgnoreCase) && !sc.Name.Contains(opts.ZoneFilter, StringComparison.OrdinalIgnoreCase))
                    continue;

                var zones = loader.ListAllZoneMeshes(sc.ZoneFilter, maxZones: 1);
                if (zones.Count == 0)
                {
                    Console.WriteLine($"[arrival] SKIP {sc.Name}: no navmesh cache matching '{sc.ZoneFilter}'");
                    summary.Skipped += Anchors.Length * 4;
                    continue;
                }

                var (mesh, loadMs) = loader.Load(zones[0].FullPath);
                Console.WriteLine($"[arrival] {sc.Name}: loaded {zones[0].FileName} in {loadMs:F0}ms (volume={mesh.Volume != null})");
                var query = new NavmeshQuery(mesh);

                foreach (bool dispersion in new[] { true, false })
                {
                    cfg = dispersion ? dispersionCfg : noDispersionCfg;
                    foreach (var anchor in Anchors)
                    {
                        foreach (bool flying in new[] { true, false })
                        {
                            if (flying && mesh.Volume == null)
                            {
                                summary.Skipped++;
                                continue;
                            }

                            var r = RunCase(query, sc, anchor, flying, trials);
                            r.Dispersion = dispersion;
                            summary.Results.Add(r);
                            summary.Cases++;
                            if (r.Passed) summary.Passed++; else summary.Failed++;
                            PrintCase(r, opts.Verbose);
                        }
                    }
                }

                if (mesh.Volume != null)
                {
                    cfg = dispersionCfg;
                    foreach (var r in RunCrowdAndHoverSuite(query, sc, dispersionCfg, noDispersionCfg, c => cfg = c, opts.Verbose))
                    {
                        summary.Results.Add(r);
                        summary.Cases++;
                        if (r.Passed) summary.Passed++; else summary.Failed++;
                    }
                }
            }

            foreach (var r in RunCenteredAnchorRangeSuite(opts, loader, dispersionCfg, noDispersionCfg, c => cfg = c, ref summary))
            {
                summary.Results.Add(r);
                summary.Cases++;
                if (r.Passed) summary.Passed++; else summary.Failed++;
            }
        }
        finally
        {
            NavRuntime.GetOrganicConfig = origCfgProvider;
        }

        Console.WriteLine($"[arrival] {summary.Passed}/{summary.Cases} cases passed, {summary.Failed} failed, {summary.Skipped} skipped");
        return summary;
    }

    private static List<CaseResult> RunCrowdAndHoverSuite(
        NavmeshQuery query,
        Scenario sc,
        Navmesh.Organic.OrganicConfigSnapshot dispersionCfg,
        Navmesh.Organic.OrganicConfigSnapshot noDispersionCfg,
        Action<Navmesh.Organic.OrganicConfigSnapshot> setCfg,
        bool verbose)
    {
        var results = new List<CaseResult>();
        var npcAnchor = new ArrivalAnchorInfo(sc.Node, 0.5f, ArrivalAnchorKind.InteractableNpc);
        float origAnchorDist = FlatDist(sc.FloorPoint, sc.Node);

        PathQueryResult QueryWith(Vector3 from, Vector3 to, bool flying, float range, ArrivalCrowdContext? ctx, int retryLevel, bool isMounted)
            => flying
                ? query.PathfindVolumeWithMeta(from, to, useRaycast: true, useStringPulling: true, CancellationToken.None, avoidCenter: null, avoidRadius: 0f, range: range, crowdContext: ctx, crowdRetryLevel: retryLevel, isMounted: isMounted)
                : query.PathfindMeshWithMeta(from, to, useRaycast: true, useStringPulling: true, range, CancellationToken.None, crowdContext: ctx, crowdRetryLevel: retryLevel, isMounted: isMounted);

        // 1. Elevated hover +2.6f flight relocation (Questionable Fly: true, Land: true pattern)
        {
            setCfg(dispersionCfg);
            var r = new CaseResult { Scenario = sc.Name, Anchor = "hover+2.6", Mode = "flight", Dispersion = true, Trials = 40 };
            var hoverDest = sc.FloorPoint + new Vector3(0f, 2.6f, 0f);
            var ctx = new ArrivalCrowdContext(npcAnchor, [sc.FloorPoint]);
            int relocated = 0, clearOk = 0, hoverOk = 0;
            float minClear = float.PositiveInfinity, minHover = float.PositiveInfinity, maxHover = float.NegativeInfinity;
            for (int i = 0; i < r.Trials; ++i)
            {
                var res = QueryWith(sc.FlightStart, hoverDest, flying: true, range: 0f, ctx, retryLevel: 0, isMounted: true);
                if (res.Waypoints.Count == 0) { r.Failures.Add($"no_path(trial {i})"); break; }
                var end = res.Waypoints[^1].Position;
                if (res.TargetCrowdRelocated) relocated++;
                float clear = FlatDist(end, sc.FloorPoint);
                minClear = MathF.Min(minClear, clear);
                if (clear >= 1.25f) clearOk++;
                float floorY = query.FindNearestPointOnMesh(end, 1.5f, 4.0f, true)?.Y ?? sc.FloorPoint.Y;
                float hoverH = end.Y - floorY;
                minHover = MathF.Min(minHover, hoverH);
                maxHover = MathF.Max(maxHover, hoverH);
                if (hoverH is >= 1.8f and <= 3.4f) hoverOk++;
            }
            if (relocated < r.Trials) r.Failures.Add($"not_all_relocated({relocated}/{r.Trials})");
            if (clearOk < r.Trials) r.Failures.Add($"low_clearance({clearOk}/{r.Trials}, min {minClear:F2})");
            if (hoverOk < r.Trials) r.Failures.Add($"hover_height({hoverOk}/{r.Trials}, range {minHover:F2}..{maxHover:F2})");
            r.Passed = r.Failures.Count == 0;
            Console.WriteLine($"  {(r.Passed ? "PASS" : "FAIL")} crowd  {r.Anchor,-12} {r.Mode,-6} relocated {relocated}/{r.Trials}, minClear {minClear:F2}, hoverAGL {minHover:F2}..{maxHover:F2}");
            if (!r.Passed) Console.WriteLine($"       failures: {string.Join(", ", r.Failures)}");
            results.Add(r);
        }

        // 2a. Offset standing spot: proactive dispersion (0 players)
        {
            setCfg(dispersionCfg);
            var r = new CaseResult { Scenario = sc.Name, Anchor = "offset-pro", Mode = "flight", Dispersion = true, Trials = 40 };
            var ctx = new ArrivalCrowdContext(npcAnchor, []);
            int dispersed = 0, anchorOk = 0;
            float maxAnchorD = 0f, minDisp = float.PositiveInfinity;
            for (int i = 0; i < r.Trials; ++i)
            {
                var res = QueryWith(sc.FlightStart, sc.FloorPoint, flying: true, range: 0f, ctx, retryLevel: 0, isMounted: true);
                if (res.Waypoints.Count == 0) { r.Failures.Add($"no_path(trial {i})"); break; }
                var end = res.Waypoints[^1].Position;
                float disp = FlatDist(end, sc.FloorPoint);
                minDisp = MathF.Min(minDisp, disp);
                if (disp >= 0.50f) dispersed++;
                float ad = FlatDist(end, sc.Node);
                maxAnchorD = MathF.Max(maxAnchorD, ad);
                if (ad <= origAnchorDist + 0.90f) anchorOk++;
            }
            if (dispersed < (int)(r.Trials * 0.8f)) r.Failures.Add($"low_dispersion({dispersed}/{r.Trials}, min {minDisp:F2})");
            if (anchorOk < r.Trials) r.Failures.Add($"anchor_drift({anchorOk}/{r.Trials}, max {maxAnchorD:F2} > {origAnchorDist + 0.90f:F2})");
            r.Passed = r.Failures.Count == 0;
            Console.WriteLine($"  {(r.Passed ? "PASS" : "FAIL")} crowd  {r.Anchor,-12} {r.Mode,-6} dispersed {dispersed}/{r.Trials}, minDisp {minDisp:F2}, maxAnchorDist {maxAnchorD:F2} (limit {origAnchorDist + 0.90f:F2})");
            if (!r.Passed) Console.WriteLine($"       failures: {string.Join(", ", r.Failures)}");
            results.Add(r);
        }

        // 2b. Offset standing spot: mounted crowd avoidance (retry 0)
        {
            setCfg(dispersionCfg);
            var r = new CaseResult { Scenario = sc.Name, Anchor = "offset-mnt", Mode = "flight", Dispersion = true, Trials = 40 };
            var ctx = new ArrivalCrowdContext(npcAnchor, [sc.FloorPoint]);
            int relocated = 0, clearOk = 0;
            float minClear = float.PositiveInfinity;
            for (int i = 0; i < r.Trials; ++i)
            {
                var res = QueryWith(sc.FlightStart, sc.FloorPoint, flying: true, range: 0f, ctx, retryLevel: 0, isMounted: true);
                if (res.Waypoints.Count == 0) { r.Failures.Add($"no_path(trial {i})"); break; }
                var end = res.Waypoints[^1].Position;
                if (res.TargetCrowdRelocated) relocated++;
                float clear = FlatDist(end, sc.FloorPoint);
                minClear = MathF.Min(minClear, clear);
                if (clear >= 1.25f) clearOk++;
            }
            if (relocated < r.Trials) r.Failures.Add($"not_all_relocated({relocated}/{r.Trials})");
            if (clearOk < r.Trials) r.Failures.Add($"low_clearance({clearOk}/{r.Trials}, min {minClear:F2})");
            r.Passed = r.Failures.Count == 0;
            Console.WriteLine($"  {(r.Passed ? "PASS" : "FAIL")} crowd  {r.Anchor,-12} {r.Mode,-6} relocated {relocated}/{r.Trials}, minClear {minClear:F2}");
            if (!r.Passed) Console.WriteLine($"       failures: {string.Join(", ", r.Failures)}");
            results.Add(r);
        }

        // 2c. Offset standing spot: retry backoff on an open-sky floor spot (level 1 genuinely relocates within <= 0.80y, level 2 bypassed)
        {
            setCfg(dispersionCfg);
            var r = new CaseResult { Scenario = sc.Name, Anchor = "offset-rtry", Mode = "flight", Dispersion = true, Trials = 20 };
            var openFloor = query.FindNearestPointOnMesh(new Vector3(294.5f, 63.3f, -250.5f), 2.5f, 4.0f, false) ?? sc.FloorPoint;
            var openNpcAnchor = new ArrivalAnchorInfo(openFloor + new Vector3(0f, 0f, -2.0f), 0.5f, ArrivalAnchorKind.InteractableNpc);
            var ctx = new ArrivalCrowdContext(openNpcAnchor, [openFloor]);
            float maxL1Offset = 0f;
            int l2Relocated = 0;
            for (int i = 0; i < r.Trials; ++i)
            {
                var res1 = QueryWith(sc.FlightStart, openFloor, flying: true, range: 0f, ctx, retryLevel: 1, isMounted: true);
                if (res1.Waypoints.Count == 0) { r.Failures.Add($"l1_no_path(trial {i})"); break; }
                maxL1Offset = MathF.Max(maxL1Offset, FlatDist(res1.Waypoints[^1].Position, openFloor));

                var res2 = QueryWith(sc.FlightStart, openFloor, flying: true, range: 0f, ctx, retryLevel: 2, isMounted: true);
                if (res2.Waypoints.Count == 0) { r.Failures.Add($"l2_no_path(trial {i})"); break; }
                if (res2.TargetCrowdRelocated) l2Relocated++;
            }
            if (maxL1Offset < 0.35f) r.Failures.Add($"l1_did_not_relocate({maxL1Offset:F2} < 0.35)");
            if (maxL1Offset > 0.80f) r.Failures.Add($"l1_offset_too_large({maxL1Offset:F2} > 0.80)");
            if (l2Relocated > 0) r.Failures.Add($"l2_crowd_relocated({l2Relocated}/{r.Trials})");
            r.Passed = r.Failures.Count == 0;
            Console.WriteLine($"  {(r.Passed ? "PASS" : "FAIL")} crowd  {r.Anchor,-12} {r.Mode,-6} maxL1Offset {maxL1Offset:F2} (0.35..0.80), l2Relocated {l2Relocated}/{r.Trials}");
            if (!r.Passed) Console.WriteLine($"       failures: {string.Join(", ", r.Failures)}");
            results.Add(r);
        }

        // 3a. Descending airborne player detection (+4.5y)
        {
            setCfg(dispersionCfg);
            var r = new CaseResult { Scenario = sc.Name, Anchor = "descend+4.5", Mode = "flight", Dispersion = true, Trials = 20 };
            var descPlayer = sc.FloorPoint + new Vector3(0f, 4.5f, 0f);
            var ctx = new ArrivalCrowdContext(npcAnchor, [descPlayer]);
            int relocated = 0, clearOk = 0;
            float minClear = float.PositiveInfinity;
            for (int i = 0; i < r.Trials; ++i)
            {
                var res = QueryWith(sc.FlightStart, sc.FloorPoint, flying: true, range: 0f, ctx, retryLevel: 0, isMounted: true);
                if (res.Waypoints.Count == 0) { r.Failures.Add($"no_path(trial {i})"); break; }
                var end = res.Waypoints[^1].Position;
                if (res.TargetCrowdRelocated) relocated++;
                float clear = FlatDist(end, sc.FloorPoint);
                minClear = MathF.Min(minClear, clear);
                if (clear >= 1.25f) clearOk++;
            }
            if (relocated < r.Trials) r.Failures.Add($"not_all_relocated({relocated}/{r.Trials})");
            if (clearOk < r.Trials) r.Failures.Add($"low_clearance({clearOk}/{r.Trials}, min {minClear:F2})");
            r.Passed = r.Failures.Count == 0;
            Console.WriteLine($"  {(r.Passed ? "PASS" : "FAIL")} crowd  {r.Anchor,-12} {r.Mode,-6} relocated {relocated}/{r.Trials}, minClear {minClear:F2}");
            if (!r.Passed) Console.WriteLine($"       failures: {string.Join(", ", r.Failures)}");
            results.Add(r);
        }

        // 3b. High flyover player control (+10.0y, dispersion off)
        {
            setCfg(noDispersionCfg);
            var r = new CaseResult { Scenario = sc.Name, Anchor = "flyover+10", Mode = "flight", Dispersion = false, Trials = 20 };
            var highPlayer = sc.FloorPoint + new Vector3(0f, 10.0f, 0f);
            var ctx = new ArrivalCrowdContext(npcAnchor, [highPlayer]);
            int relocated = 0;
            for (int i = 0; i < r.Trials; ++i)
            {
                var res = QueryWith(sc.FlightStart, sc.FloorPoint, flying: true, range: 0f, ctx, retryLevel: 0, isMounted: true);
                if (res.Waypoints.Count == 0) { r.Failures.Add($"no_path(trial {i})"); break; }
                if (res.TargetCrowdRelocated) relocated++;
            }
            if (relocated > 0) r.Failures.Add($"false_positive_relocated({relocated}/{r.Trials})");
            r.Passed = r.Failures.Count == 0;
            Console.WriteLine($"  {(r.Passed ? "PASS" : "FAIL")} crowd  {r.Anchor,-12} {r.Mode,-6} relocated {relocated}/{r.Trials} (expect 0)");
            if (!r.Passed) Console.WriteLine($"       failures: {string.Join(", ", r.Failures)}");
            results.Add(r);
        }

        setCfg(dispersionCfg);
        return results;
    }

    // Replays vnav_dump_20261220_181510: PathfindAndMoveCloseTo(bellCenter, range: 3.5) at the Gold Saucer
    // Summoning Bell (HitboxRadius 2.0). Ensures we never pin to the bell center or walk inside its hitbox.
    private static List<CaseResult> RunCenteredAnchorRangeSuite(
        SimOptions opts,
        MeshLoader loader,
        Navmesh.Organic.OrganicConfigSnapshot dispersionCfg,
        Navmesh.Organic.OrganicConfigSnapshot noDispersionCfg,
        Action<Navmesh.Organic.OrganicConfigSnapshot> setCfg,
        ref Summary summary)
    {
        var results = new List<CaseResult>();
        const string scenarioName = "gold-saucer-bell-20261220";
        const string zoneFilter = "w1eb_level_w1eb__17D6A";
        if (!string.IsNullOrWhiteSpace(opts.ZoneFilter) && !zoneFilter.Contains(opts.ZoneFilter, StringComparison.OrdinalIgnoreCase) && !scenarioName.Contains(opts.ZoneFilter, StringComparison.OrdinalIgnoreCase))
            return results;

        var zones = loader.ListAllZoneMeshes(zoneFilter, maxZones: 1);
        if (zones.Count == 0)
        {
            Console.WriteLine($"[arrival] SKIP {scenarioName}: no navmesh cache matching '{zoneFilter}'");
            summary.Skipped += 6;
            return results;
        }

        var (mesh, loadMs) = loader.Load(zones[0].FullPath);
        Console.WriteLine($"[arrival] {scenarioName}: loaded {zones[0].FileName} in {loadMs:F0}ms (volume={mesh.Volume != null})");
        var query = new NavmeshQuery(mesh);
        var bell = new Vector3(-0.382f, -0.015f, -14.267f);
        const float hitbox = 2.0f;
        const float range = 3.5f;
        var anchor = new ArrivalAnchorInfo(bell, hitbox, ArrivalAnchorKind.InteractableObject);
        var ctx = new ArrivalCrowdContext(anchor, []);

        var starts = new (string Label, Vector3 Pos)[]
        {
            ("near", new(1.085f, 0.271f, -10.508f)),
            ("far", new(2.63f, 0f, 11.431f)),
        };

        var configs = new (string Label, Navmesh.Organic.OrganicConfigSnapshot Cfg, bool Disp, int Trials)[]
        {
            ("disp0.45", dispersionCfg with { RandomnessMultiplier = 0.45f }, true, 60),
            ("disp1.0", dispersionCfg, true, 60),
            ("nodisp", noDispersionCfg, false, 20),
        };

        foreach (var (startLabel, from) in starts)
        {
            foreach (var (cfgLabel, cfg, disp, trials) in configs)
            {
                setCfg(cfg);
                var r = new CaseResult
                {
                    Scenario = scenarioName,
                    Anchor = $"bell-{startLabel}",
                    Mode = cfgLabel,
                    Dispersion = disp,
                    Trials = trials,
                    AllowedEndAnchorDist = range + 0.05f,
                };
                float minStop = float.PositiveInfinity;
                float maxStop = 0f;
                int notDispersed = 0;
                int pinDispersed = 0;
                int hitboxHits = 0;
                int rangeViolations = 0;

                for (int i = 0; i < trials; ++i)
                {
                    var res = query.PathfindMeshWithMeta(from, bell, useRaycast: true, useStringPulling: true, range, CancellationToken.None, crowdContext: ctx, crowdRetryLevel: 0, isMounted: false);
                    if (res.Waypoints.Count == 0)
                    {
                        r.Failures.Add($"no_path(trial {i})");
                        break;
                    }
                    var end = res.Waypoints[^1].Position;
                    var stop = StopPoint(res, range);
                    float dStop = FlatDist(stop, bell);
                    float dEnd = FlatDist(end, bell);
                    minStop = MathF.Min(minStop, dStop);
                    maxStop = MathF.Max(maxStop, dStop);
                    if (res.TargetDispersed)
                        r.Dispersed++;
                    else
                        notDispersed++;
                    if (dStop < hitbox)
                        hitboxHits++;
                    if (dStop > r.AllowedEndAnchorDist)
                        rangeViolations++;
                    if (disp && dEnd < hitbox)
                        pinDispersed++;
                }

                r.MaxEndAnchorDist = maxStop;
                if (hitboxHits > 0) r.Failures.Add($"inside_hitbox({hitboxHits}/{trials}, min {minStop:F2} < {hitbox:F2})");
                if (rangeViolations > 0) r.Failures.Add($"beyond_range({rangeViolations}/{trials}, max {maxStop:F2} > {r.AllowedEndAnchorDist:F2})");
                if (disp && notDispersed > 0) r.Failures.Add($"not_dispersed({notDispersed}/{trials})");
                if (disp && pinDispersed > 0) r.Failures.Add($"end_inside_hitbox({pinDispersed}/{trials})");
                if (!disp && r.Dispersed > 0) r.Failures.Add($"nodisp_pinned_or_dispersed({r.Dispersed}/{trials})");

                r.Passed = r.Failures.Count == 0;
                Console.WriteLine($"  {(r.Passed ? "PASS" : "FAIL")} {cfgLabel,-8} {r.Anchor,-10} stop dist {minStop:F2}..{maxStop:F2} (want {hitbox:F2}..{r.AllowedEndAnchorDist:F2}, dispersed {r.Dispersed}/{trials})");
                if (!r.Passed)
                    Console.WriteLine($"       failures: {string.Join(", ", r.Failures)}");
                results.Add(r);
            }
        }

        setCfg(dispersionCfg);
        return results;
    }

    private static CaseResult RunCase(NavmeshQuery query, Scenario sc, AnchorCase anchorCase, bool flying, int trials)
    {
        var anchor = new ArrivalAnchorInfo(sc.Node, anchorCase.Hitbox, anchorCase.Kind);
        var ctx = new ArrivalCrowdContext(anchor, []);
        float pointAnchorDist = FlatDist(sc.FloorPoint, sc.Node);
        var from = flying ? sc.FlightStart : sc.GroundStart;

        var r = new CaseResult
        {
            Scenario = sc.Name,
            Anchor = anchorCase.Label,
            Mode = flying ? "flight" : "ground",
            Trials = trials,
            AllowedEndAnchorDist = pointAnchorDist + 0.15f + 0.05f,
        };

        // 1. Where would FollowPath stop? Dispersed/pinned results run to the end (destTolerance 0); otherwise it stops
        //    at the first point within `range` (3D) of the final waypoint. Checked with the anchor vs a no-anchor control.
        for (int i = 0; i < trials; ++i)
        {
            var res = Query(query, from, sc.FloorPoint, flying, sc.Range, ctx);
            if (res.Waypoints.Count == 0)
            {
                r.Failures.Add($"no_path(trial {i})");
                break;
            }
            if (res.TargetDispersed)
                r.Dispersed++;
            float d = FlatDist(StopPoint(res, sc.Range), sc.Node);
            r.MaxEndAnchorDist = MathF.Max(r.MaxEndAnchorDist, d);
            if (d > r.AllowedEndAnchorDist)
                r.BandViolations++;
        }
        if (r.BandViolations > 0)
            r.Failures.Add($"stop_beyond_point({r.BandViolations}/{r.Trials}, max {r.MaxEndAnchorDist:F2} > {r.AllowedEndAnchorDist:F2})");

        for (int i = 0; i < trials; ++i)
        {
            var res = Query(query, from, sc.FloorPoint, flying, sc.Range, null);
            if (res.Waypoints.Count == 0)
                continue;
            if (res.TargetDispersed)
                r.ControlDispersed++;
            float d = FlatDist(StopPoint(res, sc.Range), sc.Node);
            r.ControlMaxEndAnchorDist = MathF.Max(r.ControlMaxEndAnchorDist, d);
            if (d > r.AllowedEndAnchorDist)
                r.ControlFartherThanPoint++;
        }

        // 2. Repeat escalation: player parked where the dump left it, caller re-asks every 0.5s.
        var escalator = new MoveRequestEscalator(_ => anchor);
        var player = sc.StoppedAt;
        double t = 0;
        float standDist = MoveRequestEscalator.StandDistance(anchor);
        r.EscalationAllowedAnchorDist = standDist + 0.45f;
        const int maxRequests = 12;
        for (int req = 0; req < maxRequests; ++req, t += 0.5)
        {
            var d = escalator.Apply(t, player, followIdle: true, sc.FloorPoint, sc.Range);
            r.EscalationRequests = req + 1;
            r.EscalationLevel = d.Level;
            if (d.Level == 0)
                continue; // level 0 from where we stand is the dump's zero-length no-op

            var res = Query(query, player, d.Dest, flying, d.Range, ctx);
            if (res.Waypoints.Count == 0)
            {
                r.Failures.Add($"escalation_no_path(level {d.Level})");
                break;
            }
            player = res.Waypoints[^1].Position; // follow the path to its end (range 0 => no early stop)
            if (d.Level == 2 && !d.EscalatedNow)
                break; // already arrived at the level-2 target on a previous request
        }
        r.EscalationFinalAnchorDist = FlatDist(player, sc.Node);
        if (r.EscalationLevel < 2)
            r.Failures.Add($"escalation_stalled(level {r.EscalationLevel} after {r.EscalationRequests} requests)");
        if (r.EscalationFinalAnchorDist > r.EscalationAllowedAnchorDist)
            r.Failures.Add($"escalation_too_far({r.EscalationFinalAnchorDist:F2} > {r.EscalationAllowedAnchorDist:F2})");
        if (r.EscalationFinalAnchorDist < MathF.Min(standDist, pointAnchorDist) - 0.45f)
            r.Failures.Add($"escalation_into_hitbox({r.EscalationFinalAnchorDist:F2})");

        // 3. Escalator guards: a moving player or a changed destination must not escalate.
        var guard = new MoveRequestEscalator(_ => anchor);
        for (int i = 0; i < 6; ++i)
        {
            var d = guard.Apply(i * 0.5, sc.StoppedAt, followIdle: false, sc.FloorPoint, sc.Range);
            if (d.Level != 0) { r.Failures.Add("escalated_while_moving"); break; }
        }
        var guard2 = new MoveRequestEscalator(_ => anchor);
        for (int i = 0; i < 6; ++i)
        {
            var dest = sc.FloorPoint + new Vector3(i % 2 == 0 ? 0f : 3f, 0f, 0f);
            var d = guard2.Apply(i * 0.5, sc.StoppedAt, followIdle: true, dest, sc.Range);
            if (d.Level != 0) { r.Failures.Add("escalated_across_different_dests"); break; }
        }

        r.Passed = r.Failures.Count == 0;
        return r;
    }

    private static Vector3 StopPoint(in PathQueryResult res, float range)
    {
        var pts = res.Waypoints;
        var end = pts[^1].Position;
        if (res.TargetDispersed || range <= 0f || pts.Count == 1)
            return end;
        for (int i = 1; i < pts.Count; ++i)
        {
            var a = pts[i - 1].Position;
            var b = pts[i].Position;
            int steps = Math.Max(1, (int)MathF.Ceiling(Vector3.Distance(a, b) / 0.1f));
            for (int k = 0; k <= steps; ++k)
            {
                var p = Vector3.Lerp(a, b, k / (float)steps);
                if (Vector3.Distance(p, end) <= range)
                    return p;
            }
        }
        return end;
    }

    private static PathQueryResult Query(NavmeshQuery query, Vector3 from, Vector3 to, bool flying, float range, ArrivalCrowdContext? ctx)
        => flying
            ? query.PathfindVolumeWithMeta(from, to, useRaycast: true, useStringPulling: true, CancellationToken.None, avoidCenter: null, avoidRadius: 0f, range: range, crowdContext: ctx, crowdRetryLevel: 0, isMounted: true)
            : query.PathfindMeshWithMeta(from, to, useRaycast: true, useStringPulling: true, range, CancellationToken.None, crowdContext: ctx, crowdRetryLevel: 0, isMounted: true);

    private static void PrintCase(CaseResult r, bool verbose)
    {
        Console.WriteLine($"  {(r.Passed ? "PASS" : "FAIL")} {(r.Dispersion ? "disp" : "nodisp"),-6} {r.Anchor,-12} {r.Mode,-6} stop: max {r.MaxEndAnchorDist:F2} (limit {r.AllowedEndAnchorDist:F2}, dispersed-or-pinned {r.Dispersed}/{r.Trials})"
            + $" | no-anchor control: {r.ControlFartherThanPoint}/{r.Trials} farther, max {r.ControlMaxEndAnchorDist:F2}"
            + $" | escalation: level {r.EscalationLevel} after {r.EscalationRequests} req, end {r.EscalationFinalAnchorDist:F2} (limit {r.EscalationAllowedAnchorDist:F2})");
        if (!r.Passed)
            Console.WriteLine($"       failures: {string.Join(", ", r.Failures)}");
    }

    private static float FlatDist(Vector3 a, Vector3 b)
    {
        float dx = a.X - b.X;
        float dz = a.Z - b.Z;
        return MathF.Sqrt(dx * dx + dz * dz);
    }
}
