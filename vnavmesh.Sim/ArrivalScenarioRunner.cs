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
            }
        }
        finally
        {
            NavRuntime.GetOrganicConfig = origCfgProvider;
        }

        Console.WriteLine($"[arrival] {summary.Passed}/{summary.Cases} cases passed, {summary.Failed} failed, {summary.Skipped} skipped");
        return summary;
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
