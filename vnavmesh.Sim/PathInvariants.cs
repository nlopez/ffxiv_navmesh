using Navmesh;
using Navmesh.Movement;
using Navmesh.NavVolume;
using System;
using System.Collections.Generic;
using System.Numerics;

namespace vnavmesh.Sim;

public sealed class PathInvariantReport
{
    public bool Passed => Failures.Count == 0;
    public List<string> Failures { get; } = [];
    public List<string> Warnings { get; } = [];

    public double ElapsedMs { get; set; }
    public int WaypointCount { get; set; }
    public string Stage { get; set; } = "";
    public float EndDist3D { get; set; }
    public float EndDistXZ { get; set; }
    public float EndDeltaY { get; set; }
    public float MinFlightEsdf { get; set; } = float.NaN;
    public int LosBrokenSegments { get; set; }
    public int RawLosBrokenSegments { get; set; }
    public bool SmootherBrokeLos { get; set; }
    public bool SmootherDegradedEsdf { get; set; }
    public float FinalApproachAglAt3_5m { get; set; } = float.NaN;
    public float FinalSegmentClimbY { get; set; }
    public bool LandingOverUnwalkable { get; set; }
    public bool HasLandingTransition { get; set; }
}

public static class PathInvariants
{
    public static PathInvariantReport Evaluate(
        Navmesh.Navmesh mesh,
        NavmeshQuery query,
        Vector3 from,
        Vector3 to,
        bool flying,
        float range,
        List<Waypoint> waypoints,
        IReadOnlyList<Vector3>? rawPoints,
        bool reachedGoal,
        double elapsedMs,
        string stage)
    {
        var report = new PathInvariantReport
        {
            ElapsedMs = elapsedMs,
            WaypointCount = waypoints.Count,
            Stage = stage ?? "",
        };

        // Latency checks
        if (elapsedMs > 500.0)
            report.Failures.Add("LATENCY_HIGH");
        else if (elapsedMs > 200.0)
            report.Warnings.Add("LATENCY_WARN");

        // Basic reachability
        if (!reachedGoal || waypoints.Count == 0)
        {
            report.Failures.Add("NOT_REACHED");
            return report;
        }

        // Endpoint metrics
        var endPos = waypoints[^1].Position;
        report.EndDist3D = Vector3.Distance(endPos, to);
        report.EndDistXZ = FlatDist(endPos, to);
        report.EndDeltaY = endPos.Y - to.Y;

        if (range <= 0.1f && MathF.Abs(report.EndDeltaY) > 2.0f)
            report.Failures.Add("END_ELEVATION_MISMATCH");

        float maxEndDist = MathF.Max(range + 2.5f, 3.5f);
        if (report.EndDist3D > maxEndDist)
            report.Failures.Add("END_TOO_FAR");

        if (flying && mesh.Volume != null)
        {
            EvaluateFlightInvariants(mesh, query, from, to, waypoints, rawPoints, report);
        }

        return report;
    }

    private static void EvaluateFlightInvariants(
        Navmesh.Navmesh mesh,
        NavmeshQuery query,
        Vector3 from,
        Vector3 to,
        List<Waypoint> waypoints,
        IReadOnlyList<Vector3>? rawPoints,
        PathInvariantReport report)
    {
        var volume = mesh.Volume!;

        // Determine flight segment end index (inclusive)
        int landingIdx = -1;
        for (int i = 0; i < waypoints.Count; ++i)
        {
            if (waypoints[i].Type == Navmesh.Navmesh.AreaId.LandingTransition)
            {
                landingIdx = i;
                report.HasLandingTransition = true;
                break;
            }
        }
        int flightEndIdx = landingIdx >= 0 ? landingIdx : waypoints.Count - 1;

        // Build flight polyline points (include `from` only if sufficiently separated and in empty voxel)
        var flightPts = new List<Vector3>(flightEndIdx + 2);
        var portalJumpSegIndices = new HashSet<int>();
        var portalTriggerIndices = new HashSet<int>();
        var portalDestIndices = new HashSet<int>();
        var (fromVox, fromEmpty) = volume.FindLeafVoxel(from);
        if (Vector3.Distance(from, waypoints[0].Position) > 0.3f && fromVox != VoxelMap.InvalidVoxel && fromEmpty)
            flightPts.Add(from);
        for (int i = 0; i <= flightEndIdx; ++i)
        {
            if (i + 1 <= flightEndIdx
                && waypoints[i].Type == Navmesh.Navmesh.AreaId.PortalTransition
                && waypoints[i + 1].Type == Navmesh.Navmesh.AreaId.PortalDestination)
            {
                portalJumpSegIndices.Add(flightPts.Count);
                portalTriggerIndices.Add(flightPts.Count);
                portalDestIndices.Add(flightPts.Count + 1);
            }
            flightPts.Add(waypoints[i].Position);
        }

        var flightEndPos = flightPts[^1];

        // Compute ground start/goal flags once for LOS & approach checks
        var groundStart = query.FindNearestPointOnMesh(from, halfExtentXZ: 2.0f, halfExtentY: 2.0f, allowUnreachable: true);
        bool startIsGround = groundStart.HasValue && Vector3.Distance(groundStart.Value, from) <= 2.5f;
        bool endIsGround;
        if (report.HasLandingTransition)
        {
            endIsGround = true;
        }
        else
        {
            var groundGoal = query.FindNearestPointOnMesh(flightEndPos, halfExtentXZ: 2.0f, halfExtentY: 2.0f, allowUnreachable: true);
            endIsGround = groundGoal.HasValue && Vector3.Distance(groundGoal.Value, flightEndPos) <= 2.5f;
        }

        bool endIsSeafloorTarget = false;
        if (!endIsGround)
        {
            var (_, endVoxEmpty) = volume.FindLeafVoxel(flightEndPos);
            if (!endVoxEmpty)
            {
                for (float dy = 0.5f; dy <= 4.0f; dy += 0.5f)
                {
                    var (av, ae) = volume.FindLeafVoxel(new Vector3(flightEndPos.X, flightEndPos.Y + dy, flightEndPos.Z));
                    if (av != VoxelMap.InvalidVoxel && ae)
                    {
                        endIsSeafloorTarget = true;
                        break;
                    }
                }
            }
        }
        bool allowEndTrim = endIsGround || endIsSeafloorTarget;

        // Compute LOS and interior ESDF/solid checks on flight polyline
        var (brokenCount, minEsdf, hitSolidInterior) = EvaluatePolylineClearance(
            mesh, query, volume, flightPts, from, flightEndPos, startIsGround, allowEndTrim, recordCollision: true, portalJumpSegIndices, portalTriggerIndices, portalDestIndices);

        report.LosBrokenSegments = brokenCount;
        report.MinFlightEsdf = minEsdf;

        if (brokenCount > 0)
            report.Failures.Add("FLIGHT_LOS_BROKEN");

        if (hitSolidInterior)
            report.Failures.Add("FLIGHT_HIT_SOLID");

        if (!float.IsNaN(minEsdf))
        {
            if (minEsdf < 0.10f)
                report.Failures.Add("FLIGHT_LOW_ESDF");
            else if (minEsdf < 0.35f)
                report.Warnings.Add("FLIGHT_LOW_ESDF");
        }

        // Compare against rawPoints if provided
        if (rawPoints != null && rawPoints.Count >= 2)
        {
            IReadOnlyList<Vector3> rawFlightPts = rawPoints;
            if (report.HasLandingTransition)
            {
                int bestIdx = rawPoints.Count - 1;
                float bestDistSq = float.MaxValue;
                for (int i = 0; i < rawPoints.Count; ++i)
                {
                    float dSq = Vector3.DistanceSquared(rawPoints[i], flightEndPos);
                    if (dSq < bestDistSq)
                    {
                        bestDistSq = dSq;
                        bestIdx = i;
                    }
                }

                if (bestIdx >= 1 && bestIdx < rawPoints.Count - 1)
                {
                    var sliced = new List<Vector3>(bestIdx + 1);
                    for (int i = 0; i <= bestIdx; ++i)
                        sliced.Add(rawPoints[i]);
                    rawFlightPts = sliced;
                }
            }

            HashSet<int>? rawPortalJumps = null;
            HashSet<int>? rawPortalTriggers = null;
            HashSet<int>? rawPortalDests = null;
            if (portalJumpSegIndices.Count > 0)
            {
                rawPortalJumps = new HashSet<int>();
                rawPortalTriggers = new HashSet<int>();
                rawPortalDests = new HashSet<int>();
                foreach (int pIdx in portalJumpSegIndices)
                {
                    if (pIdx + 1 < flightPts.Count)
                    {
                        var trig = flightPts[pIdx];
                        var dst = flightPts[pIdx + 1];
                        for (int r = 0; r + 1 < rawFlightPts.Count; ++r)
                        {
                            if (Vector3.DistanceSquared(rawFlightPts[r], trig) < 0.01f
                                && Vector3.DistanceSquared(rawFlightPts[r + 1], dst) < 0.01f)
                            {
                                rawPortalJumps.Add(r);
                                rawPortalTriggers.Add(r);
                                rawPortalDests.Add(r + 1);
                                break;
                            }
                        }
                    }
                }
            }

            var (rawBroken, rawMinEsdf, _) = EvaluatePolylineClearance(
                mesh, query, volume, rawFlightPts, from, flightEndPos, startIsGround, allowEndTrim, recordCollision: false, rawPortalJumps, rawPortalTriggers, rawPortalDests);
            report.RawLosBrokenSegments = rawBroken;

            bool smoothBrokeLos = rawBroken == 0 && brokenCount > 0;
            bool smoothDegradedEsdf = !float.IsNaN(rawMinEsdf)
                && !float.IsNaN(minEsdf)
                && rawMinEsdf >= 0.45f
                && minEsdf < 0.20f;

            report.SmootherBrokeLos = smoothBrokeLos;
            report.SmootherDegradedEsdf = smoothDegradedEsdf;

            if (smoothBrokeLos || smoothDegradedEsdf)
                report.Failures.Add("SMOOTHER_BROKE_CLEARANCE");
        }

        // Ground-goal checks (final segment climb, approach AGL at 3.5m, floor walkability)
        if (endIsGround)
        {
            if (flightPts.Count >= 2)
            {
                var lastA = flightPts[^2];
                var lastB = flightPts[^1];
                float dy = lastB.Y - lastA.Y;
                report.FinalSegmentClimbY = dy;
                if (dy > 1.8f)
                    report.Failures.Add("FINAL_SEG_CLIMB");
            }

            // Evaluate position along flight path at 3.5m horizontal distance before landing
            var landingPos = flightPts[^1];
            if (TrySampleBackByHorizontalDist(flightPts, 3.5f, out var approach35))
            {
                var floorAt35 = query.FindPointOnFloor(approach35, halfExtentXZ: 2.0f, allowUnreachable: true)
                    ?? query.FindNearestPointOnMesh(approach35, halfExtentXZ: 2.0f, halfExtentY: 6.0f, allowUnreachable: true);
                if (floorAt35.HasValue)
                {
                    float agl = approach35.Y - floorAt35.Value.Y;
                    report.FinalApproachAglAt3_5m = agl;
                    if (agl > 2.5f && !report.HasLandingTransition)
                        report.Warnings.Add("HIGH_APPROACH_AGL");
                }
            }

            // Check walkable floor under landing point and approach at 2.0m before landing
            bool landingHasFloor = HasWalkableFloorWithin(query, landingPos, 2.5f);
            bool approach2HasFloor = true;
            if (TrySampleBackByHorizontalDist(flightPts, 2.0f, out var approach20))
                approach2HasFloor = HasWalkableFloorWithin(query, approach20, 2.5f);

            if (!landingHasFloor || !approach2HasFloor)
            {
                report.LandingOverUnwalkable = true;
                report.Warnings.Add("UNLANDABLE_APPROACH");
            }
        }
    }

    private static bool HasWalkableFloorWithin(NavmeshQuery query, Vector3 pos, float maxVertDist)
    {
        var floor = query.FindNearestPointOnMesh(pos, halfExtentXZ: 1.5f, halfExtentY: maxVertDist, allowUnreachable: true);
        return floor.HasValue && MathF.Abs(floor.Value.Y - pos.Y) <= maxVertDist;
    }

    private static (int BrokenSegments, float MinEsdf, bool HitSolidInterior) EvaluatePolylineClearance(
        Navmesh.Navmesh mesh,
        NavmeshQuery query,
        VoxelMap volume,
        IReadOnlyList<Vector3> pts,
        Vector3 globalStart,
        Vector3 globalEnd,
        bool startIsGround,
        bool endIsGround,
        bool recordCollision,
        HashSet<int>? portalJumpSegIndices = null,
        HashSet<int>? portalTriggerIndices = null,
        HashSet<int>? portalDestIndices = null)
    {
        int broken = 0;
        float minEsdf = float.NaN;
        bool hitSolid = false;
        var esdf = mesh.Esdf;

        for (int i = 0; i + 1 < pts.Count; ++i)
        {
            if (portalJumpSegIndices != null && portalJumpSegIndices.Contains(i))
                continue;

            var a = pts[i];
            var b = pts[i + 1];
            float segLen = Vector3.Distance(a, b);
            if (segLen < 1e-3f)
                continue;

            bool aIsPortalDest = portalDestIndices != null && portalDestIndices.Contains(i);
            bool bIsPortalTrigger = portalTriggerIndices != null && portalTriggerIndices.Contains(i + 1);

            // LOS check (skip first/last 0.6m when endpoint is within 2.2m of a walkable ground start/end)
            if (!CheckSegmentLos(query, volume, a, b, globalStart, globalEnd, startIsGround, endIsGround, aIsPortalDest, bIsPortalTrigger))
                broken++;

            // Dense 0.5m sampling for ESDF & interior solid voxels
            int steps = Math.Max(1, (int)MathF.Ceiling(segLen / 0.5f));
            for (int s = 0; s <= steps; ++s)
            {
                float t = s / (float)steps;
                var p = Vector3.Lerp(a, b, t);

                float dStart = Vector3.Distance(p, globalStart);
                float dEnd = Vector3.Distance(p, globalEnd);
                if (dStart <= 2.5f || dEnd <= 2.5f)
                    continue;
                if (bIsPortalTrigger && Vector3.Distance(p, b) <= 4.0f)
                    continue;
                if (aIsPortalDest && Vector3.Distance(p, a) <= 2.5f)
                    continue;

                bool hasLocalFloor = false;
                Vector3? localFloor = null;
                Vector3? GetLocalFloor()
                {
                    if (!hasLocalFloor)
                    {
                        localFloor = query.FindPointOnFloor(p, halfExtentXZ: 1.0f, allowUnreachable: true);
                        hasLocalFloor = true;
                    }
                    return localFloor;
                }

                if (esdf != null && esdf.Has3D && esdf.Sample3DDistance(p, out float d))
                {
                    bool checkAirborne = d >= 0.50f;
                    if (!checkAirborne)
                    {
                        var lf = GetLocalFloor();
                        checkAirborne = !lf.HasValue || p.Y - lf.Value.Y > 2.2f;
                    }

                    if (checkAirborne && (float.IsNaN(minEsdf) || d < minEsdf))
                        minEsdf = d;
                }

                if (recordCollision && !hitSolid)
                {
                    var (vox, empty) = volume.FindLeafVoxel(p);
                    if (vox != VoxelMap.InvalidVoxel && !empty)
                    {
                        var lf = GetLocalFloor();
                        bool skimmingGroundVoxel = lf.HasValue && p.Y - lf.Value.Y <= 2.15f;
                        if (!skimmingGroundVoxel)
                            hitSolid = true;
                    }
                }
            }
        }

        return (broken, minEsdf, hitSolid);
    }

    private static bool CheckSegmentLos(
        NavmeshQuery query,
        VoxelMap volume,
        Vector3 a,
        Vector3 b,
        Vector3 globalStart,
        Vector3 globalEnd,
        bool startIsGround,
        bool endIsGround,
        bool aIsPortalDest = false,
        bool bIsPortalTrigger = false)
    {
        var dir = b - a;
        float len = dir.Length();
        if (len < 1e-3f)
            return true;
        var unit = dir / len;

        Vector3 pa = a;
        Vector3 pb = b;

        bool aNearGroundEnd = aIsPortalDest
            || (startIsGround && Vector3.Distance(a, globalStart) <= 2.2f)
            || (endIsGround && Vector3.Distance(a, globalEnd) <= 2.2f);
        bool bNearGroundEnd = bIsPortalTrigger
            || (startIsGround && Vector3.Distance(b, globalStart) <= 2.2f)
            || (endIsGround && Vector3.Distance(b, globalEnd) <= 2.2f);

        var (va, ea) = volume.FindLeafVoxel(pa);
        if (aNearGroundEnd && (va == VoxelMap.InvalidVoxel || !ea))
        {
            if (!TryTrimGroundEndpoint(query, volume, a, unit, len, ref pa, ref va, ref ea, allowExtendedWalkableTrim: false))
                return false;
            if (va == VoxelMap.InvalidVoxel || !ea)
                return true;
        }

        var (vb, eb) = volume.FindLeafVoxel(pb);
        if (bNearGroundEnd && (vb == VoxelMap.InvalidVoxel || !eb))
        {
            if (!TryTrimGroundEndpoint(query, volume, b, -unit, len, ref pb, ref vb, ref eb, allowExtendedWalkableTrim: true, baseMaxTrim: bIsPortalTrigger ? 4.0f : 3.5f))
                return false;
            if (vb == VoxelMap.InvalidVoxel || !eb)
                return true;
        }

        if (Vector3.Dot(pb - pa, unit) <= 0.1f)
            return true;

        // If adjusted interior endpoint is still solid/invalid, it's broken
        if (va == VoxelMap.InvalidVoxel || !ea || vb == VoxelMap.InvalidVoxel || !eb)
            return false;

        return VoxelSearch.LineOfSight(volume, va, vb, pa, pb);
    }

    private static bool TryTrimGroundEndpoint(
        NavmeshQuery query,
        VoxelMap volume,
        Vector3 endpoint,
        Vector3 inwardUnit,
        float len,
        ref Vector3 p,
        ref ulong vox,
        ref bool empty,
        bool allowExtendedWalkableTrim,
        float baseMaxTrim = 3.5f)
    {
        float maxTrim = MathF.Min(len - 0.25f, baseMaxTrim);
        for (float d = 0.5f; d <= maxTrim; d += 0.5f)
        {
            p = endpoint + inwardUnit * d;
            (vox, empty) = volume.FindLeafVoxel(p);
            if (vox != VoxelMap.InvalidVoxel && empty)
                return true;
        }

        if (len <= baseMaxTrim)
            return true;

        if (!allowExtendedWalkableTrim)
            return false;

        bool stayedOverWalkableGround = true;
        bool checkedExt = false;
        float extMaxTrim = MathF.Min(len - 0.25f, 7.5f);
        for (float d = baseMaxTrim + 0.5f; d <= extMaxTrim; d += 0.5f)
        {
            checkedExt = true;
            p = endpoint + inwardUnit * d;
            if (!IsSkimmingWalkableGround(query, p))
            {
                stayedOverWalkableGround = false;
                break;
            }
            (vox, empty) = volume.FindLeafVoxel(p);
            if (vox != VoxelMap.InvalidVoxel && empty)
                return true;
        }

        return stayedOverWalkableGround && len <= 7.5f && (checkedExt || IsSkimmingWalkableGround(query, p));
    }

    private static bool IsSkimmingWalkableGround(NavmeshQuery query, Vector3 p)
    {
        var lf = query.FindPointOnFloor(new Vector3(p.X, p.Y + 0.5f, p.Z), halfExtentXZ: 1.0f, allowUnreachable: true);
        return lf.HasValue && p.Y - lf.Value.Y <= 2.15f && p.Y - lf.Value.Y >= -0.35f;
    }

    private static bool TrySampleBackByHorizontalDist(List<Vector3> pts, float targetHorizDist, out Vector3 sample)
    {
        sample = default;
        if (pts.Count < 2)
            return false;

        float accum = 0f;
        for (int i = pts.Count - 1; i >= 1; --i)
        {
            var cur = pts[i];
            var prev = pts[i - 1];
            float segXZ = FlatDist(cur, prev);
            if (segXZ < 1e-4f)
                continue;

            if (accum + segXZ >= targetHorizDist)
            {
                float remain = targetHorizDist - accum;
                float t = Math.Clamp(remain / segXZ, 0f, 1f);
                sample = Vector3.Lerp(cur, prev, t);
                return true;
            }
            accum += segXZ;
        }

        return false;
    }

    private static float FlatDist(Vector3 a, Vector3 b)
    {
        float dx = a.X - b.X;
        float dz = a.Z - b.Z;
        return MathF.Sqrt(dx * dx + dz * dz);
    }
}
