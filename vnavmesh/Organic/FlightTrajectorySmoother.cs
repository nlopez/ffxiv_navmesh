using Navmesh.NavVolume;
using System;
using System.Collections.Generic;
using System.Numerics;

namespace Navmesh.Organic;

public static class FlightTrajectorySmoother
{
    private const float MinBankRadius = 7.0f;
    private const float MaxPitchAccelPerNode = 0.14f; // ~8 deg per node transition
    private const float MinApproachEsdfClearance = 1.35f;

    public static List<Vector3> Smooth(
        VoxelMap volume,
        List<Vector3> rawPoints,
        in OrganicConfigSnapshot cfg,
        Vector3? avoidCenter = null,
        float avoidRadius = 0f,
        Gpu.EsdfField? esdf = null,
        ulong startVoxel = VoxelMap.InvalidVoxel,
        ulong endVoxel = VoxelMap.InvalidVoxel,
        float? goalFloorY = null,
        Func<Vector3, float, bool>? isWalkableLandingFloor = null,
        float? diveCeilingY = null)
    {
        if (rawPoints.Count <= 1 || !cfg.EnableFlightSmoothing)
            return rawPoints;

        var startAnchor = ResolveEndpointAnchor(volume, rawPoints[0], startVoxel);
        var endAnchor = ResolveEndpointAnchor(volume, rawPoints[^1], endVoxel);

        var pts = new List<Vector3>(rawPoints.Count * 2);
        pts.Add(rawPoints[0]);
        for (int i = 1; i < rawPoints.Count; ++i)
        {
            if (Vector3.DistanceSquared(pts[^1], rawPoints[i]) > 0.25f)
            {
                pts.Add(rawPoints[i]);
            }
            else if (i + 1 < rawPoints.Count)
            {
                var prevCheck = pts.Count == 1 ? startAnchor : pts[^1];
                var nextCheck = i + 1 == rawPoints.Count - 1 ? endAnchor : rawPoints[i + 1];
                if (!HasClearLine(volume, prevCheck, nextCheck, avoidCenter, avoidRadius))
                    pts.Add(rawPoints[i]);
            }
            else if (pts.Count > 1)
            {
                var prevCheck = pts.Count == 2 ? startAnchor : pts[^2];
                if (!HasClearLine(volume, prevCheck, endAnchor, avoidCenter, avoidRadius))
                    pts.Add(rawPoints[i]);
            }
        }

        if (pts.Count < 2)
            return rawPoints;

        float startDownClear = ProbeDownwardClearance(volume, pts[0], 6f);
        bool startIsGround = startDownClear <= 2.5f;
        float endDownClear = ProbeDownwardClearance(volume, pts[^1], 6f);
        bool goalIsGround = goalFloorY.HasValue || endDownClear <= 2.5f;
        float floorY = goalFloorY ?? (pts[^1].Y - endDownClear);
        float endD2 = (esdf != null && esdf.Has2D && esdf.Sample2D(pts[^1], out float sampledEndD2, out _)) ? sampledEndD2 : 1.0f;
        float? maxUnderwaterY = diveCeilingY.HasValue && pts[0].Y < diveCeilingY.Value - 1.0f && pts[^1].Y < diveCeilingY.Value - 1.0f
            ? diveCeilingY.Value - 2.5f
            : null;

        // If A* collapsed to 2 endpoints over a long distance, seed a gentle liftoff-cruise-flare arc when unobstructed
        if (pts.Count == 2 && cfg.EnableAnisotropicFlight)
        {
            float distXZ = FlatDist(pts[0], pts[1]);
            if (distXZ > 28f)
                TryInsertCruiseArc(volume, pts, cfg.FlightCruiseClearance, startAnchor, endAnchor, avoidCenter, avoidRadius, maxUnderwaterY);
        }

        if (pts.Count == 2 && cfg.EnableEsdfWallRepulsion && esdf != null && esdf.Has3D)
        {
            var mid = 0.5f * (pts[0] + pts[1]);
            if (esdf.Sample3DDistance(mid, out float midD) && midD < cfg.EsdfFlightRepulsionRadius
                && IsEmpty(volume, mid)
                && HasClearLine(volume, startAnchor, mid, avoidCenter, avoidRadius)
                && HasClearLine(volume, mid, endAnchor, avoidCenter, avoidRadius))
            {
                pts.Insert(1, mid);
            }
        }

        if (goalIsGround && pts.Count >= 2)
            TryInsertLandingApproach(volume, esdf, pts, startIsGround, startAnchor, endAnchor, avoidCenter, avoidRadius, floorY, endD2, isWalkableLandingFloor);

        if (pts.Count < 3)
        {
            if (goalIsGround && pts.Count >= 2)
                TryDetourFinalApproachGroundObstacle(volume, esdf, pts, startIsGround, startAnchor, endAnchor, avoidCenter, avoidRadius, floorY, endD2, isWalkableLandingFloor);
            return VerifyAndRepairSmoothedPath(volume, esdf, rawPoints, pts, startAnchor, endAnchor, startIsGround, goalIsGround, avoidCenter, avoidRadius, floorY, endD2, isWalkableLandingFloor);
        }

        // Subdivide sharp corners with pre- and post-corner bevels so banked arcs have room to curve
        var work = SubdivideCorners(volume, pts, startAnchor, endAnchor, avoidCenter, avoidRadius);

        for (int pass = 0; pass < 5; ++pass)
        {
            ApplyBankedTurnPass(volume, esdf, work, startIsGround, goalIsGround, startAnchor, endAnchor, avoidCenter, avoidRadius, floorY, endD2, isWalkableLandingFloor, maxUnderwaterY);
            ApplyPitchFlarePass(volume, esdf, work, startIsGround, goalIsGround, startAnchor, endAnchor, avoidCenter, avoidRadius, floorY, endD2, isWalkableLandingFloor, maxUnderwaterY);
            ApplyHeadroomClearancePass(volume, esdf, work, startIsGround, goalIsGround, startAnchor, endAnchor, avoidCenter, avoidRadius, floorY, endD2, isWalkableLandingFloor, maxUnderwaterY);
            if (cfg.EnableEsdfWallRepulsion && esdf != null && esdf.Has3D)
                ApplyEsdfRepulsionPass(volume, esdf, work, cfg, startIsGround, goalIsGround, startAnchor, endAnchor, avoidCenter, avoidRadius, floorY, endD2, isWalkableLandingFloor, maxUnderwaterY);
        }

        if (goalIsGround && esdf != null && esdf.Has3D && work.Count >= 2)
            TryDetourFinalSegmentObstacle(volume, esdf, work, startIsGround, startAnchor, endAnchor, avoidCenter, avoidRadius);

        if (goalIsGround && work.Count >= 2)
            TryDetourFinalApproachGroundObstacle(volume, esdf, work, startIsGround, startAnchor, endAnchor, avoidCenter, avoidRadius, floorY, endD2, isWalkableLandingFloor);

        // Light collinear cleanup preserving curves and flare points
        var cleaned = new List<Vector3>(work.Count) { work[0] };
        for (int i = 1; i < work.Count - 1; ++i)
        {
            var prev = cleaned[^1];
            var cur = work[i];
            var next = work[i + 1];

            var prevCheck = cleaned.Count == 1 ? startAnchor : prev;
            var nextCheck = i + 1 == work.Count - 1 ? endAnchor : next;
            bool? preservesFlightClear = null;
            bool PreservesFlightClear() => preservesFlightClear ??=
                HasFlightClearLine(volume, prevCheck, cur, avoidCenter, avoidRadius)
                && HasFlightClearLine(volume, cur, nextCheck, avoidCenter, avoidRadius)
                && !HasFlightClearLine(volume, prevCheck, nextCheck, avoidCenter, avoidRadius);

            if (Vector3.DistanceSquared(prev, cur) < 1.0f
                && HasClearLine(volume, prevCheck, nextCheck, avoidCenter, avoidRadius)
                && !PreservesFlightClear())
                continue;

            if (goalIsGround && FlatDist(cur, work[^1]) < 8.0f
                && cur.Y > MathF.Max(prev.Y, nextCheck.Y) + 0.30f
                && HasClearLine(volume, prevCheck, nextCheck, avoidCenter, avoidRadius)
                && HasSafeApproachClearance(esdf, prevCheck, nextCheck, work[0], startIsGround, work[^1], goalIsGround)
                && !PreservesFlightClear()
                && (!HasLowApproachLandingObstacle(volume, esdf, prev, next, work[^1], floorY, endD2, isWalkableLandingFloor, out _)
                    || HasLowApproachLandingObstacle(volume, esdf, prev, cur, work[^1], floorY, endD2, isWalkableLandingFloor, out _)
                    || HasLowApproachLandingObstacle(volume, esdf, cur, next, work[^1], floorY, endD2, isWalkableLandingFloor, out _)))
            {
                continue;
            }

            var ac = next - prev;
            float lenSq = ac.LengthSquared();
            if (lenSq > 1e-4f)
            {
                float t = Math.Clamp(Vector3.Dot(cur - prev, ac) / lenSq, 0f, 1f);
                var proj = prev + t * ac;
                if (Vector3.DistanceSquared(cur, proj) < 0.15f * 0.15f && HasClearLine(volume, prevCheck, nextCheck, avoidCenter, avoidRadius))
                {
                    bool preserveEsdf = cfg.EnableEsdfWallRepulsion && esdf != null && esdf.Has3D
                        && esdf.Sample3DDistance(cur, out float curD)
                        && curD < cfg.EsdfFlightRepulsionRadius
                        && esdf.Sample3DDistance(proj, out float projD)
                        && curD - projD > 0.25f;
                    bool preserveLanding = goalIsGround
                        && HasLowApproachLandingObstacle(volume, esdf, prev, next, work[^1], floorY, endD2, isWalkableLandingFloor, out _)
                        && !HasLowApproachLandingObstacle(volume, esdf, prev, cur, work[^1], floorY, endD2, isWalkableLandingFloor, out _)
                        && !HasLowApproachLandingObstacle(volume, esdf, cur, next, work[^1], floorY, endD2, isWalkableLandingFloor, out _);
                    if (!preserveEsdf && !preserveLanding && !PreservesFlightClear())
                        continue;
                }
            }

            cleaned.Add(cur);
        }
        cleaned.Add(work[^1]);
        return VerifyAndRepairSmoothedPath(volume, esdf, rawPoints, cleaned, startAnchor, endAnchor, startIsGround, goalIsGround, avoidCenter, avoidRadius, floorY, endD2, isWalkableLandingFloor);
    }

    private static void TryInsertCruiseArc(
        VoxelMap volume,
        List<Vector3> pts,
        float cruiseClearance,
        Vector3 startAnchor,
        Vector3 endAnchor,
        Vector3? avoidCenter,
        float avoidRadius,
        float? maxUnderwaterY)
    {
        var a = pts[0];
        var b = pts[1];
        float cruiseY = MathF.Max(a.Y, b.Y) + MathF.Min(cruiseClearance * 0.5f, 10f);
        if (maxUnderwaterY.HasValue)
        {
            cruiseY = MathF.Min(cruiseY, maxUnderwaterY.Value);
            if (cruiseY <= MathF.Max(a.Y, b.Y) + 1.0f)
                return;
        }
        float t2 = MathF.Min(0.75f, MathF.Max(0.50f, 1f - 20f / MathF.Max(1f, FlatDist(a, b))));
        var p1 = new Vector3(a.X + (b.X - a.X) * 0.20f, cruiseY, a.Z + (b.Z - a.Z) * 0.20f);
        var p2 = new Vector3(a.X + (b.X - a.X) * t2, cruiseY, a.Z + (b.Z - a.Z) * t2);

        if (IsEmpty(volume, p1) && IsEmpty(volume, p2)
            && HasFlightClearLine(volume, startAnchor, p1, avoidCenter, avoidRadius)
            && HasFlightClearLine(volume, p1, p2, avoidCenter, avoidRadius)
            && HasFlightClearLine(volume, p2, endAnchor, avoidCenter, avoidRadius))
        {
            pts.Insert(1, p1);
            pts.Insert(2, p2);
        }
    }

    private static List<Vector3> SubdivideCorners(
        VoxelMap volume,
        List<Vector3> pts,
        Vector3 startAnchor,
        Vector3 endAnchor,
        Vector3? avoidCenter,
        float avoidRadius)
    {
        var outPts = new List<Vector3>(pts.Count * 2) { pts[0] };
        for (int i = 1; i < pts.Count - 1; ++i)
        {
            var prev = pts[i - 1];
            var cur = pts[i];
            var next = pts[i + 1];

            var d1 = cur - prev;
            var d2 = next - cur;
            float l1 = d1.Length();
            float l2 = d2.Length();

            if (l1 > 4f && l2 > 4f)
            {
                float dot = Vector3.Dot(d1 / l1, d2 / l2);
                if (dot < 0.96f)
                {
                    float offset1 = MathF.Min(6.0f, l1 * 0.35f);
                    float offset2 = MathF.Min(6.0f, l2 * 0.35f);
                    var p1 = cur - (d1 / l1) * offset1;
                    var p2 = cur + (d2 / l2) * offset2;

                    var prevCheck = i - 1 == 0 ? startAnchor : prev;
                    var nextCheck = i + 1 == pts.Count - 1 ? endAnchor : next;

                    if (IsEmpty(volume, p1) && IsEmpty(volume, p2)
                        && HasClearLine(volume, prevCheck, p1, avoidCenter, avoidRadius)
                        && HasClearLine(volume, p1, cur, avoidCenter, avoidRadius)
                        && HasClearLine(volume, cur, p2, avoidCenter, avoidRadius)
                        && HasClearLine(volume, p1, p2, avoidCenter, avoidRadius)
                        && HasClearLine(volume, p2, nextCheck, avoidCenter, avoidRadius))
                    {
                        bool origFlightClear = HasFlightClearLine(volume, prevCheck, cur, avoidCenter, avoidRadius)
                            && HasFlightClearLine(volume, cur, nextCheck, avoidCenter, avoidRadius);
                        if (!origFlightClear
                            || (HasFlightClearLine(volume, prevCheck, p1, avoidCenter, avoidRadius)
                                && HasFlightClearLine(volume, p1, p2, avoidCenter, avoidRadius)
                                && HasFlightClearLine(volume, p2, nextCheck, avoidCenter, avoidRadius)))
                        {
                            outPts.Add(p1);
                            outPts.Add(cur);
                            outPts.Add(p2);
                            continue;
                        }
                    }
                }
            }

            outPts.Add(cur);
        }
        outPts.Add(pts[^1]);
        return outPts;
    }

    private static void ApplyBankedTurnPass(VoxelMap volume, Gpu.EsdfField? esdf, List<Vector3> pts, bool startIsGround, bool goalIsGround, Vector3 startAnchor, Vector3 endAnchor, Vector3? avoidCenter, float avoidRadius, float floorY, float endD2, Func<Vector3, float, bool>? isWalkableLandingFloor, float? maxUnderwaterY)
    {
        var startPos = pts[0];
        for (int i = 1; i < pts.Count - 1; ++i)
        {
            var prev = pts[i - 1];
            var cur = pts[i];
            var next = pts[i + 1];

            var v1 = new Vector2(cur.X - prev.X, cur.Z - prev.Z);
            var v2 = new Vector2(next.X - cur.X, next.Z - cur.Z);
            float l1 = v1.Length();
            float l2 = v2.Length();
            if (l1 < 0.5f || l2 < 0.5f)
            {
                if (Vector3.Distance(prev, cur) >= 0.5f && Vector3.Distance(cur, next) >= 0.5f)
                {
                    var verticalTarget = 0.25f * prev + 0.50f * cur + 0.25f * next;
                    var verticalDesired = Vector3.Lerp(cur, verticalTarget, 0.65f);
                    TryMovePoint(volume, esdf, pts, i, verticalDesired, startPos, startIsGround, goalIsGround, startAnchor, endAnchor, avoidCenter, avoidRadius, floorY, endD2, isWalkableLandingFloor, maxUnderwaterY);
                }
                continue;
            }

            float cosTheta = Math.Clamp(Vector2.Dot(v1, v2) / (l1 * l2), -1f, 1f);
            float turnAngle = MathF.Acos(cosTheta);
            float minChord = MathF.Min(l1, l2);
            float estRadius = turnAngle > 0.05f ? minChord / MathF.Tan(turnAngle * 0.5f) : float.MaxValue;

            if (estRadius >= MinBankRadius && turnAngle < 0.35f)
                continue;

            // Pull toward quadratic Bezier midpoint to enforce smooth banked arc
            var bezierTarget = 0.25f * prev + 0.50f * cur + 0.25f * next;
            float blend = Math.Clamp(turnAngle / MathF.PI, 0.25f, 0.75f);
            var desired = Vector3.Lerp(cur, bezierTarget, blend);

            TryMovePoint(volume, esdf, pts, i, desired, startPos, startIsGround, goalIsGround, startAnchor, endAnchor, avoidCenter, avoidRadius, floorY, endD2, isWalkableLandingFloor, maxUnderwaterY);
        }
    }

    private static void ApplyPitchFlarePass(VoxelMap volume, Gpu.EsdfField? esdf, List<Vector3> pts, bool startIsGround, bool goalIsGround, Vector3 startAnchor, Vector3 endAnchor, Vector3? avoidCenter, float avoidRadius, float floorY, float endD2, Func<Vector3, float, bool>? isWalkableLandingFloor, float? maxUnderwaterY)
    {
        var startPos = pts[0];
        var endPos = pts[^1];
        for (int i = 1; i < pts.Count - 1; ++i)
        {
            var prev = pts[i - 1];
            var cur = pts[i];
            var next = pts[i + 1];

            float d1 = MathF.Max(0.5f, FlatDist(prev, cur));
            float d2 = MathF.Max(0.5f, FlatDist(cur, next));

            float pitch1 = MathF.Atan2(cur.Y - prev.Y, d1);
            float pitch2 = MathF.Atan2(next.Y - cur.Y, d2);
            float deltaPitch = pitch2 - pitch1;

            float targetY = (prev.Y * d2 + next.Y * d1) / (d1 + d2);

            // Pull down gently toward an ESDF-safe pre-touchdown glide envelope inside the final 22 yalms
            float distToEndXZ = FlatDist(cur, endPos);
            float glideY = endPos.Y + MathF.Max(1.40f, distToEndXZ * 0.28f);
            if (goalIsGround && distToEndXZ < 22f && cur.Y > glideY)
            {
                if (IsOverLandingObstacleColumn(volume, esdf, cur, endPos, floorY, endD2, isWalkableLandingFloor, out _))
                    glideY = MathF.Max(glideY, endPos.Y + 2.65f);
                targetY = MathF.Min(targetY, glideY);
            }

            if (MathF.Abs(deltaPitch) > MaxPitchAccelPerNode || (goalIsGround && distToEndXZ < 22f && cur.Y > glideY))
            {
                var desired = new Vector3(cur.X, MathHelperLerp(cur.Y, targetY, 0.45f), cur.Z);
                TryMovePoint(volume, esdf, pts, i, desired, startPos, startIsGround, goalIsGround, startAnchor, endAnchor, avoidCenter, avoidRadius, floorY, endD2, isWalkableLandingFloor, maxUnderwaterY);
            }
        }
    }

    private static void ApplyHeadroomClearancePass(
        VoxelMap volume,
        Gpu.EsdfField? esdf,
        List<Vector3> pts,
        bool startIsGround,
        bool goalIsGround,
        Vector3 startAnchor,
        Vector3 endAnchor,
        Vector3? avoidCenter,
        float avoidRadius,
        float floorY,
        float endD2,
        Func<Vector3, float, bool>? isWalkableLandingFloor,
        float? maxUnderwaterY)
    {
        var startPos = pts[0];
        for (int i = 1; i < pts.Count - 1; ++i)
        {
            var cur = pts[i];
            float upClear = VoxelSearch.ProbeUpwardClearance(volume, cur, VoxelSearch.DefaultFlightHeadroom + 0.25f);
            if (upClear >= VoxelSearch.DefaultFlightHeadroom)
                continue;

            float drop = MathF.Min(2.0f, (VoxelSearch.DefaultFlightHeadroom + 0.15f) - upClear);
            float downClear = ProbeDownwardClearance(volume, cur, drop + 1.0f);
            float maxDrop = downClear - 0.25f;
            if (maxDrop <= 0.05f)
                continue;

            float actualDrop = MathF.Min(drop, maxDrop);
            var desired = new Vector3(cur.X, cur.Y - actualDrop, cur.Z);
            TryMovePoint(volume, esdf, pts, i, desired, startPos, startIsGround, goalIsGround, startAnchor, endAnchor, avoidCenter, avoidRadius, floorY, endD2, isWalkableLandingFloor, maxUnderwaterY);
        }
    }

    private static void ApplyEsdfRepulsionPass(
        VoxelMap volume,
        Gpu.EsdfField esdf,
        List<Vector3> pts,
        in OrganicConfigSnapshot cfg,
        bool startIsGround,
        bool goalIsGround,
        Vector3 startAnchor,
        Vector3 endAnchor,
        Vector3? avoidCenter,
        float avoidRadius,
        float floorY,
        float endD2,
        Func<Vector3, float, bool>? isWalkableLandingFloor,
        float? maxUnderwaterY)
    {
        var startPos = pts[0];
        var endPos = pts[^1];
        float radius = cfg.EsdfFlightRepulsionRadius;
        float weight = cfg.EsdfFlightRepulsionWeight;
        if (radius <= 0.1f || weight <= 0f)
            return;

        for (int i = 1; i < pts.Count - 1; ++i)
        {
            var cur = pts[i];
            float startFade = Math.Clamp((Vector3.Distance(cur, startPos) - 2.5f) / 5.0f, 0f, 1f);
            float goalDistXZ = FlatDist(cur, endPos);
            float vertGoalFade = goalIsGround
                ? Math.Clamp((goalDistXZ - 10f) / 14f, 0f, 1f)
                : Math.Clamp((Vector3.Distance(cur, endPos) - 2.5f) / 5.0f, 0f, 1f);
            float horizGoalFade = goalIsGround
                ? Math.Clamp((goalDistXZ - 2.0f) / 4.0f, 0f, 1f)
                : vertGoalFade;
            float endFade = MathF.Min(startFade, horizGoalFade);
            if (endFade <= 0f)
                continue;

            float effectiveRadius = goalIsGround && goalDistXZ < 10f ? MathF.Min(radius, 3.0f) : radius;
            if (!esdf.Sample3D(cur, out float dist, out var grad) || dist >= effectiveRadius || grad == Vector3.Zero)
                continue;

            if (goalIsGround && goalDistXZ < 28f && grad.Y > 0f)
            {
                grad.Y *= vertGoalFade;
                if (grad.LengthSquared() < 1e-6f)
                    continue;
            }

            if (grad.Y > 0f && !VoxelSearch.HasFlightHeadroom(volume, cur))
            {
                grad.Y = 0f;
                if (grad.LengthSquared() < 1e-6f)
                    continue;
            }

            float u = 1f - dist / effectiveRadius;
            float pushMag = MathF.Min(1.5f, weight * u * u) * endFade;
            TryMovePoint(volume, esdf, pts, i, cur + grad * pushMag, startPos, startIsGround, goalIsGround, startAnchor, endAnchor, avoidCenter, avoidRadius, floorY, endD2, isWalkableLandingFloor, maxUnderwaterY);
        }
    }

    private static void TryInsertLandingApproach(
        VoxelMap volume,
        Gpu.EsdfField? esdf,
        List<Vector3> pts,
        bool startIsGround,
        Vector3 startAnchor,
        Vector3 endAnchor,
        Vector3? avoidCenter,
        float avoidRadius,
        float floorY,
        float endD2,
        Func<Vector3, float, bool>? isWalkableLandingFloor)
    {
        var startPos = pts[0];
        var b = pts[^1];

        // Collapse redundant overhead drop-in elbows directly above a ground target
        while (pts.Count >= 3)
        {
            var last = pts[^2];
            float lastXZ = FlatDist(last, b);
            bool closeOverhead = lastXZ < 5.5f && last.Y > b.Y + 1.25f;
            bool steepHighElbow = lastXZ < 12.0f && last.Y > b.Y + 2.5f && (last.Y - b.Y) / MathF.Max(lastXZ, 0.1f) > 0.55f;
            if (!closeOverhead && !steepHighElbow)
                break;

            var prev = pts[^3];
            var prevCheck = pts.Count == 3 ? startAnchor : prev;

            if (TryBuildTwoStageLandingDescent(volume, esdf, prev, prevCheck, startPos, startIsGround, b, endAnchor, avoidCenter, avoidRadius, floorY, endD2, isWalkableLandingFloor, out var elbowMid, out var elbowLower))
            {
                pts[^2] = elbowMid;
                pts.Insert(pts.Count - 1, elbowLower);
                return;
            }

            if (FlatDist(prev, b) > 6.0f
                && TryFindLandingFlarePoint(volume, esdf, prev, prevCheck, startPos, startIsGround, b, endAnchor, avoidCenter, avoidRadius, floorY, endD2, isWalkableLandingFloor, out var flareCand))
            {
                pts[^2] = flareCand;
                return;
            }

            bool preservesFlightClear = HasFlightClearLine(volume, prevCheck, last, avoidCenter, avoidRadius)
                && HasFlightClearLine(volume, last, endAnchor, avoidCenter, avoidRadius)
                && !HasFlightClearLine(volume, prevCheck, endAnchor, avoidCenter, avoidRadius);

            if (!preservesFlightClear
                && HasClearLine(volume, prevCheck, endAnchor, avoidCenter, avoidRadius)
                && HasEmptyInteriorSamples(volume, prevCheck, endAnchor, startPos, startIsGround, b, goalIsGround: true)
                && HasSafeApproachClearance(esdf, prevCheck, endAnchor, startPos, startIsGround, b, goalIsGround: true)
                && (!HasLowApproachLandingObstacle(volume, esdf, prev, b, b, floorY, endD2, isWalkableLandingFloor, out _)
                    || HasLowApproachLandingObstacle(volume, esdf, prev, last, b, floorY, endD2, isWalkableLandingFloor, out _)
                    || HasLowApproachLandingObstacle(volume, esdf, last, b, b, floorY, endD2, isWalkableLandingFloor, out _)))
            {
                pts.RemoveAt(pts.Count - 2);
                continue;
            }

            break;
        }

        var a = pts[^2];
        var aCheck = pts.Count == 2 ? startAnchor : a;
        if (TryBuildTwoStageLandingDescent(volume, esdf, a, aCheck, startPos, startIsGround, b, endAnchor, avoidCenter, avoidRadius, floorY, endD2, isWalkableLandingFloor, out var twoMid, out var twoLower))
        {
            pts.Insert(pts.Count - 1, twoMid);
            pts.Insert(pts.Count - 1, twoLower);
        }
        else if (TryFindLandingFlarePoint(volume, esdf, a, aCheck, startPos, startIsGround, b, endAnchor, avoidCenter, avoidRadius, floorY, endD2, isWalkableLandingFloor, out var cand))
        {
            pts.Insert(pts.Count - 1, cand);
        }
    }

    private static bool TryBuildTwoStageLandingDescent(
        VoxelMap volume,
        Gpu.EsdfField? esdf,
        Vector3 a,
        Vector3 aCheck,
        Vector3 startPos,
        bool startIsGround,
        Vector3 b,
        Vector3 endAnchor,
        Vector3? avoidCenter,
        float avoidRadius,
        float floorY,
        float endD2,
        Func<Vector3, float, bool>? isWalkableLandingFloor,
        out Vector3 midPoint,
        out Vector3 lowerFlarePoint)
    {
        midPoint = default;
        lowerFlarePoint = default;

        float segXZ = FlatDist(a, b);
        if (segXZ <= 10.0f)
            return false;

        float dy = a.Y - b.Y;
        if (dy <= 5.5f && dy / segXZ <= 0.42f)
            return false;

        float upperBack = MathF.Min(Math.Clamp(segXZ * 0.55f, 10.5f, 16.0f), segXZ * 0.85f);
        float frac = upperBack / segXZ;
        float px = b.X + (a.X - b.X) * frac;
        float pz = b.Z + (a.Z - b.Z) * frac;
        float chordY = b.Y + dy * frac;

        ReadOnlySpan<float> candidateHeights =
        [
            b.Y + Math.Clamp(upperBack * 0.32f, 3.2f, 6.2f),
            b.Y + Math.Clamp(upperBack * 0.42f, 4.5f, 8.0f),
            MathF.Min(chordY - 0.5f, b.Y + 10.0f),
        ];

        bool hasFallback = false;
        Vector3 fallbackMid = default;
        Vector3 fallbackLower = default;

        for (int i = 0; i < candidateHeights.Length; ++i)
        {
            float y = candidateHeights[i];
            if (y >= chordY - 0.25f || y <= b.Y + 2.5f)
                continue;

            var mid = new Vector3(px, y, pz);
            if (!IsEmpty(volume, mid)
                || !HasClearLine(volume, aCheck, mid, avoidCenter, avoidRadius)
                || !HasSafeApproachClearance(esdf, aCheck, mid, startPos, startIsGround, b, goalIsGround: true))
            {
                continue;
            }

            bool flightClear = HasFlightClearLine(volume, aCheck, mid, avoidCenter, avoidRadius);
            if (!flightClear && !HasEmptyInteriorSamples(volume, aCheck, mid, startPos, startIsGround, b, goalIsGround: true))
                continue;

            if (!TryFindLandingFlarePoint(volume, esdf, mid, mid, startPos, startIsGround, b, endAnchor, avoidCenter, avoidRadius, floorY, endD2, isWalkableLandingFloor, out var lowerFlare))
                continue;

            if (flightClear)
            {
                midPoint = mid;
                lowerFlarePoint = lowerFlare;
                return true;
            }

            if (!hasFallback)
            {
                hasFallback = true;
                fallbackMid = mid;
                fallbackLower = lowerFlare;
            }
        }

        if (hasFallback)
        {
            midPoint = fallbackMid;
            lowerFlarePoint = fallbackLower;
            return true;
        }

        return false;
    }

    private static bool TryFindLandingFlarePoint(
        VoxelMap volume,
        Gpu.EsdfField? esdf,
        Vector3 a,
        Vector3 aCheck,
        Vector3 startPos,
        bool startIsGround,
        Vector3 b,
        Vector3 endAnchor,
        Vector3? avoidCenter,
        float avoidRadius,
        float floorY,
        float endD2,
        Func<Vector3, float, bool>? isWalkableLandingFloor,
        out Vector3 flarePoint)
    {
        flarePoint = default;
        float segXZ = FlatDist(a, b);
        if (segXZ <= 6.0f)
            return false;

        float dy = a.Y - b.Y;
        float backDist = MathF.Min(5.5f, segXZ * 0.42f);
        if (segXZ > 8.5f && isWalkableLandingFloor != null)
        {
            float probeFrac = 6.5f / segXZ;
            var probePos = new Vector3(
                b.X + (a.X - b.X) * probeFrac,
                floorY,
                b.Z + (a.Z - b.Z) * probeFrac);
            if (isWalkableLandingFloor(probePos, floorY))
                backDist = MathF.Min(7.0f, segXZ * 0.45f);
        }
        float frac = backDist / segXZ;
        float px = b.X + (a.X - b.X) * frac;
        float pz = b.Z + (a.Z - b.Z) * frac;
        float chordY = b.Y + dy * frac;

        float minFlareY = b.Y + MathF.Max(1.20f, backDist * 0.22f);
        if (chordY <= minFlareY + 0.45f)
            return false;

        ReadOnlySpan<float> heightOffsets = [1.25f, 1.65f, 2.15f, 2.65f];
        bool hasFallback = false;
        Vector3 fallbackPoint = default;
        for (int attempt = 0; attempt < heightOffsets.Length; ++attempt)
        {
            float y = b.Y + MathF.Max(heightOffsets[attempt], backDist * 0.22f);
            if (y >= chordY - 0.30f)
                continue;

            var cand = new Vector3(px, y, pz);
            if (IsEmpty(volume, cand)
                && HasClearLine(volume, aCheck, cand, avoidCenter, avoidRadius)
                && HasClearLine(volume, cand, endAnchor, avoidCenter, avoidRadius)
                && HasSafeApproachClearance(esdf, aCheck, cand, startPos, startIsGround, b, goalIsGround: true)
                && HasSafeApproachClearance(esdf, cand, endAnchor, startPos, startIsGround, b, goalIsGround: true)
                && !HasLowApproachLandingObstacle(volume, esdf, aCheck, cand, b, floorY, endD2, isWalkableLandingFloor, out _)
                && !HasLowApproachLandingObstacle(volume, esdf, cand, b, b, floorY, endD2, isWalkableLandingFloor, out _))
            {
                if (HasFlightClearLine(volume, aCheck, cand, avoidCenter, avoidRadius))
                {
                    flarePoint = cand;
                    return true;
                }

                if (!hasFallback
                    && HasEmptyInteriorSamples(volume, aCheck, cand, startPos, startIsGround, b, goalIsGround: true)
                    && HasEmptyInteriorSamples(volume, cand, endAnchor, startPos, startIsGround, b, goalIsGround: true))
                {
                    hasFallback = true;
                    fallbackPoint = cand;
                }
            }
        }

        if (hasFallback)
        {
            flarePoint = fallbackPoint;
            return true;
        }

        return false;
    }

    public static bool HasFinalDescentObstacle(VoxelMap volume, Gpu.EsdfField? esdf, Vector3 a, Vector3 b)
        => HasFinalDescentObstacle(volume, esdf, a, b, out _, out _);

    public static bool HasFinalDescentObstacle(VoxelMap volume, Gpu.EsdfField? esdf, Vector3 a, Vector3 b, out Vector3 worstPt, out float worstD)
    {
        worstPt = default;
        worstD = float.MaxValue;

        float segXZ = FlatDist(a, b);
        float segLen = Vector3.Distance(a, b);
        float absDY = MathF.Abs(a.Y - b.Y);
        if (segXZ < 1.5f && absDY < 1.5f)
            return false;

        float tailLen = MathF.Min(segLen, 16.0f);
        float startT = segLen > 16.0f ? 1f - 16.0f / segLen : 0f;
        int steps = Math.Clamp((int)MathF.Ceiling(tailLen / 0.75f), 4, 24);
        float cellY = volume.Levels.Length > 0 ? volume.Levels[^1].CellSize.Y : 2.0f;
        bool hasObstacle = false;

        for (int s = 1; s < steps; ++s)
        {
            float t = startT + (1f - startT) * (s / (float)steps);
            var p = Vector3.Lerp(a, b, t);
            if (Vector3.Distance(p, a) <= 0.5f)
                continue;

            float distToEndXZ = FlatDist(p, b);
            float distToEnd3D = Vector3.Distance(p, b);
            float heightAboveGoal = p.Y - b.Y;

            bool hit = false;
            float sampleD = 0f;
            if (heightAboveGoal < -0.35f)
            {
                if (distToEnd3D <= 1.2f)
                    continue;

                if (!IsEmpty(volume, p))
                {
                    hit = true;
                    sampleD = 0f;
                }
                else if (esdf != null && esdf.Has3D && esdf.Sample3DDistance(p, out float d3Below) && d3Below < 0.35f)
                {
                    hit = true;
                    sampleD = d3Below;
                }
            }
            else
            {
                if (heightAboveGoal <= 0.9f)
                    continue;
                if (distToEndXZ <= 1.2f && heightAboveGoal <= cellY + 0.3f)
                    continue;

                if (esdf != null && esdf.Has3D && esdf.Sample3DDistance(p, out float d3))
                {
                    sampleD = d3;
                    // Account for the floor voxel layer where 3D ESDF rises roughly as (h - cellY * 0.5)
                    if (heightAboveGoal >= 1.8f && d3 < MathF.Min(0.75f, (heightAboveGoal - 1.1f) * 0.65f))
                        hit = true;
                    else if (d3 < 0.35f && esdf.Has2D && esdf.Sample2D(p, out float d2, out _) && d2 < 0.15f)
                        hit = true;
                }

                if (!hit && heightAboveGoal >= cellY + 0.3f && !IsEmpty(volume, p))
                {
                    hit = true;
                    sampleD = 0f;
                }
            }

            if (hit && (!hasObstacle || sampleD < worstD))
            {
                worstD = sampleD;
                worstPt = p;
                hasObstacle = true;
            }
        }

        return hasObstacle;
    }

    private static void TryDetourFinalSegmentObstacle(
        VoxelMap volume,
        Gpu.EsdfField esdf,
        List<Vector3> pts,
        bool startIsGround,
        Vector3 startAnchor,
        Vector3 endAnchor,
        Vector3? avoidCenter,
        float avoidRadius)
    {
        var startPos = pts[0];
        var a = pts[^2];
        var b = pts[^1];
        float segXZ = FlatDist(a, b);
        if (segXZ is < 2.5f or > 16.0f)
            return;

        if (!HasFinalDescentObstacle(volume, esdf, a, b, out var worstPt, out float worstD))
            return;

        var dirXZ = new Vector2((b.X - a.X) / segXZ, (b.Z - a.Z) / segXZ);
        var perpXZ = new Vector2(-dirXZ.Y, dirXZ.X);
        var aCheck = pts.Count == 2 ? startAnchor : a;
        float worstDistToEnd = FlatDist(worstPt, b);
        float cellY = volume.Levels.Length > 0 ? volume.Levels[^1].CellSize.Y : 2.0f;
        float minAirY = b.Y + MathF.Max(cellY + 0.35f, 2.35f);
        float candY = MathF.Max(minAirY, MathF.Min(worstPt.Y, b.Y + MathF.Max(2.35f, worstDistToEnd * 0.45f)));
        float maxLiftY = MathF.Max(a.Y + 0.5f, b.Y + cellY + 1.5f);

        ReadOnlySpan<float> lateralOffsets = [1.8f, -1.8f, 2.6f, -2.6f, 3.5f, -3.5f, 4.5f, -4.5f];
        Vector3 bestCand = default;
        float bestD = -1f;
        bool bestFlightClear = false;

        for (int i = 0; i < lateralOffsets.Length; ++i)
        {
            float off = lateralOffsets[i];
            var cand = new Vector3(worstPt.X + perpXZ.X * off, candY, worstPt.Z + perpXZ.Y * off);
            if (!IsEmpty(volume, cand))
            {
                var leaf = volume.FindLeafVoxel(cand);
                if (leaf.voxel == VoxelMap.InvalidVoxel || leaf.empty)
                    continue;

                float raisedY = volume.VoxelBounds(leaf.voxel, 0f).max.Y + 0.35f;
                if (raisedY > maxLiftY)
                    continue;

                cand.Y = raisedY;
            }

            if (!IsEmpty(volume, cand))
                continue;

            if (!esdf.Sample3DDistance(cand, out float candD) || candD < MathF.Max(0.9f, worstD + 0.65f))
                continue;

            bool candFlightClear = HasFlightClearLine(volume, aCheck, cand, avoidCenter, avoidRadius);
            if (bestD > 0f && !candFlightClear && bestFlightClear)
                continue;
            if (candFlightClear == bestFlightClear && candD <= bestD)
                continue;

            if (HasClearLine(volume, aCheck, cand, avoidCenter, avoidRadius)
                && HasClearLine(volume, cand, endAnchor, avoidCenter, avoidRadius)
                && (candFlightClear
                    || (HasEmptyInteriorSamples(volume, aCheck, cand, startPos, startIsGround, b, goalIsGround: true)
                        && HasEmptyInteriorSamples(volume, cand, endAnchor, startPos, startIsGround, b, goalIsGround: true)))
                && HasSafeApproachClearance(esdf, aCheck, cand, startPos, startIsGround, b, goalIsGround: true)
                && HasSafeApproachClearance(esdf, cand, endAnchor, startPos, startIsGround, b, goalIsGround: true)
                && !HasFinalDescentObstacle(volume, esdf, aCheck, cand)
                && !HasFinalDescentObstacle(volume, esdf, cand, b))
            {
                bestD = candD;
                bestCand = cand;
                bestFlightClear = candFlightClear;
            }
        }

        if (bestD > 0f)
            pts.Insert(pts.Count - 1, bestCand);
    }

    private static bool IsOverLandingObstacleColumn(
        VoxelMap volume,
        Gpu.EsdfField? esdf,
        Vector3 p,
        Vector3 endPos,
        float goalFloorY,
        float endD2,
        Func<Vector3, float, bool>? isWalkableLandingFloor,
        out float sampleScore)
    {
        sampleScore = 0f;
        float distXZ = FlatDist(p, endPos);
        if (distXZ <= 0.65f || distXZ > 5.5f)
            return false;

        bool obstructed = false;
        float score = 0f;

        bool walkable = isWalkableLandingFloor == null || isWalkableLandingFloor(p, goalFloorY);
        if (!walkable)
        {
            obstructed = true;
            score = MathF.Min(score, -3.0f);
        }

        float d2 = 0f;
        bool hasD2 = esdf != null && esdf.Has2D && esdf.Sample2D(p, out d2, out _);
        float minD2 = endD2 >= 0.50f ? 0.40f : 0.20f;
        if (hasD2 && d2 < minD2)
        {
            obstructed = true;
            score = d2 - 2.0f;
        }

        var probeStart = new Vector3(p.X, MathF.Max(p.Y, endPos.Y + 0.5f), p.Z);
        float probeDepth = MathF.Max(6f, probeStart.Y - goalFloorY + 2f);
        float downClear = ProbeDownwardClearance(volume, probeStart, probeDepth);
        float solidTopY = probeStart.Y - downClear;
        float cellY = volume.Levels.Length > 0 ? volume.Levels[^1].CellSize.Y : 2.0f;
        float slopeAllowance = (walkable && (!hasD2 || d2 >= 0.45f)) ? distXZ * 0.35f : 0f;
        if (solidTopY > goalFloorY + cellY + 0.35f + slopeAllowance)
        {
            obstructed = true;
            score = MathF.Min(score, -(solidTopY - goalFloorY));
        }

        sampleScore = score;
        return obstructed;
    }

    private static bool IsLowOverLandingObstacle(
        VoxelMap volume,
        Gpu.EsdfField? esdf,
        Vector3 p,
        Vector3 endPos,
        float goalFloorY,
        float endD2,
        Func<Vector3, float, bool>? isWalkableLandingFloor,
        out float score)
    {
        score = 0f;
        if (p.Y > endPos.Y + 2.45f)
        {
            if (p.Y > endPos.Y + 3.25f || isWalkableLandingFloor == null || isWalkableLandingFloor(p, goalFloorY))
                return false;
        }

        return IsOverLandingObstacleColumn(volume, esdf, p, endPos, goalFloorY, endD2, isWalkableLandingFloor, out score);
    }

    private static bool HasLowApproachLandingObstacle(
        VoxelMap volume,
        Gpu.EsdfField? esdf,
        Vector3 a,
        Vector3 b,
        Vector3 endPos,
        float goalFloorY,
        float endD2,
        Func<Vector3, float, bool>? isWalkableLandingFloor,
        out Vector3 worstPt)
    {
        worstPt = default;

        if (MathF.Min(a.Y, b.Y) > endPos.Y + (isWalkableLandingFloor != null ? 3.25f : 2.45f))
            return false;

        if (FlatDist(a, endPos) > 5.5f && FlatDist(b, endPos) > 5.5f)
        {
            float abX = b.X - a.X;
            float abZ = b.Z - a.Z;
            float abLenSq = abX * abX + abZ * abZ;
            float closestDistXZ;
            if (abLenSq > 1e-6f)
            {
                float tClosest = Math.Clamp(((endPos.X - a.X) * abX + (endPos.Z - a.Z) * abZ) / abLenSq, 0f, 1f);
                float cx = a.X + abX * tClosest;
                float cz = a.Z + abZ * tClosest;
                closestDistXZ = MathF.Sqrt((cx - endPos.X) * (cx - endPos.X) + (cz - endPos.Z) * (cz - endPos.Z));
            }
            else
            {
                closestDistXZ = FlatDist(a, endPos);
            }

            if (closestDistXZ > 5.5f)
                return false;
        }

        float segLen = Vector3.Distance(a, b);
        int steps = Math.Clamp((int)MathF.Ceiling(segLen / 0.65f), 4, 24);
        bool found = false;
        float bestScore = float.MaxValue;
        float bestDistXZ = float.MaxValue;

        for (int s = 0; s <= steps; ++s)
        {
            var p = Vector3.Lerp(a, b, s / (float)steps);
            if (s == steps && (b == endPos || FlatDist(p, endPos) <= 0.65f))
                continue;

            if (IsLowOverLandingObstacle(volume, esdf, p, endPos, goalFloorY, endD2, isWalkableLandingFloor, out float score))
            {
                float distXZ = FlatDist(p, endPos);
                if (!found || score < bestScore - 1e-4f || (MathF.Abs(score - bestScore) <= 1e-4f && distXZ < bestDistXZ))
                {
                    found = true;
                    bestScore = score;
                    bestDistXZ = distXZ;
                    worstPt = p;
                }
            }
        }

        return found;
    }

    private static void TryDetourFinalApproachGroundObstacle(
        VoxelMap volume,
        Gpu.EsdfField? esdf,
        List<Vector3> work,
        bool startIsGround,
        Vector3 startAnchor,
        Vector3 endAnchor,
        Vector3? avoidCenter,
        float avoidRadius,
        float floorY,
        float endD2,
        Func<Vector3, float, bool>? isWalkableLandingFloor)
    {
        var startPos = work[0];
        var endPos = work[^1];
        int minSegIdx = Math.Max(0, work.Count - 5);
        int firstBadIdx = -1;
        Vector3 worstPt = default;

        for (int segIdx = work.Count - 2; segIdx >= minSegIdx; --segIdx)
        {
            if (HasLowApproachLandingObstacle(volume, esdf, work[segIdx], work[segIdx + 1], endPos, floorY, endD2, isWalkableLandingFloor, out var segWorstPt))
            {
                firstBadIdx = segIdx;
                worstPt = segWorstPt;
            }
        }

        if (firstBadIdx < 0)
            return;

        int anchorIdx = firstBadIdx;
        while (anchorIdx > 0
            && (IsOverLandingObstacleColumn(volume, esdf, work[anchorIdx], endPos, floorY, endD2, isWalkableLandingFloor, out _)
                || FlatDist(work[anchorIdx], endPos) < 6.0f)
            && FlatDist(work[anchorIdx - 1], endPos) <= 24.0f
            && firstBadIdx - anchorIdx < 3)
        {
            --anchorIdx;
        }

        var a = work[anchorIdx];
        var aCheck = anchorIdx == 0 ? startAnchor : a;
        var b = work[^1];
        float cellY = volume.Levels.Length > 0 ? volume.Levels[^1].CellSize.Y : 2.0f;

        // Primary fix: lateral detour around the obstacle onto open walkable ground
        float segXZ = FlatDist(a, b);
        if (segXZ >= 2.0f)
        {
            var dirXZ = new Vector2((b.X - a.X) / segXZ, (b.Z - a.Z) / segXZ);
            var perpXZ = new Vector2(-dirXZ.Y, dirXZ.X);
            ReadOnlySpan<float> lateralOffsets = [2.0f, -2.0f, 3.0f, -3.0f, 4.0f, -4.0f, 5.0f, -5.0f, 6.0f, -6.0f];
            float worstDistToEnd = FlatDist(worstPt, b);
            int shiftCount = worstDistToEnd > 2.2f ? 2 : 1;

            Vector3 bestCand = default;
            float bestCost = float.MaxValue;
            bool bestFlightClear = false;

            for (int shiftIdx = 0; shiftIdx < shiftCount; ++shiftIdx)
            {
                float forwardShift = shiftIdx == 0 ? 0f : 1.0f;
                float baseX = worstPt.X + dirXZ.X * forwardShift;
                float baseZ = worstPt.Z + dirXZ.Y * forwardShift;

                for (int i = 0; i < lateralOffsets.Length; ++i)
                {
                    float off = lateralOffsets[i];
                    float candX = baseX + perpXZ.X * off;
                    float candZ = baseZ + perpXZ.Y * off;
                    float projDist = (candX - a.X) * dirXZ.X + (candZ - a.Z) * dirXZ.Y;
                    float t = Math.Clamp(projDist / segXZ, 0.25f, 0.85f);
                    float minCandY = MathF.Max(b.Y + 0.5f, floorY + cellY + 0.35f);
                    float maxCandY = MathF.Max(minCandY, MathF.Max(a.Y, b.Y + 4.0f));
                    float candY = Math.Clamp(MathHelperLerp(a.Y, b.Y, t), minCandY, maxCandY);

                    var cand = new Vector3(candX, candY, candZ);
                    if (!IsEmpty(volume, cand))
                    {
                        var leaf = volume.FindLeafVoxel(cand);
                        if (leaf.voxel == VoxelMap.InvalidVoxel || leaf.empty)
                            continue;

                        float raisedY = volume.VoxelBounds(leaf.voxel, 0f).max.Y + 0.35f;
                        float maxLiftY = MathF.Max(a.Y + 1.0f, b.Y + cellY + 2.5f);
                        if (raisedY > maxLiftY)
                            continue;

                        cand.Y = raisedY;
                    }

                    if (!IsEmpty(volume, cand))
                        continue;

                    if (isWalkableLandingFloor != null && !isWalkableLandingFloor(cand, floorY))
                        continue;

                    float candD2 = 2.5f;
                    if (esdf != null && esdf.Has2D && (!esdf.Sample2D(cand, out candD2, out _) || candD2 < 0.45f))
                        continue;

                    float candD3 = 3.0f;
                    if (esdf != null && esdf.Has3D && (!esdf.Sample3DDistance(cand, out candD3) || candD3 < 0.9f))
                        continue;

                    bool candFlightClear = HasFlightClearLine(volume, aCheck, cand, avoidCenter, avoidRadius);
                    if (!HasClearLine(volume, aCheck, cand, avoidCenter, avoidRadius)
                        || !HasClearLine(volume, cand, endAnchor, avoidCenter, avoidRadius)
                        || (!candFlightClear
                            && (!HasEmptyInteriorSamples(volume, aCheck, cand, startPos, startIsGround, b, goalIsGround: true)
                                || !HasEmptyInteriorSamples(volume, cand, endAnchor, startPos, startIsGround, b, goalIsGround: true)))
                        || !HasSafeApproachClearance(esdf, aCheck, cand, startPos, startIsGround, b, goalIsGround: true)
                        || !HasSafeApproachClearance(esdf, cand, endAnchor, startPos, startIsGround, b, goalIsGround: true)
                        || HasFinalDescentObstacle(volume, esdf, aCheck, cand)
                        || HasFinalDescentObstacle(volume, esdf, cand, b)
                        || HasLowApproachLandingObstacle(volume, esdf, a, cand, b, floorY, endD2, isWalkableLandingFloor, out _)
                        || HasLowApproachLandingObstacle(volume, esdf, cand, b, b, floorY, endD2, isWalkableLandingFloor, out _))
                    {
                        continue;
                    }

                    float cost = Vector3.Distance(a, cand) + Vector3.Distance(cand, b)
                        - MathF.Min(candD2, 2.5f) * 0.4f
                        - MathF.Min(candD3, 3.0f) * 0.25f;
                    if (bestCost == float.MaxValue
                        || (candFlightClear && !bestFlightClear)
                        || (candFlightClear == bestFlightClear && cost < bestCost))
                    {
                        bestCost = cost;
                        bestCand = cand;
                        bestFlightClear = candFlightClear;
                    }
                }

                if (bestCost < float.MaxValue && (bestFlightClear || shiftIdx == shiftCount - 1))
                {
                    int removeCount = work.Count - 1 - (anchorIdx + 1);
                    if (removeCount > 0)
                        work.RemoveRange(anchorIdx + 1, removeCount);
                    work.Insert(anchorIdx + 1, bestCand);
                    return;
                }
            }
        }

        // Fallback: elevated clear-and-drop knee past the obstacle
        Vector3 dropXZ = b;
        ReadOnlySpan<float> dropFracs = [0.35f, 0.55f, 0.75f, 1.0f];
        for (int i = 0; i < dropFracs.Length; ++i)
        {
            var candDrop = Vector3.Lerp(worstPt, b, dropFracs[i]);
            if (!IsOverLandingObstacleColumn(volume, esdf, candDrop, endPos, floorY, endD2, isWalkableLandingFloor, out _))
            {
                dropXZ = candDrop;
                break;
            }
        }

        ReadOnlySpan<float> kneeHeights =
        [
            MathF.Max(b.Y + 2.75f, worstPt.Y + 1.5f),
            MathF.Max(b.Y + 3.5f, worstPt.Y + 2.5f),
            MathF.Max(b.Y + 4.5f, a.Y)
        ];
        bool hasKneeFallback = false;
        Vector3 kneeFallback = default;
        for (int i = 0; i < kneeHeights.Length; ++i)
        {
            var knee = new Vector3(dropXZ.X, kneeHeights[i], dropXZ.Z);
            if (!IsEmpty(volume, knee))
                continue;

            if (HasClearLine(volume, aCheck, knee, avoidCenter, avoidRadius)
                && HasClearLine(volume, knee, endAnchor, avoidCenter, avoidRadius)
                && !HasFinalDescentObstacle(volume, esdf, aCheck, knee)
                && !HasFinalDescentObstacle(volume, esdf, knee, b)
                && !HasLowApproachLandingObstacle(volume, esdf, a, knee, b, floorY, endD2, isWalkableLandingFloor, out _)
                && !HasLowApproachLandingObstacle(volume, esdf, knee, b, b, floorY, endD2, isWalkableLandingFloor, out _))
            {
                if (HasFlightClearLine(volume, aCheck, knee, avoidCenter, avoidRadius))
                {
                    int removeCount = work.Count - 1 - (anchorIdx + 1);
                    if (removeCount > 0)
                        work.RemoveRange(anchorIdx + 1, removeCount);
                    work.Insert(anchorIdx + 1, knee);
                    return;
                }

                if (!hasKneeFallback
                    && HasEmptyInteriorSamples(volume, aCheck, knee, startPos, startIsGround, b, goalIsGround: true)
                    && HasEmptyInteriorSamples(volume, knee, endAnchor, startPos, startIsGround, b, goalIsGround: true))
                {
                    hasKneeFallback = true;
                    kneeFallback = knee;
                }
            }
        }

        if (hasKneeFallback)
        {
            int removeCount = work.Count - 1 - (anchorIdx + 1);
            if (removeCount > 0)
                work.RemoveRange(anchorIdx + 1, removeCount);
            work.Insert(anchorIdx + 1, kneeFallback);
        }
    }

    private static float ProbeDownwardClearance(VoxelMap volume, Vector3 pos, float maxDepth = 6f)
    {
        float minY = pos.Y - maxDepth;
        var probe = pos;

        for (int step = 0; step < 16 && probe.Y >= minY; ++step)
        {
            var leaf = volume.FindLeafVoxel(probe);
            if (leaf.voxel == VoxelMap.InvalidVoxel)
                break;

            var bounds = volume.VoxelBounds(leaf.voxel, 0f);
            if (!leaf.empty)
                return MathF.Max(0f, pos.Y - bounds.max.Y);

            probe.Y = bounds.min.Y - 0.1f;
        }

        return maxDepth;
    }

    private static Vector3 ResolveEndpointAnchor(VoxelMap volume, Vector3 pos, ulong hintVoxel)
    {
        var leaf = volume.FindLeafVoxel(pos);
        if (leaf.voxel != VoxelMap.InvalidVoxel && leaf.empty)
            return pos;

        ulong emptyVoxel = hintVoxel != VoxelMap.InvalidVoxel && volume.IsEmpty(hintVoxel)
            ? hintVoxel
            : VoxelSearch.FindNearestEmptyVoxel(volume, pos, new Vector3(5f, 5f, 5f));

        return emptyVoxel != VoxelMap.InvalidVoxel
            ? VoxelSearch.FindClosestVoxelPoint(volume, emptyVoxel, pos, 0.1f)
            : pos;
    }

    private static bool HasSafeApproachClearance(Gpu.EsdfField? esdf, Vector3 a, Vector3 b, Vector3 startPos, bool startIsGround, Vector3 endPos, bool goalIsGround)
    {
        if (esdf == null || !esdf.Has3D)
            return true;

        float segLen = Vector3.Distance(a, b);
        int steps = Math.Clamp((int)MathF.Ceiling(segLen / 1.5f), 2, 8);
        for (int s = 0; s <= steps; ++s)
        {
            float t = s / (float)steps;
            var p = Vector3.Lerp(a, b, t);
            float requiredClearance = MinApproachEsdfClearance;
            if (startIsGround)
            {
                float startDistXZ = FlatDist(p, startPos);
                if (startDistXZ <= 2.5f)
                    continue;
                if (startDistXZ < 8.0f)
                    requiredClearance = MathF.Min(requiredClearance, Math.Clamp(startDistXZ * 0.17f, 0.45f, MinApproachEsdfClearance));
            }
            if (goalIsGround)
            {
                float distXZ = FlatDist(p, endPos);
                if (distXZ <= 2.5f)
                    continue;
                if (distXZ < 8.0f)
                    requiredClearance = MathF.Min(requiredClearance, Math.Clamp(distXZ * 0.17f, 0.45f, MinApproachEsdfClearance));
            }
            if (esdf.Sample3DDistance(p, out float d) && d < requiredClearance)
                return false;
        }
        return true;
    }

    private static void TryMovePoint(VoxelMap volume, Gpu.EsdfField? esdf, List<Vector3> pts, int index, Vector3 desired, Vector3 startPos, bool startIsGround, bool goalIsGround, Vector3 startAnchor, Vector3 endAnchor, Vector3? avoidCenter, float avoidRadius, float floorY, float endD2, Func<Vector3, float, bool>? isWalkableLandingFloor, float? maxUnderwaterY)
    {
        var orig = pts[index];
        if (maxUnderwaterY.HasValue && orig.Y <= maxUnderwaterY.Value && desired.Y > maxUnderwaterY.Value)
            desired.Y = maxUnderwaterY.Value;
        var prev = index - 1 == 0 ? startAnchor : pts[index - 1];
        var next = index + 1 == pts.Count - 1 ? endAnchor : pts[index + 1];
        var prevPos = pts[index - 1];
        var nextPos = pts[index + 1];
        var endPos = pts[^1];
        bool? origHasLandingObstacle = null;
        bool origHadHeadroom = VoxelSearch.HasFlightHeadroom(volume, orig);
        bool origHadFlightClear = HasFlightClearLine(volume, prev, orig, avoidCenter, avoidRadius)
            && HasFlightClearLine(volume, orig, next, avoidCenter, avoidRadius);
        bool? origHasSafeApproach = null;

        for (int scaleStep = 0; scaleStep < 3; ++scaleStep)
        {
            float s = scaleStep == 0 ? 1.0f : scaleStep == 1 ? 0.5f : 0.25f;
            var cand = Vector3.Lerp(orig, desired, s);
            if (!IsEmpty(volume, cand))
            {
                if (desired.Y < orig.Y)
                {
                    var leaf = volume.FindLeafVoxel(cand);
                    if (leaf.voxel != VoxelMap.InvalidVoxel && !leaf.empty)
                    {
                        float raisedY = volume.VoxelBounds(leaf.voxel, 0f).max.Y + 1.25f;
                        if (raisedY < orig.Y - 0.05f)
                        {
                            var snapped = new Vector3(cand.X, raisedY, cand.Z);
                            if (IsEmpty(volume, snapped))
                                cand = snapped;
                            else
                                continue;
                        }
                        else
                        {
                            continue;
                        }
                    }
                    else
                    {
                        continue;
                    }
                }
                else
                {
                    continue;
                }
            }

            bool candHasHeadroom = VoxelSearch.HasFlightHeadroom(volume, cand);
            if (origHadHeadroom && !candHasHeadroom)
                continue;

            if (origHadFlightClear
                && (!HasFlightClearLine(volume, prev, cand, avoidCenter, avoidRadius)
                    || !HasFlightClearLine(volume, cand, next, avoidCenter, avoidRadius)))
            {
                continue;
            }

            if (cand.Y < orig.Y - 0.05f && esdf != null && esdf.Has3D)
            {
                bool fixesHeadroom = !origHadHeadroom && candHasHeadroom;
                if (!fixesHeadroom)
                {
                    origHasSafeApproach ??= HasSafeApproachClearance(esdf, prev, orig, startPos, startIsGround, endPos, goalIsGround)
                        && HasSafeApproachClearance(esdf, orig, next, startPos, startIsGround, endPos, goalIsGround);
                    bool worsensEsdf = esdf.Sample3DDistance(cand, out float candD)
                        && esdf.Sample3DDistance(orig, out float origD)
                        && candD < origD - 0.05f;
                    if (origHasSafeApproach.Value || worsensEsdf)
                    {
                        if (!HasSafeApproachClearance(esdf, prev, cand, startPos, startIsGround, endPos, goalIsGround)
                            || !HasSafeApproachClearance(esdf, cand, next, startPos, startIsGround, endPos, goalIsGround))
                        {
                            continue;
                        }
                    }
                }
            }

            if (goalIsGround && (cand.Y < orig.Y - 0.05f || FlatDist(cand, endPos) <= 6.5f || FlatDist(orig, endPos) <= 6.5f))
            {
                bool candHasLandingObstacle = HasLowApproachLandingObstacle(volume, esdf, prevPos, cand, endPos, floorY, endD2, isWalkableLandingFloor, out _)
                    || HasLowApproachLandingObstacle(volume, esdf, cand, nextPos, endPos, floorY, endD2, isWalkableLandingFloor, out _);
                if (candHasLandingObstacle)
                {
                    origHasLandingObstacle ??= HasLowApproachLandingObstacle(volume, esdf, prevPos, orig, endPos, floorY, endD2, isWalkableLandingFloor, out _)
                        || HasLowApproachLandingObstacle(volume, esdf, orig, nextPos, endPos, floorY, endD2, isWalkableLandingFloor, out _);
                    if (!origHasLandingObstacle.Value)
                        continue;
                }
            }

            if (HasClearLine(volume, prev, cand, avoidCenter, avoidRadius)
                && HasClearLine(volume, cand, next, avoidCenter, avoidRadius))
            {
                pts[index] = cand;
                return;
            }
        }
    }

    private static bool IsEmpty(VoxelMap volume, Vector3 p)
    {
        var leaf = volume.FindLeafVoxel(p);
        return leaf.voxel != VoxelMap.InvalidVoxel && leaf.empty;
    }

    private static bool HasEmptyInteriorSamples(
        VoxelMap volume,
        Vector3 a,
        Vector3 b,
        Vector3 startPos,
        bool startIsGround,
        Vector3 endPos,
        bool goalIsGround)
    {
        float segLen = Vector3.Distance(a, b);
        if (segLen < 1e-3f)
            return true;

        int steps = Math.Max(2, (int)MathF.Ceiling(segLen / 1.5f));
        for (int s = 1; s < steps; ++s)
        {
            var p = Vector3.Lerp(a, b, s / (float)steps);
            if (startIsGround && Vector3.Distance(p, startPos) <= 2.5f)
                continue;
            if (goalIsGround && Vector3.Distance(p, endPos) <= 2.5f)
                continue;
            if (!IsEmpty(volume, p))
                return false;
        }
        return true;
    }

    private static bool CheckSegmentLosTrimmed(
        VoxelMap volume,
        Vector3 a,
        Vector3 b,
        Vector3 globalStart,
        Vector3 globalEnd,
        bool startIsGround,
        bool endIsGround,
        Vector3? avoidCenter,
        float avoidRadius,
        float floorY = 0f,
        Func<Vector3, float, bool>? isWalkableLandingFloor = null)
    {
        if (avoidRadius > 0f && avoidCenter.HasValue && NavmeshQuery.SegmentEntersAvoid(a, b, avoidCenter.Value, avoidRadius))
            return false;

        var dir = b - a;
        float len = dir.Length();
        if (len < 1e-3f)
            return true;
        var unit = dir / len;

        var pa = a;
        var pb = b;

        bool aNearGroundEnd = (startIsGround && Vector3.Distance(a, globalStart) <= 2.2f)
            || (endIsGround && Vector3.Distance(a, globalEnd) <= 2.2f);
        bool bNearGroundEnd = (startIsGround && Vector3.Distance(b, globalStart) <= 2.2f)
            || (endIsGround && Vector3.Distance(b, globalEnd) <= 2.2f);

        var (va, ea) = volume.FindLeafVoxel(pa);
        if (aNearGroundEnd && (va == VoxelMap.InvalidVoxel || !ea))
        {
            float maxTrim = MathF.Min(len - 0.25f, 3.5f);
            for (float d = 0.5f; d <= maxTrim; d += 0.5f)
            {
                pa = a + unit * d;
                (va, ea) = volume.FindLeafVoxel(pa);
                if (va != VoxelMap.InvalidVoxel && ea)
                    break;
            }
            if (va == VoxelMap.InvalidVoxel || !ea)
                return len <= 3.5f;
        }

        var (vb, eb) = volume.FindLeafVoxel(pb);
        if (bNearGroundEnd && (vb == VoxelMap.InvalidVoxel || !eb))
        {
            bool bIsWalkableLanding = endIsGround
                && Vector3.Distance(b, globalEnd) <= 2.2f
                && isWalkableLandingFloor != null;
            float maxTrim = MathF.Min(len - 0.25f, bIsWalkableLanding ? 7.5f : 3.5f);
            bool exceededWalkable = false;
            for (float d = 0.5f; d <= maxTrim; d += 0.5f)
            {
                var cand = b - unit * d;
                if (d > 3.5f && !(cand.Y <= floorY + 2.15f && cand.Y >= floorY - 0.35f && isWalkableLandingFloor!(cand, floorY)))
                {
                    exceededWalkable = true;
                    break;
                }
                pb = cand;
                (vb, eb) = volume.FindLeafVoxel(pb);
                if (vb != VoxelMap.InvalidVoxel && eb)
                    break;
            }
            if (vb == VoxelMap.InvalidVoxel || !eb)
                return !exceededWalkable && len <= (bIsWalkableLanding ? 7.5f : 3.5f);
        }

        if (Vector3.Dot(pb - pa, unit) <= 0.1f)
            return true;

        if (va == VoxelMap.InvalidVoxel || !ea || vb == VoxelMap.InvalidVoxel || !eb)
            return false;

        if (va == vb)
            return true;

        try
        {
            return VoxelSearch.LineOfSight(volume, va, vb, pa, pb);
        }
        catch (PathfindLoopException)
        {
            return false;
        }
    }

    private static (int LosFailures, int SolidFailures) CountClearanceFailures(
        VoxelMap volume,
        IReadOnlyList<Vector3> pts,
        Vector3 globalStart,
        Vector3 globalEnd,
        Vector3 startAnchor,
        Vector3 endAnchor,
        bool startIsGround,
        bool goalIsGround,
        Vector3? avoidCenter,
        float avoidRadius,
        float floorY,
        Func<Vector3, float, bool>? isWalkableLandingFloor)
    {
        int losFailures = 0;
        int solidFailures = 0;

        for (int i = 0; i + 1 < pts.Count; ++i)
        {
            var a = pts[i];
            var b = pts[i + 1];
            float segLen = Vector3.Distance(a, b);
            if (segLen < 1e-3f)
                continue;

            bool isFinalGroundSeg = i + 1 == pts.Count - 1 && goalIsGround;
            bool isGroundEndpointSeg = (i == 0 && startIsGround && !IsEmpty(volume, a))
                || (isFinalGroundSeg && !IsEmpty(volume, b));

            bool losOk = isGroundEndpointSeg
                ? CheckSegmentLosTrimmed(volume, a, b, globalStart, globalEnd, startIsGround, goalIsGround, avoidCenter, avoidRadius, floorY, isWalkableLandingFloor)
                : HasClearLine(volume, a, b, avoidCenter, avoidRadius);

            if (!losOk
                && isFinalGroundSeg
                && !(avoidRadius > 0f && avoidCenter.HasValue && NavmeshQuery.SegmentEntersAvoid(a, b, avoidCenter.Value, avoidRadius))
                && IsEmpty(volume, a)
                && HasClearLine(volume, a, endAnchor, avoidCenter, avoidRadius)
                && FlatDist(a, globalEnd) <= 8.5f
                && (isWalkableLandingFloor == null ? Vector3.Distance(a, globalEnd) <= 4.0f : isWalkableLandingFloor(a, floorY)))
            {
                losOk = true;
            }

            if (!losOk)
                ++losFailures;

            int steps = Math.Max(1, (int)MathF.Ceiling(segLen / 1.5f));
            for (int s = 1; s < steps; ++s)
            {
                var p = Vector3.Lerp(a, b, s / (float)steps);
                if (startIsGround && Vector3.Distance(p, globalStart) <= 2.5f)
                    continue;
                if (goalIsGround && Vector3.Distance(p, globalEnd) <= 2.5f)
                    continue;
                if (goalIsGround
                    && FlatDist(p, globalEnd) <= 8.0f
                    && p.Y <= floorY + 2.15f
                    && p.Y >= floorY - 0.35f
                    && isWalkableLandingFloor != null
                    && isWalkableLandingFloor(p, floorY))
                {
                    continue;
                }
                if (!IsEmpty(volume, p))
                {
                    ++solidFailures;
                    break;
                }
            }
        }

        return (losFailures, solidFailures);
    }

    private static List<Vector3> VerifyAndRepairSmoothedPath(
        VoxelMap volume,
        Gpu.EsdfField? esdf,
        List<Vector3> rawPoints,
        List<Vector3> smoothed,
        Vector3 startAnchor,
        Vector3 endAnchor,
        bool startIsGround,
        bool goalIsGround,
        Vector3? avoidCenter,
        float avoidRadius,
        float floorY,
        float endD2,
        Func<Vector3, float, bool>? isWalkableLandingFloor)
    {
        if (smoothed.Count < 2)
            return rawPoints;

        var globalStart = smoothed[0];
        var globalEnd = smoothed[^1];

        // Repair ground-voxel exit/entry anchor when segment breaks LOS outside ground voxel
        if (startIsGround
            && (smoothed[0] - startAnchor).LengthSquared() > 1e-4f
            && !IsEmpty(volume, smoothed[0])
            && !CheckSegmentLosTrimmed(volume, smoothed[0], smoothed[1], globalStart, globalEnd, startIsGround, goalIsGround, avoidCenter, avoidRadius, floorY, isWalkableLandingFloor)
            && HasClearLine(volume, startAnchor, smoothed[1], avoidCenter, avoidRadius)
            && Vector3.DistanceSquared(startAnchor, smoothed[1]) > 1e-4f)
        {
            smoothed.Insert(1, startAnchor);
        }

        if (goalIsGround
            && smoothed.Count >= 2
            && (smoothed[^1] - endAnchor).LengthSquared() > 1e-4f
            && !IsEmpty(volume, smoothed[^1])
            && !CheckSegmentLosTrimmed(volume, smoothed[^2], smoothed[^1], globalStart, globalEnd, startIsGround, goalIsGround, avoidCenter, avoidRadius, floorY, isWalkableLandingFloor)
            && HasClearLine(volume, smoothed[^2], endAnchor, avoidCenter, avoidRadius)
            && Vector3.DistanceSquared(smoothed[^2], endAnchor) > 1e-4f)
        {
            smoothed.Insert(smoothed.Count - 1, endAnchor);
        }

        var (smoothLos, smoothSolid) = CountClearanceFailures(
            volume, smoothed, globalStart, globalEnd, startAnchor, endAnchor, startIsGround, goalIsGround, avoidCenter, avoidRadius, floorY, isWalkableLandingFloor);

        if (smoothLos == 0 && smoothSolid == 0)
            return smoothed;

        var (rawLos, rawSolid) = CountClearanceFailures(
            volume, rawPoints, rawPoints[0], rawPoints[^1], startAnchor, endAnchor, startIsGround, goalIsGround, avoidCenter, avoidRadius, floorY, isWalkableLandingFloor);

        if (smoothLos > rawLos || smoothSolid > rawSolid)
        {
            var fallback = new List<Vector3>(rawPoints);
            if (goalIsGround && fallback.Count >= 2 && fallback[^2].Y - fallback[^1].Y > 2.0f)
            {
                TryInsertLandingApproach(volume, esdf, fallback, startIsGround, startAnchor, endAnchor, avoidCenter, avoidRadius, floorY, endD2, isWalkableLandingFloor);
                var (fbLos, fbSolid) = CountClearanceFailures(
                    volume, fallback, fallback[0], fallback[^1], startAnchor, endAnchor, startIsGround, goalIsGround, avoidCenter, avoidRadius, floorY, isWalkableLandingFloor);
                if (fbLos <= rawLos && fbSolid <= rawSolid)
                    return fallback;
            }
            return new List<Vector3>(rawPoints);
        }

        return smoothed;
    }

    private static bool HasFlightClearLine(VoxelMap volume, Vector3 a, Vector3 b, Vector3? avoidCenter, float avoidRadius)
    {
        if (avoidRadius > 0f && avoidCenter.HasValue && NavmeshQuery.SegmentEntersAvoid(a, b, avoidCenter.Value, avoidRadius))
            return false;

        return VoxelSearch.FlightLineOfSight(volume, a, b);
    }

    private static bool HasClearLine(VoxelMap volume, Vector3 a, Vector3 b, Vector3? avoidCenter, float avoidRadius)
    {
        if (avoidRadius > 0f && avoidCenter.HasValue && NavmeshQuery.SegmentEntersAvoid(a, b, avoidCenter.Value, avoidRadius))
            return false;

        var va = volume.FindLeafVoxel(a);
        var vb = volume.FindLeafVoxel(b);
        if (va.voxel == VoxelMap.InvalidVoxel || vb.voxel == VoxelMap.InvalidVoxel || !va.empty || !vb.empty)
            return false;

        if (va.voxel == vb.voxel)
            return true;

        try
        {
            return VoxelSearch.LineOfSight(volume, va.voxel, vb.voxel, a, b);
        }
        catch (PathfindLoopException)
        {
            return false;
        }
    }

    private static float FlatDist(Vector3 a, Vector3 b)
    {
        float dx = a.X - b.X;
        float dz = a.Z - b.Z;
        return MathF.Sqrt(dx * dx + dz * dz);
    }

    private static float MathHelperLerp(float a, float b, float t) => a + (b - a) * t;
}
