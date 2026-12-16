using Navmesh.NavVolume;
using System;
using System.Collections.Generic;
using System.Numerics;

namespace Navmesh.Organic;

public static class FlightTrajectorySmoother
{
    private const float MinBankRadius = 7.0f;
    private const float MaxPitchAccelPerNode = 0.14f; // ~8 deg per node transition

    public static List<Vector3> Smooth(
        VoxelMap volume,
        List<Vector3> rawPoints,
        in OrganicConfigSnapshot cfg,
        Vector3? avoidCenter = null,
        float avoidRadius = 0f,
        Gpu.EsdfField? esdf = null)
    {
        if (rawPoints.Count <= 1 || !cfg.EnableFlightSmoothing)
            return rawPoints;

        var pts = new List<Vector3>(rawPoints.Count * 2);
        pts.Add(rawPoints[0]);
        for (int i = 1; i < rawPoints.Count; ++i)
        {
            if (Vector3.DistanceSquared(pts[^1], rawPoints[i]) > 0.25f)
                pts.Add(rawPoints[i]);
        }

        if (pts.Count < 2)
            return rawPoints;

        // If A* collapsed to 2 endpoints over a long distance, seed a gentle liftoff-cruise-flare arc when unobstructed
        if (pts.Count == 2 && cfg.EnableAnisotropicFlight)
        {
            float distXZ = FlatDist(pts[0], pts[1]);
            if (distXZ > 28f)
                TryInsertCruiseArc(volume, pts, cfg.FlightCruiseClearance, avoidCenter, avoidRadius);
        }

        if (pts.Count == 2 && cfg.EnableEsdfWallRepulsion && esdf != null && esdf.Has3D)
        {
            var mid = 0.5f * (pts[0] + pts[1]);
            if (esdf.Sample3D(mid, out float midD, out _) && midD < cfg.EsdfFlightRepulsionRadius
                && IsEmpty(volume, mid)
                && HasClearLine(volume, pts[0], mid, avoidCenter, avoidRadius)
                && HasClearLine(volume, mid, pts[1], avoidCenter, avoidRadius))
            {
                pts.Insert(1, mid);
            }
        }

        if (pts.Count < 3)
            return pts;

        // Subdivide sharp corners with pre- and post-corner bevels so banked arcs have room to curve
        var work = SubdivideCorners(pts);

        for (int pass = 0; pass < 5; ++pass)
        {
            ApplyBankedTurnPass(volume, work, avoidCenter, avoidRadius);
            ApplyPitchFlarePass(volume, work, avoidCenter, avoidRadius);
            if (cfg.EnableEsdfWallRepulsion && esdf != null && esdf.Has3D)
                ApplyEsdfRepulsionPass(volume, esdf, work, cfg, avoidCenter, avoidRadius);
        }

        // Light collinear cleanup preserving curves and flare points
        var cleaned = new List<Vector3>(work.Count) { work[0] };
        for (int i = 1; i < work.Count - 1; ++i)
        {
            var prev = cleaned[^1];
            var cur = work[i];
            var next = work[i + 1];

            if (Vector3.DistanceSquared(prev, cur) < 1.0f)
                continue;

            var ac = next - prev;
            float lenSq = ac.LengthSquared();
            if (lenSq > 1e-4f)
            {
                float t = Math.Clamp(Vector3.Dot(cur - prev, ac) / lenSq, 0f, 1f);
                var proj = prev + t * ac;
                if (Vector3.DistanceSquared(cur, proj) < 0.15f * 0.15f && HasClearLine(volume, prev, next, avoidCenter, avoidRadius))
                {
                    bool preserveEsdf = cfg.EnableEsdfWallRepulsion && esdf != null && esdf.Has3D
                        && esdf.Sample3D(cur, out float curD, out _)
                        && curD < cfg.EsdfFlightRepulsionRadius
                        && esdf.Sample3D(proj, out float projD, out _)
                        && curD - projD > 0.25f;
                    if (!preserveEsdf)
                        continue;
                }
            }

            cleaned.Add(cur);
        }
        cleaned.Add(work[^1]);
        return cleaned;
    }

    private static void TryInsertCruiseArc(
        VoxelMap volume,
        List<Vector3> pts,
        float cruiseClearance,
        Vector3? avoidCenter,
        float avoidRadius)
    {
        var a = pts[0];
        var b = pts[1];
        float cruiseY = MathF.Max(a.Y, b.Y) + MathF.Min(cruiseClearance * 0.5f, 10f);
        var p1 = new Vector3(a.X + (b.X - a.X) * 0.20f, cruiseY, a.Z + (b.Z - a.Z) * 0.20f);
        var p2 = new Vector3(a.X + (b.X - a.X) * 0.80f, cruiseY, a.Z + (b.Z - a.Z) * 0.80f);

        if (IsEmpty(volume, p1) && IsEmpty(volume, p2)
            && HasClearLine(volume, a, p1, avoidCenter, avoidRadius)
            && HasClearLine(volume, p1, p2, avoidCenter, avoidRadius)
            && HasClearLine(volume, p2, b, avoidCenter, avoidRadius))
        {
            pts.Insert(1, p1);
            pts.Insert(2, p2);
        }
    }

    private static List<Vector3> SubdivideCorners(List<Vector3> pts)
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
                    outPts.Add(cur - (d1 / l1) * offset1);
                    outPts.Add(cur);
                    outPts.Add(cur + (d2 / l2) * offset2);
                    continue;
                }
            }

            outPts.Add(cur);
        }
        outPts.Add(pts[^1]);
        return outPts;
    }

    private static void ApplyBankedTurnPass(VoxelMap volume, List<Vector3> pts, Vector3? avoidCenter, float avoidRadius)
    {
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
                continue;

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

            TryMovePoint(volume, pts, i, desired, avoidCenter, avoidRadius);
        }
    }

    private static void ApplyPitchFlarePass(VoxelMap volume, List<Vector3> pts, Vector3? avoidCenter, float avoidRadius)
    {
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

            // Late parabolic landing flare inside the final 20 yalms when descending to destination
            float distToEndXZ = FlatDist(cur, endPos);
            if (distToEndXZ < 20f && prev.Y > endPos.Y + 1.5f)
            {
                float frac = Math.Clamp(distToEndXZ / 20f, 0f, 1f);
                float flareBias = (1f - frac) * frac * 2.5f;
                targetY = MathF.Max(targetY, endPos.Y + flareBias + (prev.Y - endPos.Y) * frac * 0.5f);
            }

            if (MathF.Abs(deltaPitch) > MaxPitchAccelPerNode || distToEndXZ < 20f)
            {
                var desired = new Vector3(cur.X, MathHelperLerp(cur.Y, targetY, 0.45f), cur.Z);
                TryMovePoint(volume, pts, i, desired, avoidCenter, avoidRadius);
            }
        }
    }

    private static void ApplyEsdfRepulsionPass(
        VoxelMap volume,
        Gpu.EsdfField esdf,
        List<Vector3> pts,
        in OrganicConfigSnapshot cfg,
        Vector3? avoidCenter,
        float avoidRadius)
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
            float distToEnd = MathF.Min(Vector3.Distance(cur, startPos), Vector3.Distance(cur, endPos));
            float endFade = Math.Clamp((distToEnd - 2.5f) / 5.0f, 0f, 1f);
            if (endFade <= 0f)
                continue;

            if (!esdf.Sample3D(cur, out float dist, out var grad) || dist >= radius || grad == Vector3.Zero)
                continue;

            float u = 1f - dist / radius;
            float pushMag = MathF.Min(1.5f, weight * u * u) * endFade;
            TryMovePoint(volume, pts, i, cur + grad * pushMag, avoidCenter, avoidRadius);
        }
    }

    private static void TryMovePoint(VoxelMap volume, List<Vector3> pts, int index, Vector3 desired, Vector3? avoidCenter, float avoidRadius)
    {
        var orig = pts[index];
        var prev = pts[index - 1];
        var next = pts[index + 1];

        for (int scaleStep = 0; scaleStep < 3; ++scaleStep)
        {
            float s = scaleStep == 0 ? 1.0f : scaleStep == 1 ? 0.5f : 0.25f;
            var cand = Vector3.Lerp(orig, desired, s);
            if (!IsEmpty(volume, cand))
                continue;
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

    private static bool HasClearLine(VoxelMap volume, Vector3 a, Vector3 b, Vector3? avoidCenter, float avoidRadius)
    {
        if (avoidRadius > 0f && avoidCenter.HasValue && NavmeshQuery.SegmentEntersAvoid(a, b, avoidCenter.Value, avoidRadius))
            return false;

        var va = volume.FindLeafVoxel(a);
        var vb = volume.FindLeafVoxel(b);
        if (va.voxel == VoxelMap.InvalidVoxel || vb.voxel == VoxelMap.InvalidVoxel || !va.empty || !vb.empty)
            return false;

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
