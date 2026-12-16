using DotRecast.Detour;
using Navmesh.NavVolume;
using System;
using System.Numerics;

namespace Navmesh.Organic;

public static class ArrivalDispersion
{
    private static readonly IDtQueryFilter DefaultFilter = new DtQueryDefaultFilter();

    public static (Vector3 Target, bool Applied) SampleGroundTarget(
        DtNavMeshQuery meshQuery,
        IDtQueryFilter? reachableFilter,
        Vector3 from,
        Vector3 to,
        float range,
        in OrganicConfigSnapshot cfg,
        Random rng,
        Vector3? avoidCenter = null,
        float avoidRadius = 0f)
    {
        if (!cfg.EnableArrivalDispersion || cfg.RandomnessMultiplier <= 0.01f)
            return (to, false);

        if (!ComputeAnnulus(range, cfg, out float rMin, out float rMax))
            return (to, false);

        // Do not jitter if already inside or right beside the target
        float startDistXZ = FlatDist(from, to);
        if (startDistXZ <= rMax + 0.5f)
            return (to, false);

        float baseAngle = MathF.Atan2(from.Z - to.Z, from.X - to.X);
        float rMid = 0.5f * (rMin + rMax);
        float rSigma = MathF.Max(0.02f, 0.28f * (rMax - rMin));
        const float maxAngleOffset = 85f * (MathF.PI / 180f);
        const float angleSigma = 35f * (MathF.PI / 180f);
        float maxAllowedXZ = range > 0f ? MathF.Max(0.1f, range - 0.25f) : rMax + 0.05f;

        var filter = reachableFilter ?? DefaultFilter;
        var halfExt = new DotRecast.Core.Numerics.RcVec3f(1.5f, 3.0f, 1.5f);

        for (int attempt = 0; attempt < 6; ++attempt)
        {
            float r = SampleTruncatedGaussian(rng, rMid, rSigma, rMin, rMax);
            float dTheta = SampleTruncatedGaussian(rng, 0f, angleSigma, -maxAngleOffset, maxAngleOffset);
            float ang = baseAngle + dTheta;

            var candidate = new Vector3(
                to.X + MathF.Cos(ang) * r,
                to.Y,
                to.Z + MathF.Sin(ang) * r);

            if (avoidRadius > 0f && avoidCenter.HasValue && FlatDist(candidate, avoidCenter.Value) < avoidRadius + 0.1f)
                continue;

            meshQuery.FindNearestPoly(candidate.SystemToRecast(), halfExt, filter, out var polyRef, out var closestRc, out _);
            if (polyRef == 0)
            {
                meshQuery.FindNearestPoly(candidate.SystemToRecast(), halfExt, DefaultFilter, out polyRef, out closestRc, out _);
                if (polyRef == 0)
                    continue;
            }

            var proj = closestRc.RecastToSystem();
            if (FlatDist(proj, to) > maxAllowedXZ)
                continue;
            if (MathF.Abs(proj.Y - to.Y) > 2.5f)
                continue;
            if (avoidRadius > 0f && avoidCenter.HasValue && FlatDist(proj, avoidCenter.Value) < avoidRadius + 0.05f)
                continue;

            return (proj, true);
        }

        return (to, false);
    }

    public static (Vector3 Target, bool Applied) SampleFlightTarget(
        VoxelMap volume,
        Vector3 from,
        Vector3 to,
        float range,
        in OrganicConfigSnapshot cfg,
        Random rng,
        Vector3? avoidCenter = null,
        float avoidRadius = 0f)
    {
        if (!cfg.EnableArrivalDispersion || cfg.RandomnessMultiplier <= 0.01f)
            return (to, false);

        if (!ComputeAnnulus(range, cfg, out float rMin, out float rMax))
            return (to, false);

        if (FlatDist(from, to) <= rMax + 0.5f)
            return (to, false);

        float baseAngle = MathF.Atan2(from.Z - to.Z, from.X - to.X);
        float rMid = 0.5f * (rMin + rMax);
        float rSigma = MathF.Max(0.02f, 0.28f * (rMax - rMin));
        const float maxAngleOffset = 85f * (MathF.PI / 180f);
        const float angleSigma = 35f * (MathF.PI / 180f);

        for (int attempt = 0; attempt < 6; ++attempt)
        {
            float r = SampleTruncatedGaussian(rng, rMid, rSigma, rMin, rMax);
            float dTheta = SampleTruncatedGaussian(rng, 0f, angleSigma, -maxAngleOffset, maxAngleOffset);
            float ang = baseAngle + dTheta;
            float dy = range > 0f ? 0.3f + rng.NextSingle() * 0.7f : 0f;

            var candidate = new Vector3(
                to.X + MathF.Cos(ang) * r,
                to.Y + dy,
                to.Z + MathF.Sin(ang) * r);

            if (avoidRadius > 0f && avoidCenter.HasValue && FlatDist(candidate, avoidCenter.Value) < avoidRadius + 0.1f)
                continue;

            var leaf = volume.FindLeafVoxel(candidate);
            if (leaf.voxel != VoxelMap.InvalidVoxel && leaf.empty)
                return (candidate, true);
        }

        return (to, false);
    }

    private static bool ComputeAnnulus(float range, in OrganicConfigSnapshot cfg, out float rMin, out float rMax)
    {
        if (range > 0f)
        {
            rMax = MathF.Max(0f, MathF.Min(range * 0.85f, range - 0.35f));
            rMin = MathF.Min(0.45f, rMax * 0.35f);
        }
        else
        {
            rMax = Math.Clamp(cfg.ExactTargetJitter * cfg.RandomnessMultiplier, 0f, 0.23f);
            rMin = rMax * 0.35f;
        }
        return rMax >= 0.05f;
    }

    private static float FlatDist(Vector3 a, Vector3 b)
    {
        float dx = a.X - b.X;
        float dz = a.Z - b.Z;
        return MathF.Sqrt(dx * dx + dz * dz);
    }

    private static float SampleTruncatedGaussian(Random rng, float mean, float sigma, float min, float max)
    {
        for (int i = 0; i < 4; ++i)
        {
            float u1 = MathF.Max(1e-6f, rng.NextSingle());
            float u2 = rng.NextSingle() * (MathF.PI * 2f);
            float z = MathF.Sqrt(-2f * MathF.Log(u1)) * MathF.Cos(u2);
            float val = mean + sigma * z;
            if (val >= min && val <= max)
                return val;
        }
        return Math.Clamp(mean, min, max);
    }
}
