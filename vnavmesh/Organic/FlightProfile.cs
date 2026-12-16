using Navmesh.NavVolume;
using System;
using System.Collections.Generic;
using System.Numerics;

namespace Navmesh.Organic;

public sealed class FlightProfile
{
    private const float MaxProbeDepth = 48.0f;

    private readonly VoxelMap _volume;
    private readonly Vector3 _startPos;
    private readonly Vector3 _goalPos;
    private readonly float _totalFlightXZ;
    private readonly OrganicConfigSnapshot _cfg;
    private readonly RotatedSimplexField _simplex;
    private readonly PheromoneSnapshot _pheromone;
    private readonly Gpu.EsdfField? _esdf;
    private readonly bool _goalIsGround;
    private readonly Dictionary<long, float> _clearanceCache = new();

    public bool UseAnisotropicLimits => _cfg.EnableAnisotropicFlight && _totalFlightXZ >= 18f;

    public FlightProfile(
        VoxelMap volume,
        Vector3 startPos,
        Vector3 goalPos,
        in OrganicConfigSnapshot cfg,
        in RotatedSimplexField simplex,
        in PheromoneSnapshot pheromone,
        Gpu.EsdfField? esdf = null)
    {
        _volume = volume;
        _startPos = startPos;
        _goalPos = goalPos;
        _totalFlightXZ = FlatDist(startPos, goalPos);
        _cfg = cfg;
        _simplex = simplex;
        _pheromone = pheromone;
        _esdf = esdf;
        _goalIsGround = ProbeDownwardClearance(goalPos) <= 2.5f;
    }

    public float EvaluateEdgeCost(Vector3 fromPos, Vector3 toPos, float baseDistance)
    {
        if (baseDistance <= 1e-4f)
            return 0f;

        var mid = 0.5f * (fromPos + toPos);
        float mult = 1.0f;

        if (_cfg.EnableSimplexPheromone)
        {
            float simplex01 = 0.5f * (_simplex.Sample(mid) + 1f);
            mult += 0.18f * _cfg.RandomnessMultiplier * simplex01;
            if (_cfg.PheromoneWeight > 0f && !_pheromone.IsEmpty)
                mult += 0.45f * _cfg.PheromoneWeight * _pheromone.Sample(mid);
        }

        if (_cfg.EnableAnisotropicFlight)
        {
            if (_totalFlightXZ < 18f)
            {
                float dyShort = MathF.Abs(toPos.Y - fromPos.Y);
                return baseDistance * mult + 0.15f * dyShort;
            }

            float dy = toPos.Y - fromPos.Y;
            float sinPitch = dy / baseDistance;

            float distFromStartXZ = FlatDist(mid, _startPos);
            float distToGoalXZ = FlatDist(mid, _goalPos);

            float liftoffFactor = Math.Clamp(1f - distFromStartXZ / 20f, 0f, 1f);
            float landingFactor = _goalIsGround ? Math.Clamp(1f - distToGoalXZ / 28f, 0f, 1f) : Math.Clamp(1f - distToGoalXZ / 16f, 0f, 1f);

            float hClear = MathF.Min(GetGroundClearance(mid), GetGroundClearance(toPos));
            float takeoffFade = Math.Clamp((distFromStartXZ - 3f) / 8f, 0f, 1f);
            float landingFade = _goalIsGround ? Math.Clamp((distToGoalXZ - 10f) / 14f, 0f, 1f) : Math.Clamp((distToGoalXZ - 3f) / 6f, 0f, 1f);
            float endFade = MathF.Min(takeoffFade, landingFade);

            // Cruise potential well: repel from ground/treetops in cruise, relax near takeoff/landing
            float scaleH = MathF.Max(2f, _cfg.FlightCruiseClearance * 0.45f);
            float groundPenalty = endFade * _cfg.FlightGroundPenaltyWeight * MathF.Exp(-hClear / scaleH);

            // Mild ceiling penalty to settle into a bounded cruise band
            float refCeiling = MathF.Max(_startPos.Y, _goalPos.Y) + _cfg.FlightCruiseClearance + 18f;
            float excessClear = MathF.Max(0f, hClear - _cfg.FlightCruiseClearance * 2.0f);
            float excessAbs = MathF.Max(0f, toPos.Y - refCeiling);
            float ceilingPenalty = _cfg.FlightCeilingPenaltyWeight * (MathF.Max(excessClear, excessAbs) / 16f);

            // Liftoff climb discount: waive pitch penalty when ascending during takeoff below cruise height
            float pitchPenalty;
            if (liftoffFactor > 0f && dy > 0f && hClear < _cfg.FlightCruiseClearance)
                pitchPenalty = 0.02f * MathF.Abs(sinPitch);
            else if (landingFactor > 0f && dy < 0f)
                pitchPenalty = 0.08f * MathF.Abs(sinPitch);
            else
                pitchPenalty = 0.30f * MathF.Abs(sinPitch);

            float landingAltPenalty = 0f;
            if (_goalIsGround && distToGoalXZ < 24f)
            {
                float desiredApproachY = _goalPos.Y + MathF.Max(0.75f, distToGoalXZ * 0.25f);
                float excessLandingAlt = MathF.Max(0f, toPos.Y - (desiredApproachY + 1.0f));
                landingAltPenalty = (1f - landingFade) * MathF.Min(1.2f, excessLandingAlt * 0.14f);
            }

            mult += groundPenalty + ceilingPenalty + pitchPenalty + landingAltPenalty;
        }
        else
        {
            float dy = MathF.Abs(toPos.Y - fromPos.Y);
            return baseDistance * mult + 0.2f * dy;
        }

        if (_cfg.EnableEsdfWallRepulsion && _esdf != null && _esdf.Has3D && _cfg.EsdfFlightRepulsionRadius > 0.1f && _cfg.EsdfFlightRepulsionWeight > 0f)
        {
            if (_esdf.Sample3D(mid, out float dist3D, out _) && dist3D < _cfg.EsdfFlightRepulsionRadius)
            {
                float esdfStartFade = Math.Clamp((FlatDist(mid, _startPos) - 2.5f) / 5.0f, 0f, 1f);
                float esdfGoalFade = _goalIsGround ? Math.Clamp((FlatDist(mid, _goalPos) - 10f) / 14f, 0f, 1f) : Math.Clamp((FlatDist(mid, _goalPos) - 2.5f) / 5.0f, 0f, 1f);
                float esdfEndFade = MathF.Min(esdfStartFade, esdfGoalFade);
                float u = 1f - dist3D / _cfg.EsdfFlightRepulsionRadius;
                mult += esdfEndFade * 0.65f * _cfg.EsdfFlightRepulsionWeight * u * u;
            }
        }

        return baseDistance * mult;
    }

    public float GetGroundClearance(Vector3 pos)
    {
        int cx = (int)MathF.Floor(pos.X * 0.25f);
        int cy = (int)MathF.Floor(pos.Y * 0.125f);
        int cz = (int)MathF.Floor(pos.Z * 0.25f);
        long key = PackCellKey(cx, cy, cz);
        if (_clearanceCache.TryGetValue(key, out float cached))
            return cached;

        float clearance = ProbeDownwardClearance(pos);
        _clearanceCache[key] = clearance;
        return clearance;
    }

    private float ProbeDownwardClearance(Vector3 pos)
    {
        float minY = pos.Y - MaxProbeDepth;
        var probe = pos;

        for (int step = 0; step < 32 && probe.Y >= minY; ++step)
        {
            var leaf = _volume.FindLeafVoxel(probe);
            if (leaf.voxel == VoxelMap.InvalidVoxel)
                break;

            var bounds = _volume.VoxelBounds(leaf.voxel, 0f);
            if (!leaf.empty)
                return MathF.Max(0f, pos.Y - bounds.max.Y);

            probe.Y = bounds.min.Y - 0.1f;
        }

        return MaxProbeDepth;
    }

    private static float FlatDist(Vector3 a, Vector3 b)
    {
        float dx = a.X - b.X;
        float dz = a.Z - b.Z;
        return MathF.Sqrt(dx * dx + dz * dz);
    }

    private static long PackCellKey(int cx, int cy, int cz)
    {
        const long bias = 1L << 20;
        long ux = (cx + bias) & 0x1FFFFFL;
        long uy = (cy + bias) & 0x1FFFFFL;
        long uz = (cz + bias) & 0x1FFFFFL;
        return (ux << 42) | (uy << 21) | uz;
    }
}
