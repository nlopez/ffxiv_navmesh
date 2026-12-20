using Navmesh.NavVolume;
using System;
using System.Collections.Generic;
using System.Numerics;

namespace Navmesh.Organic;

public sealed class FlightProfile
{
    private const float MaxProbeDepth = 48.0f;

    private struct ColumnClearance
    {
        public float MaxEmptyY;
        public float SolidY;
        public bool HitSolid;
    }

    private readonly VoxelMap _volume;
    private readonly Vector3 _startPos;
    private readonly Vector3 _goalPos;
    private readonly float _totalFlightXZ;
    private readonly OrganicConfigSnapshot _cfg;
    private readonly RotatedSimplexField _simplex;
    private readonly PheromoneSnapshot _pheromone;
    private readonly Gpu.EsdfField? _esdf;
    private readonly bool _goalIsGround;
    private readonly bool _pheromoneEnabled;
    private readonly bool _esdfEnabled;
    private readonly bool _stayUnderwater;
    private readonly float _underwaterSafeCeilingY;
    private readonly float _invScaleH;
    private readonly float _maxGroundPenaltyClearance;
    private readonly float _refCeiling;
    private readonly float _doubleCruiseClearance;
    private readonly float _invEsdfRadius;
    private readonly Dictionary<long, ColumnClearance> _columnCache = new(512);
    private readonly Dictionary<long, float> _clearanceCache = new();

    public bool UseAnisotropicLimits => _cfg.EnableAnisotropicFlight && _totalFlightXZ >= 18f;
    public float HeuristicWeight { get; }

    public FlightProfile(
        VoxelMap volume,
        Vector3 startPos,
        Vector3 goalPos,
        in OrganicConfigSnapshot cfg,
        in RotatedSimplexField simplex,
        in PheromoneSnapshot pheromone,
        Gpu.EsdfField? esdf = null,
        float? diveCeilingY = null)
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
        _pheromoneEnabled = _cfg.EnableSimplexPheromone && _cfg.PheromoneWeight > 0f && !_pheromone.IsEmpty;
        _esdfEnabled = _cfg.EnableEsdfWallRepulsion && _esdf != null && _esdf.Has3D && _cfg.EsdfFlightRepulsionRadius > 0.1f && _cfg.EsdfFlightRepulsionWeight > 0f;
        _stayUnderwater = diveCeilingY.HasValue && startPos.Y < diveCeilingY.Value - 1.0f && goalPos.Y < diveCeilingY.Value - 1.0f;
        _underwaterSafeCeilingY = _stayUnderwater ? diveCeilingY!.Value - 2.5f : float.PositiveInfinity;

        float scaleH = MathF.Max(2f, _cfg.FlightCruiseClearance * 0.45f);
        _invScaleH = 1f / scaleH;
        _maxGroundPenaltyClearance = scaleH * 6.0f;
        _refCeiling = MathF.Max(_startPos.Y, _goalPos.Y) + _cfg.FlightCruiseClearance + 18f;
        if (_stayUnderwater)
            _refCeiling = MathF.Min(_refCeiling, _underwaterSafeCeilingY);
        _doubleCruiseClearance = _cfg.FlightCruiseClearance * 2.0f;
        _invEsdfRadius = _cfg.EsdfFlightRepulsionRadius > 0.1f ? 1f / _cfg.EsdfFlightRepulsionRadius : 0f;

        float w = 1.0f;
        if (_cfg.EnableSimplexPheromone)
            w += 0.10f * MathF.Min(1.5f, _cfg.RandomnessMultiplier);
        if (UseAnisotropicLimits)
            w += MathF.Min(0.35f, 0.11f * _cfg.FlightGroundPenaltyWeight) + 0.30f;
        else if (_cfg.EnableSimplexPheromone)
            w += 0.12f;
        HeuristicWeight = Math.Clamp(w, 0.999f, 1.75f);
    }

    public float EvaluateEdgeCost(Vector3 fromPos, Vector3 toPos, float baseDistance)
    {
        if (baseDistance <= 1e-4f)
            return 0f;

        var mid = 0.5f * (fromPos + toPos);
        float mult = 1.0f;

        float midEsdfDist = 0f;
        bool hasMidEsdf = _esdfEnabled && _esdf!.Sample3DDistanceFast(mid, out midEsdfDist);
        float toUpClear;
        if (_esdfEnabled && _esdf!.Sample3DDistanceFast(toPos, out float toEsdfDist) && toEsdfDist >= 6.0f)
            toUpClear = 6.0f;
        else
            toUpClear = VoxelSearch.ProbeUpwardClearance(_volume, toPos, 6.0f);

        float upClear = toUpClear;
        if (baseDistance > 4f)
        {
            float midUpClear = (hasMidEsdf && midEsdfDist >= 6.0f)
                ? 6.0f
                : VoxelSearch.ProbeUpwardClearance(_volume, mid, 6.0f);
            upClear = MathF.Min(toUpClear, midUpClear);
        }
        float headroomPenalty = 0f;
        if (upClear < 2.2f)
        {
            float deficit = 1f - Math.Clamp(upClear / 2.2f, 0f, 1f);
            headroomPenalty = 2.5f + 3.5f * deficit;
        }
        mult += headroomPenalty;

        if (_stayUnderwater && (toPos.Y > _underwaterSafeCeilingY || mid.Y > _underwaterSafeCeilingY))
        {
            float aboveDive = MathF.Max(toPos.Y, mid.Y) - _underwaterSafeCeilingY;
            mult += 6.0f + aboveDive * 0.5f;
        }

        if (_cfg.EnableSimplexPheromone)
        {
            float simplex01 = 0.5f * (_simplex.Sample(mid) + 1f);
            mult += 0.18f * _cfg.RandomnessMultiplier * simplex01;
            if (_pheromoneEnabled)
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

            float liftoffFactor = Math.Clamp(1f - distFromStartXZ * (1f / 20f), 0f, 1f);
            float landingFactor = _goalIsGround ? Math.Clamp(1f - distToGoalXZ * (1f / 28f), 0f, 1f) : Math.Clamp(1f - distToGoalXZ * (1f / 16f), 0f, 1f);

            float hClear = baseDistance <= 4f
                ? GetGroundClearance(toPos)
                : MathF.Min(GetGroundClearance(mid), GetGroundClearance(toPos));
            float takeoffFade = Math.Clamp((distFromStartXZ - 3f) * (1f / 8f), 0f, 1f);
            float landingFade = _goalIsGround ? Math.Clamp((distToGoalXZ - 10f) * (1f / 14f), 0f, 1f) : Math.Clamp((distToGoalXZ - 3f) * (1f / 6f), 0f, 1f);
            float endFade = MathF.Min(takeoffFade, landingFade);

            // Cruise potential well: repel from ground/treetops in cruise, relax near takeoff/landing
            float ceilingGroundScale = upClear < 6.0f ? Math.Clamp((upClear - 2.5f) / 3.5f, 0.1f, 1f) : 1f;
            float groundPenalty = endFade > 0f && hClear < _maxGroundPenaltyClearance
                ? endFade * ceilingGroundScale * _cfg.FlightGroundPenaltyWeight * MathF.Exp(-hClear * _invScaleH)
                : 0f;
            if (_stayUnderwater)
                groundPenalty *= Math.Clamp((_underwaterSafeCeilingY - toPos.Y) / 6.0f, 0f, 1f);

            // Mild ceiling penalty to settle into a bounded cruise band
            float excessClear = MathF.Max(0f, hClear - _doubleCruiseClearance);
            float excessAbs = MathF.Max(0f, toPos.Y - _refCeiling);
            float ceilingPenalty = _cfg.FlightCeilingPenaltyWeight * (MathF.Max(excessClear, excessAbs) * (1f / 16f));

            // Liftoff climb discount: waive pitch penalty when ascending during takeoff below cruise height
            float absSinPitch = MathF.Abs(sinPitch);
            float pitchPenalty;
            if (liftoffFactor > 0f && dy > 0f && hClear < _cfg.FlightCruiseClearance)
                pitchPenalty = 0.02f * absSinPitch;
            else if (landingFactor > 0f && dy < 0f)
                pitchPenalty = 0.08f * absSinPitch;
            else
                pitchPenalty = 0.30f * absSinPitch;

            if (absSinPitch > 0.78f && distFromStartXZ > 4f && distToGoalXZ > 4f)
                pitchPenalty += 0.85f * (absSinPitch - 0.78f) * (1f / 0.22f);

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

        if (_esdfEnabled)
        {
            if (hasMidEsdf && midEsdfDist < _cfg.EsdfFlightRepulsionRadius)
            {
                float esdfStartFade = Math.Clamp((FlatDist(mid, _startPos) - 2.5f) * (1f / 5.0f), 0f, 1f);
                float esdfGoalFade = _goalIsGround ? Math.Clamp((FlatDist(mid, _goalPos) - 10f) * (1f / 14f), 0f, 1f) : Math.Clamp((FlatDist(mid, _goalPos) - 2.5f) * (1f / 5.0f), 0f, 1f);
                float esdfEndFade = MathF.Min(esdfStartFade, esdfGoalFade);
                float u = 1f - midEsdfDist * _invEsdfRadius;
                mult += esdfEndFade * 0.65f * _cfg.EsdfFlightRepulsionWeight * u * u;
            }
        }

        return baseDistance * mult;
    }

    public float GetGroundClearance(Vector3 pos)
    {
        int cx = (int)MathF.Floor(pos.X * 0.25f);
        int cz = (int)MathF.Floor(pos.Z * 0.25f);
        long colKey = PackColumnKey(cx, cz);

        if (_columnCache.TryGetValue(colKey, out var col))
        {
            if (pos.Y > col.SolidY && pos.Y <= col.MaxEmptyY)
            {
                float clear = pos.Y - col.SolidY;
                if (col.HitSolid || clear >= MaxProbeDepth)
                    return MathF.Min(MaxProbeDepth, clear);

                float minY = pos.Y - MaxProbeDepth;
                ProbeDownwardInterval(_volume, pos.X, pos.Z, col.SolidY - 0.1f, minY, out float hitY, out bool hitSolid);
                col.SolidY = hitY;
                col.HitSolid = hitSolid;
                _columnCache[colKey] = col;
                return MathF.Min(MaxProbeDepth, pos.Y - hitY);
            }

            if (pos.Y > col.MaxEmptyY)
            {
                float probeFloor = pos.Y - MaxProbeDepth;
                float minY = MathF.Max(probeFloor, col.MaxEmptyY);
                ProbeDownwardInterval(_volume, pos.X, pos.Z, pos.Y, minY, out float hitY, out bool hitSolid);
                if (hitSolid)
                {
                    float clear = MathF.Max(0f, pos.Y - hitY);
                    if (clear > 0f)
                        _columnCache[colKey] = new ColumnClearance { MaxEmptyY = pos.Y, SolidY = hitY, HitSolid = true };
                    return clear;
                }

                if (probeFloor > col.MaxEmptyY)
                {
                    _columnCache[colKey] = new ColumnClearance { MaxEmptyY = pos.Y, SolidY = hitY, HitSolid = false };
                    return MathF.Min(MaxProbeDepth, pos.Y - hitY);
                }

                col.MaxEmptyY = pos.Y;
                if (!col.HitSolid && pos.Y - col.SolidY < MaxProbeDepth && col.SolidY > probeFloor)
                {
                    ProbeDownwardInterval(_volume, pos.X, pos.Z, col.SolidY - 0.1f, probeFloor, out float extHitY, out bool extHitSolid);
                    col.SolidY = extHitY;
                    col.HitSolid = extHitSolid;
                }
                _columnCache[colKey] = col;
                return MathF.Min(MaxProbeDepth, pos.Y - col.SolidY);
            }

            int cy = (int)MathF.Floor(pos.Y * 0.125f);
            long key3D = PackCellKey(cx, cy, cz);
            if (_clearanceCache.TryGetValue(key3D, out float cached3D))
                return cached3D;

            float clearance3D = ProbeDownwardClearance(pos);
            _clearanceCache[key3D] = clearance3D;
            return clearance3D;
        }

        ProbeDownwardInterval(_volume, pos.X, pos.Z, pos.Y, pos.Y - MaxProbeDepth, out float initHitY, out bool initHitSolid);
        _columnCache[colKey] = new ColumnClearance { MaxEmptyY = pos.Y, SolidY = initHitY, HitSolid = initHitSolid };
        return MathF.Min(MaxProbeDepth, pos.Y - initHitY);
    }

    private float ProbeDownwardClearance(Vector3 pos)
    {
        ProbeDownwardInterval(_volume, pos.X, pos.Z, pos.Y, pos.Y - MaxProbeDepth, out float hitY, out _);
        return MathF.Min(MaxProbeDepth, MathF.Max(0f, pos.Y - hitY));
    }

    private static void ProbeDownwardInterval(VoxelMap volume, float x, float z, float startY, float minY, out float hitY, out bool hitSolid)
    {
        var probe = new Vector3(x, startY, z);

        for (int step = 0; step < 32 && probe.Y >= minY; ++step)
        {
            var leaf = volume.FindLeafVoxel(probe);
            if (leaf.voxel == VoxelMap.InvalidVoxel)
                break;

            var bounds = volume.VoxelBounds(leaf.voxel, 0f);
            if (!leaf.empty)
            {
                hitY = step == 0 ? startY : MathF.Min(startY, bounds.max.Y);
                hitSolid = true;
                return;
            }

            probe.Y = bounds.min.Y - 0.1f;
        }

        hitY = minY;
        hitSolid = false;
    }

    private static long PackColumnKey(int cx, int cz) => ((long)cx << 32) | (uint)cz;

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
