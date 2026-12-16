using DotRecast.Core.Numerics;
using DotRecast.Detour;
using System.Collections.Generic;
using System.Numerics;

namespace Navmesh.Organic;

public sealed class OrganicQueryFilter : IDtQueryFilter
{
    private readonly IDtQueryFilter _inner;
    private readonly OrganicConfigSnapshot _cfg;
    private readonly RotatedSimplexField _simplex;
    private readonly PheromoneSnapshot _pheromone;
    private readonly HashSet<long>? _penalizedPolys;
    private readonly float _homotopyPenalty;

    public OrganicQueryFilter(
        IDtQueryFilter inner,
        in OrganicConfigSnapshot cfg,
        in RotatedSimplexField simplex,
        in PheromoneSnapshot pheromone,
        HashSet<long>? penalizedPolys = null,
        float homotopyPenalty = 1f)
    {
        _inner = inner;
        _cfg = cfg;
        _simplex = simplex;
        _pheromone = pheromone;
        _penalizedPolys = penalizedPolys;
        _homotopyPenalty = homotopyPenalty;
    }

    public OrganicQueryFilter WithHomotopyPenalty(HashSet<long> penalizedPolys, float penalty)
        => new(_inner, _cfg, _simplex, _pheromone, penalizedPolys, penalty);

    public bool PassFilter(long refs, DtMeshTile tile, DtPoly poly)
        => _inner.PassFilter(refs, tile, poly);

    public float GetCost(
        RcVec3f pa, RcVec3f pb,
        long prevRef, DtMeshTile prevTile, DtPoly prevPoly,
        long curRef, DtMeshTile curTile, DtPoly curPoly,
        long nextRef, DtMeshTile nextTile, DtPoly nextPoly)
    {
        float baseCost = _inner.GetCost(pa, pb, prevRef, prevTile, prevPoly, curRef, curTile, curPoly, nextRef, nextTile, nextPoly);

        // Preserve special off-mesh transitions (Warp, ClientPath, Shortcut) untouched
        var curArea = (Navmesh.AreaId)curPoly.GetArea();
        var nextArea = (Navmesh.AreaId)(nextPoly?.GetArea() ?? 0);
        if ((curArea ^ nextArea) == Navmesh.AreaId.Endpoint)
            return baseCost;

        float mult = 1.0f;

        if (_cfg.EnableSimplexPheromone)
        {
            var p = new Vector3(0.5f * (pa.X + pb.X), 0.5f * (pa.Y + pb.Y), 0.5f * (pa.Z + pb.Z));
            float effAlpha = _cfg.SimplexAmplitude * _cfg.RandomnessMultiplier;
            if (effAlpha > 0f)
            {
                float simplex01 = 0.5f * (_simplex.Sample(p) + 1f); // [0, 1] -> strictly admissible
                mult += effAlpha * simplex01;
            }
            if (_cfg.PheromoneWeight > 0f && !_pheromone.IsEmpty)
                mult += _cfg.PheromoneWeight * _pheromone.Sample(p);
        }

        if (_cfg.EnableTerrainDesirePath && Navmesh.TryGetTerrainMetrics(curPoly.flags, out var clearance01, out var roughness01))
        {
            float edge = 1f - clearance01;
            float edgePenalty = edge * edge * _cfg.TerrainClearanceWeight;
            float roughPenalty = roughness01 * _cfg.TerrainRoughnessWeight;
            mult += edgePenalty + roughPenalty;
        }

        if (_penalizedPolys != null && _penalizedPolys.Contains(curRef))
            mult *= _homotopyPenalty;

        return baseCost * mult;
    }
}
