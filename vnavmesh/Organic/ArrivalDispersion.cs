using DotRecast.Core.Numerics;
using DotRecast.Detour;
using FFXIVClientStructs.FFXIV.Client.System.Framework;
using FFXIVClientStructs.FFXIV.Common.Component.BGCollision;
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

        float startDistXZ = FlatDist(from, to);
        if (startDistXZ <= rMax + 0.5f)
            return (to, false);

        float baseAngle = MathF.Atan2(from.Z - to.Z, from.X - to.X);
        float rMid = 0.5f * (rMin + rMax);
        float rSigma = MathF.Max(0.02f, 0.28f * (rMax - rMin));
        const float maxAngleOffset = 75f * (MathF.PI / 180f);
        const float angleSigma = 30f * (MathF.PI / 180f);
        float maxAllowedXZ = range > 0f ? MathF.Max(0.1f, range - 0.25f) : rMax + 0.05f;

        var filter = reachableFilter ?? DefaultFilter;
        var halfExt = new RcVec3f(1.5f, 3.0f, 1.5f);
        var nav = meshQuery.GetAttachedNavMesh();

        meshQuery.FindNearestPoly(to.SystemToRecast(), halfExt, filter, out var targetPolyRef, out var targetOnMeshRc, out _);
        if (targetPolyRef == 0)
            meshQuery.FindNearestPoly(to.SystemToRecast(), halfExt, DefaultFilter, out targetPolyRef, out targetOnMeshRc, out _);
        Vector3 targetNavAnchor = targetPolyRef != 0 ? targetOnMeshRc.RecastToSystem() : to;

        for (int attempt = 0; attempt < 8; ++attempt)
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
                continue;

            var proj = closestRc.RecastToSystem();
            if (FlatDist(proj, to) > maxAllowedXZ)
                continue;
            if (MathF.Abs(proj.Y - to.Y) > 2.2f)
                continue;
            if (avoidRadius > 0f && avoidCenter.HasValue && FlatDist(proj, avoidCenter.Value) < avoidRadius + 0.05f)
                continue;

            // 1. Navmesh boundary check: ensure no unlinked wall/cliff edge separates proj from targetNavAnchor
            if (targetPolyRef != 0 && FlatDist(targetNavAnchor, to) < 1.2f)
            {
                if (!HasNavmeshLineOfSight(nav, polyRef, proj, targetNavAnchor))
                    continue;
            }

            // 2. 3D BGCollision eye/chest-height line-of-sight check (catches stalls, counters, partitions)
            if (!HasWorldCollisionLineOfSight(proj, to))
                continue;

            return (proj, true);
        }

        return (to, false);
    }

    public static (Vector3 Target, bool Applied) SampleFlightTarget(
        VoxelMap volume,
        DtNavMeshQuery? meshQuery,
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

        if (FlatDist(from, to) <= rMax + 0.5f)
            return (to, false);

        bool goalIsGround = false;
        long targetPolyRef = 0;
        Vector3 targetNavAnchor = to;
        IDtQueryFilter activeFilter = reachableFilter ?? DefaultFilter;
        DtNavMesh? nav = null;

        if (meshQuery != null)
        {
            var halfExt = new RcVec3f(1.5f, 2.5f, 1.5f);
            meshQuery.FindNearestPoly(to.SystemToRecast(), halfExt, activeFilter, out targetPolyRef, out var targetOnMeshRc, out _);
            if (targetPolyRef == 0)
            {
                activeFilter = DefaultFilter;
                meshQuery.FindNearestPoly(to.SystemToRecast(), halfExt, activeFilter, out targetPolyRef, out targetOnMeshRc, out _);
            }
            if (targetPolyRef != 0)
            {
                targetNavAnchor = targetOnMeshRc.RecastToSystem();
                goalIsGround = FlatDist(to, targetNavAnchor) <= 1.5f && MathF.Abs(to.Y - targetNavAnchor.Y) <= 2.0f;
                nav = meshQuery.GetAttachedNavMesh();
            }
        }
        else if (ProbeDownwardClearance(volume, to, 6f) <= 2.5f)
        {
            return (to, false);
        }

        float baseAngle = MathF.Atan2(from.Z - to.Z, from.X - to.X);
        float rMid = 0.5f * (rMin + rMax);
        float rSigma = MathF.Max(0.02f, 0.28f * (rMax - rMin));
        const float maxAngleOffset = 75f * (MathF.PI / 180f);
        const float angleSigma = 30f * (MathF.PI / 180f);
        float maxAllowedXZ = range > 0f ? MathF.Max(0.1f, range - 0.25f) : rMax + 0.05f;
        var candHalfExt = new RcVec3f(1.5f, 3.0f, 1.5f);

        for (int attempt = 0; attempt < 8; ++attempt)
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

            if (goalIsGround && meshQuery != null && nav != null)
            {
                meshQuery.FindNearestPoly(candidate.SystemToRecast(), candHalfExt, activeFilter, out var polyRef, out var closestRc, out var isOverPoly);
                if (polyRef == 0 || !isOverPoly)
                    continue;

                var proj = closestRc.RecastToSystem();
                if (FlatDist(proj, to) > maxAllowedXZ)
                    continue;
                if (MathF.Abs(proj.Y - to.Y) > 1.5f)
                    continue;
                if (avoidRadius > 0f && avoidCenter.HasValue && FlatDist(proj, avoidCenter.Value) < avoidRadius + 0.05f)
                    continue;

                if (FlatDist(targetNavAnchor, to) < 1.2f && !HasNavmeshLineOfSight(nav, polyRef, proj, targetNavAnchor))
                    continue;

                if (!HasWorldCollisionLineOfSight(proj, to, verticalOffset: 0.5f))
                    continue;

                var leaf0 = volume.FindLeafVoxel(proj);
                bool hasAir = leaf0.voxel != VoxelMap.InvalidVoxel && leaf0.empty;
                if (!hasAir)
                {
                    var leafAbove = volume.FindLeafVoxel(new Vector3(proj.X, proj.Y + 1.0f, proj.Z));
                    hasAir = leafAbove.voxel != VoxelMap.InvalidVoxel && leafAbove.empty;
                }
                if (!hasAir)
                    continue;

                return (proj, true);
            }
            else
            {
                var leaf = volume.FindLeafVoxel(candidate);
                if (leaf.voxel == VoxelMap.InvalidVoxel || !leaf.empty)
                    continue;

                if (!HasWorldCollisionLineOfSight(candidate, to, verticalOffset: 0.5f))
                    continue;

                return (candidate, true);
            }
        }

        return (to, false);
    }

    private static float ProbeDownwardClearance(VoxelMap volume, Vector3 pos, float maxDepth = 6f)
    {
        float minY = pos.Y - maxDepth;
        var probe = pos;

        for (int step = 0; step < 8 && probe.Y >= minY; ++step)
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

    /// <summary>
    /// Allocation-free 2D convex-polygon portal raymarcher across DtNavMesh links.
    /// Returns false if segment startPos->endPos crosses a solid/unlinked polygon boundary edge.
    /// </summary>
    private static bool HasNavmeshLineOfSight(DtNavMesh nav, long startRef, Vector3 startPos, Vector3 endPos)
    {
        var dir = new Vector2(endPos.X - startPos.X, endPos.Z - startPos.Z);
        if (dir.LengthSquared() < 1e-4f)
            return true;

        long curRef = startRef;
        long prevRef = 0;
        float curT = 0f;

        for (int hop = 0; hop < 16 && curT < 0.995f; ++hop)
        {
            if (nav.GetTileAndPolyByRef(curRef, out var tile, out var poly).Failed())
                return false;
            if (poly.GetPolyType() == DtPolyTypes.DT_POLYTYPE_OFFMESH_CONNECTION)
                return false;

            int nv = poly.vertCount;
            float tExit = 1.0f;
            int exitEdge = -1;

            // Detour polygons are clockwise in XZ when viewed from +Y; compute ray exit parameter across convex edges
            for (int e = 0; e < nv; ++e)
            {
                int i0 = poly.verts[e] * 3;
                int i1 = poly.verts[(e + 1) % nv] * 3;
                var v0 = new Vector2(tile.data.verts[i0], tile.data.verts[i0 + 2]);
                var v1 = new Vector2(tile.data.verts[i1], tile.data.verts[i1 + 2]);
                var edge = v1 - v0;

                // Cross2D(edge, p - v0): check signed half-plane of ray direction relative to edge
                float denom = Cross2D(edge, dir);
                float numer = Cross2D(v0 - new Vector2(startPos.X, startPos.Z), edge);

                if (MathF.Abs(denom) < 1e-6f)
                    continue;

                float t = numer / denom;
                // Exiting edge has ray crossing from interior toward exterior
                if (denom > 0f)
                {
                    if (t >= curT - 1e-3f && t < tExit)
                    {
                        tExit = t;
                        exitEdge = e;
                    }
                }
            }

            if (tExit >= 0.995f || exitEdge < 0)
                return true;

            // Find neighbor polygon linked across exitEdge (checking sub-edge bmin/bmax on tile seams)
            long nextRef = 0;
            var hitXZ = new Vector2(startPos.X, startPos.Z) + dir * tExit;
            int ei0 = poly.verts[exitEdge] * 3;
            int ei1 = poly.verts[(exitEdge + 1) % nv] * 3;
            var ev0 = new Vector2(tile.data.verts[ei0], tile.data.verts[ei0 + 2]);
            var ev1 = new Vector2(tile.data.verts[ei1], tile.data.verts[ei1 + 2]);
            var eVec = ev1 - ev0;
            float eLenSq = eVec.LengthSquared();
            float edgeU = eLenSq > 1e-6f ? Math.Clamp(Vector2.Dot(hitXZ - ev0, eVec) / eLenSq, 0f, 1f) : 0.5f;

            for (int l = tile.polyLinks[poly.index]; l != DtNavMesh.DT_NULL_LINK; l = tile.links[l].next)
            {
                var link = tile.links[l];
                if (link.edge != exitEdge || link.refs == 0 || link.refs == prevRef)
                    continue;

                if (link.side != 0xff && (link.bmin != 0 || link.bmax != 255))
                {
                    float uMin = (link.bmin / 255f) - 0.03f;
                    float uMax = (link.bmax / 255f) + 0.03f;
                    if (edgeU < uMin || edgeU > uMax)
                        continue;
                }

                nextRef = link.refs;
                break;
            }

            if (nextRef == 0)
                return false;

            prevRef = curRef;
            curRef = nextRef;
            curT = MathF.Max(curT + 1e-3f, tExit);
        }

        return curT >= 0.995f;
    }

    private static unsafe bool HasWorldCollisionLineOfSight(Vector3 candidate, Vector3 target, float verticalOffset = 1.35f)
    {
        var fwk = Framework.Instance();
        if (fwk == null || fwk->BGCollisionModule == null)
            return true;

        var origin = new Vector3(candidate.X, candidate.Y + verticalOffset, candidate.Z);
        var aim = new Vector3(target.X, target.Y + verticalOffset, target.Z);
        var delta = aim - origin;
        float dist = delta.Length();

        // Leave 0.42y margin around target center so we do not hit the target object/node's own static collider
        float testDist = dist - 0.42f;
        if (testDist <= 0.15f)
            return true;

        var dir = delta / dist;
        if (BGCollisionModule.RaycastMaterialFilter(origin, dir, out var hit, testDist))
        {
            if (hit.Distance < testDist)
                return false;
        }

        return true;
    }

    private static float Cross2D(Vector2 a, Vector2 b) => a.X * b.Y - a.Y * b.X;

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
