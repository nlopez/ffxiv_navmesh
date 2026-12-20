using DotRecast.Core.Numerics;
using DotRecast.Detour;
using Navmesh.NavVolume;
using System;
using System.Collections.Generic;
using System.Numerics;

namespace Navmesh.Organic;

public static class ArrivalDispersion
{
    private static readonly IDtQueryFilter DefaultFilter = new DtQueryDefaultFilter();

    public static (Vector3 Target, bool Applied, bool CrowdRelocated) SampleGroundTarget(
        DtNavMeshQuery meshQuery,
        IDtQueryFilter? reachableFilter,
        Vector3 from,
        Vector3 to,
        float range,
        in OrganicConfigSnapshot cfg,
        Random rng,
        Vector3? avoidCenter = null,
        float avoidRadius = 0f,
        Gpu.EsdfField? esdf = null,
        ArrivalCrowdContext? crowdContext = null,
        int crowdRetryLevel = 0,
        bool isMounted = false)
    {
        if (crowdRetryLevel < 2
            && cfg.EnableOrganicMovement
            && crowdContext is { Anchor: { } anchor, OtherPlayers.Length: > 0 }
            && cfg.ShouldAvoidPlayersAt(anchor.Kind)
            && FlatDist(from, to) > (anchor.Kind == ArrivalAnchorKind.GatheringPoint ? 2.2f : 1.0f))
        {
            if (TryFindUnoccupiedArrivalSpot(
                meshQuery,
                reachableFilter,
                volume: null,
                esdf,
                from,
                to,
                to,
                range,
                cfg,
                anchor,
                crowdContext.Value.OtherPlayers,
                rng,
                requireFlightLandingClearance: false,
                alreadyRelocated: false,
                out var relocated,
                out _,
                out _,
                avoidCenter,
                avoidRadius,
                crowdRetryLevel,
                isMounted))
            {
                return (relocated, true, true);
            }
        }

        bool centeredAnchorRange = range > 0f
            && crowdContext is { Anchor: { Kind: not ArrivalAnchorKind.DestinationSpot } rangeAnchor }
            && FlatDist(to, rangeAnchor.Position) <= 1.0f
            && FlatDist(from, to) > range;
        if (crowdRetryLevel < 2
            && cfg.EnableOrganicMovement
            && cfg.EnableArrivalDispersion
            && cfg.RandomnessMultiplier > 0.01f
            && crowdContext is { Anchor: { } dispAnchor }
            && dispAnchor.Kind != ArrivalAnchorKind.DestinationSpot
            && (centeredAnchorRange
                || (range <= 0f
                    && cfg.ShouldAvoidPlayersAt(dispAnchor.Kind)
                    && (FlatDist(to, dispAnchor.Position) <= 1.0f
                        || (crowdRetryLevel == 0
                            && dispAnchor.Kind is ArrivalAnchorKind.InteractableNpc or ArrivalAnchorKind.InteractableObject
                            && FlatDist(to, dispAnchor.Position) <= 4.0f)))))
        {
            if (TrySampleAnchorArrivalSpot(
                meshQuery,
                reachableFilter,
                volume: null,
                esdf,
                from,
                to,
                range,
                cfg,
                dispAnchor,
                crowdContext.Value.OtherPlayers,
                rng,
                requireFlightLandingClearance: false,
                out var dispersed,
                avoidCenter,
                avoidRadius,
                crowdRetryLevel,
                isMounted: isMounted))
            {
                return (dispersed, true, centeredAnchorRange ? crowdContext.Value.OtherPlayers.Length > 0 : true);
            }
        }

        // Range arrival next to an anchor object, approached from beyond the band: if dispersion can't place us, pin
        // to the caller's exact point (Applied => destTolerance 0) instead of stopping anywhere within `range` of it,
        // which could leave us on the far side of the point, farther from the object than the caller intended.
        bool anchorBanded = TryGetRangeAnchorBand(crowdContext, to, range, out var bandAnchor, out float bandMin, out float bandMax);
        bool pinToPoint = anchorBanded && FlatDist(from, bandAnchor) > bandMax;

        if (!cfg.EnableArrivalDispersion || cfg.RandomnessMultiplier <= 0.01f)
            return (to, pinToPoint, false);

        if (!ComputeAnnulus(range, cfg, out float rMin, out float rMax))
            return (to, pinToPoint, false);

        if (range > 0f && crowdContext is { Anchor: { Kind: not ArrivalAnchorKind.DestinationSpot } centeredAnchor } && FlatDist(to, centeredAnchor.Position) <= 1.0f)
        {
            if (FlatDist(from, to) <= range)
                return (to, false, false);

            float anchorClearance = Math.Clamp(centeredAnchor.HitboxRadius, 0.4f, 2.0f) + 0.25f;
            rMin = MathF.Min(rMax, MathF.Max(rMin, anchorClearance));
        }

        float startDistXZ = FlatDist(from, to);
        if (startDistXZ <= rMax + 0.5f)
            return (to, pinToPoint, false);

        float baseAngle = anchorBanded && FlatDist(to, bandAnchor) > 1.0f
            ? MathF.Atan2(bandAnchor.Z - to.Z, bandAnchor.X - to.X)
            : MathF.Atan2(from.Z - to.Z, from.X - to.X);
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

        bool preferCrowdClear = range > 0f && crowdRetryLevel < 2 && crowdContext is { OtherPlayers.Length: > 0 };
        var crowdPlayers = preferCrowdClear ? crowdContext!.Value.OtherPlayers : [];
        Vector3? bestFallback = null;
        float bestFallbackClear = -1f;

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
            if (anchorBanded && !WithinBand(FlatDist(proj, bandAnchor), bandMin, bandMax))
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

            if (preferCrowdClear)
            {
                float cDist = MinFlatDist(proj, crowdPlayers);
                if (cDist >= 1.5f)
                    return (proj, true, false);
                if (cDist > bestFallbackClear)
                {
                    bestFallbackClear = cDist;
                    bestFallback = proj;
                }
                continue;
            }

            return (proj, true, false);
        }

        if (bestFallback.HasValue)
            return (bestFallback.Value, true, false);

        return (to, pinToPoint, false);
    }

    public static (Vector3 Target, bool Applied, bool CrowdRelocated) SampleFlightTarget(
        VoxelMap volume,
        DtNavMeshQuery? meshQuery,
        IDtQueryFilter? reachableFilter,
        Vector3 from,
        Vector3 to,
        float range,
        in OrganicConfigSnapshot cfg,
        Random rng,
        Vector3? avoidCenter = null,
        float avoidRadius = 0f,
        Gpu.EsdfField? esdf = null,
        ArrivalCrowdContext? crowdContext = null,
        int crowdRetryLevel = 0,
        bool isMounted = false)
    {
        if (crowdRetryLevel < 2
            && meshQuery != null
            && cfg.EnableOrganicMovement
            && crowdContext is { Anchor: { } anchor, OtherPlayers.Length: > 0 }
            && cfg.ShouldAvoidPlayersAt(anchor.Kind)
            && FlatDist(from, to) > 2.2f)
        {
            if (TryFindUnoccupiedArrivalSpot(
                meshQuery,
                reachableFilter,
                volume,
                esdf,
                from,
                to,
                to,
                range,
                cfg,
                anchor,
                crowdContext.Value.OtherPlayers,
                rng,
                requireFlightLandingClearance: true,
                alreadyRelocated: false,
                out var relocated,
                out _,
                out _,
                avoidCenter,
                avoidRadius,
                crowdRetryLevel,
                isMounted))
            {
                if (TryGetHoverFloorY(meshQuery, reachableFilter, to, out float origHoverFloorY))
                    relocated = ResolveHoverTarget(to, relocated, origHoverFloorY, volume);
                return (relocated, true, true);
            }
        }

        bool centeredAnchorRange = range > 0f
            && crowdContext is { Anchor: { Kind: not ArrivalAnchorKind.DestinationSpot } rangeAnchor }
            && FlatDist(to, rangeAnchor.Position) <= 1.0f
            && FlatDist(from, to) > range;
        if (meshQuery != null
            && crowdRetryLevel < 2
            && cfg.EnableOrganicMovement
            && cfg.EnableArrivalDispersion
            && cfg.RandomnessMultiplier > 0.01f
            && crowdContext is { Anchor: { } dispAnchor }
            && dispAnchor.Kind != ArrivalAnchorKind.DestinationSpot
            && (centeredAnchorRange
                || (range <= 0f
                    && cfg.ShouldAvoidPlayersAt(dispAnchor.Kind)
                    && (FlatDist(to, dispAnchor.Position) <= 1.0f
                        || (crowdRetryLevel == 0
                            && dispAnchor.Kind is ArrivalAnchorKind.InteractableNpc or ArrivalAnchorKind.InteractableObject
                            && FlatDist(to, dispAnchor.Position) <= 4.0f)))))
        {
            if (TrySampleAnchorArrivalSpot(
                meshQuery,
                reachableFilter,
                volume,
                esdf,
                from,
                to,
                range,
                cfg,
                dispAnchor,
                crowdContext.Value.OtherPlayers,
                rng,
                requireFlightLandingClearance: true,
                out var dispersed,
                avoidCenter,
                avoidRadius,
                crowdRetryLevel,
                isMounted: isMounted))
            {
                if (TryGetHoverFloorY(meshQuery, reachableFilter, to, out float origHoverFloorY))
                    dispersed = ResolveHoverTarget(to, dispersed, origHoverFloorY, volume);
                return (dispersed, true, centeredAnchorRange ? crowdContext.Value.OtherPlayers.Length > 0 : true);
            }
        }

        // Range arrival next to an anchor object, approached from beyond the band: if dispersion can't place us, pin
        // to the caller's exact point (Applied => destTolerance 0) instead of stopping anywhere within `range` of it,
        // which could leave us on the far side of the point, farther from the object than the caller intended.
        bool anchorBanded = TryGetRangeAnchorBand(crowdContext, to, range, out var bandAnchor, out float bandMin, out float bandMax);
        bool pinToPoint = anchorBanded && FlatDist(from, bandAnchor) > bandMax;

        if (!cfg.EnableArrivalDispersion || cfg.RandomnessMultiplier <= 0.01f)
            return (to, pinToPoint, false);

        if (!ComputeAnnulus(range, cfg, out float rMin, out float rMax))
            return (to, pinToPoint, false);

        if (range > 0f && crowdContext is { Anchor: { Kind: not ArrivalAnchorKind.DestinationSpot } centeredAnchor } && FlatDist(to, centeredAnchor.Position) <= 1.0f)
        {
            if (FlatDist(from, to) <= range)
                return (to, false, false);

            float anchorClearance = Math.Clamp(centeredAnchor.HitboxRadius, 0.4f, 2.0f) + 0.25f;
            rMin = MathF.Min(rMax, MathF.Max(rMin, anchorClearance));
        }

        if (FlatDist(from, to) <= rMax + 0.5f)
            return (to, pinToPoint, false);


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
            return (to, pinToPoint, false);
        }

        float baseAngle = anchorBanded && FlatDist(to, bandAnchor) > 1.0f
            ? MathF.Atan2(bandAnchor.Z - to.Z, bandAnchor.X - to.X)
            : MathF.Atan2(from.Z - to.Z, from.X - to.X);
        float rMid = 0.5f * (rMin + rMax);
        float rSigma = MathF.Max(0.02f, 0.28f * (rMax - rMin));
        const float maxAngleOffset = 75f * (MathF.PI / 180f);
        const float angleSigma = 30f * (MathF.PI / 180f);
        float maxAllowedXZ = range > 0f ? MathF.Max(0.1f, range - 0.25f) : rMax + 0.05f;
        var candHalfExt = new RcVec3f(1.5f, 3.0f, 1.5f);

        bool preferCrowdClear = range > 0f && crowdRetryLevel < 2 && crowdContext is { OtherPlayers.Length: > 0 };
        var crowdPlayers = preferCrowdClear ? crowdContext!.Value.OtherPlayers : [];
        Vector3? bestFallback = null;
        float bestFallbackClear = -1f;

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
                if (anchorBanded && !WithinBand(FlatDist(proj, bandAnchor), bandMin, bandMax))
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

                if (preferCrowdClear)
                {
                    float cDist = MinFlatDist(proj, crowdPlayers);
                    if (cDist >= 1.5f)
                        return (proj, true, false);
                    if (cDist > bestFallbackClear)
                    {
                        bestFallbackClear = cDist;
                        bestFallback = proj;
                    }
                    continue;
                }

                return (proj, true, false);
            }
            else
            {
                if (anchorBanded && !WithinBand(FlatDist(candidate, bandAnchor), bandMin, bandMax))
                    continue;

                var leaf = volume.FindLeafVoxel(candidate);
                if (leaf.voxel == VoxelMap.InvalidVoxel || !leaf.empty)
                    continue;

                if (!HasWorldCollisionLineOfSight(candidate, to, verticalOffset: 0.5f))
                    continue;

                if (preferCrowdClear)
                {
                    float cDist = MinFlatDist(candidate, crowdPlayers);
                    if (cDist >= 1.5f)
                        return (candidate, true, false);
                    if (cDist > bestFallbackClear)
                    {
                        bestFallbackClear = cDist;
                        bestFallback = candidate;
                    }
                    continue;
                }

                return (candidate, true, false);
            }
        }

        if (bestFallback.HasValue)
            return (bestFallback.Value, true, false);

        return (to, pinToPoint, false);
    }

    public static bool TrySampleAnchorArrivalSpot(
        DtNavMeshQuery meshQuery,
        IDtQueryFilter? reachableFilter,
        VoxelMap? volume,
        Gpu.EsdfField? esdf,
        Vector3 approachFrom,
        Vector3 originalDest,
        float range,
        in OrganicConfigSnapshot cfg,
        in ArrivalAnchorInfo anchor,
        ReadOnlySpan<Vector3> otherPlayers,
        Random rng,
        bool requireFlightLandingClearance,
        out Vector3 dispersedTarget,
        Vector3? avoidCenter = null,
        float avoidRadius = 0f,
        int crowdRetryLevel = 0,
        bool isMounted = false)
    {
        dispersedTarget = originalDest;

        bool isGathering = anchor.Kind == ArrivalAnchorKind.GatheringPoint;
        bool isAetheryte = anchor.Kind == ArrivalAnchorKind.Aetheryte;
        bool isInteractableObj = anchor.Kind == ArrivalAnchorKind.InteractableObject;
        float origAnchorDist = FlatDist(originalDest, anchor.Position);
        bool isOffsetStanding = !isGathering && !isAetheryte && origAnchorDist > 1.0f && origAnchorDist <= 4.0f;

        if (crowdRetryLevel >= 2
            || !cfg.EnableArrivalDispersion
            || cfg.RandomnessMultiplier <= 0.01f
            || (range <= 0f && !cfg.ShouldAvoidPlayersAt(anchor.Kind))
            || anchor.Kind == ArrivalAnchorKind.DestinationSpot
            || (range > 0f && origAnchorDist > 1.0f)
            || (origAnchorDist > 1.0f && (!isOffsetStanding || crowdRetryLevel >= 1))
            || FlatDist(approachFrom, isOffsetStanding ? originalDest : anchor.Position) <= (range > 0f ? MathF.Min(2.2f, range) : 2.2f))
            return false;

        IDtQueryFilter activeFilter = reachableFilter ?? DefaultFilter;
        var anchorHalfExt = new RcVec3f(2.0f, 3.0f, 2.0f);
        var wideHalfExt = new RcVec3f(4.0f, 3.5f, 4.0f);
        meshQuery.FindNearestPoly(originalDest.SystemToRecast(), anchorHalfExt, activeFilter, out long targetPolyRef, out var targetOnMeshRc, out _);
        if (targetPolyRef == 0)
            meshQuery.FindNearestPoly(anchor.Position.SystemToRecast(), anchorHalfExt, activeFilter, out targetPolyRef, out targetOnMeshRc, out _);
        if (targetPolyRef == 0)
        {
            meshQuery.FindNearestPoly(originalDest.SystemToRecast(), wideHalfExt, activeFilter, out targetPolyRef, out targetOnMeshRc, out _);
            if (targetPolyRef == 0)
                meshQuery.FindNearestPoly(anchor.Position.SystemToRecast(), wideHalfExt, activeFilter, out targetPolyRef, out targetOnMeshRc, out _);
        }
        if (targetPolyRef == 0 && !ReferenceEquals(activeFilter, DefaultFilter))
        {
            activeFilter = DefaultFilter;
            meshQuery.FindNearestPoly(originalDest.SystemToRecast(), anchorHalfExt, activeFilter, out targetPolyRef, out targetOnMeshRc, out _);
            if (targetPolyRef == 0)
                meshQuery.FindNearestPoly(anchor.Position.SystemToRecast(), anchorHalfExt, activeFilter, out targetPolyRef, out targetOnMeshRc, out _);
        }
        if (targetPolyRef == 0)
            return false;

        var targetNavAnchor = targetOnMeshRc.RecastToSystem();
        float refY = targetNavAnchor.Y;
        float maxBelowY = isGathering ? 3.5f : 2.5f;
        float maxAboveY = requireFlightLandingClearance ? 6.5f : (isGathering ? 4.5f : 3.0f);
        float minUpClear = (requireFlightLandingClearance && volume != null) ? ComputeMinFlightUpwardClearance(volume, targetNavAnchor) : 2.2f;
        var nav = meshQuery.GetAttachedNavMesh();
        var candHalfExt = new RcVec3f(0.6f, 2.5f, 0.6f);

        if (isOffsetStanding)
        {
            float offNodeR = Math.Clamp(anchor.HitboxRadius, 0.4f, 2.0f);
            float offRMin = MathF.Max(offNodeR + 0.45f, 1.00f);
            float offBaseRMax = MathF.Min(MathF.Max(2.70f, offNodeR + 2.0f), 3.35f);
            float maxAnchorDist = MathF.Max(offBaseRMax, origAnchorDist + (isMounted ? 0.85f : 0.60f));
            float offRMinSample = isMounted ? 0.65f : 0.45f;
            float offRMaxSample = isMounted ? 1.80f : 1.25f;
            float offRMid = offRMinSample + 0.65f * (offRMaxSample - offRMinSample);
            float offRSigma = MathF.Max(0.03f, 0.25f * (offRMaxSample - offRMinSample));

            bool offFound = false;
            Vector3 offBestPos = originalDest;
            float offBestScore = float.NegativeInfinity;
            float fallbackPhase = rng.NextSingle() * (MathF.PI * 2f);

            for (int attempt = 0; attempt < 30; ++attempt)
            {
                if (attempt == 18 && offFound)
                    break;

                bool isFallbackSweep = attempt >= 18;
                float r = isFallbackSweep
                    ? offRMaxSample
                    : SampleTruncatedGaussian(rng, offRMid, offRSigma, offRMinSample, offRMaxSample);
                float ang = isFallbackSweep
                    ? fallbackPhase + (attempt - 18) * (MathF.PI * 2f / 12f)
                    : rng.NextSingle() * (MathF.PI * 2f);

                var cand = new Vector3(
                    originalDest.X + MathF.Cos(ang) * r,
                    refY,
                    originalDest.Z + MathF.Sin(ang) * r);

                if (avoidRadius > 0f && avoidCenter.HasValue && FlatDist(cand, avoidCenter.Value) < avoidRadius + 0.1f)
                    continue;

                meshQuery.FindNearestPoly(cand.SystemToRecast(), candHalfExt, activeFilter, out long polyRef, out var closestRc, out bool isOverPoly);
                if (polyRef == 0 || !isOverPoly)
                    continue;

                var proj = closestRc.RecastToSystem();
                float projOrigDist = FlatDist(proj, originalDest);
                if (projOrigDist < offRMinSample - 0.10f || projOrigDist > offRMaxSample + 0.05f)
                    continue;
                float projAnchorDist = FlatDist(proj, anchor.Position);
                if (projAnchorDist < offRMin - 0.15f || projAnchorDist > maxAnchorDist)
                    continue;
                if (MathF.Abs(proj.Y - refY) > 1.25f)
                    continue;
                if (avoidRadius > 0f && avoidCenter.HasValue && FlatDist(proj, avoidCenter.Value) < avoidRadius + 0.05f)
                    continue;

                if (!HasNavmeshLineOfSight(nav, polyRef, proj, targetNavAnchor))
                    continue;

                if (!HasWorldCollisionLineOfSight(proj, targetNavAnchor, verticalOffset: 1.35f))
                    continue;

                if (requireFlightLandingClearance && volume != null)
                {
                    var leaf0 = volume.FindLeafVoxel(proj);
                    bool hasAir = leaf0.voxel != VoxelMap.InvalidVoxel && leaf0.empty;
                    if (!hasAir)
                    {
                        var leafAbove = volume.FindLeafVoxel(new Vector3(proj.X, proj.Y + 1.0f, proj.Z));
                        hasAir = leafAbove.voxel != VoxelMap.InvalidVoxel && leafAbove.empty;
                    }
                    if (!hasAir)
                        continue;

                    if (VoxelSearch.ProbeUpwardClearance(volume, new Vector3(proj.X, proj.Y + 1.0f, proj.Z), 4.0f) < minUpClear)
                        continue;
                }

                bool tightWall = false;
                float wallPenalty = 0f;
                if (esdf != null && esdf.Has2D && esdf.Sample2D(proj, out float wallD, out _) && wallD < 0.6f)
                {
                    tightWall = true;
                    wallPenalty = 4.0f * (0.6f - wallD);
                }

                float crowdScore = 0f;
                bool crowdClear = true;
                if (!otherPlayers.IsEmpty)
                {
                    float cDist = MinFlatDistVerticalWindow(proj, otherPlayers, refY, maxBelowY, maxAboveY);
                    crowdClear = cDist >= 1.35f;
                    crowdScore = MathF.Min(cDist, 2.5f) * 2.0f;
                }

                if (!isFallbackSweep && !tightWall && crowdClear)
                {
                    dispersedTarget = proj;
                    return true;
                }

                float score = crowdScore - wallPenalty + (isFallbackSweep ? (rng.NextSingle() - 0.5f) * 0.25f : 0f);
                if (score > offBestScore)
                {
                    offBestScore = score;
                    offBestPos = proj;
                    offFound = true;
                }
            }

            if (!offFound)
                return false;

            dispersedTarget = offBestPos;
            return true;
        }

        float nodeR;
        float rMin;
        float rMax;
        float anchorNavDist = 0f;

        if (isGathering)
        {
            nodeR = Math.Clamp(anchor.HitboxRadius, 0.5f, 2.2f);
            rMin = MathF.Max(nodeR + 0.50f, 1.45f);
            rMax = MathF.Min(MathF.Max(2.60f, nodeR + 1.55f), 2.95f);
        }
        else if (isAetheryte)
        {
            nodeR = Math.Clamp(anchor.HitboxRadius, 0.6f, 4.5f);
            rMin = MathF.Max(nodeR + 0.65f, 1.45f);
            rMax = MathF.Min(MathF.Max(2.85f, nodeR + 2.0f), nodeR + 2.5f);
        }
        else
        {
            nodeR = Math.Clamp(anchor.HitboxRadius, 0.4f, 2.0f);
            rMin = isInteractableObj ? MathF.Max(nodeR + 0.25f, 0.75f) : MathF.Max(nodeR + 0.55f, 1.15f);
            float baseRMax = isInteractableObj
                ? MathF.Min(MathF.Max(1.35f, nodeR + 0.85f), 1.65f)
                : MathF.Min(MathF.Max(2.55f, nodeR + 1.85f), 2.85f);
            meshQuery.FindNearestPoly(anchor.Position.SystemToRecast(), wideHalfExt, activeFilter, out long anchorMeshRef, out var anchorMeshRc, out _);
            anchorNavDist = anchorMeshRef != 0 ? FlatDist(anchorMeshRc.RecastToSystem(), anchor.Position) : 0f;
            if (anchorNavDist >= 1.3f)
            {
                rMin = MathF.Max(rMin, anchorNavDist);
                rMax = MathF.Min(MathF.Max(baseRMax, MathF.Sqrt(anchorNavDist * anchorNavDist + 1.8f * 1.8f)), 4.0f);
            }
            else
            {
                rMax = baseRMax;
            }
        }

        if (crowdRetryLevel == 1)
        {
            rMax = MathF.Min(rMax, isGathering || isAetheryte ? rMin + 0.55f : MathF.Max(rMin + 0.25f, 1.55f));
        }
        if (rMax < rMin)
            rMax = rMin;

        bool isCounter = !isGathering && !isAetheryte && anchorNavDist >= 1.3f;
        if (range > 0f)
        {
            float maxToDist = MathF.Max(0.1f, range - 0.25f);
            if (isInteractableObj && !isCounter && rMax < rMin + 0.65f)
                rMax = rMin + 0.65f;
            rMax = MathF.Min(rMax, maxToDist);
            if (rMin > rMax)
                rMin = rMax;
        }
        float baseAngle = isCounter
            ? MathF.Atan2(targetNavAnchor.Z - anchor.Position.Z, targetNavAnchor.X - anchor.Position.X)
            : MathF.Atan2(approachFrom.Z - anchor.Position.Z, approachFrom.X - anchor.Position.X);
        float maxAngle = (isCounter ? 55f : 95f) * (MathF.PI / 180f);
        float angleSigma = maxAngle * 0.65f;
        float rMid = rMin + (isInteractableObj && !isCounter ? 0.35f : 0.72f) * (rMax - rMin);
        float rSigma = MathF.Max(0.03f, 0.22f * (rMax - rMin));
        float surfOff = MathF.Max(0f, nodeR - 0.25f);

        bool anchorHasDirectLos = true;
        if (!isGathering)
        {
            float dxAnc = targetNavAnchor.X - anchor.Position.X;
            float dzAnc = targetNavAnchor.Z - anchor.Position.Z;
            float dAnc = MathF.Sqrt(dxAnc * dxAnc + dzAnc * dzAnc);
            var ancLosTarget = dAnc > 1e-4f
                ? new Vector3(
                    anchor.Position.X + (dxAnc / dAnc) * surfOff,
                    anchor.Position.Y,
                    anchor.Position.Z + (dzAnc / dAnc) * surfOff)
                : anchor.Position;
            anchorHasDirectLos = HasWorldCollisionLineOfSight(targetNavAnchor, ancLosTarget, verticalOffset: 1.45f);
        }

        bool found = false;
        Vector3 bestPos = originalDest;
        float bestScore = float.NegativeInfinity;

        for (int attempt = 0; attempt < 12; ++attempt)
        {
            float r = SampleTruncatedGaussian(rng, rMid, rSigma, rMin, rMax);
            float dTheta = SampleTruncatedGaussian(rng, 0f, angleSigma, -maxAngle, maxAngle);
            float ang = baseAngle + dTheta;

            var cand = new Vector3(
                anchor.Position.X + MathF.Cos(ang) * r,
                refY,
                anchor.Position.Z + MathF.Sin(ang) * r);

            if (avoidRadius > 0f && avoidCenter.HasValue && FlatDist(cand, avoidCenter.Value) < avoidRadius + 0.1f)
                continue;

            meshQuery.FindNearestPoly(cand.SystemToRecast(), candHalfExt, activeFilter, out long polyRef, out var closestRc, out bool isOverPoly);
            if (polyRef == 0 || !isOverPoly)
                continue;

            var proj = closestRc.RecastToSystem();
            float projNodeDist = FlatDist(proj, anchor.Position);
            if (projNodeDist < rMin - 0.15f || projNodeDist > rMax + 0.10f)
                continue;
            if (range > 0f && FlatDist(proj, originalDest) > MathF.Max(0.1f, range - 0.25f))
                continue;
            if (MathF.Abs(proj.Y - refY) > 1.75f)
                continue;
            if (avoidRadius > 0f && avoidCenter.HasValue && FlatDist(proj, avoidCenter.Value) < avoidRadius + 0.05f)
                continue;

            if (!HasNavmeshLineOfSight(nav, polyRef, proj, targetNavAnchor))
                continue;

            if (isGathering)
            {
                float dxNode = proj.X - anchor.Position.X;
                float dzNode = proj.Z - anchor.Position.Z;
                float dNode = MathF.Sqrt(dxNode * dxNode + dzNode * dzNode);
                var losTarget = dNode > 1e-4f
                    ? new Vector3(
                        anchor.Position.X + (dxNode / dNode) * surfOff,
                        anchor.Position.Y,
                        anchor.Position.Z + (dzNode / dNode) * surfOff)
                    : anchor.Position;
                if (!HasWorldCollisionLineOfSight(proj, losTarget, verticalOffset: 1.0f))
                    continue;
            }
            else if (anchorHasDirectLos)
            {
                float dxNode = proj.X - anchor.Position.X;
                float dzNode = proj.Z - anchor.Position.Z;
                float dNode = MathF.Sqrt(dxNode * dxNode + dzNode * dzNode);
                var losTarget = dNode > 1e-4f
                    ? new Vector3(
                        anchor.Position.X + (dxNode / dNode) * surfOff,
                        anchor.Position.Y,
                        anchor.Position.Z + (dzNode / dNode) * surfOff)
                    : anchor.Position;
                if (!HasWorldCollisionLineOfSight(proj, losTarget, verticalOffset: 1.45f))
                    continue;
            }
            else
            {
                if (!HasWorldCollisionLineOfSight(proj, targetNavAnchor, verticalOffset: 1.35f))
                    continue;
            }

            if (requireFlightLandingClearance && volume != null)
            {
                var leaf0 = volume.FindLeafVoxel(proj);
                bool hasAir = leaf0.voxel != VoxelMap.InvalidVoxel && leaf0.empty;
                if (!hasAir)
                {
                    var leafAbove = volume.FindLeafVoxel(new Vector3(proj.X, proj.Y + 1.0f, proj.Z));
                    hasAir = leafAbove.voxel != VoxelMap.InvalidVoxel && leafAbove.empty;
                }
                if (!hasAir)
                    continue;

                if (VoxelSearch.ProbeUpwardClearance(volume, new Vector3(proj.X, proj.Y + 1.0f, proj.Z), 4.0f) < minUpClear)
                    continue;
            }

            bool tightWall = false;
            float wallPenalty = 0f;
            if (esdf != null && esdf.Has2D && esdf.Sample2D(proj, out float wallD, out _) && wallD < 0.6f)
            {
                tightWall = true;
                wallPenalty = 4.0f * (0.6f - wallD);
            }

            float crowdScore = 0f;
            bool crowdClear = true;
            if (!otherPlayers.IsEmpty)
            {
                float cDist = MinFlatDistVerticalWindow(proj, otherPlayers, refY, maxBelowY, maxAboveY);
                crowdClear = cDist >= 1.35f;
                crowdScore = MathF.Min(cDist, 2.5f) * 2.0f;
            }

            if (!tightWall && crowdClear)
            {
                dispersedTarget = proj;
                return true;
            }

            float score = crowdScore - wallPenalty;
            if (score > bestScore)
            {
                bestScore = score;
                bestPos = proj;
                found = true;
            }
        }

        if (!found)
            return false;

        dispersedTarget = bestPos;
        return true;
    }

    public static bool TryFindUnoccupiedArrivalSpot(
        DtNavMeshQuery meshQuery,
        IDtQueryFilter? reachableFilter,
        VoxelMap? volume,
        Gpu.EsdfField? esdf,
        Vector3 approachFrom,
        Vector3 originalDest,
        Vector3 currentTarget,
        float range,
        in OrganicConfigSnapshot cfg,
        in ArrivalAnchorInfo anchor,
        ReadOnlySpan<Vector3> otherPlayers,
        Random rng,
        bool requireFlightLandingClearance,
        bool alreadyRelocated,
        out Vector3 relocatedTarget,
        out float clearanceBefore,
        out float clearanceAfter,
        Vector3? avoidCenter = null,
        float avoidRadius = 0f,
        int crowdRetryLevel = 0,
        bool isMounted = false)
    {
        relocatedTarget = currentTarget;
        clearanceBefore = float.PositiveInfinity;
        clearanceAfter = 0f;

        if (crowdRetryLevel >= 2 || otherPlayers.IsEmpty)
            return false;

        bool isGathering = anchor.Kind == ArrivalAnchorKind.GatheringPoint;
        bool isAetheryte = anchor.Kind == ArrivalAnchorKind.Aetheryte;
        bool isDestinationSpot = anchor.Kind == ArrivalAnchorKind.DestinationSpot;

        // 1. Reachable navmesh lookup BEFORE DefaultFilter fallback (avoids snapping booth/counter NPCs inside unreachable booths)
        IDtQueryFilter activeFilter = reachableFilter ?? DefaultFilter;
        var anchorHalfExt = new RcVec3f(2.0f, 3.0f, 2.0f);
        var wideHalfExt = new RcVec3f(4.0f, 3.5f, 4.0f);
        meshQuery.FindNearestPoly(originalDest.SystemToRecast(), anchorHalfExt, activeFilter, out long targetPolyRef, out var targetOnMeshRc, out _);
        if (targetPolyRef == 0)
            meshQuery.FindNearestPoly(anchor.Position.SystemToRecast(), anchorHalfExt, activeFilter, out targetPolyRef, out targetOnMeshRc, out _);
        if (targetPolyRef == 0)
        {
            meshQuery.FindNearestPoly(originalDest.SystemToRecast(), wideHalfExt, activeFilter, out targetPolyRef, out targetOnMeshRc, out _);
            if (targetPolyRef == 0)
                meshQuery.FindNearestPoly(anchor.Position.SystemToRecast(), wideHalfExt, activeFilter, out targetPolyRef, out targetOnMeshRc, out _);
        }
        if (targetPolyRef == 0 && !ReferenceEquals(activeFilter, DefaultFilter))
        {
            activeFilter = DefaultFilter;
            meshQuery.FindNearestPoly(originalDest.SystemToRecast(), anchorHalfExt, activeFilter, out targetPolyRef, out targetOnMeshRc, out _);
            if (targetPolyRef == 0)
                meshQuery.FindNearestPoly(anchor.Position.SystemToRecast(), anchorHalfExt, activeFilter, out targetPolyRef, out targetOnMeshRc, out _);
        }
        if (targetPolyRef == 0)
            return false;

        var targetNavAnchor = targetOnMeshRc.RecastToSystem();
        float origAnchorDist = FlatDist(originalDest, anchor.Position);
        float refY = targetNavAnchor.Y;
        float maxBelowY = isGathering ? 3.5f : 2.5f;
        float maxAboveY = requireFlightLandingClearance ? 6.5f : (isGathering ? 4.5f : 3.0f);
        float minUpClear = (requireFlightLandingClearance && volume != null) ? ComputeMinFlightUpwardClearance(volume, targetNavAnchor) : 2.2f;
        float approachAngle = MathF.Atan2(approachFrom.Z - anchor.Position.Z, approachFrom.X - anchor.Position.X);
        var nav = meshQuery.GetAttachedNavMesh();
        var candHalfExt = new RcVec3f(0.6f, 2.5f, 0.6f);
        const int angleSteps = 24;
        float phaseJitter = (rng.NextSingle() - 0.5f) * (10f * (MathF.PI / 180f));
        List<long>? pathScratch = null;
        var pathOpt = new DtFindPathOption(DtDefaultQueryHeuristic.Default, 0, 0);

        bool isOffsetStandingDest = !isDestinationSpot && !isGathering && !isAetheryte && origAnchorDist > 1.0f && range <= 0f;
        if (isOffsetStandingDest || isDestinationSpot)
        {
            // Caller passed an explicit standing spot in front of an NPC/counter (e.g. quest/leve plugin),
            // or a bare/non-targetable quest destination coordinate with players standing on it.
            float offNodeR = isDestinationSpot ? 0f : Math.Clamp(anchor.HitboxRadius, 0.4f, 2.0f);
            float offRMin = MathF.Max(offNodeR + 0.45f, 1.00f);
            float offBaseRMax = MathF.Min(MathF.Max(2.70f, offNodeR + 2.0f), 3.35f);
            float maxAnchorDist = MathF.Max(offBaseRMax, origAnchorDist + (isMounted && crowdRetryLevel == 0 ? 0.85f : 0.60f));
            float maxOffset = isDestinationSpot
                ? (crowdRetryLevel >= 1 ? 0.80f : (isMounted ? 1.85f : 1.55f))
                : (crowdRetryLevel >= 1 ? 0.75f : (isMounted ? 1.85f : 1.45f));
            float minOffset = isDestinationSpot
                ? (crowdRetryLevel >= 1 ? 0.40f : 0.60f)
                : (crowdRetryLevel >= 1 ? 0.40f : (isMounted ? 0.65f : 0.55f));
            float offDesiredClearance = isDestinationSpot
                ? (crowdRetryLevel >= 1 ? 0.75f : (isMounted ? Math.Clamp(1.15f + cfg.DynamicEntityPersonalSpace * 0.50f, 1.35f, 1.80f) : Math.Clamp(0.85f + cfg.DynamicEntityPersonalSpace * 0.45f, 1.00f, 1.40f)))
                : (crowdRetryLevel >= 1 ? 0.70f : (isMounted ? Math.Clamp(1.15f + cfg.DynamicEntityPersonalSpace * 0.50f, 1.35f, 1.75f) : Math.Clamp(0.80f + cfg.DynamicEntityPersonalSpace * 0.45f, 0.95f, 1.30f)));
            float offMinGain = alreadyRelocated ? 0.45f : (crowdRetryLevel >= 1 ? 0.22f : 0.30f);

            float offApproachAngle = MathF.Atan2(approachFrom.Z - originalDest.Z, approachFrom.X - originalDest.X);
            clearanceBefore = MinFlatDistVerticalWindow(currentTarget, otherPlayers, refY, maxBelowY, maxAboveY);
            if (isDestinationSpot && FlatDist(currentTarget, originalDest) <= 0.45f && FlatDist(approachFrom, originalDest) > 3.2f)
            {
                var expectedStop = new Vector3(
                    originalDest.X + MathF.Cos(offApproachAngle) * 2.75f,
                    refY,
                    originalDest.Z + MathF.Sin(offApproachAngle) * 2.75f);
                clearanceBefore = MathF.Min(clearanceBefore, MinFlatDistVerticalWindow(expectedStop, otherPlayers, refY, maxBelowY, maxAboveY));
            }
            if (clearanceBefore >= (alreadyRelocated ? offDesiredClearance * 0.78f : offDesiredClearance))
                return false;

            Span<float> offRadii = isDestinationSpot
                ? (crowdRetryLevel >= 1 ? [0.75f, 0.58f, 0.45f] : (isMounted ? [1.75f, 1.38f, 0.98f] : [1.45f, 1.15f, 0.82f]))
                : (crowdRetryLevel >= 1 ? [0.72f, 0.58f, 0.45f] : (isMounted ? [1.75f, 1.40f, 1.05f] : [1.38f, 1.08f, 0.78f]));

            bool offFound = false;
            float offBestScore = float.NegativeInfinity;
            Vector3 offBestPos = currentTarget;
            float offBestClear = clearanceBefore;

            for (int aIdx = 0; aIdx < angleSteps; ++aIdx)
            {
                float ang = offApproachAngle + phaseJitter + aIdx * (MathF.PI * 2f / angleSteps);
                float cosA = MathF.Cos(ang);
                float sinA = MathF.Sin(ang);

                for (int rIdx = 0; rIdx < offRadii.Length; ++rIdx)
                {
                    float r = offRadii[rIdx];
                    var cand = new Vector3(
                        originalDest.X + cosA * r,
                        targetNavAnchor.Y,
                        originalDest.Z + sinA * r);

                    if (MinFlatDistVerticalWindow(cand, otherPlayers, refY, maxBelowY, maxAboveY) <= clearanceBefore + offMinGain)
                        continue;
                    if (avoidRadius > 0f && avoidCenter.HasValue && FlatDist(cand, avoidCenter.Value) < avoidRadius + 0.1f)
                        continue;

                    meshQuery.FindNearestPoly(cand.SystemToRecast(), candHalfExt, activeFilter, out long polyRef, out var closestRc, out bool isOverPoly);
                    if (polyRef == 0 || !isOverPoly)
                        continue;

                    var proj = closestRc.RecastToSystem();
                    float projOrigDist = FlatDist(proj, originalDest);
                    if (projOrigDist < minOffset - 0.15f || projOrigDist > maxOffset)
                        continue;
                    if (MathF.Abs(proj.Y - targetNavAnchor.Y) > 1.25f)
                        continue;
                    if (!isDestinationSpot)
                    {
                        float projAnchorDist = FlatDist(proj, anchor.Position);
                        if (projAnchorDist < offRMin - 0.15f || projAnchorDist > maxAnchorDist)
                            continue;
                    }
                    if (avoidRadius > 0f && avoidCenter.HasValue && FlatDist(proj, avoidCenter.Value) < avoidRadius + 0.05f)
                        continue;

                    float projClearance = MinFlatDistVerticalWindow(proj, otherPlayers, refY, maxBelowY, maxAboveY);
                    if (projClearance <= clearanceBefore + offMinGain)
                        continue;

                    float effClearance = projClearance;
                    float entryRing = isDestinationSpot ? 2.85f : 1.15f;
                    if (ComputeRayCircleEntryPoint(approachFrom, proj, originalDest, entryRing, refY, out var entryPt))
                    {
                        effClearance = MathF.Min(projClearance, MinFlatDistVerticalWindow(entryPt, otherPlayers, refY, maxBelowY, maxAboveY));
                        if (effClearance <= clearanceBefore + offMinGain)
                            continue;
                    }

                    bool connected = HasNavmeshLineOfSight(nav, polyRef, proj, targetNavAnchor);
                    if (!connected)
                    {
                        pathScratch ??= new List<long>(24);
                        pathScratch.Clear();
                        var fpStatus = meshQuery.FindPath(targetPolyRef, polyRef, targetOnMeshRc, closestRc, activeFilter, ref pathScratch, pathOpt);
                        if (fpStatus.Succeeded() && pathScratch.Count > 0 && pathScratch[^1] == polyRef && pathScratch.Count <= 24)
                        {
                            bool pathOk = true;
                            float totalLen = 0f;
                            Vector3 prevCenter = targetNavAnchor;
                            for (int pi = 0; pi < pathScratch.Count; ++pi)
                            {
                                var center = nav.GetPolyCenter(pathScratch[pi]).RecastToSystem();
                                if (FlatDist(center, originalDest) > 4.0f || MathF.Abs(center.Y - targetNavAnchor.Y) > 1.5f)
                                {
                                    pathOk = false;
                                    break;
                                }
                                totalLen += FlatDist(prevCenter, center);
                                prevCenter = center;
                            }
                            totalLen += FlatDist(prevCenter, proj);
                            connected = pathOk && totalLen <= 6.0f;
                        }
                    }
                    if (!connected)
                        continue;

                    if (!HasWorldCollisionLineOfSight(proj, targetNavAnchor, verticalOffset: 1.35f))
                        continue;

                    if (requireFlightLandingClearance && volume != null)
                    {
                        var leaf0 = volume.FindLeafVoxel(proj);
                        bool hasAir = leaf0.voxel != VoxelMap.InvalidVoxel && leaf0.empty;
                        if (!hasAir)
                        {
                            var leafAbove = volume.FindLeafVoxel(new Vector3(proj.X, proj.Y + 1.0f, proj.Z));
                            hasAir = leafAbove.voxel != VoxelMap.InvalidVoxel && leafAbove.empty;
                        }
                        if (!hasAir)
                            continue;

                        if (VoxelSearch.ProbeUpwardClearance(volume, new Vector3(proj.X, proj.Y + 1.0f, proj.Z), 4.0f) < minUpClear)
                            continue;
                    }

                    float score = isDestinationSpot
                        ? (effClearance >= offDesiredClearance ? 10.0f : 0f)
                            + 3.5f * MathF.Min(effClearance, offDesiredClearance + 0.25f)
                            + 0.4f * MathF.Min(projClearance, offDesiredClearance + 0.25f)
                            - 0.8f * projOrigDist
                            - 0.6f * (MathF.Abs(NormalizeAngle(ang - offApproachAngle)) / MathF.PI)
                            + (rng.NextSingle() - 0.5f) * 0.25f
                        : (effClearance >= offDesiredClearance ? 10.0f : 0f)
                            + 3.5f * MathF.Min(effClearance, offDesiredClearance + 0.20f)
                            + 0.4f * MathF.Min(projClearance, offDesiredClearance + 0.20f)
                            - 1.1f * projOrigDist
                            - 0.6f * (MathF.Abs(NormalizeAngle(ang - offApproachAngle)) / MathF.PI)
                            + (rng.NextSingle() - 0.5f) * 0.25f;

                    if (esdf != null && esdf.Has2D && esdf.Sample2D(proj, out float wallD, out _) && wallD < 1.0f)
                        score -= 2.5f * (1.0f - wallD);

                    if (score > offBestScore)
                    {
                        offBestScore = score;
                        offBestPos = proj;
                        offBestClear = effClearance;
                        offFound = true;
                    }
                }
            }

            if (!offFound)
                return false;

            relocatedTarget = offBestPos;
            clearanceAfter = offBestClear;
            return true;
        }

        // 2. Counter/booth depth detection & per-kind annulus bounds
        float nodeR;
        float rMin;
        float rMax;
        float desiredClearance;
        float maxDistFromOrigDest;

        if (isGathering)
        {
            nodeR = Math.Clamp(anchor.HitboxRadius, 0.5f, 2.2f);
            rMin = MathF.Max(nodeR + 0.50f, 1.45f);
            rMax = MathF.Min(MathF.Max(2.85f, nodeR + 1.75f), MathF.Max(3.05f, nodeR + 1.35f));
            if (rMax < rMin)
                rMax = rMin;
            desiredClearance = Math.Clamp(1.35f + cfg.DynamicEntityPersonalSpace, 1.8f, 3.2f);
            maxDistFromOrigDest = float.PositiveInfinity;
        }
        else if (isAetheryte)
        {
            nodeR = Math.Clamp(anchor.HitboxRadius, 0.6f, 4.5f);
            rMin = MathF.Max(nodeR + 0.65f, 1.45f);
            float baseRMax = MathF.Min(MathF.Max(3.0f, nodeR + 2.2f), nodeR + 2.8f);
            rMax = origAnchorDist > baseRMax ? MathF.Min(origAnchorDist + 0.35f, nodeR + 3.5f) : baseRMax;
            if (rMax < rMin)
                rMax = rMin;
            desiredClearance = Math.Clamp(1.35f + cfg.DynamicEntityPersonalSpace, 1.8f, 3.2f);
            maxDistFromOrigDest = origAnchorDist > nodeR + 1.0f ? 3.25f : float.PositiveInfinity;
        }
        else
        {
            nodeR = Math.Clamp(anchor.HitboxRadius, 0.4f, 2.0f);
            rMin = MathF.Max(nodeR + 0.45f, 1.00f);
            float baseRMax = MathF.Min(MathF.Max(2.70f, nodeR + 2.0f), 3.35f);
            meshQuery.FindNearestPoly(anchor.Position.SystemToRecast(), wideHalfExt, activeFilter, out long anchorMeshRef, out var anchorMeshRc, out _);
            float anchorNavDist = anchorMeshRef != 0 ? FlatDist(anchorMeshRc.RecastToSystem(), anchor.Position) : 0f;
            if (anchorNavDist >= 1.3f)
            {
                rMin = MathF.Max(rMin, anchorNavDist);
                rMax = MathF.Min(MathF.Max(baseRMax, MathF.Sqrt(anchorNavDist * anchorNavDist + 2.1f * 2.1f)), 4.4f);
            }
            else
            {
                rMax = baseRMax;
            }
            if (origAnchorDist > rMax)
                rMax = MathF.Min(origAnchorDist + 0.45f, 4.4f);
            if (rMax < rMin)
                rMax = rMin;
            desiredClearance = isMounted && crowdRetryLevel == 0
                ? Math.Clamp(1.10f + cfg.DynamicEntityPersonalSpace * 0.45f, 1.30f, 1.75f)
                : Math.Clamp(0.75f + cfg.DynamicEntityPersonalSpace * 0.45f, 0.95f, 1.35f);
            maxDistFromOrigDest = origAnchorDist > 1.0f ? 2.75f : float.PositiveInfinity;
        }

        if (crowdRetryLevel >= 1)
        {
            rMax = isGathering || isAetheryte
                ? MathF.Min(rMax, rMin + 0.55f)
                : MathF.Min(rMax, MathF.Max(rMin + 0.25f, 1.65f));
            if (rMax < rMin)
                rMax = rMin;
            desiredClearance = MathF.Min(desiredClearance, isGathering || isAetheryte ? 1.50f : 0.90f);
            if (maxDistFromOrigDest < float.PositiveInfinity)
                maxDistFromOrigDest = MathF.Min(maxDistFromOrigDest, 0.80f);
        }

        // 3. Same-level vertical filtering & clearanceBefore probe
        float preferredAngle = !isGathering && origAnchorDist > 1.0f
            ? MathF.Atan2(originalDest.Z - anchor.Position.Z, originalDest.X - anchor.Position.X)
            : approachAngle;

        clearanceBefore = MinFlatDistVerticalWindow(currentTarget, otherPlayers, refY, maxBelowY, maxAboveY);
        if (FlatDist(currentTarget, anchor.Position) <= MathF.Max(1.25f, nodeR + 0.75f))
        {
            float probeOuter = isGathering || isAetheryte
                ? MathF.Min(rMax + 0.20f, range > 0f ? MathF.Max(rMin, range - 0.15f) : rMax + 0.20f)
                : MathF.Max(rMax, MathF.Min(2.90f, range > 0f ? range - 0.15f : 2.90f));
            float probeMid = 0.5f * (rMin + probeOuter);
            float cosAp = MathF.Cos(approachAngle);
            float sinAp = MathF.Sin(approachAngle);
            var expectedOuter = new Vector3(anchor.Position.X + cosAp * probeOuter, refY, anchor.Position.Z + sinAp * probeOuter);
            var expectedMid = new Vector3(anchor.Position.X + cosAp * probeMid, refY, anchor.Position.Z + sinAp * probeMid);
            clearanceBefore = MathF.Min(clearanceBefore, MinFlatDistVerticalWindow(expectedOuter, otherPlayers, refY, maxBelowY, maxAboveY));
            clearanceBefore = MathF.Min(clearanceBefore, MinFlatDistVerticalWindow(expectedMid, otherPlayers, refY, maxBelowY, maxAboveY));
        }

        float triggerClearance = alreadyRelocated ? desiredClearance * 0.78f : desiredClearance;
        if (clearanceBefore >= triggerClearance)
            return false;

        float minGain = alreadyRelocated ? (crowdRetryLevel >= 1 ? 0.55f : 0.65f) : (crowdRetryLevel >= 1 ? 0.25f : 0.35f);
        float maxRangeXZ = range > 0f ? MathF.Max(0.25f, range - 0.25f) : float.PositiveInfinity;
        float surfOff = MathF.Max(0f, nodeR - 0.25f);

        bool anchorHasDirectLos = true;
        if (!isGathering)
        {
            float dxAnc = targetNavAnchor.X - anchor.Position.X;
            float dzAnc = targetNavAnchor.Z - anchor.Position.Z;
            float dAnc = MathF.Sqrt(dxAnc * dxAnc + dzAnc * dzAnc);
            var ancLosTarget = dAnc > 1e-4f
                ? new Vector3(
                    anchor.Position.X + (dxAnc / dAnc) * surfOff,
                    anchor.Position.Y,
                    anchor.Position.Z + (dzAnc / dAnc) * surfOff)
                : anchor.Position;
            anchorHasDirectLos = HasWorldCollisionLineOfSight(targetNavAnchor, ancLosTarget, verticalOffset: 1.45f);
        }

        Span<float> ringBuf = stackalloc float[3];
        int ringCount;
        if (rMax - rMin < 0.2f)
        {
            ringBuf[0] = 0.5f * (rMin + rMax);
            ringCount = 1;
        }
        else
        {
            ringBuf[0] = rMin + (rMax - rMin) * 0.90f;
            ringBuf[1] = rMin + (rMax - rMin) * 0.52f;
            ringBuf[2] = rMin + (rMax - rMin) * 0.15f;
            ringCount = 3;
        }
        var radii = ringBuf[..ringCount];

        bool found = false;
        float bestScore = float.NegativeInfinity;
        Vector3 bestPos = currentTarget;
        float bestClear = clearanceBefore;

        for (int aIdx = 0; aIdx < angleSteps; ++aIdx)
        {
            float ang = preferredAngle + phaseJitter + aIdx * (MathF.PI * 2f / angleSteps);
            float cosA = MathF.Cos(ang);
            float sinA = MathF.Sin(ang);

            for (int rIdx = 0; rIdx < radii.Length; ++rIdx)
            {
                float r = radii[rIdx];
                var cand = new Vector3(
                    anchor.Position.X + cosA * r,
                    targetNavAnchor.Y,
                    anchor.Position.Z + sinA * r);

                // 1. Pre-filter clearance
                if (MinFlatDistVerticalWindow(cand, otherPlayers, refY, maxBelowY, maxAboveY) <= clearanceBefore + minGain)
                    continue;

                // 2. Explicit range & offset-anchor guards
                if (range > 0f && FlatDist(cand, originalDest) > maxRangeXZ)
                    continue;
                if (maxDistFromOrigDest < float.PositiveInfinity && FlatDist(cand, originalDest) > maxDistFromOrigDest)
                    continue;

                // 3. Caller avoidCenter / avoidRadius guard
                if (avoidRadius > 0f && avoidCenter.HasValue && FlatDist(cand, avoidCenter.Value) < avoidRadius + 0.1f)
                    continue;

                // 4. Navmesh projection
                meshQuery.FindNearestPoly(cand.SystemToRecast(), candHalfExt, activeFilter, out long polyRef, out var closestRc, out bool isOverPoly);
                if (polyRef == 0 || !isOverPoly)
                    continue;

                var proj = closestRc.RecastToSystem();
                float projNodeDist = FlatDist(proj, anchor.Position);
                if (projNodeDist < rMin - 0.15f || projNodeDist > rMax + 0.10f)
                    continue;
                if (MathF.Abs(proj.Y - targetNavAnchor.Y) > 1.75f)
                    continue;
                if (range > 0f && FlatDist(proj, originalDest) > maxRangeXZ)
                    continue;
                if (maxDistFromOrigDest < float.PositiveInfinity && FlatDist(proj, originalDest) > maxDistFromOrigDest)
                    continue;
                if (avoidRadius > 0f && avoidCenter.HasValue && FlatDist(proj, avoidCenter.Value) < avoidRadius + 0.05f)
                    continue;

                float projClearance = MinFlatDistVerticalWindow(proj, otherPlayers, refY, maxBelowY, maxAboveY);
                if (projClearance <= clearanceBefore + minGain)
                    continue;

                float stopRingR = MathF.Max(rMax + 0.15f, nodeR + 2.35f);
                float effClearance = projClearance;
                if (ComputeRayCircleEntryPoint(approachFrom, proj, anchor.Position, stopRingR, refY, out var entryPt))
                {
                    effClearance = MathF.Min(projClearance, MinFlatDistVerticalWindow(entryPt, otherPlayers, refY, maxBelowY, maxAboveY));
                    if (effClearance <= clearanceBefore + minGain)
                        continue;
                }

                // 5. Navmesh connectivity (direct LOS or short walk around obstacle such as a tree trunk)
                bool connected = HasNavmeshLineOfSight(nav, polyRef, proj, targetNavAnchor);
                if (!connected)
                {
                    pathScratch ??= new List<long>(24);
                    pathScratch.Clear();
                    var fpStatus = meshQuery.FindPath(targetPolyRef, polyRef, targetOnMeshRc, closestRc, activeFilter, ref pathScratch, pathOpt);
                    if (fpStatus.Succeeded() && pathScratch.Count > 0 && pathScratch[^1] == polyRef && pathScratch.Count <= 24)
                    {
                        bool pathOk = true;
                        float totalLen = 0f;
                        Vector3 prevCenter = targetNavAnchor;
                        for (int pi = 0; pi < pathScratch.Count; ++pi)
                        {
                            var center = nav.GetPolyCenter(pathScratch[pi]).RecastToSystem();
                            if (FlatDist(center, anchor.Position) > 7.5f || MathF.Abs(center.Y - targetNavAnchor.Y) > 2.0f)
                            {
                                pathOk = false;
                                break;
                            }
                            totalLen += FlatDist(prevCenter, center);
                            prevCenter = center;
                        }
                        totalLen += FlatDist(prevCenter, proj);
                        connected = pathOk && totalLen <= 14.0f;
                    }
                }
                if (!connected)
                    continue;

                // 6. 3D BGCollision LOS (counter-aware for non-gathering anchors)
                if (isGathering)
                {
                    float dxNode = proj.X - anchor.Position.X;
                    float dzNode = proj.Z - anchor.Position.Z;
                    float dNode = MathF.Sqrt(dxNode * dxNode + dzNode * dzNode);
                    var losTarget = dNode > 1e-4f
                        ? new Vector3(
                            anchor.Position.X + (dxNode / dNode) * surfOff,
                            anchor.Position.Y,
                            anchor.Position.Z + (dzNode / dNode) * surfOff)
                        : anchor.Position;
                    if (!HasWorldCollisionLineOfSight(proj, losTarget, verticalOffset: 1.0f))
                        continue;
                }
                else if (anchorHasDirectLos)
                {
                    float dxNode = proj.X - anchor.Position.X;
                    float dzNode = proj.Z - anchor.Position.Z;
                    float dNode = MathF.Sqrt(dxNode * dxNode + dzNode * dzNode);
                    var losTarget = dNode > 1e-4f
                        ? new Vector3(
                            anchor.Position.X + (dxNode / dNode) * surfOff,
                            anchor.Position.Y,
                            anchor.Position.Z + (dzNode / dNode) * surfOff)
                        : anchor.Position;
                    if (!HasWorldCollisionLineOfSight(proj, losTarget, verticalOffset: 1.45f))
                        continue;
                }
                else
                {
                    if (!HasWorldCollisionLineOfSight(proj, targetNavAnchor, verticalOffset: 1.35f))
                        continue;
                }

                // 7. Flight landing clearance
                if (requireFlightLandingClearance && volume != null)
                {
                    var leaf0 = volume.FindLeafVoxel(proj);
                    bool hasAir = leaf0.voxel != VoxelMap.InvalidVoxel && leaf0.empty;
                    if (!hasAir)
                    {
                        var leafAbove = volume.FindLeafVoxel(new Vector3(proj.X, proj.Y + 1.0f, proj.Z));
                        hasAir = leafAbove.voxel != VoxelMap.InvalidVoxel && leafAbove.empty;
                    }
                    if (!hasAir)
                        continue;

                    if (VoxelSearch.ProbeUpwardClearance(volume, new Vector3(proj.X, proj.Y + 1.0f, proj.Z), 4.0f) < minUpClear)
                        continue;
                }

                // 8. Score candidate
                float clearCap = isGathering || isAetheryte ? desiredClearance + 1.2f : desiredClearance + 0.25f;
                float score = (effClearance >= desiredClearance ? 10.0f : 0f)
                    + 3.5f * MathF.Min(effClearance, clearCap)
                    + 0.4f * MathF.Min(projClearance, clearCap)
                    - 1.2f * (MathF.Abs(NormalizeAngle(ang - preferredAngle)) / MathF.PI)
                    + (rng.NextSingle() - 0.5f) * 0.25f;
                if (!isGathering && !isAetheryte && rMax > rMin + 0.2f)
                    score += 0.35f * Math.Clamp((projNodeDist - rMin) / (rMax - rMin), 0f, 1f);

                if (esdf != null && esdf.Has2D && esdf.Sample2D(proj, out float wallD, out _) && wallD < 1.0f)
                    score -= 2.5f * (1.0f - wallD);

                if (score > bestScore)
                {
                    bestScore = score;
                    bestPos = proj;
                    bestClear = effClearance;
                    found = true;
                }
            }
        }

        if (!found)
            return false;

        relocatedTarget = bestPos;
        clearanceAfter = bestClear;
        return true;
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

    private static bool HasWorldCollisionLineOfSight(Vector3 candidate, Vector3 target, float verticalOffset = 1.35f)
    {
        return NavRuntime.WorldCollisionLineOfSight?.Invoke(candidate, target, verticalOffset) ?? true;
    }

    private static float Cross2D(Vector2 a, Vector2 b) => a.X * b.Y - a.Y * b.X;

    // A caller asking for "within range of P" where P is a floor point next to a gathering node / interactable
    // usually measures success against the object itself, not P. Annular dispersion around P must therefore never
    // carry the arrival spot farther from that object than P already is (otherwise we stop "within range" of P while
    // the caller still considers us too far, and it re-issues the same request forever).
    private static bool TryGetRangeAnchorBand(ArrivalCrowdContext? crowdContext, Vector3 to, float range, out Vector3 anchorPos, out float minAnchorDist, out float maxAnchorDist)
    {
        anchorPos = default;
        minAnchorDist = 0f;
        maxAnchorDist = float.PositiveInfinity;
        if (range <= 0f || crowdContext is not { Anchor: { } anchor } || anchor.Kind == ArrivalAnchorKind.DestinationSpot)
            return false;

        float origDist = FlatDist(to, anchor.Position);
        // Only applies when `to` is an offset floor point next to the object; when `to` IS the object itself
        // (origDist <= 1.0f), clamping to origDist + 0.15f and pinning to `to` would walk straight into the hitbox.
        if (origDist <= 1.0f || origDist > 4.5f)
            return false;

        anchorPos = anchor.Position;
        float hitbox = Math.Clamp(anchor.HitboxRadius, 0f, 2.2f);
        minAnchorDist = MathF.Min(origDist, MathF.Max(1.0f, hitbox + 0.5f));
        maxAnchorDist = MathF.Max(origDist + 0.15f, minAnchorDist + 0.35f);
        return true;
    }

    private static bool WithinBand(float d, float min, float max) => d >= min - 0.05f && d <= max;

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

    private static bool ComputeRayCircleEntryPoint(Vector3 from, Vector3 to, Vector3 center, float radius, float refY, out Vector3 entryPt)
    {
        entryPt = default;
        if (FlatDist(from, center) <= radius + 0.25f || FlatDist(to, center) >= radius - 0.10f)
            return false;

        float dx = to.X - from.X;
        float dz = to.Z - from.Z;
        float fx = from.X - center.X;
        float fz = from.Z - center.Z;
        float a = dx * dx + dz * dz;
        if (a < 1e-6f)
            return false;

        float b = 2f * (fx * dx + fz * dz);
        float c = fx * fx + fz * fz - radius * radius;
        float disc = b * b - 4f * a * c;
        if (disc < 0f)
            return false;

        float t = (-b - MathF.Sqrt(disc)) / (2f * a);
        if (t < 0f || t > 1f)
            return false;

        entryPt = new Vector3(from.X + dx * t, refY, from.Z + dz * t);
        return true;
    }

    private static float FlatDist(Vector3 a, Vector3 b)
    {
        float dx = a.X - b.X;
        float dz = a.Z - b.Z;
        return MathF.Sqrt(dx * dx + dz * dz);
    }

    private static float MinFlatDist(Vector3 pos, ReadOnlySpan<Vector3> others)
    {
        float bestSq = float.PositiveInfinity;
        for (int i = 0; i < others.Length; ++i)
        {
            float dx = pos.X - others[i].X;
            float dz = pos.Z - others[i].Z;
            float dSq = dx * dx + dz * dz;
            if (dSq < bestSq)
                bestSq = dSq;
        }
        return bestSq < float.PositiveInfinity ? MathF.Sqrt(bestSq) : float.PositiveInfinity;
    }

    private static float MinFlatDistVerticalWindow(Vector3 pos, ReadOnlySpan<Vector3> others, float refY, float maxBelowY, float maxAboveY)
    {
        float bestSq = float.PositiveInfinity;
        for (int i = 0; i < others.Length; ++i)
        {
            float dy = others[i].Y - refY;
            if (dy < -maxBelowY || dy > maxAboveY)
                continue;
            float dx = pos.X - others[i].X;
            float dz = pos.Z - others[i].Z;
            float dSq = dx * dx + dz * dz;
            if (dSq < bestSq)
                bestSq = dSq;
        }
        return bestSq < float.PositiveInfinity ? MathF.Sqrt(bestSq) : float.PositiveInfinity;
    }

    private static float ComputeMinFlightUpwardClearance(VoxelMap volume, Vector3 targetNavAnchor)
    {
        float origUpClear = VoxelSearch.ProbeUpwardClearance(volume, new Vector3(targetNavAnchor.X, targetNavAnchor.Y + 1.0f, targetNavAnchor.Z), 4.0f);
        return MathF.Min(2.2f, MathF.Max(1.0f, origUpClear - 0.25f));
    }

    public static Vector3 ResolveHoverTarget(Vector3 origDest, Vector3 floorTarget, float origFloorY, VoxelMap? volume)
    {
        float origHover = origDest.Y - origFloorY;
        if (origHover is > 1.75f and <= 3.5f)
        {
            var lifted = new Vector3(floorTarget.X, floorTarget.Y + origHover, floorTarget.Z);
            if (volume == null)
                return lifted;
            var leaf = volume.FindLeafVoxel(lifted);
            if (leaf.voxel != VoxelMap.InvalidVoxel && leaf.empty)
                return lifted;
        }
        return floorTarget;
    }

    private static bool TryGetHoverFloorY(DtNavMeshQuery? meshQuery, IDtQueryFilter? reachableFilter, Vector3 to, out float floorY)
    {
        floorY = 0f;
        if (meshQuery == null)
            return false;

        var halfExt = new RcVec3f(1.5f, 3.5f, 1.5f);
        var filter = reachableFilter ?? DefaultFilter;
        meshQuery.FindNearestPoly(to.SystemToRecast(), halfExt, filter, out long polyRef, out var nearestRc, out _);
        if (polyRef == 0 && !ReferenceEquals(filter, DefaultFilter))
            meshQuery.FindNearestPoly(to.SystemToRecast(), halfExt, DefaultFilter, out polyRef, out nearestRc, out _);
        if (polyRef == 0)
            return false;

        var proj = nearestRc.RecastToSystem();
        float dy = to.Y - proj.Y;
        if (FlatDist(to, proj) > 1.5f || dy is <= 1.75f or > 3.5f)
            return false;

        floorY = proj.Y;
        return true;
    }

    private static float MinFlatDistSameLevel(Vector3 pos, ReadOnlySpan<Vector3> others, float refY, float maxDeltaY)
    {
        float bestSq = float.PositiveInfinity;
        for (int i = 0; i < others.Length; ++i)
        {
            if (MathF.Abs(others[i].Y - refY) > maxDeltaY)
                continue;
            float dx = pos.X - others[i].X;
            float dz = pos.Z - others[i].Z;
            float dSq = dx * dx + dz * dz;
            if (dSq < bestSq)
                bestSq = dSq;
        }
        return bestSq < float.PositiveInfinity ? MathF.Sqrt(bestSq) : float.PositiveInfinity;
    }

    private static float NormalizeAngle(float a)
    {
        while (a > MathF.PI) a -= MathF.PI * 2f;
        while (a < -MathF.PI) a += MathF.PI * 2f;
        return a;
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
