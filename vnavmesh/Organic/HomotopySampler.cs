using DotRecast.Core.Numerics;
using DotRecast.Detour;
using System;
using System.Collections.Generic;
using System.Numerics;

namespace Navmesh.Organic;

public static class HomotopySampler
{
    public static List<long> FindCorridor(
        DtNavMeshQuery query,
        long startRef,
        long endRef,
        RcVec3f startPos,
        RcVec3f endPos,
        OrganicQueryFilter pass1Filter,
        DtFindPathOption opt,
        in OrganicConfigSnapshot cfg,
        float? cameraForwardYaw,
        Random rng)
    {
        var path1 = new List<long>();
        query.FindPath(startRef, endRef, startPos, endPos, pass1Filter, ref path1, opt);
        if (path1.Count <= 3 || !cfg.EnableHomotopySampling || cfg.RandomnessMultiplier <= 0.01f)
            return path1;

        var nav = query.GetAttachedNavMesh();
        var startSys = startPos.RecastToSystem();
        var endSys = endPos.RecastToSystem();

        var centers1 = ExtractPathPoints(nav, path1, startSys, endSys, out float len1, out float heading1);
        if (len1 < 10f)
            return path1;

        var penalized = CollectOneRingCorridor(nav, path1, startRef, endRef);
        if (penalized.Count == 0)
            return path1;

        var pass2Filter = pass1Filter.WithHomotopyPenalty(penalized, cfg.HomotopyPenalty);
        var path2 = new List<long>();
        query.FindPath(startRef, endRef, startPos, endPos, pass2Filter, ref path2, opt);

        if (path2.Count == 0 || path2[^1] != path1[^1])
            return path1;

        var centers2 = ExtractPathPoints(nav, path2, startSys, endSys, out float len2, out float heading2);
        if (len2 > len1 * cfg.HomotopyLengthTolerance)
            return path1;

        if (!AreCorridorsDivergent(path1, path2, centers1, centers2))
            return path1;

        float lMin = MathF.Min(len1, len2);
        float denom = MathF.Max(1f, lMin);
        float frac1 = (len1 - lMin) / denom;
        float frac2 = (len2 - lMin) / denom;

        float score1 = -cfg.HomotopyTemperature * frac1;
        float score2 = -cfg.HomotopyTemperature * frac2;

        if (cameraForwardYaw.HasValue && cfg.HomotopyCameraBias > 0f)
        {
            score1 += cfg.HomotopyCameraBias * MathF.Cos(heading1 - cameraForwardYaw.Value);
            score2 += cfg.HomotopyCameraBias * MathF.Cos(heading2 - cameraForwardYaw.Value);
        }

        float maxScore = MathF.Max(score1, score2);
        float w1 = MathF.Exp(score1 - maxScore);
        float w2 = MathF.Exp(score2 - maxScore);
        float prob2 = (w2 / (w1 + w2)) * cfg.RandomnessMultiplier;

        return rng.NextSingle() < prob2 ? path2 : path1;
    }

    private static HashSet<long> CollectOneRingCorridor(DtNavMesh nav, List<long> path, long startRef, long endRef)
    {
        var penalized = new HashSet<long>(path.Count * 4);
        for (int idx = 1; idx < path.Count - 1; ++idx)
        {
            long r = path[idx];
            if (r == 0 || r == startRef || r == endRef)
                continue;
            if (nav.GetTileAndPolyByRef(r, out var tile, out var poly).Failed())
                continue;
            if (poly.GetPolyType() == DtPolyTypes.DT_POLYTYPE_OFFMESH_CONNECTION)
                continue;

            penalized.Add(r);
            for (int l = tile.polyLinks[poly.index]; l != DtNavMesh.DT_NULL_LINK; l = tile.links[l].next)
            {
                long nRef = tile.links[l].refs;
                if (nRef == 0 || nRef == startRef || nRef == endRef)
                    continue;
                if (nav.GetTileAndPolyByRef(nRef, out _, out var nPoly).Succeeded() && nPoly.GetPolyType() != DtPolyTypes.DT_POLYTYPE_OFFMESH_CONNECTION)
                    penalized.Add(nRef);
            }
        }
        return penalized;
    }

    private static List<Vector3> ExtractPathPoints(DtNavMesh nav, List<long> path, Vector3 startPos, Vector3 endPos, out float totalLength, out float initialHeading)
    {
        var pts = new List<Vector3>(path.Count + 2) { startPos };
        for (int i = 1; i < path.Count - 1; ++i)
            pts.Add(nav.GetPolyCenter(path[i]).RecastToSystem());
        pts.Add(endPos);

        totalLength = 0f;
        Vector3 headingTarget = pts[^1];
        bool foundHeading = false;

        for (int i = 1; i < pts.Count; ++i)
        {
            float seg = Vector3.Distance(pts[i - 1], pts[i]);
            totalLength += seg;
            if (!foundHeading && totalLength >= 6.0f)
            {
                headingTarget = pts[i];
                foundHeading = true;
            }
        }

        var d = headingTarget - startPos;
        initialHeading = MathF.Atan2(d.X, d.Z);
        return pts;
    }

    private static bool AreCorridorsDivergent(List<long> path1, List<long> path2, List<Vector3> pts1, List<Vector3> pts2)
    {
        var set1 = new HashSet<long>(path1);
        int overlap = 0;
        for (int i = 0; i < path2.Count; ++i)
        {
            if (set1.Contains(path2[i]))
                overlap++;
        }

        int minCount = Math.Min(path1.Count, path2.Count);
        if (minCount > 0 && (float)overlap / minCount >= 0.80f)
            return false;

        // Check max lateral XZ separation of pts2 relative to pts1
        float maxMinDistSq = 0f;
        for (int i = 1; i < pts2.Count - 1; ++i)
        {
            var p = pts2[i];
            float bestSq = float.MaxValue;
            for (int j = 0; j < pts1.Count; ++j)
            {
                float dx = p.X - pts1[j].X;
                float dz = p.Z - pts1[j].Z;
                float sq = dx * dx + dz * dz;
                if (sq < bestSq)
                    bestSq = sq;
            }
            if (bestSq > maxMinDistSq)
                maxMinDistSq = bestSq;
        }

        return maxMinDistSq > 2.5f * 2.5f;
    }
}
