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
        Random rng,
        bool avoidLedgeDrops = false)
    {
        var path1 = new List<long>();
        query.FindPath(startRef, endRef, startPos, endPos, pass1Filter, ref path1, opt);
        if (path1.Count <= 3 || !cfg.EnableHomotopySampling || cfg.RandomnessMultiplier <= 0.01f)
            return path1;

        var nav = query.GetAttachedNavMesh();
        var pts1 = MeasureTrueCorridor(query, nav, path1, startPos, endPos, out float len1, out float heading1);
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

        if (avoidLedgeDrops && !ContainsOneWayLedgeDrop(nav, path1) && ContainsOneWayLedgeDrop(nav, path2))
            return path1;

        var pts2 = MeasureTrueCorridor(query, nav, path2, startPos, endPos, out float len2, out float heading2);
        if (len2 > len1 * cfg.HomotopyLengthTolerance)
            return path1;

        if (!AreCorridorsDivergent(path1, path2, pts1, pts2))
            return path1;

        float lMin = MathF.Min(len1, len2);
        float denom = MathF.Max(1f, lMin);
        float frac1 = (len1 - lMin) / denom;
        float frac2 = (len2 - lMin) / denom;

        // Higher RandomnessMultiplier lowers inverse temperature beta, flattening path-length preference
        float effBeta = cfg.HomotopyTemperature / MathF.Max(0.15f, cfg.RandomnessMultiplier);
        float score1 = -effBeta * frac1;
        float score2 = -effBeta * frac2;

        if (cameraForwardYaw.HasValue && cfg.HomotopyCameraBias > 0f)
        {
            score1 += cfg.HomotopyCameraBias * MathF.Cos(heading1 - cameraForwardYaw.Value);
            score2 += cfg.HomotopyCameraBias * MathF.Cos(heading2 - cameraForwardYaw.Value);
        }

        float maxScore = MathF.Max(score1, score2);
        float w1 = MathF.Exp(score1 - maxScore);
        float w2 = MathF.Exp(score2 - maxScore);
        float prob2 = w2 / (w1 + w2);

        return rng.NextSingle() < prob2 ? path2 : path1;
    }

    private static bool ContainsOneWayLedgeDrop(DtNavMesh nav, List<long> path)
    {
        for (int i = 0; i < path.Count; ++i)
        {
            long r = path[i];
            if (r == 0 || nav.GetTileAndPolyByRef(r, out var tile, out var poly).Failed())
                continue;
            if (poly.GetPolyType() != DtPolyTypes.DT_POLYTYPE_OFFMESH_CONNECTION)
                continue;
            if (tile.data?.header == null || tile.data.offMeshCons == null)
                continue;
            int ci = poly.index - tile.data.header.offMeshBase;
            if ((uint)ci >= (uint)tile.data.offMeshCons.Length)
                continue;
            var con = tile.data.offMeshCons[ci];
            if (NavmeshQuery.IsOneWayLedgeDrop(tile, poly, con.pos[0], con.pos[1]))
                return true;
        }
        return false;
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
                if (nav.GetTileAndPolyByRef(nRef, out _, out var nPoly).Succeeded()
                    && nPoly.GetPolyType() != DtPolyTypes.DT_POLYTYPE_OFFMESH_CONNECTION)
                {
                    penalized.Add(nRef);
                }
            }
        }
        return penalized;
    }

    private static List<Vector3> MeasureTrueCorridor(
        DtNavMeshQuery query,
        DtNavMesh nav,
        List<long> path,
        RcVec3f startPos,
        RcVec3f endPos,
        out float totalLength,
        out float initialHeading)
    {
        var startSys = startPos.RecastToSystem();
        var endSys = endPos.RecastToSystem();
        var straight = new List<DtStraightPath>(Math.Min(256, path.Count + 4));
        List<Vector3> pts;

        if (query.FindStraightPath(startPos, endPos, path, ref straight, 256, 0).Succeeded() && straight.Count >= 2)
        {
            pts = new List<Vector3>(straight.Count + 1);
            for (int i = 0; i < straight.Count; ++i)
                pts.Add(straight[i].pos.RecastToSystem());
            if (Vector3.DistanceSquared(pts[^1], endSys) > 0.01f)
                pts.Add(endSys);
        }
        else
        {
            pts = new List<Vector3>(path.Count + 2) { startSys };
            for (int i = 1; i < path.Count - 1; ++i)
                pts.Add(nav.GetPolyCenter(path[i]).RecastToSystem());
            pts.Add(endSys);
        }

        totalLength = 0f;
        Vector3 headingTarget = pts[^1];
        bool foundHeading = false;

        for (int i = 1; i < pts.Count; ++i)
        {
            var a = pts[i - 1];
            var b = pts[i];
            float seg = Vector3.Distance(a, b);
            if (!foundHeading && totalLength + seg >= 6.0f && seg > 1e-4f)
            {
                float t = (6.0f - totalLength) / seg;
                headingTarget = Vector3.Lerp(a, b, Math.Clamp(t, 0f, 1f));
                foundHeading = true;
            }
            totalLength += seg;
        }

        var d = headingTarget - startSys;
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

        // Measure max point-to-polyline XZ distance from pts2 onto pts1 segments
        float maxMinDistSq = 0f;
        for (int i = 0; i < pts2.Count; ++i)
        {
            // Sample densely along long string-pulled segments so wide divergence between two corners is caught
            var pA = pts2[i];
            var pB = i + 1 < pts2.Count ? pts2[i + 1] : pA;
            int samples = Math.Max(1, (int)MathF.Ceiling(Vector3.Distance(pA, pB) / 3.0f));
            for (int s = 0; s <= samples; ++s)
            {
                var p = samples > 0 ? Vector3.Lerp(pA, pB, (float)s / samples) : pA;
                float dSq = MinDistToPolylineXZSq(p, pts1);
                if (dSq > maxMinDistSq)
                    maxMinDistSq = dSq;
            }
        }

        return maxMinDistSq > 3.0f * 3.0f;
    }

    private static float MinDistToPolylineXZSq(Vector3 p, List<Vector3> poly)
    {
        if (poly.Count == 0)
            return 0f;
        if (poly.Count == 1)
        {
            float dx = p.X - poly[0].X;
            float dz = p.Z - poly[0].Z;
            return dx * dx + dz * dz;
        }

        float best = float.MaxValue;
        for (int j = 1; j < poly.Count; ++j)
        {
            var a = poly[j - 1];
            var b = poly[j];
            float abx = b.X - a.X;
            float abz = b.Z - a.Z;
            float lenSq = abx * abx + abz * abz;
            float t = lenSq > 1e-6f ? Math.Clamp(((p.X - a.X) * abx + (p.Z - a.Z) * abz) / lenSq, 0f, 1f) : 0f;
            float dx = a.X + t * abx - p.X;
            float dz = a.Z + t * abz - p.Z;
            float sq = dx * dx + dz * dz;
            if (sq < best)
                best = sq;
        }
        return best;
    }
}
