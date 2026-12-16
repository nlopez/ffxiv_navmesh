using DotRecast.Core.Numerics;
using DotRecast.Detour;
using Navmesh.Movement;
using System;
using System.Buffers;
using System.Collections.Generic;
using System.Numerics;

namespace Navmesh.Organic;

public static class ElasticPortalRelaxer
{
    private const int GaussSeidelIterations = 16;
    private const float OuCorrelationLength = 14.0f;

    public static bool TryGetPortalPoints(
        DtNavMesh nav,
        long from,
        long to,
        out Vector3 left,
        out Vector3 right,
        out bool isOffMesh)
    {
        left = default;
        right = default;
        isOffMesh = false;

        if (nav.GetTileAndPolyByRef(from, out var fromTile, out var fromPoly).Failed())
            return false;
        if (nav.GetTileAndPolyByRef(to, out var toTile, out var toPoly).Failed())
            return false;

        DtLink? link = null;
        for (int i = fromTile.polyLinks[fromPoly.index]; i != DtNavMesh.DT_NULL_LINK; i = fromTile.links[i].next)
        {
            if (fromTile.links[i].refs == to)
            {
                link = fromTile.links[i];
                break;
            }
        }
        if (link == null)
            return false;

        int fromType = fromPoly.GetPolyType();
        int toType = toPoly.GetPolyType();

        if (fromType == DtPolyTypes.DT_POLYTYPE_OFFMESH_CONNECTION && toType == DtPolyTypes.DT_POLYTYPE_OFFMESH_CONNECTION)
        {
            isOffMesh = true;
            int vi = toPoly.verts[0] * 3;
            left = right = new Vector3(toTile.data.verts[vi], toTile.data.verts[vi + 1], toTile.data.verts[vi + 2]);
            return true;
        }

        if (fromType == DtPolyTypes.DT_POLYTYPE_OFFMESH_CONNECTION)
        {
            isOffMesh = true;
            int vi = fromPoly.verts[link.edge] * 3;
            left = right = new Vector3(fromTile.data.verts[vi], fromTile.data.verts[vi + 1], fromTile.data.verts[vi + 2]);
            return true;
        }

        if (toType == DtPolyTypes.DT_POLYTYPE_OFFMESH_CONNECTION)
        {
            isOffMesh = true;
            for (int i = toTile.polyLinks[toPoly.index]; i != DtNavMesh.DT_NULL_LINK; i = toTile.links[i].next)
            {
                if (toTile.links[i].refs == from)
                {
                    int vi = toPoly.verts[toTile.links[i].edge] * 3;
                    left = right = new Vector3(toTile.data.verts[vi], toTile.data.verts[vi + 1], toTile.data.verts[vi + 2]);
                    return true;
                }
            }
            return false;
        }

        int v0 = fromPoly.verts[link.edge] * 3;
        int v1 = fromPoly.verts[(link.edge + 1) % fromPoly.vertCount] * 3;
        var p0 = new Vector3(fromTile.data.verts[v0], fromTile.data.verts[v0 + 1], fromTile.data.verts[v0 + 2]);
        var p1 = new Vector3(fromTile.data.verts[v1], fromTile.data.verts[v1 + 1], fromTile.data.verts[v1 + 2]);

        if (link.side != 0xff && (link.bmin != 0 || link.bmax != 255))
        {
            const float s = 1.0f / 255.0f;
            float tmin = link.bmin * s;
            float tmax = link.bmax * s;
            left = Vector3.Lerp(p0, p1, tmin);
            right = Vector3.Lerp(p0, p1, tmax);
        }
        else
        {
            left = p0;
            right = p1;
        }

        return true;
    }

    public static List<Waypoint>? RelaxPath(
        DtNavMeshQuery meshQuery,
        Vector3 startPos,
        Vector3 endPos,
        List<long> corridor,
        in OrganicConfigSnapshot cfg,
        Random rng,
        Vector3? avoidCenter = null,
        float avoidRadius = 0f,
        Gpu.EsdfField? esdf = null)
    {
        if (corridor.Count == 0)
            return null;

        var nav = meshQuery.GetAttachedNavMesh();
        if (meshQuery.ClosestPointOnPolyBoundary(corridor[0], startPos.SystemToRecast(), out var clampedStartRc).Failed())
            return null;
        if (meshQuery.ClosestPointOnPolyBoundary(corridor[^1], endPos.SystemToRecast(), out var clampedEndRc).Failed())
            return null;

        var clampedStart = clampedStartRc.RecastToSystem();
        var clampedEnd = clampedEndRc.RecastToSystem();

        var result = new List<Waypoint>(corridor.Count + 4);
        var startArea = GetAreaId(nav, corridor[0]);
        result.Add(new Waypoint(clampedStart, startArea));

        if (corridor.Count == 1)
        {
            if (Vector3.DistanceSquared(clampedStart, endPos) > 1e-4f)
                result.Add(new Waypoint(endPos));
            return result;
        }

        // Partition into ground segments separated by off-mesh connections or special area polygons
        var portalLefts = new List<Vector3>(corridor.Count);
        var portalRights = new List<Vector3>(corridor.Count);
        var segStart = clampedStart;

        for (int i = 0; i < corridor.Count - 1; ++i)
        {
            long fromRef = corridor[i];
            long toRef = corridor[i + 1];

            if (!TryGetPortalPoints(nav, fromRef, toRef, out var left, out var right, out bool isOffMesh))
                return null;

            var toArea = GetAreaId(nav, toRef);
            bool isSpecial = isOffMesh || toArea != Navmesh.AreaId.Default;

            if (isSpecial)
            {
                var anchor = 0.5f * (left + right);
                if (portalLefts.Count > 0)
                {
                    RelaxAndAppendSegment(segStart, anchor, portalLefts, portalRights, cfg, rng, avoidCenter, avoidRadius, esdf, result);
                    portalLefts.Clear();
                    portalRights.Clear();
                }

                AppendWaypointDedup(result, new Waypoint(anchor, toArea));
                segStart = anchor;
            }
            else
            {
                portalLefts.Add(left);
                portalRights.Add(right);
            }
        }

        if (portalLefts.Count > 0)
        {
            RelaxAndAppendSegment(segStart, clampedEnd, portalLefts, portalRights, cfg, rng, avoidCenter, avoidRadius, esdf, result);
        }

        if (Vector3.DistanceSquared(result[^1].Position, endPos) > 1e-4f)
            result.Add(new Waypoint(endPos));

        return result;
    }

    private static void RelaxAndAppendSegment(
        Vector3 segStart,
        Vector3 segEnd,
        List<Vector3> portalLefts,
        List<Vector3> portalRights,
        in OrganicConfigSnapshot cfg,
        Random rng,
        Vector3? avoidCenter,
        float avoidRadius,
        Gpu.EsdfField? esdf,
        List<Waypoint> output)
    {
        int m = portalLefts.Count;
        int pLen = m + 2;

        var lArr = ArrayPool<Vector3>.Shared.Rent(pLen);
        var dArr = ArrayPool<Vector3>.Shared.Rent(pLen);
        var pArr = ArrayPool<Vector3>.Shared.Rent(pLen);
        var tArr = ArrayPool<float>.Shared.Rent(pLen);
        var tMinArr = ArrayPool<float>.Shared.Rent(pLen);
        var tMaxArr = ArrayPool<float>.Shared.Rent(pLen);
        var muArr = ArrayPool<float>.Shared.Rent(pLen);
        var driftWArr = ArrayPool<float>.Shared.Rent(pLen);

        try
        {
            pArr[0] = segStart;
            pArr[m + 1] = segEnd;

            float effSigma = cfg.ElasticDriftSigma * cfg.RandomnessMultiplier;
            float ouState = SampleStandardNormal(rng) * effSigma;
            Vector3 prevMid = segStart;

            for (int k = 1; k <= m; ++k)
            {
                var left = portalLefts[k - 1];
                var right = portalRights[k - 1];
                var d = right - left;
                lArr[k] = left;
                dArr[k] = d;

                float widthXZ = MathF.Sqrt(d.X * d.X + d.Z * d.Z);
                float eps = widthXZ > 1e-4f ? MathF.Min(0.48f, cfg.PortalMargin / widthXZ) : 0.5f;
                float tMin = eps;
                float tMax = 1f - eps;

                if (avoidRadius > 0f && avoidCenter.HasValue)
                    ClipPortalIntervalForAvoid(left, d, avoidCenter.Value, avoidRadius, ref tMin, ref tMax);

                tMinArr[k] = tMin;
                tMaxArr[k] = tMax;

                var mid = left + 0.5f * d;
                float ds = Vector3.Distance(prevMid, mid);
                prevMid = mid;

                if (effSigma > 1e-4f)
                {
                    float decay = MathF.Exp(-ds / OuCorrelationLength);
                    float noiseStd = effSigma * MathF.Sqrt(MathF.Max(0f, 1f - decay * decay));
                    ouState = ouState * decay + noiseStd * SampleStandardNormal(rng);
                }
                else
                {
                    ouState = 0f;
                }

                float widthAtten = Math.Clamp((widthXZ - 1.5f) / 4.0f, 0f, 1f);
                float mu = Math.Clamp(0.5f + ouState * widthAtten, tMin, tMax);
                muArr[k] = mu;
                tArr[k] = mu;
                pArr[k] = left + mu * d;

                float clampedWSq = Math.Clamp(widthXZ * widthXZ, 0.25f, 25.0f);
                driftWArr[k] = cfg.ElasticDriftWeight * clampedWSq;
            }

            const float wLen = 1.0f;
            float wCurv = cfg.ElasticCurvatureWeight;

            for (int iter = 0; iter < GaussSeidelIterations; ++iter)
            {
                for (int k = 1; k <= m; ++k)
                    RelaxPortalIndex(k, m, wLen, wCurv, cfg, esdf, lArr, dArr, pArr, tArr, tMinArr, tMaxArr, muArr, driftWArr);

                for (int k = m; k >= 1; --k)
                    RelaxPortalIndex(k, m, wLen, wCurv, cfg, esdf, lArr, dArr, pArr, tArr, tMinArr, tMaxArr, muArr, driftWArr);
            }

            // Emit relaxed polyline, preserving arcs and skipping only duplicates / strictly collinear intermediates
            var segmentPts = new List<Vector3>(m);
            for (int k = 1; k <= m; ++k)
            {
                var pt = pArr[k];
                var prev = segmentPts.Count > 0 ? segmentPts[^1] : output[^1].Position;
                if (Vector3.DistanceSquared(prev, pt) < 0.20f * 0.20f)
                    continue;
                segmentPts.Add(pt);
            }

            for (int i = 0; i < segmentPts.Count; ++i)
            {
                var prev = output[^1].Position;
                var cur = segmentPts[i];
                var next = (i + 1 < segmentPts.Count) ? segmentPts[i + 1] : segEnd;

                if (IsNearlyCollinear(prev, cur, next, 0.02f))
                {
                    bool preserveEsdfArc = cfg.EnableEsdfWallRepulsion && esdf != null && esdf.Has2D
                        && esdf.Sample2D(cur, out float curWallDist, out _)
                        && curWallDist < cfg.EsdfGroundRepulsionRadius
                        && esdf.Sample2D(0.5f * (prev + next), out float midWallDist, out _)
                        && curWallDist - midWallDist > 0.12f;
                    if (!preserveEsdfArc)
                        continue;
                }

                AppendWaypointDedup(output, new Waypoint(cur, Navmesh.AreaId.Default));
            }
        }
        finally
        {
            ArrayPool<Vector3>.Shared.Return(lArr);
            ArrayPool<Vector3>.Shared.Return(dArr);
            ArrayPool<Vector3>.Shared.Return(pArr);
            ArrayPool<float>.Shared.Return(tArr);
            ArrayPool<float>.Shared.Return(tMinArr);
            ArrayPool<float>.Shared.Return(tMaxArr);
            ArrayPool<float>.Shared.Return(muArr);
            ArrayPool<float>.Shared.Return(driftWArr);
        }
    }

    private static void RelaxPortalIndex(
        int k,
        int m,
        float wLen,
        float wCurv,
        in OrganicConfigSnapshot cfg,
        Gpu.EsdfField? esdf,
        Vector3[] lArr,
        Vector3[] dArr,
        Vector3[] pArr,
        float[] tArr,
        float[] tMinArr,
        float[] tMaxArr,
        float[] muArr,
        float[] driftWArr)
    {
        var d = dArr[k];
        float dSq = d.LengthSquared();
        if (dSq < 1e-8f)
        {
            tArr[k] = 0.5f * (tMinArr[k] + tMaxArr[k]);
            pArr[k] = lArr[k] + tArr[k] * d;
            return;
        }

        var l = lArr[k];
        var sumNeighbors = pArr[k - 1] + pArr[k + 1];

        float a = 2f * wLen * dSq + 4f * wCurv * dSq + driftWArr[k];
        float b = wLen * Vector3.Dot(sumNeighbors - 2f * l, d)
                + wCurv * Vector3.Dot(2f * sumNeighbors - 4f * l, d)
                + driftWArr[k] * muArr[k];

        if (k > 1)
        {
            a += wCurv * dSq;
            var targetPrev = 2f * pArr[k - 1] - pArr[k - 2];
            b += wCurv * Vector3.Dot(targetPrev - l, d);
        }

        if (k < m)
        {
            a += wCurv * dSq;
            var targetNext = 2f * pArr[k + 1] - pArr[k + 2];
            b += wCurv * Vector3.Dot(targetNext - l, d);
        }

        if (cfg.EnableEsdfWallRepulsion && esdf != null && esdf.Has2D && cfg.EsdfGroundRepulsionRadius > 0.1f && cfg.EsdfGroundRepulsionWeight > 0f)
        {
            if (esdf.Sample2D(pArr[k], out float wallDist, out var gradXZ) && wallDist < cfg.EsdfGroundRepulsionRadius && gradXZ != Vector2.Zero)
            {
                float u = 1f - wallDist / cfg.EsdfGroundRepulsionRadius;
                float repelMag = cfg.EsdfGroundRepulsionWeight * u * u;
                var targetRepelled = pArr[k] + new Vector3(gradXZ.X, 0f, gradXZ.Y) * repelMag;
                const float wEsdf = 1.6f;
                a += wEsdf * dSq;
                b += wEsdf * Vector3.Dot(targetRepelled - l, d);
            }
        }

        float tNew = a > 1e-8f ? Math.Clamp(b / a, tMinArr[k], tMaxArr[k]) : muArr[k];
        tArr[k] = tNew;
        pArr[k] = l + tNew * d;
    }

    private static void ClipPortalIntervalForAvoid(Vector3 left, Vector3 d, Vector3 center, float radius, ref float tMin, ref float tMax)
    {
        float dx = d.X;
        float dz = d.Z;
        float a = dx * dx + dz * dz;
        if (a < 1e-6f)
            return;

        float fx = left.X - center.X;
        float fz = left.Z - center.Z;
        float b = fx * dx + fz * dz;
        float c = fx * fx + fz * fz - radius * radius;
        float disc = b * b - a * c;
        if (disc <= 0f)
            return;

        float sqrtDisc = MathF.Sqrt(disc);
        float u0 = (-b - sqrtDisc) / a;
        float u1 = (-b + sqrtDisc) / a;

        if (u1 <= tMin || u0 >= tMax)
            return;

        float leftLen = MathF.Max(0f, MathF.Min(tMax, u0) - tMin);
        float rightLen = MathF.Max(0f, tMax - MathF.Max(tMin, u1));
        if (leftLen <= 1e-4f && rightLen <= 1e-4f)
            return;

        if (leftLen >= rightLen)
            tMax = MathF.Min(tMax, u0);
        else
            tMin = MathF.Max(tMin, u1);
    }

    private static bool IsNearlyCollinear(Vector3 a, Vector3 b, Vector3 c, float tol)
    {
        var ac = c - a;
        float lenSq = ac.LengthSquared();
        if (lenSq < 1e-6f)
            return true;
        float t = Math.Clamp(Vector3.Dot(b - a, ac) / lenSq, 0f, 1f);
        var proj = a + t * ac;
        return Vector3.DistanceSquared(b, proj) <= tol * tol;
    }

    private static void AppendWaypointDedup(List<Waypoint> list, Waypoint wp)
    {
        if (list.Count > 0 && Vector3.DistanceSquared(list[^1].Position, wp.Position) < 0.04f)
        {
            if (wp.Type != Navmesh.AreaId.Default && list[^1].Type == Navmesh.AreaId.Default)
                list[^1] = wp;
            return;
        }
        list.Add(wp);
    }

    private static Navmesh.AreaId GetAreaId(DtNavMesh nav, long refs)
    {
        nav.GetPolyArea(refs, out var area);
        return (Navmesh.AreaId)area;
    }

    private static float SampleStandardNormal(Random rng)
    {
        float u1 = MathF.Max(1e-6f, rng.NextSingle());
        float u2 = rng.NextSingle() * (MathF.PI * 2f);
        return MathF.Sqrt(-2f * MathF.Log(u1)) * MathF.Cos(u2);
    }
}
