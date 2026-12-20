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
    private const int GaussSeidelIterations = 14;
    private const float OuCorrelationLength = 14.0f;
    private static readonly IDtQueryFilter DefaultFilter = new DtQueryDefaultFilter();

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

        // Per-trip persistent lane preference in [0.32, 0.68] around centerline 0.5
        float betaSample = SampleSymmetricBeta25(rng); // [0, 1] peaked smoothly at 0.5
        float tripLaneMean = 0.5f + (betaSample - 0.5f) * 0.36f * cfg.RandomnessMultiplier;

        var portalLefts = new List<Vector3>(corridor.Count);
        var portalRights = new List<Vector3>(corridor.Count);
        var portalFromPolys = new List<long>(corridor.Count);
        var portalToPolys = new List<long>(corridor.Count);
        var segStart = clampedStart;
        float pendingOffMeshLateralShift = 0f;
        Vector2 pendingOffMeshTangentXZ = Vector2.Zero;

        for (int i = 0; i < corridor.Count - 1; ++i)
        {
            long fromRef = corridor[i];
            long toRef = corridor[i + 1];

            if (!TryGetPortalPoints(nav, fromRef, toRef, out var left, out var right, out bool isOffMesh))
                return null;

            var fromArea = GetAreaId(nav, fromRef);
            var toArea = GetAreaId(nav, toRef);
            bool isSpecial = isOffMesh || toArea != Navmesh.AreaId.Default;

            if (isSpecial)
            {
                var anchor = 0.5f * (left + right);

                // Disperse regular jump/drop off-mesh links laterally along the ledge while keeping Cosmoliner/Warp pads exact
                bool allowLateralLedgeJitter = isOffMesh
                    && cfg.RandomnessMultiplier > 0.01f
                    && fromArea is Navmesh.AreaId.Default
                    && toArea is Navmesh.AreaId.Default;

                if (allowLateralLedgeJitter)
                {
                    anchor = TryJitterOffMeshEntry(
                        meshQuery, nav, fromRef, toRef, anchor, cfg.RandomnessMultiplier, rng,
                        out pendingOffMeshLateralShift, out pendingOffMeshTangentXZ);
                }
                else if (isOffMesh && pendingOffMeshTangentXZ != Vector2.Zero && toArea == Navmesh.AreaId.Default)
                {
                    // Apply matching lateral shift on landing polygon boundary so jump vector stays parallel
                    var shiftedExit = anchor + new Vector3(
                        pendingOffMeshTangentXZ.X * pendingOffMeshLateralShift,
                        0f,
                        pendingOffMeshTangentXZ.Y * pendingOffMeshLateralShift);
                    if (meshQuery.ClosestPointOnPolyBoundary(toRef, shiftedExit.SystemToRecast(), out var clampedExit).Succeeded())
                    {
                        var cand = clampedExit.RecastToSystem();
                        if (Vector3.DistanceSquared(cand, anchor) <= 0.55f * 0.55f)
                            anchor = cand;
                    }
                    pendingOffMeshLateralShift = 0f;
                    pendingOffMeshTangentXZ = Vector2.Zero;
                }
                else
                {
                    pendingOffMeshLateralShift = 0f;
                    pendingOffMeshTangentXZ = Vector2.Zero;
                }

                if (portalLefts.Count > 0)
                {
                    RelaxAndAppendSegment(meshQuery, segStart, anchor, portalLefts, portalRights, portalFromPolys, portalToPolys, tripLaneMean, cfg, rng, avoidCenter, avoidRadius, esdf, result);
                    portalLefts.Clear();
                    portalRights.Clear();
                    portalFromPolys.Clear();
                    portalToPolys.Clear();
                }

                AppendWaypointDedup(result, new Waypoint(anchor, toArea));
                segStart = anchor;
            }
            else
            {
                pendingOffMeshLateralShift = 0f;
                pendingOffMeshTangentXZ = Vector2.Zero;
                portalLefts.Add(left);
                portalRights.Add(right);
                portalFromPolys.Add(fromRef);
                portalToPolys.Add(toRef);
            }
        }

        if (portalLefts.Count > 0)
        {
            RelaxAndAppendSegment(meshQuery, segStart, clampedEnd, portalLefts, portalRights, portalFromPolys, portalToPolys, tripLaneMean, cfg, rng, avoidCenter, avoidRadius, esdf, result);
        }

        if (Vector3.DistanceSquared(result[^1].Position, endPos) > 1e-4f)
            result.Add(new Waypoint(endPos));

        return result;
    }

    private static Vector3 TryJitterOffMeshEntry(
        DtNavMeshQuery meshQuery,
        DtNavMesh nav,
        long groundPolyRef,
        long offMeshPolyRef,
        Vector3 anchor,
        float randomness,
        Random rng,
        out float appliedShift,
        out Vector2 tangentXZ)
    {
        appliedShift = 0f;
        tangentXZ = Vector2.Zero;

        if (nav.GetTileAndPolyByRef(offMeshPolyRef, out var omTile, out var omPoly).Failed()
            || omPoly.GetPolyType() != DtPolyTypes.DT_POLYTYPE_OFFMESH_CONNECTION)
        {
            return anchor;
        }

        int v0 = omPoly.verts[0] * 3;
        int v1 = omPoly.verts[1] * 3;
        var p0 = new Vector3(omTile.data.verts[v0], omTile.data.verts[v0 + 1], omTile.data.verts[v0 + 2]);
        var p1 = new Vector3(omTile.data.verts[v1], omTile.data.verts[v1 + 1], omTile.data.verts[v1 + 2]);
        var jumpDirXZ = new Vector2(p1.X - p0.X, p1.Z - p0.Z);
        float len = jumpDirXZ.Length();
        if (len < 0.1f)
            return anchor;

        jumpDirXZ /= len;
        var perp = new Vector2(-jumpDirXZ.Y, jumpDirXZ.X);
        float shift = (rng.NextSingle() * 2f - 1f) * 0.45f * randomness;
        var candidate = anchor + new Vector3(perp.X * shift, 0f, perp.Y * shift);

        if (meshQuery.ClosestPointOnPolyBoundary(groundPolyRef, candidate.SystemToRecast(), out var clampedRc).Succeeded())
        {
            var clamped = clampedRc.RecastToSystem();
            float actualDist = Vector3.Distance(clamped, anchor);
            if (actualDist is >= 0.05f and <= 0.50f && MathF.Abs(clamped.Y - anchor.Y) < 0.25f)
            {
                tangentXZ = perp;
                appliedShift = Vector2.Dot(new Vector2(clamped.X - anchor.X, clamped.Z - anchor.Z), perp);
                return clamped;
            }
        }

        return anchor;
    }

    private static void RelaxAndAppendSegment(
        DtNavMeshQuery meshQuery,
        Vector3 segStart,
        Vector3 segEnd,
        List<Vector3> portalLefts,
        List<Vector3> portalRights,
        List<long> portalFromPolys,
        List<long> portalToPolys,
        float tripLaneMean,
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
            float ouOffset = SampleStandardNormal(rng) * effSigma * 0.6f;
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

                if (tMin > tMax)
                    tMin = tMax = 0.5f;

                tMinArr[k] = tMin;
                tMaxArr[k] = tMax;

                var mid = left + 0.5f * d;
                float ds = Vector3.Distance(prevMid, mid);
                prevMid = mid;

                if (effSigma > 1e-4f)
                {
                    float decay = MathF.Exp(-ds / OuCorrelationLength);
                    float noiseStd = effSigma * MathF.Sqrt(MathF.Max(0f, 1f - decay * decay));
                    ouOffset = ouOffset * decay + noiseStd * SampleStandardNormal(rng);
                }
                else
                {
                    ouOffset = 0f;
                }

                // Mean-revert toward tripLaneMean in wide corridors; collapse toward 0.5 in narrow doorways
                float widthAtten = Math.Clamp((widthXZ - 1.5f) / 4.0f, 0f, 1f);
                float baseCenter = 0.5f + (tripLaneMean - 0.5f) * widthAtten;
                float mu = Math.Clamp(baseCenter + ouOffset * widthAtten, tMin, tMax);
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

            for (int k = 1; k <= m; ++k)
                pArr[k] = SnapPointToPolyHeight(meshQuery, portalToPolys[k - 1], portalFromPolys[k - 1], pArr[k]);

            var segmentPts = new List<Vector3>(m);
            for (int k = 1; k <= m; ++k)
            {
                var pt = pArr[k];
                var prev = segmentPts.Count > 0 ? segmentPts[^1] : output[^1].Position;
                if (Vector3.DistanceSquared(prev, pt) < 0.20f * 0.20f)
                    continue;
                segmentPts.Add(pt);
            }

            if (segmentPts.Count >= 2)
            {
                var rayScratch = new List<long>(16);
                for (int i = 0; i < segmentPts.Count;)
                {
                    var prev = i > 0 ? segmentPts[i - 1] : output[^1].Position;
                    var cur = segmentPts[i];
                    var next = (i + 1 < segmentPts.Count) ? segmentPts[i + 1] : segEnd;

                    var d1 = new Vector2(cur.X - prev.X, cur.Z - prev.Z);
                    var d2 = new Vector2(next.X - cur.X, next.Z - cur.Z);
                    float len1 = d1.Length();
                    float len2 = d2.Length();
                    if (len1 > 1e-4f && len2 > 1e-4f
                        && Vector2.Dot(d1, d2) < -0.25f * len1 * len2
                        && Vector3.Distance(prev, next) < 6.0f
                        && HasClearNavmeshSegment(meshQuery, prev, next, rayScratch))
                    {
                        segmentPts.RemoveAt(i);
                        i = Math.Max(0, i - 1);
                        continue;
                    }
                    ++i;
                }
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
        var pPrev = pArr[k - 1];
        var pCur = pArr[k];
        var pNext = pArr[k + 1];

        // Chord-length-weighted collinearity anchor eliminates oblique-portal kinks across uneven polygon sizes
        float hPrev = MathF.Max(0.15f, Vector3.Distance(pCur, pPrev));
        float hNext = MathF.Max(0.15f, Vector3.Distance(pNext, pCur));
        float alpha = Math.Clamp(hPrev / (hPrev + hNext), 0.12f, 0.88f);
        var collinearTarget = Vector3.Lerp(pPrev, pNext, alpha);

        float wAnchor = (2f * wLen) + (4f * wCurv);
        float a = wAnchor * dSq + driftWArr[k];
        float b = wAnchor * Vector3.Dot(collinearTarget - l, d) + driftWArr[k] * muArr[k];

        if (k > 1)
        {
            float hPrev2 = MathF.Max(0.45f, Vector3.Distance(pPrev, pArr[k - 2]));
            float ratioPrev = Math.Clamp(hPrev / hPrev2, 0.5f, 1.5f);
            var targetPrev = pPrev + (pPrev - pArr[k - 2]) * ratioPrev;
            a += wCurv * dSq;
            b += wCurv * Vector3.Dot(targetPrev - l, d);
        }

        if (k < m)
        {
            float hNext2 = MathF.Max(0.45f, Vector3.Distance(pArr[k + 2], pNext));
            float ratioNext = Math.Clamp(hNext / hNext2, 0.5f, 1.5f);
            var targetNext = pNext + (pNext - pArr[k + 2]) * ratioNext;
            a += wCurv * dSq;
            b += wCurv * Vector3.Dot(targetNext - l, d);
        }

        bool appliedEsdf = false;
        if (cfg.EnableEsdfWallRepulsion && esdf != null && esdf.Has2D && cfg.EsdfGroundRepulsionRadius > 0.1f && cfg.EsdfGroundRepulsionWeight > 0f)
        {
            if (esdf.Sample2D(pCur, out float wallDist, out var gradXZ) && wallDist < cfg.EsdfGroundRepulsionRadius && gradXZ != Vector2.Zero)
            {
                float u = 1f - wallDist / cfg.EsdfGroundRepulsionRadius;
                // Cap step repulsion to 40% of local wall distance so opposing walls converge smoothly onto hallway centerlines
                float repelMag = MathF.Min(cfg.EsdfGroundRepulsionWeight * u * u, MathF.Max(0.05f, 0.40f * wallDist));
                var targetRepelled = pCur + new Vector3(gradXZ.X, 0f, gradXZ.Y) * repelMag;
                const float wEsdf = 1.6f;
                a += wEsdf * dSq;
                b += wEsdf * Vector3.Dot(targetRepelled - l, d);
                appliedEsdf = true;
            }
        }

        float tCandidate = a > 1e-8f ? Math.Clamp(b / a, tMinArr[k], tMaxArr[k]) : muArr[k];
        float tNew = appliedEsdf
            ? Math.Clamp(0.65f * tCandidate + 0.35f * tArr[k], tMinArr[k], tMaxArr[k])
            : tCandidate;

        tArr[k] = tNew;
        pArr[k] = l + tNew * d;
    }

    private static Vector3 SnapPointToPolyHeight(DtNavMeshQuery meshQuery, long toRef, long fromRef, Vector3 pt)
    {
        var ptRc = pt.SystemToRecast();
        if (meshQuery.GetPolyHeight(toRef, ptRc, out float y).Succeeded() && float.IsFinite(y))
            return new Vector3(pt.X, y, pt.Z);
        if (meshQuery.GetPolyHeight(fromRef, ptRc, out y).Succeeded() && float.IsFinite(y))
            return new Vector3(pt.X, y, pt.Z);
        if (meshQuery.ClosestPointOnPoly(toRef, ptRc, out var cp, out _).Succeeded() && float.IsFinite(cp.Y))
            return new Vector3(pt.X, cp.Y, pt.Z);
        return pt;
    }

    private static bool HasClearNavmeshSegment(DtNavMeshQuery query, Vector3 from, Vector3 to, List<long> pathScratch)
    {
        var halfExt = new RcVec3f(0.8f, 2.0f, 0.8f);
        if (query.FindNearestPoly(from.SystemToRecast(), halfExt, DefaultFilter, out long startRef, out _, out _).Failed() || startRef == 0)
            return false;
        pathScratch.Clear();
        var hit = new DtRaycastHit { path = pathScratch };
        var toRc = to.SystemToRecast();
        if (query.Raycast(startRef, from.SystemToRecast(), toRc, DefaultFilter, 0, ref hit, 0).Failed() || hit.t < 0.999f)
            return false;
        if (pathScratch.Count > 0 && query.GetPolyHeight(pathScratch[^1], toRc, out float endY).Succeeded())
            return MathF.Abs(endY - to.Y) <= 0.75f;
        return true;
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

    private static float SampleSymmetricBeta25(Random rng)
    {
        // Fast Marsaglia-style approximation to Beta(2.5, 2.5) via average of 3 uniforms + normal polish
        float u = (rng.NextSingle() + rng.NextSingle() + rng.NextSingle()) / 3f;
        return Math.Clamp(u, 0.05f, 0.95f);
    }

    private static float SampleStandardNormal(Random rng)
    {
        float u1 = MathF.Max(1e-6f, rng.NextSingle());
        float u2 = rng.NextSingle() * (MathF.PI * 2f);
        return MathF.Sqrt(-2f * MathF.Log(u1)) * MathF.Cos(u2);
    }
}
