using DotRecast.Recast;
using System;
using System.Buffers;
using System.Collections.Generic;
using System.Numerics;

namespace Navmesh.Organic;

public static class TerrainMetricsBaker
{
    public static void BakePolygonFlags(RcCompactHeightfield chf, RcPolyMesh pmesh, Gpu.GpuSurfaceField? surfaceField = null)
    {
        for (int i = 0; i < pmesh.npolys; ++i)
            pmesh.flags[i] = 1;

        if (chf.dist == null || chf.spanCount <= 0 || pmesh.npolys <= 0 || chf.width <= 0 || chf.height <= 0)
            return;

        var floatPool = BuildArrayPools.Get<float>();
        var vecPool = BuildArrayPools.Get<Vector3>();
        var boolPool = BuildArrayPools.Get<bool>();
        float[] spanRoughness = floatPool.Rent(chf.spanCount);
        float[] spanCurbHeight = floatPool.Rent(chf.spanCount);
        Vector3[] spanNormals = vecPool.Rent(chf.spanCount);
        bool[] hasSpanSem = boolPool.Rent(chf.spanCount);
        float[] spanPreciseY = floatPool.Rent(chf.spanCount);

        try
        {
            Array.Clear(spanCurbHeight, 0, chf.spanCount);
            if (surfaceField != null)
            {
                ComputeSpanSemanticsMetrics(chf, surfaceField, spanRoughness, spanCurbHeight, spanNormals, hasSpanSem, spanPreciseY);
            }
            else
            {
                Array.Clear(hasSpanSem, 0, chf.spanCount);
                ComputeSpanRoughness(chf, spanRoughness);
            }

            int nvp = pmesh.nvp;
            int bs = pmesh.borderSize;
            Span<int> polyVx = stackalloc int[Math.Max(nvp, 12)];
            Span<int> polyVz = stackalloc int[Math.Max(nvp, 12)];

            for (int pIdx = 0; pIdx < pmesh.npolys; ++pIdx)
            {
                int pBase = pIdx * nvp * 2;
                int npoly = 0;
                int minX = chf.width - 1;
                int maxX = 0;
                int minZ = chf.height - 1;
                int maxZ = 0;
                int sumY = 0;

                for (int j = 0; j < nvp; ++j)
                {
                    int vIdx = pmesh.polys[pBase + j];
                    if (vIdx == RcConstants.RC_MESH_NULL_IDX)
                        break;

                    int vx = pmesh.verts[vIdx * 3 + 0] + bs;
                    int vy = pmesh.verts[vIdx * 3 + 1];
                    int vz = pmesh.verts[vIdx * 3 + 2] + bs;

                    if (npoly < polyVx.Length)
                    {
                        polyVx[npoly] = vx;
                        polyVz[npoly] = vz;
                    }
                    npoly++;

                    minX = Math.Min(minX, vx);
                    maxX = Math.Max(maxX, vx);
                    minZ = Math.Min(minZ, vz);
                    maxZ = Math.Max(maxZ, vz);
                    sumY += vy;
                }

                if (npoly < 3)
                    continue;

                int clampedMinX = Math.Clamp(minX, 0, chf.width - 1);
                int clampedMaxX = Math.Clamp(maxX, 0, chf.width - 1);
                int clampedMinZ = Math.Clamp(minZ, 0, chf.height - 1);
                int clampedMaxZ = Math.Clamp(maxZ, 0, chf.height - 1);
                if (clampedMinX > clampedMaxX || clampedMinZ > clampedMaxZ)
                    continue;

                float avgY = (float)sumY / npoly;
                int reg = pmesh.regs[pIdx];
                int maxHeightDelta = chf.walkableClimb + 6;
                int spanW = clampedMaxX - clampedMinX + 1;
                int spanH = clampedMaxZ - clampedMinZ + 1;
                int stepX = Math.Max(1, spanW / 16);
                int stepZ = Math.Max(1, spanH / 16);

                float sumDist = 0f;
                float minDist = float.MaxValue;
                float sumRough = 0f;
                float sumRoughSq = 0f;
                float maxCurb = 0f;
                Vector3 sumN = Vector3.Zero;
                int normalCount = 0;
                int count = 0;

                for (int gz = clampedMinZ; gz <= clampedMaxZ; gz += stepZ)
                {
                    for (int gx = clampedMinX; gx <= clampedMaxX; gx += stepX)
                    {
                        if (!PointInPolyXZ(gx, gz, polyVx[..npoly], polyVz[..npoly]))
                            continue;

                        int spanIdx = FindMatchingSpan(chf, gx, gz, avgY, reg, maxHeightDelta);
                        if (spanIdx < 0)
                            continue;

                        float d = chf.dist[spanIdx];
                        float r = spanRoughness[spanIdx];
                        sumDist += d;
                        if (d < minDist)
                            minDist = d;
                        sumRough += r;
                        sumRoughSq += r * r;
                        if (spanCurbHeight[spanIdx] > maxCurb)
                            maxCurb = spanCurbHeight[spanIdx];
                        if (hasSpanSem[spanIdx])
                        {
                            sumN += spanNormals[spanIdx];
                            normalCount++;
                        }
                        count++;
                    }
                }

                // Sample along polygon edges (nudged slightly inward) so thin curb steps on large polygons are never skipped
                if (stepX > 1 || stepZ > 1)
                {
                    float polyCx = 0f, polyCz = 0f;
                    for (int e = 0; e < npoly; ++e)
                    {
                        polyCx += polyVx[e];
                        polyCz += polyVz[e];
                    }
                    polyCx /= npoly;
                    polyCz /= npoly;

                    for (int e = 0; e < npoly; ++e)
                    {
                        int eNext = (e + 1) % npoly;
                        for (int sIdx = 0; sIdx <= 8; ++sIdx)
                        {
                            float t = sIdx / 8f;
                            float ex = polyVx[e] + (polyVx[eNext] - polyVx[e]) * t;
                            float ez = polyVz[e] + (polyVz[eNext] - polyVz[e]) * t;
                            float dirX = polyCx - ex;
                            float dirZ = polyCz - ez;
                            float len = MathF.Sqrt(dirX * dirX + dirZ * dirZ);
                            if (len > 1e-3f)
                            {
                                ex += (dirX / len) * 1.0f;
                                ez += (dirZ / len) * 1.0f;
                            }

                            int gx = Math.Clamp((int)MathF.Round(ex), clampedMinX, clampedMaxX);
                            int gz = Math.Clamp((int)MathF.Round(ez), clampedMinZ, clampedMaxZ);
                            int spanIdx = FindMatchingSpan(chf, gx, gz, avgY, reg, maxHeightDelta);
                            if (spanIdx >= 0 && spanCurbHeight[spanIdx] > maxCurb)
                                maxCurb = spanCurbHeight[spanIdx];
                        }
                    }
                }

                // Fallback to centroid cell if polygon was too thin to hit grid samples
                if (count == 0)
                {
                    int cx = Math.Clamp((minX + maxX) / 2, 0, chf.width - 1);
                    int cz = Math.Clamp((minZ + maxZ) / 2, 0, chf.height - 1);
                    int spanIdx = FindMatchingSpan(chf, cx, cz, avgY, reg, maxHeightDelta * 2);
                    if (spanIdx >= 0)
                    {
                        sumDist = minDist = chf.dist[spanIdx];
                        float r = spanRoughness[spanIdx];
                        sumRough = r;
                        sumRoughSq = r * r;
                        maxCurb = spanCurbHeight[spanIdx];
                        if (hasSpanSem[spanIdx])
                        {
                            sumN = spanNormals[spanIdx];
                            normalCount = 1;
                        }
                        count = 1;
                    }
                }

                if (count > 0)
                {
                    float meanDist = sumDist / count;
                    float blendedDist = 0.7f * meanDist + 0.3f * minDist;
                    float worldClearance = blendedDist * 0.5f * chf.cs;
                    float clearance01 = Math.Clamp(worldClearance / 6.0f, 0f, 1f);

                    float meanRough = sumRough / count;
                    float variance = MathF.Max(0f, sumRoughSq / count - meanRough * meanRough);
                    float stdRough = MathF.Sqrt(variance);

                    float roughness01;
                    if (surfaceField != null && normalCount > 0)
                    {
                        float sphericalVar = normalCount > 1 ? Math.Clamp(1f - sumN.Length() / normalCount, 0f, 1f) : 0f;
                        roughness01 = Math.Clamp((meanRough * 0.7f + stdRough * 0.5f + sphericalVar * 3.5f) / 0.55f, 0f, 1f);
                    }
                    else
                    {
                        roughness01 = Math.Clamp((meanRough + stdRough) / 0.85f, 0f, 1f);
                    }

                    pmesh.flags[pIdx] = Navmesh.EncodeTerrainMetrics(1, clearance01, roughness01, maxCurb);
                }
            }
        }
        finally
        {
            floatPool.Return(spanRoughness);
            floatPool.Return(spanCurbHeight);
            vecPool.Return(spanNormals);
            boolPool.Return(hasSpanSem);
            floatPool.Return(spanPreciseY);
        }
    }

    private static void ComputeSpanSemanticsMetrics(
        RcCompactHeightfield chf,
        Gpu.GpuSurfaceField surfaceField,
        float[] spanRoughness,
        float[] spanCurbHeight,
        Vector3[] spanNormals,
        bool[] hasSpanSem,
        float[] spanPreciseY)
    {
        int w = chf.width;
        int h = chf.height;
        var floatPool = BuildArrayPools.Get<float>();
        float[] spanIntraVar = floatPool.Rent(chf.spanCount);

        try
        {
            for (int z = 0; z < h; ++z)
            {
                for (int x = 0; x < w; ++x)
                {
                    ref RcCompactCell cell = ref chf.cells[x + z * w];
                    for (int i = cell.index, ni = cell.index + cell.count; i < ni; ++i)
                    {
                        if (surfaceField.TryFindSpanSemantics(x, z, chf.spans[i].y, out var sem))
                        {
                            hasSpanSem[i] = true;
                            spanNormals[i] = sem.Normal;
                            spanPreciseY[i] = sem.PreciseMaxY;
                            spanIntraVar[i] = sem.IntraNormalVar;
                        }
                        else
                        {
                            hasSpanSem[i] = false;
                            spanNormals[i] = Vector3.UnitY;
                            spanPreciseY[i] = chf.bmin.Y + chf.spans[i].y * chf.ch;
                            spanIntraVar[i] = 0f;
                        }
                    }
                }
            }

            float curbSlopeLimit = chf.cs * 1.15f;
            var curbFrontier = new List<(int x, int z, int i, float curb)>(64);
            var nextFrontier = new List<(int x, int z, int i, float curb)>(128);

            for (int z = 0; z < h; ++z)
            {
                for (int x = 0; x < w; ++x)
                {
                    ref RcCompactCell cell = ref chf.cells[x + z * w];
                    for (int i = cell.index, ni = cell.index + cell.count; i < ni; ++i)
                    {
                        ref RcCompactSpan s = ref chf.spans[i];
                        Vector3 n0 = spanNormals[i];
                        float y0 = spanPreciseY[i];
                        float sumNormalDiff = 0f;
                        int connCount = 0;
                        float maxCurb = 0f;

                        for (int dir = 0; dir < 4; ++dir)
                        {
                            int dx = RcCommons.GetDirOffsetX(dir);
                            int dz = RcCommons.GetDirOffsetY(dir);
                            int ax = x + dx;
                            int az = z + dz;
                            if ((uint)ax >= (uint)w || (uint)az >= (uint)h)
                                continue;

                            int con = RcCommons.GetCon(ref s, dir);
                            if (con != RcConstants.RC_NOT_CONNECTED)
                            {
                                int ai = chf.cells[ax + az * w].index + con;
                                if (hasSpanSem[i] && hasSpanSem[ai])
                                {
                                    float ndiff = 1f - Math.Clamp(Vector3.Dot(n0, spanNormals[ai]), -1f, 1f);
                                    sumNormalDiff += ndiff;
                                    connCount++;
                                }

                                float rawDy = spanPreciseY[ai] - y0;
                                float stepY = MathF.Abs(rawDy);
                                if (stepY >= 0.25f)
                                {
                                    float expectedDy = n0.Y > 0.2f
                                        ? -(n0.X * dx * chf.cs + n0.Z * dz * chf.cs) / n0.Y
                                        : 0f;
                                    float residual = MathF.Abs(rawDy - expectedDy);
                                    if (stepY > curbSlopeLimit || residual >= 0.22f)
                                        maxCurb = MathF.Max(maxCurb, stepY);
                                }
                            }
                            else
                            {
                                // Detect slightly higher curb steps whose neighbor span isn't directly linked
                                ref RcCompactCell adjCell = ref chf.cells[ax + az * w];
                                for (int ai = adjCell.index, ani = adjCell.index + adjCell.count; ai < ani; ++ai)
                                {
                                    if (chf.areas[ai] == RcConstants.RC_NULL_AREA)
                                        continue;
                                    float stepY = MathF.Abs(spanPreciseY[ai] - y0);
                                    if (stepY is >= 0.25f and <= 1.25f)
                                        maxCurb = MathF.Max(maxCurb, stepY);
                                }
                            }
                        }

                        float avgNormalDiff = connCount > 0 ? sumNormalDiff / connCount : 0f;
                        spanRoughness[i] = 0.75f * avgNormalDiff + 0.65f * spanIntraVar[i];
                        spanCurbHeight[i] = maxCurb;
                        if (maxCurb > 0f)
                            curbFrontier.Add((x, z, i, maxCurb));
                    }
                }
            }

            // Propagate detected curb height 2 cells onto adjacent walkable spans over active frontier only
            for (int pass = 0; pass < 2 && curbFrontier.Count > 0; ++pass)
            {
                nextFrontier.Clear();
                for (int k = 0; k < curbFrontier.Count; ++k)
                {
                    var (x, z, i, c) = curbFrontier[k];
                    if (c < spanCurbHeight[i])
                        c = spanCurbHeight[i];
                    ref RcCompactSpan s = ref chf.spans[i];
                    for (int dir = 0; dir < 4; ++dir)
                    {
                        int con = RcCommons.GetCon(ref s, dir);
                        if (con == RcConstants.RC_NOT_CONNECTED)
                            continue;
                        int ax = x + RcCommons.GetDirOffsetX(dir);
                        int az = z + RcCommons.GetDirOffsetY(dir);
                        int ai = chf.cells[ax + az * w].index + con;
                        if (c > spanCurbHeight[ai])
                        {
                            spanCurbHeight[ai] = c;
                            if (pass == 0)
                                nextFrontier.Add((ax, az, ai, c));
                        }
                    }
                }
                (curbFrontier, nextFrontier) = (nextFrontier, curbFrontier);
            }
        }
        finally
        {
            floatPool.Return(spanIntraVar);
        }
    }

    private static void ComputeSpanRoughness(RcCompactHeightfield chf, float[] spanRoughness)
    {
        int w = chf.width;
        int h = chf.height;
        float invCs = chf.cs > 1e-5f ? 1f / chf.cs : 1f;

        Span<bool> hasDir = stackalloc bool[4];
        Span<float> dy = stackalloc float[4];

        for (int z = 0; z < h; ++z)
        {
            for (int x = 0; x < w; ++x)
            {
                ref RcCompactCell cell = ref chf.cells[x + z * w];
                for (int i = cell.index, ni = cell.index + cell.count; i < ni; ++i)
                {
                    ref RcCompactSpan s = ref chf.spans[i];
                    float maxSlope = 0f;

                    for (int dir = 0; dir < 4; ++dir)
                    {
                        int con = RcCommons.GetCon(ref s, dir);
                        if (con == RcConstants.RC_NOT_CONNECTED)
                        {
                            hasDir[dir] = false;
                            dy[dir] = 0f;
                            continue;
                        }

                        int ax = x + RcCommons.GetDirOffsetX(dir);
                        int az = z + RcCommons.GetDirOffsetY(dir);
                        int ai = chf.cells[ax + az * w].index + con;
                        float deltaY = (chf.spans[ai].y - s.y) * chf.ch;
                        hasDir[dir] = true;
                        dy[dir] = deltaY;
                        float slope = MathF.Abs(deltaY) * invCs;
                        if (slope > maxSlope)
                            maxSlope = slope;
                    }

                    float bump = 0f;
                    if (hasDir[0] && hasDir[2])
                        bump += MathF.Abs(dy[0] + dy[2]) * invCs;
                    if (hasDir[1] && hasDir[3])
                        bump += MathF.Abs(dy[1] + dy[3]) * invCs;

                    spanRoughness[i] = 0.5f * maxSlope + 0.5f * bump;
                }
            }
        }
    }

    private static int FindMatchingSpan(RcCompactHeightfield chf, int gx, int gz, float targetY, int reg, int maxDelta)
    {
        ref RcCompactCell cell = ref chf.cells[gx + gz * chf.width];
        int bestIdx = -1;
        float bestScore = float.MaxValue;

        for (int i = cell.index, ni = cell.index + cell.count; i < ni; ++i)
        {
            if (chf.areas[i] == RcConstants.RC_NULL_AREA)
                continue;

            ref RcCompactSpan s = ref chf.spans[i];
            float dy = MathF.Abs(s.y - targetY);
            if (dy > maxDelta)
                continue;

            float regPenalty = (reg != 0 && s.reg != reg) ? 100f : 0f;
            float score = dy + regPenalty;
            if (score < bestScore)
            {
                bestScore = score;
                bestIdx = i;
            }
        }

        return bestIdx;
    }

    private static bool PointInPolyXZ(int px, int pz, ReadOnlySpan<int> vx, ReadOnlySpan<int> vz)
    {
        bool inside = false;
        int n = vx.Length;
        for (int i = 0, j = n - 1; i < n; j = i++)
        {
            int xi = vx[i], zi = vz[i];
            int xj = vx[j], zj = vz[j];
            if ((zi > pz) != (zj > pz))
            {
                float crossX = (float)(xj - xi) * (pz - zi) / (zj - zi) + xi;
                if (px <= crossX)
                    inside = !inside;
            }
        }
        return inside;
    }
}
