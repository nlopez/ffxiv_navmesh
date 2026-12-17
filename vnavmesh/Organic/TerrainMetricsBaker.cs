using DotRecast.Recast;
using System;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Navmesh.Organic;

public static class TerrainMetricsBaker
{
    public static void BakePolygonFlags(RcCompactHeightfield chf, RcPolyMesh pmesh, Gpu.GpuSurfaceField? surfaceField = null)
        => BakePolygonFlagsCore(chf, pmesh, surfaceField, null, null);

    internal static void BakePolygonFlags(RcCompactHeightfield chf, RcPolyMesh pmesh, Gpu.GpuTileData? gpuData, Gpu.TileEsdf2D? esdf2D = null)
        => BakePolygonFlagsCore(chf, pmesh, null, gpuData, esdf2D);

    private static void BakePolygonFlagsCore(
        RcCompactHeightfield chf,
        RcPolyMesh pmesh,
        Gpu.GpuSurfaceField? surfaceField,
        Gpu.GpuTileData? gpuData,
        Gpu.TileEsdf2D? esdf2D)
    {
        for (int i = 0; i < pmesh.npolys; ++i)
            pmesh.flags[i] = 1;

        if (chf.spanCount <= 0 || pmesh.npolys <= 0 || chf.width <= 0 || chf.height <= 0)
            return;

        if (gpuData?.CompactMetrics != null && (chf.dist != null || esdf2D != null))
        {
            BakePolygonFlagsFromGpuMetrics(chf, pmesh, gpuData.CompactMetrics, esdf2D);
            return;
        }

        if (chf.dist == null)
            return;

        bool hasSem = surfaceField != null || gpuData != null;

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
            if (hasSem)
            {
                ComputeSpanSemanticsMetrics(chf, surfaceField, gpuData, spanRoughness, spanCurbHeight, spanNormals, hasSpanSem, spanPreciseY);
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

                    if (vx < minX) minX = vx;
                    if (vx > maxX) maxX = vx;
                    if (vz < minZ) minZ = vz;
                    if (vz > maxZ) maxZ = vz;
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

                var pVx = polyVx[..npoly];
                var pVz = polyVz[..npoly];

                for (int gz = clampedMinZ; gz <= clampedMaxZ; gz += stepZ)
                {
                    int rowBase = gz * chf.width;
                    for (int gx = clampedMinX; gx <= clampedMaxX; gx += stepX)
                    {
                        if (!PointInConvexPolyXZ(gx, gz, pVx, pVz))
                            continue;

                        int spanIdx = FindMatchingSpan(chf, rowBase + gx, avgY, reg, maxHeightDelta);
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
                    float invNpoly = 1f / npoly;
                    polyCx *= invNpoly;
                    polyCz *= invNpoly;

                    for (int e = 0; e < npoly; ++e)
                    {
                        int eNext = e + 1 < npoly ? e + 1 : 0;
                        float x0 = polyVx[e], z0 = polyVz[e];
                        float dx = polyVx[eNext] - x0;
                        float dz = polyVz[eNext] - z0;
                        for (int sIdx = 0; sIdx <= 8; ++sIdx)
                        {
                            float t = sIdx * 0.125f;
                            float ex = x0 + dx * t;
                            float ez = z0 + dz * t;
                            float dirX = polyCx - ex;
                            float dirZ = polyCz - ez;
                            float lenSq = dirX * dirX + dirZ * dirZ;
                            if (lenSq > 1e-6f)
                            {
                                float invLen = 1f / MathF.Sqrt(lenSq);
                                ex += dirX * invLen;
                                ez += dirZ * invLen;
                            }

                            int gx = Math.Clamp((int)MathF.Round(ex), clampedMinX, clampedMaxX);
                            int gz = Math.Clamp((int)MathF.Round(ez), clampedMinZ, clampedMaxZ);
                            int spanIdx = FindMatchingSpan(chf, gz * chf.width + gx, avgY, reg, maxHeightDelta);
                            if (spanIdx >= 0 && spanCurbHeight[spanIdx] > maxCurb)
                                maxCurb = spanCurbHeight[spanIdx];
                        }
                    }
                }

                // Fallback to centroid cell if polygon was too thin to hit grid samples
                if (count == 0)
                {
                    int cx = Math.Clamp((minX + maxX) >> 1, 0, chf.width - 1);
                    int cz = Math.Clamp((minZ + maxZ) >> 1, 0, chf.height - 1);
                    int spanIdx = FindMatchingSpan(chf, cz * chf.width + cx, avgY, reg, maxHeightDelta * 2);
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
                    float invCount = 1f / count;
                    float meanDist = sumDist * invCount;
                    float blendedDist = 0.7f * meanDist + 0.3f * minDist;
                    float worldClearance = blendedDist * 0.5f * chf.cs;
                    float clearance01 = Math.Clamp(worldClearance / 6.0f, 0f, 1f);

                    float meanRough = sumRough * invCount;
                    float variance = MathF.Max(0f, sumRoughSq * invCount - meanRough * meanRough);
                    float stdRough = MathF.Sqrt(variance);

                    float roughness01;
                    if (hasSem && normalCount > 0)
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

    private static void BakePolygonFlagsFromGpuMetrics(
        RcCompactHeightfield chf,
        RcPolyMesh pmesh,
        Gpu.GpuCompactMetrics[] metrics,
        Gpu.TileEsdf2D? esdf2D)
    {
        int nvp = pmesh.nvp;
        int bs = pmesh.borderSize;
        int w = chf.width;
        int h = chf.height;
        int innerW = Math.Max(1, w - 2 * bs);
        int innerH = Math.Max(1, h - 2 * bs);
        bool useDist = chf.dist != null;
        int esdfRes = esdf2D?.Resolution ?? 0;
        byte[]? esdfData = esdf2D?.Data;
        float esdfScale = esdf2D != null ? esdf2D.MaxDist / 255f : 0f;
        float esdfMulX = esdfRes > 0 ? (float)esdfRes / innerW : 0f;
        float esdfMulZ = esdfRes > 0 ? (float)esdfRes / innerH : 0f;

        Span<int> polyVx = stackalloc int[Math.Max(nvp, 12)];
        Span<int> polyVz = stackalloc int[Math.Max(nvp, 12)];

        const float PackedToWorld = 4.0f / 65535.0f;

        for (int pIdx = 0; pIdx < pmesh.npolys; ++pIdx)
        {
            int pBase = pIdx * nvp * 2;
            int npoly = 0;
            int minX = w - 1;
            int maxX = 0;
            int minZ = h - 1;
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

                if (vx < minX) minX = vx;
                if (vx > maxX) maxX = vx;
                if (vz < minZ) minZ = vz;
                if (vz > maxZ) maxZ = vz;
                sumY += vy;
            }

            if (npoly < 3)
                continue;

            int clampedMinX = Math.Clamp(minX, 0, w - 1);
            int clampedMaxX = Math.Clamp(maxX, 0, w - 1);
            int clampedMinZ = Math.Clamp(minZ, 0, h - 1);
            int clampedMaxZ = Math.Clamp(maxZ, 0, h - 1);
            if (clampedMinX > clampedMaxX || clampedMinZ > clampedMaxZ)
                continue;

            float avgY = (float)sumY / npoly;
            int reg = pmesh.regs[pIdx];
            int maxHeightDelta = chf.walkableClimb + 6;
            int spanW = clampedMaxX - clampedMinX + 1;
            int spanH = clampedMaxZ - clampedMinZ + 1;
            int stepX = Math.Max(1, spanW / 16);
            int stepZ = Math.Max(1, spanH / 16);

            float sumWorldClear = 0f;
            float minWorldClear = float.MaxValue;
            float sumRough = 0f;
            float sumRoughSq = 0f;
            float maxCurb = 0f;
            Vector3 sumN = Vector3.Zero;
            int count = 0;

            var pVx = polyVx[..npoly];
            var pVz = polyVz[..npoly];

            long signedArea2 = 0;
            for (int i = 0, j = npoly - 1; i < npoly; j = i++)
                signedArea2 += (long)(pVx[j] - pVx[0]) * (pVz[i] - pVz[0]) - (long)(pVz[j] - pVz[0]) * (pVx[i] - pVx[0]);
            int areaSign = signedArea2 > 0 ? 1 : (signedArea2 < 0 ? -1 : 0);

            for (int gz = clampedMinZ; gz <= clampedMaxZ; gz += stepZ)
            {
                int rowBase = gz * w;
                int tzRow = !useDist ? Math.Clamp((int)((gz - bs) * esdfMulZ), 0, esdfRes - 1) * esdfRes : 0;
                int gxStart = clampedMinX;
                int gxEnd = clampedMaxX;

                if (areaSign != 0)
                {
                    double xMinD = clampedMinX;
                    double xMaxD = clampedMaxX;
                    bool emptyRow = false;

                    for (int i = 0, j = npoly - 1; i < npoly; j = i++)
                    {
                        long dx = pVx[i] - pVx[j];
                        long dz = pVz[i] - pVz[j];
                        long rhs = areaSign * (dz * pVx[j] + dx * (gz - pVz[j]));
                        long a = areaSign * dz;
                        if (a == 0)
                        {
                            if (rhs < 0)
                            {
                                emptyRow = true;
                                break;
                            }
                        }
                        else if (a > 0)
                        {
                            double ux = rhs / (double)a;
                            if (ux < xMaxD) xMaxD = ux;
                        }
                        else
                        {
                            double lx = rhs / (double)a;
                            if (lx > xMinD) xMinD = lx;
                        }

                        if (xMinD > xMaxD + 1e-9)
                        {
                            emptyRow = true;
                            break;
                        }
                    }

                    if (emptyRow)
                        continue;

                    gxStart = Math.Max(clampedMinX, (int)Math.Ceiling(xMinD - 1e-9));
                    gxEnd = Math.Min(clampedMaxX, (int)Math.Floor(xMaxD + 1e-9));
                    if (gxStart > gxEnd)
                        continue;

                    int rem = (gxStart - clampedMinX) % stepX;
                    if (rem != 0)
                        gxStart += stepX - rem;
                }

                for (int gx = gxStart; gx <= gxEnd; gx += stepX)
                {
                    if (areaSign == 0 && !PointInConvexPolyXZ(gx, gz, pVx, pVz))
                        continue;

                    int spanIdx = FindMatchingSpanFast(chf, rowBase + gx, avgY, reg, maxHeightDelta);
                    if (spanIdx < 0)
                        continue;

                    ref readonly var m = ref metrics[spanIdx];
                    float wc = useDist
                        ? chf.dist![spanIdx] * 0.5f * chf.cs
                        : esdfData![tzRow + Math.Clamp((int)((gx - bs) * esdfMulX), 0, esdfRes - 1)] * esdfScale;

                    float r = (m.PackedRoughCurb & 0xFFFFu) * PackedToWorld;
                    float curb = (m.PackedRoughCurb >> 16) * PackedToWorld;

                    sumWorldClear += wc;
                    if (wc < minWorldClear)
                        minWorldClear = wc;
                    sumRough += r;
                    sumRoughSq += r * r;
                    if (curb > maxCurb)
                        maxCurb = curb;
                    sumN += UnpackUnitNormalFast(m.PackedNormalAndVar);
                    count++;
                }
            }

            if (stepX > 1 || stepZ > 1)
            {
                float polyCx = 0f, polyCz = 0f;
                for (int e = 0; e < npoly; ++e)
                {
                    polyCx += polyVx[e];
                    polyCz += polyVz[e];
                }
                float invNpoly = 1f / npoly;
                polyCx *= invNpoly;
                polyCz *= invNpoly;

                for (int e = 0; e < npoly; ++e)
                {
                    int eNext = e + 1 < npoly ? e + 1 : 0;
                    float x0 = polyVx[e], z0 = polyVz[e];
                    float dx = polyVx[eNext] - x0;
                    float dz = polyVz[eNext] - z0;
                    float ndx = polyCx - (x0 + dx * 0.5f);
                    float ndz = polyCz - (z0 + dz * 0.5f);
                    float lenSq = ndx * ndx + ndz * ndz;
                    float nudgeX = 0f, nudgeZ = 0f;
                    if (lenSq > 1e-6f)
                    {
                        float invLen = 1f / MathF.Sqrt(lenSq);
                        nudgeX = ndx * invLen;
                        nudgeZ = ndz * invLen;
                    }
                    float ex = x0 + nudgeX;
                    float ez = z0 + nudgeZ;
                    float stepEdgeX = dx * 0.125f;
                    float stepEdgeZ = dz * 0.125f;

                    for (int sIdx = 0; sIdx <= 8; ++sIdx, ex += stepEdgeX, ez += stepEdgeZ)
                    {
                        int gx = Math.Clamp((int)MathF.Round(ex), clampedMinX, clampedMaxX);
                        int gz = Math.Clamp((int)MathF.Round(ez), clampedMinZ, clampedMaxZ);
                        int spanIdx = FindMatchingSpanFast(chf, gz * w + gx, avgY, reg, maxHeightDelta);
                        if (spanIdx >= 0)
                        {
                            float curb = (metrics[spanIdx].PackedRoughCurb >> 16) * PackedToWorld;
                            if (curb > maxCurb)
                                maxCurb = curb;
                        }
                    }
                }
            }

            if (count == 0)
            {
                int cx = Math.Clamp((minX + maxX) >> 1, 0, w - 1);
                int cz = Math.Clamp((minZ + maxZ) >> 1, 0, h - 1);
                int spanIdx = FindMatchingSpanFast(chf, cz * w + cx, avgY, reg, maxHeightDelta * 2);
                if (spanIdx >= 0)
                {
                    ref readonly var m = ref metrics[spanIdx];
                    sumWorldClear = minWorldClear = useDist
                        ? chf.dist![spanIdx] * 0.5f * chf.cs
                        : SampleEsdf2DWorldClearance(esdf2D!, esdfRes, bs, innerW, innerH, cx, cz);
                    float r = (m.PackedRoughCurb & 0xFFFFu) * PackedToWorld;
                    sumRough = r;
                    sumRoughSq = r * r;
                    maxCurb = (m.PackedRoughCurb >> 16) * PackedToWorld;
                    sumN = UnpackUnitNormalFast(m.PackedNormalAndVar);
                    count = 1;
                }
            }

            if (count > 0)
            {
                float invCount = 1f / count;
                float meanClear = sumWorldClear * invCount;
                float blendedClear = 0.7f * meanClear + 0.3f * minWorldClear;
                float clearance01 = Math.Clamp(blendedClear / 6.0f, 0f, 1f);

                float meanRough = sumRough * invCount;
                float variance = MathF.Max(0f, sumRoughSq * invCount - meanRough * meanRough);
                float stdRough = MathF.Sqrt(variance);
                float sphericalVar = count > 1 ? Math.Clamp(1f - sumN.Length() * invCount, 0f, 1f) : 0f;
                float roughness01 = Math.Clamp((meanRough * 0.7f + stdRough * 0.5f + sphericalVar * 3.5f) / 0.55f, 0f, 1f);

                pmesh.flags[pIdx] = Navmesh.EncodeTerrainMetrics(1, clearance01, roughness01, maxCurb);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float SampleEsdf2DWorldClearance(Gpu.TileEsdf2D esdf2D, int res, int bs, int innerW, int innerH, int gx, int gz)
    {
        int ix = Math.Clamp(gx - bs, 0, innerW - 1);
        int iz = Math.Clamp(gz - bs, 0, innerH - 1);
        int tx = (ix * res) / innerW;
        int tz = (iz * res) / innerH;
        return esdf2D.SampleTexel(tx, tz);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector3 UnpackUnitNormalFast(uint p)
    {
        if (p == 0u)
            return Vector3.UnitY;
        const float Scale = 2.0f / 255.0f;
        return new Vector3((p & 0xFFu) * Scale - 1.0f, ((p >> 8) & 0xFFu) * Scale - 1.0f, ((p >> 16) & 0xFFu) * Scale - 1.0f);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int FindMatchingSpanFast(RcCompactHeightfield chf, int cellIdx, float targetY, int reg, int maxDelta)
    {
        ref RcCompactCell cell = ref chf.cells[cellIdx];
        if (cell.count == 1)
        {
            int idx = cell.index;
            if (chf.areas[idx] == RcConstants.RC_NULL_AREA)
                return -1;
            return MathF.Abs(chf.spans[idx].y - targetY) <= maxDelta ? idx : -1;
        }
        return FindMatchingSpan(chf, cellIdx, targetY, reg, maxDelta);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector3 UnpackUnitNormal(uint p)
    {
        float nx = ((p & 0xFFu) / 255.0f) * 2.0f - 1.0f;
        float ny = (((p >> 8) & 0xFFu) / 255.0f) * 2.0f - 1.0f;
        float nz = (((p >> 16) & 0xFFu) / 255.0f) * 2.0f - 1.0f;
        var n = new Vector3(nx, ny, nz);
        float len = n.Length();
        return len > 1e-4f ? n / len : Vector3.UnitY;
    }

    private static void ComputeSpanSemanticsMetrics(
        RcCompactHeightfield chf,
        Gpu.GpuSurfaceField? surfaceField,
        Gpu.GpuTileData? gpuData,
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
            var mspans = MemoryMarshal.Cast<RcCompactSpan, FastRecast.MutableCompactSpan>(chf.spans.AsSpan());
            float bminY = chf.bmin.Y;
            float ch = chf.ch;
            float cs = chf.cs;

            if (gpuData != null)
            {
                for (int z = 0; z < h; ++z)
                {
                    int rowBase = z * w;
                    for (int x = 0; x < w; ++x)
                    {
                        ref RcCompactCell cell = ref chf.cells[rowBase + x];
                        for (int i = cell.index, ni = cell.index + cell.count; i < ni; ++i)
                        {
                            if (gpuData.TryFindSpanSemantics(x, z, mspans[i].y, out var sem))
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
                                spanPreciseY[i] = bminY + mspans[i].y * ch;
                                spanIntraVar[i] = 0f;
                            }
                        }
                    }
                }
            }
            else
            {
                for (int z = 0; z < h; ++z)
                {
                    int rowBase = z * w;
                    for (int x = 0; x < w; ++x)
                    {
                        ref RcCompactCell cell = ref chf.cells[rowBase + x];
                        for (int i = cell.index, ni = cell.index + cell.count; i < ni; ++i)
                        {
                            if (surfaceField!.TryFindSpanSemantics(x, z, mspans[i].y, out var sem))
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
                                spanPreciseY[i] = bminY + mspans[i].y * ch;
                                spanIntraVar[i] = 0f;
                            }
                        }
                    }
                }
            }

            float curbSlopeLimit = cs * 1.15f;
            var curbFrontier = new List<(int cellIdx, int spanIdx, float curb)>(64);
            var nextFrontier = new List<(int cellIdx, int spanIdx, float curb)>(128);

            for (int z = 0; z < h; ++z)
            {
                int rowBase = z * w;
                bool hasMinX = true, hasMaxX = true, hasMinZ = z > 0, hasMaxZ = z + 1 < h;
                for (int x = 0; x < w; ++x)
                {
                    int cellIdx = rowBase + x;
                    ref RcCompactCell cell = ref chf.cells[cellIdx];
                    hasMinX = x > 0;
                    hasMaxX = x + 1 < w;

                    for (int i = cell.index, ni = cell.index + cell.count; i < ni; ++i)
                    {
                        if (chf.areas[i] == RcConstants.RC_NULL_AREA)
                        {
                            spanRoughness[i] = 0f;
                            continue;
                        }

                        ref readonly var s = ref mspans[i];
                        Vector3 n0 = spanNormals[i];
                        float y0 = spanPreciseY[i];
                        bool hasSem0 = hasSpanSem[i];
                        float sumNormalDiff = 0f;
                        int connCount = 0;
                        float maxCurb = 0f;

                        // dir 0 (-1, 0)
                        if (hasMinX)
                            EvalNeighborSemantics(chf, cellIdx - 1, -1, 0, cs, curbSlopeLimit, FastRecast.GetCon(in s, 0), i, hasSem0, n0, y0, hasSpanSem, spanNormals, spanPreciseY, ref sumNormalDiff, ref connCount, ref maxCurb);
                        // dir 1 (0, +1)
                        if (hasMaxZ)
                            EvalNeighborSemantics(chf, cellIdx + w, 0, 1, cs, curbSlopeLimit, FastRecast.GetCon(in s, 1), i, hasSem0, n0, y0, hasSpanSem, spanNormals, spanPreciseY, ref sumNormalDiff, ref connCount, ref maxCurb);
                        // dir 2 (+1, 0)
                        if (hasMaxX)
                            EvalNeighborSemantics(chf, cellIdx + 1, 1, 0, cs, curbSlopeLimit, FastRecast.GetCon(in s, 2), i, hasSem0, n0, y0, hasSpanSem, spanNormals, spanPreciseY, ref sumNormalDiff, ref connCount, ref maxCurb);
                        // dir 3 (0, -1)
                        if (hasMinZ)
                            EvalNeighborSemantics(chf, cellIdx - w, 0, -1, cs, curbSlopeLimit, FastRecast.GetCon(in s, 3), i, hasSem0, n0, y0, hasSpanSem, spanNormals, spanPreciseY, ref sumNormalDiff, ref connCount, ref maxCurb);

                        float avgNormalDiff = connCount > 0 ? sumNormalDiff / connCount : 0f;
                        spanRoughness[i] = 0.75f * avgNormalDiff + 0.65f * spanIntraVar[i];
                        spanCurbHeight[i] = maxCurb;
                        if (maxCurb > 0f)
                            curbFrontier.Add((cellIdx, i, maxCurb));
                    }
                }
            }

            // Propagate detected curb height 2 cells onto adjacent walkable spans over active frontier only
            for (int pass = 0; pass < 2 && curbFrontier.Count > 0; ++pass)
            {
                nextFrontier.Clear();
                for (int k = 0; k < curbFrontier.Count; ++k)
                {
                    var (cellIdx, i, c) = curbFrontier[k];
                    if (c < spanCurbHeight[i])
                        c = spanCurbHeight[i];
                    ref readonly var s = ref mspans[i];

                    int c0 = FastRecast.GetCon(in s, 0);
                    if (c0 != RcConstants.RC_NOT_CONNECTED)
                    {
                        int nCell = cellIdx - 1;
                        int ai = chf.cells[nCell].index + c0;
                        if (c > spanCurbHeight[ai]) { spanCurbHeight[ai] = c; if (pass == 0) nextFrontier.Add((nCell, ai, c)); }
                    }
                    int c1 = FastRecast.GetCon(in s, 1);
                    if (c1 != RcConstants.RC_NOT_CONNECTED)
                    {
                        int nCell = cellIdx + w;
                        int ai = chf.cells[nCell].index + c1;
                        if (c > spanCurbHeight[ai]) { spanCurbHeight[ai] = c; if (pass == 0) nextFrontier.Add((nCell, ai, c)); }
                    }
                    int c2 = FastRecast.GetCon(in s, 2);
                    if (c2 != RcConstants.RC_NOT_CONNECTED)
                    {
                        int nCell = cellIdx + 1;
                        int ai = chf.cells[nCell].index + c2;
                        if (c > spanCurbHeight[ai]) { spanCurbHeight[ai] = c; if (pass == 0) nextFrontier.Add((nCell, ai, c)); }
                    }
                    int c3 = FastRecast.GetCon(in s, 3);
                    if (c3 != RcConstants.RC_NOT_CONNECTED)
                    {
                        int nCell = cellIdx - w;
                        int ai = chf.cells[nCell].index + c3;
                        if (c > spanCurbHeight[ai]) { spanCurbHeight[ai] = c; if (pass == 0) nextFrontier.Add((nCell, ai, c)); }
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

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void EvalNeighborSemantics(
        RcCompactHeightfield chf,
        int adjCellIdx,
        int dx,
        int dz,
        float cs,
        float curbSlopeLimit,
        int con,
        int i,
        bool hasSem0,
        Vector3 n0,
        float y0,
        bool[] hasSpanSem,
        Vector3[] spanNormals,
        float[] spanPreciseY,
        ref float sumNormalDiff,
        ref int connCount,
        ref float maxCurb)
    {
        if (con != RcConstants.RC_NOT_CONNECTED)
        {
            int ai = chf.cells[adjCellIdx].index + con;
            if (hasSem0 && hasSpanSem[ai])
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
                    ? -(n0.X * dx * cs + n0.Z * dz * cs) / n0.Y
                    : 0f;
                float residual = MathF.Abs(rawDy - expectedDy);
                if (stepY > curbSlopeLimit || residual >= 0.22f)
                    maxCurb = MathF.Max(maxCurb, stepY);
            }
        }
        else
        {
            ref RcCompactCell adjCell = ref chf.cells[adjCellIdx];
            if (adjCell.count == 0)
                return;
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

    private static void ComputeSpanRoughness(RcCompactHeightfield chf, float[] spanRoughness)
    {
        int w = chf.width;
        int h = chf.height;
        float invCs = chf.cs > 1e-5f ? 1f / chf.cs : 1f;
        var mspans = MemoryMarshal.Cast<RcCompactSpan, FastRecast.MutableCompactSpan>(chf.spans.AsSpan());

        for (int z = 0; z < h; ++z)
        {
            int rowBase = z * w;
            for (int x = 0; x < w; ++x)
            {
                int cellIdx = rowBase + x;
                ref RcCompactCell cell = ref chf.cells[cellIdx];
                for (int i = cell.index, ni = cell.index + cell.count; i < ni; ++i)
                {
                    if (chf.areas[i] == RcConstants.RC_NULL_AREA)
                    {
                        spanRoughness[i] = 0f;
                        continue;
                    }

                    ref readonly var s = ref mspans[i];
                    int sy = s.y;
                    float maxSlope = 0f;

                    bool h0 = false, h1 = false, h2 = false, h3 = false;
                    float dy0 = 0f, dy1 = 0f, dy2 = 0f, dy3 = 0f;

                    int c0 = FastRecast.GetCon(in s, 0);
                    if (c0 != RcConstants.RC_NOT_CONNECTED)
                    {
                        dy0 = (mspans[chf.cells[cellIdx - 1].index + c0].y - sy) * chf.ch;
                        h0 = true;
                        maxSlope = MathF.Max(maxSlope, MathF.Abs(dy0) * invCs);
                    }
                    int c1 = FastRecast.GetCon(in s, 1);
                    if (c1 != RcConstants.RC_NOT_CONNECTED)
                    {
                        dy1 = (mspans[chf.cells[cellIdx + w].index + c1].y - sy) * chf.ch;
                        h1 = true;
                        maxSlope = MathF.Max(maxSlope, MathF.Abs(dy1) * invCs);
                    }
                    int c2 = FastRecast.GetCon(in s, 2);
                    if (c2 != RcConstants.RC_NOT_CONNECTED)
                    {
                        dy2 = (mspans[chf.cells[cellIdx + 1].index + c2].y - sy) * chf.ch;
                        h2 = true;
                        maxSlope = MathF.Max(maxSlope, MathF.Abs(dy2) * invCs);
                    }
                    int c3 = FastRecast.GetCon(in s, 3);
                    if (c3 != RcConstants.RC_NOT_CONNECTED)
                    {
                        dy3 = (mspans[chf.cells[cellIdx - w].index + c3].y - sy) * chf.ch;
                        h3 = true;
                        maxSlope = MathF.Max(maxSlope, MathF.Abs(dy3) * invCs);
                    }

                    float bump = 0f;
                    if (h0 && h2)
                        bump += MathF.Abs(dy0 + dy2) * invCs;
                    if (h1 && h3)
                        bump += MathF.Abs(dy1 + dy3) * invCs;

                    spanRoughness[i] = 0.5f * maxSlope + 0.5f * bump;
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int FindMatchingSpan(RcCompactHeightfield chf, int cellIdx, float targetY, int reg, int maxDelta)
    {
        ref RcCompactCell cell = ref chf.cells[cellIdx];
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

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool PointInConvexPolyXZ(int px, int pz, ReadOnlySpan<int> vx, ReadOnlySpan<int> vz)
    {
        int n = vx.Length;
        bool hasPos = false;
        bool hasNeg = false;
        for (int i = 0, j = n - 1; i < n; j = i++)
        {
            int cross = (vx[i] - vx[j]) * (pz - vz[j]) - (vz[i] - vz[j]) * (px - vx[j]);
            if (cross > 0)
            {
                if (hasNeg) return false;
                hasPos = true;
            }
            else if (cross < 0)
            {
                if (hasPos) return false;
                hasNeg = true;
            }
        }
        return true;
    }
}
