using DotRecast.Recast;
using System;
using System.Buffers;

namespace Navmesh.Organic;

public static class TerrainMetricsBaker
{
    public static void BakePolygonFlags(RcCompactHeightfield chf, RcPolyMesh pmesh)
    {
        for (int i = 0; i < pmesh.npolys; ++i)
            pmesh.flags[i] = 1;

        if (chf.dist == null || chf.spanCount <= 0 || pmesh.npolys <= 0 || chf.width <= 0 || chf.height <= 0)
            return;

        float[] spanRoughness = ArrayPool<float>.Shared.Rent(chf.spanCount);
        try
        {
            ComputeSpanRoughness(chf, spanRoughness);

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
                int step = Math.Max(1, Math.Max(spanW, spanH) / 16);

                float sumDist = 0f;
                float minDist = float.MaxValue;
                float sumRough = 0f;
                float sumRoughSq = 0f;
                int count = 0;

                for (int gz = clampedMinZ; gz <= clampedMaxZ; gz += step)
                {
                    for (int gx = clampedMinX; gx <= clampedMaxX; gx += step)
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
                        count++;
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
                    float roughness01 = Math.Clamp((meanRough + stdRough) / 0.85f, 0f, 1f);

                    pmesh.flags[pIdx] = Navmesh.EncodeTerrainMetrics(1, clearance01, roughness01);
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(spanRoughness);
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
