using DotRecast.Core;
using DotRecast.Recast;
using System;
using System.Buffers;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using static DotRecast.Recast.RcCommons;
using static DotRecast.Recast.RcConstants;

namespace Navmesh;

/// <summary>
/// Allocation-free, ArrayPool-backed drop-in replacements for DotRecast's hottest tile build passes
/// (compact heightfield construction, erosion, chamfer distance field, watershed/monotone/layer regions)
/// without modifying the DotRecast submodule.
/// </summary>
internal static class FastRecast
{
    [StructLayout(LayoutKind.Sequential)]
    private struct MutableCompactSpan
    {
        public int y;
        public int reg;
        public int con;
        public int h;
    }

    private struct SweepSpan
    {
        public int rid;
        public int id;
        public int ns;
        public int nei;
    }

    private const int RC_NULL_NEI = 0xffff;
    private static readonly bool _directSpanLayoutOk = ProbeCompactSpanLayout();

    private static bool ProbeCompactSpanLayout()
    {
        if (Unsafe.SizeOf<RcCompactSpan>() != Unsafe.SizeOf<MutableCompactSpan>())
            return false;

        var b = RcCompactSpanBuilder.NewBuilder();
        b.y = 0x11223344;
        b.reg = 0x22334455;
        b.con = 0x33445566;
        b.h = 0x44556677;
        var arr = new[] { b.Build() };
        var m = MemoryMarshal.Cast<RcCompactSpan, MutableCompactSpan>(arr.AsSpan());
        return m[0].y == 0x11223344 && m[0].reg == 0x22334455 && m[0].con == 0x33445566 && m[0].h == 0x44556677;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int GetCon(in MutableCompactSpan s, int dir) => (s.con >> (dir * 6)) & 0x3f;

    public static RcCompactHeightfield BuildCompactHeightfieldFromGpu(Gpu.GpuTileData data, int walkableHeight, int walkableClimb)
    {
        if (!_directSpanLayoutOk)
        {
            var tmpShf = new RcHeightfield(data.Width, data.Height, data.BMin.SystemToRecast(), data.BMax.SystemToRecast(), data.CellSize, data.CellHeight, data.BorderSize);
            Gpu.GpuVoxelizer.PopulateHeightfield(tmpShf, data);
            return RcCompacts.BuildCompactHeightfield(new RcContext(), walkableHeight, walkableClimb, tmpShf);
        }

        int xSize = data.Width;
        int zSize = data.Height;
        int numColumns = xSize * zSize;

        int spanCount = 0;
        for (int col = 0; col < numColumns; ++col)
        {
            uint packed = data.CellRanges[col];
            int count = (int)(packed & 0xFFu);
            if (count == 0)
                continue;
            int offset = (int)(packed >> 8);
            for (int k = 0; k < count; ++k)
            {
                if (data.MergedSpans[offset + k].Area != RC_NULL_AREA)
                    spanCount++;
            }
        }

        var chf = CreateCompactHeader(xSize, zSize, data.BorderSize, spanCount, walkableHeight, walkableClimb,
            data.BMin.SystemToRecast(), data.BMax.SystemToRecast(), data.CellSize, data.CellHeight);

        var mspans = MemoryMarshal.Cast<RcCompactSpan, MutableCompactSpan>(chf.spans.AsSpan());
        int currentCellIndex = 0;
        for (int col = 0; col < numColumns; ++col)
        {
            uint packed = data.CellRanges[col];
            int count = (int)(packed & 0xFFu);
            int tmpIdx = currentCellIndex;
            int tmpCount = 0;

            if (count > 0)
            {
                int offset = (int)(packed >> 8);
                for (int k = 0; k < count; ++k)
                {
                    ref readonly var span = ref data.MergedSpans[offset + k];
                    if (span.Area != RC_NULL_AREA)
                    {
                        int bot = span.Smax;
                        int top = (k + 1 < count) ? data.MergedSpans[offset + k + 1].Smin : RC_SPAN_MAX_HEIGHT;
                        ref var dst = ref mspans[currentCellIndex];
                        dst.y = Math.Clamp(bot, 0, RC_SPAN_MAX_HEIGHT);
                        dst.h = Math.Clamp(top - bot, 0, RC_SPAN_MAX_HEIGHT);
                        chf.areas[currentCellIndex] = (int)span.Area;
                        currentCellIndex++;
                        tmpCount++;
                    }
                }
            }

            chf.cells[col] = new RcCompactCell(tmpIdx, tmpCount);
        }

        LinkCompactNeighborConnections(chf, mspans, walkableHeight, walkableClimb);
        return chf;
    }

    public static RcCompactHeightfield BuildCompactHeightfieldFromHeightfield(RcContext telemetry, int walkableHeight, int walkableClimb, RcHeightfield shf)
    {
        if (!_directSpanLayoutOk)
            return RcCompacts.BuildCompactHeightfield(telemetry, walkableHeight, walkableClimb, shf);

        int xSize = shf.width;
        int zSize = shf.height;
        int numColumns = xSize * zSize;

        int spanCount = 0;
        for (int col = 0; col < numColumns; ++col)
        {
            for (uint sp = shf.spans[col]; sp != 0; sp = shf.Span(sp).next)
            {
                if (shf.Span(sp).area != RC_NULL_AREA)
                    spanCount++;
            }
        }

        var chf = CreateCompactHeader(xSize, zSize, shf.borderSize, spanCount, walkableHeight, walkableClimb,
            shf.bmin, shf.bmax, shf.cs, shf.ch);

        var mspans = MemoryMarshal.Cast<RcCompactSpan, MutableCompactSpan>(chf.spans.AsSpan());
        int currentCellIndex = 0;
        for (int col = 0; col < numColumns; ++col)
        {
            uint spanIndex = shf.spans[col];
            int tmpIdx = currentCellIndex;
            int tmpCount = 0;

            while (spanIndex != 0)
            {
                ref var span = ref shf.Span(spanIndex);
                if (span.area != RC_NULL_AREA)
                {
                    int bot = span.smax;
                    int top = span.next != 0 ? shf.Span(span.next).smin : RC_SPAN_MAX_HEIGHT;
                    ref var dst = ref mspans[currentCellIndex];
                    dst.y = Math.Clamp(bot, 0, RC_SPAN_MAX_HEIGHT);
                    dst.h = Math.Clamp(top - bot, 0, RC_SPAN_MAX_HEIGHT);
                    chf.areas[currentCellIndex] = span.area;
                    currentCellIndex++;
                    tmpCount++;
                }
                spanIndex = span.next;
            }

            chf.cells[col] = new RcCompactCell(tmpIdx, tmpCount);
        }

        LinkCompactNeighborConnections(chf, mspans, walkableHeight, walkableClimb);
        return chf;
    }

    private static RcCompactHeightfield CreateCompactHeader(
        int xSize,
        int zSize,
        int borderSize,
        int spanCount,
        int walkableHeight,
        int walkableClimb,
        DotRecast.Core.Numerics.RcVec3f bmin,
        DotRecast.Core.Numerics.RcVec3f bmax,
        float cs,
        float ch)
    {
        var chf = new RcCompactHeightfield
        {
            width = xSize,
            height = zSize,
            borderSize = borderSize,
            spanCount = spanCount,
            walkableHeight = walkableHeight,
            walkableClimb = walkableClimb,
            maxRegions = 0,
            bmin = bmin,
            bmax = bmax,
            cs = cs,
            ch = ch,
            cells = new RcCompactCell[xSize * zSize],
            spans = new RcCompactSpan[spanCount],
            areas = new int[spanCount],
        };
        chf.bmax.Y += walkableHeight * ch;
        return chf;
    }

    private static void LinkCompactNeighborConnections(RcCompactHeightfield chf, Span<MutableCompactSpan> mspans, int walkableHeight, int walkableClimb)
    {
        const int MAX_LAYERS = RC_NOT_CONNECTED - 1;
        const int ALL_NOT_CONNECTED = 0x00FFFFFF; // 4 * 6-bit lanes of 0x3f

        int xSize = chf.width;
        int zSize = chf.height;
        int maxLayerIndex = 0;

        for (int z = 0; z < zSize; ++z)
        {
            int rowBase = z * xSize;
            for (int x = 0; x < xSize; ++x)
            {
                ref RcCompactCell cell = ref chf.cells[x + rowBase];
                for (int i = cell.index, ni = cell.index + cell.count; i < ni; ++i)
                {
                    ref var s = ref mspans[i];
                    int sY = s.y;
                    int sTop = sY + s.h;
                    int con = ALL_NOT_CONNECTED;

                    for (int dir = 0; dir < 4; ++dir)
                    {
                        int neighborX = x + GetDirOffsetX(dir);
                        int neighborZ = z + GetDirOffsetY(dir);
                        if ((uint)neighborX >= (uint)xSize || (uint)neighborZ >= (uint)zSize)
                            continue;

                        ref RcCompactCell neighborCell = ref chf.cells[neighborX + neighborZ * xSize];
                        for (int k = neighborCell.index, nk = neighborCell.index + neighborCell.count; k < nk; ++k)
                        {
                            ref var neighborSpan = ref mspans[k];
                            int ny = neighborSpan.y;
                            int bot = sY > ny ? sY : ny;
                            int ntop = ny + neighborSpan.h;
                            int top = sTop < ntop ? sTop : ntop;

                            if ((top - bot) >= walkableHeight && Math.Abs(ny - sY) <= walkableClimb)
                            {
                                int layerIndex = k - neighborCell.index;
                                if ((uint)layerIndex > MAX_LAYERS)
                                {
                                    maxLayerIndex = Math.Max(maxLayerIndex, layerIndex);
                                    continue;
                                }

                                int shift = dir * 6;
                                con = (con & ~(0x3f << shift)) | (layerIndex << shift);
                                break;
                            }
                        }
                    }

                    s.con = con;
                }
            }
        }

        if (maxLayerIndex > MAX_LAYERS)
            throw new Exception($"rcBuildCompactHeightfield: Heightfield has too many layers {maxLayerIndex} (max: {MAX_LAYERS})");
    }

    public static void ErodeWalkableArea(RcContext telemetry, int erosionRadius, RcCompactHeightfield chf)
    {
        if (!_directSpanLayoutOk)
        {
            RcAreas.ErodeWalkableArea(telemetry, erosionRadius, chf);
            return;
        }

        int spanCount = chf.spanCount;
        if (spanCount == 0 || erosionRadius <= 0)
            return;

        int xSize = chf.width;
        int zSize = chf.height;
        var mspans = MemoryMarshal.Cast<RcCompactSpan, MutableCompactSpan>(chf.spans.AsSpan());
        var distPool = BuildArrayPools.Get<byte>();
        byte[] dist = distPool.Rent(spanCount);
        try
        {
            Array.Fill(dist, (byte)255, 0, spanCount);

            for (int z = 0; z < zSize; ++z)
            {
                int rowBase = z * xSize;
                for (int x = 0; x < xSize; ++x)
                {
                    ref RcCompactCell cell = ref chf.cells[x + rowBase];
                    for (int spanIndex = cell.index, maxSpanIndex = cell.index + cell.count; spanIndex < maxSpanIndex; ++spanIndex)
                    {
                        if (chf.areas[spanIndex] == RC_NULL_AREA)
                        {
                            dist[spanIndex] = 0;
                            continue;
                        }

                        ref var span = ref mspans[spanIndex];
                        int neighborCount = 0;
                        for (int direction = 0; direction < 4; ++direction)
                        {
                            int neighborCon = GetCon(in span, direction);
                            if (neighborCon == RC_NOT_CONNECTED)
                                break;

                            int neighborX = x + GetDirOffsetX(direction);
                            int neighborZ = z + GetDirOffsetY(direction);
                            int neighborSpanIndex = chf.cells[neighborX + neighborZ * xSize].index + neighborCon;
                            if (chf.areas[neighborSpanIndex] == RC_NULL_AREA)
                                break;

                            neighborCount++;
                        }

                        if (neighborCount != 4)
                            dist[spanIndex] = 0;
                    }
                }
            }

            // Pass 1
            for (int z = 0; z < zSize; ++z)
            {
                int rowBase = z * xSize;
                for (int x = 0; x < xSize; ++x)
                {
                    ref RcCompactCell cell = ref chf.cells[x + rowBase];
                    for (int spanIndex = cell.index, maxSpanIndex = cell.index + cell.count; spanIndex < maxSpanIndex; ++spanIndex)
                    {
                        ref var span = ref mspans[spanIndex];
                        int dCur = dist[spanIndex];

                        int c0 = GetCon(in span, 0);
                        if (c0 != RC_NOT_CONNECTED)
                        {
                            int aX = x + GetDirOffsetX(0);
                            int aZ = z + GetDirOffsetY(0);
                            int aIndex = chf.cells[aX + aZ * xSize].index + c0;
                            int nd = dist[aIndex] + 2;
                            if (nd < dCur)
                                dCur = nd;

                            int ac3 = GetCon(in mspans[aIndex], 3);
                            if (ac3 != RC_NOT_CONNECTED)
                            {
                                int bX = aX + GetDirOffsetX(3);
                                int bZ = aZ + GetDirOffsetY(3);
                                int bIndex = chf.cells[bX + bZ * xSize].index + ac3;
                                nd = dist[bIndex] + 3;
                                if (nd < dCur)
                                    dCur = nd;
                            }
                        }

                        int c3 = GetCon(in span, 3);
                        if (c3 != RC_NOT_CONNECTED)
                        {
                            int aX = x + GetDirOffsetX(3);
                            int aZ = z + GetDirOffsetY(3);
                            int aIndex = chf.cells[aX + aZ * xSize].index + c3;
                            int nd = dist[aIndex] + 2;
                            if (nd < dCur)
                                dCur = nd;

                            int ac2 = GetCon(in mspans[aIndex], 2);
                            if (ac2 != RC_NOT_CONNECTED)
                            {
                                int bX = aX + GetDirOffsetX(2);
                                int bZ = aZ + GetDirOffsetY(2);
                                int bIndex = chf.cells[bX + bZ * xSize].index + ac2;
                                nd = dist[bIndex] + 3;
                                if (nd < dCur)
                                    dCur = nd;
                            }
                        }

                        dist[spanIndex] = (byte)Math.Min(dCur, 255);
                    }
                }
            }

            // Pass 2
            for (int z = zSize - 1; z >= 0; --z)
            {
                int rowBase = z * xSize;
                for (int x = xSize - 1; x >= 0; --x)
                {
                    ref RcCompactCell cell = ref chf.cells[x + rowBase];
                    for (int spanIndex = cell.index, maxSpanIndex = cell.index + cell.count; spanIndex < maxSpanIndex; ++spanIndex)
                    {
                        ref var span = ref mspans[spanIndex];
                        int dCur = dist[spanIndex];

                        int c2 = GetCon(in span, 2);
                        if (c2 != RC_NOT_CONNECTED)
                        {
                            int aX = x + GetDirOffsetX(2);
                            int aZ = z + GetDirOffsetY(2);
                            int aIndex = chf.cells[aX + aZ * xSize].index + c2;
                            int nd = dist[aIndex] + 2;
                            if (nd < dCur)
                                dCur = nd;

                            int ac1 = GetCon(in mspans[aIndex], 1);
                            if (ac1 != RC_NOT_CONNECTED)
                            {
                                int bX = aX + GetDirOffsetX(1);
                                int bZ = aZ + GetDirOffsetY(1);
                                int bIndex = chf.cells[bX + bZ * xSize].index + ac1;
                                nd = dist[bIndex] + 3;
                                if (nd < dCur)
                                    dCur = nd;
                            }
                        }

                        int c1 = GetCon(in span, 1);
                        if (c1 != RC_NOT_CONNECTED)
                        {
                            int aX = x + GetDirOffsetX(1);
                            int aZ = z + GetDirOffsetY(1);
                            int aIndex = chf.cells[aX + aZ * xSize].index + c1;
                            int nd = dist[aIndex] + 2;
                            if (nd < dCur)
                                dCur = nd;

                            int ac0 = GetCon(in mspans[aIndex], 0);
                            if (ac0 != RC_NOT_CONNECTED)
                            {
                                int bX = aX + GetDirOffsetX(0);
                                int bZ = aZ + GetDirOffsetY(0);
                                int bIndex = chf.cells[bX + bZ * xSize].index + ac0;
                                nd = dist[bIndex] + 3;
                                if (nd < dCur)
                                    dCur = nd;
                            }
                        }

                        dist[spanIndex] = (byte)Math.Min(dCur, 255);
                    }
                }
            }

            int minBoundaryDistance = erosionRadius * 2;
            for (int spanIndex = 0; spanIndex < spanCount; ++spanIndex)
            {
                if (dist[spanIndex] < minBoundaryDistance)
                    chf.areas[spanIndex] = RC_NULL_AREA;
            }
        }
        finally
        {
            distPool.Return(dist);
        }
    }

    public static void BuildDistanceField(RcContext telemetry, RcCompactHeightfield chf)
    {
        if (!_directSpanLayoutOk)
        {
            RcRegions.BuildDistanceField(telemetry, chf);
            return;
        }

        int spanCount = chf.spanCount;
        int w = chf.width;
        int h = chf.height;
        var srcPool = BuildArrayPools.Get<int>();
        int[] src = srcPool.Rent(spanCount);
        int[] dst = new int[spanCount];

        try
        {
            var mspans = MemoryMarshal.Cast<RcCompactSpan, MutableCompactSpan>(chf.spans.AsSpan());
            Array.Fill(src, 0xffff, 0, spanCount);

            for (int y = 0; y < h; ++y)
            {
                for (int x = 0; x < w; ++x)
                {
                    ref RcCompactCell c = ref chf.cells[x + y * w];
                    for (int i = c.index, ni = c.index + c.count; i < ni; ++i)
                    {
                        ref var s = ref mspans[i];
                        int area = chf.areas[i];

                        int nc = 0;
                        for (int dir = 0; dir < 4; ++dir)
                        {
                            int con = GetCon(in s, dir);
                            if (con != RC_NOT_CONNECTED)
                            {
                                int ax = x + GetDirOffsetX(dir);
                                int ay = y + GetDirOffsetY(dir);
                                int ai = chf.cells[ax + ay * w].index + con;
                                if (area == chf.areas[ai])
                                    nc++;
                            }
                        }

                        if (nc != 4)
                            src[i] = 0;
                    }
                }
            }

            // Pass 1
            for (int y = 0; y < h; ++y)
            {
                for (int x = 0; x < w; ++x)
                {
                    ref RcCompactCell c = ref chf.cells[x + y * w];
                    for (int i = c.index, ni = c.index + c.count; i < ni; ++i)
                    {
                        ref var s = ref mspans[i];
                        int cur = src[i];

                        int c0 = GetCon(in s, 0);
                        if (c0 != RC_NOT_CONNECTED)
                        {
                            int ax = x + GetDirOffsetX(0);
                            int ay = y + GetDirOffsetY(0);
                            int ai = chf.cells[ax + ay * w].index + c0;
                            if (src[ai] + 2 < cur)
                                cur = src[ai] + 2;

                            int ac3 = GetCon(in mspans[ai], 3);
                            if (ac3 != RC_NOT_CONNECTED)
                            {
                                int aax = ax + GetDirOffsetX(3);
                                int aay = ay + GetDirOffsetY(3);
                                int aai = chf.cells[aax + aay * w].index + ac3;
                                if (src[aai] + 3 < cur)
                                    cur = src[aai] + 3;
                            }
                        }

                        int c3 = GetCon(in s, 3);
                        if (c3 != RC_NOT_CONNECTED)
                        {
                            int ax = x + GetDirOffsetX(3);
                            int ay = y + GetDirOffsetY(3);
                            int ai = chf.cells[ax + ay * w].index + c3;
                            if (src[ai] + 2 < cur)
                                cur = src[ai] + 2;

                            int ac2 = GetCon(in mspans[ai], 2);
                            if (ac2 != RC_NOT_CONNECTED)
                            {
                                int aax = ax + GetDirOffsetX(2);
                                int aay = ay + GetDirOffsetY(2);
                                int aai = chf.cells[aax + aay * w].index + ac2;
                                if (src[aai] + 3 < cur)
                                    cur = src[aai] + 3;
                            }
                        }

                        src[i] = cur;
                    }
                }
            }

            // Pass 2
            for (int y = h - 1; y >= 0; --y)
            {
                for (int x = w - 1; x >= 0; --x)
                {
                    ref RcCompactCell c = ref chf.cells[x + y * w];
                    for (int i = c.index, ni = c.index + c.count; i < ni; ++i)
                    {
                        ref var s = ref mspans[i];
                        int cur = src[i];

                        int c2 = GetCon(in s, 2);
                        if (c2 != RC_NOT_CONNECTED)
                        {
                            int ax = x + GetDirOffsetX(2);
                            int ay = y + GetDirOffsetY(2);
                            int ai = chf.cells[ax + ay * w].index + c2;
                            if (src[ai] + 2 < cur)
                                cur = src[ai] + 2;

                            int ac1 = GetCon(in mspans[ai], 1);
                            if (ac1 != RC_NOT_CONNECTED)
                            {
                                int aax = ax + GetDirOffsetX(1);
                                int aay = ay + GetDirOffsetY(1);
                                int aai = chf.cells[aax + aay * w].index + ac1;
                                if (src[aai] + 3 < cur)
                                    cur = src[aai] + 3;
                            }
                        }

                        int c1 = GetCon(in s, 1);
                        if (c1 != RC_NOT_CONNECTED)
                        {
                            int ax = x + GetDirOffsetX(1);
                            int ay = y + GetDirOffsetY(1);
                            int ai = chf.cells[ax + ay * w].index + c1;
                            if (src[ai] + 2 < cur)
                                cur = src[ai] + 2;

                            int ac0 = GetCon(in mspans[ai], 0);
                            if (ac0 != RC_NOT_CONNECTED)
                            {
                                int aax = ax + GetDirOffsetX(0);
                                int aay = ay + GetDirOffsetY(0);
                                int aai = chf.cells[aax + aay * w].index + ac0;
                                if (src[aai] + 3 < cur)
                                    cur = src[aai] + 3;
                            }
                        }

                        src[i] = cur;
                    }
                }
            }

            int maxDist = 0;
            for (int i = 0; i < spanCount; ++i)
            {
                if (src[i] > maxDist)
                    maxDist = src[i];
            }
            chf.maxDistance = maxDist;

            // BoxBlur(chf, thr: 1, src) -> dst
            const int thr = 2;
            for (int y = 0; y < h; ++y)
            {
                for (int x = 0; x < w; ++x)
                {
                    ref RcCompactCell c = ref chf.cells[x + y * w];
                    for (int i = c.index, ni = c.index + c.count; i < ni; ++i)
                    {
                        ref var s = ref mspans[i];
                        int cd = src[i];
                        if (cd <= thr)
                        {
                            dst[i] = cd;
                            continue;
                        }

                        int d = cd;
                        for (int dir = 0; dir < 4; ++dir)
                        {
                            int con = GetCon(in s, dir);
                            if (con != RC_NOT_CONNECTED)
                            {
                                int ax = x + GetDirOffsetX(dir);
                                int ay = y + GetDirOffsetY(dir);
                                int ai = chf.cells[ax + ay * w].index + con;
                                d += src[ai];

                                int dir2 = (dir + 1) & 0x3;
                                int con2 = GetCon(in mspans[ai], dir2);
                                if (con2 != RC_NOT_CONNECTED)
                                {
                                    int ax2 = ax + GetDirOffsetX(dir2);
                                    int ay2 = ay + GetDirOffsetY(dir2);
                                    int ai2 = chf.cells[ax2 + ay2 * w].index + con2;
                                    d += src[ai2];
                                }
                                else
                                {
                                    d += cd;
                                }
                            }
                            else
                            {
                                d += cd * 2;
                            }
                        }

                        dst[i] = (d + 5) / 9;
                    }
                }
            }

            chf.dist = dst;
        }
        finally
        {
            srcPool.Return(src);
        }
    }

    public static void BuildRegions(RcContext telemetry, RcCompactHeightfield chf, int minRegionArea, int mergeRegionArea)
    {
        if (!_directSpanLayoutOk)
        {
            RcRegions.BuildRegions(telemetry, chf, minRegionArea, mergeRegionArea);
            return;
        }

        int w = chf.width;
        int h = chf.height;
        int borderSize = chf.borderSize;
        int spanCount = chf.spanCount;

        var intPool = BuildArrayPools.Get<int>();
        var entryPool = BuildArrayPools.Get<RcLevelStackEntry>();
        int[] srcReg = intPool.Rent(spanCount);
        int[] srcDist = intPool.Rent(spanCount);

        const int NB_STACKS = 8;
        int maxBucket = Math.Max(0, chf.maxDistance >> 1);
        int[] bucketCounts = intPool.Rent(maxBucket + 1);
        int[] bucketOffsets = intPool.Rent(maxBucket + 2);
        RcLevelStackEntry[] sortedEntries = entryPool.Rent(Math.Max(1, spanCount));
        var dirtyEntries = new List<RcDirtyEntry>(256);

        try
        {
            Array.Clear(srcReg, 0, spanCount);
            Array.Clear(srcDist, 0, spanCount);
            Array.Clear(bucketCounts, 0, maxBucket + 1);

            var lvlStacks = new List<RcLevelStackEntry>[NB_STACKS];
            for (int i = 0; i < NB_STACKS; ++i)
                lvlStacks[i] = new List<RcLevelStackEntry>(256);
            var stack = new List<RcLevelStackEntry>(256);

            int regionId = 1;
            int level = (chf.maxDistance + 1) & ~1;
            const int expandIters = 8;

            if (borderSize > 0)
            {
                int bw = Math.Min(w, borderSize);
                int bh = Math.Min(h, borderSize);
                PaintRectRegion(0, bw, 0, h, regionId | RC_BORDER_REG, chf, srcReg);
                regionId++;
                PaintRectRegion(w - bw, w, 0, h, regionId | RC_BORDER_REG, chf, srcReg);
                regionId++;
                PaintRectRegion(0, w, 0, bh, regionId | RC_BORDER_REG, chf, srcReg);
                regionId++;
                PaintRectRegion(0, w, h - bh, h, regionId | RC_BORDER_REG, chf, srcReg);
                regionId++;
            }

            chf.borderSize = borderSize;
            var mspans = MemoryMarshal.Cast<RcCompactSpan, MutableCompactSpan>(chf.spans.AsSpan());

            // Single O(N) counting sort of all interior walkable spans by (dist >> 1) in row-major order
            for (int y = 0; y < h; ++y)
            {
                for (int x = 0; x < w; ++x)
                {
                    ref RcCompactCell c = ref chf.cells[x + y * w];
                    for (int i = c.index, ni = c.index + c.count; i < ni; ++i)
                    {
                        if (chf.areas[i] == RC_NULL_AREA || srcReg[i] != 0)
                            continue;
                        int b = Math.Clamp(chf.dist[i] >> 1, 0, maxBucket);
                        bucketCounts[b]++;
                    }
                }
            }

            int accum = 0;
            for (int b = 0; b <= maxBucket; ++b)
            {
                bucketOffsets[b] = accum;
                accum += bucketCounts[b];
                bucketCounts[b] = bucketOffsets[b];
            }
            bucketOffsets[maxBucket + 1] = accum;

            for (int y = 0; y < h; ++y)
            {
                for (int x = 0; x < w; ++x)
                {
                    ref RcCompactCell c = ref chf.cells[x + y * w];
                    for (int i = c.index, ni = c.index + c.count; i < ni; ++i)
                    {
                        if (chf.areas[i] == RC_NULL_AREA || srcReg[i] != 0)
                            continue;
                        int b = Math.Clamp(chf.dist[i] >> 1, 0, maxBucket);
                        sortedEntries[bucketCounts[b]++] = new RcLevelStackEntry(x, y, i);
                    }
                }
            }

            int sId = -1;
            bool firstBatch = true;
            while (level > 0)
            {
                level = level >= 2 ? level - 2 : 0;
                sId = (sId + 1) & (NB_STACKS - 1);

                if (sId == 0)
                {
                    int targetBucket = level >> 1;
                    lvlStacks[0].Clear();

                    if (firstBatch)
                    {
                        firstBatch = false;
                        // All spans with bucket >= targetBucket go into stack 0
                        for (int b = Math.Min(targetBucket, maxBucket + 1); b <= maxBucket; ++b)
                        {
                            int s0 = bucketOffsets[b];
                            int e0 = bucketOffsets[b + 1];
                            for (int p = s0; p < e0; ++p)
                                lvlStacks[0].Add(sortedEntries[p]);
                        }
                    }
                    else
                    {
                        // Carry leftovers from lvlStacks[7] + newly revealed bucket targetBucket
                        AppendStacks(lvlStacks[NB_STACKS - 1], lvlStacks[0], srcReg);
                        if ((uint)targetBucket <= (uint)maxBucket)
                        {
                            int s0 = bucketOffsets[targetBucket];
                            int e0 = bucketOffsets[targetBucket + 1];
                            for (int p = s0; p < e0; ++p)
                            {
                                int idx = sortedEntries[p].index;
                                if (srcReg[idx] == 0)
                                    lvlStacks[0].Add(sortedEntries[p]);
                            }
                        }
                    }

                    for (int k = 1; k < NB_STACKS; ++k)
                    {
                        lvlStacks[k].Clear();
                        int b = targetBucket - k;
                        if ((uint)b <= (uint)maxBucket)
                        {
                            int s0 = bucketOffsets[b];
                            int e0 = bucketOffsets[b + 1];
                            for (int p = s0; p < e0; ++p)
                            {
                                int idx = sortedEntries[p].index;
                                if (srcReg[idx] == 0)
                                    lvlStacks[k].Add(sortedEntries[p]);
                            }
                        }
                    }
                }
                else
                {
                    AppendStacks(lvlStacks[sId - 1], lvlStacks[sId], srcReg);
                }

                ExpandRegions(expandIters, level, chf, mspans, srcReg, srcDist, lvlStacks[sId], false, dirtyEntries);

                for (int j = 0; j < lvlStacks[sId].Count; j++)
                {
                    RcLevelStackEntry current = lvlStacks[sId][j];
                    int i = current.index;
                    if (i >= 0 && srcReg[i] == 0)
                    {
                        if (FloodRegion(current.x, current.y, i, level, regionId, chf, mspans, srcReg, srcDist, stack))
                            regionId++;
                    }
                }
            }

            ExpandRegions(expandIters * 8, 0, chf, mspans, srcReg, srcDist, stack, true, dirtyEntries);

            var overlaps = new List<int>();
            chf.maxRegions = MergeAndFilterRegions(minRegionArea, mergeRegionArea, regionId, chf, mspans, srcReg, overlaps);
            if (overlaps.Count > 0)
                telemetry.Warn("rcBuildRegions: " + overlaps.Count + " overlapping regions.");

            for (int i = 0; i < spanCount; ++i)
                mspans[i].reg = srcReg[i];
        }
        finally
        {
            entryPool.Return(sortedEntries);
            intPool.Return(bucketOffsets);
            intPool.Return(bucketCounts);
            intPool.Return(srcDist);
            intPool.Return(srcReg);
        }
    }

    public static void BuildRegionsMonotone(RcContext telemetry, RcCompactHeightfield chf, int minRegionArea, int mergeRegionArea)
    {
        if (!_directSpanLayoutOk)
        {
            RcRegions.BuildRegionsMonotone(telemetry, chf, minRegionArea, mergeRegionArea);
            return;
        }

        int w = chf.width;
        int h = chf.height;
        int borderSize = chf.borderSize;
        int spanCount = chf.spanCount;
        int id = 1;

        var intPool = BuildArrayPools.Get<int>();
        int[] srcReg = intPool.Rent(spanCount);
        int nsweeps = Math.Max(w, h);
        var sweeps = new SweepSpan[nsweeps];
        int[] prev = new int[1024];

        try
        {
            Array.Clear(srcReg, 0, spanCount);
            if (borderSize > 0)
            {
                int bw = Math.Min(w, borderSize);
                int bh = Math.Min(h, borderSize);
                PaintRectRegion(0, bw, 0, h, id | RC_BORDER_REG, chf, srcReg);
                id++;
                PaintRectRegion(w - bw, w, 0, h, id | RC_BORDER_REG, chf, srcReg);
                id++;
                PaintRectRegion(0, w, 0, bh, id | RC_BORDER_REG, chf, srcReg);
                id++;
                PaintRectRegion(0, w, h - bh, h, id | RC_BORDER_REG, chf, srcReg);
                id++;
            }

            var mspans = MemoryMarshal.Cast<RcCompactSpan, MutableCompactSpan>(chf.spans.AsSpan());

            for (int y = borderSize; y < h - borderSize; ++y)
            {
                if (prev.Length < id * 2)
                    prev = new int[id * 2];
                else
                    Array.Clear(prev, 0, id);

                int rid = 1;

                for (int x = borderSize; x < w - borderSize; ++x)
                {
                    ref RcCompactCell c = ref chf.cells[x + y * w];
                    for (int i = c.index, ni = c.index + c.count; i < ni; ++i)
                    {
                        ref var s = ref mspans[i];
                        if (chf.areas[i] == RC_NULL_AREA)
                            continue;

                        int previd = 0;
                        int c0 = GetCon(in s, 0);
                        if (c0 != RC_NOT_CONNECTED)
                        {
                            int ax = x + GetDirOffsetX(0);
                            int ay = y + GetDirOffsetY(0);
                            int ai = chf.cells[ax + ay * w].index + c0;
                            if ((srcReg[ai] & RC_BORDER_REG) == 0 && chf.areas[i] == chf.areas[ai])
                                previd = srcReg[ai];
                        }

                        if (previd == 0)
                        {
                            previd = rid++;
                            if (previd >= sweeps.Length)
                                Array.Resize(ref sweeps, sweeps.Length * 2);
                            sweeps[previd].rid = previd;
                            sweeps[previd].ns = 0;
                            sweeps[previd].nei = 0;
                        }

                        int c3 = GetCon(in s, 3);
                        if (c3 != RC_NOT_CONNECTED)
                        {
                            int ax = x + GetDirOffsetX(3);
                            int ay = y + GetDirOffsetY(3);
                            int ai = chf.cells[ax + ay * w].index + c3;
                            if (srcReg[ai] != 0 && (srcReg[ai] & RC_BORDER_REG) == 0 && chf.areas[i] == chf.areas[ai])
                            {
                                int nr = srcReg[ai];
                                if (sweeps[previd].nei == 0 || sweeps[previd].nei == nr)
                                {
                                    sweeps[previd].nei = nr;
                                    sweeps[previd].ns++;
                                    if (prev.Length <= nr)
                                        Array.Resize(ref prev, prev.Length * 2);
                                    prev[nr]++;
                                }
                                else
                                {
                                    sweeps[previd].nei = RC_NULL_NEI;
                                }
                            }
                        }

                        srcReg[i] = previd;
                    }
                }

                for (int i = 1; i < rid; ++i)
                {
                    if (sweeps[i].nei != RC_NULL_NEI && sweeps[i].nei != 0 && prev[sweeps[i].nei] == sweeps[i].ns)
                        sweeps[i].id = sweeps[i].nei;
                    else
                        sweeps[i].id = id++;
                }

                for (int x = borderSize; x < w - borderSize; ++x)
                {
                    ref RcCompactCell c = ref chf.cells[x + y * w];
                    for (int i = c.index, ni = c.index + c.count; i < ni; ++i)
                    {
                        if (srcReg[i] > 0 && srcReg[i] < rid)
                            srcReg[i] = sweeps[srcReg[i]].id;
                    }
                }
            }

            var overlaps = new List<int>();
            chf.maxRegions = MergeAndFilterRegions(minRegionArea, mergeRegionArea, id, chf, mspans, srcReg, overlaps);

            for (int i = 0; i < spanCount; ++i)
                mspans[i].reg = srcReg[i];
        }
        finally
        {
            intPool.Return(srcReg);
        }
    }

    public static bool BuildLayerRegions(RcContext telemetry, RcCompactHeightfield chf, int minRegionArea)
    {
        if (!_directSpanLayoutOk)
            return RcRegions.BuildLayerRegions(telemetry, chf, minRegionArea);

        int w = chf.width;
        int h = chf.height;
        int borderSize = chf.borderSize;
        int spanCount = chf.spanCount;
        int id = 1;

        var intPool = BuildArrayPools.Get<int>();
        int[] srcReg = intPool.Rent(spanCount);
        int nsweeps = Math.Max(w, h);
        var sweeps = new SweepSpan[nsweeps];
        int[] prev = new int[1024];

        try
        {
            Array.Clear(srcReg, 0, spanCount);
            if (borderSize > 0)
            {
                int bw = Math.Min(w, borderSize);
                int bh = Math.Min(h, borderSize);
                PaintRectRegion(0, bw, 0, h, id | RC_BORDER_REG, chf, srcReg);
                id++;
                PaintRectRegion(w - bw, w, 0, h, id | RC_BORDER_REG, chf, srcReg);
                id++;
                PaintRectRegion(0, w, 0, bh, id | RC_BORDER_REG, chf, srcReg);
                id++;
                PaintRectRegion(0, w, h - bh, h, id | RC_BORDER_REG, chf, srcReg);
                id++;
            }

            var mspans = MemoryMarshal.Cast<RcCompactSpan, MutableCompactSpan>(chf.spans.AsSpan());

            for (int y = borderSize; y < h - borderSize; ++y)
            {
                if (prev.Length <= id * 2)
                    prev = new int[id * 2];
                else
                    Array.Clear(prev, 0, id);

                int rid = 1;

                for (int x = borderSize; x < w - borderSize; ++x)
                {
                    ref RcCompactCell c = ref chf.cells[x + y * w];
                    for (int i = c.index, ni = c.index + c.count; i < ni; ++i)
                    {
                        ref var s = ref mspans[i];
                        if (chf.areas[i] == RC_NULL_AREA)
                            continue;

                        int previd = 0;
                        int c0 = GetCon(in s, 0);
                        if (c0 != RC_NOT_CONNECTED)
                        {
                            int ax = x + GetDirOffsetX(0);
                            int ay = y + GetDirOffsetY(0);
                            int ai = chf.cells[ax + ay * w].index + c0;
                            if ((srcReg[ai] & RC_BORDER_REG) == 0 && chf.areas[i] == chf.areas[ai])
                                previd = srcReg[ai];
                        }

                        if (previd == 0)
                        {
                            previd = rid++;
                            if (previd >= sweeps.Length)
                                Array.Resize(ref sweeps, sweeps.Length * 2);
                            sweeps[previd].rid = previd;
                            sweeps[previd].ns = 0;
                            sweeps[previd].nei = 0;
                        }

                        int c3 = GetCon(in s, 3);
                        if (c3 != RC_NOT_CONNECTED)
                        {
                            int ax = x + GetDirOffsetX(3);
                            int ay = y + GetDirOffsetY(3);
                            int ai = chf.cells[ax + ay * w].index + c3;
                            if (srcReg[ai] != 0 && (srcReg[ai] & RC_BORDER_REG) == 0 && chf.areas[i] == chf.areas[ai])
                            {
                                int nr = srcReg[ai];
                                if (sweeps[previd].nei == 0 || sweeps[previd].nei == nr)
                                {
                                    sweeps[previd].nei = nr;
                                    sweeps[previd].ns++;
                                    if (prev.Length <= nr)
                                        Array.Resize(ref prev, prev.Length * 2);
                                    prev[nr]++;
                                }
                                else
                                {
                                    sweeps[previd].nei = RC_NULL_NEI;
                                }
                            }
                        }

                        srcReg[i] = previd;
                    }
                }

                for (int i = 1; i < rid; ++i)
                {
                    if (sweeps[i].nei != RC_NULL_NEI && sweeps[i].nei != 0 && prev[sweeps[i].nei] == sweeps[i].ns)
                        sweeps[i].id = sweeps[i].nei;
                    else
                        sweeps[i].id = id++;
                }

                for (int x = borderSize; x < w - borderSize; ++x)
                {
                    ref RcCompactCell c = ref chf.cells[x + y * w];
                    for (int i = c.index, ni = c.index + c.count; i < ni; ++i)
                    {
                        if (srcReg[i] > 0 && srcReg[i] < rid)
                            srcReg[i] = sweeps[srcReg[i]].id;
                    }
                }
            }

            chf.maxRegions = id;
            if (!MergeAndFilterLayerRegions(minRegionArea, ref chf.maxRegions, chf, mspans, srcReg))
                return false;

            for (int i = 0; i < spanCount; ++i)
                mspans[i].reg = srcReg[i];

            return true;
        }
        finally
        {
            intPool.Return(srcReg);
        }
    }

    private static void PaintRectRegion(int minx, int maxx, int miny, int maxy, int regId, RcCompactHeightfield chf, int[] srcReg)
    {
        int w = chf.width;
        for (int y = miny; y < maxy; ++y)
        {
            for (int x = minx; x < maxx; ++x)
            {
                ref RcCompactCell c = ref chf.cells[x + y * w];
                for (int i = c.index, ni = c.index + c.count; i < ni; ++i)
                {
                    if (chf.areas[i] != RC_NULL_AREA)
                        srcReg[i] = regId;
                }
            }
        }
    }

    private static void AppendStacks(List<RcLevelStackEntry> srcStack, List<RcLevelStackEntry> dstStack, int[] srcReg)
    {
        for (int j = 0; j < srcStack.Count; j++)
        {
            int i = srcStack[j].index;
            if (i < 0 || srcReg[i] != 0)
                continue;
            dstStack.Add(srcStack[j]);
        }
    }

    private static bool FloodRegion(
        int x, int y, int i, int level, int r,
        RcCompactHeightfield chf, Span<MutableCompactSpan> mspans,
        int[] srcReg, int[] srcDist, List<RcLevelStackEntry> stack)
    {
        int w = chf.width;
        int area = chf.areas[i];

        stack.Clear();
        stack.Add(new RcLevelStackEntry(x, y, i));
        srcReg[i] = r;
        srcDist[i] = 0;

        int lev = level >= 2 ? level - 2 : 0;
        int count = 0;

        while (stack.Count > 0)
        {
            RcLevelStackEntry back = stack[^1];
            int cx = back.x;
            int cy = back.y;
            int ci = back.index;
            stack.RemoveAt(stack.Count - 1);

            ref var cs = ref mspans[ci];

            int ar = 0;
            for (int dir = 0; dir < 4; ++dir)
            {
                int con = GetCon(in cs, dir);
                if (con != RC_NOT_CONNECTED)
                {
                    int ax = cx + GetDirOffsetX(dir);
                    int ay = cy + GetDirOffsetY(dir);
                    int ai = chf.cells[ax + ay * w].index + con;
                    if (chf.areas[ai] != area)
                        continue;

                    int nr = srcReg[ai];
                    if ((nr & RC_BORDER_REG) != 0)
                        continue;

                    if (nr != 0 && nr != r)
                    {
                        ar = nr;
                        break;
                    }

                    int dir2 = (dir + 1) & 0x3;
                    int con2 = GetCon(in mspans[ai], dir2);
                    if (con2 != RC_NOT_CONNECTED)
                    {
                        int ax2 = ax + GetDirOffsetX(dir2);
                        int ay2 = ay + GetDirOffsetY(dir2);
                        int ai2 = chf.cells[ax2 + ay2 * w].index + con2;
                        if (chf.areas[ai2] != area)
                            continue;

                        int nr2 = srcReg[ai2];
                        if (nr2 != 0 && nr2 != r)
                        {
                            ar = nr2;
                            break;
                        }
                    }
                }
            }

            if (ar != 0)
            {
                srcReg[ci] = 0;
                continue;
            }

            count++;

            for (int dir = 0; dir < 4; ++dir)
            {
                int con = GetCon(in cs, dir);
                if (con != RC_NOT_CONNECTED)
                {
                    int ax = cx + GetDirOffsetX(dir);
                    int ay = cy + GetDirOffsetY(dir);
                    int ai = chf.cells[ax + ay * w].index + con;
                    if (chf.areas[ai] != area)
                        continue;

                    if (chf.dist[ai] >= lev && srcReg[ai] == 0)
                    {
                        srcReg[ai] = r;
                        srcDist[ai] = 0;
                        stack.Add(new RcLevelStackEntry(ax, ay, ai));
                    }
                }
            }
        }

        return count > 0;
    }

    private static void ExpandRegions(
        int maxIter, int level,
        RcCompactHeightfield chf, Span<MutableCompactSpan> mspans,
        int[] srcReg, int[] srcDist,
        List<RcLevelStackEntry> stack, bool fillStack,
        List<RcDirtyEntry> dirtyEntries)
    {
        int w = chf.width;
        int h = chf.height;

        if (fillStack)
        {
            stack.Clear();
            for (int y = 0; y < h; ++y)
            {
                for (int x = 0; x < w; ++x)
                {
                    ref RcCompactCell c = ref chf.cells[x + y * w];
                    for (int i = c.index, ni = c.index + c.count; i < ni; ++i)
                    {
                        if (chf.dist[i] >= level && srcReg[i] == 0 && chf.areas[i] != RC_NULL_AREA)
                            stack.Add(new RcLevelStackEntry(x, y, i));
                    }
                }
            }
        }
        else
        {
            for (int j = 0; j < stack.Count; j++)
            {
                int i = stack[j].index;
                if (i >= 0 && srcReg[i] != 0)
                    stack[j] = new RcLevelStackEntry(stack[j].x, stack[j].y, -1);
            }
        }

        int iter = 0;
        while (stack.Count > 0)
        {
            int failed = 0;
            dirtyEntries.Clear();

            for (int j = 0; j < stack.Count; j++)
            {
                int x = stack[j].x;
                int y = stack[j].y;
                int i = stack[j].index;
                if (i < 0)
                {
                    failed++;
                    continue;
                }

                int r = srcReg[i];
                int d2 = 0xffff;
                int area = chf.areas[i];
                ref var s = ref mspans[i];
                for (int dir = 0; dir < 4; ++dir)
                {
                    int con = GetCon(in s, dir);
                    if (con == RC_NOT_CONNECTED)
                        continue;

                    int ax = x + GetDirOffsetX(dir);
                    int ay = y + GetDirOffsetY(dir);
                    int ai = chf.cells[ax + ay * w].index + con;
                    if (chf.areas[ai] != area)
                        continue;

                    if (srcReg[ai] > 0 && (srcReg[ai] & RC_BORDER_REG) == 0)
                    {
                        if (srcDist[ai] + 2 < d2)
                        {
                            r = srcReg[ai];
                            d2 = srcDist[ai] + 2;
                        }
                    }
                }

                if (r != 0)
                {
                    stack[j] = new RcLevelStackEntry(x, y, -1);
                    dirtyEntries.Add(new RcDirtyEntry(i, r, d2));
                }
                else
                {
                    failed++;
                }
            }

            for (int i = 0; i < dirtyEntries.Count; i++)
            {
                var de = dirtyEntries[i];
                srcReg[de.index] = de.region;
                srcDist[de.index] = de.distance2;
            }

            if (failed == stack.Count)
                break;

            if (level > 0)
            {
                ++iter;
                if (iter >= maxIter)
                    break;
            }
        }
    }

    private static bool IsSolidEdge(RcCompactHeightfield chf, Span<MutableCompactSpan> mspans, int[] srcReg, int x, int y, int i, int dir)
    {
        int con = GetCon(in mspans[i], dir);
        int r = 0;
        if (con != RC_NOT_CONNECTED)
        {
            int ax = x + GetDirOffsetX(dir);
            int ay = y + GetDirOffsetY(dir);
            int ai = chf.cells[ax + ay * chf.width].index + con;
            r = srcReg[ai];
        }
        return r != srcReg[i];
    }

    private static void WalkContour(int x, int y, int i, int dir, RcCompactHeightfield chf, Span<MutableCompactSpan> mspans, int[] srcReg, List<int> cont)
    {
        int startDir = dir;
        int starti = i;

        int curReg = 0;
        int sCon = GetCon(in mspans[i], dir);
        if (sCon != RC_NOT_CONNECTED)
        {
            int ax = x + GetDirOffsetX(dir);
            int ay = y + GetDirOffsetY(dir);
            int ai = chf.cells[ax + ay * chf.width].index + sCon;
            curReg = srcReg[ai];
        }

        cont.Add(curReg);

        int iter = 0;
        while (++iter < 40000)
        {
            ref var s = ref mspans[i];

            if (IsSolidEdge(chf, mspans, srcReg, x, y, i, dir))
            {
                int r = 0;
                int dCon = GetCon(in s, dir);
                if (dCon != RC_NOT_CONNECTED)
                {
                    int ax = x + GetDirOffsetX(dir);
                    int ay = y + GetDirOffsetY(dir);
                    int ai = chf.cells[ax + ay * chf.width].index + dCon;
                    r = srcReg[ai];
                }

                if (r != curReg)
                {
                    curReg = r;
                    cont.Add(curReg);
                }

                dir = (dir + 1) & 0x3;
            }
            else
            {
                int ni = -1;
                int nx = x + GetDirOffsetX(dir);
                int ny = y + GetDirOffsetY(dir);
                int dCon = GetCon(in s, dir);
                if (dCon != RC_NOT_CONNECTED)
                {
                    ref RcCompactCell nc = ref chf.cells[nx + ny * chf.width];
                    ni = nc.index + dCon;
                }

                if (ni == -1)
                    return;

                x = nx;
                y = ny;
                i = ni;
                dir = (dir + 3) & 0x3;
            }

            if (starti == i && startDir == dir)
                break;
        }

        if (cont.Count > 1)
        {
            for (int j = 0; j < cont.Count;)
            {
                int nj = (j + 1) % cont.Count;
                if (cont[j] == cont[nj])
                    cont.RemoveAt(j);
                else
                    ++j;
            }
        }
    }

    private static void RemoveAdjacentNeighbours(RcRegion reg)
    {
        for (int i = 0; i < reg.connections.Count && reg.connections.Count > 1;)
        {
            int ni = (i + 1) % reg.connections.Count;
            if (reg.connections[i] == reg.connections[ni])
                reg.connections.RemoveAt(i);
            else
                ++i;
        }
    }

    private static void ReplaceNeighbour(RcRegion reg, int oldId, int newId)
    {
        bool neiChanged = false;
        for (int i = 0; i < reg.connections.Count; ++i)
        {
            if (reg.connections[i] == oldId)
            {
                reg.connections[i] = newId;
                neiChanged = true;
            }
        }

        for (int i = 0; i < reg.floors.Count; ++i)
        {
            if (reg.floors[i] == oldId)
                reg.floors[i] = newId;
        }

        if (neiChanged)
            RemoveAdjacentNeighbours(reg);
    }

    private static bool CanMergeWithRegion(RcRegion rega, RcRegion regb)
    {
        if (rega.areaType != regb.areaType)
            return false;

        int n = 0;
        for (int i = 0; i < rega.connections.Count; ++i)
        {
            if (rega.connections[i] == regb.id)
                n++;
        }

        if (n > 1)
            return false;

        for (int i = 0; i < rega.floors.Count; ++i)
        {
            if (rega.floors[i] == regb.id)
                return false;
        }

        return true;
    }

    private static void AddUniqueFloorRegion(RcRegion reg, int n)
    {
        if (!reg.floors.Contains(n))
            reg.floors.Add(n);
    }

    private static bool MergeRegions(RcRegion rega, RcRegion regb)
    {
        int aid = rega.id;
        int bid = regb.id;

        var acon = new List<int>(rega.connections);
        var bcon = regb.connections;

        int insa = -1;
        for (int i = 0; i < acon.Count; ++i)
        {
            if (acon[i] == bid)
            {
                insa = i;
                break;
            }
        }

        if (insa == -1)
            return false;

        int insb = -1;
        for (int i = 0; i < bcon.Count; ++i)
        {
            if (bcon[i] == aid)
            {
                insb = i;
                break;
            }
        }

        if (insb == -1)
            return false;

        rega.connections.Clear();
        for (int i = 0, ni = acon.Count; i < ni - 1; ++i)
            rega.connections.Add(acon[(insa + 1 + i) % ni]);

        for (int i = 0, ni = bcon.Count; i < ni - 1; ++i)
            rega.connections.Add(bcon[(insb + 1 + i) % ni]);

        RemoveAdjacentNeighbours(rega);

        for (int j = 0; j < regb.floors.Count; ++j)
            AddUniqueFloorRegion(rega, regb.floors[j]);

        rega.spanCount += regb.spanCount;
        regb.spanCount = 0;
        regb.connections.Clear();

        return true;
    }

    private static int MergeAndFilterRegions(
        int minRegionArea, int mergeRegionSize, int maxRegionId,
        RcCompactHeightfield chf, Span<MutableCompactSpan> mspans, int[] srcReg, List<int> overlaps)
    {
        int w = chf.width;
        int h = chf.height;

        int nreg = maxRegionId + 1;
        var regions = new RcRegion[nreg];
        for (int i = 0; i < nreg; ++i)
            regions[i] = new RcRegion(i);

        for (int y = 0; y < h; ++y)
        {
            for (int x = 0; x < w; ++x)
            {
                ref RcCompactCell c = ref chf.cells[x + y * w];
                for (int i = c.index, ni = c.index + c.count; i < ni; ++i)
                {
                    int r = srcReg[i];
                    if (r == 0 || r >= nreg)
                        continue;

                    RcRegion reg = regions[r];
                    reg.spanCount++;

                    for (int j = c.index; j < ni; ++j)
                    {
                        if (i == j)
                            continue;

                        int floorId = srcReg[j];
                        if (floorId == 0 || floorId >= nreg)
                            continue;

                        if (floorId == r)
                            reg.overlap = true;

                        AddUniqueFloorRegion(reg, floorId);
                    }

                    if (reg.connections.Count > 0)
                        continue;

                    reg.areaType = chf.areas[i];

                    int ndir = -1;
                    for (int dir = 0; dir < 4; ++dir)
                    {
                        if (IsSolidEdge(chf, mspans, srcReg, x, y, i, dir))
                        {
                            ndir = dir;
                            break;
                        }
                    }

                    if (ndir != -1)
                        WalkContour(x, y, i, ndir, chf, mspans, srcReg, reg.connections);
                }
            }
        }

        var stack = new List<int>(32);
        var trace = new List<int>(32);
        for (int i = 0; i < nreg; ++i)
        {
            RcRegion reg = regions[i];
            if (reg.id == 0 || (reg.id & RC_BORDER_REG) != 0 || reg.spanCount == 0 || reg.visited)
                continue;

            bool connectsToBorder = false;
            int spanCount = 0;
            stack.Clear();
            trace.Clear();

            reg.visited = true;
            stack.Add(i);

            while (stack.Count > 0)
            {
                int ri = stack[^1];
                stack.RemoveAt(stack.Count - 1);

                RcRegion creg = regions[ri];
                spanCount += creg.spanCount;
                trace.Add(ri);

                for (int j = 0; j < creg.connections.Count; ++j)
                {
                    int cRegId = creg.connections[j];
                    if ((cRegId & RC_BORDER_REG) != 0)
                    {
                        connectsToBorder = true;
                        continue;
                    }

                    RcRegion neireg = regions[cRegId];
                    if (neireg.visited || neireg.id == 0 || (neireg.id & RC_BORDER_REG) != 0)
                        continue;

                    stack.Add(neireg.id);
                    neireg.visited = true;
                }
            }

            if (spanCount < minRegionArea && !connectsToBorder)
            {
                for (int j = 0; j < trace.Count; ++j)
                {
                    regions[trace[j]].spanCount = 0;
                    regions[trace[j]].id = 0;
                }
            }
        }

        int mergeCount;
        do
        {
            mergeCount = 0;
            for (int i = 0; i < nreg; ++i)
            {
                RcRegion reg = regions[i];
                if (reg.id == 0 || (reg.id & RC_BORDER_REG) != 0 || reg.overlap || reg.spanCount == 0)
                    continue;

                if (reg.spanCount > mergeRegionSize && reg.connections.Contains(0))
                    continue;

                int smallest = 0xfffffff;
                int mergeId = reg.id;
                for (int j = 0; j < reg.connections.Count; ++j)
                {
                    int cRegId = reg.connections[j];
                    if ((cRegId & RC_BORDER_REG) != 0)
                        continue;

                    RcRegion mreg = regions[cRegId];
                    if (mreg.id == 0 || (mreg.id & RC_BORDER_REG) != 0 || mreg.overlap)
                        continue;

                    if (mreg.spanCount < smallest && CanMergeWithRegion(reg, mreg) && CanMergeWithRegion(mreg, reg))
                    {
                        smallest = mreg.spanCount;
                        mergeId = mreg.id;
                    }
                }

                if (mergeId != reg.id)
                {
                    int oldId = reg.id;
                    RcRegion target = regions[mergeId];
                    if (MergeRegions(target, reg))
                    {
                        for (int j = 0; j < nreg; ++j)
                        {
                            if (regions[j].id == 0 || (regions[j].id & RC_BORDER_REG) != 0)
                                continue;

                            if (regions[j].id == oldId)
                                regions[j].id = mergeId;

                            ReplaceNeighbour(regions[j], oldId, mergeId);
                        }
                        mergeCount++;
                    }
                }
            }
        } while (mergeCount > 0);

        for (int i = 0; i < nreg; ++i)
        {
            regions[i].remap = regions[i].id != 0 && (regions[i].id & RC_BORDER_REG) == 0;
        }

        int regIdGen = 0;
        for (int i = 0; i < nreg; ++i)
        {
            if (!regions[i].remap)
                continue;

            int oldId = regions[i].id;
            int newId = ++regIdGen;
            for (int j = i; j < nreg; ++j)
            {
                if (regions[j].id == oldId)
                {
                    regions[j].id = newId;
                    regions[j].remap = false;
                }
            }
        }

        maxRegionId = regIdGen;

        for (int i = 0; i < chf.spanCount; ++i)
        {
            if ((srcReg[i] & RC_BORDER_REG) == 0)
                srcReg[i] = regions[srcReg[i]].id;
        }

        for (int i = 0; i < nreg; ++i)
        {
            if (regions[i].overlap)
                overlaps.Add(regions[i].id);
        }

        return maxRegionId;
    }

    private static bool MergeAndFilterLayerRegions(
        int minRegionArea, ref int maxRegionId,
        RcCompactHeightfield chf, Span<MutableCompactSpan> mspans, int[] srcReg)
    {
        int w = chf.width;
        int h = chf.height;

        int nreg = maxRegionId + 1;
        var regions = new RcRegion[nreg];
        for (int i = 0; i < nreg; ++i)
            regions[i] = new RcRegion(i);

        var lregs = new List<int>(32);
        for (int y = 0; y < h; ++y)
        {
            for (int x = 0; x < w; ++x)
            {
                ref RcCompactCell c = ref chf.cells[x + y * w];
                lregs.Clear();

                for (int i = c.index, ni = c.index + c.count; i < ni; ++i)
                {
                    ref var s = ref mspans[i];
                    int area = chf.areas[i];
                    int ri = srcReg[i];
                    if (ri == 0 || ri >= nreg)
                        continue;

                    RcRegion reg = regions[ri];
                    reg.spanCount++;
                    reg.areaType = area;
                    reg.ymin = Math.Min(reg.ymin, s.y);
                    reg.ymax = Math.Max(reg.ymax, s.y);
                    lregs.Add(ri);

                    for (int dir = 0; dir < 4; ++dir)
                    {
                        int con = GetCon(in s, dir);
                        if (con != RC_NOT_CONNECTED)
                        {
                            int ax = x + GetDirOffsetX(dir);
                            int ay = y + GetDirOffsetY(dir);
                            int ai = chf.cells[ax + ay * w].index + con;
                            int rai = srcReg[ai];
                            if (rai > 0 && rai < nreg && rai != ri && !reg.connections.Contains(rai))
                                reg.connections.Add(rai);
                            if ((rai & RC_BORDER_REG) != 0)
                                reg.connectsToBorder = true;
                        }
                    }
                }

                for (int i = 0; i < lregs.Count - 1; ++i)
                {
                    for (int j = i + 1; j < lregs.Count; ++j)
                    {
                        if (lregs[i] != lregs[j])
                        {
                            AddUniqueFloorRegion(regions[lregs[i]], lregs[j]);
                            AddUniqueFloorRegion(regions[lregs[j]], lregs[i]);
                        }
                    }
                }
            }
        }

        int layerId = 1;
        for (int i = 0; i < nreg; ++i)
            regions[i].id = 0;

        var stack = new List<int>(32);
        for (int i = 1; i < nreg; ++i)
        {
            RcRegion root = regions[i];
            if (root.id != 0)
                continue;

            root.id = layerId;
            stack.Clear();
            stack.Add(i);

            while (stack.Count > 0)
            {
                int idx = stack[0];
                stack.RemoveAt(0);
                RcRegion reg = regions[idx];

                for (int j = 0; j < reg.connections.Count; ++j)
                {
                    int nei = reg.connections[j];
                    RcRegion regn = regions[nei];
                    if (regn.id != 0 || reg.areaType != regn.areaType)
                        continue;

                    bool overlap = false;
                    for (int k = 0; k < root.floors.Count; k++)
                    {
                        if (root.floors[k] == nei)
                        {
                            overlap = true;
                            break;
                        }
                    }
                    if (overlap)
                        continue;

                    stack.Add(nei);
                    regn.id = layerId;
                    for (int k = 0; k < regn.floors.Count; ++k)
                        AddUniqueFloorRegion(root, regn.floors[k]);

                    root.ymin = Math.Min(root.ymin, regn.ymin);
                    root.ymax = Math.Max(root.ymax, regn.ymax);
                    root.spanCount += regn.spanCount;
                    regn.spanCount = 0;
                    root.connectsToBorder = root.connectsToBorder || regn.connectsToBorder;
                }
            }

            layerId++;
        }

        for (int i = 0; i < nreg; ++i)
        {
            if (regions[i].spanCount > 0 && regions[i].spanCount < minRegionArea && !regions[i].connectsToBorder)
            {
                int reg = regions[i].id;
                for (int j = 0; j < nreg; ++j)
                {
                    if (regions[j].id == reg)
                        regions[j].id = 0;
                }
            }
        }

        for (int i = 0; i < nreg; ++i)
            regions[i].remap = regions[i].id != 0 && (regions[i].id & RC_BORDER_REG) == 0;

        int regIdGen = 0;
        for (int i = 0; i < nreg; ++i)
        {
            if (!regions[i].remap)
                continue;

            int oldId = regions[i].id;
            int newId = ++regIdGen;
            for (int j = i; j < nreg; ++j)
            {
                if (regions[j].id == oldId)
                {
                    regions[j].id = newId;
                    regions[j].remap = false;
                }
            }
        }

        maxRegionId = regIdGen;

        for (int i = 0; i < chf.spanCount; ++i)
        {
            if ((srcReg[i] & RC_BORDER_REG) == 0)
                srcReg[i] = regions[srcReg[i]].id;
        }

        return true;
    }
}
