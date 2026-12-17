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
internal static partial class FastRecast
{
    [StructLayout(LayoutKind.Sequential)]
    internal struct MutableCompactSpan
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
        public int spanCount;
        public int area;
        public int lastC3Nr;
        public byte connectsToBorder;
    }

    private struct CellSpanEntry
    {
        public int CellIdx;
        public int SpanIdx;
    }

    private const int RC_NULL_NEI = 0xffff;
    private static readonly bool _directSpanLayoutOk = ProbeCompactSpanLayout();
    internal static bool DirectSpanLayoutOk => _directSpanLayoutOk;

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
    internal static int GetCon(in MutableCompactSpan s, int dir) => (s.con >> (dir * 6)) & 0x3f;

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

        if (data.HasGpuCompact && data.CompactCellRanges != null && data.CompactSpans != null && data.CompactAreas != null)
        {
            int gpuSpanCount = data.CompactSpanCount;
            var gpuChf = CreateCompactHeader(xSize, zSize, data.BorderSize, gpuSpanCount, walkableHeight, walkableClimb,
                data.BMin.SystemToRecast(), data.BMax.SystemToRecast(), data.CellSize, data.CellHeight);

            var cRanges = data.CompactCellRanges;
            ref uint srcRef = ref MemoryMarshal.GetArrayDataReference(cRanges);
            ref RcCompactCell dstRef = ref MemoryMarshal.GetArrayDataReference(gpuChf.cells);
            for (int col = 0; col < numColumns; ++col)
            {
                uint packed = Unsafe.Add(ref srcRef, col);
                Unsafe.Add(ref dstRef, col) = new RcCompactCell((int)(packed >> 8), (int)(packed & 0xFFu));
            }

            if (gpuSpanCount > 0)
            {
                Array.Copy(data.CompactSpans, 0, gpuChf.spans, 0, gpuSpanCount);
                Array.Copy(data.CompactAreas, 0, gpuChf.areas, 0, gpuSpanCount);
            }

            return gpuChf;
        }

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

    public static RcCompactHeightfield BuildCompactHeightfieldFromGpuPooled(
        Gpu.GpuTileData data, int walkableHeight, int walkableClimb, out RcCompactCell[]? pooledCells)
    {
        if (_directSpanLayoutOk && data.HasGpuCompact && data.CompactCellRanges != null && data.CompactSpans != null && data.CompactAreas != null)
        {
            int xSize = data.Width;
            int zSize = data.Height;
            int numColumns = xSize * zSize;
            pooledCells = BuildArrayPools.Get<RcCompactCell>().Rent(numColumns);
            ref uint srcRef = ref MemoryMarshal.GetArrayDataReference(data.CompactCellRanges);
            ref RcCompactCell dstRef = ref MemoryMarshal.GetArrayDataReference(pooledCells);
            for (int col = 0; col < numColumns; ++col)
            {
                uint packed = Unsafe.Add(ref srcRef, col);
                Unsafe.Add(ref dstRef, col) = new RcCompactCell((int)(packed >> 8), (int)(packed & 0xFFu));
            }

            var bmax = data.BMax.SystemToRecast();
            bmax.Y += walkableHeight * data.CellHeight;
            return new RcCompactHeightfield
            {
                width = xSize,
                height = zSize,
                borderSize = data.BorderSize,
                spanCount = data.CompactSpanCount,
                walkableHeight = walkableHeight,
                walkableClimb = walkableClimb,
                maxRegions = 0,
                bmin = data.BMin.SystemToRecast(),
                bmax = bmax,
                cs = data.CellSize,
                ch = data.CellHeight,
                cells = pooledCells,
                spans = data.CompactSpans,
                areas = data.CompactAreas,
            };
        }

        pooledCells = null;
        return BuildCompactHeightfieldFromGpu(data, walkableHeight, walkableClimb);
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

        for (int i = 0; i < mspans.Length; ++i)
            mspans[i].con = ALL_NOT_CONNECTED;

        // Symmetric 2-direction pass: (+X: dir 2 <-> dir 0) and (+Z: dir 1 <-> dir 3)
        for (int z = 0; z < zSize; ++z)
        {
            int rowBase = z * xSize;
            bool hasNextZ = z + 1 < zSize;
            for (int x = 0; x < xSize; ++x)
            {
                int cellIdx = rowBase + x;
                ref RcCompactCell cell = ref chf.cells[cellIdx];
                if (cell.count == 0)
                    continue;

                // Link +X (dir 2) <-> -X (dir 0)
                if (x + 1 < xSize)
                {
                    ref RcCompactCell rightCell = ref chf.cells[cellIdx + 1];
                    if (rightCell.count == 1 && cell.count == 1)
                    {
                        ref var ls = ref mspans[cell.index];
                        ref var rs = ref mspans[rightCell.index];
                        int ly = ls.y;
                        int ry = rs.y;
                        if (Math.Abs(ry - ly) <= walkableClimb)
                        {
                            int lTop = ly + ls.h;
                            int rTop = ry + rs.h;
                            int bot = ly > ry ? ly : ry;
                            int top = lTop < rTop ? lTop : rTop;
                            if (top - bot >= walkableHeight)
                            {
                                ls.con &= ~(0x3f << 12);
                                rs.con &= ~0x3f;
                            }
                        }
                    }
                    else if (rightCell.count > 0)
                    {
                        LinkPairDirection(mspans, cell, rightCell, 2, walkableHeight, walkableClimb, ref maxLayerIndex);
                        LinkPairDirection(mspans, rightCell, cell, 0, walkableHeight, walkableClimb, ref maxLayerIndex);
                    }
                }

                // Link +Z (dir 1) <-> -Z (dir 3)
                if (hasNextZ)
                {
                    ref RcCompactCell botCell = ref chf.cells[cellIdx + xSize];
                    if (botCell.count == 1 && cell.count == 1)
                    {
                        ref var ls = ref mspans[cell.index];
                        ref var bs = ref mspans[botCell.index];
                        int ly = ls.y;
                        int by = bs.y;
                        if (Math.Abs(by - ly) <= walkableClimb)
                        {
                            int lTop = ly + ls.h;
                            int bTop = by + bs.h;
                            int bot = ly > by ? ly : by;
                            int top = lTop < bTop ? lTop : bTop;
                            if (top - bot >= walkableHeight)
                            {
                                ls.con &= ~(0x3f << 6);
                                bs.con &= ~(0x3f << 18);
                            }
                        }
                    }
                    else if (botCell.count > 0)
                    {
                        LinkPairDirection(mspans, cell, botCell, 1, walkableHeight, walkableClimb, ref maxLayerIndex);
                        LinkPairDirection(mspans, botCell, cell, 3, walkableHeight, walkableClimb, ref maxLayerIndex);
                    }
                }
            }
        }

        if (maxLayerIndex > MAX_LAYERS)
            throw new Exception($"rcBuildCompactHeightfield: Heightfield has too many layers {maxLayerIndex} (max: {MAX_LAYERS})");
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void LinkPairDirection(
        Span<MutableCompactSpan> mspans,
        in RcCompactCell srcCell,
        in RcCompactCell dstCell,
        int dir,
        int walkableHeight,
        int walkableClimb,
        ref int maxLayerIndex)
    {
        const int MAX_LAYERS = RC_NOT_CONNECTED - 1;
        int shift = dir * 6;
        int clearMask = ~(0x3f << shift);

        for (int i = srcCell.index, ni = srcCell.index + srcCell.count; i < ni; ++i)
        {
            ref var s = ref mspans[i];
            int sY = s.y;
            int sTop = sY + s.h;

            for (int k = dstCell.index, nk = dstCell.index + dstCell.count; k < nk; ++k)
            {
                ref var neighborSpan = ref mspans[k];
                int ny = neighborSpan.y;
                if (Math.Abs(ny - sY) > walkableClimb)
                    continue;
                int bot = sY > ny ? sY : ny;
                int ntop = ny + neighborSpan.h;
                int top = sTop < ntop ? sTop : ntop;

                if (top - bot >= walkableHeight)
                {
                    int layerIndex = k - dstCell.index;
                    if ((uint)layerIndex > MAX_LAYERS)
                    {
                        if (layerIndex > maxLayerIndex)
                            maxLayerIndex = layerIndex;
                        continue;
                    }

                    s.con = (s.con & clearMask) | (layerIndex << shift);
                    break;
                }
            }
        }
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
                    int cellIdx = rowBase + x;
                    ref RcCompactCell cell = ref chf.cells[cellIdx];
                    for (int spanIndex = cell.index, maxSpanIndex = cell.index + cell.count; spanIndex < maxSpanIndex; ++spanIndex)
                    {
                        if (chf.areas[spanIndex] == RC_NULL_AREA)
                        {
                            dist[spanIndex] = 0;
                            continue;
                        }

                        ref var span = ref mspans[spanIndex];
                        int c0 = GetCon(in span, 0);
                        int c1 = GetCon(in span, 1);
                        int c2 = GetCon(in span, 2);
                        int c3 = GetCon(in span, 3);
                        if (c0 == RC_NOT_CONNECTED || c1 == RC_NOT_CONNECTED || c2 == RC_NOT_CONNECTED || c3 == RC_NOT_CONNECTED
                            || chf.areas[chf.cells[cellIdx - 1].index + c0] == RC_NULL_AREA
                            || chf.areas[chf.cells[cellIdx + xSize].index + c1] == RC_NULL_AREA
                            || chf.areas[chf.cells[cellIdx + 1].index + c2] == RC_NULL_AREA
                            || chf.areas[chf.cells[cellIdx - xSize].index + c3] == RC_NULL_AREA)
                        {
                            dist[spanIndex] = 0;
                        }
                    }
                }
            }

            // Pass 1
            for (int z = 0; z < zSize; ++z)
            {
                int rowBase = z * xSize;
                for (int x = 0; x < xSize; ++x)
                {
                    int cellIdx = rowBase + x;
                    ref RcCompactCell cell = ref chf.cells[cellIdx];
                    for (int spanIndex = cell.index, maxSpanIndex = cell.index + cell.count; spanIndex < maxSpanIndex; ++spanIndex)
                    {
                        int dCur = dist[spanIndex];
                        if (dCur <= 2)
                            continue;

                        ref var span = ref mspans[spanIndex];

                        int c0 = GetCon(in span, 0);
                        if (c0 != RC_NOT_CONNECTED)
                        {
                            int aCell = cellIdx - 1;
                            int aIndex = chf.cells[aCell].index + c0;
                            int nd = dist[aIndex] + 2;
                            if (nd < dCur)
                                dCur = nd;

                            int ac3 = GetCon(in mspans[aIndex], 3);
                            if (ac3 != RC_NOT_CONNECTED)
                            {
                                int bIndex = chf.cells[aCell - xSize].index + ac3;
                                nd = dist[bIndex] + 3;
                                if (nd < dCur)
                                    dCur = nd;
                            }
                        }

                        int c3 = GetCon(in span, 3);
                        if (c3 != RC_NOT_CONNECTED)
                        {
                            int aCell = cellIdx - xSize;
                            int aIndex = chf.cells[aCell].index + c3;
                            int nd = dist[aIndex] + 2;
                            if (nd < dCur)
                                dCur = nd;

                            int ac2 = GetCon(in mspans[aIndex], 2);
                            if (ac2 != RC_NOT_CONNECTED)
                            {
                                int bIndex = chf.cells[aCell + 1].index + ac2;
                                nd = dist[bIndex] + 3;
                                if (nd < dCur)
                                    dCur = nd;
                            }
                        }

                        dist[spanIndex] = (byte)dCur;
                    }
                }
            }

            // Pass 2
            for (int z = zSize - 1; z >= 0; --z)
            {
                int rowBase = z * xSize;
                for (int x = xSize - 1; x >= 0; --x)
                {
                    int cellIdx = rowBase + x;
                    ref RcCompactCell cell = ref chf.cells[cellIdx];
                    for (int spanIndex = cell.index, maxSpanIndex = cell.index + cell.count; spanIndex < maxSpanIndex; ++spanIndex)
                    {
                        int dCur = dist[spanIndex];
                        if (dCur <= 2)
                            continue;

                        ref var span = ref mspans[spanIndex];

                        int c2 = GetCon(in span, 2);
                        if (c2 != RC_NOT_CONNECTED)
                        {
                            int aCell = cellIdx + 1;
                            int aIndex = chf.cells[aCell].index + c2;
                            int nd = dist[aIndex] + 2;
                            if (nd < dCur)
                                dCur = nd;

                            int ac1 = GetCon(in mspans[aIndex], 1);
                            if (ac1 != RC_NOT_CONNECTED)
                            {
                                int bIndex = chf.cells[aCell + xSize].index + ac1;
                                nd = dist[bIndex] + 3;
                                if (nd < dCur)
                                    dCur = nd;
                            }
                        }

                        int c1 = GetCon(in span, 1);
                        if (c1 != RC_NOT_CONNECTED)
                        {
                            int aCell = cellIdx + xSize;
                            int aIndex = chf.cells[aCell].index + c1;
                            int nd = dist[aIndex] + 2;
                            if (nd < dCur)
                                dCur = nd;

                            int ac0 = GetCon(in mspans[aIndex], 0);
                            if (ac0 != RC_NOT_CONNECTED)
                            {
                                int bIndex = chf.cells[aCell - 1].index + ac0;
                                nd = dist[bIndex] + 3;
                                if (nd < dCur)
                                    dCur = nd;
                            }
                        }

                        dist[spanIndex] = (byte)dCur;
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
        var srcPool = BuildArrayPools.Get<ushort>();
        ushort[] src = srcPool.Rent(spanCount);
        int[] dst = new int[spanCount];

        try
        {
            var mspans = MemoryMarshal.Cast<RcCompactSpan, MutableCompactSpan>(chf.spans.AsSpan());
            Array.Fill(src, (ushort)0xffff, 0, spanCount);

            for (int y = 0; y < h; ++y)
            {
                int rowBase = y * w;
                for (int x = 0; x < w; ++x)
                {
                    int cellIdx = rowBase + x;
                    ref RcCompactCell c = ref chf.cells[cellIdx];
                    for (int i = c.index, ni = c.index + c.count; i < ni; ++i)
                    {
                        int area = chf.areas[i];
                        if (area == RC_NULL_AREA)
                        {
                            src[i] = 0;
                            continue;
                        }

                        ref var s = ref mspans[i];
                        int c0 = GetCon(in s, 0);
                        int c1 = GetCon(in s, 1);
                        int c2 = GetCon(in s, 2);
                        int c3 = GetCon(in s, 3);
                        if (c0 == RC_NOT_CONNECTED || c1 == RC_NOT_CONNECTED || c2 == RC_NOT_CONNECTED || c3 == RC_NOT_CONNECTED
                            || chf.areas[chf.cells[cellIdx - 1].index + c0] != area
                            || chf.areas[chf.cells[cellIdx + w].index + c1] != area
                            || chf.areas[chf.cells[cellIdx + 1].index + c2] != area
                            || chf.areas[chf.cells[cellIdx - w].index + c3] != area)
                        {
                            src[i] = 0;
                        }
                    }
                }
            }

            // Pass 1
            for (int y = 0; y < h; ++y)
            {
                int rowBase = y * w;
                for (int x = 0; x < w; ++x)
                {
                    int cellIdx = rowBase + x;
                    ref RcCompactCell c = ref chf.cells[cellIdx];
                    for (int i = c.index, ni = c.index + c.count; i < ni; ++i)
                    {
                        int cur = src[i];
                        if (cur <= 2)
                            continue;

                        ref var s = ref mspans[i];
                        int c0 = GetCon(in s, 0);
                        if (c0 != RC_NOT_CONNECTED)
                        {
                            int aCell = cellIdx - 1;
                            int ai = chf.cells[aCell].index + c0;
                            int nd = src[ai] + 2;
                            if (nd < cur)
                                cur = nd;

                            int ac3 = GetCon(in mspans[ai], 3);
                            if (ac3 != RC_NOT_CONNECTED)
                            {
                                int aai = chf.cells[aCell - w].index + ac3;
                                nd = src[aai] + 3;
                                if (nd < cur)
                                    cur = nd;
                            }
                        }

                        int c3 = GetCon(in s, 3);
                        if (c3 != RC_NOT_CONNECTED)
                        {
                            int aCell = cellIdx - w;
                            int ai = chf.cells[aCell].index + c3;
                            int nd = src[ai] + 2;
                            if (nd < cur)
                                cur = nd;

                            int ac2 = GetCon(in mspans[ai], 2);
                            if (ac2 != RC_NOT_CONNECTED)
                            {
                                int aai = chf.cells[aCell + 1].index + ac2;
                                nd = src[aai] + 3;
                                if (nd < cur)
                                    cur = nd;
                            }
                        }

                        src[i] = (ushort)cur;
                    }
                }
            }

            // Pass 2
            for (int y = h - 1; y >= 0; --y)
            {
                int rowBase = y * w;
                for (int x = w - 1; x >= 0; --x)
                {
                    int cellIdx = rowBase + x;
                    ref RcCompactCell c = ref chf.cells[cellIdx];
                    for (int i = c.index, ni = c.index + c.count; i < ni; ++i)
                    {
                        int cur = src[i];
                        if (cur <= 2)
                            continue;

                        ref var s = ref mspans[i];
                        int c2 = GetCon(in s, 2);
                        if (c2 != RC_NOT_CONNECTED)
                        {
                            int aCell = cellIdx + 1;
                            int ai = chf.cells[aCell].index + c2;
                            int nd = src[ai] + 2;
                            if (nd < cur)
                                cur = nd;

                            int ac1 = GetCon(in mspans[ai], 1);
                            if (ac1 != RC_NOT_CONNECTED)
                            {
                                int aai = chf.cells[aCell + w].index + ac1;
                                nd = src[aai] + 3;
                                if (nd < cur)
                                    cur = nd;
                            }
                        }

                        int c1 = GetCon(in s, 1);
                        if (c1 != RC_NOT_CONNECTED)
                        {
                            int aCell = cellIdx + w;
                            int ai = chf.cells[aCell].index + c1;
                            int nd = src[ai] + 2;
                            if (nd < cur)
                                cur = nd;

                            int ac0 = GetCon(in mspans[ai], 0);
                            if (ac0 != RC_NOT_CONNECTED)
                            {
                                int aai = chf.cells[aCell - 1].index + ac0;
                                nd = src[aai] + 3;
                                if (nd < cur)
                                    cur = nd;
                            }
                        }

                        src[i] = (ushort)cur;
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

            // BoxBlur(chf, thr: 2, src) -> dst
            const int thr = 2;
            for (int y = 0; y < h; ++y)
            {
                int rowBase = y * w;
                for (int x = 0; x < w; ++x)
                {
                    int cellIdx = rowBase + x;
                    ref RcCompactCell c = ref chf.cells[cellIdx];
                    for (int i = c.index, ni = c.index + c.count; i < ni; ++i)
                    {
                        int cd = src[i];
                        if (cd <= thr)
                        {
                            dst[i] = cd;
                            continue;
                        }

                        ref var s = ref mspans[i];
                        int d = cd;

                        int c0 = GetCon(in s, 0);
                        if (c0 != RC_NOT_CONNECTED)
                        {
                            int aCell = cellIdx - 1;
                            int ai = chf.cells[aCell].index + c0;
                            d += src[ai];
                            int c01 = GetCon(in mspans[ai], 1);
                            d += c01 != RC_NOT_CONNECTED ? src[chf.cells[aCell + w].index + c01] : cd;
                        }
                        else d += cd * 2;

                        int c1 = GetCon(in s, 1);
                        if (c1 != RC_NOT_CONNECTED)
                        {
                            int aCell = cellIdx + w;
                            int ai = chf.cells[aCell].index + c1;
                            d += src[ai];
                            int c12 = GetCon(in mspans[ai], 2);
                            d += c12 != RC_NOT_CONNECTED ? src[chf.cells[aCell + 1].index + c12] : cd;
                        }
                        else d += cd * 2;

                        int c2 = GetCon(in s, 2);
                        if (c2 != RC_NOT_CONNECTED)
                        {
                            int aCell = cellIdx + 1;
                            int ai = chf.cells[aCell].index + c2;
                            d += src[ai];
                            int c23 = GetCon(in mspans[ai], 3);
                            d += c23 != RC_NOT_CONNECTED ? src[chf.cells[aCell - w].index + c23] : cd;
                        }
                        else d += cd * 2;

                        int c3 = GetCon(in s, 3);
                        if (c3 != RC_NOT_CONNECTED)
                        {
                            int aCell = cellIdx - w;
                            int ai = chf.cells[aCell].index + c3;
                            d += src[ai];
                            int c30 = GetCon(in mspans[ai], 0);
                            d += c30 != RC_NOT_CONNECTED ? src[chf.cells[aCell - 1].index + c30] : cd;
                        }
                        else d += cd * 2;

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
        var entryPool = BuildArrayPools.Get<CellSpanEntry>();
        int[] srcReg = intPool.Rent(spanCount);
        int[] srcDist = intPool.Rent(spanCount);

        const int NB_STACKS = 8;
        int maxBucket = Math.Max(0, chf.maxDistance >> 1);
        int[] bucketCounts = intPool.Rent(maxBucket + 1);
        int[] bucketOffsets = intPool.Rent(maxBucket + 2);
        CellSpanEntry[] sortedEntries = entryPool.Rent(Math.Max(1, spanCount));
        var dirtyEntries = new List<RcDirtyEntry>(256);

        var lvlStacks = new CellSpanEntry[NB_STACKS][];
        var lvlCounts = new int[NB_STACKS];
        int initialStackCap = Math.Clamp(spanCount / 8, 256, Math.Max(256, spanCount));
        for (int i = 0; i < NB_STACKS; ++i)
            lvlStacks[i] = entryPool.Rent(initialStackCap);
        CellSpanEntry[] floodStack = entryPool.Rent(Math.Clamp(spanCount / 4, 512, Math.Max(512, spanCount)));

        try
        {
            Array.Clear(srcReg, 0, spanCount);
            Array.Clear(srcDist, 0, spanCount);
            Array.Clear(bucketCounts, 0, maxBucket + 1);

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
            for (int cellIdx = 0, totalCells = w * h; cellIdx < totalCells; ++cellIdx)
            {
                ref RcCompactCell c = ref chf.cells[cellIdx];
                for (int i = c.index, ni = c.index + c.count; i < ni; ++i)
                {
                    if (chf.areas[i] == RC_NULL_AREA || srcReg[i] != 0)
                        continue;
                    int b = Math.Clamp(chf.dist[i] >> 1, 0, maxBucket);
                    bucketCounts[b]++;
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

            for (int cellIdx = 0, totalCells = w * h; cellIdx < totalCells; ++cellIdx)
            {
                ref RcCompactCell c = ref chf.cells[cellIdx];
                for (int i = c.index, ni = c.index + c.count; i < ni; ++i)
                {
                    if (chf.areas[i] == RC_NULL_AREA || srcReg[i] != 0)
                        continue;
                    int b = Math.Clamp(chf.dist[i] >> 1, 0, maxBucket);
                    sortedEntries[bucketCounts[b]++] = new CellSpanEntry { CellIdx = cellIdx, SpanIdx = i };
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
                    lvlCounts[0] = 0;

                    if (firstBatch)
                    {
                        firstBatch = false;
                        for (int b = Math.Min(targetBucket, maxBucket + 1); b <= maxBucket; ++b)
                        {
                            int s0 = bucketOffsets[b];
                            int e0 = bucketOffsets[b + 1];
                            int cnt = e0 - s0;
                            if (cnt > 0)
                            {
                                EnsureStackCapacity(ref lvlStacks[0], lvlCounts[0] + cnt, entryPool);
                                Array.Copy(sortedEntries, s0, lvlStacks[0], lvlCounts[0], cnt);
                                lvlCounts[0] += cnt;
                            }
                        }
                    }
                    else
                    {
                        AppendStacks(lvlStacks[NB_STACKS - 1], lvlCounts[NB_STACKS - 1], ref lvlStacks[0], ref lvlCounts[0], srcReg, entryPool);
                        if ((uint)targetBucket <= (uint)maxBucket)
                        {
                            int s0 = bucketOffsets[targetBucket];
                            int e0 = bucketOffsets[targetBucket + 1];
                            EnsureStackCapacity(ref lvlStacks[0], lvlCounts[0] + (e0 - s0), entryPool);
                            for (int p = s0; p < e0; ++p)
                            {
                                if (srcReg[sortedEntries[p].SpanIdx] == 0)
                                    lvlStacks[0][lvlCounts[0]++] = sortedEntries[p];
                            }
                        }
                    }

                    for (int k = 1; k < NB_STACKS; ++k)
                    {
                        lvlCounts[k] = 0;
                        int b = targetBucket - k;
                        if ((uint)b <= (uint)maxBucket)
                        {
                            int s0 = bucketOffsets[b];
                            int e0 = bucketOffsets[b + 1];
                            EnsureStackCapacity(ref lvlStacks[k], e0 - s0, entryPool);
                            for (int p = s0; p < e0; ++p)
                            {
                                if (srcReg[sortedEntries[p].SpanIdx] == 0)
                                    lvlStacks[k][lvlCounts[k]++] = sortedEntries[p];
                            }
                        }
                    }
                }
                else
                {
                    AppendStacks(lvlStacks[sId - 1], lvlCounts[sId - 1], ref lvlStacks[sId], ref lvlCounts[sId], srcReg, entryPool);
                }

                ExpandRegions(expandIters, level, chf, mspans, srcReg, srcDist, ref lvlStacks[sId], ref lvlCounts[sId], false, dirtyEntries, entryPool);

                var curStack = lvlStacks[sId];
                int curCount = lvlCounts[sId];
                for (int j = 0; j < curCount; j++)
                {
                    var current = curStack[j];
                    int i = current.SpanIdx;
                    if (srcReg[i] == 0)
                    {
                        if (FloodRegion(current.CellIdx, i, level, regionId, chf, mspans, srcReg, srcDist, ref floodStack, entryPool))
                            regionId++;
                    }
                }
            }

            int finalCount = 0;
            ExpandRegions(expandIters * 8, 0, chf, mspans, srcReg, srcDist, ref floodStack, ref finalCount, true, dirtyEntries, entryPool);

            var overlaps = new List<int>();
            chf.maxRegions = MergeAndFilterRegions(minRegionArea, mergeRegionArea, regionId, chf, mspans, srcReg, overlaps);
            if (overlaps.Count > 0)
                telemetry.Warn("rcBuildRegions: " + overlaps.Count + " overlapping regions.");

            for (int i = 0; i < spanCount; ++i)
                mspans[i].reg = srcReg[i];
        }
        finally
        {
            entryPool.Return(floodStack);
            for (int i = 0; i < NB_STACKS; ++i)
                entryPool.Return(lvlStacks[i]);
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
        var sweepPool = BuildArrayPools.Get<SweepSpan>();
        var sweeps = sweepPool.Rent(nsweeps);
        int[] prev = intPool.Rent(1024);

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
                {
                    intPool.Return(prev);
                    prev = intPool.Rent(id * 2);
                }
                Array.Clear(prev, 0, id);

                int rid = 1;

                int rowBase = y * w;
                for (int x = borderSize; x < w - borderSize; ++x)
                {
                    int cellIdx = rowBase + x;
                    ref RcCompactCell c = ref chf.cells[cellIdx];
                    for (int i = c.index, ni = c.index + c.count; i < ni; ++i)
                    {
                        ref var s = ref mspans[i];
                        if (chf.areas[i] == RC_NULL_AREA)
                            continue;

                        int previd = 0;
                        int c0 = GetCon(in s, 0);
                        if (c0 != RC_NOT_CONNECTED)
                        {
                            int ai = chf.cells[cellIdx - 1].index + c0;
                            if ((srcReg[ai] & RC_BORDER_REG) == 0 && chf.areas[i] == chf.areas[ai])
                                previd = srcReg[ai];
                        }

                        if (previd == 0)
                        {
                            previd = rid++;
                            if (previd >= sweeps.Length)
                            {
                                var nextSweeps = sweepPool.Rent(sweeps.Length * 2);
                                Array.Copy(sweeps, 0, nextSweeps, 0, sweeps.Length);
                                sweepPool.Return(sweeps);
                                sweeps = nextSweeps;
                            }
                            sweeps[previd].rid = previd;
                            sweeps[previd].ns = 0;
                            sweeps[previd].nei = 0;
                        }

                        int c3 = GetCon(in s, 3);
                        if (c3 != RC_NOT_CONNECTED)
                        {
                            int ai = chf.cells[cellIdx - w].index + c3;
                            if (srcReg[ai] != 0 && (srcReg[ai] & RC_BORDER_REG) == 0 && chf.areas[i] == chf.areas[ai])
                            {
                                int nr = srcReg[ai];
                                if (sweeps[previd].nei == 0 || sweeps[previd].nei == nr)
                                {
                                    sweeps[previd].nei = nr;
                                    sweeps[previd].ns++;
                                    if (prev.Length <= nr)
                                    {
                                        var nextPrev = intPool.Rent(Math.Max(prev.Length * 2, nr + 1));
                                        Array.Copy(prev, 0, nextPrev, 0, prev.Length);
                                        intPool.Return(prev);
                                        prev = nextPrev;
                                    }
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
            intPool.Return(prev);
            sweepPool.Return(sweeps);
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
        var bytePool = BuildArrayPools.Get<byte>();
        var sweepPool = BuildArrayPools.Get<SweepSpan>();

        int[] srcReg = intPool.Rent(spanCount);
        var sweeps = sweepPool.Rent(Math.Max(w, h));
        int[] prev = intPool.Rent(1024);

        int regCap = Math.Max(512, w * 2);
        int[] regSpanCount = intPool.Rent(regCap);
        int[] regArea = intPool.Rent(regCap);
        byte[] regFlags = bytePool.Rent(regCap);
        int[] connHead = intPool.Rent(regCap);
        int edgeCap = Math.Max(512, w * 4);
        int[] connTo = intPool.Rent(edgeCap);
        int[] connNext = intPool.Rent(edgeCap);
        int[] floorHead = intPool.Rent(regCap);
        int floorCap = Math.Max(256, w * 2);
        int[] floorTo = intPool.Rent(floorCap);
        int[] floorNext = intPool.Rent(floorCap);

        int[] rowC3Pairs = intPool.Rent(Math.Max(512, w * 4));
        int[] rowC0Pairs = intPool.Rent(Math.Max(256, w * 2));
        int[] rowMultiCells = intPool.Rent(Math.Max(256, w));

        try
        {
            Array.Clear(srcReg, 0, spanCount);
            Array.Clear(regSpanCount, 0, regCap);
            Array.Clear(regArea, 0, regCap);
            Array.Clear(regFlags, 0, regCap);
            Array.Fill(connHead, -1, 0, regCap);
            Array.Fill(floorHead, -1, 0, regCap);

            int connCount = 0;
            int floorCount = 0;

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

            var mspans = MemoryMarshal.Cast<RcCompactSpan, MutableCompactSpan>(chf.spans.AsSpan(0, spanCount));
            ref RcCompactCell cellsRef = ref MemoryMarshal.GetArrayDataReference(chf.cells);
            ref MutableCompactSpan spansRef = ref MemoryMarshal.GetReference(mspans);
            ref int areasRef = ref MemoryMarshal.GetArrayDataReference(chf.areas);
            ref int srcRegRef = ref MemoryMarshal.GetArrayDataReference(srcReg);

            int xStart = Math.Clamp(borderSize, 0, w);
            int xEnd = Math.Clamp(w - borderSize, 0, w);
            int yStart = Math.Clamp(borderSize, 0, h);
            int yEnd = Math.Clamp(h - borderSize, 0, h);
            Span<int> lregs = stackalloc int[64];

            for (int y = yStart; y < yEnd; ++y)
            {
                if (prev.Length <= id * 2)
                {
                    intPool.Return(prev);
                    prev = intPool.Rent(id * 2);
                }
                Array.Clear(prev, 0, id);

                int rid = 1;
                int rowSpanStart = int.MaxValue;
                int rowSpanEnd = 0;
                int rowSpanTotal = 0;
                int rowC3Count = 0;
                int rowC0Count = 0;
                int rowMultiCount = 0;
                bool topBorderRow = borderSize > 0 && y == yEnd - 1;
                int rowBase = y * w;

                for (int x = xStart; x < xEnd; ++x)
                {
                    int cellIdx = rowBase + x;
                    ref RcCompactCell c = ref Unsafe.Add(ref cellsRef, cellIdx);
                    int cellCount = c.count;
                    if (cellCount == 0)
                        continue;

                    int cellIndex = c.index;
                    if (cellIndex < rowSpanStart) rowSpanStart = cellIndex;
                    int cellEnd = cellIndex + cellCount;
                    if (cellEnd > rowSpanEnd) rowSpanEnd = cellEnd;
                    rowSpanTotal += cellCount;

                    if (cellCount > 1)
                    {
                        if (rowMultiCount >= rowMultiCells.Length)
                            GrowIntArray(intPool, ref rowMultiCells, rowMultiCount, rowMultiCells.Length * 2);
                        rowMultiCells[rowMultiCount++] = cellIdx;
                    }

                    bool rightBorderCol = borderSize > 0 && x == xEnd - 1;

                    for (int i = cellIndex; i < cellEnd; ++i)
                    {
                        int spanArea = Unsafe.Add(ref areasRef, i);
                        if (spanArea == RC_NULL_AREA)
                            continue;

                        ref var s = ref Unsafe.Add(ref spansRef, i);
                        int previd = 0;
                        int leftReg = 0;
                        int leftArea = 0;
                        int c0 = GetCon(in s, 0);
                        if (c0 != RC_NOT_CONNECTED)
                        {
                            int ai = Unsafe.Add(ref cellsRef, cellIdx - 1).index + c0;
                            leftReg = Unsafe.Add(ref srcRegRef, ai);
                            leftArea = Unsafe.Add(ref areasRef, ai);
                            if ((leftReg & RC_BORDER_REG) == 0 && spanArea == leftArea)
                                previd = leftReg;
                        }

                        if (previd == 0)
                        {
                            previd = rid++;
                            if (previd >= sweeps.Length)
                            {
                                var nextSweeps = sweepPool.Rent(sweeps.Length * 2);
                                Array.Copy(sweeps, 0, nextSweeps, 0, sweeps.Length);
                                sweepPool.Return(sweeps);
                                sweeps = nextSweeps;
                            }
                            ref var sw = ref sweeps[previd];
                            sw.rid = previd;
                            sw.ns = 0;
                            sw.nei = 0;
                            sw.spanCount = 0;
                            sw.area = spanArea;
                            sw.lastC3Nr = 0;
                            sw.connectsToBorder = 0;
                        }

                        ref var curSw = ref sweeps[previd];
                        curSw.spanCount++;

                        if (c0 != RC_NOT_CONNECTED && leftReg != 0)
                        {
                            if ((leftReg & RC_BORDER_REG) != 0)
                            {
                                curSw.connectsToBorder = 1;
                            }
                            else if (spanArea != leftArea)
                            {
                                if (rowC0Count + 2 > rowC0Pairs.Length)
                                    GrowIntArray(intPool, ref rowC0Pairs, rowC0Count, rowC0Pairs.Length * 2);
                                rowC0Pairs[rowC0Count++] = previd;
                                rowC0Pairs[rowC0Count++] = leftReg;
                            }
                        }

                        int c3 = GetCon(in s, 3);
                        if (c3 != RC_NOT_CONNECTED)
                        {
                            int ai = Unsafe.Add(ref cellsRef, cellIdx - w).index + c3;
                            int nr = Unsafe.Add(ref srcRegRef, ai);
                            if (nr != 0)
                            {
                                if ((nr & RC_BORDER_REG) != 0)
                                {
                                    curSw.connectsToBorder = 1;
                                }
                                else
                                {
                                    if (spanArea == Unsafe.Add(ref areasRef, ai))
                                    {
                                        if (curSw.nei == 0 || curSw.nei == nr)
                                        {
                                            curSw.nei = nr;
                                            curSw.ns++;
                                            if (prev.Length <= nr)
                                            {
                                                var nextPrev = intPool.Rent(Math.Max(prev.Length * 2, nr + 1));
                                                Array.Copy(prev, 0, nextPrev, 0, prev.Length);
                                                intPool.Return(prev);
                                                prev = nextPrev;
                                            }
                                            prev[nr]++;
                                        }
                                        else
                                        {
                                            curSw.nei = RC_NULL_NEI;
                                        }
                                    }

                                    if (nr != curSw.lastC3Nr)
                                    {
                                        curSw.lastC3Nr = nr;
                                        if (rowC3Count + 2 > rowC3Pairs.Length)
                                            GrowIntArray(intPool, ref rowC3Pairs, rowC3Count, rowC3Pairs.Length * 2);
                                        rowC3Pairs[rowC3Count++] = previd;
                                        rowC3Pairs[rowC3Count++] = nr;
                                    }
                                }
                            }
                        }

                        if (rightBorderCol)
                        {
                            int c2 = GetCon(in s, 2);
                            if (c2 != RC_NOT_CONNECTED &&
                                (Unsafe.Add(ref srcRegRef, Unsafe.Add(ref cellsRef, cellIdx + 1).index + c2) & RC_BORDER_REG) != 0)
                                curSw.connectsToBorder = 1;
                        }

                        if (topBorderRow)
                        {
                            int c1 = GetCon(in s, 1);
                            if (c1 != RC_NOT_CONNECTED &&
                                (Unsafe.Add(ref srcRegRef, Unsafe.Add(ref cellsRef, cellIdx + w).index + c1) & RC_BORDER_REG) != 0)
                                curSw.connectsToBorder = 1;
                        }

                        Unsafe.Add(ref srcRegRef, i) = previd;
                    }
                }

                if (id + rid >= regCap)
                {
                    int newCap = Math.Max(regCap * 2, id + rid + 16);
                    int oldCap = regCap;
                    GrowZeroedArray(intPool, ref regSpanCount, oldCap, newCap);
                    GrowZeroedArray(intPool, ref regArea, oldCap, newCap);
                    GrowZeroedBytes(bytePool, ref regFlags, oldCap, newCap);
                    GrowFilledArray(intPool, ref connHead, oldCap, newCap, -1);
                    GrowFilledArray(intPool, ref floorHead, oldCap, newCap, -1);
                    regCap = newCap;
                }

                for (int i = 1; i < rid; ++i)
                {
                    ref var sw = ref sweeps[i];
                    int finalId = (sw.nei != RC_NULL_NEI && sw.nei != 0 && prev[sw.nei] == sw.ns) ? sw.nei : id++;
                    sw.id = finalId;
                    regSpanCount[finalId] += sw.spanCount;
                    regArea[finalId] = sw.area;
                    regFlags[finalId] |= sw.connectsToBorder;
                }

                for (int p = 0; p < rowC0Count; p += 2)
                {
                    int ra = sweeps[rowC0Pairs[p]].id;
                    int rb = sweeps[rowC0Pairs[p + 1]].id;
                    if (ra != rb)
                    {
                        AddUniqueAdjacencyEdge(connHead, ref connTo, ref connNext, ref connCount, intPool, ra, rb);
                        AddUniqueAdjacencyEdge(connHead, ref connTo, ref connNext, ref connCount, intPool, rb, ra);
                    }
                }

                for (int p = 0; p < rowC3Count; p += 2)
                {
                    int ri = sweeps[rowC3Pairs[p]].id;
                    int nr = rowC3Pairs[p + 1];
                    if (ri != nr)
                    {
                        AddUniqueAdjacencyEdge(connHead, ref connTo, ref connNext, ref connCount, intPool, ri, nr);
                        AddUniqueAdjacencyEdge(connHead, ref connTo, ref connNext, ref connCount, intPool, nr, ri);
                    }
                }

                if (rowSpanTotal > 0 && rowSpanEnd - rowSpanStart == rowSpanTotal)
                {
                    for (int i = rowSpanStart; i < rowSpanEnd; ++i)
                    {
                        int r = Unsafe.Add(ref srcRegRef, i);
                        if (r > 0 && r < rid)
                            Unsafe.Add(ref srcRegRef, i) = sweeps[r].id;
                    }
                }
                else
                {
                    for (int x = xStart; x < xEnd; ++x)
                    {
                        ref RcCompactCell c = ref Unsafe.Add(ref cellsRef, rowBase + x);
                        for (int i = c.index, ni = c.index + c.count; i < ni; ++i)
                        {
                            int r = Unsafe.Add(ref srcRegRef, i);
                            if (r > 0 && r < rid)
                                Unsafe.Add(ref srcRegRef, i) = sweeps[r].id;
                        }
                    }
                }

                for (int m = 0; m < rowMultiCount; ++m)
                {
                    ref RcCompactCell mc = ref Unsafe.Add(ref cellsRef, rowMultiCells[m]);
                    int lregCount = 0;
                    for (int i = mc.index, ni = mc.index + mc.count; i < ni; ++i)
                    {
                        int ri = Unsafe.Add(ref srcRegRef, i);
                        if (ri > 0 && ri < id && lregCount < lregs.Length)
                            lregs[lregCount++] = ri;
                    }
                    for (int a = 0; a < lregCount - 1; ++a)
                    {
                        int ra = lregs[a];
                        for (int b = a + 1; b < lregCount; ++b)
                        {
                            int rb = lregs[b];
                            if (ra != rb)
                            {
                                AddUniqueAdjacencyEdge(floorHead, ref floorTo, ref floorNext, ref floorCount, intPool, ra, rb);
                                AddUniqueAdjacencyEdge(floorHead, ref floorTo, ref floorNext, ref floorCount, intPool, rb, ra);
                            }
                        }
                    }
                }
            }

            int nreg = id;
            int[] regId = intPool.Rent(nreg);
            int[] stack = intPool.Rent(Math.Max(64, nreg));
            try
            {
                Array.Clear(regId, 0, nreg);

                int layerId = 1;
                for (int i = 1; i < nreg; ++i)
                {
                    if (regId[i] != 0)
                        continue;

                    regId[i] = layerId;
                    int areaI = regArea[i];
                    int stackHead = 0;
                    int stackCount = 0;
                    stack[stackCount++] = i;

                    while (stackHead < stackCount)
                    {
                        int idx = stack[stackHead++];
                        for (int e = connHead[idx]; e != -1; e = connNext[e])
                        {
                            int nei = connTo[e];
                            if (regId[nei] != 0 || areaI != regArea[nei])
                                continue;

                            bool overlap = false;
                            for (int fe = floorHead[i]; fe != -1; fe = floorNext[fe])
                            {
                                if (floorTo[fe] == nei)
                                {
                                    overlap = true;
                                    break;
                                }
                            }
                            if (overlap)
                                continue;

                            stack[stackCount++] = nei;
                            regId[nei] = layerId;
                            for (int fe = floorHead[nei]; fe != -1; fe = floorNext[fe])
                                AddUniqueAdjacencyEdge(floorHead, ref floorTo, ref floorNext, ref floorCount, intPool, i, floorTo[fe]);

                            regSpanCount[i] += regSpanCount[nei];
                            regSpanCount[nei] = 0;
                            regFlags[i] |= regFlags[nei];
                        }
                    }

                    layerId++;
                }

                byte[] killLayer = bytePool.Rent(layerId + 1);
                int[] idRemap = intPool.Rent(layerId + 1);
                try
                {
                    Array.Clear(killLayer, 0, layerId + 1);
                    Array.Clear(idRemap, 0, layerId + 1);

                    for (int i = 1; i < nreg; ++i)
                    {
                        int sc = regSpanCount[i];
                        if (sc > 0 && sc < minRegionArea && (regFlags[i] & 1) == 0)
                            killLayer[regId[i]] = 1;
                    }

                    int regIdGen = 0;
                    for (int i = 1; i < nreg; ++i)
                    {
                        int oldId = regId[i];
                        if (oldId == 0 || (oldId & RC_BORDER_REG) != 0 || killLayer[oldId] != 0)
                        {
                            regId[i] = 0;
                            continue;
                        }

                        int mapped = idRemap[oldId];
                        if (mapped == 0)
                        {
                            mapped = ++regIdGen;
                            idRemap[oldId] = mapped;
                        }
                        regId[i] = mapped;
                    }

                    chf.maxRegions = regIdGen;
                }
                finally
                {
                    intPool.Return(idRemap);
                    bytePool.Return(killLayer);
                }

                for (int i = 0; i < spanCount; ++i)
                {
                    int r = Unsafe.Add(ref srcRegRef, i);
                    Unsafe.Add(ref spansRef, i).reg = (r & RC_BORDER_REG) == 0 ? regId[r] : r;
                }
            }
            finally
            {
                intPool.Return(stack);
                intPool.Return(regId);
            }

            return true;
        }
        finally
        {
            intPool.Return(rowMultiCells);
            intPool.Return(rowC0Pairs);
            intPool.Return(rowC3Pairs);
            intPool.Return(floorNext);
            intPool.Return(floorTo);
            intPool.Return(floorHead);
            intPool.Return(connNext);
            intPool.Return(connTo);
            intPool.Return(connHead);
            bytePool.Return(regFlags);
            intPool.Return(regArea);
            intPool.Return(regSpanCount);
            intPool.Return(prev);
            sweepPool.Return(sweeps);
            intPool.Return(srcReg);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void GrowIntArray(ArrayPool<int> pool, ref int[] arr, int count, int newCap)
    {
        var next = pool.Rent(newCap);
        Array.Copy(arr, 0, next, 0, count);
        pool.Return(arr);
        arr = next;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void GrowZeroedArray(ArrayPool<int> pool, ref int[] arr, int oldCap, int newCap)
    {
        var next = pool.Rent(newCap);
        Array.Copy(arr, 0, next, 0, oldCap);
        Array.Clear(next, oldCap, newCap - oldCap);
        pool.Return(arr);
        arr = next;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void GrowFilledArray(ArrayPool<int> pool, ref int[] arr, int oldCap, int newCap, int value)
    {
        var next = pool.Rent(newCap);
        Array.Copy(arr, 0, next, 0, oldCap);
        Array.Fill(next, value, oldCap, newCap - oldCap);
        pool.Return(arr);
        arr = next;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void GrowZeroedBytes(ArrayPool<byte> pool, ref byte[] arr, int oldCap, int newCap)
    {
        var next = pool.Rent(newCap);
        Array.Copy(arr, 0, next, 0, oldCap);
        Array.Clear(next, oldCap, newCap - oldCap);
        pool.Return(arr);
        arr = next;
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

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void EnsureStackCapacity(ref CellSpanEntry[] stack, int needed, ArrayPool<CellSpanEntry> pool)
    {
        if (needed <= stack.Length)
            return;
        var next = pool.Rent(Math.Max(stack.Length * 2, needed));
        Array.Copy(stack, 0, next, 0, stack.Length);
        pool.Return(stack);
        stack = next;
    }

    private static void AppendStacks(
        CellSpanEntry[] srcStack, int srcCount,
        ref CellSpanEntry[] dstStack, ref int dstCount,
        int[] srcReg, ArrayPool<CellSpanEntry> pool)
    {
        EnsureStackCapacity(ref dstStack, dstCount + srcCount, pool);
        for (int j = 0; j < srcCount; j++)
        {
            var e = srcStack[j];
            if (srcReg[e.SpanIdx] == 0)
                dstStack[dstCount++] = e;
        }
    }

    private static bool FloodRegion(
        int startCellIdx, int i, int level, int r,
        RcCompactHeightfield chf, Span<MutableCompactSpan> mspans,
        int[] srcReg, int[] srcDist,
        ref CellSpanEntry[] stack, ArrayPool<CellSpanEntry> pool)
    {
        int w = chf.width;
        int area = chf.areas[i];

        int stackCount = 1;
        stack[0] = new CellSpanEntry { CellIdx = startCellIdx, SpanIdx = i };
        srcReg[i] = r;
        srcDist[i] = 0;

        int lev = level >= 2 ? level - 2 : 0;
        int count = 0;

        while (stackCount > 0)
        {
            var back = stack[--stackCount];
            int cellIdx = back.CellIdx;
            int ci = back.SpanIdx;
            ref var cs = ref mspans[ci];

            int ar = 0;
            for (int dir = 0; dir < 4; ++dir)
            {
                int con = GetCon(in cs, dir);
                if (con != RC_NOT_CONNECTED)
                {
                    int aCell = cellIdx + DirCellOffset(dir, w);
                    int ai = chf.cells[aCell].index + con;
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
                        int ai2 = chf.cells[aCell + DirCellOffset(dir2, w)].index + con2;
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
                    int aCell = cellIdx + DirCellOffset(dir, w);
                    int ai = chf.cells[aCell].index + con;
                    if (chf.areas[ai] != area)
                        continue;

                    if (chf.dist[ai] >= lev && srcReg[ai] == 0)
                    {
                        srcReg[ai] = r;
                        srcDist[ai] = 0;
                        if (stackCount >= stack.Length)
                            EnsureStackCapacity(ref stack, stackCount + 1, pool);
                        stack[stackCount++] = new CellSpanEntry { CellIdx = aCell, SpanIdx = ai };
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
        ref CellSpanEntry[] stack, ref int stackCount, bool fillStack,
        List<RcDirtyEntry> dirtyEntries, ArrayPool<CellSpanEntry> pool)
    {
        int w = chf.width;
        int h = chf.height;

        if (fillStack)
        {
            stackCount = 0;
            for (int cellIdx = 0, totalCells = w * h; cellIdx < totalCells; ++cellIdx)
            {
                ref RcCompactCell c = ref chf.cells[cellIdx];
                for (int i = c.index, ni = c.index + c.count; i < ni; ++i)
                {
                    if (chf.dist[i] >= level && srcReg[i] == 0 && chf.areas[i] != RC_NULL_AREA)
                    {
                        if (stackCount >= stack.Length)
                            EnsureStackCapacity(ref stack, stackCount + 1, pool);
                        stack[stackCount++] = new CellSpanEntry { CellIdx = cellIdx, SpanIdx = i };
                    }
                }
            }
        }

        int iter = 0;
        while (stackCount > 0)
        {
            dirtyEntries.Clear();
            int writeIdx = 0;

            for (int j = 0; j < stackCount; j++)
            {
                var entry = stack[j];
                int i = entry.SpanIdx;
                if (srcReg[i] != 0)
                    continue;

                int cellIdx = entry.CellIdx;
                int r = 0;
                int d2 = 0xffff;
                int area = chf.areas[i];
                ref var s = ref mspans[i];

                int c0 = GetCon(in s, 0);
                if (c0 != RC_NOT_CONNECTED)
                {
                    int ai = chf.cells[cellIdx - 1].index + c0;
                    if (chf.areas[ai] == area && srcReg[ai] > 0 && (srcReg[ai] & RC_BORDER_REG) == 0 && srcDist[ai] + 2 < d2)
                    {
                        r = srcReg[ai];
                        d2 = srcDist[ai] + 2;
                    }
                }

                int c1 = GetCon(in s, 1);
                if (c1 != RC_NOT_CONNECTED)
                {
                    int ai = chf.cells[cellIdx + w].index + c1;
                    if (chf.areas[ai] == area && srcReg[ai] > 0 && (srcReg[ai] & RC_BORDER_REG) == 0 && srcDist[ai] + 2 < d2)
                    {
                        r = srcReg[ai];
                        d2 = srcDist[ai] + 2;
                    }
                }

                int c2 = GetCon(in s, 2);
                if (c2 != RC_NOT_CONNECTED)
                {
                    int ai = chf.cells[cellIdx + 1].index + c2;
                    if (chf.areas[ai] == area && srcReg[ai] > 0 && (srcReg[ai] & RC_BORDER_REG) == 0 && srcDist[ai] + 2 < d2)
                    {
                        r = srcReg[ai];
                        d2 = srcDist[ai] + 2;
                    }
                }

                int c3 = GetCon(in s, 3);
                if (c3 != RC_NOT_CONNECTED)
                {
                    int ai = chf.cells[cellIdx - w].index + c3;
                    if (chf.areas[ai] == area && srcReg[ai] > 0 && (srcReg[ai] & RC_BORDER_REG) == 0 && srcDist[ai] + 2 < d2)
                    {
                        r = srcReg[ai];
                        d2 = srcDist[ai] + 2;
                    }
                }

                if (r != 0)
                    dirtyEntries.Add(new RcDirtyEntry(i, r, d2));
                else
                    stack[writeIdx++] = entry;
            }

            stackCount = writeIdx;

            if (dirtyEntries.Count == 0)
                break;

            for (int i = 0; i < dirtyEntries.Count; i++)
            {
                var de = dirtyEntries[i];
                srcReg[de.index] = de.region;
                srcDist[de.index] = de.distance2;
            }

            if (level > 0 && ++iter >= maxIter)
                break;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool IsSolidEdge(RcCompactHeightfield chf, Span<MutableCompactSpan> mspans, int[] srcReg, int cellIdx, int i, int dir)
    {
        int con = GetCon(in mspans[i], dir);
        int r = 0;
        if (con != RC_NOT_CONNECTED)
        {
            int ai = chf.cells[cellIdx + DirCellOffset(dir, chf.width)].index + con;
            r = srcReg[ai];
        }
        return r != srcReg[i];
    }

    private static void WalkContour(int cellIdx, int i, int dir, RcCompactHeightfield chf, Span<MutableCompactSpan> mspans, int[] srcReg, List<int> cont)
    {
        int w = chf.width;
        int startDir = dir;
        int starti = i;

        int curReg = 0;
        int sCon = GetCon(in mspans[i], dir);
        if (sCon != RC_NOT_CONNECTED)
        {
            int ai = chf.cells[cellIdx + DirCellOffset(dir, w)].index + sCon;
            curReg = srcReg[ai];
        }

        cont.Add(curReg);

        int iter = 0;
        while (++iter < 40000)
        {
            ref var s = ref mspans[i];

            if (IsSolidEdge(chf, mspans, srcReg, cellIdx, i, dir))
            {
                int r = 0;
                int dCon = GetCon(in s, dir);
                if (dCon != RC_NOT_CONNECTED)
                {
                    int ai = chf.cells[cellIdx + DirCellOffset(dir, w)].index + dCon;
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
                int nCell = cellIdx + DirCellOffset(dir, w);
                int dCon = GetCon(in s, dir);
                if (dCon != RC_NOT_CONNECTED)
                    ni = chf.cells[nCell].index + dCon;

                if (ni == -1)
                    return;

                cellIdx = nCell;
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
                int nj = j + 1 < cont.Count ? j + 1 : 0;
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

        for (int cellIdx = 0, totalCells = w * h; cellIdx < totalCells; ++cellIdx)
        {
            ref RcCompactCell c = ref chf.cells[cellIdx];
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
                    if (IsSolidEdge(chf, mspans, srcReg, cellIdx, i, dir))
                    {
                        ndir = dir;
                        break;
                    }
                }

                if (ndir != -1)
                    WalkContour(cellIdx, i, ndir, chf, mspans, srcReg, reg.connections);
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

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AddUniqueAdjacencyEdge(
        int[] head, ref int[] to, ref int[] next, ref int edgeCount, ArrayPool<int> intPool, int u, int v)
    {
        for (int e = head[u]; e != -1; e = next[e])
        {
            if (to[e] == v)
                return;
        }
        if (edgeCount >= to.Length || edgeCount >= next.Length)
        {
            int newCap = Math.Max(to.Length, next.Length) * 2;
            var newTo = intPool.Rent(newCap);
            Array.Copy(to, 0, newTo, 0, edgeCount);
            intPool.Return(to);
            to = newTo;
            var newNext = intPool.Rent(newCap);
            Array.Copy(next, 0, newNext, 0, edgeCount);
            intPool.Return(next);
            next = newNext;
        }
        int idx = edgeCount++;
        to[idx] = v;
        next[idx] = head[u];
        head[u] = idx;
    }


}
