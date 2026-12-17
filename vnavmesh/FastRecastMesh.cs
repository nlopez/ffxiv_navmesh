using DotRecast.Core;
using DotRecast.Recast;
using System;
using System.Buffers;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using static DotRecast.Recast.RcConstants;

namespace Navmesh;

internal static partial class FastRecast
{
    private const int PolyMeshMaxVerts = 0xffff;
    private const int VertexBucketCount = 1 << 12;

    private struct MergeEdge
    {
        public int PolyA;
        public int PolyB;
        public int V0;
        public int V1;
        public int LenSq;
    }

    private sealed class MergeEdgeDescComparer : IComparer<MergeEdge>
    {
        public static readonly MergeEdgeDescComparer Shared = new();
        public int Compare(MergeEdge a, MergeEdge b) => b.LenSq.CompareTo(a.LenSq);
    }

    private struct EdgeBuildRec
    {
        public int V0;
        public int V1;
        public int Poly0;
        public int Poly1;
        public byte PolyEdge0;
        public byte PolyEdge1;
    }

    public static RcContourSet BuildContours(
        RcContext ctx,
        RcCompactHeightfield chf,
        float maxError,
        int maxEdgeLen,
        int buildFlags)
    {
        if (!_directSpanLayoutOk)
            return RcContours.BuildContours(ctx, chf, maxError, maxEdgeLen, buildFlags);

        int w = chf.width;
        int h = chf.height;
        int borderSize = chf.borderSize;
        var cset = new RcContourSet
        {
            bmin = chf.bmin,
            bmax = chf.bmax,
            cs = chf.cs,
            ch = chf.ch,
            width = w - borderSize * 2,
            height = h - borderSize * 2,
            borderSize = borderSize,
            maxError = maxError,
        };

        if (borderSize > 0)
        {
            float pad = borderSize * chf.cs;
            cset.bmin.X += pad;
            cset.bmin.Z += pad;
            cset.bmax.X -= pad;
            cset.bmax.Z -= pad;
        }

        int spanCount = chf.spanCount;
        if (spanCount == 0)
            return cset;

        var bytePool = BuildArrayPools.Get<byte>();
        var intPool = BuildArrayPools.Get<int>();
        byte[] flags = bytePool.Rent(spanCount);
        int[] boundarySpans = intPool.Rent(Math.Max(1024, Math.Min(spanCount, 16384)));
        int[] rawVerts = intPool.Rent(4096);
        int[] simpVerts = intPool.Rent(1024);

        try
        {
            Array.Clear(flags, 0, spanCount);
            var mspans = MemoryMarshal.Cast<RcCompactSpan, MutableCompactSpan>(chf.spans.AsSpan(0, spanCount));
            ref RcCompactCell cellsRef = ref MemoryMarshal.GetArrayDataReference(chf.cells);
            ref MutableCompactSpan spansRef = ref MemoryMarshal.GetReference(mspans);
            int xStart = Math.Clamp(borderSize, 0, w);
            int xEnd = Math.Clamp(w - borderSize, 0, w);
            int yStart = Math.Clamp(borderSize, 0, h);
            int yEnd = Math.Clamp(h - borderSize, 0, h);
            int boundaryCount = 0;

            // 1. Mark boundaries on interior cells only using direct cell offsets (0:-1, 1:+w, 2:+1, 3:-w)
            for (int y = yStart; y < yEnd; ++y)
            {
                int rowBase = y * w;
                for (int x = xStart; x < xEnd; ++x)
                {
                    int cellIdx = rowBase + x;
                    ref RcCompactCell c = ref Unsafe.Add(ref cellsRef, cellIdx);
                    for (int i = c.index, ni = c.index + c.count; i < ni; ++i)
                    {
                        ref var s = ref Unsafe.Add(ref spansRef, i);
                        int reg = s.reg;
                        if (reg == 0 || (reg & RC_BORDER_REG) != 0)
                            continue;

                        int res = 0;
                        if (s.con == 0)
                        {
                            if (Unsafe.Add(ref spansRef, Unsafe.Add(ref cellsRef, cellIdx - 1).index).reg == reg) res |= 1;
                            if (Unsafe.Add(ref spansRef, Unsafe.Add(ref cellsRef, cellIdx + w).index).reg == reg) res |= 2;
                            if (Unsafe.Add(ref spansRef, Unsafe.Add(ref cellsRef, cellIdx + 1).index).reg == reg) res |= 4;
                            if (Unsafe.Add(ref spansRef, Unsafe.Add(ref cellsRef, cellIdx - w).index).reg == reg) res |= 8;
                            if (res == 0xf)
                                continue;
                        }
                        else
                        {
                            int c0 = GetCon(in s, 0);
                            if (c0 != RC_NOT_CONNECTED && Unsafe.Add(ref spansRef, Unsafe.Add(ref cellsRef, cellIdx - 1).index + c0).reg == reg) res |= 1;
                            int c1 = GetCon(in s, 1);
                            if (c1 != RC_NOT_CONNECTED && Unsafe.Add(ref spansRef, Unsafe.Add(ref cellsRef, cellIdx + w).index + c1).reg == reg) res |= 2;
                            int c2 = GetCon(in s, 2);
                            if (c2 != RC_NOT_CONNECTED && Unsafe.Add(ref spansRef, Unsafe.Add(ref cellsRef, cellIdx + 1).index + c2).reg == reg) res |= 4;
                            int c3 = GetCon(in s, 3);
                            if (c3 != RC_NOT_CONNECTED && Unsafe.Add(ref spansRef, Unsafe.Add(ref cellsRef, cellIdx - w).index + c3).reg == reg) res |= 8;
                        }

                        byte f = (byte)(res ^ 0xf);
                        if (f != 0 && f != 0xf)
                        {
                            flags[i] = f;
                            if (boundaryCount + 3 > boundarySpans.Length)
                            {
                                var next = intPool.Rent(boundarySpans.Length * 2);
                                Array.Copy(boundarySpans, 0, next, 0, boundaryCount);
                                intPool.Return(boundarySpans);
                                boundarySpans = next;
                            }
                            boundarySpans[boundaryCount++] = x;
                            boundarySpans[boundaryCount++] = y;
                            boundarySpans[boundaryCount++] = i;
                        }
                    }
                }
            }

            // 2. Walk and simplify contours strictly over marked boundary spans
            for (int bIdx = 0; bIdx < boundaryCount; bIdx += 3)
            {
                int i = boundarySpans[bIdx + 2];
                if (flags[i] == 0)
                    continue;

                int x = boundarySpans[bIdx];
                int y = boundarySpans[bIdx + 1];
                int reg = mspans[i].reg;
                int area = chf.areas[i];

                int rawCount = WalkContourFast(x, y, i, chf, mspans, flags, ref rawVerts, intPool);
                int simpCount = SimplifyContourFast(rawVerts, rawCount, ref simpVerts, intPool, maxError, maxEdgeLen, buildFlags);
                simpCount = RemoveDegenerateSegmentsFast(simpVerts, simpCount);

                int nVerts = simpCount >> 2;
                if (nVerts >= 3)
                {
                    var cont = new RcContour
                    {
                        nverts = nVerts,
                        verts = new int[simpCount],
                        nrverts = rawCount >> 2,
                        rverts = new int[rawCount],
                        reg = reg,
                        area = area,
                    };
                    Array.Copy(simpVerts, 0, cont.verts, 0, simpCount);
                    Array.Copy(rawVerts, 0, cont.rverts, 0, rawCount);

                    if (borderSize > 0)
                    {
                        for (int j = 0; j < cont.nverts; ++j)
                        {
                            cont.verts[j * 4] -= borderSize;
                            cont.verts[j * 4 + 2] -= borderSize;
                        }
                        for (int j = 0; j < cont.nrverts; ++j)
                        {
                            cont.rverts[j * 4] -= borderSize;
                            cont.rverts[j * 4 + 2] -= borderSize;
                        }
                    }

                    cset.conts.Add(cont);
                }
            }

            // 3. Merge holes if needed
            int nConts = cset.conts.Count;
            if (nConts > 0)
            {
                int[] winding = intPool.Rent(nConts);
                try
                {
                    int nholes = 0;
                    for (int i = 0; i < nConts; ++i)
                    {
                        var cont = cset.conts[i];
                        int wSign = CalcAreaOfPolygon2DFast(cont.verts, cont.nverts) < 0 ? -1 : 1;
                        winding[i] = wSign;
                        if (wSign < 0)
                            nholes++;
                    }

                    if (nholes > 0)
                    {
                        int nregions = chf.maxRegions + 1;
                        var regions = new RcContourRegion[nregions];
                        for (int i = 0; i < nregions; i++)
                            regions[i] = new RcContourRegion();

                        for (int i = 0; i < nConts; ++i)
                        {
                            var cont = cset.conts[i];
                            if (winding[i] > 0)
                            {
                                if (regions[cont.reg].outline != null)
                                    throw new Exception("rcBuildContours: Multiple outlines for region " + cont.reg + ".");
                                regions[cont.reg].outline = cont;
                            }
                            else
                            {
                                regions[cont.reg].nholes++;
                            }
                        }

                        for (int i = 0; i < nregions; i++)
                        {
                            if (regions[i].nholes > 0)
                            {
                                regions[i].holes = new RcContourHole[regions[i].nholes];
                                for (int nh = 0; nh < regions[i].nholes; nh++)
                                    regions[i].holes[nh] = new RcContourHole();
                                regions[i].nholes = 0;
                            }
                        }

                        for (int i = 0; i < nConts; ++i)
                        {
                            var cont = cset.conts[i];
                            var reg = regions[cont.reg];
                            if (winding[i] < 0)
                                reg.holes[reg.nholes++].contour = cont;
                        }

                        for (int i = 0; i < nregions; i++)
                        {
                            var reg = regions[i];
                            if (reg.nholes == 0)
                                continue;
                            if (reg.outline == null)
                                throw new Exception("rcBuildContours: Bad outline for region " + i + ", contour simplification is likely too aggressive.");
                            MergeRegionHolesFast(ctx, reg);
                        }
                    }
                }
                finally
                {
                    intPool.Return(winding);
                }
            }

            return cset;
        }
        finally
        {
            intPool.Return(simpVerts);
            intPool.Return(rawVerts);
            intPool.Return(boundarySpans);
            bytePool.Return(flags);
        }
    }

    private static int GetCornerHeightFast(
        int x, int y, int i, int dir,
        RcCompactHeightfield chf, Span<MutableCompactSpan> mspans, out bool isBorderVertex)
    {
        isBorderVertex = false;
        int w = chf.width;
        int cellIdx = y * w + x;
        ref var s = ref mspans[i];
        int ch = s.y;
        int dirp = (dir + 1) & 0x3;

        Span<int> regs = stackalloc int[4];
        regs.Clear();
        regs[0] = s.reg | (chf.areas[i] << 16);

        int conDir = GetCon(in s, dir);
        if (conDir != RC_NOT_CONNECTED)
        {
            int adjCell = cellIdx + DirCellOffset(dir, w);
            int ai = chf.cells[adjCell].index + conDir;
            ref var @as = ref mspans[ai];
            if (@as.y > ch) ch = @as.y;
            regs[1] = @as.reg | (chf.areas[ai] << 16);

            int conDirp = GetCon(in @as, dirp);
            if (conDirp != RC_NOT_CONNECTED)
            {
                int ai2 = chf.cells[adjCell + DirCellOffset(dirp, w)].index + conDirp;
                ref var as2 = ref mspans[ai2];
                if (as2.y > ch) ch = as2.y;
                regs[2] = as2.reg | (chf.areas[ai2] << 16);
            }
        }

        int conDirP = GetCon(in s, dirp);
        if (conDirP != RC_NOT_CONNECTED)
        {
            int adjCell = cellIdx + DirCellOffset(dirp, w);
            int ai = chf.cells[adjCell].index + conDirP;
            ref var @as = ref mspans[ai];
            if (@as.y > ch) ch = @as.y;
            regs[3] = @as.reg | (chf.areas[ai] << 16);

            int conDir2 = GetCon(in @as, dir);
            if (conDir2 != RC_NOT_CONNECTED)
            {
                int ai2 = chf.cells[adjCell + DirCellOffset(dir, w)].index + conDir2;
                ref var as2 = ref mspans[ai2];
                if (as2.y > ch) ch = as2.y;
                regs[2] = as2.reg | (chf.areas[ai2] << 16);
            }
        }

        for (int j = 0; j < 4; ++j)
        {
            int a = j;
            int b = (j + 1) & 0x3;
            int c = (j + 2) & 0x3;
            int d = (j + 3) & 0x3;

            bool twoSameExts = (regs[a] & regs[b] & RC_BORDER_REG) != 0 && regs[a] == regs[b];
            bool twoInts = ((regs[c] | regs[d]) & RC_BORDER_REG) == 0;
            bool intsSameArea = (regs[c] >> 16) == (regs[d] >> 16);
            bool noZeros = regs[a] != 0 && regs[b] != 0 && regs[c] != 0 && regs[d] != 0;
            if (twoSameExts && twoInts && intsSameArea && noZeros)
            {
                isBorderVertex = true;
                break;
            }
        }

        return ch;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int DirCellOffset(int dir, int w) => dir switch
    {
        0 => -1,
        1 => w,
        2 => 1,
        _ => -w,
    };

    private static int WalkContourFast(
        int x, int y, int i,
        RcCompactHeightfield chf, Span<MutableCompactSpan> mspans, byte[] flags,
        ref int[] rawVerts, ArrayPool<int> intPool)
    {
        int dir = 0;
        while ((flags[i] & (1 << dir)) == 0)
            dir++;

        int startDir = dir;
        int starti = i;
        int w = chf.width;
        int area = chf.areas[i];
        int count = 0;

        int iter = 0;
        while (++iter < 40000)
        {
            if ((flags[i] & (1 << dir)) != 0)
            {
                int px = x;
                int py = GetCornerHeightFast(x, y, i, dir, chf, mspans, out bool isBorderVertex);
                int pz = y;
                switch (dir)
                {
                    case 0: pz++; break;
                    case 1: px++; pz++; break;
                    case 2: px++; break;
                }

                int r = 0;
                bool isAreaBorder = false;
                ref var s = ref mspans[i];
                int con = GetCon(in s, dir);
                if (con != RC_NOT_CONNECTED)
                {
                    int ai = chf.cells[y * w + x + DirCellOffset(dir, w)].index + con;
                    r = mspans[ai].reg;
                    if (area != chf.areas[ai])
                        isAreaBorder = true;
                }

                if (isBorderVertex) r |= RC_BORDER_VERTEX;
                if (isAreaBorder) r |= RC_AREA_BORDER;

                if (count + 4 > rawVerts.Length)
                {
                    var next = intPool.Rent(rawVerts.Length * 2);
                    Array.Copy(rawVerts, 0, next, 0, count);
                    intPool.Return(rawVerts);
                    rawVerts = next;
                }

                rawVerts[count++] = px;
                rawVerts[count++] = py;
                rawVerts[count++] = pz;
                rawVerts[count++] = r;

                flags[i] &= (byte)~(1 << dir);
                dir = (dir + 1) & 0x3;
            }
            else
            {
                int ni = -1;
                int nx = x + RcCommons.GetDirOffsetX(dir);
                int ny = y + RcCommons.GetDirOffsetY(dir);
                ref var s = ref mspans[i];
                int con = GetCon(in s, dir);
                if (con != RC_NOT_CONNECTED)
                    ni = chf.cells[ny * w + nx].index + con;

                if (ni == -1)
                    return count;

                x = nx;
                y = ny;
                i = ni;
                dir = (dir + 3) & 0x3;
            }

            if (starti == i && startDir == dir)
                break;
        }

        return count;
    }

    private static int SimplifyContourFast(
        int[] rawVerts,
        int rawCount,
        ref int[] simpVerts,
        ArrayPool<int> intPool,
        float maxError,
        int maxEdgeLen,
        int buildFlags)
    {
        int pn = rawCount >> 2;
        if (pn == 0)
            return 0;

        bool hasConnections = false;
        for (int i = 0; i < rawCount; i += 4)
        {
            if ((rawVerts[i + 3] & RC_CONTOUR_REG_MASK) != 0)
            {
                hasConnections = true;
                break;
            }
        }

        int[] anchorIdx = intPool.Rent(Math.Max(64, pn));
        int[] stackA = intPool.Rent(Math.Max(64, pn));
        int[] stackB = intPool.Rent(Math.Max(64, pn));
        int[] outIdx = intPool.Rent(Math.Max(64, pn * 2));

        try
        {
            int nAnchor = 0;
            if (hasConnections)
            {
                for (int i = 0; i < pn; ++i)
                {
                    int ii = i + 1 < pn ? i + 1 : 0;
                    int r0 = rawVerts[i * 4 + 3];
                    int r1 = rawVerts[ii * 4 + 3];
                    bool differentRegs = (r0 & RC_CONTOUR_REG_MASK) != (r1 & RC_CONTOUR_REG_MASK);
                    bool areaBorders = (r0 & RC_AREA_BORDER) != (r1 & RC_AREA_BORDER);
                    if (differentRegs || areaBorders)
                        anchorIdx[nAnchor++] = i;
                }
            }

            if (nAnchor == 0)
            {
                int llx = rawVerts[0], llz = rawVerts[2], lli = 0;
                int urx = llx, urz = llz, uri = 0;
                for (int i = 0; i < pn; ++i)
                {
                    int x = rawVerts[i * 4 + 0];
                    int z = rawVerts[i * 4 + 2];
                    if (x < llx || (x == llx && z < llz)) { llx = x; llz = z; lli = i; }
                    if (x > urx || (x == urx && z > urz)) { urx = x; urz = z; uri = i; }
                }
                anchorIdx[nAnchor++] = lli;
                anchorIdx[nAnchor++] = uri;
            }

            // Iterative Douglas-Peucker per initial span (matches pre-order insertion order exactly)
            float maxErrSq = maxError * maxError;
            int nSimp = 0;
            for (int seg = 0; seg < nAnchor; ++seg)
            {
                int startI = anchorIdx[seg];
                int endI = anchorIdx[seg + 1 < nAnchor ? seg + 1 : 0];
                outIdx[nSimp++] = startI;

                int sp = 0;
                stackA[sp] = startI;
                stackB[sp] = endI;
                sp++;

                while (sp > 0)
                {
                    sp--;
                    int ai = stackA[sp];
                    int bi = stackB[sp];

                    int ax = rawVerts[ai * 4 + 0];
                    int ay = rawVerts[ai * 4 + 1];
                    int az = rawVerts[ai * 4 + 2];
                    int bx = rawVerts[bi * 4 + 0];
                    int by = rawVerts[bi * 4 + 1];
                    int bz = rawVerts[bi * 4 + 2];

                    float maxd = 0;
                    int maxi = -1;
                    int ci, cinc, endi;

                    if (bx > ax || (bx == ax && bz > az))
                    {
                        cinc = 1;
                        ci = (ai + 1) % pn;
                        endi = bi;
                    }
                    else
                    {
                        cinc = pn - 1;
                        ci = (bi + cinc) % pn;
                        endi = ai;
                        (ax, bx) = (bx, ax);
                        (ay, by) = (by, ay);
                        (az, bz) = (bz, az);
                    }

                    while (ci != endi)
                    {
                        float d = DistancePtSegInt(rawVerts[ci * 4 + 0], rawVerts[ci * 4 + 1], rawVerts[ci * 4 + 2], ax, ay, az, bx, by, bz);
                        if (d > maxd)
                        {
                            maxd = d;
                            maxi = ci;
                        }
                        ci = (ci + cinc) % pn;
                    }

                    if (maxi != -1 && maxd > maxErrSq)
                    {
                        if (sp + 2 > stackA.Length || sp + 2 > stackB.Length)
                        {
                            int newCap = Math.Max(stackA.Length, stackB.Length) * 2;
                            var na = intPool.Rent(newCap); Array.Copy(stackA, 0, na, 0, sp); intPool.Return(stackA); stackA = na;
                            var nb = intPool.Rent(newCap); Array.Copy(stackB, 0, nb, 0, sp); intPool.Return(stackB); stackB = nb;
                        }
                        // Push right first so left is popped first (pre-order)
                        stackA[sp] = maxi;
                        stackB[sp] = bi;
                        sp++;
                        stackA[sp] = ai;
                        stackB[sp] = maxi;
                        sp++;
                    }
                    else if (ai != startI)
                    {
                        if (nSimp >= outIdx.Length)
                        {
                            var no = intPool.Rent(outIdx.Length * 2); Array.Copy(outIdx, 0, no, 0, nSimp); intPool.Return(outIdx); outIdx = no;
                        }
                        outIdx[nSimp++] = ai;
                    }
                }
            }

            // Phase 2: split too-long wall/area edges iteratively
            int finalCount = nSimp;
            if (maxEdgeLen > 0 && (buildFlags & (RcBuildContoursFlags.RC_CONTOUR_TESS_WALL_EDGES | RcBuildContoursFlags.RC_CONTOUR_TESS_AREA_EDGES)) != 0)
            {
                if (anchorIdx.Length < nSimp)
                {
                    intPool.Return(anchorIdx);
                    anchorIdx = intPool.Rent(nSimp);
                }
                Array.Copy(outIdx, 0, anchorIdx, 0, nSimp);

                int maxEdgeSq = maxEdgeLen * maxEdgeLen;
                bool tessWall = (buildFlags & RcBuildContoursFlags.RC_CONTOUR_TESS_WALL_EDGES) != 0;
                bool tessArea = (buildFlags & RcBuildContoursFlags.RC_CONTOUR_TESS_AREA_EDGES) != 0;

                int nFinal = 0;
                for (int seg = 0; seg < nSimp; ++seg)
                {
                    int startI = anchorIdx[seg];
                    int endI = anchorIdx[seg + 1 < nSimp ? seg + 1 : 0];
                    if (nFinal >= outIdx.Length)
                    {
                        var no = intPool.Rent(outIdx.Length * 2); Array.Copy(outIdx, 0, no, 0, nFinal); intPool.Return(outIdx); outIdx = no;
                    }
                    outIdx[nFinal++] = startI;

                    int sp = 0;
                    stackA[sp] = startI;
                    stackB[sp] = endI;
                    sp++;

                    while (sp > 0)
                    {
                        sp--;
                        int ai = stackA[sp];
                        int bi = stackB[sp];
                        int ci = ai + 1 < pn ? ai + 1 : 0;
                        int flagsCi = rawVerts[ci * 4 + 3];

                        bool tess = (tessWall && (flagsCi & RC_CONTOUR_REG_MASK) == 0)
                                 || (tessArea && (flagsCi & RC_AREA_BORDER) != 0);

                        int maxi = -1;
                        if (tess)
                        {
                            int ax = rawVerts[ai * 4 + 0], ay = rawVerts[ai * 4 + 1], az = rawVerts[ai * 4 + 2];
                            int bx = rawVerts[bi * 4 + 0], by = rawVerts[bi * 4 + 1], bz = rawVerts[bi * 4 + 2];
                            int dx = bx - ax, dy = by - ay, dz = bz - az;
                            if (dx * dx + dz * dz + dy * dy > maxEdgeSq)
                            {
                                int n = bi < ai ? (bi + pn - ai) : (bi - ai);
                                if (n > 1)
                                {
                                    maxi = (bx > ax || (bx == ax && bz > az))
                                        ? (ai + n / 2) % pn
                                        : (ai + (n + 1) / 2) % pn;
                                }
                            }
                        }

                        if (maxi != -1)
                        {
                            if (sp + 2 > stackA.Length || sp + 2 > stackB.Length)
                            {
                                int newCap = Math.Max(stackA.Length, stackB.Length) * 2;
                                var na = intPool.Rent(newCap); Array.Copy(stackA, 0, na, 0, sp); intPool.Return(stackA); stackA = na;
                                var nb = intPool.Rent(newCap); Array.Copy(stackB, 0, nb, 0, sp); intPool.Return(stackB); stackB = nb;
                            }
                            stackA[sp] = maxi;
                            stackB[sp] = bi;
                            sp++;
                            stackA[sp] = ai;
                            stackB[sp] = maxi;
                            sp++;
                        }
                        else if (ai != startI)
                        {
                            if (nFinal >= outIdx.Length)
                            {
                                var no = intPool.Rent(outIdx.Length * 2); Array.Copy(outIdx, 0, no, 0, nFinal); intPool.Return(outIdx); outIdx = no;
                            }
                            outIdx[nFinal++] = ai;
                        }
                    }
                }
                finalCount = nFinal;
            }

            int neededInts = finalCount * 4;
            if (neededInts > simpVerts.Length)
            {
                intPool.Return(simpVerts);
                simpVerts = intPool.Rent(Math.Max(simpVerts.Length * 2, neededInts));
            }

            for (int i = 0; i < finalCount; ++i)
            {
                int bi = outIdx[i];
                int ai = bi + 1 < pn ? bi + 1 : 0;
                int src = bi * 4;
                int dst = i * 4;
                simpVerts[dst + 0] = rawVerts[src + 0];
                simpVerts[dst + 1] = rawVerts[src + 1];
                simpVerts[dst + 2] = rawVerts[src + 2];
                simpVerts[dst + 3] = (rawVerts[ai * 4 + 3] & (RC_CONTOUR_REG_MASK | RC_AREA_BORDER))
                                   | (rawVerts[src + 3] & RC_BORDER_VERTEX);
            }

            return neededInts;
        }
        finally
        {
            intPool.Return(outIdx);
            intPool.Return(stackB);
            intPool.Return(stackA);
            intPool.Return(anchorIdx);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float DistancePtSegInt(int x, int y, int z, int px, int py, int pz, int qx, int qy, int qz)
    {
        float pqx = qx - px;
        float pqy = qy - py;
        float pqz = qz - pz;
        float dx = x - px;
        float dy = y - py;
        float dz = z - pz;
        float d = pqx * pqx + pqy * pqy + pqz * pqz;
        float t = pqx * dx + pqy * dy + pqz * dz;
        if (d > 0) t /= d;
        if (t < 0) t = 0;
        else if (t > 1) t = 1;
        dx = px + t * pqx - x;
        dy = py + t * pqy - y;
        dz = pz + t * pqz - z;
        return dx * dx + dy * dy + dz * dz;
    }

    private static int RemoveDegenerateSegmentsFast(int[] verts, int intCount)
    {
        int npts = intCount >> 2;
        for (int i = 0; i < npts; ++i)
        {
            int ni = i + 1 < npts ? i + 1 : 0;
            if (verts[i * 4] == verts[ni * 4] && verts[i * 4 + 2] == verts[ni * 4 + 2])
            {
                int remStart = i * 4;
                int tail = (npts - i - 1) * 4;
                if (tail > 0)
                    Array.Copy(verts, remStart + 4, verts, remStart, tail);
                npts--;
            }
        }
        return npts << 2;
    }

    private static int CalcAreaOfPolygon2DFast(int[] verts, int nverts)
    {
        int area = 0;
        for (int i = 0, j = nverts - 1; i < nverts; j = i++)
        {
            int vi = i * 4;
            int vj = j * 4;
            area += verts[vi + 0] * verts[vj + 2] - verts[vj + 0] * verts[vi + 2];
        }
        return (area + 1) / 2;
    }

    private static void MergeRegionHolesFast(RcContext ctx, RcContourRegion region)
    {
        for (int i = 0; i < region.nholes; i++)
        {
            var hole = region.holes[i].contour;
            int minx = hole.verts[0];
            int minz = hole.verts[2];
            int leftmost = 0;
            for (int v = 1; v < hole.nverts; v++)
            {
                int x = hole.verts[v * 4 + 0];
                int z = hole.verts[v * 4 + 2];
                if (x < minx || (x == minx && z < minz))
                {
                    minx = x;
                    minz = z;
                    leftmost = v;
                }
            }
            region.holes[i].minx = minx;
            region.holes[i].minz = minz;
            region.holes[i].leftmost = leftmost;
        }

        Array.Sort(region.holes, RcContourHoleComparer.Shared);

        int maxVerts = region.outline.nverts;
        for (int i = 0; i < region.nholes; i++)
            maxVerts += region.holes[i].contour.nverts;

        var diags = new RcPotentialDiagonal[maxVerts];
        var outline = region.outline;

        for (int i = 0; i < region.nholes; i++)
        {
            var hole = region.holes[i].contour;
            int index = -1;
            int bestVertex = region.holes[i].leftmost;

            for (int iter = 0; iter < hole.nverts; iter++)
            {
                int ndiags = 0;
                int corner = bestVertex * 4;
                for (int j = 0; j < outline.nverts; j++)
                {
                    if (InConeFast(j, outline.nverts, outline.verts, corner, hole.verts))
                    {
                        int dx = outline.verts[j * 4 + 0] - hole.verts[corner + 0];
                        int dz = outline.verts[j * 4 + 2] - hole.verts[corner + 2];
                        diags[ndiags++] = new RcPotentialDiagonal(j, dx * dx + dz * dz);
                    }
                }

                Array.Sort(diags, 0, ndiags, RcPotentialDiagonalComparer.Shared);

                index = -1;
                for (int j = 0; j < ndiags; j++)
                {
                    int pt = diags[j].vert * 4;
                    bool intersect = IntersectSegContourFast(pt, corner, diags[j].vert, outline.nverts, outline.verts, outline.verts, hole.verts);
                    for (int k = i; k < region.nholes && !intersect; k++)
                        intersect |= IntersectSegContourFast(pt, corner, -1, region.holes[k].contour.nverts, region.holes[k].contour.verts, outline.verts, hole.verts);

                    if (!intersect)
                    {
                        index = diags[j].vert;
                        break;
                    }
                }

                if (index != -1)
                    break;
                bestVertex = (bestVertex + 1) % hole.nverts;
            }

            if (index == -1)
            {
                ctx.Warn("mergeHoles: Failed to find merge points for");
                continue;
            }

            MergeContoursFast(region.outline, hole, index, bestVertex);
        }
    }

    private static bool InConeFast(int i, int n, int[] verts, int pj, int[] vertpj)
    {
        int pi = i * 4;
        int pi1 = (i + 1 < n ? i + 1 : 0) * 4;
        int pin1 = (i - 1 >= 0 ? i - 1 : n - 1) * 4;

        if (LeftOnRaw(verts, pin1, verts, pi, verts, pi1))
            return LeftRaw(verts, pi, vertpj, pj, verts, pin1) && LeftRaw(vertpj, pj, verts, pi, verts, pi1);
        return !(LeftOnRaw(verts, pi, vertpj, pj, verts, pi1) && LeftOnRaw(vertpj, pj, verts, pi, verts, pin1));
    }

    private static bool IntersectSegContourFast(int d0, int d1, int i, int n, int[] verts, int[] d0verts, int[] d1verts)
    {
        if (n <= 0)
            return false;

        int d0x = d0verts[d0], d0z = d0verts[d0 + 2];
        int d1x = d1verts[d1], d1z = d1verts[d1 + 2];
        int dMinX = d0x < d1x ? d0x : d1x;
        int dMaxX = d0x > d1x ? d0x : d1x;
        int dMinZ = d0z < d1z ? d0z : d1z;
        int dMaxZ = d0z > d1z ? d0z : d1z;

        int p0x = verts[0], p0z = verts[2];
        for (int k = 0; k < n; k++)
        {
            int k1 = k + 1 < n ? k + 1 : 0;
            int p1 = k1 * 4;
            int p1x = verts[p1], p1z = verts[p1 + 2];

            if (i != k && i != k1 &&
                !((p0x < dMinX && p1x < dMinX) || (p0x > dMaxX && p1x > dMaxX) ||
                  (p0z < dMinZ && p1z < dMinZ) || (p0z > dMaxZ && p1z > dMaxZ)) &&
                !((d0x == p0x && d0z == p0z) || (d1x == p0x && d1z == p0z) ||
                  (d0x == p1x && d0z == p1z) || (d1x == p1x && d1z == p1z)) &&
                IntersectCoords(d0x, d0z, d1x, d1z, p0x, p0z, p1x, p1z))
            {
                return true;
            }

            p0x = p1x;
            p0z = p1z;
        }
        return false;
    }

    private static void MergeContoursFast(RcContour ca, RcContour cb, int ia, int ib)
    {
        int maxVerts = ca.nverts + cb.nverts + 2;
        var verts = new int[maxVerts * 4];
        int nv = 0;

        for (int i = 0; i <= ca.nverts; ++i)
        {
            int dst = nv * 4;
            int src = ((ia + i) % ca.nverts) * 4;
            verts[dst + 0] = ca.verts[src + 0];
            verts[dst + 1] = ca.verts[src + 1];
            verts[dst + 2] = ca.verts[src + 2];
            verts[dst + 3] = ca.verts[src + 3];
            nv++;
        }

        for (int i = 0; i <= cb.nverts; ++i)
        {
            int dst = nv * 4;
            int src = ((ib + i) % cb.nverts) * 4;
            verts[dst + 0] = cb.verts[src + 0];
            verts[dst + 1] = cb.verts[src + 1];
            verts[dst + 2] = cb.verts[src + 2];
            verts[dst + 3] = cb.verts[src + 3];
            nv++;
        }

        ca.verts = verts;
        ca.nverts = nv;
        cb.verts = null;
        cb.nverts = 0;
    }

    public static RcPolyMesh BuildPolyMesh(RcContext ctx, RcContourSet cset, int nvp)
    {
        var mesh = new RcPolyMesh
        {
            bmin = cset.bmin,
            bmax = cset.bmax,
            cs = cset.cs,
            ch = cset.ch,
            borderSize = cset.borderSize,
            maxEdgeError = cset.maxError,
        };

        int maxVertices = 0;
        int maxTris = 0;
        int maxVertsPerCont = 0;
        for (int i = 0; i < cset.conts.Count; ++i)
        {
            int nv = cset.conts[i].nverts;
            if (nv < 3)
                continue;
            maxVertices += nv;
            maxTris += nv - 2;
            if (nv > maxVertsPerCont)
                maxVertsPerCont = nv;
        }

        if (maxVertices >= 0xfffe)
            throw new Exception("rcBuildPolyMesh: Too many vertices " + maxVertices);

        mesh.verts = new int[maxVertices * 3];
        mesh.polys = new int[maxTris * nvp * 2];
        Array.Fill(mesh.polys, RC_MESH_NULL_IDX);
        mesh.regs = new int[maxTris];
        mesh.areas = new int[maxTris];
        mesh.nverts = 0;
        mesh.npolys = 0;
        mesh.nvp = nvp;
        mesh.maxpolys = maxTris;

        if (maxVertsPerCont == 0)
        {
            mesh.flags = [];
            return mesh;
        }

        var intPool = BuildArrayPools.Get<int>();
        var edgePool = BuildArrayPools.Get<MergeEdge>();

        int[] firstVert = intPool.Rent(VertexBucketCount);
        int[] nextVert = intPool.Rent(Math.Max(1, maxVertices));
        int[] indices = intPool.Rent(maxVertsPerCont);
        int[] tris = intPool.Rent(maxVertsPerCont * 3);
        int[] polys = intPool.Rent((maxVertsPerCont + 1) * nvp);
        int[] polyVertCount = intPool.Rent(maxVertsPerCont + 1);
        int[] edgeHead = intPool.Rent(Math.Max(1, maxVertices));
        int[] edgeNext = intPool.Rent(Math.Max(1, maxVertsPerCont * 3));
        MergeEdge[] mergeEdges = edgePool.Rent(Math.Max(1, maxVertsPerCont * 3));

        try
        {
            Array.Fill(firstVert, -1, 0, VertexBucketCount);
            Array.Fill(edgeHead, -1, 0, Math.Max(1, maxVertices));
            int tmpPoly = maxVertsPerCont * nvp;

            for (int i = 0; i < cset.conts.Count; ++i)
            {
                var cont = cset.conts[i];
                if (cont.nverts < 3)
                    continue;

                for (int j = 0; j < cont.nverts; ++j)
                    indices[j] = j;

                int ntris = TriangulatePolyFast(cont.nverts, cont.verts, indices, tris);
                if (ntris <= 0)
                {
                    ctx.Warn("buildPolyMesh: Bad triangulation Contour " + i + ".");
                    ntris = -ntris;
                }

                for (int j = 0; j < cont.nverts; ++j)
                {
                    int v = j * 4;
                    indices[j] = AddVertexFast(cont.verts[v], cont.verts[v + 1], cont.verts[v + 2],
                        mesh.verts, firstVert, nextVert, ref mesh.nverts);
                }

                int npolys = 0;
                int polysIntLen = (cont.nverts - 2 + 1) * nvp;
                Array.Fill(polys, RC_MESH_NULL_IDX, 0, Math.Min(polys.Length, polysIntLen));
                for (int j = 0; j < ntris; ++j)
                {
                    int t = j * 3;
                    int a = indices[tris[t + 0]];
                    int b = indices[tris[t + 1]];
                    int c = indices[tris[t + 2]];
                    if (a != b && a != c && b != c)
                    {
                        int po = npolys * nvp;
                        polys[po + 0] = a;
                        polys[po + 1] = b;
                        polys[po + 2] = c;
                        polyVertCount[npolys] = 3;
                        npolys++;
                    }
                }

                if (npolys == 0)
                    continue;

                if (nvp > 3 && npolys > 1)
                {
                    MergeInitialTrianglesFast(
                        polys, polyVertCount, ref npolys, tmpPoly, nvp,
                        mesh.verts, mesh.nverts, edgeHead, edgeNext, mergeEdges);
                }

                for (int j = 0; j < npolys; ++j)
                {
                    int p = mesh.npolys * nvp * 2;
                    int q = j * nvp;
                    for (int k = 0; k < nvp; ++k)
                        mesh.polys[p + k] = polys[q + k];
                    mesh.regs[mesh.npolys] = cont.reg;
                    mesh.areas[mesh.npolys] = cont.area;
                    mesh.npolys++;
                    if (mesh.npolys > maxTris)
                        throw new Exception("rcBuildPolyMesh: Too many polygons " + mesh.npolys + " (max:" + maxTris + ").");
                }
            }

            BuildMeshAdjacencyFast(mesh.polys, mesh.npolys, mesh.nverts, nvp, intPool);

            if (mesh.borderSize > 0)
            {
                int w = cset.width;
                int h = cset.height;
                for (int i = 0; i < mesh.npolys; ++i)
                {
                    int p = i * 2 * nvp;
                    for (int j = 0; j < nvp; ++j)
                    {
                        int vj = mesh.polys[p + j];
                        if (vj == RC_MESH_NULL_IDX)
                            break;
                        if (mesh.polys[p + nvp + j] != RC_MESH_NULL_IDX)
                            continue;

                        int nj = j + 1;
                        if (nj >= nvp || mesh.polys[p + nj] == RC_MESH_NULL_IDX)
                            nj = 0;
                        int va = vj * 3;
                        int vb = mesh.polys[p + nj] * 3;

                        int ax = mesh.verts[va + 0], az = mesh.verts[va + 2];
                        int bx = mesh.verts[vb + 0], bz = mesh.verts[vb + 2];

                        if (ax == 0 && bx == 0)
                            mesh.polys[p + nvp + j] = 0x8000 | 0;
                        else if (az == h && bz == h)
                            mesh.polys[p + nvp + j] = 0x8000 | 1;
                        else if (ax == w && bx == w)
                            mesh.polys[p + nvp + j] = 0x8000 | 2;
                        else if (az == 0 && bz == 0)
                            mesh.polys[p + nvp + j] = 0x8000 | 3;
                    }
                }
            }

            mesh.flags = new int[mesh.npolys];

            if (mesh.nverts > PolyMeshMaxVerts)
                throw new Exception("rcBuildPolyMesh: The resulting mesh has too many vertices " + mesh.nverts + " (max " + PolyMeshMaxVerts + "). Data can be corrupted.");
            if (mesh.npolys > PolyMeshMaxVerts)
                throw new Exception("rcBuildPolyMesh: The resulting mesh has too many polygons " + mesh.npolys + " (max " + PolyMeshMaxVerts + "). Data can be corrupted.");

            return mesh;
        }
        finally
        {
            edgePool.Return(mergeEdges);
            intPool.Return(edgeNext);
            intPool.Return(edgeHead);
            intPool.Return(polyVertCount);
            intPool.Return(polys);
            intPool.Return(tris);
            intPool.Return(indices);
            intPool.Return(nextVert);
            intPool.Return(firstVert);
        }
    }

    private static void MergeInitialTrianglesFast(
        int[] polys,
        int[] polyVertCount,
        ref int npolys,
        int tmpPoly,
        int nvp,
        int[] verts,
        int nverts,
        int[] edgeHead,
        int[] edgeNext,
        MergeEdge[] activeEdges)
    {
        // Build O(N) shared-edge list using edgeHead[minVert] singly-linked open-edge map
        int openEdgeCount = 0;
        int activeCount = 0;
        Span<int> touchedMinVerts = stackalloc int[Math.Min(nverts, 512)];
        int touchedCount = 0;
        bool fullClear = false;

        int maxHalf = npolys * 3;
        var intPool = BuildArrayPools.Get<int>();
        var halfV0 = intPool.Rent(maxHalf);
        var halfV1 = intPool.Rent(maxHalf);
        var halfPoly = intPool.Rent(maxHalf);

        try
        {
            for (int p = 0; p < npolys; ++p)
            {
                int po = p * nvp;
                int v0 = polys[po + 0];
                int v1 = polys[po + 1];
                int v2 = polys[po + 2];

                for (int e = 0; e < 3; ++e)
                {
                    int a = e == 0 ? v0 : (e == 1 ? v1 : v2);
                    int b = e == 0 ? v1 : (e == 1 ? v2 : v0);
                    int lo = a < b ? a : b;
                    int hi = a < b ? b : a;

                    int matchedIdx = -1;
                    for (int cur = edgeHead[lo]; cur != -1; cur = edgeNext[cur])
                    {
                        if (halfV1[cur] == hi && halfPoly[cur] != p)
                        {
                            matchedIdx = cur;
                            break;
                        }
                    }

                    if (matchedIdx >= 0)
                    {
                        int otherPoly = halfPoly[matchedIdx];
                        int dx = verts[lo * 3 + 0] - verts[hi * 3 + 0];
                        int dz = verts[lo * 3 + 2] - verts[hi * 3 + 2];
                        int lenSq = dx * dx + dz * dz;
                        if (lenSq > 0)
                        {
                            activeEdges[activeCount++] = new MergeEdge
                            {
                                PolyA = otherPoly,
                                PolyB = p,
                                V0 = lo,
                                V1 = hi,
                                LenSq = lenSq,
                            };
                        }
                        halfPoly[matchedIdx] = -1;
                    }
                    else
                    {
                        if (edgeHead[lo] == -1)
                        {
                            if (touchedCount < touchedMinVerts.Length)
                                touchedMinVerts[touchedCount++] = lo;
                            else
                                fullClear = true;
                        }
                        int idx = openEdgeCount++;
                        halfV0[idx] = lo;
                        halfV1[idx] = hi;
                        halfPoly[idx] = p;
                        edgeNext[idx] = edgeHead[lo];
                        edgeHead[lo] = idx;
                    }
                }
            }
        }
        finally
        {
            if (fullClear)
                Array.Fill(edgeHead, -1, 0, nverts);
            else
            {
                for (int t = 0; t < touchedCount; ++t)
                    edgeHead[touchedMinVerts[t]] = -1;
            }
            intPool.Return(halfPoly);
            intPool.Return(halfV1);
            intPool.Return(halfV0);
        }

        if (activeCount == 0)
            return;

        Array.Sort(activeEdges, 0, activeCount, MergeEdgeDescComparer.Shared);

        int[] polyOwner = intPool.Rent(npolys);
        try
        {
            for (int p = 0; p < npolys; ++p)
                polyOwner[p] = p;

            for (int eIdx = 0; eIdx < activeCount; ++eIdx)
            {
                ref readonly var edge = ref activeEdges[eIdx];
                int pa = FindPolyOwner(polyOwner, edge.PolyA);
                int pb = FindPolyOwner(polyOwner, edge.PolyB);
                if (pa == pb)
                    continue;

                int na = polyVertCount[pa];
                int nb = polyVertCount[pb];
                if (na <= 0 || nb <= 0 || na + nb - 2 > nvp)
                    continue;

                int paOff = pa * nvp;
                int pbOff = pb * nvp;
                int ea = FindPolyEdge(polys, paOff, na, edge.V0, edge.V1);
                int eb = FindPolyEdge(polys, pbOff, nb, edge.V0, edge.V1);
                if (ea < 0 || eb < 0)
                    continue;

                int va = polys[paOff + (ea + na - 1) % na];
                int vb = polys[paOff + ea];
                int vc = polys[pbOff + (eb + 2) % nb];
                if (!Uleft(verts, va * 3, vb * 3, vc * 3))
                    continue;

                va = polys[pbOff + (eb + nb - 1) % nb];
                vb = polys[pbOff + eb];
                vc = polys[paOff + (ea + 2) % na];
                if (!Uleft(verts, va * 3, vb * 3, vc * 3))
                    continue;

                polyVertCount[pa] = MergePolyVertsFast(polys, paOff, na, pbOff, nb, ea, eb, tmpPoly, nvp);
                polyVertCount[pb] = 0;
                polyOwner[pb] = pa;
            }

            int outNpolys = 0;
            for (int p = 0; p < npolys; ++p)
            {
                int vc = polyVertCount[p];
                if (vc <= 0)
                    continue;
                if (outNpolys != p)
                {
                    Array.Copy(polys, p * nvp, polys, outNpolys * nvp, nvp);
                    polyVertCount[outNpolys] = vc;
                }
                outNpolys++;
            }
            npolys = outNpolys;
        }
        finally
        {
            intPool.Return(polyOwner);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int FindPolyOwner(int[] owner, int p)
    {
        while (owner[p] != p)
        {
            owner[p] = owner[owner[p]];
            p = owner[p];
        }
        return p;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int FindPolyEdge(int[] polys, int polyOff, int n, int lo, int hi)
    {
        for (int i = 0; i < n; ++i)
        {
            int v0 = polys[polyOff + i];
            int v1 = polys[polyOff + (i + 1 < n ? i + 1 : 0)];
            if (v0 > v1) (v0, v1) = (v1, v0);
            if (v0 == lo && v1 == hi)
                return i;
        }
        return -1;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int MergePolyVertsFast(int[] polys, int pa, int na, int pb, int nb, int ea, int eb, int tmp, int nvp)
    {
        Array.Fill(polys, RC_MESH_NULL_IDX, tmp, nvp);
        int n = 0;
        for (int i = 0; i < na - 1; ++i)
            polys[tmp + n++] = polys[pa + (ea + 1 + i) % na];
        for (int i = 0; i < nb - 1; ++i)
            polys[tmp + n++] = polys[pb + (eb + 1 + i) % nb];
        Array.Copy(polys, tmp, polys, pa, nvp);
        return n;
    }

    private static void BuildMeshAdjacencyFast(int[] polys, int npolys, int nverts, int vertsPerPoly, ArrayPool<int> intPool)
    {
        int maxEdgeCount = npolys * vertsPerPoly;
        if (maxEdgeCount == 0)
            return;

        int[] firstEdge = intPool.Rent(nverts + maxEdgeCount);
        var edgeRecPool = BuildArrayPools.Get<EdgeBuildRec>();
        EdgeBuildRec[] edges = edgeRecPool.Rent(maxEdgeCount);

        try
        {
            int nextEdge = nverts;
            int edgeCount = 0;
            Array.Fill(firstEdge, RC_MESH_NULL_IDX, 0, nverts);

            for (int i = 0; i < npolys; ++i)
            {
                int t = i * vertsPerPoly * 2;
                for (int j = 0; j < vertsPerPoly; ++j)
                {
                    int v0 = polys[t + j];
                    if (v0 == RC_MESH_NULL_IDX)
                        break;
                    int v1 = (j + 1 >= vertsPerPoly || polys[t + j + 1] == RC_MESH_NULL_IDX)
                        ? polys[t + 0]
                        : polys[t + j + 1];
                    if (v0 < v1)
                    {
                        edges[edgeCount] = new EdgeBuildRec
                        {
                            V0 = v0,
                            V1 = v1,
                            Poly0 = i,
                            PolyEdge0 = (byte)j,
                            Poly1 = i,
                            PolyEdge1 = 0,
                        };
                        firstEdge[nextEdge + edgeCount] = firstEdge[v0];
                        firstEdge[v0] = edgeCount;
                        edgeCount++;
                    }
                }
            }

            for (int i = 0; i < npolys; ++i)
            {
                int t = i * vertsPerPoly * 2;
                for (int j = 0; j < vertsPerPoly; ++j)
                {
                    int v0 = polys[t + j];
                    if (v0 == RC_MESH_NULL_IDX)
                        break;
                    int v1 = (j + 1 >= vertsPerPoly || polys[t + j + 1] == RC_MESH_NULL_IDX)
                        ? polys[t + 0]
                        : polys[t + j + 1];
                    if (v0 > v1)
                    {
                        for (int e = firstEdge[v1]; e != RC_MESH_NULL_IDX; e = firstEdge[nextEdge + e])
                        {
                            ref var edge = ref edges[e];
                            if (edge.V1 == v0 && edge.Poly0 == edge.Poly1)
                            {
                                edge.Poly1 = i;
                                edge.PolyEdge1 = (byte)j;
                                break;
                            }
                        }
                    }
                }
            }

            for (int i = 0; i < edgeCount; ++i)
            {
                ref readonly var e = ref edges[i];
                if (e.Poly0 != e.Poly1)
                {
                    int p0 = e.Poly0 * vertsPerPoly * 2;
                    int p1 = e.Poly1 * vertsPerPoly * 2;
                    polys[p0 + vertsPerPoly + e.PolyEdge0] = e.Poly1;
                    polys[p1 + vertsPerPoly + e.PolyEdge1] = e.Poly0;
                }
            }
        }
        finally
        {
            edgeRecPool.Return(edges);
            intPool.Return(firstEdge);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int AddVertexFast(int x, int y, int z, int[] verts, int[] firstVert, int[] nextVert, ref int nv)
    {
        uint n = 0x8da6b343u * (uint)x + 0xcb1ab31fu * (uint)z;
        int bucket = (int)(n & (VertexBucketCount - 1));
        int i = firstVert[bucket];

        while (i != -1)
        {
            int v = i * 3;
            if (verts[v + 0] == x && Math.Abs(verts[v + 1] - y) <= 2 && verts[v + 2] == z)
                return i;
            i = nextVert[i];
        }

        i = nv++;
        int v2 = i * 3;
        verts[v2 + 0] = x;
        verts[v2 + 1] = y;
        verts[v2 + 2] = z;
        nextVert[i] = firstVert[bucket];
        firstVert[bucket] = i;
        return i;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool Uleft(int[] verts, int a, int b, int c)
    {
        return (verts[b + 0] - verts[a + 0]) * (verts[c + 2] - verts[a + 2])
             - (verts[c + 0] - verts[a + 0]) * (verts[b + 2] - verts[a + 2]) < 0;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int Area2Raw(int[] va, int a, int[] vb, int b, int[] vc, int c)
    {
        return (vb[b + 0] - va[a + 0]) * (vc[c + 2] - va[a + 2])
             - (vc[c + 0] - va[a + 0]) * (vb[b + 2] - va[a + 2]);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool LeftRaw(int[] va, int a, int[] vb, int b, int[] vc, int c) => Area2Raw(va, a, vb, b, vc, c) < 0;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool LeftOnRaw(int[] va, int a, int[] vb, int b, int[] vc, int c) => Area2Raw(va, a, vb, b, vc, c) <= 0;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int Area2Coords(int ax, int az, int bx, int bz, int cx, int cz)
        => (bx - ax) * (cz - az) - (cx - ax) * (bz - az);

    private static bool IntersectCoords(int ax, int az, int bx, int bz, int cx, int cz, int dx, int dz)
    {
        int c1 = Area2Coords(ax, az, bx, bz, cx, cz);
        int c2 = Area2Coords(ax, az, bx, bz, dx, dz);
        int c3 = Area2Coords(cx, cz, dx, dz, ax, az);
        int c4 = Area2Coords(cx, cz, dx, dz, bx, bz);

        if (c1 != 0 && c2 != 0 && c3 != 0 && c4 != 0 && (c1 < 0) != (c2 < 0) && (c3 < 0) != (c4 < 0))
            return true;

        if (c1 == 0 && BetweenCoords(ax, az, bx, bz, cx, cz)) return true;
        if (c2 == 0 && BetweenCoords(ax, az, bx, bz, dx, dz)) return true;
        if (c3 == 0 && BetweenCoords(cx, cz, dx, dz, ax, az)) return true;
        if (c4 == 0 && BetweenCoords(cx, cz, dx, dz, bx, bz)) return true;
        return false;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool BetweenCoords(int ax, int az, int bx, int bz, int cx, int cz)
    {
        if (ax != bx)
            return (ax <= cx && cx <= bx) || (ax >= cx && cx >= bx);
        return (az <= cz && cz <= bz) || (az >= cz && cz >= bz);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool IntersectIndexed(int[] verts, int a, int b, int c, int d)
        => IntersectCoords(verts[a], verts[a + 2], verts[b], verts[b + 2], verts[c], verts[c + 2], verts[d], verts[d + 2]);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool IntersectPropIndexed(int[] verts, int a, int b, int c, int d)
    {
        int c1 = Area2Coords(verts[a], verts[a + 2], verts[b], verts[b + 2], verts[c], verts[c + 2]);
        int c2 = Area2Coords(verts[a], verts[a + 2], verts[b], verts[b + 2], verts[d], verts[d + 2]);
        int c3 = Area2Coords(verts[c], verts[c + 2], verts[d], verts[d + 2], verts[a], verts[a + 2]);
        int c4 = Area2Coords(verts[c], verts[c + 2], verts[d], verts[d + 2], verts[b], verts[b + 2]);
        if (c1 == 0 || c2 == 0 || c3 == 0 || c4 == 0)
            return false;
        return (c1 < 0) != (c2 < 0) && (c3 < 0) != (c4 < 0);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool VEqualIndexed(int[] verts, int a, int b)
        => verts[a + 0] == verts[b + 0] && verts[a + 2] == verts[b + 2];

    private static bool Diagonalie(int i, int j, int n, int[] verts, int[] indices)
    {
        if (n <= 0)
            return true;

        int d0 = (indices[i] & 0x0fffffff) * 4;
        int d1 = (indices[j] & 0x0fffffff) * 4;
        int d0x = verts[d0], d0z = verts[d0 + 2];
        int d1x = verts[d1], d1z = verts[d1 + 2];
        int dMinX = d0x < d1x ? d0x : d1x;
        int dMaxX = d0x > d1x ? d0x : d1x;
        int dMinZ = d0z < d1z ? d0z : d1z;
        int dMaxZ = d0z > d1z ? d0z : d1z;

        int p0 = (indices[0] & 0x0fffffff) * 4;
        int p0x = verts[p0], p0z = verts[p0 + 2];
        for (int k = 0; k < n; k++)
        {
            int k1 = k + 1 < n ? k + 1 : 0;
            int p1 = (indices[k1] & 0x0fffffff) * 4;
            int p1x = verts[p1], p1z = verts[p1 + 2];
            if (k != i && k1 != i && k != j && k1 != j &&
                !((p0x < dMinX && p1x < dMinX) || (p0x > dMaxX && p1x > dMaxX) ||
                  (p0z < dMinZ && p1z < dMinZ) || (p0z > dMaxZ && p1z > dMaxZ)) &&
                !((d0x == p0x && d0z == p0z) || (d1x == p0x && d1z == p0z) ||
                  (d0x == p1x && d0z == p1z) || (d1x == p1x && d1z == p1z)) &&
                IntersectCoords(d0x, d0z, d1x, d1z, p0x, p0z, p1x, p1z))
            {
                return false;
            }
            p0x = p1x;
            p0z = p1z;
        }
        return true;
    }

    private static bool InConePoly(int i, int j, int n, int[] verts, int[] indices)
    {
        int pi = (indices[i] & 0x0fffffff) * 4;
        int pj = (indices[j] & 0x0fffffff) * 4;
        int pi1 = (indices[i + 1 < n ? i + 1 : 0] & 0x0fffffff) * 4;
        int pin1 = (indices[i - 1 >= 0 ? i - 1 : n - 1] & 0x0fffffff) * 4;
        if (LeftOnRaw(verts, pin1, verts, pi, verts, pi1))
            return LeftRaw(verts, pi, verts, pj, verts, pin1) && LeftRaw(verts, pj, verts, pi, verts, pi1);
        return !(LeftOnRaw(verts, pi, verts, pj, verts, pi1) && LeftOnRaw(verts, pj, verts, pi, verts, pin1));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool Diagonal(int i, int j, int n, int[] verts, int[] indices)
        => InConePoly(i, j, n, verts, indices) && Diagonalie(i, j, n, verts, indices);

    private static bool DiagonalieLoose(int i, int j, int n, int[] verts, int[] indices)
    {
        if (n <= 0)
            return true;

        int d0 = (indices[i] & 0x0fffffff) * 4;
        int d1 = (indices[j] & 0x0fffffff) * 4;
        int d0x = verts[d0], d0z = verts[d0 + 2];
        int d1x = verts[d1], d1z = verts[d1 + 2];
        int dMinX = d0x < d1x ? d0x : d1x;
        int dMaxX = d0x > d1x ? d0x : d1x;
        int dMinZ = d0z < d1z ? d0z : d1z;
        int dMaxZ = d0z > d1z ? d0z : d1z;

        int p0 = (indices[0] & 0x0fffffff) * 4;
        int p0x = verts[p0], p0z = verts[p0 + 2];
        for (int k = 0; k < n; k++)
        {
            int k1 = k + 1 < n ? k + 1 : 0;
            int p1 = (indices[k1] & 0x0fffffff) * 4;
            int p1x = verts[p1], p1z = verts[p1 + 2];
            if (k != i && k1 != i && k != j && k1 != j &&
                !((p0x < dMinX && p1x < dMinX) || (p0x > dMaxX && p1x > dMaxX) ||
                  (p0z < dMinZ && p1z < dMinZ) || (p0z > dMaxZ && p1z > dMaxZ)) &&
                !((d0x == p0x && d0z == p0z) || (d1x == p0x && d1z == p0z) ||
                  (d0x == p1x && d0z == p1z) || (d1x == p1x && d1z == p1z)))
            {
                int c1 = Area2Coords(d0x, d0z, d1x, d1z, p0x, p0z);
                int c2 = Area2Coords(d0x, d0z, d1x, d1z, p1x, p1z);
                if (c1 != 0 && c2 != 0 && (c1 < 0) != (c2 < 0))
                {
                    int c3 = Area2Coords(p0x, p0z, p1x, p1z, d0x, d0z);
                    int c4 = Area2Coords(p0x, p0z, p1x, p1z, d1x, d1z);
                    if (c3 != 0 && c4 != 0 && (c3 < 0) != (c4 < 0))
                        return false;
                }
            }
            p0x = p1x;
            p0z = p1z;
        }
        return true;
    }

    private static bool InConeLoose(int i, int j, int n, int[] verts, int[] indices)
    {
        int pi = (indices[i] & 0x0fffffff) * 4;
        int pj = (indices[j] & 0x0fffffff) * 4;
        int pi1 = (indices[i + 1 < n ? i + 1 : 0] & 0x0fffffff) * 4;
        int pin1 = (indices[i - 1 >= 0 ? i - 1 : n - 1] & 0x0fffffff) * 4;
        if (LeftOnRaw(verts, pin1, verts, pi, verts, pi1))
            return LeftOnRaw(verts, pi, verts, pj, verts, pin1) && LeftOnRaw(verts, pj, verts, pi, verts, pi1);
        return !(LeftOnRaw(verts, pi, verts, pj, verts, pi1) && LeftOnRaw(verts, pj, verts, pi, verts, pin1));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool DiagonalLoose(int i, int j, int n, int[] verts, int[] indices)
        => InConeLoose(i, j, n, verts, indices) && DiagonalieLoose(i, j, n, verts, indices);

    private static int TriangulatePolyFast(int n, int[] verts, int[] indices, int[] tris)
    {
        int ntris = 0;

        for (int i = 0; i < n; i++)
        {
            int i1 = i + 1 < n ? i + 1 : 0;
            int i2 = i1 + 1 < n ? i1 + 1 : 0;
            if (Diagonal(i, i2, n, verts, indices))
                indices[i1] |= int.MinValue;
        }

        while (n > 3)
        {
            int minLen = -1;
            int mini = -1;
            for (int minIdx = 0; minIdx < n; minIdx++)
            {
                int nextIdx1 = minIdx + 1 < n ? minIdx + 1 : 0;
                if ((indices[nextIdx1] & int.MinValue) != 0)
                {
                    int p0 = (indices[minIdx] & 0x0fffffff) * 4;
                    int nextIdx2 = nextIdx1 + 1 < n ? nextIdx1 + 1 : 0;
                    int p2 = (indices[nextIdx2] & 0x0fffffff) * 4;
                    int dx = verts[p2 + 0] - verts[p0 + 0];
                    int dz = verts[p2 + 2] - verts[p0 + 2];
                    int len = dx * dx + dz * dz;
                    if (minLen < 0 || len < minLen)
                    {
                        minLen = len;
                        mini = minIdx;
                    }
                }
            }

            if (mini == -1)
            {
                minLen = -1;
                mini = -1;
                for (int minIdx = 0; minIdx < n; minIdx++)
                {
                    int nextIdx1 = minIdx + 1 < n ? minIdx + 1 : 0;
                    int nextIdx2 = nextIdx1 + 1 < n ? nextIdx1 + 1 : 0;
                    if (DiagonalLoose(minIdx, nextIdx2, n, verts, indices))
                    {
                        int p0 = (indices[minIdx] & 0x0fffffff) * 4;
                        int p2 = (indices[nextIdx2] & 0x0fffffff) * 4;
                        int dx = verts[p2 + 0] - verts[p0 + 0];
                        int dz = verts[p2 + 2] - verts[p0 + 2];
                        int len = dx * dx + dz * dz;
                        if (minLen < 0 || len < minLen)
                        {
                            minLen = len;
                            mini = minIdx;
                        }
                    }
                }

                if (mini == -1)
                    return -ntris;
            }

            int i = mini;
            int i1 = i + 1 < n ? i + 1 : 0;
            int i2 = i1 + 1 < n ? i1 + 1 : 0;

            tris[ntris * 3 + 0] = indices[i] & 0x0fffffff;
            tris[ntris * 3 + 1] = indices[i1] & 0x0fffffff;
            tris[ntris * 3 + 2] = indices[i2] & 0x0fffffff;
            ntris++;

            n--;
            if (i1 < n)
                Array.Copy(indices, i1 + 1, indices, i1, n - i1);

            if (i1 >= n)
                i1 = 0;
            i = i1 - 1 >= 0 ? i1 - 1 : n - 1;
            int iprev = i - 1 >= 0 ? i - 1 : n - 1;
            int inext = i1 + 1 < n ? i1 + 1 : 0;

            if (Diagonal(iprev, i1, n, verts, indices))
                indices[i] |= int.MinValue;
            else
                indices[i] &= 0x0fffffff;

            if (Diagonal(i, inext, n, verts, indices))
                indices[i1] |= int.MinValue;
            else
                indices[i1] &= 0x0fffffff;
        }

        tris[ntris * 3 + 0] = indices[0] & 0x0fffffff;
        tris[ntris * 3 + 1] = indices[1] & 0x0fffffff;
        tris[ntris * 3 + 2] = indices[2] & 0x0fffffff;
        ntris++;
        return ntris;
    }
}
