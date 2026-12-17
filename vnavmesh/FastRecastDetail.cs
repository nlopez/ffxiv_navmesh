using DotRecast.Core;
using DotRecast.Core.Numerics;
using DotRecast.Recast;
using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using static DotRecast.Recast.RcConstants;

namespace Navmesh;

internal static partial class FastRecast
{
    private const int DetailMaxVerts = 127;
    private const int DetailMaxTris = 255;
    private const int DetailMaxVertsPerEdge = 32;
    private const int DetailUnsetHeight = RC_SPAN_MAX_HEIGHT;

    private struct DetailTri
    {
        public int A;  // vertex 0
        public int B;  // vertex 1
        public int C;  // vertex 2
        public int N0; // neighbor across edge (A->B), -1 if hull
        public int N1; // neighbor across edge (B->C), -1 if hull
        public int N2; // neighbor across edge (C->A), -1 if hull
        public float MinX;
        public float MaxX;
        public float MinZ;
        public float MaxZ;
    }

    private struct DetailSample
    {
        public float X;
        public float Y;
        public float Z;
        public int TriIdx;
        public float Err;
        public bool Added;
    }

    public static RcPolyMeshDetail? BuildPolyMeshDetail(
        RcContext ctx,
        RcPolyMesh mesh,
        RcCompactHeightfield chf,
        float sampleDist,
        float sampleMaxError)
    {
        if (!_directSpanLayoutOk)
            return RcMeshDetails.BuildPolyMeshDetail(ctx, mesh, chf, sampleDist, sampleMaxError);

        if (mesh.nverts == 0 || mesh.npolys == 0)
            return null;

        var dmesh = new RcPolyMeshDetail();
        int nvp = mesh.nvp;
        float cs = mesh.cs;
        float ch = mesh.ch;
        RcVec3f orig = mesh.bmin;
        int borderSize = mesh.borderSize;
        int heightSearchRadius = (int)Math.Max(1, MathF.Ceiling(mesh.maxEdgeError));

        var intPool = BuildArrayPools.Get<int>();
        var triPool = BuildArrayPools.Get<DetailTri>();
        var samplePool = BuildArrayPools.Get<DetailSample>();

        int[]? bounds = null;
        int[]? hpData = null;
        int[]? queue = null;
        int[]? vertHeightCache = null;
        int[]? vertHeightReg = null;
        DetailTri[] triWork = triPool.Rent(DetailMaxTris + 8);
        DetailSample[] sampleWork = samplePool.Rent(1024);

        try
        {
            vertHeightCache = intPool.Rent(Math.Max(1, mesh.nverts));
            vertHeightReg = intPool.Rent(Math.Max(1, mesh.nverts));
            Array.Fill(vertHeightReg, -1, 0, mesh.nverts);
            int nPolyVerts = 0;
            int maxhw = 0, maxhh = 0;
            int w = chf.width;
            int h = chf.height;
            bool needHeightPatch = false;

            for (int i = 0; i < mesh.npolys; ++i)
            {
                if (mesh.regs[i] == RC_MULTIPLE_REGS)
                {
                    needHeightPatch = true;
                    break;
                }
            }

            if (needHeightPatch)
            {
                bounds = intPool.Rent(mesh.npolys * 4);
                for (int i = 0; i < mesh.npolys; ++i)
                {
                    int p = i * nvp * 2;
                    int b = i * 4;
                    int minX = w;
                    int maxX = 0;
                    int minZ = h;
                    int maxZ = 0;

                    for (int j = 0; j < nvp; ++j)
                    {
                        int pv = mesh.polys[p + j];
                        if (pv == RC_MESH_NULL_IDX)
                            break;

                        int v = pv * 3;
                        int vx = mesh.verts[v + 0];
                        int vz = mesh.verts[v + 2];
                        if (vx < minX) minX = vx;
                        if (vx > maxX) maxX = vx;
                        if (vz < minZ) minZ = vz;
                        if (vz > maxZ) maxZ = vz;
                        nPolyVerts++;
                    }

                    minX = Math.Max(0, minX - 1);
                    maxX = Math.Min(w, maxX + 1);
                    minZ = Math.Max(0, minZ - 1);
                    maxZ = Math.Min(h, maxZ + 1);
                    bounds[b + 0] = minX;
                    bounds[b + 1] = maxX;
                    bounds[b + 2] = minZ;
                    bounds[b + 3] = maxZ;

                    if (minX < maxX && minZ < maxZ)
                    {
                        int hw = maxX - minX;
                        int hh = maxZ - minZ;
                        if (hw > maxhw) maxhw = hw;
                        if (hh > maxhh) maxhh = hh;
                    }
                }

                hpData = intPool.Rent(Math.Max(1, maxhw * maxhh));
                queue = intPool.Rent(2048 * 3);
            }
            else
            {
                nPolyVerts = mesh.npolys * 4;
            }

            dmesh.nmeshes = mesh.npolys;
            dmesh.nverts = 0;
            dmesh.ntris = 0;
            dmesh.meshes = new int[dmesh.nmeshes * 4];

            int vcap = Math.Max(16, nPolyVerts + nPolyVerts / 2);
            int tcap = Math.Max(32, vcap * 2);
            dmesh.verts = new float[vcap * 3];
            dmesh.tris = new int[tcap * 4];

            var mspans = MemoryMarshal.Cast<RcCompactSpan, MutableCompactSpan>(chf.spans.AsSpan(0, chf.spanCount));
            Span<float> poly = stackalloc float[nvp * 3];
            Span<int> polyVerts = stackalloc int[nvp];
            Span<float> verts = stackalloc float[DetailMaxVerts * 3];
            Span<int> trisOut = stackalloc int[DetailMaxTris * 4];

            for (int i = 0; i < mesh.npolys; ++i)
            {
                int p = i * nvp * 2;
                int npoly = 0;
                for (int j = 0; j < nvp; ++j)
                {
                    int pv = mesh.polys[p + j];
                    if (pv == RC_MESH_NULL_IDX)
                        break;

                    polyVerts[npoly] = pv;
                    int v = pv * 3;
                    poly[npoly * 3 + 0] = mesh.verts[v + 0] * cs;
                    poly[npoly * 3 + 1] = mesh.verts[v + 1] * ch;
                    poly[npoly * 3 + 2] = mesh.verts[v + 2] * cs;
                    npoly++;
                }

                int reg = mesh.regs[i];
                bool usePatch = reg == RC_MULTIPLE_REGS;
                int hpXmin = 0, hpYmin = 0, hpWidth = 0, hpHeight = 0;
                if (usePatch)
                {
                    int b = i * 4;
                    hpXmin = bounds![b + 0];
                    hpYmin = bounds[b + 2];
                    hpWidth = bounds[b + 1] - hpXmin;
                    hpHeight = bounds[b + 3] - hpYmin;
                    GetHeightDataFast(
                        ctx, chf, mspans, mesh.polys, p, npoly, mesh.verts, borderSize,
                        hpXmin, hpYmin, hpWidth, hpHeight, hpData!, reg, ref queue!, intPool);
                }

                BuildPolyDetailFast(
                    poly, polyVerts, npoly, sampleDist, sampleMaxError, heightSearchRadius,
                    cs, ch, hpXmin, hpYmin, hpWidth, hpHeight, usePatch ? hpData : null,
                    chf, mspans, borderSize, reg, vertHeightCache, vertHeightReg,
                    verts, out int nverts, trisOut, out int ntris,
                    ref triWork, triPool, ref sampleWork, samplePool);

                for (int j = 0; j < nverts; ++j)
                {
                    int vj = j * 3;
                    verts[vj + 0] += orig.X;
                    verts[vj + 1] += orig.Y + ch;
                    verts[vj + 2] += orig.Z;
                }

                int dm = i * 4;
                dmesh.meshes[dm + 0] = dmesh.nverts;
                dmesh.meshes[dm + 1] = nverts;
                dmesh.meshes[dm + 2] = dmesh.ntris;
                dmesh.meshes[dm + 3] = ntris;

                if (dmesh.nverts + nverts > vcap)
                {
                    vcap = Math.Max(vcap * 2, dmesh.nverts + nverts + 256);
                    var newv = new float[vcap * 3];
                    Array.Copy(dmesh.verts, 0, newv, 0, dmesh.nverts * 3);
                    dmesh.verts = newv;
                }

                verts.Slice(0, nverts * 3).CopyTo(dmesh.verts.AsSpan(dmesh.nverts * 3));
                dmesh.nverts += nverts;

                if (dmesh.ntris + ntris > tcap)
                {
                    tcap = Math.Max(tcap * 2, dmesh.ntris + ntris + 256);
                    var newt = new int[tcap * 4];
                    Array.Copy(dmesh.tris, 0, newt, 0, dmesh.ntris * 4);
                    dmesh.tris = newt;
                }

                trisOut.Slice(0, ntris * 4).CopyTo(dmesh.tris.AsSpan(dmesh.ntris * 4));
                dmesh.ntris += ntris;
            }

            return dmesh;
        }
        finally
        {
            samplePool.Return(sampleWork);
            triPool.Return(triWork);
            if (vertHeightReg != null)
                intPool.Return(vertHeightReg);
            if (vertHeightCache != null)
                intPool.Return(vertHeightCache);
            if (queue != null)
                intPool.Return(queue);
            if (hpData != null)
                intPool.Return(hpData);
            if (bounds != null)
                intPool.Return(bounds);
        }
    }

    private static void GetHeightDataFast(
        RcContext ctx,
        RcCompactHeightfield chf,
        Span<MutableCompactSpan> mspans,
        int[] meshpolys,
        int poly,
        int npoly,
        int[] verts,
        int bs,
        int hpXmin,
        int hpYmin,
        int hpWidth,
        int hpHeight,
        int[] hpData,
        int region,
        ref int[] queue,
        System.Buffers.ArrayPool<int> intPool)
    {
        int hpLen = hpWidth * hpHeight;
        if (hpLen <= 0)
            return;

        Array.Fill(hpData, DetailUnsetHeight, 0, hpLen);
        int w = chf.width;
        int qCount = 0; // number of ints in queue (multiples of 3)
        bool empty = true;

        if (region != RC_MULTIPLE_REGS)
        {
            for (int hy = 0; hy < hpHeight; hy++)
            {
                int y = hpYmin + hy + bs;
                int rowBase = y * w;
                int hpRow = hy * hpWidth;
                for (int hx = 0; hx < hpWidth; hx++)
                {
                    int x = hpXmin + hx + bs;
                    ref RcCompactCell c = ref chf.cells[x + rowBase];
                    for (int i = c.index, ni = c.index + c.count; i < ni; ++i)
                    {
                        ref var s = ref mspans[i];
                        if (s.reg != region)
                            continue;

                        hpData[hpRow + hx] = s.y;
                        empty = false;

                        bool border = false;
                        int c0 = GetCon(in s, 0);
                        if (c0 != RC_NOT_CONNECTED && mspans[chf.cells[(x - 1) + rowBase].index + c0].reg != region)
                            border = true;
                        else
                        {
                            int c1 = GetCon(in s, 1);
                            if (c1 != RC_NOT_CONNECTED && mspans[chf.cells[x + rowBase + w].index + c1].reg != region)
                                border = true;
                            else
                            {
                                int c2 = GetCon(in s, 2);
                                if (c2 != RC_NOT_CONNECTED && mspans[chf.cells[(x + 1) + rowBase].index + c2].reg != region)
                                    border = true;
                                else
                                {
                                    int c3 = GetCon(in s, 3);
                                    if (c3 != RC_NOT_CONNECTED && mspans[chf.cells[x + rowBase - w].index + c3].reg != region)
                                        border = true;
                                }
                            }
                        }

                        if (border)
                            PushQueue3(ref queue, ref qCount, intPool, x, y, i);
                        break;
                    }
                }
            }
        }

        if (empty)
        {
            SeedArrayWithPolyCenterFast(
                ctx, chf, mspans, meshpolys, poly, npoly, verts, bs,
                hpXmin, hpYmin, hpWidth, hpHeight, hpData, ref queue, ref qCount, intPool);
        }

        int head = 0;
        while (head < qCount)
        {
            int cx = queue[head];
            int cy = queue[head + 1];
            int ci = queue[head + 2];
            head += 3;

            ref var cs = ref mspans[ci];
            int baseCell = cx + cy * w;

            // dir 0 (-1, 0)
            int con0 = GetCon(in cs, 0);
            if (con0 != RC_NOT_CONNECTED)
            {
                int ax = cx - 1;
                int hx = ax - hpXmin - bs;
                int hy = cy - hpYmin - bs;
                if ((uint)hx < (uint)hpWidth && (uint)hy < (uint)hpHeight)
                {
                    int hpIdx = hx + hy * hpWidth;
                    if (hpData[hpIdx] == DetailUnsetHeight)
                    {
                        int ai = chf.cells[baseCell - 1].index + con0;
                        hpData[hpIdx] = mspans[ai].y;
                        PushQueue3(ref queue, ref qCount, intPool, ax, cy, ai);
                    }
                }
            }

            // dir 1 (0, +1)
            int con1 = GetCon(in cs, 1);
            if (con1 != RC_NOT_CONNECTED)
            {
                int ay = cy + 1;
                int hx = cx - hpXmin - bs;
                int hy = ay - hpYmin - bs;
                if ((uint)hx < (uint)hpWidth && (uint)hy < (uint)hpHeight)
                {
                    int hpIdx = hx + hy * hpWidth;
                    if (hpData[hpIdx] == DetailUnsetHeight)
                    {
                        int ai = chf.cells[baseCell + w].index + con1;
                        hpData[hpIdx] = mspans[ai].y;
                        PushQueue3(ref queue, ref qCount, intPool, cx, ay, ai);
                    }
                }
            }

            // dir 2 (+1, 0)
            int con2 = GetCon(in cs, 2);
            if (con2 != RC_NOT_CONNECTED)
            {
                int ax = cx + 1;
                int hx = ax - hpXmin - bs;
                int hy = cy - hpYmin - bs;
                if ((uint)hx < (uint)hpWidth && (uint)hy < (uint)hpHeight)
                {
                    int hpIdx = hx + hy * hpWidth;
                    if (hpData[hpIdx] == DetailUnsetHeight)
                    {
                        int ai = chf.cells[baseCell + 1].index + con2;
                        hpData[hpIdx] = mspans[ai].y;
                        PushQueue3(ref queue, ref qCount, intPool, ax, cy, ai);
                    }
                }
            }

            // dir 3 (0, -1)
            int con3 = GetCon(in cs, 3);
            if (con3 != RC_NOT_CONNECTED)
            {
                int ay = cy - 1;
                int hx = cx - hpXmin - bs;
                int hy = ay - hpYmin - bs;
                if ((uint)hx < (uint)hpWidth && (uint)hy < (uint)hpHeight)
                {
                    int hpIdx = hx + hy * hpWidth;
                    if (hpData[hpIdx] == DetailUnsetHeight)
                    {
                        int ai = chf.cells[baseCell - w].index + con3;
                        hpData[hpIdx] = mspans[ai].y;
                        PushQueue3(ref queue, ref qCount, intPool, cx, ay, ai);
                    }
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void PushQueue3(ref int[] queue, ref int qCount, System.Buffers.ArrayPool<int> intPool, int v1, int v2, int v3)
    {
        if (qCount + 3 > queue.Length)
        {
            var next = intPool.Rent(queue.Length * 2);
            Array.Copy(queue, 0, next, 0, qCount);
            intPool.Return(queue);
            queue = next;
        }
        queue[qCount++] = v1;
        queue[qCount++] = v2;
        queue[qCount++] = v3;
    }

    private static void SeedArrayWithPolyCenterFast(
        RcContext ctx,
        RcCompactHeightfield chf,
        Span<MutableCompactSpan> mspans,
        int[] meshpoly,
        int poly,
        int npoly,
        int[] verts,
        int bs,
        int hpXmin,
        int hpYmin,
        int hpWidth,
        int hpHeight,
        int[] hpData,
        ref int[] queue,
        ref int qCount,
        System.Buffers.ArrayPool<int> intPool)
    {
        ReadOnlySpan<int> offset = [0, 0, -1, -1, 0, -1, 1, -1, 1, 0, 1, 1, 0, 1, -1, 1, -1, 0];

        int startCellX = 0, startCellY = 0, startSpanIndex = -1;
        int dmin = DetailUnsetHeight;
        int w = chf.width;

        for (int j = 0; j < npoly && dmin > 0; ++j)
        {
            int pv = meshpoly[poly + j] * 3;
            int vx = verts[pv + 0];
            int vy = verts[pv + 1];
            int vz = verts[pv + 2];

            for (int k = 0; k < 9 && dmin > 0; ++k)
            {
                int ax = vx + offset[k * 2];
                int az = vz + offset[k * 2 + 1];
                if (ax < hpXmin || ax >= hpXmin + hpWidth || az < hpYmin || az >= hpYmin + hpHeight)
                    continue;

                ref RcCompactCell c = ref chf.cells[(ax + bs) + (az + bs) * w];
                for (int i = c.index, ni = c.index + c.count; i < ni && dmin > 0; ++i)
                {
                    int d = Math.Abs(vy - mspans[i].y);
                    if (d < dmin)
                    {
                        startCellX = ax;
                        startCellY = az;
                        startSpanIndex = i;
                        dmin = d;
                    }
                }
            }
        }

        if (startSpanIndex < 0)
            return;

        int pcx = 0, pcy = 0;
        for (int j = 0; j < npoly; ++j)
        {
            int pv = meshpoly[poly + j] * 3;
            pcx += verts[pv + 0];
            pcy += verts[pv + 2];
        }
        pcx /= npoly;
        pcy /= npoly;

        qCount = 0;
        PushQueue3(ref queue, ref qCount, intPool, startCellX, startCellY, startSpanIndex);
        Span<int> dirs = [0, 1, 2, 3];
        Array.Clear(hpData, 0, hpWidth * hpHeight);

        int cx = -1, cy = -1, ci = -1;
        while (true)
        {
            if (qCount < 3)
            {
                ctx.Warn("Walk towards polygon center failed to reach center");
                break;
            }

            ci = queue[--qCount];
            cy = queue[--qCount];
            cx = queue[--qCount];

            if (cx == pcx && cy == pcy)
                break;

            int directDir = cx == pcx
                ? RcCommons.GetDirForOffset(0, pcy > cy ? 1 : -1)
                : RcCommons.GetDirForOffset(pcx > cx ? 1 : -1, 0);

            (dirs[3], dirs[directDir]) = (dirs[directDir], dirs[3]);
            ref var cs = ref mspans[ci];

            for (int i = 0; i < 4; ++i)
            {
                int dir = dirs[i];
                int con = GetCon(in cs, dir);
                if (con == RC_NOT_CONNECTED)
                    continue;

                int newX = cx + RcCommons.GetDirOffsetX(dir);
                int newY = cy + RcCommons.GetDirOffsetY(dir);
                int hpx = newX - hpXmin;
                int hpy = newY - hpYmin;
                if ((uint)hpx >= (uint)hpWidth || (uint)hpy >= (uint)hpHeight)
                    continue;

                int hpIdx = hpx + hpy * hpWidth;
                if (hpData[hpIdx] != 0)
                    continue;

                hpData[hpIdx] = 1;
                PushQueue3(ref queue, ref qCount, intPool, newX, newY, chf.cells[(newX + bs) + (newY + bs) * w].index + con);
            }

            (dirs[3], dirs[directDir]) = (dirs[directDir], dirs[3]);
        }

        qCount = 0;
        PushQueue3(ref queue, ref qCount, intPool, cx + bs, cy + bs, ci);
        Array.Fill(hpData, DetailUnsetHeight, 0, hpWidth * hpHeight);
        hpData[(cx - hpXmin) + (cy - hpYmin) * hpWidth] = mspans[ci].y;
    }

    private static void BuildPolyDetailFast(
        ReadOnlySpan<float> polyIn,
        ReadOnlySpan<int> polyVerts,
        int nin,
        float sampleDist,
        float sampleMaxError,
        int heightSearchRadius,
        float cs,
        float ch,
        int hpXmin,
        int hpYmin,
        int hpWidth,
        int hpHeight,
        int[]? hpData,
        RcCompactHeightfield chf,
        ReadOnlySpan<MutableCompactSpan> mspans,
        int bs,
        int region,
        int[] vertHeightCache,
        int[] vertHeightReg,
        Span<float> verts,
        out int nverts,
        Span<int> trisOut,
        out int ntrisOut,
        ref DetailTri[] triWork,
        System.Buffers.ArrayPool<DetailTri> triPool,
        ref DetailSample[] sampleWork,
        System.Buffers.ArrayPool<DetailSample> samplePool)
    {
        Span<float> edge = stackalloc float[(DetailMaxVertsPerEdge + 1) * 3];
        Span<int> hull = stackalloc int[DetailMaxVerts];
        Span<int> idx = stackalloc int[DetailMaxVertsPerEdge];
        int nhull = 0;
        nverts = nin;
        polyIn.Slice(0, nin * 3).CopyTo(verts);

        float ics = 1.0f / cs;
        float minExtent = PolyMinExtentFast(verts, nverts);

        if (sampleDist > 0)
        {
            for (int i = 0, j = nin - 1; i < nin; j = i++)
            {
                int vj = j * 3;
                int vi = i * 3;
                bool swapped = false;
                if (MathF.Abs(polyIn[vj] - polyIn[vi]) < 1e-6f)
                {
                    if (polyIn[vj + 2] > polyIn[vi + 2])
                    {
                        (vi, vj) = (vj, vi);
                        swapped = true;
                    }
                }
                else
                {
                    if (polyIn[vj] > polyIn[vi])
                    {
                        (vi, vj) = (vj, vi);
                        swapped = true;
                    }
                }

                float dx = polyIn[vi + 0] - polyIn[vj + 0];
                float dy = polyIn[vi + 1] - polyIn[vj + 1];
                float dz = polyIn[vi + 2] - polyIn[vj + 2];
                float d = MathF.Sqrt(dx * dx + dz * dz);
                int nn = 1 + (int)MathF.Floor(d / sampleDist);
                if (nn >= DetailMaxVertsPerEdge)
                    nn = DetailMaxVertsPerEdge - 1;
                if (nverts + nn >= DetailMaxVerts)
                    nn = DetailMaxVerts - 1 - nverts;

                if (nn <= 0)
                {
                    hull[nhull++] = j;
                    continue;
                }

                int vStart = swapped ? polyVerts[i] : polyVerts[j];
                int vEnd = swapped ? polyVerts[j] : polyVerts[i];
                for (int k = 0; k <= nn; ++k)
                {
                    float u = (float)k / nn;
                    int pos = k * 3;
                    float ex = polyIn[vj + 0] + dx * u;
                    float ey = polyIn[vj + 1] + dy * u;
                    float ez = polyIn[vj + 2] + dz * u;
                    edge[pos + 0] = ex;
                    edge[pos + 2] = ez;
                    int eh;
                    if (hpData != null)
                    {
                        eh = GetHeightFast(ex, ey, ez, ics, ch, heightSearchRadius, hpXmin, hpYmin, hpWidth, hpHeight, hpData);
                    }
                    else if (k == 0)
                    {
                        if (vertHeightReg[vStart] == region)
                        {
                            eh = vertHeightCache[vStart];
                        }
                        else
                        {
                            eh = GetHeightDirect(ex, ey, ez, ics, ch, heightSearchRadius, chf, mspans, bs, region);
                            vertHeightReg[vStart] = region;
                            vertHeightCache[vStart] = eh;
                        }
                    }
                    else if (k == nn)
                    {
                        if (vertHeightReg[vEnd] == region)
                        {
                            eh = vertHeightCache[vEnd];
                        }
                        else
                        {
                            eh = GetHeightDirect(ex, ey, ez, ics, ch, heightSearchRadius, chf, mspans, bs, region);
                            vertHeightReg[vEnd] = region;
                            vertHeightCache[vEnd] = eh;
                        }
                    }
                    else
                    {
                        eh = GetHeightDirect(ex, ey, ez, ics, ch, heightSearchRadius, chf, mspans, bs, region);
                    }
                    edge[pos + 1] = eh * ch;
                }

                idx[0] = 0;
                idx[1] = nn;
                int nidx = 2;
                float maxErrSq = sampleMaxError * sampleMaxError;
                for (int k = 0; k < nidx - 1;)
                {
                    int a = idx[k];
                    int b = idx[k + 1];
                    int va = a * 3;
                    int vb = b * 3;
                    float maxd = 0;
                    int maxi = -1;
                    for (int m = a + 1; m < b; ++m)
                    {
                        float dev = DistancePtSegFast(edge, m * 3, va, vb);
                        if (dev > maxd)
                        {
                            maxd = dev;
                            maxi = m;
                        }
                    }

                    if (maxi != -1 && maxd > maxErrSq)
                    {
                        for (int m = nidx; m > k; --m)
                            idx[m] = idx[m - 1];
                        idx[k + 1] = maxi;
                        nidx++;
                    }
                    else
                    {
                        ++k;
                    }
                }

                hull[nhull++] = j;
                if (swapped)
                {
                    for (int k = nidx - 2; k > 0; --k)
                    {
                        int src = idx[k] * 3;
                        int dst = nverts * 3;
                        verts[dst + 0] = edge[src + 0];
                        verts[dst + 1] = edge[src + 1];
                        verts[dst + 2] = edge[src + 2];
                        hull[nhull++] = nverts++;
                    }
                }
                else
                {
                    for (int k = 1; k < nidx - 1; ++k)
                    {
                        int src = idx[k] * 3;
                        int dst = nverts * 3;
                        verts[dst + 0] = edge[src + 0];
                        verts[dst + 1] = edge[src + 1];
                        verts[dst + 2] = edge[src + 2];
                        hull[nhull++] = nverts++;
                    }
                }
            }
        }

        int nTris = TriangulateHullFast(verts, nhull, hull, nin, ref triWork, triPool);
        if (minExtent < sampleDist * 2 || sampleDist <= 0 || nTris == 0)
        {
            EmitDetailTris(triWork, nTris, nhull, hull, trisOut, out ntrisOut);
            return;
        }

        // Gather interior samples via exact convex half-plane scanline clipping
        float bminX = polyIn[0], bminY = polyIn[1], bminZ = polyIn[2];
        float bmaxX = bminX, bmaxY = bminY, bmaxZ = bminZ;
        float cx = bminX, cz = bminZ;
        for (int i = 1; i < nin; ++i)
        {
            float px = polyIn[i * 3 + 0];
            float py = polyIn[i * 3 + 1];
            float pz = polyIn[i * 3 + 2];
            cx += px;
            cz += pz;
            if (px < bminX) bminX = px;
            if (py < bminY) bminY = py;
            if (pz < bminZ) bminZ = pz;
            if (px > bmaxX) bmaxX = px;
            if (py > bmaxY) bmaxY = py;
            if (pz > bmaxZ) bmaxZ = pz;
        }
        cx /= nin;
        cz /= nin;

        int x0 = (int)MathF.Floor(bminX / sampleDist);
        int x1 = (int)MathF.Ceiling(bmaxX / sampleDist);
        int z0 = (int)MathF.Floor(bminZ / sampleDist);
        int z1 = (int)MathF.Ceiling(bmaxZ / sampleDist);

        float midY = (bmaxY + bminY) * 0.5f;
        float inset = MathF.Sqrt(sampleDist * 0.5f);
        float jitterScale = cs * 0.1f;
        int nsamples = 0;

        Span<float> edgeNx = stackalloc float[nin];
        Span<float> edgeNz = stackalloc float[nin];
        Span<float> edgeD = stackalloc float[nin];
        int nPlanes = 0;
        for (int e = 0, prev = nin - 1; e < nin; prev = e++)
        {
            float ax = polyIn[prev * 3 + 0];
            float az = polyIn[prev * 3 + 2];
            float ex = polyIn[e * 3 + 0] - ax;
            float ez = polyIn[e * 3 + 2] - az;
            float lenSq = ex * ex + ez * ez;
            if (lenSq < 1e-12f)
                continue;
            float invLen = 1f / MathF.Sqrt(lenSq);
            float nx = -ez * invLen;
            float nz = ex * invLen;
            if (nx * (cx - ax) + nz * (cz - az) < 0f)
            {
                nx = -nx;
                nz = -nz;
            }
            edgeNx[nPlanes] = nx;
            edgeNz[nPlanes] = nz;
            edgeD[nPlanes] = -(nx * ax + nz * az);
            nPlanes++;
        }

        if (nPlanes >= 3)
        {
            float invSampleDist = 1f / sampleDist;
            for (int z = z0; z < z1; ++z)
            {
                float ptZ = z * sampleDist;
                float rowMinX = x0 * sampleDist;
                float rowMaxX = (x1 - 1) * sampleDist;
                bool emptyRow = false;

                for (int e = 0; e < nPlanes; ++e)
                {
                    float nx = edgeNx[e];
                    float rhs = inset - edgeD[e] - edgeNz[e] * ptZ;
                    if (MathF.Abs(nx) < 1e-6f)
                    {
                        if (rhs > 0f)
                        {
                            emptyRow = true;
                            break;
                        }
                    }
                    else if (nx > 0f)
                    {
                        float lx = rhs / nx;
                        if (lx > rowMinX) rowMinX = lx;
                    }
                    else
                    {
                        float rx = rhs / nx;
                        if (rx < rowMaxX) rowMaxX = rx;
                    }

                    if (rowMinX > rowMaxX)
                    {
                        emptyRow = true;
                        break;
                    }
                }

                if (emptyRow)
                    continue;

                int ixStart = Math.Max(x0, (int)MathF.Ceiling(rowMinX * invSampleDist));
                int ixEnd = Math.Min(x1 - 1, (int)MathF.Floor(rowMaxX * invSampleDist));
                for (int x = ixStart; x <= ixEnd; ++x)
                {
                    float ptX = x * sampleDist;
                    if (nsamples >= sampleWork.Length)
                    {
                        var next = samplePool.Rent(sampleWork.Length * 2);
                        Array.Copy(sampleWork, 0, next, 0, nsamples);
                        samplePool.Return(sampleWork);
                        sampleWork = next;
                    }

                    int hVal = hpData != null
                        ? GetHeightFast(ptX, midY, ptZ, ics, ch, heightSearchRadius, hpXmin, hpYmin, hpWidth, hpHeight, hpData)
                        : GetHeightDirect(ptX, midY, ptZ, ics, ch, heightSearchRadius, chf, mspans, bs, region);
                    float jx = (((unchecked((uint)nsamples * 0x8da6b343u) & 0xffffu) / 65535.0f) * 2.0f) - 1.0f;
                    float jy = (((unchecked((uint)nsamples * 0xd8163841u) & 0xffffu) / 65535.0f) * 2.0f) - 1.0f;

                    sampleWork[nsamples] = new DetailSample
                    {
                        X = ptX + jx * jitterScale,
                        Y = hVal * ch,
                        Z = ptZ + jy * jitterScale,
                        TriIdx = -1,
                        Err = -1f,
                        Added = false,
                    };
                    nsamples++;
                }
            }
        }

        if (nsamples > 0)
        {
            // Determine polygon winding sign from initial hull triangles
            float orientSum = 0f;
            for (int t = 0; t < nTris; ++t)
                orientSum += Vcross2(verts, triWork[t].A * 3, triWork[t].B * 3, triWork[t].C * 3);
            float orientSign = orientSum >= 0f ? 1f : -1f;

            for (int t = 0; t < nTris; ++t)
                InitTriBounds(ref triWork[t], verts);

            int besti = -1;
            float bestd = 0f;
            for (int s = 0; s < nsamples; ++s)
            {
                ref var smp = ref sampleWork[s];
                FindContainingTri(smp.X, smp.Y, smp.Z, verts, triWork, 0, nTris, out int ti, out float err);
                smp.TriIdx = ti;
                smp.Err = err;
                if (ti >= 0 && err > bestd)
                {
                    bestd = err;
                    besti = s;
                }
            }

            Span<int> flipTri = stackalloc int[256];
            Span<int> flipEdge = stackalloc int[256];
            Span<int> touchedStamp = stackalloc int[DetailMaxTris + 8];
            touchedStamp.Clear();
            Span<int> modTris = stackalloc int[DetailMaxTris + 8];
            bool hullFlipped = false;
            int curStamp = 0;

            for (int iter = 0; iter < nsamples && besti >= 0 && bestd > sampleMaxError && nverts < DetailMaxVerts && nTris + 2 <= DetailMaxTris; ++iter)
            {
                // Lazily legalize initial hull chords into Delaunay triangulation on first interior point insertion
                if (!hullFlipped && nTris > 1)
                {
                    hullFlipped = true;
                    int flipTop = 0;
                    for (int t = 1; t < nTris && flipTop < flipTri.Length; ++t)
                    {
                        flipTri[flipTop] = t;
                        flipEdge[flipTop] = 2;
                        flipTop++;
                    }
                    curStamp++;
                    int hullModCount = 0;
                    LegalizeEdges(triWork, verts, orientSign, flipTri, flipEdge, ref flipTop, touchedStamp, curStamp, modTris, ref hullModCount);
                    if (hullModCount > 0)
                    {
                        besti = -1;
                        bestd = 0f;
                        for (int s = 0; s < nsamples; ++s)
                        {
                            ref var smp = ref sampleWork[s];
                            if (smp.Added)
                                continue;
                            if (smp.TriIdx >= 0 && touchedStamp[smp.TriIdx] == curStamp)
                            {
                                FindContainingTriList(smp.X, smp.Y, smp.Z, verts, triWork, modTris, hullModCount, out int ti, out float err);
                                if (ti < 0)
                                    FindContainingTri(smp.X, smp.Y, smp.Z, verts, triWork, 0, nTris, out ti, out err);
                                smp.TriIdx = ti;
                                smp.Err = err;
                            }
                            if (smp.TriIdx >= 0 && smp.Err > bestd)
                            {
                                bestd = smp.Err;
                                besti = s;
                            }
                        }
                        if (besti < 0 || bestd <= sampleMaxError)
                            break;
                    }
                }

                ref var bestSmp = ref sampleWork[besti];
                bestSmp.Added = true;

                int containingTri = bestSmp.TriIdx;
                if (containingTri < 0 || containingTri >= nTris)
                {
                    besti = -1;
                    bestd = 0f;
                    for (int s = 0; s < nsamples; ++s)
                    {
                        if (!sampleWork[s].Added && sampleWork[s].TriIdx >= 0 && sampleWork[s].Err > bestd)
                        {
                            bestd = sampleWork[s].Err;
                            besti = s;
                        }
                    }
                    continue;
                }

                int newVert = nverts;
                int nv3 = newVert * 3;
                verts[nv3 + 0] = bestSmp.X;
                verts[nv3 + 1] = bestSmp.Y;
                verts[nv3 + 2] = bestSmp.Z;

                ref var tri0 = ref triWork[containingTri];
                int oldA = tri0.A, oldB = tri0.B, oldC = tri0.C;
                int oldN0 = tri0.N0, oldN1 = tri0.N1, oldN2 = tri0.N2;

                float c0 = Vcross2(verts, oldA * 3, oldB * 3, nv3) * orientSign;
                float c1 = Vcross2(verts, oldB * 3, oldC * 3, nv3) * orientSign;
                float c2 = Vcross2(verts, oldC * 3, oldA * 3, nv3) * orientSign;

                curStamp++;
                int modCount = 0;
                int stackTop = 0;
                bool inserted = false;

                if (c0 > 1e-6f && c1 > 1e-6f && c2 > 1e-6f)
                {
                    // 1-to-3 split
                    int t1 = nTris++;
                    int t2 = nTris++;
                    if (oldN1 >= 0) ReplaceTriNeighbor(ref triWork[oldN1], containingTri, t1);
                    if (oldN2 >= 0) ReplaceTriNeighbor(ref triWork[oldN2], containingTri, t2);

                    triWork[containingTri] = new DetailTri { A = oldA, B = oldB, C = newVert, N0 = oldN0, N1 = t1, N2 = t2 };
                    triWork[t1] = new DetailTri { A = oldB, B = oldC, C = newVert, N0 = oldN1, N1 = t2, N2 = containingTri };
                    triWork[t2] = new DetailTri { A = oldC, B = oldA, C = newVert, N0 = oldN2, N1 = containingTri, N2 = t1 };
                    InitTriBounds(ref triWork[containingTri], verts);
                    InitTriBounds(ref triWork[t1], verts);
                    InitTriBounds(ref triWork[t2], verts);

                    MarkModifiedTri(containingTri, touchedStamp, curStamp, modTris, ref modCount);
                    MarkModifiedTri(t1, touchedStamp, curStamp, modTris, ref modCount);
                    MarkModifiedTri(t2, touchedStamp, curStamp, modTris, ref modCount);

                    if (oldN0 >= 0) { flipTri[stackTop] = containingTri; flipEdge[stackTop] = 0; stackTop++; }
                    if (oldN1 >= 0) { flipTri[stackTop] = t1; flipEdge[stackTop] = 0; stackTop++; }
                    if (oldN2 >= 0) { flipTri[stackTop] = t2; flipEdge[stackTop] = 0; stackTop++; }
                    inserted = true;
                }
                else
                {
                    // Pick edge with minimum signed area for potential 2-to-4 edge split
                    int eSplit = 0;
                    if (c1 < c0) eSplit = 1;
                    if (c2 < (eSplit == 0 ? c0 : c1)) eSplit = 2;

                    int u, v, p, tN_vp, tN_pu;
                    if (eSplit == 0) { u = oldA; v = oldB; p = oldC; tN_vp = oldN1; tN_pu = oldN2; }
                    else if (eSplit == 1) { u = oldB; v = oldC; p = oldA; tN_vp = oldN2; tN_pu = oldN0; }
                    else { u = oldC; v = oldA; p = oldB; tN_vp = oldN0; tN_pu = oldN1; }

                    int nb = GetTriNeighbor(in tri0, eSplit);
                    if (nb >= 0 && ExtractNeighborInfo(in triWork[nb], containingTri, v, u, out int q, out int nbN_uq, out int nbN_qv))
                    {
                        if (Vcross2(verts, p * 3, u * 3, nv3) * orientSign > 1e-7f &&
                            Vcross2(verts, p * 3, nv3, v * 3) * orientSign > 1e-7f &&
                            Vcross2(verts, q * 3, v * 3, nv3) * orientSign > 1e-7f &&
                            Vcross2(verts, q * 3, nv3, u * 3) * orientSign > 1e-7f)
                        {
                            int t1 = nTris++;
                            int t2 = nTris++;
                            if (tN_vp >= 0) ReplaceTriNeighbor(ref triWork[tN_vp], containingTri, t1);
                            if (nbN_uq >= 0) ReplaceTriNeighbor(ref triWork[nbN_uq], nb, t2);

                            triWork[containingTri] = new DetailTri { A = p, B = u, C = newVert, N0 = tN_pu, N1 = t2, N2 = t1 };
                            triWork[t1] = new DetailTri { A = p, B = newVert, C = v, N0 = containingTri, N1 = nb, N2 = tN_vp };
                            triWork[nb] = new DetailTri { A = q, B = v, C = newVert, N0 = nbN_qv, N1 = t1, N2 = t2 };
                            triWork[t2] = new DetailTri { A = q, B = newVert, C = u, N0 = nb, N1 = containingTri, N2 = nbN_uq };

                            InitTriBounds(ref triWork[containingTri], verts);
                            InitTriBounds(ref triWork[t1], verts);
                            InitTriBounds(ref triWork[nb], verts);
                            InitTriBounds(ref triWork[t2], verts);

                            MarkModifiedTri(containingTri, touchedStamp, curStamp, modTris, ref modCount);
                            MarkModifiedTri(t1, touchedStamp, curStamp, modTris, ref modCount);
                            MarkModifiedTri(nb, touchedStamp, curStamp, modTris, ref modCount);
                            MarkModifiedTri(t2, touchedStamp, curStamp, modTris, ref modCount);

                            if (tN_pu >= 0) { flipTri[stackTop] = containingTri; flipEdge[stackTop] = 0; stackTop++; }
                            if (tN_vp >= 0) { flipTri[stackTop] = t1; flipEdge[stackTop] = 2; stackTop++; }
                            if (nbN_qv >= 0) { flipTri[stackTop] = nb; flipEdge[stackTop] = 0; stackTop++; }
                            if (nbN_uq >= 0) { flipTri[stackTop] = t2; flipEdge[stackTop] = 2; stackTop++; }
                            inserted = true;
                        }
                    }
                }

                if (!inserted)
                {
                    besti = -1;
                    bestd = 0f;
                    for (int s = 0; s < nsamples; ++s)
                    {
                        if (!sampleWork[s].Added && sampleWork[s].TriIdx >= 0 && sampleWork[s].Err > bestd)
                        {
                            bestd = sampleWork[s].Err;
                            besti = s;
                        }
                    }
                    continue;
                }

                nverts++;
                LegalizeEdges(triWork, verts, orientSign, flipTri, flipEdge, ref stackTop, touchedStamp, curStamp, modTris, ref modCount);

                // Incrementally update only samples whose triangle was modified, and find next worst sample
                besti = -1;
                bestd = 0f;
                for (int s = 0; s < nsamples; ++s)
                {
                    ref var smp = ref sampleWork[s];
                    if (smp.Added)
                        continue;

                    if (smp.TriIdx >= 0 && smp.TriIdx < touchedStamp.Length && touchedStamp[smp.TriIdx] == curStamp)
                    {
                        FindContainingTriList(smp.X, smp.Y, smp.Z, verts, triWork, modTris, modCount, out int ti, out float err);
                        if (ti < 0)
                            FindContainingTri(smp.X, smp.Y, smp.Z, verts, triWork, 0, nTris, out ti, out err);
                        smp.TriIdx = ti;
                        smp.Err = err;
                    }

                    if (smp.TriIdx >= 0 && smp.Err > bestd)
                    {
                        bestd = smp.Err;
                        besti = s;
                    }
                }
            }
        }

        EmitDetailTris(triWork, nTris, nhull, hull, trisOut, out ntrisOut);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int GetTriNeighbor(in DetailTri t, int edge) => edge switch
    {
        0 => t.N0,
        1 => t.N1,
        _ => t.N2,
    };

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void SetTriNeighbor(ref DetailTri t, int edge, int nb)
    {
        if (edge == 0) t.N0 = nb;
        else if (edge == 1) t.N1 = nb;
        else t.N2 = nb;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ReplaceTriNeighbor(ref DetailTri t, int oldNb, int newNb)
    {
        if (t.N0 == oldNb) t.N0 = newNb;
        else if (t.N1 == oldNb) t.N1 = newNb;
        else if (t.N2 == oldNb) t.N2 = newNb;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void MarkModifiedTri(int triIdx, Span<int> touchedStamp, int curStamp, Span<int> modTris, ref int modCount)
    {
        if ((uint)triIdx < (uint)touchedStamp.Length && touchedStamp[triIdx] != curStamp)
        {
            touchedStamp[triIdx] = curStamp;
            if (modCount < modTris.Length)
                modTris[modCount++] = triIdx;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool ExtractNeighborInfo(in DetailTri nb, int tIdx, int v, int u, out int q, out int nbN_uq, out int nbN_qv)
    {
        if (nb.N0 == tIdx && nb.A == v && nb.B == u)
        {
            q = nb.C;
            nbN_uq = nb.N1;
            nbN_qv = nb.N2;
            return true;
        }
        if (nb.N1 == tIdx && nb.B == v && nb.C == u)
        {
            q = nb.A;
            nbN_uq = nb.N2;
            nbN_qv = nb.N0;
            return true;
        }
        if (nb.N2 == tIdx && nb.C == v && nb.A == u)
        {
            q = nb.B;
            nbN_uq = nb.N0;
            nbN_qv = nb.N1;
            return true;
        }
        q = -1;
        nbN_uq = -1;
        nbN_qv = -1;
        return false;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool InCircle2D(ReadOnlySpan<float> verts, int p, int u, int v, int q, float orientSign)
    {
        double qx = verts[q * 3], qz = verts[q * 3 + 2];
        double ax = verts[p * 3] - qx, az = verts[p * 3 + 2] - qz;
        double bx = verts[u * 3] - qx, bz = verts[u * 3 + 2] - qz;
        double cx = verts[v * 3] - qx, cz = verts[v * 3 + 2] - qz;
        double aSq = ax * ax + az * az;
        double bSq = bx * bx + bz * bz;
        double cSq = cx * cx + cz * cz;
        double det = aSq * (bx * cz - bz * cx) + bSq * (cx * az - cz * ax) + cSq * (ax * bz - az * bx);
        return det * orientSign > 1e-6 * (aSq + bSq + cSq);
    }

    private static void LegalizeEdges(
        DetailTri[] triWork,
        ReadOnlySpan<float> verts,
        float orientSign,
        Span<int> flipStackTri,
        Span<int> flipStackEdge,
        ref int stackTop,
        Span<int> touchedStamp,
        int curStamp,
        Span<int> modTris,
        ref int modCount)
    {
        int flips = 0;
        while (stackTop > 0 && flips < 256)
        {
            --stackTop;
            int t = flipStackTri[stackTop];
            int e = flipStackEdge[stackTop];
            ref readonly var tri = ref triWork[t];
            int nb = GetTriNeighbor(in tri, e);
            if (nb < 0)
                continue;

            int u, v, p, tN_vp, tN_pu;
            if (e == 0) { u = tri.A; v = tri.B; p = tri.C; tN_vp = tri.N1; tN_pu = tri.N2; }
            else if (e == 1) { u = tri.B; v = tri.C; p = tri.A; tN_vp = tri.N2; tN_pu = tri.N0; }
            else { u = tri.C; v = tri.A; p = tri.B; tN_vp = tri.N0; tN_pu = tri.N1; }

            if (!ExtractNeighborInfo(in triWork[nb], t, v, u, out int q, out int nbN_uq, out int nbN_qv))
                continue;

            if (!InCircle2D(verts, p, u, v, q, orientSign))
                continue;

            if (Vcross2(verts, p * 3, u * 3, q * 3) * orientSign <= 1e-6f ||
                Vcross2(verts, p * 3, q * 3, v * 3) * orientSign <= 1e-6f)
                continue;

            if (nbN_uq >= 0) ReplaceTriNeighbor(ref triWork[nbN_uq], nb, t);
            if (tN_vp >= 0) ReplaceTriNeighbor(ref triWork[tN_vp], t, nb);

            triWork[t] = new DetailTri { A = p, B = u, C = q, N0 = tN_pu, N1 = nbN_uq, N2 = nb };
            triWork[nb] = new DetailTri { A = p, B = q, C = v, N0 = t, N1 = nbN_qv, N2 = tN_vp };
            InitTriBounds(ref triWork[t], verts);
            InitTriBounds(ref triWork[nb], verts);

            MarkModifiedTri(t, touchedStamp, curStamp, modTris, ref modCount);
            MarkModifiedTri(nb, touchedStamp, curStamp, modTris, ref modCount);

            if (nbN_uq >= 0 && stackTop < flipStackTri.Length)
            {
                flipStackTri[stackTop] = t;
                flipStackEdge[stackTop] = 1;
                stackTop++;
            }
            if (nbN_qv >= 0 && stackTop < flipStackTri.Length)
            {
                flipStackTri[stackTop] = nb;
                flipStackEdge[stackTop] = 1;
                stackTop++;
            }
            flips++;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void InitTriBounds(ref DetailTri t, ReadOnlySpan<float> verts)
    {
        int p1 = t.A * 3;
        int p2 = t.B * 3;
        int p3 = t.C * 3;

        float x1 = verts[p1], z1 = verts[p1 + 2];
        float x2 = verts[p2], z2 = verts[p2 + 2];
        float x3 = verts[p3], z3 = verts[p3 + 2];

        t.MinX = MathF.Min(x1, MathF.Min(x2, x3)) - 1e-3f;
        t.MaxX = MathF.Max(x1, MathF.Max(x2, x3)) + 1e-3f;
        t.MinZ = MathF.Min(z1, MathF.Min(z2, z3)) - 1e-3f;
        t.MaxZ = MathF.Max(z1, MathF.Max(z2, z3)) + 1e-3f;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void FindContainingTriList(
        float px,
        float py,
        float pz,
        ReadOnlySpan<float> verts,
        DetailTri[] triWork,
        ReadOnlySpan<int> triIndices,
        int triCount,
        out int bestTri,
        out float bestErr)
    {
        bestTri = -1;
        bestErr = float.MaxValue;

        for (int k = 0; k < triCount; ++k)
        {
            int t = triIndices[k];
            ref readonly var tri = ref triWork[t];
            if (px < tri.MinX || px > tri.MaxX || pz < tri.MinZ || pz > tri.MaxZ)
                continue;

            float d = DistPtTriFast(px, py, pz, verts, tri.A * 3, tri.B * 3, tri.C * 3, out bool strictlyInside);
            if (d < bestErr)
            {
                bestErr = d;
                bestTri = t;
                if (strictlyInside)
                    return;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void FindContainingTri(
        float px,
        float py,
        float pz,
        ReadOnlySpan<float> verts,
        DetailTri[] triWork,
        int startTri,
        int endTri,
        out int bestTri,
        out float bestErr)
    {
        bestTri = -1;
        bestErr = float.MaxValue;

        for (int t = startTri; t < endTri; ++t)
        {
            ref readonly var tri = ref triWork[t];
            if (px < tri.MinX || px > tri.MaxX || pz < tri.MinZ || pz > tri.MaxZ)
                continue;

            float d = DistPtTriFast(px, py, pz, verts, tri.A * 3, tri.B * 3, tri.C * 3, out bool strictlyInside);
            if (d < bestErr)
            {
                bestErr = d;
                bestTri = t;
                if (strictlyInside)
                    return;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float DistPtTriFast(float px, float py, float pz, ReadOnlySpan<float> verts, int a, int b, int c, out bool strictlyInside)
    {
        float ax = verts[a + 0], ay = verts[a + 1], az = verts[a + 2];
        float v0x = verts[c + 0] - ax, v0y = verts[c + 1] - ay, v0z = verts[c + 2] - az;
        float v1x = verts[b + 0] - ax, v1y = verts[b + 1] - ay, v1z = verts[b + 2] - az;
        float v2x = px - ax, v2z = pz - az;

        float denom = v0x * v1z - v0z * v1x;
        if (MathF.Abs(denom) < 1e-6f)
        {
            strictlyInside = false;
            return float.MaxValue;
        }

        float u = v1z * v2x - v1x * v2z;
        float v = v0x * v2z - v0z * v2x;
        if (denom < 0f)
        {
            denom = -denom;
            u = -u;
            v = -v;
        }

        float eps = denom * 1e-4f;
        float uv = u + v;
        if (u >= -eps && v >= -eps && uv <= denom + eps)
        {
            strictlyInside = u >= 0f && v >= 0f && uv <= denom;
            float y = ay + (v0y * u + v1y * v) / denom;
            return MathF.Abs(y - py);
        }

        strictlyInside = false;
        return float.MaxValue;
    }

    private static int TriangulateHullFast(
        ReadOnlySpan<float> verts,
        int nhull,
        ReadOnlySpan<int> hull,
        int nin,
        ref DetailTri[] triWork,
        System.Buffers.ArrayPool<DetailTri> triPool)
    {
        if (nhull < 3)
            return 0;

        int needed = Math.Max(1, nhull - 2);
        if (triWork.Length < needed)
        {
            triPool.Return(triWork);
            triWork = triPool.Rent(Math.Max(DetailMaxTris * 4, needed));
        }

        int start = 0, left = 1, right = nhull - 1;
        float dmin = float.MaxValue;
        for (int i = 0; i < nhull; i++)
        {
            if (hull[i] >= nin)
                continue;

            int pi = i - 1 >= 0 ? i - 1 : nhull - 1;
            int ni = i + 1 < nhull ? i + 1 : 0;
            int pv = hull[pi] * 3;
            int cv = hull[i] * 3;
            int nv = hull[ni] * 3;
            float d = Vdist2(verts, pv, cv) + Vdist2(verts, cv, nv) + Vdist2(verts, nv, pv);
            if (d < dmin)
            {
                start = i;
                left = ni;
                right = pi;
                dmin = d;
            }
        }

        int nTris = 0;
        triWork[nTris++] = new DetailTri { A = hull[start], B = hull[left], C = hull[right], N0 = -1, N1 = -1, N2 = -1 };
        int activeTri = 0;
        int activeEdge = 1; // edge left -> right

        while (true)
        {
            int nleft = left + 1 < nhull ? left + 1 : 0;
            if (nleft == right)
                break;

            int nright = right - 1 >= 0 ? right - 1 : nhull - 1;
            int cvleft = hull[left] * 3;
            int nvleft = hull[nleft] * 3;
            int cvright = hull[right] * 3;
            int nvright = hull[nright] * 3;
            float dleft = Vdist2(verts, cvleft, nvleft) + Vdist2(verts, nvleft, cvright);
            float dright = Vdist2(verts, cvright, nvright) + Vdist2(verts, cvleft, nvright);

            int cur = nTris++;
            if (dleft < dright)
            {
                triWork[cur] = new DetailTri { A = hull[left], B = hull[nleft], C = hull[right], N0 = -1, N1 = -1, N2 = activeTri };
                SetTriNeighbor(ref triWork[activeTri], activeEdge, cur);
                activeTri = cur;
                activeEdge = 1;
                left = nleft;
            }
            else
            {
                triWork[cur] = new DetailTri { A = hull[left], B = hull[nright], C = hull[right], N0 = -1, N1 = -1, N2 = activeTri };
                SetTriNeighbor(ref triWork[activeTri], activeEdge, cur);
                activeTri = cur;
                activeEdge = 0;
                right = nright;
            }
        }

        return nTris;
    }

    private static void EmitDetailTris(
        DetailTri[] triWork,
        int nTris,
        int nhull,
        ReadOnlySpan<int> hull,
        Span<int> trisOut,
        out int ntrisOut)
    {
        // Build O(1) lookup for hull directed edges: hullNext[hull[j]] = hull[i]
        Span<int> hullNext = stackalloc int[DetailMaxVerts];
        hullNext.Fill(-1);
        for (int j = nhull - 1, i = 0; i < nhull; j = i++)
            hullNext[hull[j]] = hull[i];

        int count = Math.Min(nTris, DetailMaxTris);
        for (int t = 0; t < count; ++t)
        {
            ref readonly var tri = ref triWork[t];

            int a = tri.A;
            int b = tri.B;
            int c = tri.C;
            int flags = 0;
            if (a < DetailMaxVerts && hullNext[a] == b) flags |= 1 << 0;
            if (b < DetailMaxVerts && hullNext[b] == c) flags |= 1 << 2;
            if (c < DetailMaxVerts && hullNext[c] == a) flags |= 1 << 4;

            int o = t * 4;
            trisOut[o + 0] = a;
            trisOut[o + 1] = b;
            trisOut[o + 2] = c;
            trisOut[o + 3] = flags;
        }

        ntrisOut = count;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float Vcross2(ReadOnlySpan<float> verts, int p1, int p2, int p3)
    {
        float u1 = verts[p2 + 0] - verts[p1 + 0];
        float v1 = verts[p2 + 2] - verts[p1 + 2];
        float u2 = verts[p3 + 0] - verts[p1 + 0];
        float v2 = verts[p3 + 2] - verts[p1 + 2];
        return u1 * v2 - v1 * u2;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float Vdist2(ReadOnlySpan<float> verts, int p, int q)
    {
        float dx = verts[q + 0] - verts[p + 0];
        float dz = verts[q + 2] - verts[p + 2];
        return MathF.Sqrt(dx * dx + dz * dz);
    }

    private static float PolyMinExtentFast(ReadOnlySpan<float> verts, int nverts)
    {
        float minDist = float.MaxValue;
        for (int i = 0; i < nverts; i++)
        {
            int ni = i + 1 < nverts ? i + 1 : 0;
            int p1 = i * 3;
            int p2 = ni * 3;
            float p1x = verts[p1], p1z = verts[p1 + 2];
            float pqx = verts[p2] - p1x;
            float pqz = verts[p2 + 2] - p1z;
            float d = pqx * pqx + pqz * pqz;
            float invD = d > 0f ? 1f / d : 0f;

            float maxEdgeDist = 0f;
            for (int j = 0; j < nverts; j++)
            {
                if (j == i || j == ni)
                    continue;
                int pt = j * 3;
                float dx = verts[pt] - p1x;
                float dz = verts[pt + 2] - p1z;
                float t = (pqx * dx + pqz * dz) * invD;
                if (t < 0f) t = 0f;
                else if (t > 1f) t = 1f;
                float ex = p1x + t * pqx - verts[pt];
                float ez = p1z + t * pqz - verts[pt + 2];
                float distSq = ex * ex + ez * ez;
                if (distSq > maxEdgeDist)
                    maxEdgeDist = distSq;
            }

            if (maxEdgeDist < minDist)
                minDist = maxEdgeDist;
        }
        return MathF.Sqrt(minDist);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float DistToPolyFast(int nvert, ReadOnlySpan<float> verts, float px, float pz)
    {
        float dmin = float.MaxValue;
        bool c = false;
        for (int i = 0, j = nvert - 1; i < nvert; j = i++)
        {
            int vi = i * 3;
            int vj = j * 3;
            float vix = verts[vi], viz = verts[vi + 2];
            float vjx = verts[vj], vjz = verts[vj + 2];
            if (((viz > pz) != (vjz > pz)) && (px < (vjx - vix) * (pz - viz) / (vjz - viz) + vix))
                c = !c;

            float pqx = vix - vjx;
            float pqz = viz - vjz;
            float dx = px - vjx;
            float dz = pz - vjz;
            float d = pqx * pqx + pqz * pqz;
            float t = pqx * dx + pqz * dz;
            if (d > 0f) t /= d;
            if (t < 0f) t = 0f;
            else if (t > 1f) t = 1f;
            float ex = vjx + t * pqx - px;
            float ez = vjz + t * pqz - pz;
            float segD = ex * ex + ez * ez;
            if (segD < dmin)
                dmin = segD;
        }
        return c ? -dmin : dmin;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float DistancePtSegFast(ReadOnlySpan<float> verts, int pt, int p, int q)
    {
        float pqx = verts[q + 0] - verts[p + 0];
        float pqy = verts[q + 1] - verts[p + 1];
        float pqz = verts[q + 2] - verts[p + 2];
        float dx = verts[pt + 0] - verts[p + 0];
        float dy = verts[pt + 1] - verts[p + 1];
        float dz = verts[pt + 2] - verts[p + 2];
        float d = pqx * pqx + pqy * pqy + pqz * pqz;
        float t = pqx * dx + pqy * dy + pqz * dz;
        if (d > 0f) t /= d;
        if (t < 0f) t = 0f;
        else if (t > 1f) t = 1f;

        dx = verts[p + 0] + t * pqx - verts[pt + 0];
        dy = verts[p + 1] + t * pqy - verts[pt + 1];
        dz = verts[p + 2] + t * pqz - verts[pt + 2];
        return dx * dx + dy * dy + dz * dz;
    }

    private static int GetHeightFast(
        float fx,
        float fy,
        float fz,
        float ics,
        float ch,
        int radius,
        int hpXmin,
        int hpYmin,
        int hpWidth,
        int hpHeight,
        int[] hpData)
    {
        int ix = Math.Clamp((int)MathF.Floor(fx * ics + 0.01f) - hpXmin, 0, hpWidth - 1);
        int iz = Math.Clamp((int)MathF.Floor(fz * ics + 0.01f) - hpYmin, 0, hpHeight - 1);
        int h = hpData[ix + iz * hpWidth];
        if (h != DetailUnsetHeight)
            return h;

        int x = 1, z = 0, dx = 1, dz = 0;
        int maxSize = radius * 2 + 1;
        int maxIter = maxSize * maxSize - 1;
        int nextRingIterStart = 8;
        int nextRingIters = 16;
        float dmin = float.MaxValue;

        for (int i = 0; i < maxIter; ++i)
        {
            int nx = ix + x;
            int nz = iz + z;
            if ((uint)nx < (uint)hpWidth && (uint)nz < (uint)hpHeight)
            {
                int nh = hpData[nx + nz * hpWidth];
                if (nh != DetailUnsetHeight)
                {
                    float d = MathF.Abs(nh * ch - fy);
                    if (d < dmin)
                    {
                        h = nh;
                        dmin = d;
                    }
                }
            }

            if (i + 1 == nextRingIterStart)
            {
                if (h != DetailUnsetHeight)
                    break;
                nextRingIterStart += nextRingIters;
                nextRingIters += 8;
            }

            if (x == z || (x < 0 && x == -z) || (x > 0 && x == 1 - z))
                (dx, dz) = (-dz, dx);

            x += dx;
            z += dz;
        }

        return h;
    }

    private static int GetHeightDirect(
        float fx,
        float fy,
        float fz,
        float ics,
        float ch,
        int radius,
        RcCompactHeightfield chf,
        ReadOnlySpan<MutableCompactSpan> mspans,
        int bs,
        int region)
    {
        int w = chf.width;
        int h = chf.height;
        int cx = Math.Clamp((int)MathF.Floor(fx * ics + 0.01f) + bs, 0, w - 1);
        int cz = Math.Clamp((int)MathF.Floor(fz * ics + 0.01f) + bs, 0, h - 1);

        ref RcCompactCell cellsRef = ref MemoryMarshal.GetArrayDataReference(chf.cells);
        ref MutableCompactSpan spansRef = ref MemoryMarshal.GetReference(mspans);

        int centerIdx = cx + cz * w;
        ref RcCompactCell centerCell = ref Unsafe.Add(ref cellsRef, centerIdx);
        int cCount = centerCell.count;
        int cIndex = centerCell.index;
        if (cCount == 1)
        {
            if (Unsafe.Add(ref spansRef, cIndex).reg == region)
                return Unsafe.Add(ref spansRef, cIndex).y;
        }
        else
        {
            for (int i = cIndex, ni = cIndex + cCount; i < ni; ++i)
            {
                if (Unsafe.Add(ref spansRef, i).reg == region)
                    return Unsafe.Add(ref spansRef, i).y;
            }
        }

        int targetY = (int)MathF.Round(fy / ch);
        int bestY = DetailUnsetHeight;
        int dmin = int.MaxValue;

        // 1-hop BFS equivalent across region border: if a walkable span in the center cell connects directly to `region`, use its own y.
        if (cCount > 0)
        {
            for (int i = cIndex, ni = cIndex + cCount; i < ni; ++i)
            {
                if (chf.areas[i] == RC_NULL_AREA)
                    continue;
                ref readonly var s = ref Unsafe.Add(ref spansRef, i);
                int c0 = GetCon(in s, 0);
                int c1 = GetCon(in s, 1);
                int c2 = GetCon(in s, 2);
                int c3 = GetCon(in s, 3);
                bool adjSameReg =
                    (c0 != RC_NOT_CONNECTED && cx > 0 && Unsafe.Add(ref spansRef, Unsafe.Add(ref cellsRef, centerIdx - 1).index + c0).reg == region) ||
                    (c2 != RC_NOT_CONNECTED && cx + 1 < w && Unsafe.Add(ref spansRef, Unsafe.Add(ref cellsRef, centerIdx + 1).index + c2).reg == region) ||
                    (c3 != RC_NOT_CONNECTED && cz > 0 && Unsafe.Add(ref spansRef, Unsafe.Add(ref cellsRef, centerIdx - w).index + c3).reg == region) ||
                    (c1 != RC_NOT_CONNECTED && cz + 1 < h && Unsafe.Add(ref spansRef, Unsafe.Add(ref cellsRef, centerIdx + w).index + c1).reg == region);
                if (adjSameReg)
                {
                    int d = Math.Abs(s.y - targetY);
                    if (d < dmin)
                    {
                        dmin = d;
                        bestY = s.y;
                    }
                }
            }
            if (bestY != DetailUnsetHeight)
                return bestY;
        }

        if (cx > 0)
        {
            ref RcCompactCell nc = ref Unsafe.Add(ref cellsRef, centerIdx - 1);
            for (int i = nc.index, ni = nc.index + nc.count; i < ni; ++i)
            {
                ref readonly var s = ref Unsafe.Add(ref spansRef, i);
                if (s.reg == region)
                {
                    int d = Math.Abs(s.y - targetY);
                    if (d < dmin) { dmin = d; bestY = s.y; }
                }
            }
        }
        if (cx + 1 < w)
        {
            ref RcCompactCell nc = ref Unsafe.Add(ref cellsRef, centerIdx + 1);
            for (int i = nc.index, ni = nc.index + nc.count; i < ni; ++i)
            {
                ref readonly var s = ref Unsafe.Add(ref spansRef, i);
                if (s.reg == region)
                {
                    int d = Math.Abs(s.y - targetY);
                    if (d < dmin) { dmin = d; bestY = s.y; }
                }
            }
        }
        if (cz > 0)
        {
            ref RcCompactCell nc = ref Unsafe.Add(ref cellsRef, centerIdx - w);
            for (int i = nc.index, ni = nc.index + nc.count; i < ni; ++i)
            {
                ref readonly var s = ref Unsafe.Add(ref spansRef, i);
                if (s.reg == region)
                {
                    int d = Math.Abs(s.y - targetY);
                    if (d < dmin) { dmin = d; bestY = s.y; }
                }
            }
        }
        if (cz + 1 < h)
        {
            ref RcCompactCell nc = ref Unsafe.Add(ref cellsRef, centerIdx + w);
            for (int i = nc.index, ni = nc.index + nc.count; i < ni; ++i)
            {
                ref readonly var s = ref Unsafe.Add(ref spansRef, i);
                if (s.reg == region)
                {
                    int d = Math.Abs(s.y - targetY);
                    if (d < dmin) { dmin = d; bestY = s.y; }
                }
            }
        }
        if (bestY != DetailUnsetHeight)
            return bestY;

        int bestAnyY = DetailUnsetHeight;
        int anyDmin = int.MaxValue;

        for (int i = cIndex, ni = cIndex + cCount; i < ni; ++i)
        {
            if (chf.areas[i] == RC_NULL_AREA)
                continue;
            int sy = Unsafe.Add(ref spansRef, i).y;
            int d = Math.Abs(sy - targetY);
            if (d < anyDmin)
            {
                anyDmin = d;
                bestAnyY = sy;
            }
        }

        int maxR = Math.Max(radius, 2);
        for (int r = 1; r <= maxR; ++r)
        {
            int x0 = Math.Max(0, cx - r);
            int x1 = Math.Min(w - 1, cx + r);
            int z0 = Math.Max(0, cz - r);
            int z1 = Math.Min(h - 1, cz + r);

            for (int nz = z0; nz <= z1; ++nz)
            {
                int rowBase = nz * w;
                bool edgeZ = (nz == cz - r) || (nz == cz + r);
                for (int nx = x0; nx <= x1; ++nx)
                {
                    if (!edgeZ && nx != cx - r && nx != cx + r)
                        continue;

                    ref RcCompactCell c = ref Unsafe.Add(ref cellsRef, rowBase + nx);
                    for (int i = c.index, ni = c.index + c.count; i < ni; ++i)
                    {
                        ref readonly var s = ref Unsafe.Add(ref spansRef, i);
                        if (s.reg == region)
                        {
                            int d = Math.Abs(s.y - targetY);
                            if (d < dmin)
                            {
                                dmin = d;
                                bestY = s.y;
                            }
                        }
                        else if (bestY == DetailUnsetHeight && chf.areas[i] != RC_NULL_AREA)
                        {
                            int d = Math.Abs(s.y - targetY);
                            if (d < anyDmin)
                            {
                                anyDmin = d;
                                bestAnyY = s.y;
                            }
                        }
                    }
                }
            }

            if (bestY != DetailUnsetHeight)
                return bestY;
        }

        return bestAnyY != DetailUnsetHeight ? bestAnyY : targetY;
    }
}
