using DotRecast.Core;
using DotRecast.Core.Numerics;
using DotRecast.Detour;
using DotRecast.Detour.Extras.Jumplink;
using DotRecast.Recast;
using System;
using System.Buffers;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Navmesh;

/// <summary>
/// Drop-in replacement for DotRecast's JumpLinkBuilder that builds the tile's
/// DtNavMesh + BVTree once per tile instead of once per border edge, and supports
/// zero-allocation connection extraction against either RcHeightfield or GpuTileData.
/// </summary>
internal sealed class FastJumpLinkBuilder : IDisposable
{
    private const int GridSize = 32;

    private readonly struct FastEdge
    {
        public readonly RcVec3f Sp;
        public readonly RcVec3f Sq;
        public readonly int PolyIdx;

        public FastEdge(RcVec3f sp, RcVec3f sq, int polyIdx)
        {
            Sp = sp;
            Sq = sq;
            PolyIdx = polyIdx;
        }
    }

    private struct FastGroundSample
    {
        public RcVec3f p;
        public bool validHeight;
        public bool validTrajectory;
    }

    private struct FastGroundSegment
    {
        public RcVec3f p;
        public RcVec3f q;
        public float height;
        public FastGroundSample[] gsamples;
    }

    private struct FastJumpSegment
    {
        public int samples;
        public int startSample;
        public int groundSegment;
    }

    private sealed class GroundHeightQuery : IDtPolyQuery
    {
        private DtNavMeshQuery _query = null!;
        private RcVec3f _pt;
        private float _minHeight;
        private float _maxHeight;

        public bool Found;
        public float Height;

        public void Reset(DtNavMeshQuery query, RcVec3f pt, float minHeight, float maxHeight)
        {
            _query = query;
            _pt = pt;
            _minHeight = minHeight;
            _maxHeight = maxHeight;
            Found = false;
            Height = minHeight;
        }

        public void Process(DtMeshTile tile, DtPoly poly, long refs)
        {
            if (_query.GetPolyHeight(refs, _pt, out var h).Succeeded() && h > _minHeight && h < _maxHeight)
            {
                _minHeight = h;
                Height = h;
                Found = true;
            }
        }
    }

    private static readonly ClimbTrajectory SharedClimbTrajectory = new();

    private readonly RcHeightfield? _solid;
    private readonly Gpu.GpuTileData? _tileData;
    private readonly RcCompactHeightfield? _chf;
    private readonly RcPolyMesh _pmesh;
    private readonly RcPolyMeshDetail? _dmesh;
    private readonly FastEdge[] _edges;
    private readonly int _edgeCount;
    private readonly GroundHeightQuery _heightQuery = new();
    private readonly Queue<(int i, int j)> _fillQueue = new();

    private readonly List<FastGroundSegment> _endSegsScratch = new();
    private FastGroundSample[] _startSamplesScratch = [];
    private FastGroundSample[][] _endSamplesPool = [];
    private FastJumpSegment[] _jumpSegsScratch = [];
    private byte[] _endChfMask = [];

    private DtNavMeshQuery? _cachedQuery;
    private (float radius, float height, float climb) _cachedAgent;
    private bool _navMeshBuildFailed;

    private bool _gridBuilt;
    private float _gridMinX, _gridMinZ, _gridInvX, _gridInvZ;
    private float[]? _polyAabb;
    private int[]? _gridHead;
    private int[]? _nodePoly;
    private int[]? _nodeNext;

    public FastJumpLinkBuilder(RcHeightfield solid, RcPolyMesh pmesh, RcPolyMeshDetail? dmesh, RcCompactHeightfield? chf = null)
    {
        _solid = solid;
        _chf = chf;
        _pmesh = pmesh;
        _dmesh = dmesh;
        (_edges, _edgeCount) = ExtractEdgesFast(pmesh);
    }

    internal FastJumpLinkBuilder(Gpu.GpuTileData tileData, RcPolyMesh pmesh, RcPolyMeshDetail? dmesh, RcCompactHeightfield? chf = null)
    {
        _tileData = tileData;
        _chf = chf;
        _pmesh = pmesh;
        _dmesh = dmesh;
        (_edges, _edgeCount) = ExtractEdgesFast(pmesh);
    }

    private static (FastEdge[] edges, int count) ExtractEdgesFast(RcPolyMesh mesh)
    {
        if (mesh == null || mesh.npolys == 0)
            return ([], 0);

        int nvp = mesh.nvp;
        int maxEdges = mesh.npolys * nvp;
        var edges = new FastEdge[Math.Min(maxEdges, 256)];
        int count = 0;

        RcVec3f orig = mesh.bmin;
        float cs = mesh.cs;
        float ch = mesh.ch;

        for (int i = 0; i < mesh.npolys; i++)
        {
            int p = i * 2 * nvp;
            for (int j = 0; j < nvp; ++j)
            {
                int vaIdx = mesh.polys[p + j];
                if (vaIdx == RcConstants.RC_MESH_NULL_IDX)
                    break;

                if (mesh.polys[p + nvp + j] != RcConstants.RC_MESH_NULL_IDX)
                    continue;

                int nj = j + 1;
                if (nj >= nvp || mesh.polys[p + nj] == RcConstants.RC_MESH_NULL_IDX)
                    nj = 0;

                int va = vaIdx * 3;
                int vb = mesh.polys[p + nj] * 3;
                var sp = new RcVec3f(orig.X + mesh.verts[vb] * cs, orig.Y + mesh.verts[vb + 1] * ch, orig.Z + mesh.verts[vb + 2] * cs);
                var sq = new RcVec3f(orig.X + mesh.verts[va] * cs, orig.Y + mesh.verts[va + 1] * ch, orig.Z + mesh.verts[va + 2] * cs);
                if (count == edges.Length)
                    Array.Resize(ref edges, edges.Length * 2);
                edges[count++] = new FastEdge(sp, sq, i);
            }
        }

        return (edges, count);
    }

    public List<JumpLink> Build(JumpLinkBuilderConfig acfg, JumpLinkType type)
    {
        if (_edgeCount == 0 || _pmesh.npolys == 0 || _dmesh == null)
            return [];

        var query = GetOrCreateQuery(acfg);
        if (query == null)
            return [];

        var links = new List<JumpLink>();
        for (int eIdx = 0; eIdx < _edgeCount; ++eIdx)
        {
            var e = _edges[eIdx];
            var es = CreateEdgeSampler(acfg, type, new JumpEdge { sp = e.Sp, sq = e.Sq });
            SampleGround(acfg, query, es);
            SampleTrajectories(acfg, es);
            var jumpSegments = BuildJumpSegments(acfg, es);
            AppendJumpLinks(acfg, es, jumpSegments, links);
        }
        return links;
    }

    public void BuildConnections(
        JumpLinkBuilderConfig acfg,
        JumpLinkType type,
        float agentRadius,
        List<(Vector3 A, Vector3 B, float Radius, bool Bidir, int UserId)> output)
    {
        if (_edgeCount == 0 || _pmesh.npolys == 0 || _dmesh == null)
            return;

        if (_chf == null)
        {
            EnsurePolyGrid();
            if (!_gridBuilt || _polyAabb == null || _gridHead == null || _nodePoly == null || _nodeNext == null)
                return;
        }

        Trajectory trajectory;
        if (type.Bit == JumpLinkType.EDGE_CLIMB_DOWN_BIT)
            trajectory = SharedClimbTrajectory;
        else if (type.Bit == JumpLinkType.EDGE_JUMP_BIT)
            trajectory = new JumpTrajectory(acfg.jumpHeight);
        else
            throw new ArgumentException("Unsupported jump type " + type);

        float cs = acfg.cellSize;
        float stepCs = Math.Min(acfg.cellSize, acfg.cellHeight);
        float minLenSq = 4f * acfg.agentRadius * acfg.agentRadius;
        float agentRadiusSq = agentRadius * agentRadius;

        var intPool = BuildArrayPools.Get<int>();
        int maxPolys = _pmesh.npolys;
        int[] polyStamp = intPool.Rent(maxPolys);
        int[] candPolys = intPool.Rent(Math.Max(64, maxPolys));
        Array.Clear(polyStamp, 0, maxPolys);
        int stamp = 0;

        bool hasChf = _chf != null;
        int chfW = hasChf ? _chf!.width : 0;
        int chfH = hasChf ? _chf!.height : 0;
        float chfOrigX = hasChf ? _chf!.bmin.X : 0f;
        float chfOrigY = hasChf ? _chf!.bmin.Y : 0f;
        float chfOrigZ = hasChf ? _chf!.bmin.Z : 0f;
        float chfInvCs = hasChf ? 1f / _chf!.cs : 0f;
        float chfCh = hasChf ? _chf!.ch : 0f;
        float ySlack = hasChf ? 3f * chfCh : 0f;

        float tileMinX = _pmesh.bmin.X, tileMaxX = _pmesh.bmax.X;
        float tileMinY = _pmesh.bmin.Y, tileMaxY = _pmesh.bmax.Y;
        float tileMinZ = _pmesh.bmin.Z, tileMaxZ = _pmesh.bmax.Z;

        bool useFastSolidTraj = _tileData?.SolidMinMax != null;
        bool isClimbDown = type.Bit == JumpLinkType.EDGE_CLIMB_DOWN_BIT;

        try
        {
            for (int eIdx = 0; eIdx < _edgeCount; ++eIdx)
            {
                var edge = _edges[eIdx];
                float distSq = RcVecUtils.Dist2DSqr(edge.Sp, edge.Sq);
                if (distSq < minLenSq)
                    continue;

                var ax = RcVec3f.Normalize(RcVec3f.Subtract(edge.Sq, edge.Sp));
                var az = RcVec3f.Normalize(new RcVec3f(ax.Z, 0, -ax.X));
                var ay = new RcVec3f(0, 1, 0);

                var startOffset = Trans2d(az, ay, acfg.startDistance, -acfg.agentClimb);
                var startSeg = new FastGroundSegment
                {
                    height = acfg.agentClimb * 2f,
                    p = edge.Sp + startOffset,
                    q = edge.Sq + startOffset,
                };

                _endSegsScratch.Clear();
                if (isClimbDown)
                {
                    var endOffset = Trans2d(az, ay, acfg.endDistance, acfg.minHeight);
                    _endSegsScratch.Add(new FastGroundSegment
                    {
                        height = acfg.heightRange,
                        p = edge.Sp + endOffset,
                        q = edge.Sq + endOffset,
                    });
                }
                else
                {
                    float dx = acfg.endDistance - 2f * acfg.agentRadius;
                    int nEnd = Math.Max(2, (int)MathF.Ceiling(dx / acfg.cellSize));
                    for (int j = 0; j < nEnd; ++j)
                    {
                        float v = (float)j / (nEnd - 1);
                        float ox = 2f * acfg.agentRadius + dx * v;
                        var endOffset = Trans2d(az, ay, ox, acfg.minHeight);
                        _endSegsScratch.Add(new FastGroundSegment
                        {
                            height = acfg.heightRange,
                            p = edge.Sp + endOffset,
                            q = edge.Sq + endOffset,
                        });
                    }
                }

                int m = _endSegsScratch.Count;
                float dist = MathF.Sqrt(distSq);
                int ngsamples = Math.Max(2, (int)MathF.Ceiling(dist / cs));

                if (hasChf)
                {
                    int neededMask = m * ngsamples;
                    if (_endChfMask.Length < neededMask)
                        _endChfMask = new byte[Math.Max(neededMask, 256)];

                    ref RcCompactCell cellsRef = ref MemoryMarshal.GetArrayDataReference(_chf!.cells);
                    ref RcCompactSpan spansRef = ref MemoryMarshal.GetArrayDataReference(_chf.spans);
                    ref int areasRef = ref MemoryMarshal.GetArrayDataReference(_chf.areas);

                    float invDenom = 1f / (ngsamples - 1);
                    int maskIdx = 0;
                    bool anyChfHit = false;
                    for (int j = 0; j < m; ++j)
                    {
                        var seg = _endSegsScratch[j];
                        float segPx = seg.p.X, segPy = seg.p.Y, segPz = seg.p.Z;
                        float stepX = (seg.q.X - segPx) * invDenom;
                        float stepY = (seg.q.Y - segPy) * invDenom;
                        float stepZ = (seg.q.Z - segPz) * invDenom;
                        float minYBase = segPy - ySlack;
                        float maxYBase = segPy + seg.height + ySlack;

                        for (int i = 0; i < ngsamples; ++i)
                        {
                            float px = segPx + i * stepX;
                            float pz = segPz + i * stepZ;
                            bool hit = px >= tileMinX && px <= tileMaxX && pz >= tileMinZ && pz <= tileMaxZ
                                && HasChfWalkableInBand(
                                    ref cellsRef, ref spansRef, ref areasRef,
                                    chfW, chfH, chfOrigX, chfOrigY, chfOrigZ, chfInvCs, chfCh,
                                    px, pz, minYBase + i * stepY, maxYBase + i * stepY);
                            _endChfMask[maskIdx++] = hit ? (byte)1 : (byte)0;
                            if (hit)
                                anyChfHit = true;
                        }
                    }

                    if (!anyChfHit)
                        continue;

                    if (!_gridBuilt)
                    {
                        EnsurePolyGrid();
                        if (!_gridBuilt || _polyAabb == null || _gridHead == null || _nodePoly == null || _nodeNext == null)
                            return;
                    }
                }

                float[] polyAabb = _polyAabb!;
                int[] gridHead = _gridHead!;
                int[] nodePoly = _nodePoly!;
                int[] nodeNext = _nodeNext!;

                var endFirst = _endSegsScratch[0];
                var endLast = _endSegsScratch[m - 1];
                float lMinX = MathF.Min(MathF.Min(endFirst.p.X, endFirst.q.X), MathF.Min(endLast.p.X, endLast.q.X));
                float lMaxX = MathF.Max(MathF.Max(endFirst.p.X, endFirst.q.X), MathF.Max(endLast.p.X, endLast.q.X));
                float lMinZ = MathF.Min(MathF.Min(endFirst.p.Z, endFirst.q.Z), MathF.Min(endLast.p.Z, endLast.q.Z));
                float lMaxZ = MathF.Max(MathF.Max(endFirst.p.Z, endFirst.q.Z), MathF.Max(endLast.p.Z, endLast.q.Z));
                float lMinY = MathF.Min(endFirst.p.Y, endFirst.q.Y);
                float lMaxY = MathF.Max(endFirst.p.Y, endFirst.q.Y) + acfg.heightRange;

                int bx0 = Math.Clamp((int)((lMinX - _gridMinX) * _gridInvX), 0, GridSize - 1);
                int bx1 = Math.Clamp((int)((lMaxX - _gridMinX) * _gridInvX), 0, GridSize - 1);
                int bz0 = Math.Clamp((int)((lMinZ - _gridMinZ) * _gridInvZ), 0, GridSize - 1);
                int bz1 = Math.Clamp((int)((lMaxZ - _gridMinZ) * _gridInvZ), 0, GridSize - 1);

                stamp++;
                int candPolyCount = 0;
                for (int bz = bz0; bz <= bz1; ++bz)
                {
                    int rowBase = bz * GridSize;
                    for (int bx = bx0; bx <= bx1; ++bx)
                    {
                        for (int node = gridHead[rowBase + bx]; node != -1; node = nodeNext[node])
                        {
                            int p = nodePoly[node];
                            if (polyStamp[p] == stamp)
                                continue;
                            polyStamp[p] = stamp;

                            int ab = p * 6;
                            if (polyAabb[ab + 1] < lMinX || polyAabb[ab + 0] > lMaxX ||
                                polyAabb[ab + 5] < lMinZ || polyAabb[ab + 4] > lMaxZ ||
                                polyAabb[ab + 3] <= lMinY || polyAabb[ab + 2] >= lMaxY)
                                continue;

                            candPolys[candPolyCount++] = p;
                        }
                    }
                }

                if (candPolyCount == 0)
                    continue;

                if (_endSamplesPool.Length < m)
                {
                    int oldLen = _endSamplesPool.Length;
                    Array.Resize(ref _endSamplesPool, m);
                    for (int j = oldLen; j < m; ++j)
                        _endSamplesPool[j] = [];
                }

                var candSpan = candPolys.AsSpan(0, candPolyCount);
                bool anyEndValid = false;
                for (int j = 0; j < m; ++j)
                {
                    if (_endSamplesPool[j].Length < ngsamples)
                        _endSamplesPool[j] = new FastGroundSample[ngsamples];
                    var seg = _endSegsScratch[j];
                    seg.gsamples = _endSamplesPool[j];
                    ReadOnlySpan<byte> chfMask = hasChf ? _endChfMask.AsSpan(j * ngsamples, ngsamples) : ReadOnlySpan<byte>.Empty;
                    if (SampleGroundSegmentCandPolys(seg, ngsamples, candSpan, chfMask))
                        anyEndValid = true;
                    _endSegsScratch[j] = seg;
                }

                if (!anyEndValid)
                    continue;

                if (_startSamplesScratch.Length < ngsamples)
                    _startSamplesScratch = new FastGroundSample[ngsamples];
                startSeg.gsamples = _startSamplesScratch;
                if (!SampleGroundSegmentDirect(startSeg, ngsamples, edge.PolyIdx, _endSegsScratch, m))
                    continue;

                for (int i = 0; i < ngsamples; ++i)
                {
                    if (!startSeg.gsamples[i].validHeight)
                        continue;

                    var sp = startSeg.gsamples[i].p;
                    for (int j = 0; j < m; ++j)
                    {
                        var endArr = _endSegsScratch[j].gsamples;
                        if (!endArr[i].validHeight)
                            continue;

                        bool clear = useFastSolidTraj
                            ? (isClimbDown
                                ? SampleClimbTrajectorySolidMinMax(_tileData!, acfg, stepCs, sp, endArr[i].p)
                                : SampleTrajectorySolidMinMax(_tileData!, acfg, stepCs, sp, endArr[i].p, trajectory))
                            : SampleTrajectory(acfg, stepCs, sp, endArr[i].p, trajectory);
                        if (!clear)
                            continue;

                        startSeg.gsamples[i].validTrajectory = true;
                        endArr[i].validTrajectory = true;
                    }
                }

                int gridCount = ngsamples * m;
                int[] sampleGrid = intPool.Rent(gridCount);
                try
                {
                    Array.Fill(sampleGrid, -1, 0, gridCount);

                    int region = 0;
                    for (int j = 0; j < m; ++j)
                    {
                        var gsamples = _endSegsScratch[j].gsamples;
                        for (int i = 0; i < ngsamples; ++i)
                        {
                            int idx = i * m + j;
                            if (sampleGrid[idx] != -1)
                                continue;

                            if (!gsamples[i].validTrajectory)
                            {
                                sampleGrid[idx] = -2;
                                continue;
                            }

                            _fillQueue.Clear();
                            _fillQueue.Enqueue((i, j));
                            while (_fillQueue.TryDequeue(out var ij))
                            {
                                int ci = ij.i;
                                int cj = ij.j;
                                int cIdx = ci * m + cj;
                                if (sampleGrid[cIdx] != -1)
                                    continue;

                                sampleGrid[cIdx] = region;
                                float h = _endSegsScratch[cj].gsamples[ci].p.Y;
                                if (ci + 1 < ngsamples) TryEnqueueNeighbourFast(sampleGrid, m, acfg.agentClimb, h, ci + 1, cj);
                                if (ci > 0) TryEnqueueNeighbourFast(sampleGrid, m, acfg.agentClimb, h, ci - 1, cj);
                                if (cj + 1 < m) TryEnqueueNeighbourFast(sampleGrid, m, acfg.agentClimb, h, ci, cj + 1);
                                if (cj > 0) TryEnqueueNeighbourFast(sampleGrid, m, acfg.agentClimb, h, ci, cj - 1);
                            }
                            region++;
                        }
                    }

                    if (region == 0)
                        continue;

                    if (_jumpSegsScratch.Length < region)
                        _jumpSegsScratch = new FastJumpSegment[region];
                    Array.Clear(_jumpSegsScratch, 0, region);

                    for (int j = 0; j < m; ++j)
                    {
                        int l = 0;
                        int r = -2;
                        for (int i = 0; i <= ngsamples; ++i)
                        {
                            int cur = i < ngsamples ? sampleGrid[i * m + j] : -1;
                            if (i == ngsamples || cur != r)
                            {
                                if (r >= 0 && _jumpSegsScratch[r].samples < l)
                                {
                                    _jumpSegsScratch[r].samples = l;
                                    _jumpSegsScratch[r].startSample = i - l;
                                    _jumpSegsScratch[r].groundSegment = j;
                                }
                                if (i < ngsamples)
                                    r = cur;
                                l = 1;
                            }
                            else
                            {
                                l++;
                            }
                        }
                    }

                    for (int k = 0; k < region; ++k)
                    {
                        ref readonly var js = ref _jumpSegsScratch[k];
                        if (js.samples <= 0)
                            continue;

                        var sp = startSeg.gsamples[js.startSample].p;
                        var sq = startSeg.gsamples[js.startSample + js.samples - 1].p;
                        var endSamples = _endSegsScratch[js.groundSegment].gsamples;
                        var ep = endSamples[js.startSample].p;
                        var eq = endSamples[js.startSample + js.samples - 1].p;

                        if (Math.Min(RcVecUtils.Dist2DSqr(sp, sq), RcVecUtils.Dist2DSqr(ep, eq)) < minLenSq)
                            continue;

                        RcVec3f prev = default;
                        bool hasPrev = false;
                        for (int i = 0; i < js.samples; ++i)
                        {
                            int sIdx = js.startSample + i;
                            var p = startSeg.gsamples[sIdx].p;
                            var q = endSamples[sIdx].p;
                            if (p.X < tileMinX || p.X > tileMaxX || p.Y < tileMinY || p.Y > tileMaxY || p.Z < tileMinZ || p.Z > tileMaxZ ||
                                q.X < tileMinX || q.X > tileMaxX || q.Y < tileMinY || q.Y > tileMaxY || q.Z < tileMinZ || q.Z > tileMaxZ)
                                continue;
                            if (!hasPrev || RcVecUtils.Dist2DSqr(prev, p) > agentRadiusSq)
                            {
                                output.Add((p.RecastToSystem(), q.RecastToSystem(), agentRadius, false, 0));
                                prev = p;
                                hasPrev = true;
                            }
                        }
                    }
                }
                finally
                {
                    intPool.Return(sampleGrid);
                }
            }
        }
        finally
        {
            intPool.Return(candPolys);
            intPool.Return(polyStamp);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool HasChfWalkableInBand(
        ref RcCompactCell cellsRef,
        ref RcCompactSpan spansRef,
        ref int areasRef,
        int w,
        int h,
        float origX,
        float origY,
        float origZ,
        float invCs,
        float ch,
        float px,
        float pz,
        float minY,
        float maxY)
    {
        float fx = (px - origX) * invCs;
        float fz = (pz - origZ) * invCs;
        int gx = (int)MathF.Floor(fx);
        int gz = (int)MathF.Floor(fz);
        if ((uint)gx >= (uint)w || (uint)gz >= (uint)h)
            return false;

        ref RcCompactCell c = ref Unsafe.Add(ref cellsRef, gz * w + gx);
        int idx = c.index;
        int end = idx + c.count;
        for (int k = idx; k < end; ++k)
        {
            if (Unsafe.Add(ref areasRef, k) == RcConstants.RC_NULL_AREA)
                continue;
            float sy = origY + (Unsafe.Add(ref spansRef, k).y + 1) * ch;
            if (sy > minY && sy < maxY)
                return true;
        }

        // Check nearest adjacent cell when point is near a cell boundary (handles 1-voxel contour overhangs)
        float dx = fx - (gx + 0.5f);
        float dz = fz - (gz + 0.5f);
        if (MathF.Abs(dx) > 0.2f)
        {
            int nx = gx + (dx > 0f ? 1 : -1);
            if ((uint)nx < (uint)w)
            {
                ref RcCompactCell nc = ref Unsafe.Add(ref cellsRef, gz * w + nx);
                for (int k = nc.index, nEnd = nc.index + nc.count; k < nEnd; ++k)
                {
                    if (Unsafe.Add(ref areasRef, k) == RcConstants.RC_NULL_AREA)
                        continue;
                    float sy = origY + (Unsafe.Add(ref spansRef, k).y + 1) * ch;
                    if (sy > minY && sy < maxY)
                        return true;
                }
            }
        }
        if (MathF.Abs(dz) > 0.2f)
        {
            int nz = gz + (dz > 0f ? 1 : -1);
            if ((uint)nz < (uint)h)
            {
                ref RcCompactCell nc = ref Unsafe.Add(ref cellsRef, nz * w + gx);
                for (int k = nc.index, nEnd = nc.index + nc.count; k < nEnd; ++k)
                {
                    if (Unsafe.Add(ref areasRef, k) == RcConstants.RC_NULL_AREA)
                        continue;
                    float sy = origY + (Unsafe.Add(ref spansRef, k).y + 1) * ch;
                    if (sy > minY && sy < maxY)
                        return true;
                }
            }
        }

        return false;
    }

    private bool SampleGroundSegmentDirect(in FastGroundSegment seg, int nsamples, int hintPolyIdx, List<FastGroundSegment> endSegs, int m)
    {
        float invDenom = 1f / (nsamples - 1);
        float stepX = (seg.q.X - seg.p.X) * invDenom;
        float stepY = (seg.q.Y - seg.p.Y) * invDenom;
        float stepZ = (seg.q.Z - seg.p.Z) * invDenom;
        float segPx = seg.p.X, segPy = seg.p.Y, segPz = seg.p.Z;
        float segHeight = seg.height;
        float tileMinX = _pmesh.bmin.X, tileMaxX = _pmesh.bmax.X;
        float tileMinZ = _pmesh.bmin.Z, tileMaxZ = _pmesh.bmax.Z;
        bool anyValid = false;
        int startHintTri = 0;

        FastGroundSample[]? firstEnd = m == 1 ? endSegs[0].gsamples : null;
        for (int i = 0; i < nsamples; ++i)
        {
            var pt = new RcVec3f(segPx + i * stepX, segPy + i * stepY, segPz + i * stepZ);
            bool needSample;
            if (firstEnd != null)
            {
                needSample = firstEnd[i].validHeight;
            }
            else
            {
                needSample = false;
                for (int j = 0; j < m; ++j)
                {
                    if (endSegs[j].gsamples[i].validHeight)
                    {
                        needSample = true;
                        break;
                    }
                }
            }

            if (!needSample || pt.X < tileMinX || pt.X > tileMaxX || pt.Z < tileMinZ || pt.Z > tileMaxZ)
            {
                seg.gsamples[i] = new FastGroundSample
                {
                    p = pt,
                    validHeight = false,
                    validTrajectory = false,
                };
                continue;
            }

            bool success = SampleGroundPointDirect(pt, pt.Y, pt.Y + segHeight, hintPolyIdx, ref startHintTri, out float height);
            if (success)
                anyValid = true;
            seg.gsamples[i] = new FastGroundSample
            {
                p = new RcVec3f(pt.X, success ? height : pt.Y, pt.Z),
                validHeight = success,
                validTrajectory = false,
            };
        }

        return anyValid;
    }

    private bool SampleGroundSegmentCandPolys(in FastGroundSegment seg, int nsamples, ReadOnlySpan<int> candPolys, ReadOnlySpan<byte> chfMask)
    {
        float invDenom = 1f / (nsamples - 1);
        float stepX = (seg.q.X - seg.p.X) * invDenom;
        float stepY = (seg.q.Y - seg.p.Y) * invDenom;
        float stepZ = (seg.q.Z - seg.p.Z) * invDenom;
        float segPx = seg.p.X, segPy = seg.p.Y, segPz = seg.p.Z;
        float segHeight = seg.height;
        float tileMinX = _pmesh.bmin.X, tileMaxX = _pmesh.bmax.X;
        float tileMinZ = _pmesh.bmin.Z, tileMaxZ = _pmesh.bmax.Z;
        float[] aabb = _polyAabb!;
        var dmesh = _dmesh!;
        bool anyValid = false;
        bool useMask = !chfMask.IsEmpty;
        int candLen = candPolys.Length;
        Span<int> candLastTri = candLen <= 64 ? stackalloc int[candLen] : new int[candLen];
        candLastTri.Clear();

        for (int i = 0; i < nsamples; ++i)
        {
            var pt = new RcVec3f(segPx + i * stepX, segPy + i * stepY, segPz + i * stepZ);
            if ((useMask && chfMask[i] == 0) || pt.X < tileMinX || pt.X > tileMaxX || pt.Z < tileMinZ || pt.Z > tileMaxZ)
            {
                seg.gsamples[i] = new FastGroundSample
                {
                    p = pt,
                    validHeight = false,
                    validTrajectory = false,
                };
                continue;
            }

            float minHeight = pt.Y;
            float maxHeight = pt.Y + segHeight;
            float bestHeight = minHeight;
            bool found = false;

            for (int c = 0; c < candLen; ++c)
            {
                int p = candPolys[c];
                int ab = p * 6;
                if (pt.X < aabb[ab] || pt.X > aabb[ab + 1] ||
                    pt.Z < aabb[ab + 4] || pt.Z > aabb[ab + 5] ||
                    aabb[ab + 3] <= minHeight || aabb[ab + 2] >= maxHeight)
                    continue;

                if (TryGetPolyDetailHeight(dmesh, p, pt, ref candLastTri[c], out float h) && h > minHeight && h < maxHeight)
                {
                    minHeight = h;
                    bestHeight = h;
                    found = true;
                }
            }

            if (found)
                anyValid = true;

            seg.gsamples[i] = new FastGroundSample
            {
                p = new RcVec3f(pt.X, found ? bestHeight : pt.Y, pt.Z),
                validHeight = found,
                validTrajectory = false,
            };
        }

        return anyValid;
    }

    private bool SampleGroundPointDirect(RcVec3f pt, float minHeight, float maxHeight, int hintPolyIdx, ref int hintTri, out float bestHeight)
    {
        bestHeight = minHeight;
        if (_dmesh == null || _polyAabb == null || _gridHead == null || _nodePoly == null || _nodeNext == null)
            return false;

        bool found = false;
        float[] aabb = _polyAabb;

        if (hintPolyIdx >= 0)
        {
            int ab = hintPolyIdx * 6;
            if (pt.X >= aabb[ab] && pt.X <= aabb[ab + 1] &&
                pt.Z >= aabb[ab + 4] && pt.Z <= aabb[ab + 5] &&
                aabb[ab + 3] > minHeight && aabb[ab + 2] < maxHeight)
            {
                if (TryGetPolyDetailHeight(_dmesh, hintPolyIdx, pt, ref hintTri, out float h) && h > minHeight && h < maxHeight)
                {
                    bestHeight = h;
                    return true;
                }
            }
        }

        int bx = Math.Clamp((int)((pt.X - _gridMinX) * _gridInvX), 0, GridSize - 1);
        int bz = Math.Clamp((int)((pt.Z - _gridMinZ) * _gridInvZ), 0, GridSize - 1);

        for (int node = _gridHead[bz * GridSize + bx]; node != -1; node = _nodeNext[node])
        {
            int p = _nodePoly[node];
            if (p == hintPolyIdx)
                continue;

            int ab = p * 6;
            if (pt.X < aabb[ab] || pt.X > aabb[ab + 1] ||
                pt.Z < aabb[ab + 4] || pt.Z > aabb[ab + 5] ||
                aabb[ab + 3] <= minHeight || aabb[ab + 2] >= maxHeight)
                continue;

            int dummyTri = 0;
            if (TryGetPolyDetailHeight(_dmesh, p, pt, ref dummyTri, out float h) && h > minHeight && h < maxHeight)
            {
                minHeight = h;
                bestHeight = h;
                found = true;
            }
        }

        return found;
    }

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
    private static bool TryTriDetailHeight(float[] verts, int[] tris, int vbase, int tbase, int triIdx, float px, float pz, out float height)
    {
        int t = (tbase + triIdx) * 4;
        int ia = (vbase + tris[t + 0]) * 3;
        int ib = (vbase + tris[t + 1]) * 3;
        int ic = (vbase + tris[t + 2]) * 3;

        float ax = verts[ia], az = verts[ia + 2];
        float bx = verts[ib], bz = verts[ib + 2];
        float cx = verts[ic], cz = verts[ic + 2];

        float minX = MathF.Min(ax, MathF.Min(bx, cx)) - 1e-3f;
        float maxX = MathF.Max(ax, MathF.Max(bx, cx)) + 1e-3f;
        if (px < minX || px > maxX)
        {
            height = 0f;
            return false;
        }
        float minZ = MathF.Min(az, MathF.Min(bz, cz)) - 1e-3f;
        float maxZ = MathF.Max(az, MathF.Max(bz, cz)) + 1e-3f;
        if (pz < minZ || pz > maxZ)
        {
            height = 0f;
            return false;
        }

        float v0x = cx - ax, v0z = cz - az;
        float v1x = bx - ax, v1z = bz - az;
        float v2x = px - ax, v2z = pz - az;

        float denom = v0x * v1z - v0z * v1x;
        if (MathF.Abs(denom) < 1e-6f)
        {
            height = 0f;
            return false;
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
        if (u >= -eps && v >= -eps && (u + v) <= denom + eps)
        {
            float ay = verts[ia + 1];
            float v0y = verts[ic + 1] - ay;
            float v1y = verts[ib + 1] - ay;
            height = ay + (v0y * u + v1y * v) / denom;
            return true;
        }

        height = 0f;
        return false;
    }

    private static bool TryGetPolyDetailHeight(RcPolyMeshDetail dmesh, int pIdx, RcVec3f pos, ref int hintTri, out float height)
    {
        height = 0f;
        int dm = pIdx * 4;
        int vbase = dmesh.meshes[dm + 0];
        int tbase = dmesh.meshes[dm + 2];
        int nt = dmesh.meshes[dm + 3];
        if (nt == 0)
            return false;

        float[] verts = dmesh.verts;
        int[] tris = dmesh.tris;
        int prevHint = hintTri;
        if ((uint)prevHint < (uint)nt && TryTriDetailHeight(verts, tris, vbase, tbase, prevHint, pos.X, pos.Z, out height))
            return true;

        for (int j = 0; j < nt; ++j)
        {
            if (j == prevHint)
                continue;
            if (TryTriDetailHeight(verts, tris, vbase, tbase, j, pos.X, pos.Z, out height))
            {
                hintTri = j;
                return true;
            }
        }

        return false;
    }

    public void Dispose()
    {
        if (!_gridBuilt)
            return;
        _gridBuilt = false;
        var floatPool = BuildArrayPools.Get<float>();
        var intPool = BuildArrayPools.Get<int>();
        if (_polyAabb != null) { floatPool.Return(_polyAabb); _polyAabb = null; }
        if (_gridHead != null) { intPool.Return(_gridHead); _gridHead = null; }
        if (_nodePoly != null) { intPool.Return(_nodePoly); _nodePoly = null; }
        if (_nodeNext != null) { intPool.Return(_nodeNext); _nodeNext = null; }
    }

    private void TryEnqueueNeighbourFast(int[] sampleGrid, int m, float agentClimb, float h, int i, int j)
    {
        if (sampleGrid[i * m + j] != -1)
            return;
        var q = _endSegsScratch[j].gsamples[i];
        if (q.validTrajectory && MathF.Abs(q.p.Y - h) < agentClimb)
            _fillQueue.Enqueue((i, j));
    }

    private DtNavMeshQuery? GetOrCreateQuery(JumpLinkBuilderConfig acfg)
    {
        var key = (acfg.agentRadius, acfg.agentHeight, acfg.agentClimb);
        if (_cachedQuery != null && _cachedAgent == key)
            return _cachedQuery;
        if (_navMeshBuildFailed && _cachedAgent == key)
            return null;

        _cachedAgent = key;
        var option = new DtNavMeshCreateParams
        {
            verts = _pmesh.verts,
            vertCount = _pmesh.nverts,
            polys = _pmesh.polys,
            polyAreas = _pmesh.areas,
            polyFlags = _pmesh.flags,
            polyCount = _pmesh.npolys,
            nvp = _pmesh.nvp,
            detailMeshes = _dmesh!.meshes,
            detailVerts = _dmesh.verts,
            detailVertsCount = _dmesh.nverts,
            detailTris = _dmesh.tris,
            detailTriCount = _dmesh.ntris,
            walkableRadius = acfg.agentRadius,
            walkableHeight = acfg.agentHeight,
            walkableClimb = acfg.agentClimb,
            bmin = _pmesh.bmin,
            bmax = _pmesh.bmax,
            cs = _pmesh.cs,
            ch = _pmesh.ch,
            buildBvTree = true,
        };

        var meshData = DtNavMeshBuilder.CreateNavMeshData(option);
        if (meshData == null)
        {
            _navMeshBuildFailed = true;
            return null;
        }

        _navMeshBuildFailed = false;
        _cachedQuery = new DtNavMeshQuery(new DtNavMesh(meshData, option.nvp, 0));
        return _cachedQuery;
    }

    private static EdgeSampler CreateEdgeSampler(JumpLinkBuilderConfig acfg, JumpLinkType type, JumpEdge edge)
    {
        if (type.Bit == JumpLinkType.EDGE_CLIMB_DOWN_BIT)
        {
            var es = new EdgeSampler(edge, SharedClimbTrajectory);
            es.start.height = acfg.agentClimb * 2;
            var offset = Trans2d(es.az, es.ay, acfg.startDistance, -acfg.agentClimb);
            es.start.p = edge.sp + offset;
            es.start.q = edge.sq + offset;

            var endOffset = Trans2d(es.az, es.ay, acfg.endDistance, acfg.minHeight);
            es.end.Add(new GroundSegment
            {
                height = acfg.heightRange,
                p = edge.sp + endOffset,
                q = edge.sq + endOffset,
            });
            return es;
        }

        if (type.Bit == JumpLinkType.EDGE_JUMP_BIT)
        {
            var es = new EdgeSampler(edge, new JumpTrajectory(acfg.jumpHeight));
            es.start.height = acfg.agentClimb * 2;
            var offset = Trans2d(es.az, es.ay, acfg.startDistance, -acfg.agentClimb);
            es.start.p = edge.sp + offset;
            es.start.q = edge.sq + offset;

            float dx = acfg.endDistance - 2 * acfg.agentRadius;
            int nsamples = Math.Max(2, (int)MathF.Ceiling(dx / acfg.cellSize));
            for (int j = 0; j < nsamples; ++j)
            {
                float v = (float)j / (nsamples - 1);
                float ox = 2 * acfg.agentRadius + dx * v;
                var endOffset = Trans2d(es.az, es.ay, ox, acfg.minHeight);
                es.end.Add(new GroundSegment
                {
                    height = acfg.heightRange,
                    p = edge.sp + endOffset,
                    q = edge.sq + endOffset,
                });
            }
            return es;
        }

        throw new ArgumentException("Unsupported jump type " + type);
    }

    private static RcVec3f Trans2d(RcVec3f ax, RcVec3f ay, float px, float py) => new(
        ax.X * px + ay.X * py,
        ax.Y * px + ay.Y * py,
        ax.Z * px + ay.Z * py);

    private void SampleGround(JumpLinkBuilderConfig acfg, DtNavMeshQuery query, EdgeSampler es)
    {
        float cs = acfg.cellSize;
        float dist = MathF.Sqrt(RcVecUtils.Dist2DSqr(es.start.p, es.start.q));
        int ngsamples = Math.Max(2, (int)MathF.Ceiling(dist / cs));

        SampleGroundSegment(query, cs, es.start, ngsamples);
        for (int i = 0; i < es.end.Count; ++i)
            SampleGroundSegment(query, cs, es.end[i], ngsamples);
    }

    private void SampleGroundSegment(DtNavMeshQuery query, float cs, GroundSegment seg, int nsamples)
    {
        seg.gsamples = new GroundSample[nsamples];
        var halfExtents = new RcVec3f(cs, seg.height, cs);
        float invDenom = 1f / (nsamples - 1);

        for (int i = 0; i < nsamples; ++i)
        {
            float u = i * invDenom;
            var pt = RcVec3f.Lerp(seg.p, seg.q, u);
            _heightQuery.Reset(query, pt, pt.Y, pt.Y + seg.height);
            query.QueryPolygons(pt, halfExtents, DtQueryNoOpFilter.Shared, _heightQuery);

            bool success = _heightQuery.Found;
            float height = success ? _heightQuery.Height : pt.Y;
            seg.gsamples[i] = new GroundSample
            {
                p = new RcVec3f(pt.X, height, pt.Z),
                validHeight = success,
            };
        }
    }

    private void SampleTrajectories(JumpLinkBuilderConfig acfg, EdgeSampler es)
    {
        float stepCs = Math.Min(acfg.cellSize, acfg.cellHeight);
        int nsamples = es.start.gsamples.Length;

        for (int i = 0; i < nsamples; ++i)
        {
            var ssmp = es.start.gsamples[i];
            if (!ssmp.validHeight)
                continue;

            for (int j = 0; j < es.end.Count; ++j)
            {
                var esmp = es.end[j].gsamples[i];
                if (!esmp.validHeight)
                    continue;

                if (!SampleTrajectory(acfg, stepCs, ssmp.p, esmp.p, es.trajectory))
                    continue;

                ssmp.validTrajectory = true;
                esmp.validTrajectory = true;
            }
        }
    }

    private void EnsurePolyGrid()
    {
        if (_gridBuilt || _dmesh == null || _pmesh.npolys == 0)
            return;

        _gridBuilt = true;
        int npolys = _pmesh.npolys;
        var floatPool = BuildArrayPools.Get<float>();
        var intPool = BuildArrayPools.Get<int>();

        float[] aabb = floatPool.Rent(npolys * 6);
        int[] head = intPool.Rent(GridSize * GridSize);
        Array.Fill(head, -1, 0, GridSize * GridSize);

        int nodeCap = Math.Max(npolys * 4, 256);
        int[] nodePoly = intPool.Rent(nodeCap);
        int[] nodeNext = intPool.Rent(nodeCap);
        int nodeCount = 0;

        float bminX = _pmesh.bmin.X;
        float bminZ = _pmesh.bmin.Z;
        float spanX = MathF.Max(1e-3f, _pmesh.bmax.X - bminX);
        float spanZ = MathF.Max(1e-3f, _pmesh.bmax.Z - bminZ);
        _gridMinX = bminX;
        _gridMinZ = bminZ;
        _gridInvX = GridSize / spanX;
        _gridInvZ = GridSize / spanZ;

        float[] dverts = _dmesh.verts;
        int[] dmeshes = _dmesh.meshes;

        for (int p = 0; p < npolys; ++p)
        {
            int dm = p * 4;
            int vb = dmeshes[dm + 0];
            int nv = dmeshes[dm + 1];

            float minX = float.MaxValue, maxX = float.MinValue;
            float minY = float.MaxValue, maxY = float.MinValue;
            float minZ = float.MaxValue, maxZ = float.MinValue;

            for (int k = 0; k < nv; ++k)
            {
                int vi = (vb + k) * 3;
                float vx = dverts[vi];
                float vy = dverts[vi + 1];
                float vz = dverts[vi + 2];
                if (vx < minX) minX = vx;
                if (vx > maxX) maxX = vx;
                if (vy < minY) minY = vy;
                if (vy > maxY) maxY = vy;
                if (vz < minZ) minZ = vz;
                if (vz > maxZ) maxZ = vz;
            }

            int ab = p * 6;
            aabb[ab + 0] = minX - 1e-3f;
            aabb[ab + 1] = maxX + 1e-3f;
            aabb[ab + 2] = minY - _pmesh.ch;
            aabb[ab + 3] = maxY + _pmesh.ch;
            aabb[ab + 4] = minZ - 1e-3f;
            aabb[ab + 5] = maxZ + 1e-3f;

            if (nv < 3)
                continue;

            int bx0 = Math.Clamp((int)((minX - bminX) * _gridInvX), 0, GridSize - 1);
            int bx1 = Math.Clamp((int)((maxX - bminX) * _gridInvX), 0, GridSize - 1);
            int bz0 = Math.Clamp((int)((minZ - bminZ) * _gridInvZ), 0, GridSize - 1);
            int bz1 = Math.Clamp((int)((maxZ - bminZ) * _gridInvZ), 0, GridSize - 1);

            for (int bz = bz0; bz <= bz1; ++bz)
            {
                int rowBase = bz * GridSize;
                for (int bx = bx0; bx <= bx1; ++bx)
                {
                    if (nodeCount >= nodePoly.Length || nodeCount >= nodeNext.Length)
                    {
                        int nextCap = Math.Max(nodePoly.Length, nodeNext.Length) * 2;
                        var np2 = intPool.Rent(nextCap); Array.Copy(nodePoly, 0, np2, 0, nodeCount); intPool.Return(nodePoly); nodePoly = np2;
                        var nn2 = intPool.Rent(nextCap); Array.Copy(nodeNext, 0, nn2, 0, nodeCount); intPool.Return(nodeNext); nodeNext = nn2;
                    }
                    int cell = rowBase + bx;
                    nodePoly[nodeCount] = p;
                    nodeNext[nodeCount] = head[cell];
                    head[cell] = nodeCount++;
                }
            }
        }

        _polyAabb = aabb;
        _gridHead = head;
        _nodePoly = nodePoly;
        _nodeNext = nodeNext;
    }

    private static bool SampleClimbTrajectorySolidMinMax(Gpu.GpuTileData tileData, JumpLinkBuilderConfig acfg, float stepCs, RcVec3f pa, RcVec3f pb)
    {
        int w = tileData.Width;
        int h = tileData.Height;
        float origX = tileData.BMin.X;
        float origY = tileData.BMin.Y;
        float origZ = tileData.BMin.Z;
        float invCs = 1f / tileData.CellSize;
        float invCh = 1f / tileData.CellHeight;
        float groundTol = acfg.groundTolerance;
        float agentH = acfg.agentHeight;
        uint[] cellRanges = tileData.CellRanges;
        uint[] smm = tileData.SolidMinMax!;

        // 1. Check entire vertical drop leg at (pb.X, pb.Z) in one lookup
        int dropIx = (int)MathF.Floor((pb.X - origX) * invCs);
        int dropIz = (int)MathF.Floor((pb.Z - origZ) * invCs);
        if ((uint)dropIx < (uint)w && (uint)dropIz < (uint)h)
        {
            uint packed = cellRanges[dropIx + dropIz * w];
            int count = (int)(packed & 0xFFu);
            if (count > 0)
            {
                int offset = (int)(packed >> 8);
                int dropReqMaxGe = (int)MathF.Ceiling((MathF.Min(pa.Y, pb.Y) + groundTol - origY) * invCh);
                int dropReqMinLe = (int)MathF.Floor((MathF.Max(pa.Y, pb.Y) + agentH - origY) * invCh);
                for (int k = 0; k < count; ++k)
                {
                    uint mm = smm[offset + k];
                    if ((int)(mm >> 16) >= dropReqMaxGe && (int)(mm & 0xFFFFu) <= dropReqMinLe)
                        return false;
                }
            }
        }

        // 2. Check horizontal approach leg at constant height pa.Y
        float dx = pb.X - pa.X;
        float dz = pb.Z - pa.Z;
        float horizDist = MathF.Sqrt(dx * dx + dz * dz);
        int nHoriz = Math.Max(2, (int)MathF.Ceiling(horizDist / stepCs));
        float invDenom = 1f / (nHoriz - 1);

        int reqMaxGe = (int)MathF.Ceiling((pa.Y + groundTol - origY) * invCh);
        int reqMinLe = (int)MathF.Floor((pa.Y + agentH - origY) * invCh);
        int lastCell = -1;
        int lastOffset = 0;
        int lastCount = 0;

        for (int i = 0; i < nHoriz - 1; ++i)
        {
            float t = i * invDenom;
            int ix = (int)MathF.Floor((pa.X + dx * t - origX) * invCs);
            int iz = (int)MathF.Floor((pa.Z + dz * t - origZ) * invCs);
            if ((uint)ix >= (uint)w || (uint)iz >= (uint)h)
                continue;

            int cellIdx = ix + iz * w;
            if (cellIdx != lastCell)
            {
                lastCell = cellIdx;
                uint packed = cellRanges[cellIdx];
                lastCount = (int)(packed & 0xFFu);
                lastOffset = (int)(packed >> 8);
            }

            if (lastCount == 0)
                continue;

            for (int k = 0; k < lastCount; ++k)
            {
                uint mm = smm[lastOffset + k];
                if ((int)(mm >> 16) >= reqMaxGe && (int)(mm & 0xFFFFu) <= reqMinLe)
                    return false;
            }
        }

        return true;
    }

    private static bool SampleTrajectorySolidMinMax(Gpu.GpuTileData tileData, JumpLinkBuilderConfig acfg, float stepCs, RcVec3f pa, RcVec3f pb, Trajectory tra)
    {
        float d = RcVecUtils.Dist2D(pa, pb) + MathF.Abs(pa.Y - pb.Y);
        int nsamples = Math.Max(2, (int)MathF.Ceiling(d / stepCs));
        float invDenom = 1f / (nsamples - 1);

        int w = tileData.Width;
        int h = tileData.Height;
        float origX = tileData.BMin.X;
        float origY = tileData.BMin.Y;
        float origZ = tileData.BMin.Z;
        float invCs = 1f / tileData.CellSize;
        float invCh = 1f / tileData.CellHeight;
        float groundTol = acfg.groundTolerance;
        float agentH = acfg.agentHeight;
        uint[] cellRanges = tileData.CellRanges;
        uint[] smm = tileData.SolidMinMax!;

        int lastCell = -1;
        int lastOffset = 0;
        int lastCount = 0;

        int mid = nsamples >= 3 ? (nsamples >> 1) : -1;
        if (mid >= 0)
        {
            var mp = tra.Apply(pa, pb, mid * invDenom);
            int ix = (int)MathF.Floor((mp.X - origX) * invCs);
            int iz = (int)MathF.Floor((mp.Z - origZ) * invCs);
            if ((uint)ix < (uint)w && (uint)iz < (uint)h)
            {
                lastCell = ix + iz * w;
                uint packed = cellRanges[lastCell];
                lastCount = (int)(packed & 0xFFu);
                lastOffset = (int)(packed >> 8);
                if (lastCount > 0)
                {
                    int reqMaxGe = (int)MathF.Ceiling((mp.Y + groundTol - origY) * invCh);
                    int reqMinLe = (int)MathF.Floor((mp.Y + agentH - origY) * invCh);
                    for (int k = 0; k < lastCount; ++k)
                    {
                        uint mm = smm[lastOffset + k];
                        if ((int)(mm >> 16) >= reqMaxGe && (int)(mm & 0xFFFFu) <= reqMinLe)
                            return false;
                    }
                }
            }
        }

        for (int i = 0; i < nsamples; ++i)
        {
            if (i == mid)
                continue;

            var p = tra.Apply(pa, pb, i * invDenom);
            int ix = (int)MathF.Floor((p.X - origX) * invCs);
            int iz = (int)MathF.Floor((p.Z - origZ) * invCs);
            if ((uint)ix >= (uint)w || (uint)iz >= (uint)h)
                continue;

            int cellIdx = ix + iz * w;
            if (cellIdx != lastCell)
            {
                lastCell = cellIdx;
                uint packed = cellRanges[cellIdx];
                lastCount = (int)(packed & 0xFFu);
                lastOffset = (int)(packed >> 8);
            }

            if (lastCount == 0)
                continue;

            int reqMaxGe = (int)MathF.Ceiling((p.Y + groundTol - origY) * invCh);
            int reqMinLe = (int)MathF.Floor((p.Y + agentH - origY) * invCh);
            for (int k = 0; k < lastCount; ++k)
            {
                uint mm = smm[lastOffset + k];
                if ((int)(mm >> 16) >= reqMaxGe && (int)(mm & 0xFFFFu) <= reqMinLe)
                    return false;
            }
        }

        return true;
    }

    private bool SampleTrajectory(JumpLinkBuilderConfig acfg, float stepCs, RcVec3f pa, RcVec3f pb, Trajectory tra)
    {
        float d = RcVecUtils.Dist2D(pa, pb) + MathF.Abs(pa.Y - pb.Y);
        int nsamples = Math.Max(2, (int)MathF.Ceiling(d / stepCs));
        float invDenom = 1f / (nsamples - 1);

        for (int i = 0; i < nsamples; ++i)
        {
            float u = i * invDenom;
            var p = tra.Apply(pa, pb, u);
            if (CheckHeightfieldCollision(p.X, p.Y + acfg.groundTolerance, p.Y + acfg.agentHeight, p.Z))
                return false;
        }
        return true;
    }

    private bool CheckHeightfieldCollision(float x, float ymin, float ymax, float z)
    {
        if (_tileData != null)
        {
            int w = _tileData.Width;
            int h = _tileData.Height;
            int ix = (int)MathF.Floor((x - _tileData.BMin.X) / _tileData.CellSize);
            int iz = (int)MathF.Floor((z - _tileData.BMin.Z) / _tileData.CellSize);

            if ((uint)ix >= (uint)w || (uint)iz >= (uint)h)
                return false;

            uint packed = _tileData.CellRanges[ix + iz * w];
            int count = (int)(packed & 0xFFu);
            if (count == 0)
                return false;

            int offset = (int)(packed >> 8);
            float origY = _tileData.BMin.Y;
            float ch = _tileData.CellHeight;
            if (_tileData.SolidMinMax != null)
            {
                uint[] smm = _tileData.SolidMinMax;
                for (int k = 0; k < count; ++k)
                {
                    uint mm = smm[offset + k];
                    float symin = origY + (int)(mm & 0xFFFFu) * ch;
                    float symax = origY + (int)(mm >> 16) * ch;
                    if (!(ymin > symax || ymax < symin))
                        return true;
                }
                return false;
            }
            for (int k = 0; k < count; ++k)
            {
                ref readonly var ms = ref _tileData.MergedSpans[offset + k];
                float symin = origY + ms.Smin * ch;
                float symax = origY + ms.Smax * ch;
                if (!(ymin > symax || ymax < symin))
                    return true;
            }
            return false;
        }

        var solid = _solid!;
        int sw = solid.width;
        int sh = solid.height;
        float scs = solid.cs;
        float sch = solid.ch;
        var orig = solid.bmin;
        int six = (int)MathF.Floor((x - orig.X) / scs);
        int siz = (int)MathF.Floor((z - orig.Z) / scs);

        if ((uint)six >= (uint)sw || (uint)siz >= (uint)sh)
            return false;

        var spanIndex = solid.spans[six + siz * sw];
        while (spanIndex != 0)
        {
            ref var s = ref solid.Span(spanIndex);
            float symin = orig.Y + s.smin * sch;
            float symax = orig.Y + s.smax * sch;
            if (!(ymin > symax || ymax < symin))
                return true;
            spanIndex = s.next;
        }

        return false;
    }

    private JumpSegment[] BuildJumpSegments(JumpLinkBuilderConfig acfg, EdgeSampler es)
    {
        int m = es.end.Count;
        int n = es.end[0].gsamples.Length;
        var sampleGrid = new int[n * m];
        Array.Fill(sampleGrid, -1);

        int region = 0;
        for (int j = 0; j < m; ++j)
        {
            var gsamples = es.end[j].gsamples;
            for (int i = 0; i < n; ++i)
            {
                int idx = i * m + j;
                if (sampleGrid[idx] != -1)
                    continue;

                if (!gsamples[i].validTrajectory)
                {
                    sampleGrid[idx] = -2;
                    continue;
                }

                _fillQueue.Clear();
                _fillQueue.Enqueue((i, j));
                while (_fillQueue.TryDequeue(out var ij))
                {
                    int ci = ij.i;
                    int cj = ij.j;
                    int cIdx = ci * m + cj;
                    if (sampleGrid[cIdx] != -1)
                        continue;

                    sampleGrid[cIdx] = region;
                    float h = es.end[cj].gsamples[ci].p.Y;
                    if (ci + 1 < n) TryEnqueueNeighbour(es, sampleGrid, m, acfg.agentClimb, h, ci + 1, cj);
                    if (ci > 0) TryEnqueueNeighbour(es, sampleGrid, m, acfg.agentClimb, h, ci - 1, cj);
                    if (cj + 1 < m) TryEnqueueNeighbour(es, sampleGrid, m, acfg.agentClimb, h, ci, cj + 1);
                    if (cj > 0) TryEnqueueNeighbour(es, sampleGrid, m, acfg.agentClimb, h, ci, cj - 1);
                }
                region++;
            }
        }

        var jumpSegments = new JumpSegment[region];
        for (int i = 0; i < jumpSegments.Length; ++i)
            jumpSegments[i] = new JumpSegment();

        for (int j = 0; j < m; ++j)
        {
            int l = 0;
            int r = -2;
            for (int i = 0; i <= n; ++i)
            {
                int cur = i < n ? sampleGrid[i * m + j] : -1;
                if (i == n || cur != r)
                {
                    if (r >= 0 && jumpSegments[r].samples < l)
                    {
                        jumpSegments[r].samples = l;
                        jumpSegments[r].startSample = i - l;
                        jumpSegments[r].groundSegment = j;
                    }
                    if (i < n)
                        r = cur;
                    l = 1;
                }
                else
                {
                    l++;
                }
            }
        }

        return jumpSegments;
    }

    private void TryEnqueueNeighbour(EdgeSampler es, int[] sampleGrid, int m, float agentClimb, float h, int i, int j)
    {
        if (sampleGrid[i * m + j] != -1)
            return;
        var q = es.end[j].gsamples[i];
        if (q.validTrajectory && MathF.Abs(q.p.Y - h) < agentClimb)
            _fillQueue.Enqueue((i, j));
    }

    private static void AppendJumpLinks(JumpLinkBuilderConfig acfg, EdgeSampler es, JumpSegment[] jumpSegments, List<JumpLink> links)
    {
        float minLenSq = 4 * acfg.agentRadius * acfg.agentRadius;
        for (int k = 0; k < jumpSegments.Length; ++k)
        {
            var js = jumpSegments[k];
            if (js.samples <= 0)
                continue;

            var sp = es.start.gsamples[js.startSample].p;
            var sq = es.start.gsamples[js.startSample + js.samples - 1].p;
            var end = es.end[js.groundSegment];
            var ep = end.gsamples[js.startSample].p;
            var eq = end.gsamples[js.startSample + js.samples - 1].p;

            if (Math.Min(RcVecUtils.Dist2DSqr(sp, sq), RcVecUtils.Dist2DSqr(ep, eq)) < minLenSq)
                continue;

            var link = new JumpLink
            {
                startSamples = RcArrays.CopyOf(es.start.gsamples, js.startSample, js.samples),
                endSamples = RcArrays.CopyOf(end.gsamples, js.startSample, js.samples),
                start = es.start,
                end = end,
                trajectory = es.trajectory,
            };

            for (int j = 0; j < link.nspine; ++j)
            {
                float u = (float)j / (link.nspine - 1);
                var p = es.trajectory.Apply(sp, ep, u);
                link.spine0[j * 3] = p.X;
                link.spine0[j * 3 + 1] = p.Y;
                link.spine0[j * 3 + 2] = p.Z;

                p = es.trajectory.Apply(sq, eq, u);
                link.spine1[j * 3] = p.X;
                link.spine1[j * 3 + 1] = p.Y;
                link.spine1[j * 3 + 2] = p.Z;
            }

            links.Add(link);
        }
    }
}
