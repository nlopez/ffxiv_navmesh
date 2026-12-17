using DotRecast.Core;
using DotRecast.Core.Numerics;
using DotRecast.Detour;
using DotRecast.Detour.Extras.Jumplink;
using DotRecast.Recast;
using System;
using System.Buffers;
using System.Collections.Generic;
using System.Numerics;

namespace Navmesh;

/// <summary>
/// Drop-in replacement for DotRecast's JumpLinkBuilder that builds the tile's
/// DtNavMesh + BVTree once per tile instead of once per border edge, and supports
/// zero-allocation connection extraction against either RcHeightfield or GpuTileData.
/// </summary>
internal sealed class FastJumpLinkBuilder
{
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
    private readonly RcPolyMesh _pmesh;
    private readonly RcPolyMeshDetail? _dmesh;
    private readonly JumpEdge[] _edges;
    private readonly GroundHeightQuery _heightQuery = new();
    private readonly Queue<(int i, int j)> _fillQueue = new();

    private readonly List<FastGroundSegment> _endSegsScratch = new();
    private FastGroundSample[] _startSamplesScratch = [];
    private FastGroundSample[][] _endSamplesPool = [];
    private FastJumpSegment[] _jumpSegsScratch = [];

    private DtNavMeshQuery? _cachedQuery;
    private (float radius, float height, float climb) _cachedAgent;
    private bool _navMeshBuildFailed;

    public FastJumpLinkBuilder(RcHeightfield solid, RcPolyMesh pmesh, RcPolyMeshDetail? dmesh)
    {
        _solid = solid;
        _pmesh = pmesh;
        _dmesh = dmesh;
        _edges = new EdgeExtractor().ExtractEdges(pmesh);
    }

    internal FastJumpLinkBuilder(Gpu.GpuTileData tileData, RcPolyMesh pmesh, RcPolyMeshDetail? dmesh)
    {
        _tileData = tileData;
        _pmesh = pmesh;
        _dmesh = dmesh;
        _edges = new EdgeExtractor().ExtractEdges(pmesh);
    }

    public List<JumpLink> Build(JumpLinkBuilderConfig acfg, JumpLinkType type)
    {
        if (_edges.Length == 0 || _pmesh.npolys == 0 || _dmesh == null)
            return [];

        var query = GetOrCreateQuery(acfg);
        if (query == null)
            return [];

        var links = new List<JumpLink>();
        for (int eIdx = 0; eIdx < _edges.Length; ++eIdx)
        {
            var es = CreateEdgeSampler(acfg, type, _edges[eIdx]);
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
        if (_edges.Length == 0 || _pmesh.npolys == 0 || _dmesh == null)
            return;

        var query = GetOrCreateQuery(acfg);
        if (query == null)
            return;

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

        for (int eIdx = 0; eIdx < _edges.Length; ++eIdx)
        {
            var edge = _edges[eIdx];
            var ax = RcVec3f.Normalize(RcVec3f.Subtract(edge.sq, edge.sp));
            var az = RcVec3f.Normalize(new RcVec3f(ax.Z, 0, -ax.X));
            var ay = new RcVec3f(0, 1, 0);

            var startOffset = Trans2d(az, ay, acfg.startDistance, -acfg.agentClimb);
            var startSeg = new FastGroundSegment
            {
                height = acfg.agentClimb * 2f,
                p = edge.sp + startOffset,
                q = edge.sq + startOffset,
            };

            _endSegsScratch.Clear();
            if (type.Bit == JumpLinkType.EDGE_CLIMB_DOWN_BIT)
            {
                var endOffset = Trans2d(az, ay, acfg.endDistance, acfg.minHeight);
                _endSegsScratch.Add(new FastGroundSegment
                {
                    height = acfg.heightRange,
                    p = edge.sp + endOffset,
                    q = edge.sq + endOffset,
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
                        p = edge.sp + endOffset,
                        q = edge.sq + endOffset,
                    });
                }
            }

            float dist = MathF.Sqrt(RcVecUtils.Dist2DSqr(startSeg.p, startSeg.q));
            int ngsamples = Math.Max(2, (int)MathF.Ceiling(dist / cs));

            if (_startSamplesScratch.Length < ngsamples)
                _startSamplesScratch = new FastGroundSample[ngsamples];
            startSeg.gsamples = _startSamplesScratch;
            SampleGroundSegmentFast(query, cs, startSeg, ngsamples);

            int m = _endSegsScratch.Count;
            if (_endSamplesPool.Length < m)
            {
                int oldLen = _endSamplesPool.Length;
                Array.Resize(ref _endSamplesPool, m);
                for (int j = oldLen; j < m; ++j)
                    _endSamplesPool[j] = [];
            }

            for (int j = 0; j < m; ++j)
            {
                if (_endSamplesPool[j].Length < ngsamples)
                    _endSamplesPool[j] = new FastGroundSample[ngsamples];
                var seg = _endSegsScratch[j];
                seg.gsamples = _endSamplesPool[j];
                SampleGroundSegmentFast(query, cs, seg, ngsamples);
                _endSegsScratch[j] = seg;
            }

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

                    if (!SampleTrajectory(acfg, stepCs, sp, endArr[i].p, trajectory))
                        continue;

                    startSeg.gsamples[i].validTrajectory = true;
                    endArr[i].validTrajectory = true;
                }
            }

            int gridCount = ngsamples * m;
            var intPool = BuildArrayPools.Get<int>();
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
                    for (int i = 0; i < js.samples; ++i)
                    {
                        int sIdx = js.startSample + i;
                        var p = startSeg.gsamples[sIdx].p;
                        var q = endSamples[sIdx].p;
                        if (i == 0 || RcVecUtils.Dist2DSqr(prev, p) > agentRadiusSq)
                        {
                            output.Add((p.RecastToSystem(), q.RecastToSystem(), agentRadius, false, 0));
                            prev = p;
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

    private void SampleGroundSegmentFast(DtNavMeshQuery query, float cs, in FastGroundSegment seg, int nsamples)
    {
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
            seg.gsamples[i] = new FastGroundSample
            {
                p = new RcVec3f(pt.X, height, pt.Z),
                validHeight = success,
                validTrajectory = false,
            };
        }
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
