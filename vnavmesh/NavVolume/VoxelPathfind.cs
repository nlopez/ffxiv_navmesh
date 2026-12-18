using System;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Threading;

namespace Navmesh.NavVolume;

public class VoxelPathfind
{
    public struct Node
    {
        public float GScore;
        public float HScore;
        public ulong Voxel; // voxel map index corresponding to this node
        public int ParentIndex; // index in the node list of the node we entered from
        public int OpenHeapIndex; // -1 if in closed list, otherwise index in open list
        public Vector3 Position;
    }

    private readonly VoxelMap _volume;
    private readonly VoxelMap.Level _l0Desc;
    private readonly VoxelMap.Level _l1Desc;
    private readonly VoxelMap.Level _l2Desc;
    private List<Node> _nodes = new(); // grow only (TODO: consider chunked vector)
    private Dictionary<ulong, int> _nodeLookup = new(); // voxel -> node index
    private List<int> _openList = new(); // heap containing node indices
    private int _bestNodeIndex;
    private ulong _goalVoxel;
    private Vector3 _goalPos;
    private Vector3 _goalLosPos;
    private bool _useRaycast;
    private bool _allowReopen = false; // this is extremely expensive and doesn't seem to actually improve the result
    private float _raycastLimitSq = float.MaxValue;
    private float _heuristicWeight = 0.999f;
    private Organic.FlightProfile? _flightProfile;
    private Vector3 _avoidCenter;
    private float _avoidRadius;
    private float _avoidRadiusSq;
    private float _minAvoidDistSq; // don't go closer to center than this (start dist if inside, else full radius)

    public VoxelMap Volume => _volume;
    public Span<Node> NodeSpan => CollectionsMarshal.AsSpan(_nodes);
    public bool ReachedGoal => _nodes.Count > 0 && _nodes[_bestNodeIndex].Voxel == _goalVoxel;

    public VoxelPathfind(VoxelMap volume)
    {
        _volume = volume;
        _l0Desc = volume.Levels[0];
        _l1Desc = volume.Levels[1];
        _l2Desc = volume.Levels[2];
    }

    public List<(ulong voxel, Vector3 p)> FindPath(ulong fromVoxel, ulong toVoxel, Vector3 fromPos, Vector3 toPos, bool useRaycast, bool returnIntermediatePoints, CancellationToken cancel, Vector3? avoidCenter = null, float avoidRadius = 0, Organic.FlightProfile? flightProfile = null)
    {
        _useRaycast = useRaycast;
        _flightProfile = flightProfile;
        _heuristicWeight = flightProfile != null ? flightProfile.HeuristicWeight : 0.999f;
        _raycastLimitSq = flightProfile != null && flightProfile.UseAnisotropicLimits ? 32f * 32f : float.MaxValue;
        _avoidCenter = avoidCenter ?? default;
        _avoidRadius = avoidRadius > 0 && avoidCenter.HasValue ? avoidRadius : 0;
        _avoidRadiusSq = _avoidRadius * _avoidRadius;
        _minAvoidDistSq = _avoidRadius > 0 ? MathF.Min(_avoidRadiusSq, FlatDistSq(fromPos)) : 0;

        if (_avoidRadius > 0)
        {
            // Identical to a normal pathfind when the straight line never enters the disc
            if (!SegmentViolatesAvoid(fromPos, toPos))
                return FindPathUnavoided(fromVoxel, toVoxel, fromPos, toPos, useRaycast, returnIntermediatePoints, cancel);

            // Hard guarantee without searching around the whole cylinder: corridor of short normal pathfinds
            if (TryFindPathAroundAvoid(fromVoxel, toVoxel, fromPos, toPos, useRaycast, returnIntermediatePoints, cancel) is { Count: > 0 } around)
                return around;
        }

        // fallback to A* when there's terrain blocks
        Start(fromVoxel, toVoxel, fromPos, toPos);
        Execute(cancel);
        return BuildPathToVisitedNode(_bestNodeIndex, returnIntermediatePoints);
    }

    private List<(ulong voxel, Vector3 p)> FindPathUnavoided(ulong fromVoxel, ulong toVoxel, Vector3 fromPos, Vector3 toPos, bool useRaycast, bool returnIntermediatePoints, CancellationToken cancel)
    {
        var savedRadius = _avoidRadius;
        var savedMin = _minAvoidDistSq;
        _avoidRadius = 0;
        _minAvoidDistSq = 0;
        _useRaycast = useRaycast;
        try
        {
            Start(fromVoxel, toVoxel, fromPos, toPos);
            Execute(cancel);
            return BuildPathToVisitedNode(_bestNodeIndex, returnIntermediatePoints);
        }
        finally
        {
            _avoidRadius = savedRadius;
            _minAvoidDistSq = savedMin;
        }
    }

    private List<(ulong voxel, Vector3 p)>? TryFindPathAroundAvoid(ulong fromVoxel, ulong toVoxel, Vector3 fromPos, Vector3 toPos, bool useRaycast, bool returnIntermediatePoints, CancellationToken cancel)
    {
        if (BuildAroundAvoidWaypoints(fromPos, toPos) is not { Count: > 1 } corners)
            return null;

        var merged = new List<(ulong voxel, Vector3 p)> { (fromVoxel, fromPos) };
        var curPos = fromPos;
        var curVoxel = fromVoxel;
        for (var i = 1; i < corners.Count; ++i)
        {
            cancel.ThrowIfCancellationRequested();
            var nextPos = corners[i];
            var nextVoxel = i == corners.Count - 1 ? toVoxel : VoxelAt(nextPos);
            if (nextVoxel == VoxelMap.InvalidVoxel)
                return null;

            // prefer LoS along the geometric corridor, otherwise pathfind and make sure it still clears
            List<(ulong voxel, Vector3 p)> leg;
            if (!SegmentViolatesAvoid(curPos, nextPos) && VoxelSearch.LineOfSight(_volume, curVoxel, nextVoxel, curPos, nextPos))
            {
                leg = [(nextVoxel, nextPos)];
            }
            else
            {
                leg = FindPathUnavoided(curVoxel, nextVoxel, curPos, nextPos, useRaycast, returnIntermediatePoints, cancel);
                if (leg.Count == 0 || PathViolatesAvoid(leg))
                    return null;
                leg.RemoveAt(0); // already have curPos in merged
                if (leg.Count == 0 || (leg[^1].p - nextPos).LengthSquared() > 0.01f)
                    leg.Add((nextVoxel, nextPos));
            }

            merged.AddRange(leg);
            curPos = nextPos;
            curVoxel = nextVoxel;
        }

        if (merged.Count == 0 || (merged[^1].p - toPos).LengthSquared() > 0.01f)
            merged.Add((toVoxel, toPos));
        return PathViolatesAvoid(merged) ? null : merged;
    }

    private bool PathViolatesAvoid(List<(ulong voxel, Vector3 p)> path)
    {
        for (var i = 1; i < path.Count; ++i)
        {
            if (SegmentViolatesAvoid(path[i - 1].p, path[i].p))
                return true;
        }
        return false;
    }

    private List<Vector3>? BuildAroundAvoidWaypoints(Vector3 from, Vector3 to)
    {
        var r = MathF.Sqrt(_minAvoidDistSq) * 1.02f;
        if (r < 0.1f)
            return null;

        var c = _avoidCenter;
        var start = PushOutOfAvoid(from, r);
        var end = PushOutOfAvoid(to, r);

        if (!TryCircleTangentsXZ(start, c, r, out var s1, out var s2))
            return null;
        if (!TryCircleTangentsXZ(end, c, r, out var e1, out var e2))
            return null;

        // match Y along the corridor
        s1.Y = start.Y;
        s2.Y = start.Y;
        e1.Y = end.Y;
        e2.Y = end.Y;

        List<Vector3>? best = null;
        var bestLen = float.MaxValue;
        foreach (var (ts, te) in new[] { (s1, e1), (s1, e2), (s2, e1), (s2, e2) })
        {
            var path = new List<Vector3> { from };
            if ((from - start).LengthSquared() > 0.01f)
                path.Add(start);
            path.Add(ts);
            SampleCircleArc(ts, te, c, r, start.Y, end.Y, path);
            path.Add(te);
            if ((end - to).LengthSquared() > 0.01f)
                path.Add(end);
            path.Add(to);

            // only keep corridors whose straight legs stay outside the disc
            var ok = true;
            for (var i = 1; i < path.Count; ++i)
            {
                if (SegmentViolatesAvoid(path[i - 1], path[i]))
                {
                    ok = false;
                    break;
                }
            }
            if (!ok)
                continue;

            var len = 0f;
            for (var i = 1; i < path.Count; ++i)
                len += (path[i] - path[i - 1]).Length();
            if (len < bestLen)
            {
                bestLen = len;
                best = path;
            }
        }
        return best;
    }

    private Vector3 PushOutOfAvoid(Vector3 p, float r)
    {
        var dx = p.X - _avoidCenter.X;
        var dz = p.Z - _avoidCenter.Z;
        var dSq = dx * dx + dz * dz;
        if (dSq >= _minAvoidDistSq)
            return p;
        if (dSq < 1e-6f)
        {
            dx = 1;
            dz = 0;
            dSq = 1;
        }
        var scale = r / MathF.Sqrt(dSq);
        return new Vector3(_avoidCenter.X + dx * scale, p.Y, _avoidCenter.Z + dz * scale);
    }

    private static bool TryCircleTangentsXZ(Vector3 p, Vector3 c, float r, out Vector3 t1, out Vector3 t2)
    {
        t1 = t2 = default;
        var dx = p.X - c.X;
        var dz = p.Z - c.Z;
        var dSq = dx * dx + dz * dz;
        if (dSq <= r * r + 1e-3f)
            return false;

        var inv = r * r / dSq;
        var h = r * MathF.Sqrt(dSq - r * r) / dSq;
        var mx = c.X + inv * dx;
        var mz = c.Z + inv * dz;
        t1 = new Vector3(mx - h * dz, p.Y, mz + h * dx);
        t2 = new Vector3(mx + h * dz, p.Y, mz - h * dx);
        return true;
    }

    private static void SampleCircleArc(Vector3 from, Vector3 to, Vector3 c, float r, float y0, float y1, List<Vector3> path)
    {
        var a0 = MathF.Atan2(from.Z - c.Z, from.X - c.X);
        var a1 = MathF.Atan2(to.Z - c.Z, to.X - c.X);
        var dccw = a1 - a0;
        while (dccw < 0)
            dccw += MathF.PI * 2;
        var dcw = dccw - MathF.PI * 2;
        var delta = MathF.Abs(dcw) < dccw ? dcw : dccw;
        // keep chords outside the avoid radius: r*cos(δ/2) >= r/1.02 -> δ ~< 22°, use 15°
        var steps = Math.Max(1, (int)MathF.Ceiling(MathF.Abs(delta) / (MathF.PI / 12)));
        for (var i = 1; i < steps; ++i)
        {
            var t = (float)i / steps;
            var a = a0 + delta * t;
            path.Add(new Vector3(c.X + r * MathF.Cos(a), y0 + (y1 - y0) * t, c.Z + r * MathF.Sin(a)));
        }
    }

    private ulong VoxelAt(Vector3 p)
    {
        var leaf = _volume.FindLeafVoxel(p);
        if (leaf.empty)
            return leaf.voxel;
        return VoxelSearch.FindNearestEmptyVoxel(_volume, p, new Vector3(5, 5, 5));
    }

    private bool SegmentViolatesAvoid(Vector3 a, Vector3 b)
        => _avoidRadius > 0 && SegmentMinDistSqXZ(a, b) + 1e-3f < _minAvoidDistSq;

    public void Start(ulong fromVoxel, ulong toVoxel, Vector3 fromPos, Vector3 toPos)
    {
        _nodes.Clear();
        _nodeLookup.Clear();
        _openList.Clear();
        _bestNodeIndex = 0;
        if (fromVoxel == VoxelMap.InvalidVoxel || toVoxel == VoxelMap.InvalidVoxel)
        {
            Service.Log.Error($"Bad input cells: {fromVoxel:X} -> {toVoxel:X}");
            return;
        }

        _goalVoxel = toVoxel;
        _goalPos = toPos;
        var goalLeaf = _volume.FindLeafVoxel(toPos);
        _goalLosPos = goalLeaf.voxel == toVoxel && goalLeaf.empty
            ? toPos
            : VoxelSearch.FindClosestVoxelPoint(_volume, toVoxel, toPos);

        _nodes.Add(new() { HScore = HeuristicDistance(fromVoxel, fromPos), Voxel = fromVoxel, ParentIndex = 0, OpenHeapIndex = -1, Position = fromPos }); // start's parent is self
        _nodeLookup[fromVoxel] = 0;
        AddToOpen(0);
        //Service.Log.Debug($"volume pathfind: {fromPos} ({fromVoxel:X}) to {toPos} ({toVoxel:X})");
    }

    public void Execute(CancellationToken cancel, int maxSteps = 250000)
    {
        if (_nodes.Count == 0)
            return;

        float invWeight = _heuristicWeight > 1e-4f ? 1f / _heuristicWeight : 1f;
        float bestH = _nodes[_bestNodeIndex].HScore;
        float minImproveH = 0.5f * _heuristicWeight;
        int stepsSinceImprove = 0;

        for (int i = 0; i < maxSteps; ++i)
        {
            if (!ExecuteStep())
                return;

            float curBestH = _nodes[_bestNodeIndex].HScore;
            if (curBestH <= 0f)
                return;
            if (curBestH + minImproveH < bestH)
            {
                bestH = curBestH;
                stepsSinceImprove = 0;
            }
            else
            {
                ++stepsSinceImprove;
                float bestDist = bestH * invWeight;
                int stagnationLimit = bestDist <= 8.0f ? 20000 : bestDist <= 24.0f ? 35000 : 60000;
                if (stepsSinceImprove >= stagnationLimit)
                    return;
            }

            if ((i & 0x3ff) == 0)
                cancel.ThrowIfCancellationRequested();
        }
    }

    // returns whether search is to be terminated; on success, first node of the open list would contain found goal
    public bool ExecuteStep()
    {
        var nodeSpan = NodeSpan;
        if (_openList.Count == 0 || nodeSpan[_bestNodeIndex].HScore <= 0)
            return false;

        var curNodeIndex = PopMinOpen();
        ref var curNode = ref nodeSpan[curNodeIndex];
        //Service.Log.Debug($"volume pathfind: considering {curNode.Voxel:X} (#{curNodeIndex}), g={curNode.GScore:f3}, h={curNode.HScore:f3}");

        var curVoxel = curNode.Voxel;
        var l0Index = VoxelMap.DecodeIndex(ref curVoxel); // should always be valid
        var l1Index = VoxelMap.DecodeIndex(ref curVoxel);
        var l2Index = VoxelMap.DecodeIndex(ref curVoxel);
        var l0Coords = _l0Desc.IndexToVoxel(l0Index);
        var l1Coords = _l1Desc.IndexToVoxel(l1Index); // not valid if l1 is invalid
        var l2Coords = _l2Desc.IndexToVoxel(l2Index); // not valid if l2 is invalid

        VisitNeighbours(curNodeIndex, l0Index, l1Index, l2Index, l0Coords, l1Coords, l2Coords, 0, -1, 0);
        VisitNeighbours(curNodeIndex, l0Index, l1Index, l2Index, l0Coords, l1Coords, l2Coords, 0, +1, 0);
        VisitNeighbours(curNodeIndex, l0Index, l1Index, l2Index, l0Coords, l1Coords, l2Coords, -1, 0, 0);
        VisitNeighbours(curNodeIndex, l0Index, l1Index, l2Index, l0Coords, l1Coords, l2Coords, +1, 0, 0);
        VisitNeighbours(curNodeIndex, l0Index, l1Index, l2Index, l0Coords, l1Coords, l2Coords, 0, 0, -1);
        VisitNeighbours(curNodeIndex, l0Index, l1Index, l2Index, l0Coords, l1Coords, l2Coords, 0, 0, +1);
        return true;
    }

    public List<(ulong voxel, Vector3 p)> BuildPathToNode(int nodeIndex, bool returnIntermediatePoints = false)
        => BuildPathToVisitedNode(nodeIndex, returnIntermediatePoints);

    private List<(ulong voxel, Vector3 p)> BuildPathToVisitedNode(int nodeIndex, bool returnIntermediatePoints)
    {
        var res = new List<(ulong voxel, Vector3 p)>();
        if (nodeIndex < _nodes.Count)
        {
            var nodeSpan = NodeSpan;
            ref var lastNode = ref nodeSpan[nodeIndex];
            res.Add((lastNode.Voxel, lastNode.Position));
            //Service.Log.Debug($"volume pathfind: backpath from {lastNode.Voxel:X} (#{nodeIndex})");
            while (nodeSpan[nodeIndex].ParentIndex != nodeIndex)
            {
                ref var prevNode = ref nodeSpan[nodeIndex];
                var nextIndex = prevNode.ParentIndex;
                ref var nextNode = ref nodeSpan[nextIndex];
                //Service.Log.Debug($"volume pathfind: backpath next {nextNode.Voxel:X} (#{nextIndex})");
                if (returnIntermediatePoints)
                {
                    var delta = nextNode.Position - prevNode.Position;
                    foreach (var v in VoxelSearch.EnumerateVoxelsInLine(_volume, prevNode.Voxel, nextNode.Voxel, prevNode.Position, nextNode.Position))
                    {
                        //Service.Log.Debug($"volume pathfind: intermediate {v}");
                        res.Add((v.voxel, prevNode.Position + v.t * delta));
                    }
                }
                else
                {
                    res.Add((nextNode.Voxel, nextNode.Position));
                }
                nodeIndex = nextIndex;
            }
            res.Reverse();
        }
        return res;
    }

    private void VisitNeighbours(int parentIndex, ushort l0Index, ushort l1Index, ushort l2Index, (int x, int y, int z) l0Coords, (int x, int y, int z) l1Coords, (int x, int y, int z) l2Coords, int dx, int dy, int dz)
    {
        if (l2Index != VoxelMap.IndexLevelMask)
        {
            // starting from L2 node
            var l2Neighbour = (l2Coords.x + dx, l2Coords.y + dy, l2Coords.z + dz);
            if (_l2Desc.InBounds(l2Neighbour))
            {
                // L2->L2 in same L1 tile
                var neighbourVoxel = VoxelMap.EncodeIndex(_l2Desc.VoxelToIndex(l2Neighbour));
                neighbourVoxel = VoxelMap.EncodeIndex(l1Index, neighbourVoxel);
                neighbourVoxel = VoxelMap.EncodeIndex(l0Index, neighbourVoxel);
                if (_volume.IsEmpty(neighbourVoxel))
                    VisitNeighbour(parentIndex, neighbourVoxel);
                return;
            }
        }

        if (l1Index != VoxelMap.IndexLevelMask)
        {
            // starting from L1 node -or- L2 node at the boundary
            var l1Neighbour = (l1Coords.x + dx, l1Coords.y + dy, l1Coords.z + dz);
            if (_l1Desc.InBounds(l1Neighbour))
            {
                // L1/L2->L1 in same L0 tile
                var neighbourVoxel = VoxelMap.EncodeIndex(_l1Desc.VoxelToIndex(l1Neighbour));
                neighbourVoxel = VoxelMap.EncodeIndex(l0Index, neighbourVoxel);
                if (_volume.IsEmpty(neighbourVoxel))
                {
                    VisitNeighbour(parentIndex, neighbourVoxel);
                }
                else if (l2Index != VoxelMap.IndexLevelMask)
                {
                    // L2->L2 across L1 border (but in same L0)
                    int l2X = dx == 0 ? l2Coords.x : dx > 0 ? 0 : _l2Desc.NumCellsX - 1;
                    int l2Y = dy == 0 ? l2Coords.y : dy > 0 ? 0 : _l2Desc.NumCellsY - 1;
                    int l2Z = dz == 0 ? l2Coords.z : dz > 0 ? 0 : _l2Desc.NumCellsZ - 1;
                    var l2NeighbourVoxel = VoxelMap.EncodeSubIndex(neighbourVoxel, _l2Desc.VoxelToIndex(l2X, l2Y, l2Z), 2);
                    if (_volume.IsEmpty(l2NeighbourVoxel))
                        VisitNeighbour(parentIndex, l2NeighbourVoxel);
                }
                else
                {
                    // L1->L2 in same L0, enumerate all empty border voxels
                    VisitBorderL2(parentIndex, neighbourVoxel, dx, dy, dz);
                }
                return;
            }
        }

        // starting from L0 node -or- L1/L2 node at the boundary
        var l0Neighbour = (l0Coords.x + dx, l0Coords.y + dy, l0Coords.z + dz);
        if (_l0Desc.InBounds(l0Neighbour))
        {
            var neighbourVoxel = VoxelMap.EncodeIndex(_l0Desc.VoxelToIndex(l0Neighbour));
            if (_volume.IsEmpty(neighbourVoxel))
            {
                VisitNeighbour(parentIndex, neighbourVoxel);
            }
            else if (l1Index != VoxelMap.IndexLevelMask)
            {
                // L1/L2 across L0 border
                int l1X = dx == 0 ? l1Coords.x : dx > 0 ? 0 : _l1Desc.NumCellsX - 1;
                int l1Y = dy == 0 ? l1Coords.y : dy > 0 ? 0 : _l1Desc.NumCellsY - 1;
                int l1Z = dz == 0 ? l1Coords.z : dz > 0 ? 0 : _l1Desc.NumCellsZ - 1;
                var l1NeighbourVoxel = VoxelMap.EncodeSubIndex(neighbourVoxel, _l1Desc.VoxelToIndex(l1X, l1Y, l1Z), 1);
                if (_volume.IsEmpty(l1NeighbourVoxel))
                {
                    VisitNeighbour(parentIndex, l1NeighbourVoxel);
                }
                else if (l2Index != VoxelMap.IndexLevelMask)
                {
                    // L2->L2 across L0 border
                    int l2X = dx == 0 ? l2Coords.x : dx > 0 ? 0 : _l2Desc.NumCellsX - 1;
                    int l2Y = dy == 0 ? l2Coords.y : dy > 0 ? 0 : _l2Desc.NumCellsY - 1;
                    int l2Z = dz == 0 ? l2Coords.z : dz > 0 ? 0 : _l2Desc.NumCellsZ - 1;
                    var l2NeighbourVoxel = VoxelMap.EncodeSubIndex(l1NeighbourVoxel, _l2Desc.VoxelToIndex(l2X, l2Y, l2Z), 2);
                    if (_volume.IsEmpty(l2NeighbourVoxel))
                        VisitNeighbour(parentIndex, l2NeighbourVoxel);
                }
                else
                {
                    // L1->L2 across L0 border
                    VisitBorderL2(parentIndex, l1NeighbourVoxel, dx, dy, dz);
                }
            }
            else
            {
                // L0->L1/L2
                VisitBorderL1(parentIndex, neighbourVoxel, dx, dy, dz);
            }
        }
    }

    private void VisitBorderL1(int parentIndex, ulong voxel, int dx, int dy, int dz)
    {
        var (xmin, xmax) = dx == 0 ? (0, _l1Desc.NumCellsX - 1) : dx > 0 ? (0, 0) : (_l1Desc.NumCellsX - 1, _l1Desc.NumCellsX - 1);
        var (ymin, ymax) = dy == 0 ? (0, _l1Desc.NumCellsY - 1) : dy > 0 ? (0, 0) : (_l1Desc.NumCellsY - 1, _l1Desc.NumCellsY - 1);
        var (zmin, zmax) = dz == 0 ? (0, _l1Desc.NumCellsZ - 1) : dz > 0 ? (0, 0) : (_l1Desc.NumCellsZ - 1, _l1Desc.NumCellsZ - 1);
        for (int z = zmin; z <= zmax; ++z)
        {
            for (int x = xmin; x <= xmax; ++x)
            {
                for (int y = ymin; y <= ymax; ++y)
                {
                    var v1 = VoxelMap.EncodeSubIndex(voxel, _l1Desc.VoxelToIndex(x, y, z), 1);
                    if (_volume.IsEmpty(v1))
                        VisitNeighbour(parentIndex, v1);
                    else
                        VisitBorderL2(parentIndex, v1, dx, dy, dz);
                }
            }
        }
    }

    private void VisitBorderL2(int parentIndex, ulong voxel, int dx, int dy, int dz)
    {
        var (xmin, xmax) = dx == 0 ? (0, _l2Desc.NumCellsX - 1) : dx > 0 ? (0, 0) : (_l2Desc.NumCellsX - 1, _l2Desc.NumCellsX - 1);
        var (ymin, ymax) = dy == 0 ? (0, _l2Desc.NumCellsY - 1) : dy > 0 ? (0, 0) : (_l2Desc.NumCellsY - 1, _l2Desc.NumCellsY - 1);
        var (zmin, zmax) = dz == 0 ? (0, _l2Desc.NumCellsZ - 1) : dz > 0 ? (0, 0) : (_l2Desc.NumCellsZ - 1, _l2Desc.NumCellsZ - 1);
        for (int z = zmin; z <= zmax; ++z)
        {
            for (int x = xmin; x <= xmax; ++x)
            {
                for (int y = ymin; y <= ymax; ++y)
                {
                    var v2 = VoxelMap.EncodeSubIndex(voxel, _l2Desc.VoxelToIndex(x, y, z), 2);
                    if (_volume.IsEmpty(v2))
                        VisitNeighbour(parentIndex, v2);
                }
            }
        }
    }

    private void VisitNeighbour(int parentIndex, ulong nodeVoxel)
    {
        var nodeSpan = NodeSpan;
        ref var parentNode = ref nodeSpan[parentIndex];
        var enterPos = nodeVoxel == _goalVoxel ? _goalPos : VoxelSearch.FindClosestVoxelPoint(_volume, nodeVoxel, parentNode.Position);

        // hard-avoid: reject if enter point is closer than allowed (goal always allowed so we can reach the boundary)
        if (_avoidRadius > 0 && nodeVoxel != _goalVoxel && FlatDistSq(enterPos) + 1e-3f < _minAvoidDistSq)
            return;

        var nodeIndex = _nodeLookup.GetValueOrDefault(nodeVoxel, -1);
        float existingG = float.MaxValue;
        if (nodeIndex < 0)
        {
            // first time we're visiting this node, calculate heuristic
            nodeIndex = _nodes.Count;
            _nodes.Add(new() { GScore = float.MaxValue, HScore = float.MaxValue, Voxel = nodeVoxel, ParentIndex = parentIndex, OpenHeapIndex = -1 });
            _nodeLookup[nodeVoxel] = nodeIndex;
        }
        else
        {
            existingG = nodeSpan[nodeIndex].GScore;
            if (!_allowReopen && nodeSpan[nodeIndex].OpenHeapIndex < 0)
            {
                // in closed list already - TODO: is it possible to visit again with lower cost?..
                return;
            }
        }

        nodeSpan = NodeSpan;
        parentNode = ref nodeSpan[parentIndex];
        var nodeG = CalculateGScore(ref parentNode, nodeVoxel, enterPos, ref parentIndex, existingG);
        ref var curNode = ref nodeSpan[nodeIndex];
        if (nodeG + 0.00001f < curNode.GScore)
        {
            // new path is better
            curNode.GScore = nodeG;
            curNode.HScore = HeuristicDistance(nodeVoxel, enterPos);
            curNode.ParentIndex = parentIndex;
            curNode.Position = enterPos;
            AddToOpen(nodeIndex);
            //Service.Log.Debug($"volume pathfind: adding {nodeVoxel:X} (#{nodeIndex}), parent={parentIndex}, g={nodeG:f3}, h={_nodes[nodeIndex].HScore:f3}");

            if (curNode.HScore < _nodes[_bestNodeIndex].HScore)
                _bestNodeIndex = nodeIndex;
        }
    }

    private float CalculateGScore(ref Node parent, ulong destVoxel, Vector3 destPos, ref int parentIndex, float existingG)
    {
        float baseDistance;
        float parentBaseG;
        Vector3 fromPos;

        if (_useRaycast)
        {
            // check LoS from grandparent
            int grandParentIndex = parent.ParentIndex;
            ref var grandParentNode = ref NodeSpan[grandParentIndex];
            // TODO: invert LoS check to match path reconstruction step?
            var distanceSquared = (grandParentNode.Position - destPos).LengthSquared();
            var losDestPos = destVoxel == _goalVoxel ? _goalLosPos : destPos;
            if (grandParentIndex != parentIndex
                && distanceSquared <= _raycastLimitSq
                && !(existingG < float.MaxValue && grandParentNode.GScore + MathF.Sqrt(distanceSquared) >= existingG)
                && VoxelSearch.LineOfSight(_volume, grandParentNode.Voxel, destVoxel, grandParentNode.Position, losDestPos)
                && !RaycastViolatesAvoid(grandParentNode.Position, destPos))
            {
                parentIndex = grandParentIndex;
                baseDistance = MathF.Sqrt(distanceSquared);
                parentBaseG = grandParentNode.GScore;
                fromPos = grandParentNode.Position;
            }
            else
            {
                baseDistance = (parent.Position - destPos).Length();
                parentBaseG = parent.GScore;
                fromPos = parent.Position;
            }
        }
        else
        {
            baseDistance = (parent.Position - destPos).Length();
            parentBaseG = parent.GScore;
            fromPos = parent.Position;
        }

        if (existingG < float.MaxValue && parentBaseG + baseDistance >= existingG)
            return float.MaxValue;

        if (_flightProfile != null)
            return parentBaseG + _flightProfile.EvaluateEdgeCost(fromPos, destPos, baseDistance);

        float verticalDifference = MathF.Abs(fromPos.Y - destPos.Y);
        float verticalPenalty = 0.2f * verticalDifference;

        return parentBaseG + baseDistance + verticalPenalty;
    }

    private float FlatDistSq(Vector3 p)
    {
        var dx = p.X - _avoidCenter.X;
        var dz = p.Z - _avoidCenter.Z;
        return dx * dx + dz * dz;
    }

    private bool RaycastViolatesAvoid(Vector3 from, Vector3 to) => SegmentViolatesAvoid(from, to);

    private float SegmentMinDistSqXZ(Vector3 a, Vector3 b)
    {
        var abx = b.X - a.X;
        var abz = b.Z - a.Z;
        var lenSq = abx * abx + abz * abz;
        float t;
        if (lenSq < 1e-6f)
            t = 0;
        else
        {
            t = ((_avoidCenter.X - a.X) * abx + (_avoidCenter.Z - a.Z) * abz) / lenSq;
            t = Math.Clamp(t, 0f, 1f);
        }
        var dx = a.X + abx * t - _avoidCenter.X;
        var dz = a.Z + abz * t - _avoidCenter.Z;
        return dx * dx + dz * dz;
    }

    private float HeuristicDistance(ulong nodeVoxel, Vector3 v) => nodeVoxel != _goalVoxel ? (v - _goalPos).Length() * _heuristicWeight : 0f;

    private void AddToOpen(int nodeIndex)
    {
        ref var node = ref NodeSpan[nodeIndex];
        if (node.OpenHeapIndex < 0)
        {
            node.OpenHeapIndex = _openList.Count;
            _openList.Add(nodeIndex);
        }
        // update location
        PercolateUp(node.OpenHeapIndex);
    }

    // remove first (minimal) node from open heap and mark as closed
    private int PopMinOpen()
    {
        var nodeSpan = NodeSpan;
        int nodeIndex = _openList[0];
        _openList[0] = _openList[_openList.Count - 1];
        _openList.RemoveAt(_openList.Count - 1);
        nodeSpan[nodeIndex].OpenHeapIndex = -1;
        if (_openList.Count > 0)
        {
            nodeSpan[_openList[0]].OpenHeapIndex = 0;
            PercolateDown(0);
        }
        return nodeIndex;
    }

    private void PercolateUp(int heapIndex)
    {
        var nodeSpan = NodeSpan;
        int nodeIndex = _openList[heapIndex];
        int parent = (heapIndex - 1) >> 1;
        while (heapIndex > 0 && HeapLess(ref nodeSpan[nodeIndex], ref nodeSpan[_openList[parent]]))
        {
            _openList[heapIndex] = _openList[parent];
            nodeSpan[_openList[heapIndex]].OpenHeapIndex = heapIndex;
            heapIndex = parent;
            parent = (heapIndex - 1) >> 1;
        }
        _openList[heapIndex] = nodeIndex;
        nodeSpan[nodeIndex].OpenHeapIndex = heapIndex;
    }

    private void PercolateDown(int heapIndex)
    {
        var nodeSpan = NodeSpan;
        int nodeIndex = _openList[heapIndex];
        int maxSize = _openList.Count;
        while (true)
        {
            int child1 = (heapIndex << 1) + 1;
            if (child1 >= maxSize)
                break;
            int child2 = child1 + 1;
            if (child2 == maxSize || HeapLess(ref nodeSpan[_openList[child1]], ref nodeSpan[_openList[child2]]))
            {
                if (HeapLess(ref nodeSpan[_openList[child1]], ref nodeSpan[nodeIndex]))
                {
                    _openList[heapIndex] = _openList[child1];
                    nodeSpan[_openList[heapIndex]].OpenHeapIndex = heapIndex;
                    heapIndex = child1;
                }
                else
                {
                    break;
                }
            }
            else if (HeapLess(ref nodeSpan[_openList[child2]], ref nodeSpan[nodeIndex]))
            {
                _openList[heapIndex] = _openList[child2];
                nodeSpan[_openList[heapIndex]].OpenHeapIndex = heapIndex;
                heapIndex = child2;
            }
            else
            {
                break;
            }
        }
        _openList[heapIndex] = nodeIndex;
        nodeSpan[nodeIndex].OpenHeapIndex = heapIndex;
    }

    private bool HeapLess(ref Node nodeL, ref Node nodeR)
    {
        var fl = nodeL.GScore + nodeL.HScore;
        var fr = nodeR.GScore + nodeR.HScore;
        if (fl + 0.00001f < fr)
            return true;
        else if (fr + 0.00001f < fl)
            return false;
        else
            return nodeL.GScore > nodeR.GScore; // tie-break towards larger g-values
    }

    private static readonly (int dx, int dy, int dz)[] CoarseCardinalDirections =
    [
        (0, 1, 0),
        (1, 0, 0),
        (-1, 0, 0),
        (0, 0, 1),
        (0, 0, -1),
        (0, -1, 0),
    ];

    public List<(ulong voxel, Vector3 p)>? TryFindCoarsePath(
        ulong fromVoxel,
        ulong toVoxel,
        Vector3 fromPos,
        Vector3 toPos,
        bool useRaycast,
        CancellationToken cancel,
        Vector3? avoidCenter = null,
        float avoidRadius = 0,
        Organic.FlightProfile? flightProfile = null)
    {
        if (fromVoxel == VoxelMap.InvalidVoxel
            || toVoxel == VoxelMap.InvalidVoxel
            || _volume.Levels.Length < 3
            || !_volume.IsEmpty(fromVoxel)
            || !_volume.IsEmpty(toVoxel))
            return null;

        if (fromVoxel == toVoxel)
            return [(fromVoxel, fromPos)];

        Vector3 avoidC = avoidCenter ?? default;
        float avoidR = avoidRadius > 0 && avoidCenter.HasValue ? avoidRadius : 0f;
        float avoidRSq = avoidR * avoidR;
        float minAvoidSq = avoidR > 0f ? MathF.Min(avoidRSq, FlatDistSqXZ(fromPos, avoidC)) : 0f;

        var goalLosPos = SafeLosPoint(toVoxel, toPos);

        var startPortals = FindCoarsePortals(fromVoxel, fromPos, avoidC, avoidR, minAvoidSq, cancel);
        if (startPortals.Count == 0)
            return null;

        var endPortals = FindCoarsePortals(toVoxel, toPos, avoidC, avoidR, minAvoidSq, cancel);
        if (endPortals.Count == 0)
            return null;

        float hWeight = flightProfile != null ? flightProfile.HeuristicWeight : 1.15f;
        float rayLimitSq = flightProfile != null && flightProfile.UseAnisotropicLimits ? 48f * 48f : 96f * 96f;

        int initialCap = startPortals.Count * 4 + 64;
        var gScore = new Dictionary<ulong, float>(initialCap);
        var parent = new Dictionary<ulong, ulong>(initialCap);
        var pos = new Dictionary<ulong, Vector3>(initialCap);
        var closed = new HashSet<ulong>();
        var open = new PriorityQueue<ulong, float>();
        float bestH = float.MaxValue;

        foreach (var (pv, portal) in startPortals)
        {
            var pPos = portal.path[^1].p;
            if (gScore.TryGetValue(pv, out var existing) && portal.cost >= existing)
                continue;
            gScore[pv] = portal.cost;
            parent[pv] = pv;
            pos[pv] = pPos;
            float h = Vector3.Distance(pPos, goalLosPos) * hWeight;
            if (h < bestH)
                bestH = h;
            open.Enqueue(pv, portal.cost + h);
        }

        ulong bestEndPortal = VoxelMap.InvalidVoxel;
        float bestTotalCost = float.MaxValue;
        float minImproveH = 2.0f * hWeight;
        int stepsSinceImprove = 0;
        int expanded = 0;
        var neighbours = new List<ulong>(64);

        while (open.TryDequeue(out var cur, out var curF) && expanded < 32000)
        {
            if (curF >= bestTotalCost)
                break;

            if (!closed.Add(cur))
                continue;

            var curG = gScore[cur];
            var curPos = pos[cur];

            if (endPortals.TryGetValue(cur, out var ep))
            {
                float total = curG + ep.cost;
                if (total < bestTotalCost)
                {
                    bestTotalCost = total;
                    bestEndPortal = cur;
                }
                continue;
            }

            if ((++expanded & 0xff) == 0)
                cancel.ThrowIfCancellationRequested();

            float curH = Vector3.Distance(curPos, goalLosPos) * hWeight;
            if (curH + minImproveH < bestH)
            {
                bestH = curH;
                stepsSinceImprove = 0;
            }
            else if (++stepsSinceImprove >= 12000)
            {
                break;
            }

            neighbours.Clear();
            CollectCoarseNeighbours(cur, neighbours);

            var gp = parent[cur];
            var gpPos = pos[gp];
            var gpG = gScore[gp];

            for (int i = 0; i < neighbours.Count; ++i)
            {
                var nb = neighbours[i];
                if (closed.Contains(nb))
                    continue;

                var np = VoxelSearch.FindClosestVoxelPoint(_volume, nb, curPos);
                if (avoidR > 0f && (FlatDistSqXZ(np, avoidC) + 1e-3f < minAvoidSq || SegmentViolatesAvoid(curPos, np, avoidC, avoidR, minAvoidSq)))
                    continue;

                float existingG = gScore.GetValueOrDefault(nb, float.MaxValue);
                ulong chosenParent = cur;
                Vector3 fromP = curPos;
                float baseG = curG;
                float baseDist;

                if (useRaycast && gp != cur)
                {
                    float gpDistSq = Vector3.DistanceSquared(gpPos, np);
                    if (gpDistSq <= rayLimitSq)
                    {
                        float gpDist = MathF.Sqrt(gpDistSq);
                        if (!(existingG < float.MaxValue && gpG + gpDist >= existingG)
                            && !SegmentViolatesAvoid(gpPos, np, avoidC, avoidR, minAvoidSq)
                            && SafeLineOfSight(gp, nb, gpPos, np))
                        {
                            chosenParent = gp;
                            fromP = gpPos;
                            baseG = gpG;
                            baseDist = gpDist;
                        }
                        else
                        {
                            baseDist = Vector3.Distance(curPos, np);
                        }
                    }
                    else
                    {
                        baseDist = Vector3.Distance(curPos, np);
                    }
                }
                else
                {
                    baseDist = Vector3.Distance(curPos, np);
                }

                if (existingG < float.MaxValue && baseG + baseDist >= existingG)
                    continue;

                float edgeCost = flightProfile != null
                    ? flightProfile.EvaluateEdgeCost(fromP, np, baseDist)
                    : baseDist + 0.2f * MathF.Abs(np.Y - fromP.Y);
                float newG = baseG + edgeCost;
                if (newG + 1e-5f < existingG)
                {
                    gScore[nb] = newG;
                    parent[nb] = chosenParent;
                    pos[nb] = np;
                    float h = Vector3.Distance(np, goalLosPos) * hWeight;
                    open.Enqueue(nb, newG + h);
                }
            }
        }

        if (bestEndPortal == VoxelMap.InvalidVoxel)
            return null;

        var coarseChain = new List<(ulong voxel, Vector3 p)>();
        var walk = bestEndPortal;
        while (true)
        {
            coarseChain.Add((walk, pos[walk]));
            var p = parent[walk];
            if (p == walk)
                break;
            walk = p;
        }
        coarseChain.Reverse();
        var startPortalUsed = coarseChain[0].voxel;

        var full = new List<(ulong voxel, Vector3 p)>();
        var startPath = startPortals[startPortalUsed].path;
        for (int i = 0; i < startPath.Count; ++i)
        {
            var item = startPath[i];
            if (full.Count == 0 || full[^1].voxel != item.voxel)
                full.Add(item);
        }
        for (int i = 1; i < coarseChain.Count; ++i)
        {
            var item = coarseChain[i];
            if (full.Count == 0 || full[^1].voxel != item.voxel)
                full.Add(item);
        }
        var endPath = endPortals[bestEndPortal].path;
        for (int i = endPath.Count - 2; i >= 0; --i)
        {
            var item = endPath[i];
            if (full.Count == 0 || full[^1].voxel != item.voxel)
                full.Add(item);
        }

        if (full.Count > 0)
        {
            full[0] = (fromVoxel, fromPos);
            if (full.Count > 1)
                full[^1] = (toVoxel, toPos);
        }

        List<(ulong voxel, Vector3 p)> result;
        if (useRaycast && full.Count > 2)
        {
            float maxPullSq = flightProfile != null && flightProfile.UseAnisotropicLimits ? 48f * 48f : float.MaxValue;
            result = new List<(ulong voxel, Vector3 p)>(full.Count) { full[0] };
            int anchor = 0;
            while (anchor < full.Count - 1)
            {
                int furthest = anchor + 1;
                var anchorNode = full[anchor];
                var anchorLos = SafeLosPoint(anchorNode.voxel, anchorNode.p);
                for (int probe = full.Count - 1; probe > anchor + 1; --probe)
                {
                    var probeNode = full[probe];
                    if (Vector3.DistanceSquared(anchorNode.p, probeNode.p) > maxPullSq)
                        continue;
                    if (SegmentViolatesAvoid(anchorNode.p, probeNode.p, avoidC, avoidR, minAvoidSq))
                        continue;
                    var probeLos = SafeLosPoint(probeNode.voxel, probeNode.p);
                    if (SafeLineOfSight(anchorNode.voxel, probeNode.voxel, anchorLos, probeLos))
                    {
                        furthest = probe;
                        break;
                    }
                }
                result.Add(full[furthest]);
                anchor = furthest;
            }
        }
        else
        {
            result = full;
        }

        result[0] = (fromVoxel, fromPos);
        if (result.Count == 1)
            result.Add((toVoxel, toPos));
        else
            result[^1] = (toVoxel, toPos);

        return result;
    }

    private Dictionary<ulong, (float cost, List<(ulong voxel, Vector3 p)> path)> FindCoarsePortals(
        ulong seedVoxel,
        Vector3 seedPos,
        Vector3 avoidC,
        float avoidR,
        float minAvoidSq,
        CancellationToken cancel,
        int maxNodes = 2048)
    {
        var seedLosPos = SafeLosPoint(seedVoxel, seedPos);
        var portals = new Dictionary<ulong, (float cost, List<(ulong voxel, Vector3 p)> path)>();

        if (IsCoarseVoxel(seedVoxel))
        {
            portals[seedVoxel] = (0f, [(seedVoxel, seedLosPos)]);
            return portals;
        }

        // Step A: direct vertical upward column probe
        var probePath = new List<(ulong voxel, Vector3 p)> { (seedVoxel, seedLosPos) };
        var probeV = seedVoxel;
        var probeP = seedLosPos;
        float probeCost = 0f;
        for (int i = 0; i < 64; ++i)
        {
            var (_, vmax) = _volume.VoxelBounds(probeV, 0);
            var leaf = _volume.FindLeafVoxel(new Vector3(probeP.X, vmax.Y + 0.1f, probeP.Z));
            if (leaf.voxel == VoxelMap.InvalidVoxel || !leaf.empty || leaf.voxel == probeV)
                break;

            var np = VoxelSearch.FindClosestVoxelPoint(_volume, leaf.voxel, probeP);
            if (ViolatesPortalAvoid(probeP, np, avoidC, avoidR, minAvoidSq))
                break;

            probeCost += Vector3.Distance(probeP, np) * 0.85f;
            probePath.Add((leaf.voxel, np));
            probeV = leaf.voxel;
            probeP = np;

            if (IsCoarseVoxel(leaf.voxel))
            {
                portals[leaf.voxel] = (probeCost, probePath);
                break;
            }
        }

        // Step B: bounded upward-biased L2 Dijkstra
        var bestG = new Dictionary<ulong, float> { [seedVoxel] = 0f };
        var parentMap = new Dictionary<ulong, ulong> { [seedVoxel] = seedVoxel };
        var posMap = new Dictionary<ulong, Vector3> { [seedVoxel] = seedLosPos };
        var pq = new PriorityQueue<ulong, float>();
        pq.Enqueue(seedVoxel, 0f);

        int expanded = 0;
        int extraAfterPortal = 0;
        int iter = 0;
        bool foundAbovePortal = portals.Count > 0;

        while (pq.TryDequeue(out var cur, out var dequeuedG) && expanded < maxNodes)
        {
            if ((++iter & 0xff) == 0)
                cancel.ThrowIfCancellationRequested();

            if (!bestG.TryGetValue(cur, out var curG) || dequeuedG > curG + 1e-4f)
                continue;

            ++expanded;
            if (foundAbovePortal && ++extraAfterPortal >= 128)
                break;

            var tmp = cur;
            var l0Index = VoxelMap.DecodeIndex(ref tmp);
            var l1Index = VoxelMap.DecodeIndex(ref tmp);
            var l2Index = VoxelMap.DecodeIndex(ref tmp);
            if (l2Index == VoxelMap.IndexLevelMask)
                continue;

            var l0Coords = _l0Desc.IndexToVoxel(l0Index);
            var l1Coords = _l1Desc.IndexToVoxel(l1Index);
            var l2Coords = _l2Desc.IndexToVoxel(l2Index);
            var curPos = posMap[cur];

            foreach (var (dx, dy, dz) in CoarseCardinalDirections)
            {
                ulong nb = VoxelMap.InvalidVoxel;
                bool isCoarse = false;

                var l2Neighbour = (l2Coords.x + dx, l2Coords.y + dy, l2Coords.z + dz);
                if (_l2Desc.InBounds(l2Neighbour))
                {
                    var candidate = VoxelMap.EncodeIndex(_l2Desc.VoxelToIndex(l2Neighbour));
                    candidate = VoxelMap.EncodeIndex(l1Index, candidate);
                    candidate = VoxelMap.EncodeIndex(l0Index, candidate);
                    if (_volume.IsEmpty(candidate))
                        nb = candidate;
                }
                else
                {
                    var l1Neighbour = (l1Coords.x + dx, l1Coords.y + dy, l1Coords.z + dz);
                    if (_l1Desc.InBounds(l1Neighbour))
                    {
                        var l1V = VoxelMap.EncodeIndex(_l1Desc.VoxelToIndex(l1Neighbour));
                        l1V = VoxelMap.EncodeIndex(l0Index, l1V);
                        if (_volume.IsEmpty(l1V))
                        {
                            nb = l1V;
                            isCoarse = true;
                        }
                        else
                        {
                            int l2X = dx == 0 ? l2Coords.x : dx > 0 ? 0 : _l2Desc.NumCellsX - 1;
                            int l2Y = dy == 0 ? l2Coords.y : dy > 0 ? 0 : _l2Desc.NumCellsY - 1;
                            int l2Z = dz == 0 ? l2Coords.z : dz > 0 ? 0 : _l2Desc.NumCellsZ - 1;
                            var l2V = VoxelMap.EncodeSubIndex(l1V, _l2Desc.VoxelToIndex(l2X, l2Y, l2Z), 2);
                            if (_volume.IsEmpty(l2V))
                                nb = l2V;
                        }
                    }
                    else
                    {
                        var l0Neighbour = (l0Coords.x + dx, l0Coords.y + dy, l0Coords.z + dz);
                        if (_l0Desc.InBounds(l0Neighbour))
                        {
                            var l0V = VoxelMap.EncodeIndex(_l0Desc.VoxelToIndex(l0Neighbour));
                            if (_volume.IsEmpty(l0V))
                            {
                                nb = l0V;
                                isCoarse = true;
                            }
                            else
                            {
                                int l1X = dx == 0 ? l1Coords.x : dx > 0 ? 0 : _l1Desc.NumCellsX - 1;
                                int l1Y = dy == 0 ? l1Coords.y : dy > 0 ? 0 : _l1Desc.NumCellsY - 1;
                                int l1Z = dz == 0 ? l1Coords.z : dz > 0 ? 0 : _l1Desc.NumCellsZ - 1;
                                var l1V = VoxelMap.EncodeSubIndex(l0V, _l1Desc.VoxelToIndex(l1X, l1Y, l1Z), 1);
                                if (_volume.IsEmpty(l1V))
                                {
                                    nb = l1V;
                                    isCoarse = true;
                                }
                                else
                                {
                                    int l2X = dx == 0 ? l2Coords.x : dx > 0 ? 0 : _l2Desc.NumCellsX - 1;
                                    int l2Y = dy == 0 ? l2Coords.y : dy > 0 ? 0 : _l2Desc.NumCellsY - 1;
                                    int l2Z = dz == 0 ? l2Coords.z : dz > 0 ? 0 : _l2Desc.NumCellsZ - 1;
                                    var l2V = VoxelMap.EncodeSubIndex(l1V, _l2Desc.VoxelToIndex(l2X, l2Y, l2Z), 2);
                                    if (_volume.IsEmpty(l2V))
                                        nb = l2V;
                                }
                            }
                        }
                    }
                }

                if (nb == VoxelMap.InvalidVoxel)
                    continue;

                var np = VoxelSearch.FindClosestVoxelPoint(_volume, nb, curPos);
                if (ViolatesPortalAvoid(curPos, np, avoidC, avoidR, minAvoidSq))
                    continue;

                float stepMult = dy > 0 ? 0.85f : dy < 0 ? 1.8f : 1.15f;
                float newG = curG + Vector3.Distance(curPos, np) * stepMult;

                if (isCoarse)
                {
                    if (!portals.TryGetValue(nb, out var existing) || newG + 1e-4f < existing.cost)
                    {
                        var path = new List<(ulong voxel, Vector3 p)>();
                        var walk = cur;
                        while (true)
                        {
                            path.Add((walk, posMap[walk]));
                            var p = parentMap[walk];
                            if (p == walk)
                                break;
                            walk = p;
                        }
                        path.Reverse();
                        path.Add((nb, np));
                        portals[nb] = (newG, path);
                    }
                    if (np.Y >= seedLosPos.Y - 1e-3f)
                        foundAbovePortal = true;
                }
                else if (!bestG.TryGetValue(nb, out var oldG) || newG + 1e-4f < oldG)
                {
                    bestG[nb] = newG;
                    parentMap[nb] = cur;
                    posMap[nb] = np;
                    pq.Enqueue(nb, newG);
                }
            }
        }

        return portals;
    }

    private void CollectCoarseNeighbours(ulong voxel, List<ulong> outNeighbours)
    {
        var tmp = voxel;
        var l0Index = VoxelMap.DecodeIndex(ref tmp);
        var l1Index = VoxelMap.DecodeIndex(ref tmp);
        var l0Coords = _l0Desc.IndexToVoxel(l0Index);
        var l1Coords = _l1Desc.IndexToVoxel(l1Index);

        foreach (var (dx, dy, dz) in CoarseCardinalDirections)
        {
            if (l1Index != VoxelMap.IndexLevelMask)
            {
                var l1Neighbour = (l1Coords.x + dx, l1Coords.y + dy, l1Coords.z + dz);
                if (_l1Desc.InBounds(l1Neighbour))
                {
                    var nb = VoxelMap.EncodeIndex(_l1Desc.VoxelToIndex(l1Neighbour));
                    nb = VoxelMap.EncodeIndex(l0Index, nb);
                    if (_volume.IsEmpty(nb))
                        outNeighbours.Add(nb);
                    continue;
                }
            }

            var l0Neighbour = (l0Coords.x + dx, l0Coords.y + dy, l0Coords.z + dz);
            if (_l0Desc.InBounds(l0Neighbour))
            {
                var l0V = VoxelMap.EncodeIndex(_l0Desc.VoxelToIndex(l0Neighbour));
                if (_volume.IsEmpty(l0V))
                {
                    outNeighbours.Add(l0V);
                }
                else if (l1Index != VoxelMap.IndexLevelMask)
                {
                    int l1X = dx == 0 ? l1Coords.x : dx > 0 ? 0 : _l1Desc.NumCellsX - 1;
                    int l1Y = dy == 0 ? l1Coords.y : dy > 0 ? 0 : _l1Desc.NumCellsY - 1;
                    int l1Z = dz == 0 ? l1Coords.z : dz > 0 ? 0 : _l1Desc.NumCellsZ - 1;
                    var l1V = VoxelMap.EncodeSubIndex(l0V, _l1Desc.VoxelToIndex(l1X, l1Y, l1Z), 1);
                    if (_volume.IsEmpty(l1V))
                        outNeighbours.Add(l1V);
                }
                else
                {
                    var (xmin, xmax) = dx == 0 ? (0, _l1Desc.NumCellsX - 1) : dx > 0 ? (0, 0) : (_l1Desc.NumCellsX - 1, _l1Desc.NumCellsX - 1);
                    var (ymin, ymax) = dy == 0 ? (0, _l1Desc.NumCellsY - 1) : dy > 0 ? (0, 0) : (_l1Desc.NumCellsY - 1, _l1Desc.NumCellsY - 1);
                    var (zmin, zmax) = dz == 0 ? (0, _l1Desc.NumCellsZ - 1) : dz > 0 ? (0, 0) : (_l1Desc.NumCellsZ - 1, _l1Desc.NumCellsZ - 1);
                    for (int z = zmin; z <= zmax; ++z)
                    {
                        for (int x = xmin; x <= xmax; ++x)
                        {
                            for (int y = ymin; y <= ymax; ++y)
                            {
                                var v1 = VoxelMap.EncodeSubIndex(l0V, _l1Desc.VoxelToIndex(x, y, z), 1);
                                if (_volume.IsEmpty(v1))
                                    outNeighbours.Add(v1);
                            }
                        }
                    }
                }
            }
        }
    }

    private static bool IsCoarseVoxel(ulong voxel)
    {
        var tmp = voxel;
        VoxelMap.DecodeIndex(ref tmp);
        VoxelMap.DecodeIndex(ref tmp);
        var l2 = VoxelMap.DecodeIndex(ref tmp);
        return l2 == VoxelMap.IndexLevelMask;
    }

    private Vector3 SafeLosPoint(ulong voxel, Vector3 pos)
    {
        var leaf = _volume.FindLeafVoxel(pos);
        return leaf.voxel == voxel && leaf.empty
            ? pos
            : VoxelSearch.FindClosestVoxelPoint(_volume, voxel, pos, 0.1f);
    }

    private bool SafeLineOfSight(ulong fromV, ulong toV, Vector3 a, Vector3 b)
    {
        try
        {
            return VoxelSearch.LineOfSight(_volume, fromV, toV, a, b);
        }
        catch (PathfindLoopException)
        {
            return false;
        }
    }

    private static float FlatDistSqXZ(Vector3 p, Vector3 c)
    {
        var dx = p.X - c.X;
        var dz = p.Z - c.Z;
        return dx * dx + dz * dz;
    }

    private static float SegmentMinDistSqXZ(Vector3 a, Vector3 b, Vector3 c)
    {
        var abx = b.X - a.X;
        var abz = b.Z - a.Z;
        var lenSq = abx * abx + abz * abz;
        float t;
        if (lenSq < 1e-6f)
            t = 0;
        else
        {
            t = ((c.X - a.X) * abx + (c.Z - a.Z) * abz) / lenSq;
            t = Math.Clamp(t, 0f, 1f);
        }
        var dx = a.X + abx * t - c.X;
        var dz = a.Z + abz * t - c.Z;
        return dx * dx + dz * dz;
    }

    private static bool SegmentViolatesAvoid(Vector3 a, Vector3 b, Vector3 avoidC, float avoidR, float minAvoidSq)
        => avoidR > 0f && SegmentMinDistSqXZ(a, b, avoidC) + 1e-3f < minAvoidSq;

    private static bool ViolatesPortalAvoid(Vector3 curPos, Vector3 np, Vector3 avoidC, float avoidR, float minAvoidSq)
    {
        if (avoidR <= 0f)
            return false;
        float npDistSq = FlatDistSqXZ(np, avoidC);
        float curDistSq = FlatDistSqXZ(curPos, avoidC);
        if (curDistSq < minAvoidSq)
            return npDistSq < curDistSq;
        return npDistSq + 1e-3f < minAvoidSq || SegmentViolatesAvoid(curPos, np, avoidC, avoidR, minAvoidSq);
    }
}
