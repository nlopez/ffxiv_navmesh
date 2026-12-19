using System;
using System.Collections.Generic;
using System.Diagnostics;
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
    private readonly HashSet<ulong> _lastOctreeClosedF = new();
    private readonly HashSet<ulong> _lastOctreeClosedB = new();
    private readonly Dictionary<ulong, L2Summary> _lastOctreeL2Cache = new();

    public VoxelMap Volume => _volume;
    public Span<Node> NodeSpan => CollectionsMarshal.AsSpan(_nodes);
    public bool ReachedGoal => _nodes.Count > 0 && _nodes[_bestNodeIndex].Voxel == _goalVoxel;
    public bool LastOctreeStartDisconnected { get; private set; }
    public bool LastOctreeEndDisconnected { get; private set; }
    public bool LastOctreeRan { get; private set; }

    public bool IsVoxelInLastOctreeClosedF(ulong voxel)
    {
        if (_lastOctreeClosedF.Count == 0 || voxel == VoxelMap.InvalidVoxel)
            return false;
        return _lastOctreeClosedF.Contains(LiftVoxel(voxel, _lastOctreeL2Cache));
    }

    public bool IsVoxelInLastOctreeClosedB(ulong voxel)
    {
        if (_lastOctreeClosedB.Count == 0 || voxel == VoxelMap.InvalidVoxel)
            return false;
        return _lastOctreeClosedB.Contains(LiftVoxel(voxel, _lastOctreeL2Cache));
    }

    public VoxelPathfind(VoxelMap volume)
    {
        _volume = volume;
        _l0Desc = volume.Levels[0];
        _l1Desc = volume.Levels[1];
        _l2Desc = volume.Levels[2];
    }

    public List<(ulong voxel, Vector3 p)> FindPath(ulong fromVoxel, ulong toVoxel, Vector3 fromPos, Vector3 toPos, bool useRaycast, bool returnIntermediatePoints, CancellationToken cancel, Vector3? avoidCenter = null, float avoidRadius = 0, Organic.FlightProfile? flightProfile = null, long deadlineTicks = 0)
    {
        LastOctreeStartDisconnected = false;
        LastOctreeEndDisconnected = false;
        LastOctreeRan = false;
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
                return FindPathUnavoided(fromVoxel, toVoxel, fromPos, toPos, useRaycast, returnIntermediatePoints, cancel, deadlineTicks);

            // Hard guarantee without searching around the whole cylinder: corridor of short normal pathfinds
            if (TryFindPathAroundAvoid(fromVoxel, toVoxel, fromPos, toPos, useRaycast, returnIntermediatePoints, cancel, deadlineTicks) is { Count: > 0 } around)
                return around;
        }

        // fallback to A* when there's terrain blocks
        Start(fromVoxel, toVoxel, fromPos, toPos);
        Execute(cancel, deadlineTicks: deadlineTicks);
        return BuildPathToVisitedNode(_bestNodeIndex, returnIntermediatePoints);
    }

    private List<(ulong voxel, Vector3 p)> FindPathUnavoided(ulong fromVoxel, ulong toVoxel, Vector3 fromPos, Vector3 toPos, bool useRaycast, bool returnIntermediatePoints, CancellationToken cancel, long deadlineTicks = 0)
    {
        var savedRadius = _avoidRadius;
        var savedMin = _minAvoidDistSq;
        _avoidRadius = 0;
        _minAvoidDistSq = 0;
        _useRaycast = useRaycast;
        try
        {
            Start(fromVoxel, toVoxel, fromPos, toPos);
            Execute(cancel, deadlineTicks: deadlineTicks);
            return BuildPathToVisitedNode(_bestNodeIndex, returnIntermediatePoints);
        }
        finally
        {
            _avoidRadius = savedRadius;
            _minAvoidDistSq = savedMin;
        }
    }

    private List<(ulong voxel, Vector3 p)>? TryFindPathAroundAvoid(ulong fromVoxel, ulong toVoxel, Vector3 fromPos, Vector3 toPos, bool useRaycast, bool returnIntermediatePoints, CancellationToken cancel, long deadlineTicks = 0)
    {
        if (BuildAroundAvoidWaypoints(fromPos, toPos) is not { Count: > 1 } corners)
            return null;

        var merged = new List<(ulong voxel, Vector3 p)> { (fromVoxel, fromPos) };
        var curPos = fromPos;
        var curVoxel = fromVoxel;
        for (var i = 1; i < corners.Count; ++i)
        {
            cancel.ThrowIfCancellationRequested();
            if (deadlineTicks > 0 && Stopwatch.GetTimestamp() >= deadlineTicks)
                return null;
            var nextPos = corners[i];
            var nextVoxel = i == corners.Count - 1 ? toVoxel : VoxelAt(nextPos);
            if (nextVoxel == VoxelMap.InvalidVoxel)
                return null;

            // prefer LoS along the geometric corridor, otherwise pathfind and make sure it still clears
            List<(ulong voxel, Vector3 p)> leg;
            if (!SegmentViolatesAvoid(curPos, nextPos) && VoxelSearch.FlightLineOfSight(_volume, curVoxel, nextVoxel, curPos, nextPos))
            {
                leg = [(nextVoxel, nextPos)];
            }
            else
            {
                leg = FindPathUnavoided(curVoxel, nextVoxel, curPos, nextPos, useRaycast, returnIntermediatePoints, cancel, deadlineTicks);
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
            NavRuntime.LogError($"Bad input cells: {fromVoxel:X} -> {toVoxel:X}");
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

    public void Execute(CancellationToken cancel, int maxSteps = 120000, long deadlineTicks = 0)
    {
        if (_nodes.Count == 0)
            return;

        float invWeight = _heuristicWeight > 1e-4f ? 1f / _heuristicWeight : 1f;
        float bestH = _nodes[_bestNodeIndex].HScore;
        float minImproveH = 0.5f * _heuristicWeight;
        int stepsSinceImprove = 0;

        for (int i = 0; i < maxSteps; ++i)
        {
            if ((i & 0xff) == 0)
            {
                if (deadlineTicks > 0 && Stopwatch.GetTimestamp() >= deadlineTicks)
                    return;
                if ((i & 0x3ff) == 0)
                    cancel.ThrowIfCancellationRequested();
            }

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
                int stagnationLimit = bestDist <= 8.0f ? 10000 : bestDist <= 24.0f ? 18000 : 28000;
                if (stepsSinceImprove >= stagnationLimit)
                    return;
            }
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
                && VoxelSearch.FlightLineOfSight(_volume, grandParentNode.Voxel, destVoxel, grandParentNode.Position, losDestPos, requireEndpointLateral: false)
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
        Organic.FlightProfile? flightProfile = null,
        long deadlineTicks = 0)
    {
        if (fromVoxel == VoxelMap.InvalidVoxel
            || toVoxel == VoxelMap.InvalidVoxel
            || _volume.Levels.Length < 3
            || !_volume.IsEmpty(fromVoxel)
            || !_volume.IsEmpty(toVoxel))
            return null;

        if (fromVoxel == toVoxel)
            return [(fromVoxel, fromPos)];

        if (deadlineTicks > 0 && Stopwatch.GetTimestamp() >= deadlineTicks)
            return null;

        Vector3 avoidC = avoidCenter ?? default;
        float avoidR = avoidRadius > 0 && avoidCenter.HasValue ? avoidRadius : 0f;
        float avoidRSq = avoidR * avoidR;
        float minAvoidSq = avoidR > 0f ? MathF.Min(avoidRSq, FlatDistSqXZ(fromPos, avoidC)) : 0f;

        var goalLosPos = SafeLosPoint(toVoxel, toPos);

        var startPortals = FindCoarsePortals(fromVoxel, fromPos, avoidC, avoidR, minAvoidSq, cancel, deadlineTicks: deadlineTicks);
        if (startPortals.Count == 0 || (deadlineTicks > 0 && Stopwatch.GetTimestamp() >= deadlineTicks))
            return null;

        var endPortals = FindCoarsePortals(toVoxel, toPos, avoidC, avoidR, minAvoidSq, cancel, deadlineTicks: deadlineTicks);
        if (endPortals.Count == 0 || (deadlineTicks > 0 && Stopwatch.GetTimestamp() >= deadlineTicks))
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

        while (open.TryDequeue(out var cur, out var curF) && expanded < 16000)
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

            if ((++expanded & 0x7f) == 0)
            {
                if (deadlineTicks > 0 && Stopwatch.GetTimestamp() >= deadlineTicks)
                    break;
                if ((expanded & 0xff) == 0)
                    cancel.ThrowIfCancellationRequested();
            }

            float curH = Vector3.Distance(curPos, goalLosPos) * hWeight;
            if (curH + minImproveH < bestH)
            {
                bestH = curH;
                stepsSinceImprove = 0;
            }
            else if (++stepsSinceImprove >= 5000)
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
                float baseDist = float.MaxValue;
                bool usedGpRaycast = false;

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
                            usedGpRaycast = true;
                        }
                    }
                }

                if (!usedGpRaycast)
                {
                    if (!SafeBasicLineOfSight(cur, nb, curPos, np))
                    {
                        if (!TryFindSafeEdgePoint(cur, nb, curPos, avoidC, avoidR, minAvoidSq, np, out var safeNp))
                            continue;
                        np = safeNp;
                    }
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
                if (deadlineTicks > 0 && Stopwatch.GetTimestamp() >= deadlineTicks)
                {
                    for (int k = anchor + 1; k < full.Count; ++k)
                        result.Add(full[k]);
                    break;
                }

                int furthest = anchor + 1;
                var anchorNode = result[^1];
                var anchorLos = SafeLosPoint(anchorNode.voxel, anchorNode.p);
                bool anchorDiffers = (anchorLos - anchorNode.p).LengthSquared() > 1e-4f;
                Vector3 chosenPos = full[furthest].p;
                bool chosenUseAnchorLos = false;
                bool chosenAppendEndLos = false;
                Vector3 chosenEndLos = default;
                int maxProbe = Math.Min(full.Count - 1, anchor + 32);
                for (int probe = maxProbe; probe > anchor + 1; --probe)
                {
                    if ((probe & 7) == 0 && deadlineTicks > 0 && Stopwatch.GetTimestamp() >= deadlineTicks)
                        break;
                    var probeNode = full[probe];
                    if (Vector3.DistanceSquared(anchorNode.p, probeNode.p) > maxPullSq)
                        continue;
                    var probeLos = SafeLosPoint(probeNode.voxel, probeNode.p);
                    if (SegmentViolatesAvoid(anchorLos, probeLos, avoidC, avoidR, minAvoidSq))
                        continue;
                    if (!SafeLineOfSight(anchorNode.voxel, probeNode.voxel, anchorLos, probeLos))
                        continue;

                    if (anchorDiffers)
                    {
                        if (SafeLineOfSight(anchorNode.voxel, probeNode.voxel, anchorNode.p, probeLos))
                        {
                            chosenUseAnchorLos = false;
                        }
                        else if (anchor > 0 && !SegmentViolatesAvoid(anchorLos, probeLos, avoidC, avoidR, minAvoidSq))
                        {
                            chosenUseAnchorLos = true;
                        }
                        else
                        {
                            continue;
                        }
                    }

                    if (probe == full.Count - 1 && (probeLos - toPos).LengthSquared() > 1e-4f)
                    {
                        var fromCheck = chosenUseAnchorLos ? anchorLos : anchorNode.p;
                        if (SafeLineOfSight(anchorNode.voxel, probeNode.voxel, fromCheck, toPos)
                            && !SegmentViolatesAvoid(fromCheck, toPos, avoidC, avoidR, minAvoidSq))
                        {
                            furthest = probe;
                            chosenPos = toPos;
                            break;
                        }

                        furthest = probe;
                        chosenPos = probeLos;
                        chosenAppendEndLos = true;
                        chosenEndLos = toPos;
                        break;
                    }

                    furthest = probe;
                    chosenPos = probe == full.Count - 1 ? toPos : probeLos;
                    break;
                }

                if (chosenUseAnchorLos && anchor > 0)
                    result[^1] = (anchorNode.voxel, anchorLos);

                if (chosenAppendEndLos)
                {
                    result.Add((full[furthest].voxel, chosenPos));
                    result.Add((toVoxel, chosenEndLos));
                }
                else
                {
                    result.Add((full[furthest].voxel, chosenPos));
                }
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

        RepairPathSegmentsLos(result, avoidC, avoidR, minAvoidSq, deadlineTicks);

        return result;
    }

    private Dictionary<ulong, (float cost, List<(ulong voxel, Vector3 p)> path)> FindCoarsePortals(
        ulong seedVoxel,
        Vector3 seedPos,
        Vector3 avoidC,
        float avoidR,
        float minAvoidSq,
        CancellationToken cancel,
        int maxNodes = 2048,
        long deadlineTicks = 0)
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
        for (int i = 0; i < 96; ++i)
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
            if ((++iter & 0x7f) == 0)
            {
                if (deadlineTicks > 0 && Stopwatch.GetTimestamp() >= deadlineTicks)
                    break;
                if ((iter & 0xff) == 0)
                    cancel.ThrowIfCancellationRequested();
            }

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
            return VoxelSearch.FlightLineOfSight(_volume, fromV, toV, a, b, requireEndpointLateral: false);
        }
        catch (PathfindLoopException)
        {
            return false;
        }
    }

    private bool SafeBasicLineOfSight(ulong fromV, ulong toV, Vector3 a, Vector3 b)
    {
        if (fromV == VoxelMap.InvalidVoxel || toV == VoxelMap.InvalidVoxel)
            return false;
        try
        {
            return VoxelSearch.LineOfSight(_volume, fromV, toV, a, b);
        }
        catch (PathfindLoopException)
        {
            return false;
        }
    }

    private Vector3 VoxelCenterPoint(ulong voxel)
    {
        var (bmin, bmax) = _volume.VoxelBounds(voxel, 0f);
        return 0.5f * (bmin + bmax);
    }

    private bool TryComputeSharedFaceInterior(ulong fromV, ulong toV, out Vector3 pointInTo)
    {
        pointInTo = default;
        var (amin, amax) = _volume.VoxelBounds(fromV, 0f);
        var (bmin, bmax) = _volume.VoxelBounds(toV, 0f);

        float ix0 = MathF.Max(amin.X, bmin.X);
        float ix1 = MathF.Min(amax.X, bmax.X);
        float iy0 = MathF.Max(amin.Y, bmin.Y);
        float iy1 = MathF.Min(amax.Y, bmax.Y);
        float iz0 = MathF.Max(amin.Z, bmin.Z);
        float iz1 = MathF.Min(amax.Z, bmax.Z);

        if (ix1 < ix0 - 1e-3f || iy1 < iy0 - 1e-3f || iz1 < iz0 - 1e-3f)
            return false;

        var center = new Vector3((ix0 + ix1) * 0.5f, (iy0 + iy1) * 0.5f, (iz0 + iz1) * 0.5f);
        var toCenter = 0.5f * (bmin + bmax);
        var eps = new Vector3(0.1f);
        var bMinPad = Vector3.Min(bmin + eps, toCenter);
        var bMaxPad = Vector3.Max(bmax - eps, toCenter);

        var dir = toCenter - center;
        float len = dir.Length();
        if (len > 1e-4f)
            center += (dir / len) * MathF.Min(0.25f, len * 0.5f);

        pointInTo = Vector3.Clamp(center, bMinPad, bMaxPad);
        var leaf = _volume.FindLeafVoxel(pointInTo);
        return leaf.voxel != VoxelMap.InvalidVoxel && leaf.empty;
    }

    private bool TryFindSafeEdgePoint(
        ulong curV,
        ulong nbV,
        Vector3 curPos,
        Vector3 avoidC,
        float avoidR,
        float minAvoidSq,
        Vector3 origNp,
        out Vector3 safeNp)
    {
        safeNp = origNp;

        Vector3 facePt = default;
        bool hasFace = TryComputeSharedFaceInterior(curV, nbV, out facePt);
        Vector3 centerPt = VoxelCenterPoint(nbV);

        if (hasFace
            && !SegmentViolatesAvoid(curPos, facePt, avoidC, avoidR, minAvoidSq)
            && SafeLineOfSight(curV, nbV, curPos, facePt))
        {
            safeNp = facePt;
            return true;
        }

        if (!SegmentViolatesAvoid(curPos, centerPt, avoidC, avoidR, minAvoidSq)
            && SafeLineOfSight(curV, nbV, curPos, centerPt))
        {
            safeNp = centerPt;
            return true;
        }

        // Fall back to basic voxel LOS (without headroom/lateral inflation) so tight valid passages remain connected
        if (SafeBasicLineOfSight(curV, nbV, curPos, origNp))
        {
            safeNp = origNp;
            return true;
        }

        if (hasFace
            && !SegmentViolatesAvoid(curPos, facePt, avoidC, avoidR, minAvoidSq)
            && SafeBasicLineOfSight(curV, nbV, curPos, facePt))
        {
            safeNp = facePt;
            return true;
        }

        if (!SegmentViolatesAvoid(curPos, centerPt, avoidC, avoidR, minAvoidSq)
            && SafeBasicLineOfSight(curV, nbV, curPos, centerPt))
        {
            safeNp = centerPt;
            return true;
        }

        return false;
    }

    private void RepairPathSegmentsLos(
        List<(ulong voxel, Vector3 p)> path,
        Vector3 avoidC,
        float avoidR,
        float minAvoidSq,
        long deadlineTicks)
    {
        if (path.Count < 2)
            return;

        int maxInserts = Math.Min(64, path.Count * 2);
        int inserted = 0;

        for (int i = 0; i + 1 < path.Count && inserted < maxInserts; ++i)
        {
            if ((i & 7) == 0 && deadlineTicks > 0 && Stopwatch.GetTimestamp() >= deadlineTicks)
                break;

            var a = path[i];
            var b = path[i + 1];
            if (a.voxel == b.voxel)
                continue;

            var aLeaf = _volume.FindLeafVoxel(a.p);
            var bLeaf = _volume.FindLeafVoxel(b.p);
            var aV = aLeaf.voxel != VoxelMap.InvalidVoxel && aLeaf.empty ? aLeaf.voxel : a.voxel;
            var bV = bLeaf.voxel != VoxelMap.InvalidVoxel && bLeaf.empty ? bLeaf.voxel : b.voxel;

            if (SafeBasicLineOfSight(aV, bV, a.p, b.p))
                continue;

            // Try 1: shared face interior point inside b (or a)
            if (TryComputeSharedFaceInterior(aV, bV, out var faceInB))
            {
                var fl = _volume.FindLeafVoxel(faceInB);
                if (fl.voxel != VoxelMap.InvalidVoxel && fl.empty
                    && !SegmentViolatesAvoid(a.p, faceInB, avoidC, avoidR, minAvoidSq)
                    && !SegmentViolatesAvoid(faceInB, b.p, avoidC, avoidR, minAvoidSq)
                    && SafeBasicLineOfSight(aV, fl.voxel, a.p, faceInB)
                    && SafeBasicLineOfSight(fl.voxel, bV, faceInB, b.p))
                {
                    path.Insert(i + 1, (fl.voxel, faceInB));
                    ++inserted;
                    ++i;
                    continue;
                }
            }

            if (TryComputeSharedFaceInterior(bV, aV, out var faceInA))
            {
                var fl = _volume.FindLeafVoxel(faceInA);
                if (fl.voxel != VoxelMap.InvalidVoxel && fl.empty
                    && !SegmentViolatesAvoid(a.p, faceInA, avoidC, avoidR, minAvoidSq)
                    && !SegmentViolatesAvoid(faceInA, b.p, avoidC, avoidR, minAvoidSq)
                    && SafeBasicLineOfSight(aV, fl.voxel, a.p, faceInA)
                    && SafeBasicLineOfSight(fl.voxel, bV, faceInA, b.p))
                {
                    path.Insert(i + 1, (fl.voxel, faceInA));
                    ++inserted;
                    ++i;
                    continue;
                }
            }

            // Try 2: voxel center of a or b
            var cA = VoxelCenterPoint(aV);
            var cB = VoxelCenterPoint(bV);
            var cALeaf = _volume.FindLeafVoxel(cA);
            var cBLeaf = _volume.FindLeafVoxel(cB);

            if (cALeaf.voxel != VoxelMap.InvalidVoxel && cALeaf.empty
                && (cA - a.p).LengthSquared() > 1e-4f
                && !SegmentViolatesAvoid(a.p, cA, avoidC, avoidR, minAvoidSq)
                && !SegmentViolatesAvoid(cA, b.p, avoidC, avoidR, minAvoidSq)
                && SafeBasicLineOfSight(aV, cALeaf.voxel, a.p, cA)
                && SafeBasicLineOfSight(cALeaf.voxel, bV, cA, b.p))
            {
                path.Insert(i + 1, (cALeaf.voxel, cA));
                ++inserted;
                ++i;
                continue;
            }

            if (cBLeaf.voxel != VoxelMap.InvalidVoxel && cBLeaf.empty
                && (cB - b.p).LengthSquared() > 1e-4f
                && !SegmentViolatesAvoid(a.p, cB, avoidC, avoidR, minAvoidSq)
                && !SegmentViolatesAvoid(cB, b.p, avoidC, avoidR, minAvoidSq)
                && SafeBasicLineOfSight(aV, cBLeaf.voxel, a.p, cB)
                && SafeBasicLineOfSight(cBLeaf.voxel, bV, cB, b.p))
            {
                path.Insert(i + 1, (cBLeaf.voxel, cB));
                ++inserted;
                ++i;
                continue;
            }

            // Try 3: two-point bridge via cA -> cB
            if (cALeaf.voxel != VoxelMap.InvalidVoxel && cALeaf.empty
                && cBLeaf.voxel != VoxelMap.InvalidVoxel && cBLeaf.empty
                && !SegmentViolatesAvoid(a.p, cA, avoidC, avoidR, minAvoidSq)
                && !SegmentViolatesAvoid(cA, cB, avoidC, avoidR, minAvoidSq)
                && !SegmentViolatesAvoid(cB, b.p, avoidC, avoidR, minAvoidSq)
                && SafeBasicLineOfSight(aV, cALeaf.voxel, a.p, cA)
                && SafeBasicLineOfSight(cALeaf.voxel, cBLeaf.voxel, cA, cB)
                && SafeBasicLineOfSight(cBLeaf.voxel, bV, cB, b.p))
            {
                path.Insert(i + 1, (cALeaf.voxel, cA));
                path.Insert(i + 2, (cBLeaf.voxel, cB));
                inserted += 2;
                i += 2;
            }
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

    private struct L2Summary
    {
        public byte Empty4;
        public byte Solid4;
        public ulong Empty2;
        public ulong Solid2;
    }

    private readonly struct OctreeNode(ulong key, int parent, float g, Vector3 pos)
    {
        public readonly ulong Key = key;
        public readonly int Parent = parent;
        public readonly float G = g;
        public readonly Vector3 Pos = pos;
    }

    public List<(ulong voxel, Vector3 p)> FindPathOctreeFallback(
        ulong fromVoxel,
        ulong toVoxel,
        Vector3 fromPos,
        Vector3 toPos,
        CancellationToken cancel,
        Vector3? avoidCenter = null,
        float avoidRadius = 0,
        int maxPops = 80000,
        long deadlineTicks = 0)
    {
        LastOctreeStartDisconnected = false;
        LastOctreeEndDisconnected = false;
        LastOctreeRan = false;
        _lastOctreeClosedF.Clear();
        _lastOctreeClosedB.Clear();
        _lastOctreeL2Cache.Clear();

        if (fromVoxel == VoxelMap.InvalidVoxel || toVoxel == VoxelMap.InvalidVoxel)
            return [];

        if (_volume.Levels.Length != 3
            || _l1Desc.NumCellsX != 8 || _l1Desc.NumCellsY != 8 || _l1Desc.NumCellsZ != 8
            || _l2Desc.NumCellsX != 8 || _l2Desc.NumCellsY != 8 || _l2Desc.NumCellsZ != 8)
            return [];

        if (fromVoxel == toVoxel)
            return (fromPos - toPos).LengthSquared() <= 1e-6f
                ? [(fromVoxel, fromPos)]
                : [(fromVoxel, fromPos), (toVoxel, toPos)];

        LastOctreeRan = true;

        var avoidCenterVal = avoidCenter ?? default;
        var avoidRad = avoidRadius > 0 && avoidCenter.HasValue ? avoidRadius : 0f;
        var minAvoidDistSq = avoidRad > 0f ? MathF.Min(avoidRad * avoidRad, FlatDistSqXZ(fromPos, avoidCenterVal)) : 0f;

        var l2Cache = _lastOctreeL2Cache;
        var startKey = LiftVoxel(fromVoxel, l2Cache);
        var endKey = LiftVoxel(toVoxel, l2Cache);

        const float hWeight = 1.35f;
        var nodesF = new List<OctreeNode>(1024) { new(startKey, 0, 0f, fromPos) };
        var nodesB = new List<OctreeNode>(1024) { new(endKey, 0, 0f, toPos) };
        var idxF = new Dictionary<ulong, int>(1024) { [startKey] = 0 };
        var idxB = new Dictionary<ulong, int>(1024) { [endKey] = 0 };
        var closedF = _lastOctreeClosedF;
        var closedB = _lastOctreeClosedB;
        var openF = new PriorityQueue<int, float>(1024);
        var openB = new PriorityQueue<int, float>(1024);

        var initH = Vector3.Distance(fromPos, toPos) * hWeight;
        openF.Enqueue(0, initH);
        openB.Enqueue(0, initH);

        bool found = false;
        int meetF = 0;
        int meetB = 0;

        if (startKey == endKey)
        {
            found = true;
        }
        else
        {
            var neighbours = new List<ulong>(64);
            var eps3 = new Vector3(0.1f);
            int pops = 0;

            while (openF.Count > 0 && openB.Count > 0 && pops < maxPops)
            {
                bool expandForward = (pops & 1) == 0;
                var open = expandForward ? openF : openB;
                var nodes = expandForward ? nodesF : nodesB;
                var idx = expandForward ? idxF : idxB;
                var closed = expandForward ? closedF : closedB;
                var otherClosed = expandForward ? closedB : closedF;
                var otherIdx = expandForward ? idxB : idxF;
                var targetK = expandForward ? endKey : startKey;
                var targetPos = expandForward ? toPos : fromPos;

                if (!open.TryDequeue(out var ci, out _))
                    continue;

                var cn = nodes[ci];
                if (!closed.Add(cn.Key))
                    continue;

                if ((pops & 0xff) == 0)
                {
                    if (deadlineTicks > 0 && Stopwatch.GetTimestamp() >= deadlineTicks)
                        break;
                    if ((pops & 0x3ff) == 0)
                        cancel.ThrowIfCancellationRequested();
                }
                ++pops;

                if (otherClosed.Contains(cn.Key))
                {
                    meetF = expandForward ? ci : otherIdx[cn.Key];
                    meetB = expandForward ? otherIdx[cn.Key] : ci;
                    found = true;
                    break;
                }

                neighbours.Clear();
                CollectOctreeNeighbours(cn.Key, l2Cache, neighbours);

                for (int i = 0; i < neighbours.Count; ++i)
                {
                    var nk = neighbours[i];
                    if (closed.Contains(nk))
                        continue;

                    var (bmin, bmax) = OctreeNodeBounds(nk);
                    var ep = nk == targetK ? targetPos : Vector3.Clamp(cn.Pos, bmin + eps3, bmax - eps3);

                    if (avoidRad > 0f && nk != targetK && FlatDistSqXZ(ep, avoidCenterVal) + 1e-3f < minAvoidDistSq)
                        continue;

                    var ng = cn.G + Vector3.Distance(cn.Pos, ep) + 0.2f * MathF.Abs(ep.Y - cn.Pos.Y);
                    if (idx.TryGetValue(nk, out var ni))
                    {
                        if (ng + 1e-4f < nodes[ni].G)
                        {
                            nodes[ni] = new(nk, ci, ng, ep);
                            open.Enqueue(ni, ng + Vector3.Distance(ep, targetPos) * hWeight);
                        }
                    }
                    else
                    {
                        ni = nodes.Count;
                        nodes.Add(new(nk, ci, ng, ep));
                        idx[nk] = ni;
                        open.Enqueue(ni, ng + Vector3.Distance(ep, targetPos) * hWeight);
                    }

                    if (otherClosed.Contains(nk))
                    {
                        meetF = expandForward ? ni : otherIdx[nk];
                        meetB = expandForward ? otherIdx[nk] : ni;
                        found = true;
                        break;
                    }
                }

                if (found)
                    break;
            }
        }

        if (!found)
        {
            if (openF.Count == 0)
                LastOctreeStartDisconnected = true;
            if (openB.Count == 0)
                LastOctreeEndDisconnected = true;
            return [];
        }

        var raw = new List<Vector3>();
        var rawKeys = new List<ulong>();
        for (int i = meetF; ; i = nodesF[i].Parent)
        {
            raw.Add(nodesF[i].Pos);
            rawKeys.Add(nodesF[i].Key);
            if (nodesF[i].Parent == i)
                break;
        }
        raw.Reverse();
        rawKeys.Reverse();

        int bi = meetB;
        if (raw.Count == 0 || (nodesB[bi].Pos - raw[^1]).LengthSquared() > 1e-4f)
        {
            raw.Add(nodesB[bi].Pos);
            rawKeys.Add(nodesB[bi].Key);
        }
        while (nodesB[bi].Parent != bi)
        {
            bi = nodesB[bi].Parent;
            if ((nodesB[bi].Pos - raw[^1]).LengthSquared() > 1e-4f)
            {
                raw.Add(nodesB[bi].Pos);
                rawKeys.Add(nodesB[bi].Key);
            }
        }
        if ((raw[^1] - toPos).LengthSquared() > 1e-4f)
        {
            raw.Add(toPos);
            rawKeys.Add(endKey);
        }
        if (raw.Count == 1)
        {
            raw.Add(toPos);
            rawKeys.Add(endKey);
        }

        var fromLeaf = _volume.FindLeafVoxel(fromPos);
        var startLosPos = fromLeaf.voxel == fromVoxel && fromLeaf.empty
            ? fromPos
            : VoxelSearch.FindClosestVoxelPoint(_volume, fromVoxel, fromPos);
        var toLeaf = _volume.FindLeafVoxel(toPos);
        var endLosPos = toLeaf.voxel == toVoxel && toLeaf.empty
            ? toPos
            : VoxelSearch.FindClosestVoxelPoint(_volume, toVoxel, toPos);

        var rawVox = new ulong[raw.Count];
        rawVox[0] = fromVoxel;
        rawVox[^1] = toVoxel;
        for (int i = 1; i < raw.Count - 1; ++i)
        {
            var leaf = _volume.FindLeafVoxel(raw[i]);
            if (leaf.voxel != VoxelMap.InvalidVoxel && leaf.empty)
            {
                rawVox[i] = leaf.voxel;
            }
            else
            {
                var (nbmin, nbmax) = OctreeNodeBounds(rawKeys[i]);
                var center = 0.5f * (nbmin + nbmax);
                var cLeaf = _volume.FindLeafVoxel(center);
                if (cLeaf.voxel != VoxelMap.InvalidVoxel && cLeaf.empty)
                {
                    raw[i] = center;
                    rawVox[i] = cLeaf.voxel;
                }
                else
                {
                    rawVox[i] = VoxelMap.InvalidVoxel;
                }
            }
        }

        var result = new List<(ulong voxel, Vector3 p)> { (fromVoxel, fromPos) };
        int anchor = 0;
        while (anchor < raw.Count - 1)
        {
            if (deadlineTicks > 0 && Stopwatch.GetTimestamp() >= deadlineTicks)
            {
                for (int k = anchor + 1; k < raw.Count; ++k)
                {
                    if (k == raw.Count - 1)
                        result.Add((toVoxel, toPos));
                    else
                        result.Add((rawVox[k] != VoxelMap.InvalidVoxel ? rawVox[k] : toVoxel, raw[k]));
                }
                break;
            }

            var aPos = anchor == 0 ? fromPos : result[^1].p;
            var aLos = anchor == 0 ? startLosPos : aPos;
            var av = anchor == 0 ? fromVoxel : result[^1].voxel;
            bool aDiffers = (aLos - aPos).LengthSquared() > 1e-4f;
            int next = anchor + 1;
            bool appendEndLos = false;
            Vector3 chosenEndLos = default;

            if (av != VoxelMap.InvalidVoxel)
            {
                int maxJ = Math.Min(raw.Count - 1, anchor + 32);
                for (int j = maxJ; j > anchor + 1; --j)
                {
                    if ((j & 7) == 0 && deadlineTicks > 0 && Stopwatch.GetTimestamp() >= deadlineTicks)
                        break;
                    var bPos = raw[j];
                    if (avoidRad > 0f && SegmentMinDistSqXZ(aPos, bPos, avoidCenterVal) + 1e-3f < minAvoidDistSq)
                        continue;
                    var jv = rawVox[j];
                    if (jv == VoxelMap.InvalidVoxel)
                        continue;
                    var bLos = j == raw.Count - 1 ? endLosPos : bPos;
                    if (!SafeLineOfSight(av, jv, aLos, bLos))
                        continue;
                    if (aDiffers && !SafeLineOfSight(av, jv, aPos, bLos))
                        continue;

                    if (j == raw.Count - 1 && (bLos - toPos).LengthSquared() > 1e-4f)
                    {
                        if (SafeLineOfSight(av, jv, aPos, toPos))
                        {
                            next = j;
                            break;
                        }
                        next = j;
                        appendEndLos = true;
                        chosenEndLos = bLos;
                        break;
                    }

                    next = j;
                    break;
                }
            }

            if (next == raw.Count - 1)
            {
                if (appendEndLos)
                    result.Add((toVoxel, chosenEndLos));
                result.Add((toVoxel, toPos));
            }
            else
            {
                result.Add((rawVox[next] != VoxelMap.InvalidVoxel ? rawVox[next] : toVoxel, raw[next]));
            }
            anchor = next;
        }

        RepairPathSegmentsLos(result, avoidCenterVal, avoidRad, minAvoidDistSq, deadlineTicks);

        return result;
    }

    private static ulong PackOctreeNode(ushort l0, ushort l1, int subLevel, int x, int y, int z)
        => l0 | ((ulong)l1 << 16) | ((ulong)subLevel << 32) | ((ulong)x << 35) | ((ulong)y << 38) | ((ulong)z << 41);

    private static void UnpackOctreeNode(ulong key, out ushort l0, out ushort l1, out int subLevel, out int x, out int y, out int z)
    {
        l0 = (ushort)(key & 0xFFFF);
        l1 = (ushort)((key >> 16) & 0xFFFF);
        subLevel = (int)((key >> 32) & 0x7);
        x = (int)((key >> 35) & 0x7);
        y = (int)((key >> 38) & 0x7);
        z = (int)((key >> 41) & 0x7);
    }

    private ulong LiftVoxel(ulong vox, Dictionary<ulong, L2Summary> l2Cache)
    {
        var tmp = vox;
        var l0 = VoxelMap.DecodeIndex(ref tmp);
        var l1 = VoxelMap.DecodeIndex(ref tmp);
        var l2 = VoxelMap.DecodeIndex(ref tmp);

        if (l1 == VoxelMap.IndexLevelMask)
            return PackOctreeNode(l0, VoxelMap.IndexLevelMask, 0, 0, 0, 0);
        if (l2 == VoxelMap.IndexLevelMask)
            return PackOctreeNode(l0, l1, 1, 0, 0, 0);

        var (x, y, z) = _l2Desc.IndexToVoxel(l2);
        var l2Tile = GetL2Tile(l0, l1);
        if (l2Tile != null)
        {
            var summary = GetL2Summary(l0, l1, l2Tile, l2Cache);
            int b4 = (((z >> 2) << 1) + (x >> 2)) * 2 + (y >> 2);
            if (((summary.Empty4 >> b4) & 1) != 0)
                return PackOctreeNode(l0, l1, 2, x & ~3, y & ~3, z & ~3);
            int b2 = (((z >> 1) << 2) + (x >> 1)) * 4 + (y >> 1);
            if (((summary.Empty2 >> b2) & 1UL) != 0)
                return PackOctreeNode(l0, l1, 3, x & ~1, y & ~1, z & ~1);
        }

        return PackOctreeNode(l0, l1, 4, x, y, z);
    }

    private (Vector3 min, Vector3 max) OctreeNodeBounds(ulong key)
    {
        UnpackOctreeNode(key, out var l0, out var l1, out var subLevel, out var x, out var y, out var z);
        var l0Coords = _l0Desc.IndexToVoxel(l0);
        var l0Min = _volume.RootTile.BoundsMin + new Vector3(l0Coords.x, l0Coords.y, l0Coords.z) * _l0Desc.CellSize;
        if (subLevel == 0)
            return (l0Min, l0Min + _l0Desc.CellSize);

        var l1Coords = _l1Desc.IndexToVoxel(l1);
        var l1Min = l0Min + new Vector3(l1Coords.x, l1Coords.y, l1Coords.z) * _l1Desc.CellSize;
        if (subLevel == 1)
            return (l1Min, l1Min + _l1Desc.CellSize);

        int size = 1 << (4 - subLevel);
        var bMin = l1Min + new Vector3(x, y, z) * _l2Desc.CellSize;
        return (bMin, bMin + new Vector3(size) * _l2Desc.CellSize);
    }

    private VoxelMap.Tile? GetL2Tile(ushort l0, ushort l1)
    {
        var d0 = _volume.RootTile.Contents[l0];
        if ((d0 & VoxelMap.VoxelOccupiedBit) == 0)
            return null;
        var id0 = d0 & VoxelMap.VoxelIdMask;
        if (id0 == VoxelMap.VoxelIdMask)
            return null;
        var l1Tile = _volume.RootTile.Subdivision[id0];
        var d1 = l1Tile.Contents[l1];
        if ((d1 & VoxelMap.VoxelOccupiedBit) == 0)
            return null;
        var id1 = d1 & VoxelMap.VoxelIdMask;
        if (id1 == VoxelMap.VoxelIdMask)
            return null;
        return l1Tile.Subdivision[id1];
    }

    private L2Summary GetL2Summary(ushort l0, ushort l1, VoxelMap.Tile l2Tile, Dictionary<ulong, L2Summary> cache)
    {
        var key = ((ulong)l0 << 16) | l1;
        if (cache.TryGetValue(key, out var summary))
            return summary;

        var contents = l2Tile.Contents;
        ulong empty2 = 0;
        ulong solid2 = 0;
        for (int oz = 0; oz < 4; ++oz)
        {
            for (int ox = 0; ox < 4; ++ox)
            {
                for (int oy = 0; oy < 4; ++oy)
                {
                    int bx = ox << 1, by = oy << 1, bz = oz << 1;
                    bool allEmpty = true;
                    bool allSolid = true;
                    for (int dz = 0; dz < 2; ++dz)
                    {
                        for (int dx = 0; dx < 2; ++dx)
                        {
                            for (int dy = 0; dy < 2; ++dy)
                            {
                                bool occ = (contents[_l2Desc.VoxelToIndex(bx + dx, by + dy, bz + dz)] & VoxelMap.VoxelOccupiedBit) != 0;
                                if (occ)
                                    allEmpty = false;
                                else
                                    allSolid = false;
                            }
                        }
                    }

                    var bit = 1UL << ((oz * 4 + ox) * 4 + oy);
                    if (allEmpty)
                        empty2 |= bit;
                    else if (allSolid)
                        solid2 |= bit;
                }
            }
        }

        byte empty4 = 0;
        byte solid4 = 0;
        for (int qz = 0; qz < 2; ++qz)
        {
            for (int qx = 0; qx < 2; ++qx)
            {
                for (int qy = 0; qy < 2; ++qy)
                {
                    bool allEmpty = true;
                    bool allSolid = true;
                    for (int dz = 0; dz < 2; ++dz)
                    {
                        for (int dx = 0; dx < 2; ++dx)
                        {
                            for (int dy = 0; dy < 2; ++dy)
                            {
                                var bit2 = 1UL << (((qz * 2 + dz) * 4 + (qx * 2 + dx)) * 4 + (qy * 2 + dy));
                                if ((empty2 & bit2) == 0)
                                    allEmpty = false;
                                if ((solid2 & bit2) == 0)
                                    allSolid = false;
                            }
                        }
                    }

                    var bit4 = 1 << ((qz * 2 + qx) * 2 + qy);
                    if (allEmpty)
                        empty4 |= (byte)bit4;
                    else if (allSolid)
                        solid4 |= (byte)bit4;
                }
            }
        }

        summary = new L2Summary { Empty4 = empty4, Solid4 = solid4, Empty2 = empty2, Solid2 = solid2 };
        cache[key] = summary;
        return summary;
    }

    private void CollectOctreeNeighbours(ulong key, Dictionary<ulong, L2Summary> l2Cache, List<ulong> outNeighbours)
    {
        UnpackOctreeNode(key, out var l0, out var l1, out var subLevel, out var x, out var y, out var z);
        var l0Coords = _l0Desc.IndexToVoxel(l0);
        var rootContents = _volume.RootTile.Contents;

        if (subLevel == 0)
        {
            foreach (var (dx, dy, dz) in CoarseCardinalDirections)
            {
                var nl0Coords = (l0Coords.x + dx, l0Coords.y + dy, l0Coords.z + dz);
                if (!_l0Desc.InBounds(nl0Coords))
                    continue;
                var nl0 = _l0Desc.VoxelToIndex(nl0Coords);
                var d0 = rootContents[nl0];
                if ((d0 & VoxelMap.VoxelOccupiedBit) == 0)
                {
                    outNeighbours.Add(PackOctreeNode(nl0, VoxelMap.IndexLevelMask, 0, 0, 0, 0));
                    continue;
                }
                var id0 = d0 & VoxelMap.VoxelIdMask;
                if (id0 == VoxelMap.VoxelIdMask)
                    continue;

                var l1Tile = _volume.RootTile.Subdivision[id0];
                var (lx0, lx1) = dx == 0 ? (0, 7) : dx > 0 ? (0, 0) : (7, 7);
                var (ly0, ly1) = dy == 0 ? (0, 7) : dy > 0 ? (0, 0) : (7, 7);
                var (lz0, lz1) = dz == 0 ? (0, 7) : dz > 0 ? (0, 0) : (7, 7);
                for (int lz = lz0; lz <= lz1; ++lz)
                {
                    for (int lx = lx0; lx <= lx1; ++lx)
                    {
                        for (int ly = ly0; ly <= ly1; ++ly)
                        {
                            var nl1 = _l1Desc.VoxelToIndex(lx, ly, lz);
                            var d1 = l1Tile.Contents[nl1];
                            if ((d1 & VoxelMap.VoxelOccupiedBit) == 0)
                            {
                                outNeighbours.Add(PackOctreeNode(nl0, nl1, 1, 0, 0, 0));
                                continue;
                            }
                            var id1 = d1 & VoxelMap.VoxelIdMask;
                            if (id1 == VoxelMap.VoxelIdMask)
                                continue;

                            var l2Tile = l1Tile.Subdivision[id1];
                            var summary = GetL2Summary(nl0, nl1, l2Tile, l2Cache);
                            EmitFaceInL2(nl0, nl1, l2Tile, summary,
                                dx == 0 ? 0 : dx > 0 ? 0 : 7,
                                dy == 0 ? 0 : dy > 0 ? 0 : 7,
                                dz == 0 ? 0 : dz > 0 ? 0 : 7,
                                dx == 0 ? 7 : dx > 0 ? 0 : 7,
                                dy == 0 ? 7 : dy > 0 ? 0 : 7,
                                dz == 0 ? 7 : dz > 0 ? 0 : 7,
                                outNeighbours);
                        }
                    }
                }
            }
            return;
        }

        var l1Coords = _l1Desc.IndexToVoxel(l1);
        int size = subLevel == 1 ? 8 : 1 << (4 - subLevel);

        foreach (var (dx, dy, dz) in CoarseCardinalDirections)
        {
            if (subLevel >= 2)
            {
                int nx = x + (dx > 0 ? size : dx < 0 ? -1 : 0);
                int ny = y + (dy > 0 ? size : dy < 0 ? -1 : 0);
                int nz = z + (dz > 0 ? size : dz < 0 ? -1 : 0);
                if (nx >= 0 && nx < 8 && ny >= 0 && ny < 8 && nz >= 0 && nz < 8)
                {
                    var l2Tile = GetL2Tile(l0, l1);
                    if (l2Tile != null)
                    {
                        var summary = GetL2Summary(l0, l1, l2Tile, l2Cache);
                        EmitFaceInL2(l0, l1, l2Tile, summary,
                            dx == 0 ? x : nx,
                            dy == 0 ? y : ny,
                            dz == 0 ? z : nz,
                            dx == 0 ? x + size - 1 : nx,
                            dy == 0 ? y + size - 1 : ny,
                            dz == 0 ? z + size - 1 : nz,
                            outNeighbours);
                    }
                    continue;
                }
            }

            var nl1Coords = (l1Coords.x + dx, l1Coords.y + dy, l1Coords.z + dz);
            ushort nl0;
            ushort nl1;
            if (_l1Desc.InBounds(nl1Coords))
            {
                nl0 = l0;
                nl1 = _l1Desc.VoxelToIndex(nl1Coords);
            }
            else
            {
                var nl0Coords = (l0Coords.x + dx, l0Coords.y + dy, l0Coords.z + dz);
                if (!_l0Desc.InBounds(nl0Coords))
                    continue;
                nl0 = _l0Desc.VoxelToIndex(nl0Coords);
                int nl1X = dx == 0 ? l1Coords.x : dx > 0 ? 0 : 7;
                int nl1Y = dy == 0 ? l1Coords.y : dy > 0 ? 0 : 7;
                int nl1Z = dz == 0 ? l1Coords.z : dz > 0 ? 0 : 7;
                nl1 = _l1Desc.VoxelToIndex(nl1X, nl1Y, nl1Z);
            }

            var d0 = rootContents[nl0];
            if ((d0 & VoxelMap.VoxelOccupiedBit) == 0)
            {
                outNeighbours.Add(PackOctreeNode(nl0, VoxelMap.IndexLevelMask, 0, 0, 0, 0));
                continue;
            }
            var id0 = d0 & VoxelMap.VoxelIdMask;
            if (id0 == VoxelMap.VoxelIdMask)
                continue;

            var nl1Tile = _volume.RootTile.Subdivision[id0];
            var d1 = nl1Tile.Contents[nl1];
            if ((d1 & VoxelMap.VoxelOccupiedBit) == 0)
            {
                outNeighbours.Add(PackOctreeNode(nl0, nl1, 1, 0, 0, 0));
                continue;
            }
            var id1 = d1 & VoxelMap.VoxelIdMask;
            if (id1 == VoxelMap.VoxelIdMask)
                continue;

            var nl2Tile = nl1Tile.Subdivision[id1];
            var nSummary = GetL2Summary(nl0, nl1, nl2Tile, l2Cache);
            int rx0 = dx == 0 ? (subLevel == 1 ? 0 : x) : (dx > 0 ? 0 : 7);
            int ry0 = dy == 0 ? (subLevel == 1 ? 0 : y) : (dy > 0 ? 0 : 7);
            int rz0 = dz == 0 ? (subLevel == 1 ? 0 : z) : (dz > 0 ? 0 : 7);
            int rx1 = dx == 0 ? (subLevel == 1 ? 7 : x + size - 1) : rx0;
            int ry1 = dy == 0 ? (subLevel == 1 ? 7 : y + size - 1) : ry0;
            int rz1 = dz == 0 ? (subLevel == 1 ? 7 : z + size - 1) : rz0;
            EmitFaceInL2(nl0, nl1, nl2Tile, nSummary, rx0, ry0, rz0, rx1, ry1, rz1, outNeighbours);
        }
    }

    private void EmitFaceInL2(
        ushort l0,
        ushort l1,
        VoxelMap.Tile l2Tile,
        L2Summary summary,
        int rx0, int ry0, int rz0,
        int rx1, int ry1, int rz1,
        List<ulong> outNeighbours)
    {
        var contents = l2Tile.Contents;
        int qx0 = rx0 >> 2, qx1 = rx1 >> 2;
        int qy0 = ry0 >> 2, qy1 = ry1 >> 2;
        int qz0 = rz0 >> 2, qz1 = rz1 >> 2;

        for (int qz = qz0; qz <= qz1; ++qz)
        {
            for (int qx = qx0; qx <= qx1; ++qx)
            {
                for (int qy = qy0; qy <= qy1; ++qy)
                {
                    int b4 = ((qz << 1) + qx) * 2 + qy;
                    if (((summary.Solid4 >> b4) & 1) != 0)
                        continue;

                    int oxBase = qx << 2, oyBase = qy << 2, ozBase = qz << 2;
                    if (((summary.Empty4 >> b4) & 1) != 0)
                    {
                        outNeighbours.Add(PackOctreeNode(l0, l1, 2, oxBase, oyBase, ozBase));
                        continue;
                    }

                    int ix0 = Math.Max(rx0, oxBase), ix1 = Math.Min(rx1, oxBase + 3);
                    int iy0 = Math.Max(ry0, oyBase), iy1 = Math.Min(ry1, oyBase + 3);
                    int iz0 = Math.Max(rz0, ozBase), iz1 = Math.Min(rz1, ozBase + 3);

                    int bx0 = ix0 >> 1, bx1 = ix1 >> 1;
                    int by0 = iy0 >> 1, by1 = iy1 >> 1;
                    int bz0 = iz0 >> 1, bz1 = iz1 >> 1;
                    for (int bz = bz0; bz <= bz1; ++bz)
                    {
                        for (int bx = bx0; bx <= bx1; ++bx)
                        {
                            for (int by = by0; by <= by1; ++by)
                            {
                                int b2 = ((bz << 2) + bx) * 4 + by;
                                if (((summary.Solid2 >> b2) & 1UL) != 0)
                                    continue;

                                int lxBase = bx << 1, lyBase = by << 1, lzBase = bz << 1;
                                if (((summary.Empty2 >> b2) & 1UL) != 0)
                                {
                                    outNeighbours.Add(PackOctreeNode(l0, l1, 3, lxBase, lyBase, lzBase));
                                    continue;
                                }

                                int fx0 = Math.Max(ix0, lxBase), fx1 = Math.Min(ix1, lxBase + 1);
                                int fy0 = Math.Max(iy0, lyBase), fy1 = Math.Min(iy1, lyBase + 1);
                                int fz0 = Math.Max(iz0, lzBase), fz1 = Math.Min(iz1, lzBase + 1);
                                for (int fz = fz0; fz <= fz1; ++fz)
                                {
                                    for (int fx = fx0; fx <= fx1; ++fx)
                                    {
                                        for (int fy = fy0; fy <= fy1; ++fy)
                                        {
                                            if ((contents[_l2Desc.VoxelToIndex(fx, fy, fz)] & VoxelMap.VoxelOccupiedBit) == 0)
                                                outNeighbours.Add(PackOctreeNode(l0, l1, 4, fx, fy, fz));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
