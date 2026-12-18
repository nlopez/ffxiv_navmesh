using System;
using System.Collections.Generic;
using System.Numerics;

namespace Navmesh.NavVolume;

public class PathfindLoopException(ulong from, ulong to, Vector3 fromP, Vector3 toP) : Exception {
    public readonly ulong FromVoxel = from;
    public readonly ulong ToVoxel = to;
    public readonly Vector3 FromPos = fromP;
    public readonly Vector3 ToPos = toP;

    public override string Message => $"An infinite loop occurred during the pathfind operation. (from={FromVoxel:X} / {FromPos}, to={ToVoxel:X} / {ToPos})";
}

public static class VoxelSearch
{
    private static readonly (int dx, int dy, int dz)[] CardinalDirections =
    [
        (0, 1, 0),
        (0, -1, 0),
        (1, 0, 0),
        (-1, 0, 0),
        (0, 0, 1),
        (0, 0, -1),
    ];

    public static bool IsIsolatedVoxelPocket(VoxelMap volume, ulong startVoxel, int maxVoxels = 64)
    {
        if (startVoxel == VoxelMap.InvalidVoxel || !volume.IsEmpty(startVoxel))
            return true;

        if (volume.Levels.Length < 3)
            return false;

        var tmp = startVoxel;
        var l0 = VoxelMap.DecodeIndex(ref tmp);
        var l1 = VoxelMap.DecodeIndex(ref tmp);
        var l2 = VoxelMap.DecodeIndex(ref tmp);
        if (l0 == VoxelMap.IndexLevelMask || l1 == VoxelMap.IndexLevelMask || l2 == VoxelMap.IndexLevelMask)
            return false;

        if (maxVoxels <= 1)
            return false;

        var l0Desc = volume.Levels[0];
        var l1Desc = volume.Levels[1];
        var l2Desc = volume.Levels[2];

        var visited = new HashSet<ulong>(maxVoxels);
        var queue = new Queue<ulong>(maxVoxels);
        visited.Add(startVoxel);
        queue.Enqueue(startVoxel);

        while (queue.Count > 0)
        {
            var cur = queue.Dequeue();
            var curTmp = cur;
            var cl0 = VoxelMap.DecodeIndex(ref curTmp);
            var cl1 = VoxelMap.DecodeIndex(ref curTmp);
            var cl2 = VoxelMap.DecodeIndex(ref curTmp);
            var l0Coords = l0Desc.IndexToVoxel(cl0);
            var l1Coords = l1Desc.IndexToVoxel(cl1);
            var l2Coords = l2Desc.IndexToVoxel(cl2);

            foreach (var (dx, dy, dz) in CardinalDirections)
            {
                var nl2 = (l2Coords.x + dx, l2Coords.y + dy, l2Coords.z + dz);
                if (l2Desc.InBounds(nl2))
                {
                    var nb = VoxelMap.EncodeIndex(l2Desc.VoxelToIndex(nl2));
                    nb = VoxelMap.EncodeIndex(cl1, nb);
                    nb = VoxelMap.EncodeIndex(cl0, nb);
                    if (volume.IsEmpty(nb) && visited.Add(nb))
                    {
                        if (visited.Count >= maxVoxels)
                            return false;
                        queue.Enqueue(nb);
                    }
                    continue;
                }

                var nl1 = (l1Coords.x + dx, l1Coords.y + dy, l1Coords.z + dz);
                if (l1Desc.InBounds(nl1))
                {
                    var nbL1 = VoxelMap.EncodeIndex(l1Desc.VoxelToIndex(nl1));
                    nbL1 = VoxelMap.EncodeIndex(cl0, nbL1);
                    if (volume.IsEmpty(nbL1))
                        return false;

                    int l2X = dx == 0 ? l2Coords.x : dx > 0 ? 0 : l2Desc.NumCellsX - 1;
                    int l2Y = dy == 0 ? l2Coords.y : dy > 0 ? 0 : l2Desc.NumCellsY - 1;
                    int l2Z = dz == 0 ? l2Coords.z : dz > 0 ? 0 : l2Desc.NumCellsZ - 1;
                    var nb = VoxelMap.EncodeSubIndex(nbL1, l2Desc.VoxelToIndex(l2X, l2Y, l2Z), 2);
                    if (volume.IsEmpty(nb) && visited.Add(nb))
                    {
                        if (visited.Count >= maxVoxels)
                            return false;
                        queue.Enqueue(nb);
                    }
                    continue;
                }

                var nl0 = (l0Coords.x + dx, l0Coords.y + dy, l0Coords.z + dz);
                if (l0Desc.InBounds(nl0))
                {
                    var nbL0 = VoxelMap.EncodeIndex(l0Desc.VoxelToIndex(nl0));
                    if (volume.IsEmpty(nbL0))
                        return false;

                    int l1X = dx == 0 ? l1Coords.x : dx > 0 ? 0 : l1Desc.NumCellsX - 1;
                    int l1Y = dy == 0 ? l1Coords.y : dy > 0 ? 0 : l1Desc.NumCellsY - 1;
                    int l1Z = dz == 0 ? l1Coords.z : dz > 0 ? 0 : l1Desc.NumCellsZ - 1;
                    var nbL1 = VoxelMap.EncodeSubIndex(nbL0, l1Desc.VoxelToIndex(l1X, l1Y, l1Z), 1);
                    if (volume.IsEmpty(nbL1))
                        return false;

                    int l2X = dx == 0 ? l2Coords.x : dx > 0 ? 0 : l2Desc.NumCellsX - 1;
                    int l2Y = dy == 0 ? l2Coords.y : dy > 0 ? 0 : l2Desc.NumCellsY - 1;
                    int l2Z = dz == 0 ? l2Coords.z : dz > 0 ? 0 : l2Desc.NumCellsZ - 1;
                    var nb = VoxelMap.EncodeSubIndex(nbL1, l2Desc.VoxelToIndex(l2X, l2Y, l2Z), 2);
                    if (volume.IsEmpty(nb) && visited.Add(nb))
                    {
                        if (visited.Count >= maxVoxels)
                            return false;
                        queue.Enqueue(nb);
                    }
                }
            }
        }

        return true;
    }

    public static IEnumerable<(ulong index, bool empty)> EnumerateLeafVoxels(VoxelMap volume, Vector3 center, Vector3 halfExtent)
        => volume.RootTile.EnumerateLeafVoxels(center - halfExtent, center + halfExtent);

    public static Vector3 FindClosestVoxelPoint(VoxelMap volume, ulong index, Vector3 p, float eps = 0.1f)
    {
        var (min, max) = volume.VoxelBounds(index, eps);
        return Vector3.Clamp(p, min, max);
    }

    public static ulong FindNearestEmptyVoxel(VoxelMap volume, Vector3 center, Vector3 halfExtent)
    {
        var cv = volume.FindLeafVoxel(center);
        //Service.Log.Debug($"Searching {cv}");
        if (cv.empty)
            return cv.voxel; // fast path: the cell is empty already

        float minDist = float.MaxValue;
        ulong res = VoxelMap.InvalidVoxel;
        foreach (var v in volume.RootTile.EnumerateLeafVoxels(center - halfExtent, center + halfExtent))
        {
            if (!v.empty)
                continue;

            var p = FindClosestVoxelPoint(volume, v.index, center, 0);
            var d = p - center;
            var dist = d.LengthSquared();
            if (d.X != 0 || d.Z != 0)
                dist += 100; // penalty for moving sideways vs up - TODO reconsider...
            if (d.Y < 0)
                dist += 400; // penalty for lower voxels to reduce chance of it being underground - TODO reconsider...
            // Service.Log.Debug($"Considering {v.index:X} @ {p.X}x{p.Y}x{p.Z}: {dist}, min so far {minDist}");

            if (dist < minDist)
            {
                minDist = dist;
                res = v.index;
            }
        }
        return res;
    }

    // enumerate entered voxels along line; starting voxel is not returned, ending voxel is
    public static IEnumerable<(ulong voxel, float t, bool empty)> EnumerateVoxelsInLine(VoxelMap volume, ulong fromVoxel, ulong toVoxel, Vector3 fromPos, Vector3 toPos)
    {
        var origFrom = fromVoxel;
        var ab = toPos - fromPos;
        var eps = 0.1f / ab.Length();
        while (fromVoxel != toVoxel)
        {
            var (vmin, vmax) = volume.VoxelBounds(fromVoxel, 0);
            // find closest intersection among three (out of six) neighbours
            // line-plane intersection: Q = A + AB*t, PQ*n=0 => (PA + tAB)*n = 0 => t = AP*n / AB*n
            var tx = ab.X == 0 ? float.MaxValue : ((ab.X > 0 ? vmax.X : vmin.X) - fromPos.X) / ab.X;
            var ty = ab.Y == 0 ? float.MaxValue : ((ab.Y > 0 ? vmax.Y : vmin.Y) - fromPos.Y) / ab.Y;
            var tz = ab.Z == 0 ? float.MaxValue : ((ab.Z > 0 ? vmax.Z : vmin.Z) - fromPos.Z) / ab.Z;
            var t = Math.Min(Math.Min(tx, ty), Math.Min(tz, 1));
            // Service.Log.Debug($"{fromVoxel:X} -> {toVoxel:X}: t={tx:f3}x{ty:f3}x{tz:f3}={t:f3}");
            var tAdj = Math.Min(t + eps, 1);
            var proj = fromPos + tAdj * ab;
            var (nextVoxel, nextEmpty) = volume.FindLeafVoxel(proj.Floor());
            if (nextVoxel == fromVoxel)
                throw new PathfindLoopException(origFrom, toVoxel, fromPos, toPos);
            yield return (nextVoxel, t, nextEmpty);
            fromVoxel = nextVoxel;
        }
    }

    public static bool LineOfSight(VoxelMap volume, ulong fromVoxel, ulong toVoxel, Vector3 fromPos, Vector3 toPos)
    {
        if (fromVoxel == toVoxel)
            return true;

        var origFrom = fromVoxel;
        var ab = toPos - fromPos;
        float len = ab.Length();
        if (len < 1e-6f)
            return true;

        float eps = 0.1f / len;
        float invAbX = ab.X != 0 ? 1f / ab.X : 0f;
        float invAbY = ab.Y != 0 ? 1f / ab.Y : 0f;
        float invAbZ = ab.Z != 0 ? 1f / ab.Z : 0f;

        while (fromVoxel != toVoxel)
        {
            var (vmin, vmax) = volume.VoxelBounds(fromVoxel, 0);
            var tx = ab.X == 0 ? float.MaxValue : ((ab.X > 0 ? vmax.X : vmin.X) - fromPos.X) * invAbX;
            var ty = ab.Y == 0 ? float.MaxValue : ((ab.Y > 0 ? vmax.Y : vmin.Y) - fromPos.Y) * invAbY;
            var tz = ab.Z == 0 ? float.MaxValue : ((ab.Z > 0 ? vmax.Z : vmin.Z) - fromPos.Z) * invAbZ;
            var t = Math.Min(Math.Min(tx, ty), Math.Min(tz, 1f));
            var tAdj = Math.Min(t + eps, 1f);
            var proj = fromPos + tAdj * ab;
            var (nextVoxel, nextEmpty) = volume.FindLeafVoxel(proj.Floor());
            if (nextVoxel == fromVoxel)
                throw new PathfindLoopException(origFrom, toVoxel, fromPos, toPos);
            if (!nextEmpty)
                return false;
            fromVoxel = nextVoxel;
        }
        return true;
    }
}
