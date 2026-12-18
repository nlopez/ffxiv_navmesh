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
    public const float DefaultFlightHeadroom = 2.0f;
    public const float DefaultFlightLateralRadius = 0.55f;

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

    public static float ProbeUpwardClearance(VoxelMap volume, Vector3 pos, float maxHeight = 6.0f)
    {
        float maxY = pos.Y + maxHeight;
        var probe = pos;

        for (int step = 0; step < 16 && probe.Y <= maxY; ++step)
        {
            var leaf = volume.FindLeafVoxel(probe);
            if (leaf.voxel == VoxelMap.InvalidVoxel)
                return MathF.Max(0f, probe.Y - pos.Y);

            var bounds = volume.VoxelBounds(leaf.voxel, 0f);
            if (!leaf.empty)
                return step == 0 ? 0f : MathF.Max(0f, bounds.min.Y - pos.Y);

            if (bounds.max.Y >= maxY)
                return maxHeight;

            probe.Y = bounds.max.Y + 0.1f;
        }

        return maxHeight;
    }

    public static bool HasFlightHeadroom(VoxelMap volume, Vector3 pos, float headroom = DefaultFlightHeadroom)
        => ProbeUpwardClearance(volume, pos, headroom) >= headroom - 1e-3f;

    public static bool FlightLineOfSight(
        VoxelMap volume,
        ulong fromVoxel,
        ulong toVoxel,
        Vector3 fromPos,
        Vector3 toPos,
        float headroom = DefaultFlightHeadroom,
        float lateralRadius = DefaultFlightLateralRadius,
        bool requireEndpointLateral = true)
    {
        bool checkHead = headroom > 0.05f;
        bool checkLat = lateralRadius > 0.05f;
        float padHead = checkHead ? headroom : 0f;
        float padLat = checkLat ? lateralRadius : 0f;

        var curVoxel = fromVoxel;
        var (vmin, vmax) = volume.VoxelBounds(curVoxel, 0f);
        bool needsCapsuleCheck = !IsCoarseOpenVoxel(curVoxel, vmin, vmax, padLat, padHead)
            || !InCoarseInterior(fromPos, vmin, vmax, padLat, padHead);

        if (fromVoxel != toVoxel)
        {
            var ab = toPos - fromPos;
            float len = ab.Length();
            if (len >= 1e-6f)
            {
                float eps = 0.1f / len;
                float invAbX = ab.X != 0 ? 1f / ab.X : 0f;
                float invAbY = ab.Y != 0 ? 1f / ab.Y : 0f;
                float invAbZ = ab.Z != 0 ? 1f / ab.Z : 0f;
                float curT = 0f;
                bool hasPendingYDown = false;
                float pendingYDownT = 0f;
                Vector3 yDownMin = default;
                Vector3 yDownMax = default;

                while (curVoxel != toVoxel)
                {
                    var tx = ab.X == 0 ? float.MaxValue : ((ab.X > 0 ? vmax.X : vmin.X) - fromPos.X) * invAbX;
                    var ty = ab.Y == 0 ? float.MaxValue : ((ab.Y > 0 ? vmax.Y : vmin.Y) - fromPos.Y) * invAbY;
                    var tz = ab.Z == 0 ? float.MaxValue : ((ab.Z > 0 ? vmax.Z : vmin.Z) - fromPos.Z) * invAbZ;
                    var t = Math.Min(Math.Min(tx, ty), Math.Min(tz, 1f));
                    var tAdj = Math.Min(t + eps, 1f);
                    var proj = fromPos + tAdj * ab;
                    var (nextVoxel, nextEmpty) = volume.FindLeafVoxel(proj.Floor());
                    if (nextVoxel == curVoxel)
                        return false;
                    if (!nextEmpty)
                        return false;

                    var (nextMin, nextMax) = volume.VoxelBounds(nextVoxel, 0f);
                    if (!needsCapsuleCheck)
                    {
                        if (!IsCoarseOpenVoxel(nextVoxel, nextMin, nextMax, padLat, padHead))
                        {
                            needsCapsuleCheck = true;
                        }
                        else
                        {
                            if (hasPendingYDown)
                            {
                                if (pendingYDownT > t)
                                {
                                    needsCapsuleCheck = true;
                                }
                                else
                                {
                                    var pShift = fromPos + pendingYDownT * ab;
                                    if (!InCoarseXZ(pShift, vmin, vmax, padLat) || !InCoarseXZ(pShift, yDownMin, yDownMax, padLat))
                                        needsCapsuleCheck = true;
                                }
                                hasPendingYDown = false;
                            }

                            if (!needsCapsuleCheck)
                            {
                                var pCross = fromPos + t * ab;
                                if (ty <= tx && ty <= tz)
                                {
                                    if (!InCoarseXZ(pCross, vmin, vmax, padLat) || !InCoarseXZ(pCross, nextMin, nextMax, padLat))
                                    {
                                        needsCapsuleCheck = true;
                                    }
                                    else if (checkHead && ab.Y > 0f)
                                    {
                                        float tUp = t - padHead * invAbY;
                                        if (tUp < curT)
                                        {
                                            needsCapsuleCheck = true;
                                        }
                                        else
                                        {
                                            var pUp = fromPos + tUp * ab;
                                            if (!InCoarseXZ(pUp, vmin, vmax, padLat) || !InCoarseXZ(pUp, nextMin, nextMax, padLat))
                                                needsCapsuleCheck = true;
                                        }
                                    }
                                    else if (checkHead && ab.Y < 0f)
                                    {
                                        pendingYDownT = t - padHead * invAbY;
                                        hasPendingYDown = true;
                                        yDownMin = vmin;
                                        yDownMax = vmax;
                                    }
                                }
                                else if (tx <= tz)
                                {
                                    if (!(pCross.Z > vmin.Z + padLat && pCross.Z < vmax.Z - padLat
                                        && pCross.Y >= vmin.Y && pCross.Y + padHead < vmax.Y
                                        && pCross.Z > nextMin.Z + padLat && pCross.Z < nextMax.Z - padLat
                                        && pCross.Y >= nextMin.Y && pCross.Y + padHead < nextMax.Y))
                                    {
                                        needsCapsuleCheck = true;
                                    }
                                }
                                else
                                {
                                    if (!(pCross.X > vmin.X + padLat && pCross.X < vmax.X - padLat
                                        && pCross.Y >= vmin.Y && pCross.Y + padHead < vmax.Y
                                        && pCross.X > nextMin.X + padLat && pCross.X < nextMax.X - padLat
                                        && pCross.Y >= nextMin.Y && pCross.Y + padHead < nextMax.Y))
                                    {
                                        needsCapsuleCheck = true;
                                    }
                                }
                            }
                        }

                        curT = t;
                    }

                    vmin = nextMin;
                    vmax = nextMax;
                    curVoxel = nextVoxel;
                }

                if (!needsCapsuleCheck && hasPendingYDown)
                {
                    if (pendingYDownT > 1f)
                    {
                        needsCapsuleCheck = true;
                    }
                    else
                    {
                        var pShift = fromPos + pendingYDownT * ab;
                        if (!InCoarseXZ(pShift, vmin, vmax, padLat) || !InCoarseXZ(pShift, yDownMin, yDownMax, padLat))
                            needsCapsuleCheck = true;
                    }
                }
            }
        }

        if (!needsCapsuleCheck && InCoarseInterior(toPos, vmin, vmax, padLat, padHead))
            return true;

        var head = new Vector3(0f, headroom, 0f);
        if (checkHead && !SafeRay(volume, fromPos + head, toPos + head))
            return false;

        if (checkLat)
        {
            float dx = toPos.X - fromPos.X;
            float dz = toPos.Z - fromPos.Z;
            float horizSq = dx * dx + dz * dz;
            if (horizSq > 0.0625f)
            {
                float invH = 1f / MathF.Sqrt(horizSq);
                var perp = new Vector3(-dz * invH * lateralRadius, 0f, dx * invH * lateralRadius);

                if (requireEndpointLateral)
                {
                    if (!SafeRay(volume, fromPos + perp, toPos + perp) ||
                        !SafeRay(volume, fromPos - perp, toPos - perp))
                        return false;

                    if (checkHead && (
                        !SafeRay(volume, fromPos + perp + head, toPos + perp + head) ||
                        !SafeRay(volume, fromPos - perp + head, toPos - perp + head)))
                        return false;
                }
                else
                {
                    if (!SafeInteriorRay(volume, fromPos + perp, toPos + perp) ||
                        !SafeInteriorRay(volume, fromPos - perp, toPos - perp))
                        return false;

                    if (checkHead && (
                        !SafeInteriorRay(volume, fromPos + perp + head, toPos + perp + head) ||
                        !SafeInteriorRay(volume, fromPos - perp + head, toPos - perp + head)))
                        return false;
                }
            }
        }

        return true;
    }

    public static bool FlightLineOfSight(
        VoxelMap volume,
        Vector3 fromPos,
        Vector3 toPos,
        float headroom = DefaultFlightHeadroom,
        float lateralRadius = DefaultFlightLateralRadius,
        bool requireEndpointLateral = true)
    {
        var va = volume.FindLeafVoxel(fromPos);
        if (va.voxel == VoxelMap.InvalidVoxel || !va.empty)
            return false;

        var vb = volume.FindLeafVoxel(toPos);
        if (vb.voxel == VoxelMap.InvalidVoxel || !vb.empty)
            return false;

        return FlightLineOfSight(volume, va.voxel, vb.voxel, fromPos, toPos, headroom, lateralRadius, requireEndpointLateral);
    }

    private static bool IsCoarseOpenVoxel(ulong voxel, Vector3 vmin, Vector3 vmax, float padLat, float padHead)
    {
        if (((voxel >> 32) & VoxelMap.IndexLevelMask) != VoxelMap.IndexLevelMask)
            return false;
        float sx = vmax.X - vmin.X;
        float sy = vmax.Y - vmin.Y;
        float sz = vmax.Z - vmin.Z;
        return sx > 4.0f && sy > 4.0f && sz > 4.0f
            && sx > padLat * 2f && sz > padLat * 2f && sy > padHead;
    }

    private static bool InCoarseXZ(Vector3 p, Vector3 vmin, Vector3 vmax, float padLat)
        => p.X > vmin.X + padLat && p.X < vmax.X - padLat
        && p.Z > vmin.Z + padLat && p.Z < vmax.Z - padLat;

    private static bool InCoarseInterior(Vector3 p, Vector3 vmin, Vector3 vmax, float padLat, float padHead)
        => InCoarseXZ(p, vmin, vmax, padLat)
        && p.Y >= vmin.Y && p.Y + padHead < vmax.Y;

    private static bool SafeInteriorRay(VoxelMap volume, Vector3 a, Vector3 b)
    {
        var va = volume.FindLeafVoxel(a);
        if (!va.empty)
            return true;

        var vb = volume.FindLeafVoxel(b);
        if (!vb.empty)
            return true;

        if (va.voxel == vb.voxel)
            return true;

        try
        {
            return LineOfSight(volume, va.voxel, vb.voxel, a, b);
        }
        catch (PathfindLoopException)
        {
            return false;
        }
    }

    private static bool SafeRay(VoxelMap volume, Vector3 a, Vector3 b)
    {
        var va = volume.FindLeafVoxel(a);
        if (va.voxel == VoxelMap.InvalidVoxel || !va.empty)
            return false;

        var vb = volume.FindLeafVoxel(b);
        if (vb.voxel == VoxelMap.InvalidVoxel || !vb.empty)
            return false;

        if (va.voxel == vb.voxel)
            return true;

        try
        {
            return LineOfSight(volume, va.voxel, vb.voxel, a, b);
        }
        catch (PathfindLoopException)
        {
            return false;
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
