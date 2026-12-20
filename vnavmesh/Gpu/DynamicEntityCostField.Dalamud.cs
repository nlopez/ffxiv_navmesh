using Dalamud.Game.ClientState.Objects.Enums;
using Dalamud.Game.ClientState.Objects.Types;
using Navmesh.Organic;
using System;
using System.Collections.Generic;
using System.Numerics;

namespace Navmesh.Gpu;

public sealed partial class DynamicEntityCostField
{
    private struct EntityTrack
    {
        public Vector2 PrevPosXZ;
        public Vector2 VelXZ;
        public float LastSeenTime;
    }

    private readonly GpuDynamicEntity[] _entityScratch = new GpuDynamicEntity[MaxEntities];
    private readonly Dictionary<ulong, EntityTrack> _tracks = new();
    private readonly List<ulong> _pruneKeys = new();

    private Vector2 _lastCenterXZ;
    private float _clock;
    private float _timeSinceUpdate = 1f;

    partial void ResetTracking()
    {
        _timeSinceUpdate = 1f;
        _lastCenterXZ = default;
        _tracks.Clear();
    }

    public void UpdateFromObjectTable(IGameObject player, Vector3 finalDestination, float dt, in OrganicConfigSnapshot cfg)
    {
        dt = Math.Clamp(dt, 1f / 240f, 0.2f);
        _clock += dt;
        _timeSinceUpdate += dt;

        var playerPos = player.Position;
        var playerXZ = new Vector2(playerPos.X, playerPos.Z);
        if (_timeSinceUpdate < 0.033f && Vector2.DistanceSquared(playerXZ, _lastCenterXZ) < 0.15f * 0.15f)
            return;

        _timeSinceUpdate = 0f;
        _lastCenterXZ = playerXZ;

        var destXZ = new Vector2(finalDestination.X, finalDestination.Z);
        int count = 0;

        foreach (var obj in Service.ObjectTable)
        {
            if (obj == null || obj.GameObjectId == player.GameObjectId)
                continue;

            var kind = obj.ObjectKind;
            if (kind is ObjectKind.None or ObjectKind.Companion or ObjectKind.Mount or ObjectKind.FollowMount
                or ObjectKind.AreaObject or ObjectKind.HousingEventObject or ObjectKind.Cutscene
                or ObjectKind.CardStand or ObjectKind.Ornament)
                continue;

            if (obj.OwnerId != 0 && obj.OwnerId == player.EntityId)
                continue;

            if (kind != ObjectKind.Aetheryte && !obj.IsTargetable)
                continue;

            if (kind == ObjectKind.BattleNpc && obj.IsDead)
                continue;

            var pos = obj.Position;
            if (MathF.Abs(pos.Y - playerPos.Y) > 4.5f)
                continue;

            var posXZ = new Vector2(pos.X, pos.Z);
            if (Vector2.DistanceSquared(posXZ, playerXZ) > 36f * 36f)
                continue;

            if (Vector2.DistanceSquared(posXZ, destXZ) < 2.2f * 2.2f)
                continue;

            ulong id = obj.GameObjectId;
            Vector2 velXZ = Vector2.Zero;
            if (_tracks.TryGetValue(id, out var track))
            {
                float trackDt = MathF.Max(0.01f, _clock - track.LastSeenTime);
                var instVel = (posXZ - track.PrevPosXZ) / trackDt;
                float speed = instVel.Length();
                if (speed > 15f)
                    instVel *= 15f / speed;
                velXZ = Vector2.Lerp(track.VelXZ, instVel, Math.Clamp(trackDt * 8f, 0f, 1f));
            }
            _tracks[id] = new EntityTrack
            {
                PrevPosXZ = posXZ,
                VelXZ = velXZ,
                LastSeenTime = _clock,
            };

            if (count >= MaxEntities)
                continue;

            float baseR = MathF.Max(obj.HitboxRadius, 0.45f);
            (float radius, float weight, float fwdBias) = kind switch
            {
                ObjectKind.Pc => (baseR + cfg.DynamicEntityPersonalSpace, 1.0f, 1.0f),
                ObjectKind.Retainer => (baseR + cfg.DynamicEntityPersonalSpace * 0.90f, 0.95f, 0.4f),
                ObjectKind.EventObj or ObjectKind.ReactionEventObject => (baseR + cfg.DynamicEntityPersonalSpace * 0.85f, 0.90f, 0.0f),
                ObjectKind.Aetheryte => (MathF.Max(obj.HitboxRadius, 1.2f) + cfg.DynamicEntityPersonalSpace * 0.5f, 1.15f, 0.0f),
                ObjectKind.GatheringPoint => (baseR + cfg.DynamicEntityPersonalSpace * 0.85f, 0.85f, 0.0f),
                ObjectKind.BattleNpc => (baseR + cfg.DynamicEntityPersonalSpace * 0.85f, 0.85f, 0.8f),
                ObjectKind.EventNpc => (baseR + cfg.DynamicEntityPersonalSpace * 0.75f, 0.75f, 0.5f),
                _ => (baseR + cfg.DynamicEntityPersonalSpace * 0.60f, 0.65f, 0.0f),
            };

            _entityScratch[count++] = new GpuDynamicEntity
            {
                PosXZ = posXZ,
                VelXZ = velXZ,
                Radius = MathF.Max(0.35f, radius),
                Weight = weight,
                ForwardBias = fwdBias,
            };
        }

        _pruneKeys.Clear();
        foreach (var (k, v) in _tracks)
        {
            if (_clock - v.LastSeenTime > 1.0f)
                _pruneKeys.Add(k);
        }
        foreach (var k in _pruneKeys)
            _tracks.Remove(k);

        UpdateEntities(playerXZ, _entityScratch.AsSpan(0, count));
    }

    private static bool TryClassifyArrivalAnchor(IGameObject obj, bool includeGathering, bool includeInteractables, out ArrivalAnchorKind anchorKind, out float maxDist)
    {
        anchorKind = default;
        maxDist = 0f;

        if (!obj.IsTargetable)
            return false;

        switch (obj.ObjectKind)
        {
            case ObjectKind.GatheringPoint:
                if (!includeGathering)
                    return false;
                anchorKind = ArrivalAnchorKind.GatheringPoint;
                maxDist = 4.2f;
                return true;

            case ObjectKind.EventNpc:
                if (!includeInteractables)
                    return false;
                anchorKind = ArrivalAnchorKind.InteractableNpc;
                maxDist = MathF.Min(5.5f, MathF.Max(4.2f, obj.HitboxRadius + 3.2f));
                return true;

            case ObjectKind.EventObj:
            case ObjectKind.ReactionEventObject:
                if (!includeInteractables)
                    return false;
                anchorKind = ArrivalAnchorKind.InteractableObject;
                maxDist = MathF.Min(5.5f, MathF.Max(4.2f, obj.HitboxRadius + 3.2f));
                return true;

            case ObjectKind.Aetheryte:
                if (!includeInteractables)
                    return false;
                anchorKind = ArrivalAnchorKind.Aetheryte;
                maxDist = MathF.Min(7.5f, MathF.Max(4.5f, obj.HitboxRadius + 3.5f));
                return true;

            default:
                return false;
        }
    }

    public static ArrivalCrowdContext? CaptureArrivalCrowdContext(Vector3 dest, bool includeGathering, bool includeInteractables)
    {
        if (!includeGathering && !includeInteractables)
            return null;

        var player = Service.ObjectTable.LocalPlayer;
        ulong localId = player?.GameObjectId ?? 0;

        ArrivalAnchorInfo? bestAnchor = null;
        float bestSurfaceDist = float.PositiveInfinity;
        float bestCenterDistSq = float.PositiveInfinity;
        List<Vector3>? players = null;
        bool hasClosePlayer = false;

        foreach (var obj in Service.ObjectTable)
        {
            if (obj == null || obj.GameObjectId == localId)
                continue;

            if (TryClassifyArrivalAnchor(obj, includeGathering, includeInteractables, out var anchorKind, out float maxDist))
            {
                var pos = obj.Position;
                if (MathF.Abs(pos.Y - dest.Y) > 3.5f)
                    continue;
                float dx = pos.X - dest.X;
                float dz = pos.Z - dest.Z;
                float distSq = dx * dx + dz * dz;
                if (distSq > maxDist * maxDist)
                    continue;
                float distXZ = MathF.Sqrt(distSq);
                float surfaceDist = MathF.Max(0f, distXZ - obj.HitboxRadius);
                if (surfaceDist < bestSurfaceDist - 1e-4f || (MathF.Abs(surfaceDist - bestSurfaceDist) <= 1e-4f && distSq < bestCenterDistSq))
                {
                    bestSurfaceDist = surfaceDist;
                    bestCenterDistSq = distSq;
                    bestAnchor = new ArrivalAnchorInfo(pos, obj.HitboxRadius, anchorKind);
                }
            }
            else if (obj.ObjectKind == ObjectKind.Pc)
            {
                var pos = obj.Position;
                float dy = MathF.Abs(pos.Y - dest.Y);
                if (dy > 5.0f)
                    continue;
                float dx = pos.X - dest.X;
                float dz = pos.Z - dest.Z;
                float distSq = dx * dx + dz * dz;
                if (distSq <= 12.0f * 12.0f)
                {
                    players ??= new List<Vector3>(8);
                    players.Add(pos);
                    if (dy <= 2.5f && distSq <= 4.0f * 4.0f)
                        hasClosePlayer = true;
                }
            }
        }

        if (!bestAnchor.HasValue && includeInteractables && hasClosePlayer)
            bestAnchor = new ArrivalAnchorInfo(dest, 0f, ArrivalAnchorKind.DestinationSpot);

        if (!bestAnchor.HasValue && (players == null || players.Count == 0))
            return null;

        return new ArrivalCrowdContext(bestAnchor, players?.ToArray() ?? []);
    }

    public static bool TryCaptureArrivalCrowd(Vector3 dest, bool includeGathering, bool includeInteractables, List<Vector3> otherPlayersScratch, out ArrivalAnchorInfo anchor)
    {
        otherPlayersScratch.Clear();
        anchor = default;

        if (!includeGathering && !includeInteractables)
            return false;

        var player = Service.ObjectTable.LocalPlayer;
        ulong localId = player?.GameObjectId ?? 0;

        bool foundAnchor = false;
        float bestSurfaceDist = float.PositiveInfinity;
        float bestCenterDistSq = float.PositiveInfinity;
        bool hasClosePlayer = false;

        foreach (var obj in Service.ObjectTable)
        {
            if (obj == null || obj.GameObjectId == localId)
                continue;

            if (TryClassifyArrivalAnchor(obj, includeGathering, includeInteractables, out var anchorKind, out float maxDist))
            {
                var pos = obj.Position;
                if (MathF.Abs(pos.Y - dest.Y) > 3.5f)
                    continue;
                float dx = pos.X - dest.X;
                float dz = pos.Z - dest.Z;
                float distSq = dx * dx + dz * dz;
                if (distSq > maxDist * maxDist)
                    continue;
                float distXZ = MathF.Sqrt(distSq);
                float surfaceDist = MathF.Max(0f, distXZ - obj.HitboxRadius);
                if (surfaceDist < bestSurfaceDist - 1e-4f || (MathF.Abs(surfaceDist - bestSurfaceDist) <= 1e-4f && distSq < bestCenterDistSq))
                {
                    bestSurfaceDist = surfaceDist;
                    bestCenterDistSq = distSq;
                    anchor = new ArrivalAnchorInfo(pos, obj.HitboxRadius, anchorKind);
                    foundAnchor = true;
                }
            }
            else if (obj.ObjectKind == ObjectKind.Pc)
            {
                var pos = obj.Position;
                float dy = MathF.Abs(pos.Y - dest.Y);
                if (dy > 5.0f)
                    continue;
                float dx = pos.X - dest.X;
                float dz = pos.Z - dest.Z;
                float distSq = dx * dx + dz * dz;
                if (distSq <= 12.0f * 12.0f)
                {
                    otherPlayersScratch.Add(pos);
                    if (dy <= 2.5f && distSq <= 4.0f * 4.0f)
                        hasClosePlayer = true;
                }
            }
        }

        if (!foundAnchor && includeInteractables && hasClosePlayer)
        {
            anchor = new ArrivalAnchorInfo(dest, 0f, ArrivalAnchorKind.DestinationSpot);
            foundAnchor = true;
        }

        if (!foundAnchor)
        {
            otherPlayersScratch.Clear();
            return false;
        }

        return true;
    }
}
