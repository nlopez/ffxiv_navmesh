using Dalamud.Game.ClientState.Objects.Enums;
using Dalamud.Game.ClientState.Objects.Types;
using Navmesh.Organic;
using System;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.InteropServices;

namespace Navmesh.Gpu;

/// <summary>
/// Zero-allocation SIMD 64x64 yalm local tactical cost field around the player.
/// Splats nearby players, retainers, NPCs, and event objects as velocity-aligned
/// anisotropic 2D Gaussians directly on the CPU with zero GPU driver sync stalls.
/// </summary>
public sealed class DynamicEntityCostField : IDisposable
{
    public const float WorldSize = 64.0f;
    public const int GridRes = 128;
    public const float TexelSize = WorldSize / GridRes;
    public const int MaxEntities = 256;

    [StructLayout(LayoutKind.Sequential)]
    public struct GpuDynamicEntity
    {
        public Vector2 PosXZ;
        public Vector2 VelXZ;
        public float Radius;
        public float Weight;
        public float ForwardBias;
        public float Pad;
    }

    private struct EntityTrack
    {
        public Vector2 PrevPosXZ;
        public Vector2 VelXZ;
        public float LastSeenTime;
    }

    private static readonly Vector<float> LaneIndices = CreateLaneIndices();

    private readonly GpuDynamicEntity[] _entityScratch = new GpuDynamicEntity[MaxEntities];
    private readonly float[] _costGrid = new float[GridRes * GridRes];
    private readonly Dictionary<ulong, EntityTrack> _tracks = new();
    private readonly List<ulong> _pruneKeys = new();

    private Vector2 _originXZ;
    private Vector2 _lastCenterXZ;
    private float _clock;
    private float _timeSinceUpdate = 1f;
    private bool _hasEntities;

    public bool HasEntities => _hasEntities;
    public Vector2 OriginXZ => _originXZ;
    public ReadOnlySpan<float> RawGrid => _costGrid;

    private static Vector<float> CreateLaneIndices()
    {
        int count = Vector<float>.Count;
        Span<float> lanes = stackalloc float[count];
        for (int i = 0; i < count; ++i)
            lanes[i] = i;
        return new Vector<float>(lanes);
    }

    public void Reset()
    {
        _hasEntities = false;
        _timeSinceUpdate = 1f;
        _lastCenterXZ = default;
        _tracks.Clear();
        Array.Clear(_costGrid);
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

    public void UpdateEntities(Vector2 centerXZ, ReadOnlySpan<GpuDynamicEntity> entities)
    {
        _originXZ = centerXZ - new Vector2(WorldSize * 0.5f);
        int count = Math.Min(entities.Length, MaxEntities);

        if (count == 0)
        {
            _hasEntities = false;
            Array.Clear(_costGrid);
            return;
        }

        _hasEntities = true;
        SplatSimd(_originXZ, entities[..count], _costGrid);
    }

    public bool Sample(Vector3 worldPos, out float cost, out Vector2 gradXZ)
    {
        cost = 0f;
        gradXZ = Vector2.Zero;
        if (!_hasEntities)
            return false;

        float gx = (worldPos.X - _originXZ.X) / TexelSize - 0.5f;
        float gz = (worldPos.Z - _originXZ.Y) / TexelSize - 0.5f;
        if (gx < 0f || gz < 0f || gx >= GridRes - 1 || gz >= GridRes - 1)
            return false;

        cost = SampleBilinear(gx, gz);
        float dpx = SampleBilinear(Math.Min(gx + 1f, GridRes - 1.001f), gz);
        float dmx = SampleBilinear(Math.Max(gx - 1f, 0f), gz);
        float dpz = SampleBilinear(gx, Math.Min(gz + 1f, GridRes - 1.001f));
        float dmz = SampleBilinear(gx, Math.Max(gz - 1f, 0f));

        gradXZ = new Vector2((dpx - dmx) / (2f * TexelSize), (dpz - dmz) / (2f * TexelSize));
        return true;
    }

    private float SampleBilinear(float gx, float gz)
    {
        int x0 = Math.Clamp((int)MathF.Floor(gx), 0, GridRes - 2);
        int z0 = Math.Clamp((int)MathF.Floor(gz), 0, GridRes - 2);
        float fx = Math.Clamp(gx - x0, 0f, 1f);
        float fz = Math.Clamp(gz - z0, 0f, 1f);

        int i00 = z0 * GridRes + x0;
        float c00 = _costGrid[i00];
        float c10 = _costGrid[i00 + 1];
        float c01 = _costGrid[i00 + GridRes];
        float c11 = _costGrid[i00 + GridRes + 1];

        float a = c00 + (c10 - c00) * fx;
        float b = c01 + (c11 - c01) * fx;
        return a + (b - a) * fz;
    }

    private static void SplatSimd(Vector2 originXZ, ReadOnlySpan<GpuDynamicEntity> entities, float[] grid)
    {
        Array.Clear(grid);

        int simdWidth = Vector<float>.Count;
        var vTexelStep = LaneIndices * TexelSize;
        var vNine = new Vector<float>(9.0f);
        var vEight = new Vector<float>(8.0f);
        var vEighth = new Vector<float>(0.125f);
        var vHalf = new Vector<float>(0.5f);
        var vEdgeFloor = new Vector<float>(0.017272f);
        var vEdgeNorm = new Vector<float>(1.017575f);

        for (int i = 0; i < entities.Length; ++i)
        {
            ref readonly var e = ref entities[i];
            float speed = e.VelXZ.Length();
            Vector2 center;
            Vector2 u;
            Vector2 v;
            float sigmaLong;
            float sigmaLat = MathF.Max(0.25f, e.Radius);

            if (speed > 0.25f)
            {
                u = e.VelXZ / speed;
                v = new Vector2(-u.Y, u.X);
                float lead = MathF.Min(speed * 0.35f, 1.5f);
                center = e.PosXZ + u * lead;
                sigmaLong = e.Radius + MathF.Min(speed * 0.35f, 2.2f) * e.ForwardBias;
            }
            else
            {
                u = Vector2.UnitX;
                v = Vector2.UnitY;
                center = e.PosXZ;
                sigmaLong = sigmaLat;
            }

            float maxR = 3f * MathF.Max(sigmaLong, sigmaLat);
            int x0 = Math.Max(0, (int)MathF.Floor((center.X - maxR - originXZ.X) / TexelSize));
            int x1 = Math.Min(GridRes - 1, (int)MathF.Ceiling((center.X + maxR - originXZ.X) / TexelSize));
            int z0 = Math.Max(0, (int)MathF.Floor((center.Y - maxR - originXZ.Y) / TexelSize));
            int z1 = Math.Min(GridRes - 1, (int)MathF.Ceiling((center.Y + maxR - originXZ.Y) / TexelSize));

            float invSigL = 1f / sigmaLong;
            float invSigW = 1f / sigmaLat;
            float dxOrigin = originXZ.X + 0.5f * TexelSize - center.X;

            var vUx = new Vector<float>(u.X * invSigL);
            var vVx = new Vector<float>(v.X * invSigW);
            var vWeight = new Vector<float>(e.Weight);

            for (int tz = z0; tz <= z1; ++tz)
            {
                float dz = originXZ.Y + (tz + 0.5f) * TexelSize - center.Y;
                var vDuZ = new Vector<float>(dz * u.Y * invSigL);
                var vDvZ = new Vector<float>(dz * v.Y * invSigW);
                int row = tz * GridRes;

                int tx = x0;
                for (; tx <= x1 - simdWidth + 1; tx += simdWidth)
                {
                    var vDx = new Vector<float>(dxOrigin + tx * TexelSize) + vTexelStep;
                    var vDu = vDx * vUx + vDuZ;
                    var vDv = vDx * vVx + vDvZ;
                    var vQ = vDu * vDu + vDv * vDv;

                    var mask = Vector.LessThan(vQ, vNine);
                    if (mask != Vector<int>.Zero)
                    {
                        // Padé rational Gaussian (1 + (q/8) + 0.5*(q/8)^2)^-4 with C^0 zero clamp at q = 9
                        var vX = vQ * vEighth;
                        var vDenom = Vector<float>.One + vX + vHalf * vX * vX;
                        var vDenom2 = vDenom * vDenom;
                        var vG = (Vector<float>.One / (vDenom2 * vDenom2) - vEdgeFloor) * vEdgeNorm;
                        vG = Vector.Max(Vector<float>.Zero, vG) * vWeight;
                        var vAdd = Vector.ConditionalSelect(mask, vG, Vector<float>.Zero);

                        var dstSpan = grid.AsSpan(row + tx, simdWidth);
                        var vCur = new Vector<float>(dstSpan);
                        Vector.Min(vEight, vCur + vAdd).CopyTo(dstSpan);
                    }
                }

                for (; tx <= x1; ++tx)
                {
                    float dx = dxOrigin + tx * TexelSize;
                    float du = (dx * u.X + dz * u.Y) * invSigL;
                    float dv = (dx * v.X + dz * v.Y) * invSigW;
                    float q = du * du + dv * dv;
                    if (q < 9.0f)
                    {
                        float x = q * 0.125f;
                        float denom = 1f + x + 0.5f * x * x;
                        float denom2 = denom * denom;
                        float g = MathF.Max(0f, (1f / (denom2 * denom2) - 0.017272f) * 1.017575f);
                        grid[row + tx] = MathF.Min(8.0f, grid[row + tx] + e.Weight * g);
                    }
                }
            }
        }
    }

    public void Dispose()
    {
    }
}
