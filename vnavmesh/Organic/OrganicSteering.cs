using DotRecast.Detour;
using Navmesh.Movement;
using System;
using System.Collections.Generic;
using System.Numerics;

namespace Navmesh.Organic;

public readonly record struct SteeringOutput(
    Vector3 SteeringTarget,
    float WalkLeft,
    float WalkForward,
    float CameraDesiredAzimuthRad,
    float CameraDesiredAltitudeRad,
    float CameraSpeedHRad,
    float CameraSpeedVRad,
    float LookaheadDistance,
    bool ShouldJump = false);

public sealed class OrganicSteering
{
    private const float DegToRad = MathF.PI / 180f;
    private const float RadToDeg = 180f / MathF.PI;
    private const float MaxYawRate = 5.5f;
    private const float MaxYawAccel = 18.0f;
    private const float ChordPeriod = 0.11f;

    private static readonly float[] CandidateLateralOffsets = [-2.4f, -1.6f, -0.9f, 0f, 0.9f, 1.6f, 2.4f];

    private Vector3? _prevPos;
    private float _speedEma = 6.0f;
    private bool _hasYaw;
    private float _smoothedYaw;
    private float _yawRate;
    private bool _inSaccade;
    private float _chordTimer;
    private Vector2 _avoidOffsetEma;
    private float _avoidSideBias;
    private float _jumpCooldown;

    public void Reset()
    {
        _prevPos = null;
        _speedEma = 6.0f;
        _hasYaw = false;
        _smoothedYaw = 0f;
        _yawRate = 0f;
        _inSaccade = false;
        _chordTimer = 0f;
        _avoidOffsetEma = Vector2.Zero;
        _avoidSideBias = 0f;
        _jumpCooldown = 0f;
    }

    public SteeringOutput Update(
        Vector3 playerPos,
        float playerRotationRad,
        float? cameraDirHRad,
        bool legacyMode,
        bool isFlying,
        IReadOnlyList<Waypoint> waypoints,
        float dt,
        float defaultCameraAltRad,
        in OrganicConfigSnapshot cfg,
        Gpu.DynamicEntityCostField? dynamicCostField = null,
        Gpu.EsdfField? esdf = null,
        DtNavMeshQuery? navQuery = null,
        IDtQueryFilter? navFilter = null)
    {
        dt = Math.Clamp(dt, 1f / 240f, 0.1f);
        _jumpCooldown = MathF.Max(0f, _jumpCooldown - dt);

        if (_prevPos.HasValue)
        {
            float distMoved = FlatDist(playerPos, _prevPos.Value);
            float instSpeed = distMoved / dt;
            if (instSpeed < 30f)
                _speedEma = _speedEma + (Math.Clamp(instSpeed, 3.0f, 22.0f) - _speedEma) * Math.Clamp(dt * 6f, 0f, 1f);
        }
        _prevPos = playerPos;

        float cornerAngle = ComputeCornerAngleXZ(playerPos, waypoints);
        float turnAtten = 1f - 0.55f * Math.Min(1f, MathF.Abs(cornerAngle) / (MathF.PI * 0.5f));
        float lookahead = Math.Clamp(_speedEma * 0.42f * turnAtten, 1.4f, 6.5f);

        var (steeringTarget, distToForcedOrEnd) = SamplePathTarget(playerPos, waypoints, lookahead, applyChordSafety: true);

        Vector2 fwdXZ = new(steeringTarget.X - playerPos.X, steeringTarget.Z - playerPos.Z);
        float fwdLen = fwdXZ.Length();
        fwdXZ = fwdLen > 1e-4f ? fwdXZ / fwdLen : new Vector2(MathF.Sin(playerRotationRad), MathF.Cos(playerRotationRad));

        if (!isFlying && cfg.EnableDynamicEntityAvoidance && dynamicCostField != null && dynamicCostField.HasEntities && waypoints.Count > 0)
        {
            steeringTarget = ApplyDynamicEntityAvoidance(
                playerPos,
                steeringTarget,
                fwdXZ,
                lookahead,
                distToForcedOrEnd,
                FlatDist(playerPos, waypoints[^1].Position),
                dt,
                cfg,
                dynamicCostField,
                esdf,
                navQuery,
                navFilter);
        }
        else
        {
            _avoidOffsetEma = Vector2.Lerp(_avoidOffsetEma, Vector2.Zero, Math.Clamp(dt * 8f, 0f, 1f));
            _avoidSideBias *= MathF.Exp(-dt * 2f);
        }

        bool shouldJump = false;
        if (!isFlying && cfg.EnableAnticipatoryCurbJump && _jumpCooldown <= 0f && _speedEma >= 4.0f && distToForcedOrEnd > 0.8f && waypoints.Count > 0)
        {
            shouldJump = ShouldTriggerAnticipatoryJump(playerPos, fwdXZ, waypoints, navQuery, navFilter);
            if (shouldJump)
                _jumpCooldown = 1.2f;
        }

        float targetYaw = MathF.Atan2(steeringTarget.X - playerPos.X, steeringTarget.Z - playerPos.Z);
        if (!_hasYaw || distToForcedOrEnd < 1.2f)
        {
            _smoothedYaw = targetYaw;
            _yawRate = 0f;
            _hasYaw = true;
        }
        else
        {
            float yawErr = NormalizeAngle(targetYaw - _smoothedYaw);
            float desiredRate = Math.Clamp(yawErr * 9.0f, -MaxYawRate, MaxYawRate);
            float maxDeltaRate = MaxYawAccel * dt;
            _yawRate = _yawRate + Math.Clamp(desiredRate - _yawRate, -maxDeltaRate, maxDeltaRate);
            float step = _yawRate * dt;
            if (MathF.Abs(step) > MathF.Abs(yawErr))
                _smoothedYaw = targetYaw;
            else
                _smoothedYaw = NormalizeAngle(_smoothedYaw + step);
        }

        float refYaw = legacyMode && cameraDirHRad.HasValue ? NormalizeAngle(cameraDirHRad.Value + MathF.PI) : playerRotationRad;
        float relYaw = NormalizeAngle(_smoothedYaw - refYaw);

        float walkLeft;
        float walkForward;
        float deadbandRad = cfg.ChordDeadbandDeg * DegToRad;

        if (!isFlying && distToForcedOrEnd > 1.5f && deadbandRad > 0.01f && MathF.Abs(relYaw) < deadbandRad)
        {
            float smallDeadband = 3.5f * DegToRad;
            if (MathF.Abs(relYaw) < smallDeadband)
            {
                walkLeft = 0f;
                walkForward = 1f;
                _chordTimer = 0f;
            }
            else
            {
                _chordTimer = (_chordTimer + dt) % ChordPeriod;
                float duty = Math.Clamp(MathF.Abs(relYaw) / deadbandRad, 0.15f, 1.0f);
                if (_chordTimer < duty * ChordPeriod)
                {
                    const float invSqrt2 = 0.70710677f;
                    walkLeft = MathF.Sign(relYaw) * invSqrt2;
                    walkForward = invSqrt2;
                }
                else
                {
                    walkLeft = 0f;
                    walkForward = 1f;
                }
            }
        }
        else
        {
            walkLeft = MathF.Sin(relYaw);
            walkForward = MathF.Cos(relYaw);
            _chordTimer = 0f;
        }

        // Saccadic camera lead
        float camLeadDist = lookahead + _speedEma * (cfg.SaccadicCameraLeadMs * 0.001f);
        var (camLookTarget, _) = SamplePathTarget(playerPos, waypoints, camLeadDist, applyChordSafety: false);
        float camDesiredAz = NormalizeAngle(MathF.Atan2(camLookTarget.X - playerPos.X, camLookTarget.Z - playerPos.Z) + MathF.PI);

        float camSpeedH;
        if (cameraDirHRad.HasValue && cfg.SaccadicCameraLeadMs > 0f)
        {
            float err = MathF.Abs(NormalizeAngle(camDesiredAz - cameraDirHRad.Value));
            if (!_inSaccade && err > 8f * DegToRad)
                _inSaccade = true;
            else if (_inSaccade && err < 2.5f * DegToRad)
                _inSaccade = false;

            camSpeedH = _inSaccade
                ? Math.Clamp(120f + err * RadToDeg * 3.5f, 120f, 300f) * DegToRad
                : 0f;
        }
        else
        {
            camSpeedH = 360f * DegToRad;
        }

        float camDesiredAlt = defaultCameraAltRad;
        if (isFlying)
        {
            var d = camLookTarget - playerPos;
            float horiz = MathF.Sqrt(d.X * d.X + d.Z * d.Z);
            if (horiz > 0.5f)
            {
                float pitch = MathF.Atan2(d.Y, horiz);
                camDesiredAlt = Math.Clamp(pitch - 10f * DegToRad, -40f * DegToRad, 35f * DegToRad);
            }
        }

        return new SteeringOutput(
            steeringTarget,
            walkLeft,
            walkForward,
            camDesiredAz,
            camDesiredAlt,
            camSpeedH,
            180f * DegToRad,
            lookahead,
            shouldJump);
    }

    private Vector3 ApplyDynamicEntityAvoidance(
        Vector3 playerPos,
        Vector3 steeringTarget,
        Vector2 fwdXZ,
        float lookahead,
        float distToForcedOrEnd,
        float distToFinal,
        float dt,
        in OrganicConfigSnapshot cfg,
        Gpu.DynamicEntityCostField costField,
        Gpu.EsdfField? esdf,
        DtNavMeshQuery? navQuery,
        IDtQueryFilter? navFilter)
    {
        float avoidFade = Math.Clamp((MathF.Min(distToForcedOrEnd, distToFinal) - 1.5f) / 3.0f, 0f, 1f);
        var rightXZ = new Vector2(-fwdXZ.Y, fwdXZ.X);

        float maxProbeCost = 0f;
        Span<float> probeFracs = [0.35f, 0.70f, 1.0f];
        for (int i = 0; i < probeFracs.Length; ++i)
        {
            float d = lookahead * probeFracs[i];
            var p = new Vector3(playerPos.X + fwdXZ.X * d, playerPos.Y, playerPos.Z + fwdXZ.Y * d);
            if (costField.Sample(p, out float c, out _) && c > maxProbeCost)
                maxProbeCost = c;
        }

        bool hasPlayerCost = costField.Sample(playerPos, out float playerCost, out var playerGradXZ);
        if (hasPlayerCost && playerCost > maxProbeCost)
            maxProbeCost = playerCost;

        Vector2 desiredAvoid = Vector2.Zero;
        if (maxProbeCost > 0.08f && avoidFade > 0f)
        {
            float maxDeflect = MathF.Max(0.25f, cfg.DynamicEntityMaxDeflection);
            float scale = maxDeflect / 2.4f;
            float bestOff = 0f;
            float bestScore = float.MaxValue;

            for (int cIdx = 0; cIdx < CandidateLateralOffsets.Length; ++cIdx)
            {
                float off = CandidateLateralOffsets[cIdx] * scale;
                float integratedCost = 0f;
                for (int pIdx = 0; pIdx < probeFracs.Length; ++pIdx)
                {
                    float d = lookahead * probeFracs[pIdx];
                    float shift = off * probeFracs[pIdx];
                    var probe = new Vector3(
                        playerPos.X + fwdXZ.X * d + rightXZ.X * shift,
                        playerPos.Y,
                        playerPos.Z + fwdXZ.Y * d + rightXZ.Y * shift);
                    if (costField.Sample(probe, out float c, out _))
                        integratedCost += c;
                }

                float score = integratedCost * cfg.DynamicEntityAvoidanceWeight
                    + 0.12f * MathF.Abs(off)
                    - 0.15f * MathF.Sign(off) * _avoidSideBias;

                var candTarget = new Vector3(
                    steeringTarget.X + rightXZ.X * off,
                    steeringTarget.Y,
                    steeringTarget.Z + rightXZ.Y * off);

                if (esdf != null && esdf.Has2D && esdf.Sample2D(candTarget, out float wallD, out _) && wallD < 0.55f)
                    score += (0.55f - wallD) * 20f;

                if (navQuery != null && navFilter != null)
                {
                    navQuery.FindNearestPoly(candTarget.SystemToRecast(), new(0.45f, 1.5f, 0.45f), navFilter, out var polyRef, out _, out var isOverPoly);
                    if (polyRef == 0 || !isOverPoly)
                        score += 25f;
                }

                if (score < bestScore)
                {
                    bestScore = score;
                    bestOff = off;
                }
            }

            _avoidSideBias = Math.Clamp(_avoidSideBias * 0.85f + MathF.Sign(bestOff) * 0.35f, -1f, 1f);
            desiredAvoid = rightXZ * bestOff;

            if (hasPlayerCost && playerCost > 0.25f && playerGradXZ != Vector2.Zero)
            {
                float gradLen = playerGradXZ.Length();
                if (gradLen > 1e-4f)
                {
                    var gradPush = -(playerGradXZ / gradLen) * MathF.Min(0.8f, playerCost * 0.45f);
                    desiredAvoid += gradPush;
                }
            }

            float len = desiredAvoid.Length();
            if (len > maxDeflect)
                desiredAvoid *= maxDeflect / len;
            desiredAvoid *= avoidFade;
        }
        else
        {
            _avoidSideBias *= MathF.Exp(-dt * 2f);
        }

        _avoidOffsetEma = Vector2.Lerp(_avoidOffsetEma, desiredAvoid, Math.Clamp(dt * 7f, 0f, 1f));
        var deflected = new Vector3(
            steeringTarget.X + _avoidOffsetEma.X,
            steeringTarget.Y,
            steeringTarget.Z + _avoidOffsetEma.Y);

        if (navQuery != null && navFilter != null && _avoidOffsetEma.LengthSquared() > 1e-4f)
        {
            if (navQuery.FindNearestPoly(deflected.SystemToRecast(), new(1.0f, 2.0f, 1.0f), navFilter, out var nearestRef, out var nearestPt, out var isOver).Succeeded() && nearestRef != 0)
            {
                if (!isOver)
                    deflected = nearestPt.RecastToSystem();
            }
        }

        return deflected;
    }

    private bool ShouldTriggerAnticipatoryJump(
        Vector3 playerPos,
        Vector2 fwdXZ,
        IReadOnlyList<Waypoint> waypoints,
        DtNavMeshQuery? navQuery,
        IDtQueryFilter? navFilter)
    {
        float lead = Math.Clamp(_speedEma * 0.25f, 0.8f, 1.8f);
        float maxCheckDist = lead + 0.6f;

        var prev = playerPos;
        float accum = 0f;
        for (int i = 0; i < waypoints.Count && accum <= maxCheckDist; ++i)
        {
            var cur = waypoints[i].Position;
            float flatRun = FlatDist(prev, cur);
            float dy = cur.Y - prev.Y;

            if (dy is >= 0.35f and <= 1.15f && flatRun <= 1.8f)
            {
                float distToStep = FlatDist(playerPos, i == 0 ? cur : prev);
                if (distToStep is >= 0.35f and <= 1.9f)
                    return true;
            }

            accum += flatRun;
            prev = cur;
        }

        if (navQuery != null && navFilter != null)
        {
            var probePos = new Vector3(playerPos.X + fwdXZ.X * lead, playerPos.Y, playerPos.Z + fwdXZ.Y * lead);
            if (navQuery.FindNearestPoly(probePos.SystemToRecast(), new(0.6f, 2.0f, 0.6f), navFilter, out var aheadRef, out var aheadPt, out _).Succeeded() && aheadRef != 0)
            {
                if (navQuery.GetAttachedNavMesh().GetPolyFlags(aheadRef, out var aheadFlags).Succeeded()
                    && Navmesh.TryGetCurbHeight(aheadFlags, out float curbH)
                    && curbH >= 0.35f
                    && aheadPt.Y - playerPos.Y >= 0.25f)
                {
                    return true;
                }
            }
        }

        return false;
    }

    private static (Vector3 Target, float DistToForcedOrEnd) SamplePathTarget(
        Vector3 playerPos,
        IReadOnlyList<Waypoint> waypoints,
        float targetArcDist,
        bool applyChordSafety)
    {
        if (waypoints.Count == 0)
            return (playerPos, 0f);

        var wp0 = waypoints[0];
        float d0 = Vector3.Distance(playerPos, wp0.Position);
        if (waypoints.Count == 1 || wp0.Type != Navmesh.AreaId.Default || d0 >= targetArcDist)
            return (wp0.Position, d0);

        float accum = d0;
        var prev = wp0.Position;
        var chosen = wp0.Position;
        float distToForced = d0;
        bool hitForced = false;

        for (int i = 1; i < waypoints.Count; ++i)
        {
            var cur = waypoints[i];
            float segLen = Vector3.Distance(prev, cur.Position);
            distToForced += segLen;

            if (accum + segLen >= targetArcDist)
            {
                float t = segLen > 1e-4f ? Math.Clamp((targetArcDist - accum) / segLen, 0f, 1f) : 1f;
                chosen = Vector3.Lerp(prev, cur.Position, t);
                hitForced = true;
                break;
            }

            accum += segLen;
            prev = cur.Position;
            chosen = cur.Position;

            if (cur.Type != Navmesh.AreaId.Default || i == waypoints.Count - 1)
            {
                hitForced = true;
                break;
            }
        }

        if (!hitForced)
            chosen = waypoints[^1].Position;

        // Prevent chord-cutting tight corners when lookahead advances past waypoints[0]
        if (applyChordSafety)
        {
            float sagitta = PointToSegmentDistXZ(wp0.Position, playerPos, chosen);
            if (sagitta > 0.65f)
            {
                float scale = Math.Clamp(0.65f / sagitta, 0f, 1f);
                chosen = Vector3.Lerp(wp0.Position, chosen, scale);
            }
        }

        return (chosen, distToForced);
    }

    private static float ComputeCornerAngleXZ(Vector3 playerPos, IReadOnlyList<Waypoint> waypoints)
    {
        if (waypoints.Count < 2)
            return 0f;

        var a = new Vector2(waypoints[0].Position.X - playerPos.X, waypoints[0].Position.Z - playerPos.Z);
        var b = new Vector2(waypoints[1].Position.X - waypoints[0].Position.X, waypoints[1].Position.Z - waypoints[0].Position.Z);
        float la = a.Length();
        float lb = b.Length();
        if (la < 0.05f || lb < 0.05f)
            return 0f;

        float dot = Math.Clamp(Vector2.Dot(a, b) / (la * lb), -1f, 1f);
        return MathF.Acos(dot);
    }

    private static float PointToSegmentDistXZ(Vector3 p, Vector3 a, Vector3 b)
    {
        float abx = b.X - a.X;
        float abz = b.Z - a.Z;
        float lenSq = abx * abx + abz * abz;
        if (lenSq < 1e-6f)
            return FlatDist(p, a);
        float t = Math.Clamp(((p.X - a.X) * abx + (p.Z - a.Z) * abz) / lenSq, 0f, 1f);
        float dx = a.X + t * abx - p.X;
        float dz = a.Z + t * abz - p.Z;
        return MathF.Sqrt(dx * dx + dz * dz);
    }

    private static float FlatDist(Vector3 a, Vector3 b)
    {
        float dx = a.X - b.X;
        float dz = a.Z - b.Z;
        return MathF.Sqrt(dx * dx + dz * dz);
    }

    private static float NormalizeAngle(float rad)
    {
        while (rad < -MathF.PI)
            rad += 2f * MathF.PI;
        while (rad > MathF.PI)
            rad -= 2f * MathF.PI;
        return rad;
    }
}
