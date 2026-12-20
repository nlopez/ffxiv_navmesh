using DotRecast.Detour;
using Navmesh.Movement;
using Navmesh.NavVolume;
using System;
using System.Collections.Generic;
using System.Numerics;

namespace Navmesh.Organic;

public readonly record struct SteeringOutput(
    Vector3 SteeringTarget,
    bool UseCustomWalkVector,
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
    private const float MaxYawRate = 8.5f;
    private const float MaxYawAccel = 32.0f;
    private const float ChordPeriod = 0.11f;

    private static readonly float[] CandidateLateralOffsets = [-2.4f, -1.6f, -0.9f, 0f, 0.9f, 1.6f, 2.4f];

    private readonly List<long> _raycastPathScratch = new(32);

    private Vector3? _prevPos;
    private float _speedEma = 6.0f;
    private bool _hasYaw;
    private float _smoothedYaw;
    private float _yawRate;
    private bool _hasCamDesiredAz;
    private float _lastCamDesiredAz;
    private float _chordTimer;
    private Vector2 _avoidOffsetEma;
    private float _avoidSideBias;
    private float _jumpCooldown;

    public Vector3 LastSteeringTarget { get; private set; }
    public float LastLookahead { get; private set; }
    public float CurrentAvoidOffsetLength => _avoidOffsetEma.Length();

    public void Reset()
    {
        _prevPos = null;
        _speedEma = 6.0f;
        _hasYaw = false;
        _smoothedYaw = 0f;
        _yawRate = 0f;
        _hasCamDesiredAz = false;
        _lastCamDesiredAz = 0f;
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
        IDtQueryFilter? navFilter = null,
        VoxelMap? volume = null)
    {
        dt = Math.Clamp(dt, 1f / 240f, 0.1f);
        _jumpCooldown = MathF.Max(0f, _jumpCooldown - dt);

        if (_prevPos.HasValue)
        {
            float distMoved = isFlying
                ? Vector3.Distance(playerPos, _prevPos.Value)
                : FlatDist(playerPos, _prevPos.Value);
            float instSpeed = distMoved / dt;
            if (instSpeed < 35f)
            {
                float maxClamp = isFlying ? 24.0f : 16.0f;
                _speedEma += (Math.Clamp(instSpeed, 3.0f, maxClamp) - _speedEma) * Math.Clamp(dt * 6f, 0f, 1f);
            }
        }
        _prevPos = playerPos;

        float cornerAngle = ComputeCornerAngleXZ(playerPos, waypoints);
        float turnAtten = 1f - 0.55f * Math.Min(1f, MathF.Abs(cornerAngle) / (MathF.PI * 0.5f));

        // Scale lookahead and chord-sagitta envelope up for 3D aerial mount kinematics
        float lookahead;
        float maxChordSagitta = 0.35f;
        if (isFlying)
        {
            lookahead = Math.Clamp(_speedEma * 0.62f * turnAtten, 3.5f, 13.5f);
            float airClearance = 0f;
            bool hasAirClearance = esdf != null && esdf.Has3D && esdf.Sample3DDistance(playerPos, out airClearance);
            float upClear = volume != null ? VoxelSearch.ProbeUpwardClearance(volume, playerPos, 6.0f) : 6.0f;
            if (hasAirClearance)
                maxChordSagitta = Math.Clamp(airClearance * 0.35f, 0.25f, 2.40f);
            else
                maxChordSagitta = 1.65f;

            if ((hasAirClearance && airClearance < 3.5f) || upClear < 4.0f)
            {
                maxChordSagitta = MathF.Min(maxChordSagitta, upClear < 4.0f ? 0.30f : 0.45f);
                float tightCap = upClear < 4.0f ? 3.5f : Math.Clamp(airClearance * 1.8f, 2.5f, 7.0f);
                lookahead = Math.Clamp(_speedEma * 0.45f * turnAtten, 1.5f, tightCap);
            }

            if (waypoints.Count > 0)
            {
                float distToFinalXZ = FlatDist(playerPos, waypoints[^1].Position);
                if (distToFinalXZ < 18f && playerPos.Y > waypoints[^1].Position.Y + 0.5f)
                {
                    lookahead = MathF.Min(lookahead, MathF.Max(1.8f, distToFinalXZ * 0.45f));
                    maxChordSagitta = MathF.Min(maxChordSagitta, Math.Clamp(distToFinalXZ * 0.08f, 0.35f, 1.5f));
                }
            }
        }
        else
        {
            lookahead = Math.Clamp(_speedEma * 0.26f * turnAtten, 1.0f, 3.2f);
        }

        var (rawTarget, distToForcedOrEnd) = SamplePathTarget(playerPos, waypoints, lookahead, isFlying, applyChordSafety: true, maxChordSagitta);

        if (isFlying && volume != null && waypoints.Count > 0 && Vector3.DistanceSquared(rawTarget, waypoints[0].Position) > 0.04f)
        {
            var playerLeaf = volume.FindLeafVoxel(playerPos);
            if (playerLeaf.voxel == VoxelMap.InvalidVoxel || !playerLeaf.empty
                || !VoxelSearch.FlightLineOfSight(volume, playerPos, rawTarget))
            {
                rawTarget = waypoints[0].Position;
            }
        }

        long playerPolyRef = 0;
        if (!isFlying && navQuery != null && navFilter != null)
        {
            navQuery.FindNearestPoly(playerPos.SystemToRecast(), new(0.8f, 2.0f, 0.8f), navFilter, out playerPolyRef, out _, out _);
            if (playerPolyRef != 0 && waypoints.Count > 0 && Vector3.DistanceSquared(rawTarget, waypoints[0].Position) > 0.04f
                && !HasClearGroundLineOfSight(navQuery, navFilter, playerPolyRef, playerPos, rawTarget))
            {
                rawTarget = waypoints[0].Position;
            }
        }

        Vector2 fwdXZ = new(rawTarget.X - playerPos.X, rawTarget.Z - playerPos.Z);
        float fwdLen = fwdXZ.Length();
        fwdXZ = fwdLen > 1e-4f ? fwdXZ / fwdLen : new Vector2(MathF.Sin(playerRotationRad), MathF.Cos(playerRotationRad));

        if (!isFlying && cfg.EnableDynamicEntityAvoidance && dynamicCostField != null && dynamicCostField.HasEntities && waypoints.Count > 0)
        {
            rawTarget = ApplyDynamicEntityAvoidance(
                playerPos,
                rawTarget,
                fwdXZ,
                lookahead,
                distToForcedOrEnd,
                FlatDist(playerPos, waypoints[^1].Position),
                dt,
                cfg,
                dynamicCostField,
                esdf,
                navQuery,
                navFilter,
                playerPolyRef);
        }
        else
        {
            _avoidOffsetEma = Vector2.Lerp(_avoidOffsetEma, Vector2.Zero, Math.Clamp(dt * 8f, 0f, 1f));
            _avoidSideBias *= MathF.Exp(-dt * 2f);
        }

        bool shouldJump = false;
        if (!isFlying && cfg.EnableAnticipatoryCurbJump && _jumpCooldown <= 0f && _speedEma >= 4.0f && distToForcedOrEnd > 1.5f && MathF.Abs(cornerAngle) <= 25f * DegToRad && waypoints.Count > 0)
        {
            shouldJump = ShouldTriggerAnticipatoryJump(playerPos, fwdXZ, waypoints, navQuery, navFilter, playerPolyRef);
            if (shouldJump)
                _jumpCooldown = 1.2f;
        }

        float actualHorizDist = FlatDist(playerPos, rawTarget);
        float rawHorizDist = MathF.Max(0.25f, actualHorizDist);
        float targetYaw = MathF.Atan2(rawTarget.X - playerPos.X, rawTarget.Z - playerPos.Z);
        if (!_hasYaw
            || distToForcedOrEnd < 2.2f
            || MathF.Abs(cornerAngle) > 45f * DegToRad
            || MathF.Abs(NormalizeAngle(targetYaw - _smoothedYaw)) > 50f * DegToRad)
        {
            _smoothedYaw = targetYaw;
            _yawRate = 0f;
            _hasYaw = true;
        }
        else
        {
            float maxRate = isFlying ? 4.5f : MaxYawRate;
            float maxAccel = isFlying ? 20.0f : MaxYawAccel;
            float yawErr = NormalizeAngle(targetYaw - _smoothedYaw);
            float absErr = MathF.Abs(yawErr);
            float brakeRate = MathF.Sqrt(2f * maxAccel * absErr);
            float desiredRate = MathF.Sign(yawErr) * MathF.Min(maxRate, MathF.Min(absErr * 10.0f, brakeRate));

            if (_yawRate * yawErr < 0f)
                _yawRate = 0f;

            float maxDeltaRate = maxAccel * dt;
            _yawRate += Math.Clamp(desiredRate - _yawRate, -maxDeltaRate, maxDeltaRate);
            float step = _yawRate * dt;
            if (MathF.Abs(step) >= absErr)
            {
                _smoothedYaw = targetYaw;
                _yawRate = 0f;
            }
            else
            {
                _smoothedYaw = NormalizeAngle(_smoothedYaw + step);
            }
        }

        // Reconstruct 3D steering target along _smoothedYaw so OverrideMovement.DirectionToDestination inherits smooth angular inertia
        var steeringTarget = isFlying && actualHorizDist < 0.5f
            ? rawTarget
            : new Vector3(
                playerPos.X + MathF.Sin(_smoothedYaw) * rawHorizDist,
                rawTarget.Y,
                playerPos.Z + MathF.Cos(_smoothedYaw) * rawHorizDist);

        // Engage custom chord duty-cycling only in Legacy mode within a forward straight-away cone.
        bool useCustomWalk = false;
        float walkLeft = 0f;
        float walkForward = 1f;
        float deadbandRad = cfg.ChordDeadbandDeg * DegToRad;

        if (!isFlying && legacyMode && cameraDirHRad.HasValue && distToForcedOrEnd > 2.5f && MathF.Abs(cornerAngle) < 20f * DegToRad && deadbandRad > 0.01f)
        {
            float camForwardYaw = NormalizeAngle(cameraDirHRad.Value + MathF.PI);
            float relCamYaw = NormalizeAngle(_smoothedYaw - camForwardYaw);

            if (MathF.Abs(relCamYaw) < deadbandRad)
            {
                useCustomWalk = true;
                float crossTrack = waypoints.Count > 0 ? PointToSegmentDistXZ(waypoints[0].Position, playerPos, steeringTarget) : 0f;
                float smallDeadband = 2.0f * DegToRad;
                if (MathF.Abs(relCamYaw) < smallDeadband && crossTrack < 0.25f)
                {
                    walkLeft = 0f;
                    walkForward = 1f;
                    _chordTimer = 0f;
                }
                else
                {
                    _chordTimer = (_chordTimer + dt) % ChordPeriod;
                    float duty = Math.Clamp(MathF.Abs(relCamYaw) / (MathF.PI * 0.25f), 0f, 1f);
                    if (_chordTimer < duty * ChordPeriod)
                    {
                        const float invSqrt2 = 0.70710677f;
                        walkLeft = MathF.Sign(relCamYaw) * invSqrt2;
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
                _chordTimer = 0f;
            }
        }
        else
        {
            _chordTimer = 0f;
        }

        // Smooth multi-point camera lookahead along the continuous path
        float leadSec = Math.Clamp(cfg.SaccadicCameraLeadMs * 0.001f, 0f, 0.8f);
        float camLeadDist = isFlying
            ? Math.Clamp(lookahead + _speedEma * MathF.Max(0.35f, leadSec + 0.15f), 8.0f, 24.0f)
            : Math.Clamp(lookahead + _speedEma * MathF.Max(0.35f, leadSec + 0.20f), 4.5f, 14.0f);
        var camLookTarget = SampleCameraLookTarget(playerPos, waypoints, camLeadDist);

        float camHorizDist = FlatDist(playerPos, camLookTarget);
        bool nearFinal = waypoints.Count == 1 && FlatDist(playerPos, waypoints[0].Position) < 1.5f;
        float camDesiredAz;
        if (camHorizDist >= 1.25f && !nearFinal)
        {
            camDesiredAz = NormalizeAngle(MathF.Atan2(camLookTarget.X - playerPos.X, camLookTarget.Z - playerPos.Z) + MathF.PI);
            _lastCamDesiredAz = camDesiredAz;
            _hasCamDesiredAz = true;
        }
        else if (_hasCamDesiredAz)
        {
            camDesiredAz = _lastCamDesiredAz;
        }
        else
        {
            camDesiredAz = cameraDirHRad ?? NormalizeAngle(playerRotationRad + MathF.PI);
        }

        float camSpeedH = (isFlying ? 160f : 145f) * DegToRad;
        float camSpeedV = (isFlying ? 90f : 75f) * DegToRad;

        float camDesiredAlt = defaultCameraAltRad;
        if (isFlying)
        {
            var d = camLookTarget - playerPos;
            float horiz = MathF.Sqrt(d.X * d.X + d.Z * d.Z);
            float pitchWeight = Math.Clamp((horiz - 1.5f) / 3.5f, 0f, 1f);
            if (pitchWeight > 0f)
            {
                float pitch = MathF.Atan2(d.Y, horiz);
                float flightAlt = Math.Clamp(pitch - 10f * DegToRad, -40f * DegToRad, 35f * DegToRad);
                camDesiredAlt = defaultCameraAltRad + (flightAlt - defaultCameraAltRad) * pitchWeight;
            }
        }

        LastSteeringTarget = steeringTarget;
        LastLookahead = lookahead;

        return new SteeringOutput(
            steeringTarget,
            useCustomWalk,
            walkLeft,
            walkForward,
            camDesiredAz,
            camDesiredAlt,
            camSpeedH,
            camSpeedV,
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
        IDtQueryFilter? navFilter,
        long playerPolyRef)
    {
        float targetDist = FlatDist(playerPos, steeringTarget);
        float avoidFade = Math.Clamp((MathF.Min(distToForcedOrEnd, distToFinal) - 1.0f) / 2.5f, 0f, 1f);
        if (targetDist < 0.75f)
            avoidFade = 0f;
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
                    navQuery.FindNearestPoly(candTarget.SystemToRecast(), new(0.45f, 1.5f, 0.45f), navFilter, out var polyRef, out var candPt, out var isOverPoly);
                    if (polyRef == 0 || !isOverPoly || MathF.Abs(candPt.Y - playerPos.Y) > 0.75f
                        || (playerPolyRef != 0 && !HasClearGroundLineOfSight(navQuery, navFilter, playerPolyRef, playerPos, candTarget)))
                        score += 40f;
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
                    float backDot = Vector2.Dot(gradPush, fwdXZ);
                    if (backDot < 0f)
                        gradPush -= fwdXZ * backDot;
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

        float emaRate = desiredAvoid == Vector2.Zero ? 16f : 7f;
        _avoidOffsetEma = Vector2.Lerp(_avoidOffsetEma, desiredAvoid, Math.Clamp(dt * emaRate, 0f, 1f));

        Vector2 appliedOffset = _avoidOffsetEma;
        float fwdComp = Vector2.Dot(appliedOffset, fwdXZ);
        if (fwdComp < 0f)
            appliedOffset -= fwdXZ * fwdComp;

        float maxAllowed = MathF.Min(MathF.Max(0.25f, cfg.DynamicEntityMaxDeflection), targetDist * 0.70f) * avoidFade;
        float appliedLenSq = appliedOffset.LengthSquared();
        if (appliedLenSq > maxAllowed * maxAllowed)
        {
            float appliedLen = MathF.Sqrt(appliedLenSq);
            appliedOffset = appliedLen > 1e-5f ? appliedOffset * (maxAllowed / appliedLen) : Vector2.Zero;
        }

        if (appliedOffset.LengthSquared() <= 1e-4f)
            return steeringTarget;

        var deflected = new Vector3(
            steeringTarget.X + appliedOffset.X,
            steeringTarget.Y,
            steeringTarget.Z + appliedOffset.Y);

        if (navQuery != null && navFilter != null)
        {
            if (navQuery.FindNearestPoly(deflected.SystemToRecast(), new(1.0f, 2.0f, 1.0f), navFilter, out var nearestRef, out var nearestPt, out var isOver).Succeeded() && nearestRef != 0)
            {
                if (!isOver)
                    deflected = nearestPt.RecastToSystem();
            }
            if (FlatDist(playerPos, deflected) < MathF.Min(0.45f, targetDist * 0.85f)
                || MathF.Abs(deflected.Y - playerPos.Y) > 0.75f
                || (playerPolyRef != 0 && !HasClearGroundLineOfSight(navQuery, navFilter, playerPolyRef, playerPos, deflected)))
            {
                _avoidOffsetEma *= 0.5f;
                return steeringTarget;
            }
        }

        return deflected;
    }

    private bool ShouldTriggerAnticipatoryJump(
        Vector3 playerPos,
        Vector2 fwdXZ,
        IReadOnlyList<Waypoint> waypoints,
        DtNavMeshQuery? navQuery,
        IDtQueryFilter? navFilter,
        long playerPolyRef)
    {
        if (navQuery == null || navFilter == null || playerPolyRef == 0)
            return false;

        if (!navQuery.GetPolyHeight(playerPolyRef, playerPos.SystemToRecast(), out float curFloorY).Succeeded())
            return false;

        const float stepDist = 0.40f;
        const int sampleCount = 6;
        Span<float> sampleY = stackalloc float[sampleCount];
        Span<long> samplePoly = stackalloc long[sampleCount];
        Span<bool> sampleValid = stackalloc bool[sampleCount];

        sampleY[0] = curFloorY;
        samplePoly[0] = playerPolyRef;
        sampleValid[0] = true;

        var halfExt = new DotRecast.Core.Numerics.RcVec3f(0.35f, 1.5f, 0.35f);
        for (int s = 1; s < sampleCount; ++s)
        {
            var probePos = new Vector3(playerPos.X + fwdXZ.X * (s * stepDist), curFloorY, playerPos.Z + fwdXZ.Y * (s * stepDist));
            var probeRc = probePos.SystemToRecast();
            if (navQuery.FindNearestPoly(probeRc, halfExt, navFilter, out long pRef, out var pPt, out bool isOver).Succeeded()
                && pRef != 0
                && isOver)
            {
                if (!navQuery.GetPolyHeight(pRef, probeRc, out float h).Succeeded())
                    h = pPt.Y;
                sampleY[s] = h;
                samplePoly[s] = pRef;
                sampleValid[s] = true;
            }
        }

        float lead = Math.Clamp(_speedEma * 0.25f, 0.8f, 1.8f);
        int maxStepIdx = Math.Clamp((int)MathF.Ceiling(lead / stepDist), 2, sampleCount - 2);
        var navMesh = navQuery.GetAttachedNavMesh();
        bool hasStepCandidate = false;

        for (int s = 1; s <= maxStepIdx; ++s)
        {
            if (!sampleValid[s - 1] || !sampleValid[s] || !sampleValid[s + 1])
                continue;

            float stepRise = sampleY[s] - sampleY[s - 1];
            float totalRise = sampleY[s] - curFloorY;
            if (stepRise is < 0.42f or > 1.05f || totalRise is < 0.42f or > 1.05f)
                continue;

            if (samplePoly[s] == playerPolyRef
                || !navMesh.GetPolyFlags(samplePoly[s], out var aheadFlags).Succeeded()
                || !Navmesh.TryGetCurbHeight(aheadFlags, out float curbH)
                || curbH < 0.45f)
            {
                continue;
            }

            if (s >= 2 && MathF.Abs(sampleY[s - 1] - curFloorY) / ((s - 1) * stepDist) > 0.25f)
                continue;

            float landingDelta = sampleY[s + 1] - sampleY[s];
            if (landingDelta is < -0.25f or > 0.20f)
                continue;

            hasStepCandidate = true;
            break;
        }

        return hasStepCandidate && IsJumpArcSafe(playerPos, fwdXZ, waypoints, _speedEma);
    }

    private static bool IsJumpArcSafe(Vector3 playerPos, Vector2 fwdXZ, IReadOnlyList<Waypoint> waypoints, float speedEma)
    {
        float jumpDist = Math.Clamp(speedEma * 0.88f, 4.0f, 7.5f);
        var rightXZ = new Vector2(-fwdXZ.Y, fwdXZ.X);

        var prev = playerPos;
        float accum = 0f;
        for (int i = 0; i < waypoints.Count; ++i)
        {
            var wp = waypoints[i];
            float segLen = FlatDist(prev, wp.Position);
            float segDy = wp.Position.Y - prev.Y;

            if (accum + segLen >= jumpDist)
            {
                if (wp.Type != Navmesh.AreaId.Default && accum + segLen <= jumpDist + 1.0f)
                    return false;

                float t = segLen > 1e-4f ? Math.Clamp((jumpDist - accum) / segLen, 0f, 1f) : 1f;
                var landPt = Vector3.Lerp(prev, wp.Position, t);
                if (landPt.Y - prev.Y <= -0.55f || (segDy <= -0.55f && accum + segLen <= jumpDist + 1.5f))
                    return false;

                var landDelta = new Vector2(landPt.X - playerPos.X, landPt.Z - playerPos.Z);
                float along = Vector2.Dot(landDelta, fwdXZ);
                float lateral = MathF.Abs(Vector2.Dot(landDelta, rightXZ));
                if (along <= 0f || lateral > 0.75f)
                    return false;

                return true;
            }

            if (wp.Type != Navmesh.AreaId.Default || segDy <= -0.55f)
                return false;

            var wpDelta = new Vector2(wp.Position.X - playerPos.X, wp.Position.Z - playerPos.Z);
            float wpAlong = Vector2.Dot(wpDelta, fwdXZ);
            float wpLateral = MathF.Abs(Vector2.Dot(wpDelta, rightXZ));
            if (wpAlong < -0.25f || wpLateral > 0.75f)
                return false;

            accum += segLen;
            prev = wp.Position;
        }

        return false;
    }

    private bool HasClearGroundLineOfSight(DtNavMeshQuery navQuery, IDtQueryFilter navFilter, long startRef, Vector3 from, Vector3 to)
    {
        if (startRef == 0)
            return true;

        _raycastPathScratch.Clear();
        var hit = new DtRaycastHit { path = _raycastPathScratch };
        var toRc = to.SystemToRecast();
        var status = navQuery.Raycast(startRef, from.SystemToRecast(), toRc, navFilter, 0, ref hit, 0);
        if (!status.Succeeded() || hit.t < 0.999f)
            return false;

        if (_raycastPathScratch.Count > 0 && navQuery.GetPolyHeight(_raycastPathScratch[^1], toRc, out float endY).Succeeded())
        {
            if (MathF.Abs(endY - to.Y) > 0.75f)
                return false;
        }

        return true;
    }

    private static (Vector3 Target, float DistToForcedOrEnd) SamplePathTarget(
        Vector3 playerPos,
        IReadOnlyList<Waypoint> waypoints,
        float targetArcDist,
        bool isFlying,
        bool applyChordSafety,
        float maxChordSagitta)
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
        int maxSkippedIdx = 0;

        var prevSegXZ = new Vector2(wp0.Position.X - playerPos.X, wp0.Position.Z - playerPos.Z);
        float prevSegLenXZ = prevSegXZ.Length();
        if (prevSegLenXZ > 1e-4f)
            prevSegXZ /= prevSegLenXZ;
        float cosBendLimit = MathF.Cos(35f * DegToRad);

        for (int i = 1; i < waypoints.Count; ++i)
        {
            var cur = waypoints[i];
            float segLen = Vector3.Distance(prev, cur.Position);

            if (segLen > 35f || (!isFlying && (MathF.Abs(cur.Position.Y - prev.Y) > 0.45f || MathF.Abs(cur.Position.Y - playerPos.Y) > 0.75f)))
            {
                chosen = prev;
                hitForced = true;
                break;
            }

            if (prevSegLenXZ > 1e-4f)
            {
                var curSegXZ = new Vector2(cur.Position.X - prev.X, cur.Position.Z - prev.Z);
                float curLenXZ = curSegXZ.Length();
                if (curLenXZ > 1e-4f && Vector2.Dot(prevSegXZ, curSegXZ / curLenXZ) < cosBendLimit)
                {
                    chosen = prev;
                    hitForced = true;
                    break;
                }
                if (curLenXZ > 1e-4f)
                {
                    prevSegXZ = curSegXZ / curLenXZ;
                    prevSegLenXZ = curLenXZ;
                }
            }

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
            maxSkippedIdx = i;

            if (cur.Type != Navmesh.AreaId.Default || i == waypoints.Count - 1)
            {
                hitForced = true;
                break;
            }
        }

        if (!hitForced)
            chosen = waypoints[^1].Position;

        if (applyChordSafety)
        {
            float maxSagitta = 0f;
            Vector3 worstWp = wp0.Position;
            for (int k = 0; k <= maxSkippedIdx; ++k)
            {
                float sag = isFlying
                    ? PointToSegmentDist3D(waypoints[k].Position, playerPos, chosen)
                    : PointToSegmentDistXZ(waypoints[k].Position, playerPos, chosen);
                if (sag > maxSagitta)
                {
                    maxSagitta = sag;
                    worstWp = waypoints[k].Position;
                }
            }
            if (maxSagitta > maxChordSagitta)
            {
                float scale = Math.Clamp(maxChordSagitta / maxSagitta, 0f, 1f);
                chosen = Vector3.Lerp(worstWp, chosen, scale);
            }
        }

        return (chosen, distToForced);
    }

    /// <summary>
    /// Samples a continuous multi-point weighted look target ahead along the path for smooth camera tracking.
    /// </summary>
    public static Vector3 SampleCameraLookTarget(Vector3 playerPos, IReadOnlyList<Waypoint> waypoints, float camLeadDist)
    {
        if (waypoints.Count == 0)
            return playerPos;

        float lead = MathF.Max(0.25f, camLeadDist);
        ReadOnlySpan<float> sampleFracs = [0.25f, 0.50f, 0.75f, 1.00f];
        ReadOnlySpan<float> sampleWeights = [0.30f, 0.30f, 0.25f, 0.15f];

        int sampleIdx = 0;
        float accum = 0f;
        var prev = playerPos;
        var lastValid = waypoints[0].Position;
        Vector3 weightedSum = Vector3.Zero;
        float weightAccum = 0f;
        Vector3 nearSample = lastValid;
        bool hasNearSample = false;

        for (int i = 0; i < waypoints.Count && sampleIdx < sampleFracs.Length; ++i)
        {
            var wp = waypoints[i];
            float segLen = Vector3.Distance(prev, wp.Position);
            if (i > 0 && (segLen > 50f || wp.Type != Navmesh.AreaId.Default))
                break;

            if (segLen > 1e-4f)
            {
                while (sampleIdx < sampleFracs.Length)
                {
                    float targetDist = lead * sampleFracs[sampleIdx];
                    if (accum + segLen < targetDist)
                        break;

                    float t = Math.Clamp((targetDist - accum) / segLen, 0f, 1f);
                    var pt = Vector3.Lerp(prev, wp.Position, t);
                    if (sampleIdx == 0)
                    {
                        nearSample = pt;
                        hasNearSample = true;
                    }
                    float w = sampleWeights[sampleIdx];
                    weightedSum += pt * w;
                    weightAccum += w;
                    sampleIdx++;
                }
                accum += segLen;
            }

            prev = wp.Position;
            lastValid = wp.Position;

            if (wp.Type != Navmesh.AreaId.Default)
                break;
        }

        while (sampleIdx < sampleFracs.Length)
        {
            if (sampleIdx == 0)
            {
                nearSample = lastValid;
                hasNearSample = true;
            }
            float w = sampleWeights[sampleIdx];
            weightedSum += lastValid * w;
            weightAccum += w;
            sampleIdx++;
        }

        var avgTarget = weightAccum > 0f ? weightedSum / weightAccum : lastValid;
        if (FlatDist(playerPos, avgTarget) < 0.75f && hasNearSample && FlatDist(playerPos, nearSample) >= 0.75f)
            return nearSample;

        return avgTarget;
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

    private static float PointToSegmentDist3D(Vector3 p, Vector3 a, Vector3 b)
    {
        var ab = b - a;
        float lenSq = ab.LengthSquared();
        if (lenSq < 1e-6f)
            return Vector3.Distance(p, a);
        float t = Math.Clamp(Vector3.Dot(p - a, ab) / lenSq, 0f, 1f);
        return Vector3.Distance(a + t * ab, p);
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
