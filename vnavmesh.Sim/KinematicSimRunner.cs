using DotRecast.Core.Numerics;
using DotRecast.Detour;
using Navmesh;
using Navmesh.Movement;
using Navmesh.NavVolume;
using Navmesh.Organic;
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Threading;

namespace vnavmesh.Sim;

public sealed class KinematicSimResult
{
    public bool Passed => Flags.Count == 0;
    public List<string> Flags { get; set; } = [];
    public string Outcome { get; set; } = "OK";
    public bool HoverOnStop { get; set; }
    public bool SnagStall { get; set; }
    public bool WrongElevLand { get; set; }
    public bool CallerStopTriggered { get; set; }
    public bool InFlightAtCallerStop { get; set; }
    public float AglAtCallerStop { get; set; } = float.NaN;
    public float FinalAgl { get; set; } = float.NaN;
    public float FinalDist3D { get; set; }
    public float MaxStallSec { get; set; }
    public float MinFlightEsdf { get; set; } = float.NaN;
    public float SimTimeSec { get; set; }
    public float[]? StallPos { get; set; }
    public float[]? StallWp0 { get; set; }
    public float StallEsdf { get; set; } = float.NaN;
    public bool UsedCloseTouchdown { get; set; }
    public bool UsedEarlyTouchdown { get; set; }
}

public static class KinematicSimRunner
{
    private const float Dt = 1f / 60f;
    private const float CruiseFlightSpeed = 20.0f;
    private const float GroundSpeed = 7.8f;
    private const float TakeoffRampSec = 0.4f;
    private const float TakeoffLiftSec = 0.6f;
    private const float TakeoffLiftHeight = 2.6f;
    private const float MaxTurnRateRad = 6.0f;
    private const float MaxVertSpeed = 14.0f;
    private const float TouchdownAglThreshold = 0.35f;
    private const float HoverAglThreshold = 0.85f;
    private const float SnagStallAbortSec = 1.5f;
    private const float ArrivalTolerance = 0.25f;

    public static KinematicSimResult Simulate(
        Navmesh.Navmesh mesh,
        NavmeshQuery query,
        Vector3 startPos,
        Vector3 goalPos,
        IReadOnlyList<Waypoint> waypoints,
        OrganicConfigSnapshot cfg,
        float callerStopRadius = 3.0f)
    {
        var result = new KinematicSimResult();
        if (waypoints.Count == 0)
        {
            result.Flags.Add("SIM_NO_WAYPOINTS");
            result.Outcome = "SIM_NO_WAYPOINTS";
            return result;
        }

        var volume = mesh.Volume;
        var esdf = mesh.Esdf;
        var navQuery = query.MeshQuery;
        var pathFilter = new NavmeshQuery.TeleportAwareFilter();
        var reachableFilter = new NavmeshQuery.FloodFillAwareFilter();

        var remaining = new List<Waypoint>(waypoints.Count);
        for (int i = 0; i < waypoints.Count; ++i)
            remaining.Add(waypoints[i]);

        // Determine whether goal is on walkable ground
        var goalFloorOpt = query.FindNearestPointOnMesh(goalPos, halfExtentXZ: 2.0f, halfExtentY: 2.0f, allowUnreachable: true);
        bool goalIsGround = goalFloorOpt.HasValue && Vector3.Distance(goalFloorOpt.Value, goalPos) <= 2.5f;
        Vector3? landingFloorPos = goalIsGround ? goalFloorOpt : null;

        bool isFlyingPath = volume != null;

        // Determine whether the path stays very low/short on ground (avoid unnecessary takeoff lift if already near ground goal)
        bool shouldTakeOffInitially = isFlyingPath && (
            remaining.Any(w => w.Type == Navmesh.Navmesh.AreaId.LandingTransition)
            || remaining.Any(w => w.Position.Y - startPos.Y > 1.25f)
            || FlatDist(startPos, goalPos) > 8.0f);

        float flightLen = 0f;
        float groundLen = 0f;
        int initLandingIdx = FindLandingTransitionIndex(remaining);
        Vector3 prevWp = startPos;
        for (int i = 0; i < remaining.Count; ++i)
        {
            float seg = Vector3.Distance(prevWp, remaining[i].Position);
            if (initLandingIdx >= 0 && i > initLandingIdx)
                groundLen += seg;
            else
                flightLen += seg;
            prevWp = remaining[i].Position;
        }
        if (initLandingIdx < 0 && !shouldTakeOffInitially)
        {
            groundLen = flightLen;
            flightLen = 0f;
        }
        float maxSimTime = MathF.Max(20f, (flightLen / 18f + groundLen / 6.5f + 15f) * 2.2f);

        var steering = new OrganicSteering();
        steering.Reset();

        Vector3 pos = startPos;
        float yaw = remaining.Count > 0
            ? MathF.Atan2(remaining[0].Position.X - pos.X, remaining[0].Position.Z - pos.Z)
            : 0f;

        bool inFlight = false;
        bool tookOff = false;
        bool touchedDownForFinal = false;
        bool earlyTouchdownCommitted = false;
        float committedEarlyFloorY = goalPos.Y;
        float takeoffTimer = 0f;
        float flightTime = 0f;
        float simTime = 0f;
        float stallSec = 0f;
        float maxStallSec = 0f;
        float minFlightEsdf = float.NaN;
        bool hasRecordedCallerStop = false;
        Vector3? stallPos = null;
        Vector3? stallWp0 = null;
        float stallEsdf = float.NaN;

        var rayScratch = new List<long>(32);

        while (simTime < maxSimTime)
        {
            simTime += Dt;

            // Advance waypoint queue (mirror FollowPath.cs waypoint popping)
            while (remaining.Count > 0)
            {
                var wp = remaining[0];
                if (wp.Type == Navmesh.Navmesh.AreaId.PortalTransition
                    && remaining.Count >= 2
                    && remaining[1].Type == Navmesh.Navmesh.AreaId.PortalDestination)
                {
                    if (Vector3.Distance(pos, wp.Position) <= 4.2f)
                    {
                        pos = remaining[1].Position;
                        remaining.RemoveRange(0, 2);
                        steering.Reset();
                        stallSec = 0f;
                        continue;
                    }
                    break;
                }

                bool isLandingWp = wp.Type == Navmesh.Navmesh.AreaId.LandingTransition;
                bool isLast = remaining.Count == 1;
                float d3 = Vector3.Distance(pos, wp.Position);
                float dXZ = FlatDist(pos, wp.Position);

                if (isLast)
                {
                    if (d3 <= ArrivalTolerance && (!inFlight || !goalIsGround))
                    {
                        remaining.Clear();
                        break;
                    }
                    if (!inFlight && dXZ <= ArrivalTolerance && MathF.Abs(pos.Y - wp.Position.Y) <= (goalIsGround ? 2.6f : 1.5f))
                    {
                        remaining.Clear();
                        break;
                    }
                    break;
                }

                float popTol = isLandingWp ? 0.9f : (inFlight ? 1.8f : 0.75f);
                if (isLandingWp)
                {
                    if (d3 <= popTol || (!inFlight && dXZ <= 1.5f && MathF.Abs(pos.Y - wp.Position.Y) <= 2.0f))
                    {
                        remaining.RemoveAt(0);
                        continue;
                    }
                }
                else if (inFlight)
                {
                    if (d3 <= 1.25f || (dXZ <= 1.0f && MathF.Abs(pos.Y - wp.Position.Y) <= 1.5f))
                    {
                        remaining.RemoveAt(0);
                        continue;
                    }
                    if ((d3 <= popTol || (dXZ <= 1.5f && MathF.Abs(pos.Y - wp.Position.Y) <= 2.2f))
                        && remaining.Count >= 2
                        && remaining[1].Type == Navmesh.Navmesh.AreaId.Default
                        && HasClearFlightLos(volume, pos, remaining[1].Position))
                    {
                        remaining.RemoveAt(0);
                        continue;
                    }
                }
                else if (d3 <= popTol)
                {
                    remaining.RemoveAt(0);
                    continue;
                }
                break;
            }

            if (remaining.Count == 0)
                break;

            // Compute current AGL above walkable navmesh floor
            float? floorBelowY = SampleFloorBelowY(query, pos, inFlight ? 16.0f : 6.0f);
            float agl = floorBelowY.HasValue ? pos.Y - floorBelowY.Value : float.NaN;

            // Handle takeoff phase
            if (!tookOff && shouldTakeOffInitially && !touchedDownForFinal)
            {
                takeoffTimer += Dt;
                float liftProgress = Math.Clamp(takeoffTimer / TakeoffLiftSec, 0f, 1f);
                float liftFloor = floorBelowY ?? startPos.Y;
                float targetTakeoffY = liftFloor + TakeoffLiftHeight;
                if (pos.Y < targetTakeoffY)
                    pos.Y = MathF.Min(targetTakeoffY, pos.Y + (TakeoffLiftHeight / TakeoffLiftSec) * Dt);

                if (liftProgress >= 1f || pos.Y >= targetTakeoffY - 0.05f)
                {
                    tookOff = true;
                    inFlight = true;
                    flightTime = 0f;
                }
                else
                {
                    inFlight = pos.Y - liftFloor > TouchdownAglThreshold;
                }
            }
            else if (!tookOff && !shouldTakeOffInitially)
            {
                tookOff = true;
                inFlight = false;
            }

            // Recompute floor/AGL after takeoff lift
            floorBelowY = SampleFloorBelowY(query, pos, inFlight ? 16.0f : 6.0f);
            agl = floorBelowY.HasValue ? pos.Y - floorBelowY.Value : float.NaN;

            // Determine landing transition state
            int landingIdx = FindLandingTransitionIndex(remaining);
            bool hasLandingTransition = landingIdx >= 0;
            if (hasLandingTransition && !inFlight && touchedDownForFinal)
            {
                remaining.RemoveRange(0, landingIdx + 1);
                if (remaining.Count == 0)
                    break;
                landingIdx = FindLandingTransitionIndex(remaining);
                hasLandingTransition = landingIdx >= 0;
            }

            bool needsLanding = (goalIsGround || hasLandingTransition) && FindPortalTransitionIndex(remaining) < 0;

            // Check touchdown condition when flying near walkable floor
            if (inFlight && tookOff && takeoffTimer >= TakeoffLiftSec * 0.5f && needsLanding
                && floorBelowY.HasValue && agl <= TouchdownAglThreshold && agl >= -0.5f)
            {
                int targetIdx = landingIdx >= 0 && landingIdx < remaining.Count ? landingIdx : remaining.Count - 1;
                float horizToTarget = FlatDist(pos, remaining[targetIdx].Position);
                if ((horizToTarget <= 7.8f || earlyTouchdownCommitted)
                    && MathF.Abs(floorBelowY.Value - remaining[targetIdx].Position.Y) <= 4.0f)
                {
                    inFlight = false;
                    touchedDownForFinal = true;
                    pos.Y = floorBelowY.Value;
                    agl = 0f;
                }
            }

            // Determine steering target (mirror FollowPath.cs touchdown rules)
            Vector3 desiredTarget;
            bool committingTouchdown = false;
            float touchHorizPull = 1.0f;

            if (inFlight && needsLanding && remaining.Count > 0)
            {
                int targetIdx = landingIdx >= 0 && landingIdx < remaining.Count ? landingIdx : remaining.Count - 1;
                var targetPos = remaining[targetIdx].Position;
                var touchXZ = landingIdx >= 0 ? targetPos : (landingFloorPos ?? targetPos);
                float horizDist = FlatDist(pos, targetPos);

                bool closeClear = pos.Y - targetPos.Y <= 6.0f
                    || HasClearVerticalDescentRay(volume, pos, new Vector3(touchXZ.X, touchXZ.Y + 2.2f, touchXZ.Z));
                if (horizDist <= 1.8f && AreWaypointsNearTargetUpTo(remaining, targetIdx, targetPos) && closeClear)
                {
                    if (targetIdx > 0)
                    {
                        remaining.RemoveRange(0, targetIdx);
                        targetIdx = 0;
                    }
                    float targetY = MathF.Min(touchXZ.Y - 1.0f, pos.Y - 1.5f);
                    desiredTarget = new Vector3(touchXZ.X, targetY, touchXZ.Z);
                    committingTouchdown = true;
                    result.UsedCloseTouchdown = true;
                }
                else if (horizDist <= 9.5f && AreWaypointsNearTargetUpTo(remaining, targetIdx, targetPos))
                {
                    bool hasSafeEarlyFloor = TryFindSafeEarlyTouchdownFloor(
                        navQuery, volume, reachableFilter, pathFilter, rayScratch,
                        pos, targetPos, landingFloorPos, callerStopRadius, out var earlyFloorPt);
                    float earlyFloorY = hasSafeEarlyFloor ? earlyFloorPt.Y : committedEarlyFloorY;
                    bool canStartEarly = hasSafeEarlyFloor
                        && horizDist <= Math.Clamp(5.5f + MathF.Max(0f, pos.Y - earlyFloorY) * 1.35f, 5.8f, 9.5f);
                    bool canContinueCommitted = earlyTouchdownCommitted
                        && (hasSafeEarlyFloor || (pos.Y - committedEarlyFloorY <= 2.5f && pos.Y >= committedEarlyFloorY - 0.5f));

                    if (canStartEarly || canContinueCommitted)
                    {
                        earlyTouchdownCommitted = true;
                        if (hasSafeEarlyFloor)
                            committedEarlyFloorY = earlyFloorPt.Y;

                        if (targetIdx > 0)
                        {
                            remaining.RemoveRange(0, targetIdx);
                            targetIdx = 0;
                        }
                        float diveSlope = horizDist <= 3.5f ? 2.4f : 1.85f;
                        float diveDrop = MathF.Max(4.0f, horizDist * diveSlope);
                        float targetY = MathF.Min(earlyFloorY - 1.5f, pos.Y - diveDrop);
                        float aglEst = MathF.Max(0f, pos.Y - earlyFloorY);
                        float horizPull = aglEst > MathF.Max(1.0f, horizDist * 0.52f)
                            ? Math.Clamp(horizDist / MathF.Max(aglEst * 1.65f, 1.0f), 0.30f, 1.0f)
                            : 1.0f;
                        float aimX = pos.X + (touchXZ.X - pos.X) * horizPull;
                        float aimZ = pos.Z + (touchXZ.Z - pos.Z) * horizPull;
                        desiredTarget = new Vector3(aimX, targetY, aimZ);
                        touchHorizPull = horizPull;
                        committingTouchdown = true;
                        result.UsedEarlyTouchdown = true;
                    }
                    else
                    {
                        desiredTarget = ComputeSteeringTarget(steering, pos, yaw, inFlight, remaining, cfg, esdf, navQuery, reachableFilter, volume);
                    }
                }
                else
                {
                    desiredTarget = ComputeSteeringTarget(steering, pos, yaw, inFlight, remaining, cfg, esdf, navQuery, reachableFilter, volume);
                }
            }
            else
            {
                desiredTarget = ComputeSteeringTarget(steering, pos, yaw, inFlight, remaining, cfg, esdf, navQuery, reachableFilter, volume);
            }

            // Compute desired speed
            float maxHorizSpeed;
            if (inFlight)
            {
                flightTime += Dt;
                float ramp = Math.Clamp(flightTime / TakeoffRampSec, 0.25f, 1.0f);
                maxHorizSpeed = CruiseFlightSpeed * ramp;
                if (committingTouchdown)
                {
                    float hToGoal = FlatDist(pos, desiredTarget);
                    maxHorizSpeed = Math.Clamp(hToGoal * 3.5f, 4.0f, CruiseFlightSpeed * touchHorizPull);
                }
            }
            else
            {
                maxHorizSpeed = GroundSpeed;
            }

            // Advance kinematics with max turn rate & max vertical speed
            Vector3 toTarget = desiredTarget - pos;
            float horizToSteer = MathF.Sqrt(toTarget.X * toTarget.X + toTarget.Z * toTarget.Z);

            float moveX = 0f, moveY = 0f, moveZ = 0f;
            if (horizToSteer > 1e-3f)
            {
                float desiredYaw = MathF.Atan2(toTarget.X, toTarget.Z);
                float yawErr = NormalizeAngle(desiredYaw - yaw);
                float maxYawStep = MaxTurnRateRad * Dt;
                yaw = NormalizeAngle(yaw + Math.Clamp(yawErr, -maxYawStep, maxYawStep));

                // Attenuate horizontal speed slightly if facing >90 deg away so we turn instead of orbiting
                float cosErr = MathF.Cos(yawErr);
                float turnSpeedFactor = committingTouchdown ? 1.0f : Math.Clamp(0.25f + 0.75f * MathF.Max(0f, cosErr), 0.25f, 1.0f);
                float stepH = MathF.Min(horizToSteer, maxHorizSpeed * turnSpeedFactor * Dt);
                moveX = MathF.Sin(yaw) * stepH;
                moveZ = MathF.Cos(yaw) * stepH;
            }

            if (inFlight)
            {
                float maxVertStep = MaxVertSpeed * Dt;
                moveY = Math.Clamp(toTarget.Y, -maxVertStep, maxVertStep);
            }
            else
            {
                // On ground, smoothly follow floor Y or target Y
                float targetGroundY = floorBelowY ?? desiredTarget.Y;
                if (MathF.Abs(desiredTarget.Y - pos.Y) <= 1.5f && !floorBelowY.HasValue)
                    targetGroundY = desiredTarget.Y;
                float maxVertStep = MaxVertSpeed * Dt;
                moveY = Math.Clamp(targetGroundY - pos.Y, -maxVertStep, maxVertStep);
            }

            Vector3 prevPos = pos;
            Vector3 candPos = new(pos.X + moveX, pos.Y + moveY, pos.Z + moveZ);

            // Prevent sinking below walkable floor during flight touchdown
            if (inFlight && floorBelowY.HasValue && candPos.Y < floorBelowY.Value && agl <= 3.0f)
            {
                bool divingThroughWaterSurface =
                    !committingTouchdown
                    && !float.IsNaN(mesh.DiveCeilingY)
                    && floorBelowY.Value > mesh.DiveCeilingY + 5.0f
                    && (remaining[0].Position.Y < floorBelowY.Value - 1.5f
                        || desiredTarget.Y < floorBelowY.Value - 1.5f
                        || remaining[^1].Position.Y < mesh.DiveCeilingY);
                bool solidBelow = volume != null && !volume.FindLeafVoxel(candPos).empty;
                if (!divingThroughWaterSurface || solidBelow)
                {
                    candPos.Y = floorBelowY.Value;
                    if (needsLanding)
                    {
                        int targetIdx = landingIdx >= 0 && landingIdx < remaining.Count ? landingIdx : remaining.Count - 1;
                        float horizToTarget = FlatDist(candPos, remaining[targetIdx].Position);
                        if ((horizToTarget <= 7.8f || earlyTouchdownCommitted || committingTouchdown)
                            && MathF.Abs(floorBelowY.Value - remaining[targetIdx].Position.Y) <= 4.0f)
                        {
                            inFlight = false;
                            touchedDownForFinal = true;
                        }
                    }
                }
            }

            // Track min flight ESDF while airborne above the 2m ground L2 voxel layer and away from start/goal
            float curEsdf = float.NaN;
            if (esdf != null && esdf.Has3D && esdf.Sample3DDistance(candPos, out float esdfD))
            {
                curEsdf = esdfD;
                if (inFlight && (float.IsNaN(agl) || agl > 2.15f)
                    && Vector3.Distance(candPos, startPos) > 2.5f
                    && Vector3.Distance(candPos, goalPos) > 2.5f)
                {
                    if (float.IsNaN(minFlightEsdf) || esdfD < minFlightEsdf)
                        minFlightEsdf = esdfD;
                }
            }

            // Collision & snag model (do not engage mid-air voxel collision during initial takeoff clearance)
            bool blocked = false;
            if (inFlight && tookOff && flightTime > 0.35f && volume != null)
            {
                float candAgl = floorBelowY.HasValue ? candPos.Y - floorBelowY.Value : agl;
                bool isBlockedAt(Vector3 p, float pAgl)
                {
                    if (remaining.Count >= 2
                        && remaining[0].Type == Navmesh.Navmesh.AreaId.PortalTransition
                        && remaining[1].Type == Navmesh.Navmesh.AreaId.PortalDestination
                        && Vector3.Distance(p, remaining[0].Position) <= 4.5f)
                    {
                        return false;
                    }

                    // Ground L2 voxels are 2m x 2m x 2m; skimming / takeoff / touchdown within 2.15m AGL is valid
                    if (!float.IsNaN(pAgl) && pAgl <= 2.15f)
                        return false;

                    // During committed touchdown, allow descending through 2.15..3.0m unless LOS from prevPos fails
                    if (committingTouchdown && !float.IsNaN(pAgl) && pAgl <= 3.0f)
                    {
                        var (vPrev, ePrev) = volume.FindLeafVoxel(prevPos);
                        var (vP, eP) = volume.FindLeafVoxel(p);
                        if (vPrev != VoxelMap.InvalidVoxel && ePrev && vP != VoxelMap.InvalidVoxel && eP)
                            return !VoxelSearch.LineOfSight(volume, vPrev, vP, prevPos, p);
                        return false;
                    }

                    // Genuinely airborne above the ground L2 voxel layer (pAgl is NaN or > 2.15m)
                    var (vox, empty) = volume.FindLeafVoxel(p);
                    if (vox != VoxelMap.InvalidVoxel && !empty)
                        return true;
                    if (Vector3.Distance(p, startPos) > 2.5f
                        && Vector3.Distance(p, goalPos) > 2.5f
                        && esdf != null && esdf.Has3D && esdf.Sample3DDistance(p, out float ed) && ed < 0.25f)
                    {
                        return true;
                    }
                    return false;
                }

                if (isBlockedAt(candPos, candAgl))
                {
                    blocked = true;
                    // Resolve per-axis so agent slides if only one axis is blocked, or wedges if blocked forward
                    var tryX = new Vector3(candPos.X, prevPos.Y, prevPos.Z);
                    var tryZ = new Vector3(prevPos.X, prevPos.Y, candPos.Z);
                    var tryY = new Vector3(prevPos.X, candPos.Y, prevPos.Z);

                    Vector3 resolved = prevPos;
                    if (!isBlockedAt(tryX, agl)) resolved.X = tryX.X;
                    if (!isBlockedAt(tryZ, agl)) resolved.Z = tryZ.Z;
                    if (!isBlockedAt(tryY, candAgl)) resolved.Y = tryY.Y;
                    pos = resolved;
                }
                else
                {
                    pos = candPos;
                }
            }
            else
            {
                pos = candPos;
            }

            // Accumulate stall time when blocked or making negligible progress
            float moved = Vector3.Distance(pos, prevPos);
            float intended = MathF.Sqrt(moveX * moveX + moveY * moveY + moveZ * moveZ);
            bool stalledThisStep = blocked && (intended < 1e-4f || moved < intended * 0.25f);
            if (stalledThisStep)
            {
                stallSec += Dt;
                if (stallSec > maxStallSec)
                {
                    maxStallSec = stallSec;
                    stallPos = pos;
                    stallWp0 = remaining.Count > 0 ? remaining[0].Position : pos;
                    stallEsdf = curEsdf;
                }
                if (stallSec >= SnagStallAbortSec)
                {
                    result.SnagStall = true;
                    result.Flags.Add("SIM_SNAG_STALL");
                    break;
                }
            }
            else
            {
                stallSec = MathF.Max(0f, stallSec - Dt * 0.5f);
            }

            // Recompute AGL after movement
            floorBelowY = SampleFloorBelowY(query, pos, inFlight ? 16.0f : 6.0f);
            agl = floorBelowY.HasValue ? pos.Y - floorBelowY.Value : float.NaN;

            // External caller ipc.stop check (first time within callerStopRadius)
            if (!hasRecordedCallerStop)
            {
                float d3Goal = Vector3.Distance(pos, goalPos);
                float dXZGoal = FlatDist(pos, goalPos);
                if (d3Goal <= callerStopRadius || (dXZGoal <= callerStopRadius && MathF.Abs(pos.Y - goalPos.Y) <= 3.5f))
                {
                    hasRecordedCallerStop = true;
                    result.CallerStopTriggered = true;
                    result.InFlightAtCallerStop = inFlight;
                    result.AglAtCallerStop = agl;
                    if (inFlight && goalIsGround && !float.IsNaN(agl) && agl > HoverAglThreshold)
                    {
                        result.HoverOnStop = true;
                        result.Flags.Add("SIM_HOVER_ON_STOP");
                    }
                }
            }
        }

        // Final evaluation
        float? finalFloorY = SampleFloorBelowY(query, pos, 16.0f);
        float finalAgl = finalFloorY.HasValue ? pos.Y - finalFloorY.Value : float.NaN;
        result.FinalAgl = finalAgl;
        result.FinalDist3D = Vector3.Distance(pos, goalPos);
        result.MaxStallSec = MathF.Round(maxStallSec, 3);
        result.MinFlightEsdf = float.IsNaN(minFlightEsdf) ? float.NaN : MathF.Round(minFlightEsdf, 3);
        result.SimTimeSec = MathF.Round(simTime, 2);

        if (stallPos.HasValue)
            result.StallPos = [MathF.Round(stallPos.Value.X, 2), MathF.Round(stallPos.Value.Y, 2), MathF.Round(stallPos.Value.Z, 2)];
        if (stallWp0.HasValue)
            result.StallWp0 = [MathF.Round(stallWp0.Value.X, 2), MathF.Round(stallWp0.Value.Y, 2), MathF.Round(stallWp0.Value.Z, 2)];
        result.StallEsdf = float.IsNaN(stallEsdf) ? float.NaN : MathF.Round(stallEsdf, 3);

        if (!result.SnagStall && remaining.Count > 0 && simTime >= maxSimTime)
        {
            result.Flags.Add("SIM_TIMEOUT");
        }
        else if (!result.SnagStall && goalIsGround)
        {
            if (inFlight && !float.IsNaN(finalAgl) && finalAgl > HoverAglThreshold)
                result.Flags.Add("SIM_STILL_INFLIGHT_AT_END");
            else if (!inFlight && MathF.Abs(pos.Y - goalPos.Y) > 2.0f)
            {
                result.WrongElevLand = true;
                result.Flags.Add("SIM_WRONG_ELEV_LAND");
            }
        }

        result.Outcome = result.Flags.Count == 0 ? "OK" : string.Join(",", result.Flags);
        return result;
    }

    private static Vector3 ComputeSteeringTarget(
        OrganicSteering steering,
        Vector3 pos,
        float yaw,
        bool inFlight,
        IReadOnlyList<Waypoint> remaining,
        OrganicConfigSnapshot cfg,
        Navmesh.Gpu.EsdfField? esdf,
        DtNavMeshQuery navQuery,
        IDtQueryFilter navFilter,
        VoxelMap? volume)
    {
        if (remaining.Count == 0)
            return pos;

        if (cfg.EnableOrganicMovement && cfg.EnableOrganicSteering)
        {
            var outSteer = steering.Update(
                pos,
                yaw,
                cameraDirHRad: null,
                legacyMode: false,
                isFlying: inFlight,
                remaining,
                Dt,
                defaultCameraAltRad: -0.25f,
                cfg,
                dynamicCostField: null,
                esdf: esdf,
                navQuery: navQuery,
                navFilter: navFilter,
                volume: volume);
            return outSteer.SteeringTarget;
        }

        return remaining[0].Position;
    }

    private static float? SampleFloorBelowY(NavmeshQuery query, Vector3 pos, float maxDrop)
    {
        var floor = query.FindPointOnFloor(new Vector3(pos.X, pos.Y + 0.1f, pos.Z), halfExtentXZ: 0.75f, allowUnreachable: true);
        if (floor.HasValue && pos.Y - floor.Value.Y <= maxDrop && floor.Value.Y - pos.Y <= 1.0f)
            return floor.Value.Y;

        var nearest = query.FindNearestPointOnMesh(pos, halfExtentXZ: 1.2f, halfExtentY: MathF.Min(maxDrop, 4.0f), allowUnreachable: true);
        if (nearest.HasValue && pos.Y - nearest.Value.Y >= -0.6f && pos.Y - nearest.Value.Y <= maxDrop)
            return nearest.Value.Y;

        return null;
    }

    private static int FindLandingTransitionIndex(IReadOnlyList<Waypoint> waypoints)
    {
        for (int i = 0; i < waypoints.Count; ++i)
        {
            if (waypoints[i].Type == Navmesh.Navmesh.AreaId.LandingTransition)
                return i;
        }
        return -1;
    }

    private static int FindPortalTransitionIndex(IReadOnlyList<Waypoint> waypoints)
    {
        for (int i = 0; i < waypoints.Count; ++i)
        {
            if (waypoints[i].Type == Navmesh.Navmesh.AreaId.PortalTransition)
                return i;
        }
        return -1;
    }

    private static bool HasClearFlightLos(VoxelMap? volume, Vector3 from, Vector3 to)
    {
        if (volume == null)
            return true;

        var leaf = volume.FindLeafVoxel(from);
        if (leaf.voxel == VoxelMap.InvalidVoxel || !leaf.empty)
            return true;

        return VoxelSearch.FlightLineOfSight(volume, from, to);
    }

    private static bool HasClearVerticalDescentRay(VoxelMap? volume, Vector3 from, Vector3 to)
    {
        if (volume == null)
            return true;

        var (va, ea) = volume.FindLeafVoxel(from);
        var (vb, eb) = volume.FindLeafVoxel(to);
        if (va == VoxelMap.InvalidVoxel || !ea || vb == VoxelMap.InvalidVoxel || !eb)
            return true;

        try
        {
            return VoxelSearch.LineOfSight(volume, va, vb, from, to);
        }
        catch
        {
            return true;
        }
    }

    private static bool AreWaypointsNearTargetUpTo(IReadOnlyList<Waypoint> waypoints, int endIndex, Vector3 targetPos)
    {
        if (endIndex < 0 || endIndex >= waypoints.Count)
            return false;

        float prevDist = float.MaxValue;
        for (int i = 0; i <= endIndex; ++i)
        {
            var wp = waypoints[i];
            bool validType = wp.Type == Navmesh.Navmesh.AreaId.Default || (i == endIndex && wp.Type == Navmesh.Navmesh.AreaId.LandingTransition);
            if (!validType)
                return false;
            float d = FlatDist(wp.Position, targetPos);
            if (d > 9.0f)
                return false;
            if (d > 8.0f && d > prevDist + 0.05f)
                return false;
            prevDist = d;
        }
        return true;
    }

    private static bool TryFindSafeEarlyTouchdownFloor(
        DtNavMeshQuery navQuery,
        VoxelMap? volume,
        IDtQueryFilter reachableFilter,
        IDtQueryFilter fallbackFilter,
        List<long> rayScratch,
        Vector3 playerPos,
        Vector3 finalPos,
        Vector3? landingFloorPos,
        float destTolerance,
        out Vector3 floorPt)
    {
        floorPt = default;
        var navTargetPos = landingFloorPos ?? finalPos;
        float horizDist = FlatDist(playerPos, navTargetPos);
        float estHeight = MathF.Max(0f, playerPos.Y - navTargetPos.Y);
        float lead = MathF.Min(MathF.Max(1.5f, estHeight * 0.85f), horizDist * 0.55f);
        var dirXZ = horizDist > 1e-4f
            ? new Vector2((navTargetPos.X - playerPos.X) / horizDist, (navTargetPos.Z - playerPos.Z) / horizDist)
            : Vector2.Zero;

        var probePos = new Vector3(
            playerPos.X + dirXZ.X * lead,
            MathF.Min(playerPos.Y, navTargetPos.Y),
            playerPos.Z + dirXZ.Y * lead);

        var halfExt = new RcVec3f(0.75f, 12.0f, 0.75f);
        var filter = reachableFilter;
        navQuery.FindNearestPoly(probePos.SystemToRecast(), halfExt, filter, out var polyRef, out var nearestRc, out var isOverPoly);
        if (polyRef == 0 || !isOverPoly)
        {
            filter = fallbackFilter;
            navQuery.FindNearestPoly(probePos.SystemToRecast(), halfExt, filter, out polyRef, out nearestRc, out isOverPoly);
        }
        if (polyRef == 0 || !isOverPoly)
            return false;

        floorPt = nearestRc.RecastToSystem();
        float heightAboveFloor = playerPos.Y - floorPt.Y;
        if (heightAboveFloor < -0.5f || heightAboveFloor > 10.0f)
            return false;
        if (MathF.Abs(floorPt.Y - navTargetPos.Y) > 3.5f)
            return false;

        rayScratch.Clear();
        var hit = new DtRaycastHit { path = rayScratch };
        var finalRc = navTargetPos.SystemToRecast();
        var status = navQuery.Raycast(polyRef, floorPt.SystemToRecast(), finalRc, filter, 0, ref hit, 0);
        if (!status.Succeeded())
            return false;

        if (hit.t < 0.999f)
        {
            var hitPos = Vector3.Lerp(floorPt, navTargetPos, Math.Clamp(hit.t, 0f, 1f));
            float maxRemainDist = destTolerance >= 2.5f ? 2.5f : 2.0f;
            if (FlatDist(hitPos, finalPos) > maxRemainDist || MathF.Abs(floorPt.Y - navTargetPos.Y) > 1.5f)
                return false;
        }
        else if (rayScratch.Count > 0 && navQuery.GetPolyHeight(rayScratch[^1], finalRc, out float endY).Succeeded())
        {
            if (MathF.Abs(endY - navTargetPos.Y) > 1.25f)
                return false;
        }

        if (FlatDist(playerPos, floorPt) > 0.35f)
        {
            var underProbe = new Vector3(playerPos.X, MathF.Min(playerPos.Y, floorPt.Y), playerPos.Z);
            navQuery.FindNearestPoly(underProbe.SystemToRecast(), new(0.6f, 12.0f, 0.6f), filter, out var underRef, out var underRc, out var underOver);
            if (underRef == 0 || !underOver || MathF.Abs(underRc.Y - floorPt.Y) > 2.5f)
                return false;

            rayScratch.Clear();
            var underHit = new DtRaycastHit { path = rayScratch };
            var underStatus = navQuery.Raycast(underRef, underRc, floorPt.SystemToRecast(), filter, 0, ref underHit, 0);
            if (!underStatus.Succeeded() || underHit.t < 0.999f)
                return false;
        }

        // Proxy for BGCollisionModule dive clearance using VoxelSearch.LineOfSight
        if (volume != null)
        {
            var diveOrigin = new Vector3(playerPos.X, MathF.Max(playerPos.Y, floorPt.Y) + 0.30f, playerPos.Z);
            var diveAim = new Vector3(floorPt.X, floorPt.Y + 0.5f, floorPt.Z);
            var (va, ea) = volume.FindLeafVoxel(diveOrigin);
            var (vb, eb) = volume.FindLeafVoxel(diveAim);
            if (va != VoxelMap.InvalidVoxel && ea && vb != VoxelMap.InvalidVoxel && eb)
            {
                if (!VoxelSearch.LineOfSight(volume, va, vb, diveOrigin, diveAim))
                    return false;
            }
        }

        return true;
    }

    public static object RunCli(SimOptions opts, MeshLoader loader)
    {
        if (opts.FromPos.HasValue && opts.ToPos.HasValue)
            return RunSingleQuery(opts, loader, opts.FromPos.Value, opts.ToPos.Value);

        Console.WriteLine("[sim] Running dump replay with full 60Hz kinematic simulation...");
        return DumpReplayRunner.Run(opts, loader);
    }

    private static object RunSingleGroundQuery(string zoneFile, Navmesh.Navmesh mesh, NavmeshQuery query, Vector3 from, Vector3 to)
    {
        var startRef = query.FindNearestMeshPoly(from);
        var endRef = query.FindNearestMeshPoly(to);
        var startPt = startRef != 0 ? query.FindNearestPointOnMeshPoly(from, startRef) : null;
        var endPt = endRef != 0 ? query.FindNearestPointOnMeshPoly(to, endRef) : null;
        Console.WriteLine($"[sim] Ground query: ({from.X:F2},{from.Y:F2},{from.Z:F2}) -> ({to.X:F2},{to.Y:F2},{to.Z:F2})");
        Console.WriteLine($"  startPoly={startRef:X} at {startPt}  endPoly={endRef:X} at {endPt}");
        if (endRef == 0)
        {
            var wideRef = query.FindNearestMeshPoly(to, halfExtentXZ: 40, halfExtentY: 40);
            var widePt = wideRef != 0 ? query.FindNearestPointOnMeshPoly(to, wideRef) : null;
            var floor = query.FindPointOnFloor(to, halfExtentXZ: 2);
            var voxel = query.FindNearestVolumeVoxel(to);
            Console.WriteLine($"  goal off-mesh: nearest poly within 40y={wideRef:X} at {widePt}; floor below={floor}; volume voxel={(voxel == VoxelMap.InvalidVoxel ? "none" : voxel.ToString("X"))}; diveCeilingY={mesh.DiveCeilingY}");
        }

        // Plain Detour corridor, to tell "disconnected islands" (partial path) apart from "no start/end poly"
        bool plainReached = false;
        int plainCount = 0;
        Vector3? plainEnd = null;
        if (startRef != 0 && endRef != 0)
        {
            var corridor = new List<long>();
            query.MeshQuery.FindPath(startRef, endRef, from.SystemToRecast(), to.SystemToRecast(), new NavmeshQuery.TeleportAwareFilter(), ref corridor, DtFindPathOption.NoOption);
            plainCount = corridor.Count;
            plainReached = corridor.Count > 0 && corridor[^1] == endRef;
            if (corridor.Count > 0)
                plainEnd = query.FindNearestPointOnMeshPoly(to, corridor[^1]);
            Console.WriteLine($"  plain corridor: polys={plainCount} reachesEndPoly={plainReached} lastPolyPoint={plainEnd}");
        }

        var sw = Stopwatch.StartNew();
        var res = query.PathfindMeshWithMeta(from, to, useRaycast: true, useStringPulling: true, range: 0f, CancellationToken.None);
        sw.Stop();
        var last = res.Waypoints.Count > 0 ? res.Waypoints[^1].Position : (Vector3?)null;
        Console.WriteLine($"  PathfindMesh: waypoints={res.Waypoints.Count} elapsed={sw.Elapsed.TotalMilliseconds:F1}ms last={last} dispersed={res.TargetDispersed} volumeFallback={res.UsedVolumeFallback}");

        return new
        {
            Zone = zoneFile,
            From = new[] { from.X, from.Y, from.Z },
            To = new[] { to.X, to.Y, to.Z },
            StartPoly = startRef,
            EndPoly = endRef,
            PlainCorridorPolys = plainCount,
            PlainReachesEndPoly = plainReached,
            WaypointCount = res.Waypoints.Count,
            UsedVolumeFallback = res.UsedVolumeFallback,
            ElapsedMs = Math.Round(sw.Elapsed.TotalMilliseconds, 2),
        };
    }

    private static object RunSingleQuery(SimOptions opts, MeshLoader loader, Vector3 from, Vector3 to)
    {
        if (string.IsNullOrWhiteSpace(opts.ZoneFilter))
            throw new ArgumentException("--zone <substring> is required when using --from and --to.");

        var zones = loader.ListAllZoneMeshes(opts.ZoneFilter, maxZones: 1);
        if (zones.Count == 0)
            throw new FileNotFoundException($"No navmesh found matching zone filter '{opts.ZoneFilter}'.");

        var zone = zones[0];
        var (mesh, loadMs) = loader.Load(zone.FullPath);
        Console.WriteLine($"[sim] Loaded {zone.FileName} in {loadMs:F1}ms (volume={mesh.Volume != null}, esdf2D={mesh.Esdf?.Has2D ?? false}, esdf3D={mesh.Esdf?.Has3D ?? false})");

        var query = new NavmeshQuery(mesh);
        var cfg = NavRuntime.GetOrganicConfig();
        if (opts.Ground)
            return RunSingleGroundQuery(zone.FileName, mesh, query, from, to);

        var sw = Stopwatch.StartNew();
        var res = query.PathfindVolumeWithMeta(from, to, useRaycast: true, useStringPulling: true, CancellationToken.None, avoidCenter: null, avoidRadius: 0f, range: 0f);
        sw.Stop();

        string stage = string.IsNullOrEmpty(query.LastVolumeStage) ? "unknown" : query.LastVolumeStage;
        bool reached = query.LastVolumeReachedGoal && res.Waypoints.Count > 0;
        var rawPts = query.LastVolumeRawPoints.Count > 0 ? query.LastVolumeRawPoints : null;

        var inv = PathInvariants.Evaluate(mesh, query, from, to, flying: true, range: 0f, res.Waypoints, rawPts, reached, sw.Elapsed.TotalMilliseconds, stage);
        var sim = res.Waypoints.Count > 0 && mesh.Volume != null
            ? Simulate(mesh, query, from, to, res.Waypoints, cfg)
            : null;

        Console.WriteLine($"[sim] Query: ({from.X:F2},{from.Y:F2},{from.Z:F2}) -> ({to.X:F2},{to.Y:F2},{to.Z:F2})");
        Console.WriteLine($"  Pathfind: reached={reached} stage={stage} elapsed={sw.Elapsed.TotalMilliseconds:F1}ms waypoints={res.Waypoints.Count}");
        Console.WriteLine($"  Invariants: {(inv.Passed ? "PASS" : $"FAIL({string.Join(",", inv.Failures)})")} minEsdf={inv.MinFlightEsdf:F3} endDy={inv.EndDeltaY:F3} endDist={inv.EndDist3D:F3}");
        if (sim != null)
        {
            Console.WriteLine($"  Sim: {(sim.Passed ? "PASS" : $"FAIL({sim.Outcome})")} time={sim.SimTimeSec:F2}s aglAtStop={FmtF(sim.AglAtCallerStop)} finalAgl={FmtF(sim.FinalAgl)} finalDist={sim.FinalDist3D:F2} maxStall={sim.MaxStallSec:F2}s minFlightEsdf={FmtF(sim.MinFlightEsdf)}");
            if (sim.StallPos != null)
                Console.WriteLine($"  Stall: pos=({sim.StallPos[0]:F2},{sim.StallPos[1]:F2},{sim.StallPos[2]:F2}) esdf={FmtF(sim.StallEsdf)}");
        }

        return new
        {
            Zone = zone.FileName,
            From = new[] { from.X, from.Y, from.Z },
            To = new[] { to.X, to.Y, to.Z },
            Reached = reached,
            Stage = stage,
            ElapsedMs = Math.Round(sw.Elapsed.TotalMilliseconds, 2),
            WaypointCount = res.Waypoints.Count,
            Invariants = inv,
            Sim = sim,
        };
    }

    public static Vector3 ParseVec3(string text)
    {
        var parts = text.Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries);
        if (parts.Length != 3)
            throw new ArgumentException($"Invalid Vector3 '{text}'. Expected 'x,y,z'.");
        return new Vector3(
            float.Parse(parts[0], CultureInfo.InvariantCulture),
            float.Parse(parts[1], CultureInfo.InvariantCulture),
            float.Parse(parts[2], CultureInfo.InvariantCulture));
    }

    private static string FmtF(float v) => float.IsNaN(v) ? "n/a" : v.ToString("F2", CultureInfo.InvariantCulture);

    private static float FlatDist(Vector3 a, Vector3 b)
    {
        float dx = a.X - b.X;
        float dz = a.Z - b.Z;
        return MathF.Sqrt(dx * dx + dz * dz);
    }

    private static float NormalizeAngle(float rad)
    {
        while (rad < -MathF.PI) rad += 2f * MathF.PI;
        while (rad > MathF.PI) rad -= 2f * MathF.PI;
        return rad;
    }
}
