using Dalamud.Game.ClientState.Conditions;
using Dalamud.Plugin;
using Dalamud.Plugin.Services;
using DotRecast.Core.Numerics;
using DotRecast.Detour;
using FFXIVClientStructs.FFXIV.Client.Game;
using FFXIVClientStructs.FFXIV.Client.System.Framework;
using FFXIVClientStructs.FFXIV.Common.Component.BGCollision;
using Navmesh.Debug;
using Navmesh.NavVolume;
using System;
using System.Collections.Generic;
using System.Numerics;

namespace Navmesh.Movement;

public class FollowPath : IDisposable
{
	public bool MovementAllowed = true;
	public bool IgnoreDeltaY = false;
	public float Tolerance = 0.25f;
	public float DestinationTolerance = 0;
	public List<Waypoint> Waypoints = [];
	public Gpu.DynamicEntityCostField DynamicCostField => _dynamicCostField;
	public Vector3 LastSteeringTarget => _steering.LastSteeringTarget;
	public Vector3 DesiredPosition => _movement.DesiredPosition;
	public bool UseCustomWalkVector => _movement.UseCustomWalkVector;

	private IDalamudPluginInterface _dalamud;
	private NavmeshManager _manager;
	private OverrideCamera _camera = new();
	private OverrideMovement _movement = new();
	private readonly Organic.OrganicSteering _steering = new();
	private readonly Gpu.DynamicEntityCostField _dynamicCostField = new();
	private DtNavMeshQuery? _steeringNavQuery;
	private readonly IDtQueryFilter _steeringNavFilter = new NavmeshQuery.FloodFillAwareFilter();
	private readonly IDtQueryFilter _defaultNavFilter = new DtQueryDefaultFilter();
	private readonly List<long> _landingRaycastScratch = new(32);
	private DateTime _nextJump;

	private Vector3? posPreviousFrame;
	private Vector3? _lastPheromonePos;

	private int _millisecondsWithNoSignificantMovement = 0;
	private Vector3? _stuckAnchorPos;
	private int _millisecondsNearStuckAnchor = 0;

	private Vector3? _cachedLandingTargetPos;
	private bool _cachedLandingTargetIsGround;
	private Vector3? _cachedLandingFloorPos;
	private float _landingStallSec;
	private float _landingLowestY = float.PositiveInfinity;
	private bool _wasInFlightOnPath;
	private bool _touchedDownForFinalLanding;
	private bool _earlyTouchdownCommitted;
	private float _committedEarlyFloorY;

	private bool _startedGroundPathGrounded;
	private float _postGroundStopWatchSec;
	private Vector3 _postGroundStopOrigin;
	private Vector3 _postGroundStopFloor;
	private float _accidentalFlightLandSec;

	private float _telemetrySampleAccum;
	private float _telemetryPostPathSec;
	private byte _lastTelemetryLandingFlags;
	private bool _wasLandingTimedOut;
	private float _recentJumpSec;
	private float _portalTransitionWaitSec;

	private Vector3? _originalFinalDestination;
	private float _originalDestRange;
	private int _crowdRetryLevel;
	private bool _wasCrowdRelocatedOnPath;
	private bool _proactiveAnchorDispersed;
	private int _arrivalRelocationCount;
	private float _arrivalRelocationCooldown;
	private float _arrivalCheckAccum;
	private readonly List<Vector3> _crowdPlayerScratch = new(32);

	public event Action<Vector3, bool, float>? OnStuck;

	// entries in dalamud shared data cache must be reference types, so we use an array
	private readonly bool[] _sharedPathIsRunning;

	private const string _sharedPathTag = "vnav.PathIsRunning";

	public FollowPath(IDalamudPluginInterface dalamud, NavmeshManager manager)
	{
		_dalamud = dalamud;
		_sharedPathIsRunning = _dalamud.GetOrCreateData<bool[]>(_sharedPathTag, () => [false]);
		_manager = manager;
		_manager.OnNavmeshChanged += OnNavmeshChanged;
		OnNavmeshChanged(_manager.Navmesh, _manager.Query);
	}

	public void Dispose()
	{
		UpdateSharedState(false);
		_dalamud.RelinquishData(_sharedPathTag);
		_manager.OnNavmeshChanged -= OnNavmeshChanged;
		_dynamicCostField.Dispose();
		_camera.Dispose();
		_movement.Dispose();
	}

	private void UpdateSharedState(bool isRunning) => _sharedPathIsRunning[0] = isRunning;

	public void Update(IFramework fwk)
	{
		var player = Service.ObjectTable.LocalPlayer;
		if (player == null)
			return;

		bool inFlight = Service.Condition[ConditionFlag.InFlight];
		bool isDiving = Service.Condition[ConditionFlag.Diving];
		bool isJumping = Service.Condition.Any(ConditionFlag.Jumping, ConditionFlag.Jumping61);
		float dt = Math.Clamp((float)fwk.UpdateDelta.TotalSeconds, 1f / 240f, 0.1f);
		if (isJumping)
			_recentJumpSec = 0.5f;
		else if (_recentJumpSec > 0f)
			_recentJumpSec = MathF.Max(0f, _recentJumpSec - dt);

		int portalTransitionIdx = FindPortalTransitionIndex();
		if (portalTransitionIdx >= 0 && portalTransitionIdx + 1 < Waypoints.Count && Waypoints[portalTransitionIdx + 1].Type == Navmesh.AreaId.PortalDestination)
		{
			var triggerPos = Waypoints[portalTransitionIdx].Position;
			var destPos = Waypoints[portalTransitionIdx + 1].Position;
			float distToDest = Vector3.Distance(player.Position, destPos);
			float distToTrigger = Vector3.Distance(player.Position, triggerPos);
			bool teleported = posPreviousFrame.HasValue && Vector3.Distance(player.Position, posPreviousFrame.Value) >= 8.0f;
			if (distToDest <= 12.0f && (teleported || distToDest < distToTrigger))
			{
				Waypoints.RemoveRange(0, portalTransitionIdx + 2);
				_stuckAnchorPos = null;
				_millisecondsNearStuckAnchor = 0;
				_millisecondsWithNoSignificantMovement = 0;
				_portalTransitionWaitSec = 0f;
				_steering.Reset();
				ResetLandingState();
				portalTransitionIdx = FindPortalTransitionIndex();
			}
		}
		if (Waypoints.Count > 0 && Waypoints[0].Type == Navmesh.AreaId.PortalDestination && Vector3.Distance(player.Position, Waypoints[0].Position) <= 12.0f)
		{
			Waypoints.RemoveAt(0);
			portalTransitionIdx = FindPortalTransitionIndex();
		}

		int landingTransitionIdx = !IgnoreDeltaY ? FindLandingTransitionIndex() : -1;
		if (landingTransitionIdx >= 0 && !inFlight && !isDiving
			&& ((_wasInFlightOnPath && FlatDist(player.Position, Waypoints[landingTransitionIdx].Position) <= 8.0f)
				|| (landingTransitionIdx == 0 && FlatDist(player.Position, Waypoints[0].Position) <= MathF.Max(Tolerance, 1.5f))))
		{
			var transitionPos = Waypoints[landingTransitionIdx].Position;
			if (landingTransitionIdx > 0)
				Waypoints.RemoveRange(0, landingTransitionIdx);
			Waypoints[0] = new Waypoint(transitionPos, Navmesh.AreaId.Default);
			IgnoreDeltaY = true;
			_touchedDownForFinalLanding = true;
			_earlyTouchdownCommitted = false;
			_committedEarlyFloorY = 0f;
			_arrivalCheckAccum = 0.25f;
			landingTransitionIdx = -1;
		}

		Vector3? landingFloorPos = null;
		bool hasLandingTransition = landingTransitionIdx >= 0;
		bool needsLanding = false;
		if (portalTransitionIdx >= 0)
		{
			needsLanding = false;
		}
		else if (hasLandingTransition)
		{
			needsLanding = true;
			landingFloorPos = Waypoints[landingTransitionIdx].Position;
		}
		else if (Waypoints.Count > 0)
		{
			needsLanding = EvaluateFinalLandingTarget(Waypoints[^1].Position, out landingFloorPos);
		}

		if ((Waypoints.Count == 1 || (hasLandingTransition && landingTransitionIdx == 0)) && needsLanding && inFlight && !isDiving
			&& FlatDist(player.Position, Waypoints[0].Position) <= MathF.Max(Tolerance, 1.5f))
		{
			if (player.Position.Y < _landingLowestY - 0.05f)
			{
				_landingLowestY = player.Position.Y;
				_landingStallSec = 0f;
			}
			else
			{
				_landingStallSec += dt;
			}
		}
		else
		{
			_landingLowestY = float.PositiveInfinity;
			_landingStallSec = 0f;
		}
		bool landingTimedOut = _landingStallSec >= 1.5f;
		if (landingTimedOut && !_wasLandingTimedOut)
		{
			_wasLandingTimedOut = true;
			Service.Telemetry.RecordEvent("follow.landing_timeout", new()
			{
				["pos"] = PathTelemetryRecorder.V3(player.Position),
				["finalPos"] = Waypoints.Count > 0 ? PathTelemetryRecorder.V3(Waypoints[^1].Position) : null,
				["floorPos"] = PathTelemetryRecorder.V3(landingFloorPos),
				["stallSec"] = PathTelemetryRecorder.R3(_landingStallSec),
			});
			Service.Telemetry.TryAutoDump(_manager, this, "landing_timeout");
		}

		bool hadWaypoints = Waypoints.Count > 0;
		bool wasGroundPath = IgnoreDeltaY && _startedGroundPathGrounded;

		while (Waypoints.Count > 0)
		{
			var (a, iid) = Waypoints[0];
			var b = player.Position;
			var c = posPreviousFrame ?? b;

			if (DestinationTolerance > 0 && (b - Waypoints[^1].Position).Length() <= DestinationTolerance)
			{
				if (!(needsLanding && inFlight && !isDiving && !landingTimedOut && DestinationTolerance <= 4.0f))
				{
					Waypoints.Clear();
					break;
				}
			}

			if (iid == Navmesh.AreaId.PortalTransition && Waypoints.Count >= 2 && Waypoints[1].Type == Navmesh.AreaId.PortalDestination)
				break;

			if (CheckCondition(iid, out var proceed))
			{
				if (proceed)
					Waypoints.RemoveAt(0);

				break;
			}

			if ((Waypoints.Count == 1 || Waypoints[0].Type == Navmesh.AreaId.LandingTransition) && needsLanding && inFlight && !isDiving && !landingTimedOut)
				break;

			bool suppressY = (IgnoreDeltaY && !(Waypoints.Count == 1 && inFlight && !isDiving && !landingTimedOut))
				|| (!IgnoreDeltaY && Waypoints.Count == 1 && ((!inFlight && !isDiving) || landingTimedOut) && MathF.Abs(b.Y - a.Y) <= 1.5f);
			if (suppressY)
			{
				a.Y = 0;
				b.Y = 0;
				c.Y = 0;
			}

			if (DistanceToLineSegment(a, b, c) <= Tolerance)
			{
				Waypoints.RemoveAt(0);
				continue;
			}

			// Advance past intermediate default waypoints once crossed; never skip special ClientPath (Cosmoliner) pads
			if (Waypoints.Count > 1 && iid == Navmesh.AreaId.Default && Waypoints[1].Type == Navmesh.AreaId.Default)
			{
				var nextPos = Waypoints[1].Position;
				if (IgnoreDeltaY)
					nextPos.Y = 0;
				var seg = nextPos - a;

				float baseHandoffRadius = MathF.Max(Tolerance, 0.85f);
				float handoffRadius = baseHandoffRadius;
				VoxelMap? flightVolume = null;
				if (!IgnoreDeltaY)
				{
					flightVolume = _manager.Navmesh?.Volume;
					var esdf = _manager.Navmesh?.Esdf;
					float airClear = 0f;
					bool hasAirClear = esdf != null && esdf.Has3D && esdf.Sample3DDistance(player.Position, out airClear);
					float upClear = flightVolume != null ? VoxelSearch.ProbeUpwardClearance(flightVolume, player.Position, 6.0f) : 6.0f;
					bool flightConstrained = (hasAirClear && airClear <= 2.5f) || upClear < 4.0f;
					if (!flightConstrained)
					{
						if (hasAirClear && airClear > 4.0f)
							handoffRadius = MathF.Max(handoffRadius, 2.20f);
						else
							handoffRadius = MathF.Max(handoffRadius, 1.45f);
					}
				}
				else
				{
					if (_steering.CurrentAvoidOffsetLength > 0.25f)
						handoffRadius = MathF.Max(baseHandoffRadius, MathF.Min(3.0f, baseHandoffRadius + _steering.CurrentAvoidOffsetLength + 0.35f));
					if (isJumping || _recentJumpSec > 0f)
						handoffRadius = MathF.Max(handoffRadius, 2.5f);
				}

				float distToWp = (b - a).Length();
				float segLenSq = seg.LengthSquared();
				bool standardHandoff = segLenSq is > 0.01f and < 40f * 40f
					&& MathF.Abs(Waypoints[1].Position.Y - Waypoints[0].Position.Y) < 4.0f
					&& Vector3.Dot(b - a, seg) > 0f
					&& distToWp <= handoffRadius
					&& (IgnoreDeltaY
						? (distToWp <= baseHandoffRadius || HasClearGroundLosToNext(player.Position, Waypoints[1].Position, isJumping))
						: (!inFlight || HasClearFlightLosToNext(flightVolume, player.Position, Waypoints[1].Position)));

				bool droppedPastLedgeWp = false;
				if (!standardHandoff && IgnoreDeltaY && segLenSq is > 0.01f and < 40f * 40f)
				{
					float wpDropY = Waypoints[0].Position.Y - Waypoints[1].Position.Y;
					float wpAbovePlayerY = Waypoints[0].Position.Y - player.Position.Y;
					float nextDeltaY = MathF.Abs(Waypoints[1].Position.Y - player.Position.Y);
					float distToNext = (b - nextPos).Length();
					float segLen = MathF.Sqrt(segLenSq);
					if (wpDropY >= 0.40f
						&& wpAbovePlayerY >= 0.45f
						&& nextDeltaY <= 0.85f
						&& distToWp <= 5.0f
						&& distToNext <= MathF.Max(segLen + 1.0f, 3.0f)
						&& HasClearGroundLosToNext(player.Position, Waypoints[1].Position, isJumping))
					{
						droppedPastLedgeWp = true;
					}
				}

				if (standardHandoff || droppedPastLedgeWp)
				{
					Waypoints.RemoveAt(0);
					continue;
				}
			}

			break;
		}

		landingTransitionIdx = !IgnoreDeltaY ? FindLandingTransitionIndex() : -1;

		if (Waypoints.Count == 0)
		{
			if (hadWaypoints && wasGroundPath)
				TryArmPostGroundStopAirborneWatch(player.Position);

			float speed3D = posPreviousFrame.HasValue ? Vector3.Distance(player.Position, posPreviousFrame.Value) / dt : 0f;
			posPreviousFrame = player.Position;
			bool recoveringFlight = UpdateAccidentalFlightRecovery(dt, player.Position, inFlight, isDiving, isJumping);
			_camera.Enabled = false;
			_camera.SpeedH = _camera.SpeedV = default;
			_movement.UseCustomWalkVector = false;
			if (!recoveringFlight)
			{
				_movement.Enabled = false;
				_movement.DesiredPosition = player.Position;
			}
			_steering.Reset();
			_millisecondsWithNoSignificantMovement = 0;
			_stuckAnchorPos = null;
			_millisecondsNearStuckAnchor = 0;
			if (_wasCrowdRelocatedOnPath && _originalFinalDestination.HasValue)
				_manager.MarkCrowdRelocationArrived(_originalFinalDestination.Value, player.Position);
			_recentJumpSec = 0f;
			_originalFinalDestination = null;
			_originalDestRange = 0f;
			_crowdRetryLevel = 0;
			_wasCrowdRelocatedOnPath = false;
			_proactiveAnchorDispersed = false;
			_arrivalRelocationCount = 0;
			_arrivalRelocationCooldown = 0f;
			_arrivalCheckAccum = 0f;
			_startedGroundPathGrounded = false;
			ResetLandingState();
			UpdateSharedState(false);

			if (_telemetryPostPathSec > 0f)
			{
				_telemetryPostPathSec = MathF.Max(0f, _telemetryPostPathSec - dt);
				RecordMotionSampleIfDue(dt, player.Position, player.Rotation, inFlight, isDiving, needsLanding: false, landingFlags: 0, speed3D);
			}
		}
		else
		{
			bool inZoneTransition = Service.Condition.Any(ConditionFlag.BetweenAreas, ConditionFlag.BetweenAreas51, ConditionFlag.OccupiedInCutSceneEvent);
			bool waitingAtPortal = Waypoints.Count >= 2
				&& Waypoints[0].Type == Navmesh.AreaId.PortalTransition
				&& Waypoints[1].Type == Navmesh.AreaId.PortalDestination
				&& Vector3.Distance(player.Position, Waypoints[0].Position) <= 4.5f;
			if (inZoneTransition || (waitingAtPortal && _portalTransitionWaitSec < 5.0f))
			{
				if (waitingAtPortal)
					_portalTransitionWaitSec += dt;
				_millisecondsWithNoSignificantMovement = 0;
				_millisecondsNearStuckAnchor = 0;
				_stuckAnchorPos = player.Position;
			}
			else
			{
				_portalTransitionWaitSec = 0f;
				if (Service.Config.StopOnStuck && posPreviousFrame.HasValue)
				{
					float delta = fwk.UpdateDelta.Milliseconds / 1000f;
					float distance = Vector3.Distance(player.Position, posPreviousFrame.Value) / delta;
					if (distance <= Service.Config.StuckTolerance)
					{
						_millisecondsWithNoSignificantMovement += fwk.UpdateDelta.Milliseconds;
					}
					else
					{
						_millisecondsWithNoSignificantMovement = 0;
					}

					if (!_stuckAnchorPos.HasValue || Vector3.Distance(player.Position, _stuckAnchorPos.Value) > 0.35f)
					{
						_stuckAnchorPos = player.Position;
						_millisecondsNearStuckAnchor = 0;
					}
					else
					{
						_millisecondsNearStuckAnchor += fwk.UpdateDelta.Milliseconds;
					}

					if (_millisecondsWithNoSignificantMovement >= Service.Config.StuckTimeoutMs
						|| (!inFlight && _millisecondsNearStuckAnchor >= Math.Max(Service.Config.StuckTimeoutMs, 1200)))
					{
						var destination = Waypoints[^1];
						Service.Telemetry.RecordEvent("follow.stuck", new()
						{
							["pos"] = PathTelemetryRecorder.V3(player.Position),
							["dest"] = PathTelemetryRecorder.V3(destination.Position),
							["ignoreDeltaY"] = IgnoreDeltaY,
							["inFlight"] = inFlight,
							["remainingWaypoints"] = Waypoints.Count,
						});
						Service.Telemetry.TryAutoDump(_manager, this, "stuck");
						Stop();
						OnStuck?.Invoke(destination.Position, !IgnoreDeltaY, DestinationTolerance);
						return;
					}
				}
			}

			float speed3D = posPreviousFrame.HasValue ? Vector3.Distance(player.Position, posPreviousFrame.Value) / dt : 0f;
			posPreviousFrame = player.Position;
			_telemetryPostPathSec = 5.0f;

			if (Service.Config.CancelMoveOnUserInput && _movement.UserInput)
			{
				Stop();
				return;
			}

			bool isAerial = !IgnoreDeltaY || inFlight || isDiving;
			if (inFlight)
				_wasInFlightOnPath = true;
			else if (_wasInFlightOnPath && Waypoints.Count == 1 && needsLanding)
				_touchedDownForFinalLanding = true;

			var cfg = Service.Config.CreateOrganicSnapshot();
			if (_arrivalRelocationCooldown > 0f)
				_arrivalRelocationCooldown = MathF.Max(0f, _arrivalRelocationCooldown - dt);
			_arrivalCheckAccum += dt;
			float arrivalCheckInterval = Waypoints.Count > 0 && FlatDist(player.Position, Waypoints[^1].Position) <= 12.0f ? 0.10f : 0.25f;
			if (_arrivalCheckAccum >= arrivalCheckInterval)
			{
				_arrivalCheckAccum = 0f;
				if (TryRelocateArrivalTarget(player.Position, inFlight, isDiving, needsLanding, landingFloorPos, landingTransitionIdx, cfg))
				{
					needsLanding = EvaluateFinalLandingTarget(Waypoints[^1].Position, out landingFloorPos);
				}
			}

			if (cfg.EnableOrganicMovement && cfg.EnableSimplexPheromone && cfg.PheromoneWeight > 0f && _manager.Query != null)
			{
				float depositStepSq = !isAerial ? 3.5f * 3.5f : 6.0f * 6.0f;
				float depositAmount = !isAerial ? 0.35f : 0.50f;
				if (!_lastPheromonePos.HasValue || Vector3.DistanceSquared(player.Position, _lastPheromonePos.Value) >= depositStepSq)
				{
					_manager.Query.Pheromones.Deposit(player.Position, depositAmount, cfg.PheromoneDecaySeconds);
					_lastPheromonePos = player.Position;
				}
			}

			OverrideAFK.ResetTimers();
			_movement.Enabled = MovementAllowed;

			if (cfg.EnableOrganicMovement && cfg.EnableOrganicSteering)
			{
				float? camDirH = _movement.TryGetCameraDirH(out var dirH) ? dirH : null;
				if (!isAerial && cfg.EnableDynamicEntityAvoidance)
					_dynamicCostField.UpdateFromObjectTable(player, Waypoints[^1].Position, dt, cfg);

				var steer = _steering.Update(
					player.Position,
					player.Rotation,
					camDirH,
					_movement.LegacyMode,
					isAerial,
					Waypoints,
					dt,
					Service.Config.AlignCameraHeight.Degrees().Rad,
					cfg,
					!isAerial && cfg.EnableDynamicEntityAvoidance ? _dynamicCostField : null,
					_manager.Navmesh?.Esdf,
					_steeringNavQuery,
					_steeringNavFilter,
					_manager.Navmesh?.Volume);

				_movement.DesiredPosition = steer.SteeringTarget;
				if (!isAerial && steer.UseCustomWalkVector)
				{
					_movement.UseCustomWalkVector = true;
					_movement.CustomLeft = steer.WalkLeft;
					_movement.CustomForward = steer.WalkForward;
				}
				else
				{
					_movement.UseCustomWalkVector = false;
				}

				byte landingFlags = ApplyTouchdownDescent(player.Position, needsLanding, inFlight, isDiving, landingTimedOut, landingFloorPos, landingTransitionIdx);
				if (landingTimedOut)
					landingFlags |= PathTelemetryRecorder.LandingFlagBits.LandingTimedOut;
				if (_touchedDownForFinalLanding)
					landingFlags |= PathTelemetryRecorder.LandingFlagBits.TouchedDownLock;

				if (!isAerial && steer.ShouldJump && !Service.Condition.Any(ConditionFlag.Jumping, ConditionFlag.Jumping61, ConditionFlag.InFlight, ConditionFlag.Diving, ConditionFlag.Mounted))
				{
					Service.Telemetry.RecordEvent("follow.anticipatory_jump", new()
					{
						["pos"] = PathTelemetryRecorder.V3(player.Position),
						["wp0"] = Waypoints.Count > 0 ? PathTelemetryRecorder.V3(Waypoints[0].Position) : null,
						["wp1"] = Waypoints.Count > 1 ? PathTelemetryRecorder.V3(Waypoints[1].Position) : null,
						["speed"] = PathTelemetryRecorder.R3(speed3D),
					});
					ExecuteJump();
				}

				bool shouldTakeOff = !_touchedDownForFinalLanding && ShouldTakeOff(player.Position, _movement.DesiredPosition, Waypoints) && !inFlight && !isDiving && !IgnoreDeltaY;
				if (shouldTakeOff)
					landingFlags |= PathTelemetryRecorder.LandingFlagBits.ShouldTakeOff;

				RecordLandingTransitionAndSample(dt, player.Position, player.Rotation, inFlight, isDiving, needsLanding, landingFlags, speed3D);

				if (shouldTakeOff) //Only do this bit if on a flying path
				{
					// walk->fly transition (TODO: reconsider?)
					if (Service.Condition[ConditionFlag.Mounted])
						ExecuteJump(); // Spam jump to take off
					else
					{
						_movement.Enabled = false; // Don't move, since it'll just run on the spot
						return;
					}
				}

				_camera.Enabled = Service.Config.AlignCameraToMovement;
				_camera.SpeedH = steer.CameraSpeedHRad.Radians();
				_camera.SpeedV = steer.CameraSpeedVRad.Radians();
				_camera.DesiredAzimuth = steer.CameraDesiredAzimuthRad.Radians();
				_camera.DesiredAltitude = steer.CameraDesiredAltitudeRad.Radians();
			}
			else
			{
				_movement.UseCustomWalkVector = false;
				_movement.DesiredPosition = Waypoints[0].Position;
				byte landingFlags = ApplyTouchdownDescent(player.Position, needsLanding, inFlight, isDiving, landingTimedOut, landingFloorPos, landingTransitionIdx);
				if (landingTimedOut)
					landingFlags |= PathTelemetryRecorder.LandingFlagBits.LandingTimedOut;
				if (_touchedDownForFinalLanding)
					landingFlags |= PathTelemetryRecorder.LandingFlagBits.TouchedDownLock;

				bool shouldTakeOff = !_touchedDownForFinalLanding && ShouldTakeOff(player.Position, _movement.DesiredPosition, Waypoints) && !inFlight && !isDiving && !IgnoreDeltaY;
				if (shouldTakeOff)
					landingFlags |= PathTelemetryRecorder.LandingFlagBits.ShouldTakeOff;

				RecordLandingTransitionAndSample(dt, player.Position, player.Rotation, inFlight, isDiving, needsLanding, landingFlags, speed3D);

				if (shouldTakeOff) //Only do this bit if on a flying path
				{
					// walk->fly transition (TODO: reconsider?)
					if (Service.Condition[ConditionFlag.Mounted])
						ExecuteJump(); // Spam jump to take off
					else
					{
						_movement.Enabled = false; // Don't move, since it'll just run on the spot
						return;
					}
				}

				bool wasCamEnabled = _camera.Enabled;
				_camera.Enabled = Service.Config.AlignCameraToMovement;
				var camLookTarget = Organic.OrganicSteering.SampleCameraLookTarget(player.Position, Waypoints, isAerial ? 12.0f : 6.5f);
				_camera.SpeedH = (isAerial ? 160 : 145).Degrees();
				_camera.SpeedV = (isAerial ? 90 : 75).Degrees();
				if (FlatDist(player.Position, camLookTarget) >= 1.25f && !(Waypoints.Count == 1 && FlatDist(player.Position, Waypoints[0].Position) < 1.5f))
					_camera.DesiredAzimuth = Angle.FromDirectionXZ(camLookTarget - player.Position) + 180.Degrees();
				else if (!wasCamEnabled && _movement.TryGetCameraDirH(out var curCamH))
					_camera.DesiredAzimuth = curCamH.Radians();
				_camera.DesiredAltitude = Service.Config.AlignCameraHeight.Degrees();
			}
		}
	}

	private bool TryFindHoverFloorTarget(Vector3 finalPos, out Vector3 floorPos, out float hoverOffset)
	{
		floorPos = default;
		hoverOffset = 0f;
		if (_manager.Query is not { } query)
			return false;

		var nearest = query.FindNearestPointOnMesh(finalPos, halfExtentXZ: 1.5f, halfExtentY: 3.5f, allowUnreachable: true);
		if (!nearest.HasValue)
			return false;

		float dy = finalPos.Y - nearest.Value.Y;
		if (FlatDist(finalPos, nearest.Value) > 1.5f || dy is <= 1.75f or > 3.5f)
			return false;

		floorPos = nearest.Value;
		hoverOffset = dy;
		return true;
	}

	private bool TrySpliceFlightToWaypoint(int targetIdx, Vector3 playerPos, Vector3 oldTarget, Vector3 newWaypointPos, float floorY, Navmesh.AreaId targetArea, VoxelMap? volume)
	{
		if (targetIdx < 0 || targetIdx >= Waypoints.Count)
			return false;

		int keepIdx = -1;
		for (int k = targetIdx - 1; k >= 0; --k)
		{
			if (Waypoints[k].Type != Navmesh.AreaId.Default || FlatDist(Waypoints[k].Position, oldTarget) > 6.5f)
			{
				keepIdx = k;
				break;
			}
		}

		var approachAnchor = keepIdx >= 0 ? Waypoints[keepIdx].Position : playerPos;
		var newLift = new Vector3(newWaypointPos.X, MathF.Max(newWaypointPos.Y, floorY + 1.0f), newWaypointPos.Z);
		var flarePos = new Vector3(newWaypointPos.X, MathF.Max(newWaypointPos.Y, floorY + 2.0f), newWaypointPos.Z);
		var highFlare = new Vector3(newWaypointPos.X, Math.Clamp(MathF.Max(approachAnchor.Y, floorY + 4.0f), floorY + 3.5f, floorY + 8.0f), newWaypointPos.Z);
		var oldHover = new Vector3(oldTarget.X, MathF.Max(oldTarget.Y, floorY) + 2.5f, oldTarget.Z);

		void SpliceRange(params Vector3[] intermediate)
		{
			int removeStart = keepIdx + 1;
			int removeCount = targetIdx - removeStart;
			if (removeCount > 0)
			{
				Waypoints.RemoveRange(removeStart, removeCount);
				targetIdx -= removeCount;
			}
			for (int i = 0; i < intermediate.Length; ++i)
			{
				Waypoints.Insert(targetIdx, new Waypoint(intermediate[i]));
				targetIdx++;
			}
			Waypoints[targetIdx] = new Waypoint(newWaypointPos, targetArea);
		}

		if (volume == null || VoxelSearch.FlightLineOfSight(volume, approachAnchor, newLift))
		{
			SpliceRange();
			return true;
		}
		if (VoxelSearch.FlightLineOfSight(volume, approachAnchor, flarePos) && VoxelSearch.FlightLineOfSight(volume, flarePos, newLift))
		{
			SpliceRange(flarePos);
			return true;
		}
		if (VoxelSearch.FlightLineOfSight(volume, approachAnchor, highFlare) && VoxelSearch.FlightLineOfSight(volume, highFlare, newLift))
		{
			SpliceRange(highFlare);
			return true;
		}
		if (VoxelSearch.FlightLineOfSight(volume, approachAnchor, oldHover) && VoxelSearch.FlightLineOfSight(volume, oldHover, flarePos) && VoxelSearch.FlightLineOfSight(volume, flarePos, newLift))
		{
			SpliceRange(oldHover, flarePos);
			return true;
		}
		if (targetIdx >= 1 && VoxelSearch.FlightLineOfSight(volume, Waypoints[targetIdx - 1].Position, newLift))
		{
			Waypoints[targetIdx] = new Waypoint(newWaypointPos, targetArea);
			return true;
		}
		if (targetIdx >= 1 && VoxelSearch.FlightLineOfSight(volume, Waypoints[targetIdx - 1].Position, flarePos) && VoxelSearch.FlightLineOfSight(volume, flarePos, newLift))
		{
			Waypoints.Insert(targetIdx, new Waypoint(flarePos));
			Waypoints[targetIdx + 1] = new Waypoint(newWaypointPos, targetArea);
			return true;
		}

		return false;
	}

	private bool TryRelocateLandingTransitionPad(Vector3 playerPos, int landingTransitionIdx, in Organic.OrganicConfigSnapshot cfg)
	{
		if (_arrivalRelocationCooldown > 0f || _arrivalRelocationCount >= 2
			|| landingTransitionIdx < 0 || landingTransitionIdx >= Waypoints.Count - 1
			|| _steeringNavQuery == null)
			return false;

		var oldPad = Waypoints[landingTransitionIdx].Position;
		float distToPadXZ = FlatDist(playerPos, oldPad);
		if (distToPadXZ < 1.5f || distToPadXZ > 45.0f)
			return false;

		if (!Gpu.DynamicEntityCostField.TryCaptureArrivalCrowd(oldPad, cfg.AvoidPlayersAtGatheringNodes, cfg.AvoidPlayersAtInteractables, _crowdPlayerScratch, out _)
			|| _crowdPlayerScratch.Count == 0)
			return false;

		var volume = _manager.Navmesh?.Volume;
		bool isMounted = Service.Condition[ConditionFlag.Mounted];
		var padAnchor = new ArrivalAnchorInfo(oldPad, 0f, ArrivalAnchorKind.DestinationSpot);
		if (!Organic.ArrivalDispersion.TryFindUnoccupiedArrivalSpot(
			_steeringNavQuery,
			_steeringNavFilter,
			volume,
			_manager.Navmesh?.Esdf,
			playerPos,
			oldPad,
			oldPad,
			range: 0f,
			cfg,
			padAnchor,
			System.Runtime.InteropServices.CollectionsMarshal.AsSpan(_crowdPlayerScratch),
			Random.Shared,
			requireFlightLandingClearance: true,
			alreadyRelocated: _arrivalRelocationCount > 0,
			out var newPad,
			out float clearBefore,
			out float clearAfter,
			crowdRetryLevel: _crowdRetryLevel,
			isMounted: isMounted))
			return false;

		var finalPos = Waypoints[^1].Position;
		var finalArea = Waypoints[^1].Type;
		_steeringNavQuery.FindNearestPoly(newPad.SystemToRecast(), new(1.0f, 2.5f, 1.0f), _steeringNavFilter, out long startRef, out var startRc, out _);
		_steeringNavQuery.FindNearestPoly(finalPos.SystemToRecast(), new(1.0f, 2.5f, 1.0f), _steeringNavFilter, out long endRef, out var endRc, out _);
		if (startRef == 0 || endRef == 0)
			return false;

		var polyPath = new List<long>(32);
		var fpStatus = _steeringNavQuery.FindPath(startRef, endRef, startRc, endRc, _steeringNavFilter, ref polyPath, new DtFindPathOption(DtDefaultQueryHeuristic.Default, 0, 0));
		if (!fpStatus.Succeeded() || polyPath.Count == 0 || polyPath[^1] != endRef || polyPath.Count > 32)
			return false;

		var straightPath = new List<DtStraightPath>(32);
		var spStatus = _steeringNavQuery.FindStraightPath(startRc, endRc, polyPath, ref straightPath, 32, 0);
		if (!spStatus.Succeeded() || straightPath.Count == 0)
			return false;

		var newTail = new List<Waypoint>(straightPath.Count + 1);
		float totalLen = 0f;
		var prevPt = newPad;
		for (int i = 0; i < straightPath.Count; ++i)
		{
			var pt = straightPath[i].pos.RecastToSystem();
			if (i == 0 && FlatDist(pt, newPad) < 0.25f)
				continue;
			totalLen += FlatDist(prevPt, pt);
			prevPt = pt;
			newTail.Add(new Waypoint(pt));
		}
		if (newTail.Count == 0 || Vector3.DistanceSquared(newTail[^1].Position, finalPos) > 0.04f)
		{
			totalLen += FlatDist(prevPt, finalPos);
			newTail.Add(new Waypoint(finalPos, finalArea));
		}
		else
		{
			newTail[^1] = new Waypoint(newTail[^1].Position, finalArea);
		}
		if (totalLen > 35.0f)
			return false;

		// Validate flight splice atomically on a snapshot before committing to Waypoints
		var backup = new List<Waypoint>(Waypoints);
		if (!TrySpliceFlightToWaypoint(landingTransitionIdx, playerPos, oldPad, newPad, newPad.Y, Navmesh.AreaId.LandingTransition, volume))
		{
			Waypoints = backup;
			return false;
		}

		int newTransIdx = FindLandingTransitionIndex();
		if (newTransIdx < 0)
		{
			Waypoints = backup;
			return false;
		}

		int removeAfter = newTransIdx + 1;
		if (removeAfter < Waypoints.Count)
			Waypoints.RemoveRange(removeAfter, Waypoints.Count - removeAfter);
		Waypoints.AddRange(newTail);

		_arrivalRelocationCount++;
		_arrivalRelocationCooldown = 1.5f;
		_cachedLandingTargetPos = null;
		_cachedLandingTargetIsGround = false;
		_cachedLandingFloorPos = null;
		_earlyTouchdownCommitted = false;
		_committedEarlyFloorY = 0f;

		Service.Telemetry.RecordEvent("follow.landing_pad_relocate", new()
		{
			["pos"] = PathTelemetryRecorder.V3(playerPos),
			["oldPad"] = PathTelemetryRecorder.V3(oldPad),
			["newPad"] = PathTelemetryRecorder.V3(newPad),
			["finalPos"] = PathTelemetryRecorder.V3(finalPos),
			["otherPlayers"] = _crowdPlayerScratch.Count,
			["clearanceBefore"] = PathTelemetryRecorder.R3(clearBefore),
			["clearanceAfter"] = PathTelemetryRecorder.R3(clearAfter),
			["relocationCount"] = _arrivalRelocationCount,
		});
		return true;
	}

	private bool TryRelocateArrivalTarget(Vector3 playerPos, bool inFlight, bool isDiving, bool needsLanding, Vector3? landingFloorPos, int landingTransitionIdx, in Organic.OrganicConfigSnapshot cfg)
	{
		if (!cfg.EnableOrganicMovement || (!cfg.AvoidPlayersAtGatheringNodes && !cfg.AvoidPlayersAtInteractables)
			|| _crowdRetryLevel >= 2
			|| isDiving
			|| _steeringNavQuery == null || Waypoints.Count == 0
			|| _landingStallSec > 0f)
			return false;

		if (landingTransitionIdx >= 0)
			return TryRelocateLandingTransitionPad(playerPos, landingTransitionIdx, cfg);

		bool isHoverTarget = false;
		Vector3 hoverFloorPos = default;
		float? floorRefY;
		if (!needsLanding)
		{
			if (IgnoreDeltaY || !TryFindHoverFloorTarget(Waypoints[^1].Position, out hoverFloorPos, out _))
				return false;
			isHoverTarget = true;
			floorRefY = hoverFloorPos.Y;
		}
		else
		{
			floorRefY = landingFloorPos?.Y ?? Waypoints[^1].Position.Y;
		}

		var oldTarget = Waypoints[^1].Position;
		bool isFlightApproach = !IgnoreDeltaY || inFlight;
		float distToFinalXZ = FlatDist(playerPos, oldTarget);
		float minDistXZ = isFlightApproach
			? ((inFlight && (!floorRefY.HasValue || playerPos.Y > floorRefY.Value + 0.8f)) ? 0.65f : 2.2f)
			: 0.50f;
		if (distToFinalXZ < minDistXZ || distToFinalXZ > 45.0f)
			return false;

		var origDest = _originalFinalDestination ?? oldTarget;
		var crowdQueryDest = isHoverTarget ? new Vector3(origDest.X, hoverFloorPos.Y, origDest.Z) : origDest;
		var crowdCurrentTarget = isHoverTarget ? new Vector3(oldTarget.X, hoverFloorPos.Y, oldTarget.Z) : oldTarget;
		if (!Gpu.DynamicEntityCostField.TryCaptureArrivalCrowd(crowdQueryDest, cfg.AvoidPlayersAtGatheringNodes, cfg.AvoidPlayersAtInteractables, _crowdPlayerScratch, out var anchor))
			return false;

		var volume = _manager.Navmesh?.Volume;
		bool isMounted = Service.Condition[ConditionFlag.Mounted];
		bool isProactive = false;
		Vector3 newTarget;
		float clearBefore = 0f;
		float clearAfter = 0f;

		if (_crowdPlayerScratch.Count > 0)
		{
			if (_arrivalRelocationCooldown > 0f || _arrivalRelocationCount >= 2)
				return false;

			if (!Organic.ArrivalDispersion.TryFindUnoccupiedArrivalSpot(
				_steeringNavQuery,
				_steeringNavFilter,
				volume,
				_manager.Navmesh?.Esdf,
				playerPos,
				crowdQueryDest,
				crowdCurrentTarget,
				_originalDestRange,
				cfg,
				anchor,
				System.Runtime.InteropServices.CollectionsMarshal.AsSpan(_crowdPlayerScratch),
				Random.Shared,
				requireFlightLandingClearance: isFlightApproach,
				alreadyRelocated: _arrivalRelocationCount > 0,
				out newTarget,
				out clearBefore,
				out clearAfter,
				crowdRetryLevel: _crowdRetryLevel,
				isMounted: isMounted))
				return false;
		}
		else
		{
			float minProactiveDist = isFlightApproach ? 4.5f : 2.5f;
			bool allowAnchorProactive = FlatDist(crowdQueryDest, anchor.Position) <= 1.0f
				|| (_crowdRetryLevel == 0
					&& anchor.Kind is ArrivalAnchorKind.InteractableNpc or ArrivalAnchorKind.InteractableObject
					&& FlatDist(crowdQueryDest, anchor.Position) <= 4.0f);
			if (_proactiveAnchorDispersed || _wasCrowdRelocatedOnPath || _arrivalRelocationCount != 0
				|| anchor.Kind == ArrivalAnchorKind.DestinationSpot
				|| !cfg.EnableArrivalDispersion || cfg.RandomnessMultiplier <= 0.01f
				|| !cfg.ShouldAvoidPlayersAt(anchor.Kind)
				|| _originalDestRange > 0f
				|| !allowAnchorProactive
				|| FlatDist(oldTarget, origDest) >= 0.45f
				|| distToFinalXZ < minProactiveDist || distToFinalXZ > 38.0f)
				return false;

			if (!Organic.ArrivalDispersion.TrySampleAnchorArrivalSpot(
				_steeringNavQuery,
				_steeringNavFilter,
				volume,
				_manager.Navmesh?.Esdf,
				playerPos,
				crowdQueryDest,
				_originalDestRange,
				cfg,
				anchor,
				ReadOnlySpan<Vector3>.Empty,
				Random.Shared,
				requireFlightLandingClearance: isFlightApproach,
				out newTarget,
				crowdRetryLevel: _crowdRetryLevel,
				isMounted: isMounted))
				return false;

			isProactive = true;
		}

		var targetWaypointPos = isHoverTarget
			? Organic.ArrivalDispersion.ResolveHoverTarget(origDest, newTarget, hoverFloorPos.Y, volume)
			: newTarget;
		var finalArea = Waypoints[^1].Type;
		bool applied = false;

		if (isFlightApproach)
		{
			applied = TrySpliceFlightToWaypoint(Waypoints.Count - 1, playerPos, oldTarget, targetWaypointPos, newTarget.Y, finalArea, volume);
		}
		else
		{
			bool hasSpecialIntermediate = false;
			bool allNearTarget = true;
			for (int k = 0; k < Waypoints.Count - 1; ++k)
			{
				if (Waypoints[k].Type != Navmesh.AreaId.Default)
					hasSpecialIntermediate = true;
				if (FlatDist(Waypoints[k].Position, oldTarget) > 6.5f)
					allNearTarget = false;
			}

			int keepIdx = -1;
			for (int k = Waypoints.Count - 2; k >= 0; --k)
			{
				if (Waypoints[k].Type != Navmesh.AreaId.Default || FlatDist(Waypoints[k].Position, oldTarget) > 6.5f)
				{
					keepIdx = k;
					break;
				}
			}

			if (!hasSpecialIntermediate && HasClearGroundLosToNext(playerPos, targetWaypointPos) && (Waypoints.Count == 1 || allNearTarget))
			{
				Waypoints.Clear();
				Waypoints.Add(new Waypoint(targetWaypointPos, finalArea));
				applied = true;
			}
			else if (keepIdx >= 0 && HasClearGroundLosToNext(Waypoints[keepIdx].Position, targetWaypointPos))
			{
				int removeStart = keepIdx + 1;
				int removeCount = Waypoints.Count - 1 - removeStart;
				if (removeCount > 0)
					Waypoints.RemoveRange(removeStart, removeCount);
				Waypoints[^1] = new Waypoint(targetWaypointPos, finalArea);
				applied = true;
			}
			else if (!hasSpecialIntermediate && distToFinalXZ <= 14.0f && TryBuildGroundDetourWaypoints(playerPos, targetWaypointPos, finalArea))
			{
				applied = true;
			}
			else if (keepIdx >= 0 && FlatDist(Waypoints[keepIdx].Position, targetWaypointPos) <= 14.0f && TryBuildGroundDetourFromWaypoint(keepIdx, targetWaypointPos, finalArea))
			{
				applied = true;
			}
			else if (Waypoints.Count >= 2 && HasClearGroundLosToNext(Waypoints[^2].Position, targetWaypointPos))
			{
				Waypoints[^1] = new Waypoint(targetWaypointPos, finalArea);
				applied = true;
			}
		}

		if (!applied)
			return false;

		if (isProactive)
		{
			_proactiveAnchorDispersed = true;
			_arrivalRelocationCooldown = 0f;
			_wasCrowdRelocatedOnPath = true;
			_manager.RecordCrowdRelocation(origDest, targetWaypointPos);
		}
		else
		{
			_arrivalRelocationCount++;
			_arrivalRelocationCooldown = 1.5f;
			_wasCrowdRelocatedOnPath = true;
			_manager.RecordCrowdRelocation(origDest, targetWaypointPos);
		}
		_cachedLandingTargetPos = null;
		_cachedLandingTargetIsGround = false;
		_cachedLandingFloorPos = null;
		_earlyTouchdownCommitted = false;
		_committedEarlyFloorY = 0f;
		EvaluateFinalLandingTarget(Waypoints[^1].Position, out _);

		if (isProactive)
		{
			Service.Telemetry.RecordEvent("follow.arrival_disperse", new()
			{
				["anchorKind"] = anchor.Kind.ToString(),
				["pos"] = PathTelemetryRecorder.V3(playerPos),
				["anchor"] = PathTelemetryRecorder.V3(anchor.Position),
				["anchorRadius"] = PathTelemetryRecorder.R3(anchor.HitboxRadius),
				["oldTarget"] = PathTelemetryRecorder.V3(oldTarget),
				["newTarget"] = PathTelemetryRecorder.V3(targetWaypointPos),
				["isFlight"] = isFlightApproach,
				["isHover"] = isHoverTarget,
				["crowdRetryLevel"] = _crowdRetryLevel,
			});
		}
		else
		{
			Service.Telemetry.RecordEvent("follow.arrival_relocate", new()
			{
				["anchorKind"] = anchor.Kind.ToString(),
				["pos"] = PathTelemetryRecorder.V3(playerPos),
				["anchor"] = PathTelemetryRecorder.V3(anchor.Position),
				["anchorRadius"] = PathTelemetryRecorder.R3(anchor.HitboxRadius),
				["oldTarget"] = PathTelemetryRecorder.V3(oldTarget),
				["newTarget"] = PathTelemetryRecorder.V3(targetWaypointPos),
				["otherPlayers"] = _crowdPlayerScratch.Count,
				["clearanceBefore"] = PathTelemetryRecorder.R3(clearBefore),
				["clearanceAfter"] = PathTelemetryRecorder.R3(clearAfter),
				["isFlight"] = isFlightApproach,
				["isHover"] = isHoverTarget,
				["relocationCount"] = _arrivalRelocationCount,
				["crowdRetryLevel"] = _crowdRetryLevel,
			});
		}
		return true;
	}

	private bool TryBuildGroundDetourWaypoints(Vector3 playerPos, Vector3 newTarget, Navmesh.AreaId finalArea)
	{
		if (_steeringNavQuery == null)
			return false;

		_steeringNavQuery.FindNearestPoly(playerPos.SystemToRecast(), new(1.0f, 2.5f, 1.0f), _steeringNavFilter, out long startRef, out var startRc, out _);
		_steeringNavQuery.FindNearestPoly(newTarget.SystemToRecast(), new(1.0f, 2.5f, 1.0f), _steeringNavFilter, out long endRef, out var endRc, out _);
		if (startRef == 0 || endRef == 0)
			return false;

		var polyPath = new List<long>(32);
		var fpStatus = _steeringNavQuery.FindPath(startRef, endRef, startRc, endRc, _steeringNavFilter, ref polyPath, new DtFindPathOption(DtDefaultQueryHeuristic.Default, 0, 0));
		if (!fpStatus.Succeeded() || polyPath.Count == 0 || polyPath[^1] != endRef)
			return false;

		var straightPath = new List<DtStraightPath>(32);
		var spStatus = _steeringNavQuery.FindStraightPath(startRc, endRc, polyPath, ref straightPath, 32, 0);
		if (!spStatus.Succeeded() || straightPath.Count == 0)
			return false;

		Waypoints.Clear();
		for (int i = 0; i < straightPath.Count; ++i)
		{
			var pt = straightPath[i].pos.RecastToSystem();
			if (i == 0 && FlatDist(pt, playerPos) < 0.25f)
				continue;
			Waypoints.Add(new Waypoint(pt));
		}
		if (Waypoints.Count == 0 || Vector3.DistanceSquared(Waypoints[^1].Position, newTarget) > 0.04f)
			Waypoints.Add(new Waypoint(newTarget, finalArea));
		else
			Waypoints[^1] = new Waypoint(newTarget, finalArea);
		return true;
	}

	private bool TryBuildGroundDetourFromWaypoint(int keepIdx, Vector3 newTarget, Navmesh.AreaId finalArea)
	{
		if (_steeringNavQuery == null || keepIdx < 0 || keepIdx >= Waypoints.Count)
			return false;

		var anchorPos = Waypoints[keepIdx].Position;
		_steeringNavQuery.FindNearestPoly(anchorPos.SystemToRecast(), new(1.0f, 2.5f, 1.0f), _steeringNavFilter, out long startRef, out var startRc, out _);
		_steeringNavQuery.FindNearestPoly(newTarget.SystemToRecast(), new(1.0f, 2.5f, 1.0f), _steeringNavFilter, out long endRef, out var endRc, out _);
		if (startRef == 0 || endRef == 0)
			return false;

		var polyPath = new List<long>(32);
		var fpStatus = _steeringNavQuery.FindPath(startRef, endRef, startRc, endRc, _steeringNavFilter, ref polyPath, new DtFindPathOption(DtDefaultQueryHeuristic.Default, 0, 0));
		if (!fpStatus.Succeeded() || polyPath.Count == 0 || polyPath[^1] != endRef)
			return false;

		var straightPath = new List<DtStraightPath>(32);
		var spStatus = _steeringNavQuery.FindStraightPath(startRc, endRc, polyPath, ref straightPath, 32, 0);
		if (!spStatus.Succeeded() || straightPath.Count == 0)
			return false;

		int removeStart = keepIdx + 1;
		int removeCount = Waypoints.Count - removeStart;
		if (removeCount > 0)
			Waypoints.RemoveRange(removeStart, removeCount);

		for (int i = 0; i < straightPath.Count; ++i)
		{
			var pt = straightPath[i].pos.RecastToSystem();
			if (i == 0 && FlatDist(pt, anchorPos) < 0.25f)
				continue;
			Waypoints.Add(new Waypoint(pt));
		}
		if (Waypoints.Count == removeStart || Vector3.DistanceSquared(Waypoints[^1].Position, newTarget) > 0.04f)
			Waypoints.Add(new Waypoint(newTarget, finalArea));
		else
			Waypoints[^1] = new Waypoint(newTarget, finalArea);
		return true;
	}

	private void TryArmPostFlightLandingTouchdown(Vector3 playerPos)
	{
		if (_manager.Navmesh?.Volume == null || _manager.Query == null)
			return;
		if (!Service.Condition[ConditionFlag.Mounted] || !Service.Condition[ConditionFlag.InFlight] || Service.Condition[ConditionFlag.Diving])
			return;
		if (Service.Condition.Any(ConditionFlag.Jumping, ConditionFlag.Jumping61))
			return;

		var floor = _manager.Query.FindNearestPointOnMesh(playerPos, halfExtentXZ: 1.5f, halfExtentY: 4.0f, allowUnreachable: true);
		if (!floor.HasValue || FlatDist(playerPos, floor.Value) > 1.5f)
			return;

		float agl = playerPos.Y - floor.Value.Y;
		if (agl is < 0.05f or > 3.0f)
			return;

		_accidentalFlightLandSec = 1.5f;
		_postGroundStopFloor = floor.Value;
		_postGroundStopOrigin = playerPos;
		_telemetryPostPathSec = MathF.Max(_telemetryPostPathSec, 2.5f);
		Service.Telemetry.RecordEvent("follow.early_stop_touchdown", new()
		{
			["pos"] = PathTelemetryRecorder.V3(playerPos),
			["floorPos"] = PathTelemetryRecorder.V3(floor.Value),
			["agl"] = PathTelemetryRecorder.R3(agl),
		});
	}

	private void TryArmPostGroundStopAirborneWatch(Vector3 playerPos)
	{
		if (_manager.Navmesh?.Volume == null || _manager.Query == null)
			return;
		if (!Service.Condition[ConditionFlag.Mounted] || Service.Condition[ConditionFlag.Diving])
			return;
		if (Service.Condition.Any(ConditionFlag.Jumping, ConditionFlag.Jumping61))
			return;

		var floor = _manager.Query.FindNearestPointOnMesh(playerPos, halfExtentXZ: 1.5f, halfExtentY: 8.0f, allowUnreachable: true);
		if (!floor.HasValue || FlatDist(playerPos, floor.Value) > 1.5f)
			return;

		float agl = playerPos.Y - floor.Value.Y;
		if (Service.Condition[ConditionFlag.InFlight] && agl is >= 0.15f and <= 6.0f)
		{
			_accidentalFlightLandSec = 1.5f;
			_postGroundStopFloor = floor.Value;
			_postGroundStopOrigin = playerPos;
			_telemetryPostPathSec = MathF.Max(_telemetryPostPathSec, 2.5f);
			Service.Telemetry.RecordEvent("follow.accidental_flight_touchdown", new()
			{
				["pos"] = PathTelemetryRecorder.V3(playerPos),
				["floorPos"] = PathTelemetryRecorder.V3(floor.Value),
				["stopOrigin"] = PathTelemetryRecorder.V3(playerPos),
				["immediate"] = true,
			});
		}
		else if (!Service.Condition[ConditionFlag.InFlight] && agl is >= 0.35f and <= 6.0f)
		{
			_postGroundStopWatchSec = 1.0f;
			_postGroundStopOrigin = playerPos;
			_postGroundStopFloor = floor.Value;
			_telemetryPostPathSec = MathF.Max(_telemetryPostPathSec, 2.5f);
		}
	}

	private bool UpdateAccidentalFlightRecovery(float dt, Vector3 playerPos, bool inFlight, bool isDiving, bool isJumping)
	{
		bool mounted = Service.Condition[ConditionFlag.Mounted];
		if (_accidentalFlightLandSec > 0f)
		{
			_accidentalFlightLandSec = MathF.Max(0f, _accidentalFlightLandSec - dt);
			if (!inFlight || !mounted || isDiving || _movement.UserInput || _accidentalFlightLandSec <= 0f)
			{
				_accidentalFlightLandSec = 0f;
				return false;
			}

			var touchPos = _manager.Query?.FindNearestPointOnMesh(playerPos, halfExtentXZ: 1.5f, halfExtentY: 8.0f, allowUnreachable: true) ?? _postGroundStopFloor;
			_movement.Enabled = MovementAllowed;
			_movement.UseCustomWalkVector = false;
			_movement.DesiredPosition = new Vector3(touchPos.X, MathF.Min(touchPos.Y - 1.5f, playerPos.Y - 1.5f), touchPos.Z);
			return true;
		}

		if (_postGroundStopWatchSec > 0f)
		{
			_postGroundStopWatchSec = MathF.Max(0f, _postGroundStopWatchSec - dt);
			if (!mounted || isDiving || isJumping || FlatDist(playerPos, _postGroundStopOrigin) > 1.25f || playerPos.Y > _postGroundStopOrigin.Y + 0.30f)
			{
				_postGroundStopWatchSec = 0f;
				return false;
			}

			if (inFlight)
			{
				var touchPos = _manager.Query?.FindNearestPointOnMesh(playerPos, halfExtentXZ: 1.5f, halfExtentY: 8.0f, allowUnreachable: true) ?? _postGroundStopFloor;
				float agl = playerPos.Y - touchPos.Y;
				if (agl is >= 0.15f and <= 6.0f)
				{
					_postGroundStopWatchSec = 0f;
					_accidentalFlightLandSec = 1.5f;
					_postGroundStopFloor = touchPos;
					_telemetryPostPathSec = MathF.Max(_telemetryPostPathSec, 2.5f);
					Service.Telemetry.RecordEvent("follow.accidental_flight_touchdown", new()
					{
						["pos"] = PathTelemetryRecorder.V3(playerPos),
						["floorPos"] = PathTelemetryRecorder.V3(touchPos),
						["stopOrigin"] = PathTelemetryRecorder.V3(_postGroundStopOrigin),
						["immediate"] = false,
					});
					_movement.Enabled = MovementAllowed;
					_movement.UseCustomWalkVector = false;
					_movement.DesiredPosition = new Vector3(touchPos.X, MathF.Min(touchPos.Y - 1.5f, playerPos.Y - 1.5f), touchPos.Z);
					return true;
				}
				_postGroundStopWatchSec = 0f;
			}
		}

		return false;
	}

	private void ResetLandingState()
	{
		_cachedLandingTargetPos = null;
		_cachedLandingTargetIsGround = false;
		_cachedLandingFloorPos = null;
		_landingStallSec = 0f;
		_landingLowestY = float.PositiveInfinity;
		_wasInFlightOnPath = false;
		_touchedDownForFinalLanding = false;
		_earlyTouchdownCommitted = false;
		_committedEarlyFloorY = 0f;
	}

	private static bool HasClearFlightLosToNext(VoxelMap? volume, Vector3 from, Vector3 to)
	{
		if (volume == null)
			return true;

		var playerLeaf = volume.FindLeafVoxel(from);
		if (playerLeaf.voxel == VoxelMap.InvalidVoxel || !playerLeaf.empty)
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

	private bool HasClearGroundLosToNext(Vector3 from, Vector3 to, bool isJumping = false)
	{
		if (_steeringNavQuery == null)
			return false;

		float searchHalfY = isJumping ? 2.5f : 1.5f;
		_steeringNavQuery.FindNearestPoly(from.SystemToRecast(), new(0.8f, searchHalfY, 0.8f), _steeringNavFilter, out long startRef, out var nearestRc, out _);
		if (startRef == 0)
			return false;

		var nearestSys = nearestRc.RecastToSystem();
		float heightAbovePoly = from.Y - nearestSys.Y;
		if (FlatDist(from, nearestSys) > 0.55f || heightAbovePoly < -0.65f || heightAbovePoly > (isJumping ? 2.4f : 1.0f))
			return false;

		_landingRaycastScratch.Clear();
		var hit = new DtRaycastHit { path = _landingRaycastScratch };
		var toRc = to.SystemToRecast();
		var status = _steeringNavQuery.Raycast(startRef, nearestRc, toRc, _steeringNavFilter, 0, ref hit, 0);
		if (!status.Succeeded() || hit.t < 0.999f)
			return false;

		if (_landingRaycastScratch.Count > 0 && _steeringNavQuery.GetPolyHeight(_landingRaycastScratch[^1], toRc, out float endY).Succeeded())
		{
			if (MathF.Abs(endY - to.Y) > 0.75f)
				return false;
		}

		return true;
	}

	private static float FlatDist(Vector3 a, Vector3 b)
	{
		float dx = a.X - b.X;
		float dz = a.Z - b.Z;
		return MathF.Sqrt(dx * dx + dz * dz);
	}

	private bool EvaluateFinalLandingTarget(Vector3 finalPos, out Vector3? floorPos)
	{
		if (_cachedLandingTargetPos != finalPos)
		{
			_cachedLandingTargetPos = finalPos;
			_cachedLandingTargetIsGround = false;
			_cachedLandingFloorPos = null;

			if (_manager.Query is { } query)
			{
				var nearest = query.FindNearestPointOnMesh(finalPos, halfExtentXZ: 1.5f, halfExtentY: 1.75f, allowUnreachable: true);
				if (nearest.HasValue)
				{
					float dx = finalPos.X - nearest.Value.X;
					float dz = finalPos.Z - nearest.Value.Z;
					float dy = finalPos.Y - nearest.Value.Y;
					if (dx * dx + dz * dz <= 1.5f * 1.5f && dy is >= -0.75f and <= 1.75f)
					{
						_cachedLandingTargetIsGround = true;
						_cachedLandingFloorPos = nearest.Value;
					}
				}
			}
		}

		floorPos = _cachedLandingFloorPos;
		return IgnoreDeltaY || _cachedLandingTargetIsGround;
	}

	private int FindLandingTransitionIndex()
	{
		for (int i = 0; i < Waypoints.Count; ++i)
		{
			if (Waypoints[i].Type == Navmesh.AreaId.LandingTransition)
				return i;
		}
		return -1;
	}

	private int FindPortalTransitionIndex()
	{
		for (int i = 0; i < Waypoints.Count; ++i)
		{
			if (Waypoints[i].Type == Navmesh.AreaId.PortalTransition)
				return i;
		}
		return -1;
	}

	private bool AreWaypointsNearTargetUpTo(int endIndex, Vector3 targetPos)
	{
		if (Waypoints.Count == 0 || endIndex < 0 || endIndex >= Waypoints.Count)
			return false;

		float prevDist = float.MaxValue;
		for (int i = 0; i <= endIndex; ++i)
		{
			var wp = Waypoints[i];
			bool validType = wp.Type == Navmesh.AreaId.Default || (i == endIndex && wp.Type == Navmesh.AreaId.LandingTransition);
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

	private bool AreAllRemainingWaypointsNearFinalDefault(Vector3 finalPos)
		=> AreWaypointsNearTargetUpTo(Waypoints.Count - 1, finalPos);

	private unsafe bool TryFindSafeEarlyTouchdownFloor(Vector3 playerPos, Vector3 finalPos, Vector3? landingFloorPos, out Vector3 floorPt)
	{
		floorPt = default;
		if (_steeringNavQuery == null)
			return false;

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
		var filter = _steeringNavFilter;
		_steeringNavQuery.FindNearestPoly(probePos.SystemToRecast(), halfExt, filter, out var polyRef, out var nearestRc, out var isOverPoly);
		if (polyRef == 0 || !isOverPoly)
		{
			filter = _defaultNavFilter;
			_steeringNavQuery.FindNearestPoly(probePos.SystemToRecast(), halfExt, filter, out polyRef, out nearestRc, out isOverPoly);
		}
		if (polyRef == 0 || !isOverPoly)
			return false;

		floorPt = nearestRc.RecastToSystem();
		float heightAboveFloor = playerPos.Y - floorPt.Y;
		if (heightAboveFloor < -0.5f || heightAboveFloor > 10.0f)
			return false;
		if (MathF.Abs(floorPt.Y - navTargetPos.Y) > 3.5f)
			return false;

		_landingRaycastScratch.Clear();
		var hit = new DtRaycastHit { path = _landingRaycastScratch };
		var finalRc = navTargetPos.SystemToRecast();
		var status = _steeringNavQuery.Raycast(polyRef, floorPt.SystemToRecast(), finalRc, filter, 0, ref hit, 0);
		if (!status.Succeeded())
			return false;

		if (hit.t < 0.999f)
		{
			// Allow touching down on flat open ground right in front of a vendor counter or small prop
			// when the unobstructed ground corridor already reaches within close interaction range
			var hitPos = Vector3.Lerp(floorPt, navTargetPos, Math.Clamp(hit.t, 0f, 1f));
			float maxRemainDist = DestinationTolerance >= 2.5f ? 2.5f : 2.0f;
			if (FlatDist(hitPos, finalPos) > maxRemainDist || MathF.Abs(floorPt.Y - navTargetPos.Y) > 1.5f)
				return false;
		}
		else if (_landingRaycastScratch.Count > 0 && _steeringNavQuery.GetPolyHeight(_landingRaycastScratch[^1], finalRc, out float endY).Succeeded())
		{
			if (MathF.Abs(endY - navTargetPos.Y) > 1.25f)
				return false;
		}

		if (FlatDist(playerPos, floorPt) > 0.35f)
		{
			var underProbe = new Vector3(playerPos.X, MathF.Min(playerPos.Y, floorPt.Y), playerPos.Z);
			_steeringNavQuery.FindNearestPoly(underProbe.SystemToRecast(), new(0.6f, 12.0f, 0.6f), filter, out var underRef, out var underRc, out var underOver);
			if (underRef == 0 || !underOver || MathF.Abs(underRc.Y - floorPt.Y) > 2.5f)
				return false;

			_landingRaycastScratch.Clear();
			var underHit = new DtRaycastHit { path = _landingRaycastScratch };
			var underStatus = _steeringNavQuery.Raycast(underRef, underRc, floorPt.SystemToRecast(), filter, 0, ref underHit, 0);
			if (!underStatus.Succeeded() || underHit.t < 0.999f)
				return false;
		}

		var fwk = Framework.Instance();
		if (fwk != null && fwk->BGCollisionModule != null)
		{
			var downOrigin = new Vector3(floorPt.X, playerPos.Y + 0.25f, floorPt.Z);
			float downMaxDist = MathF.Max(0.5f, heightAboveFloor + 0.75f);
			if (BGCollisionModule.RaycastMaterialFilter(downOrigin, -Vector3.UnitY, out var downHit, downMaxDist))
			{
				float hitY = downOrigin.Y - downHit.Distance;
				if (hitY > floorPt.Y + 0.65f)
					return false;
			}

			var diveOrigin = new Vector3(playerPos.X, MathF.Max(playerPos.Y, floorPt.Y) + 0.30f, playerPos.Z);
			var diveAim = new Vector3(floorPt.X, floorPt.Y + 0.5f, floorPt.Z);
			var diveDelta = diveAim - diveOrigin;
			float diveDist = diveDelta.Length();
			float testDist = diveDist - 0.35f;
			if (testDist > 0.15f)
			{
				if (BGCollisionModule.RaycastMaterialFilter(diveOrigin, diveDelta / diveDist, out var diveHit, testDist))
				{
					if (diveHit.Distance < testDist)
						return false;
				}
			}

			var lowOrigin = new Vector3(playerPos.X, MathF.Max(floorPt.Y + 0.35f, playerPos.Y - 0.15f), playerPos.Z);
			var lowAim = new Vector3(floorPt.X, floorPt.Y + 0.35f, floorPt.Z);
			var lowDelta = lowAim - lowOrigin;
			float lowDist = lowDelta.Length();
			float lowTestDist = lowDist - 0.35f;
			if (lowTestDist > 0.15f)
			{
				if (BGCollisionModule.RaycastMaterialFilter(lowOrigin, lowDelta / lowDist, out var lowHit, lowTestDist))
				{
					if (lowHit.Distance < lowTestDist)
						return false;
				}
			}
		}

		return true;
	}

	private byte ApplyTouchdownDescent(Vector3 playerPos, bool needsLanding, bool inFlight, bool isDiving, bool landingTimedOut, Vector3? landingFloorPos, int landingTransitionIdx)
	{
		if (Waypoints.Count == 0 || !needsLanding || !inFlight || isDiving || landingTimedOut)
			return 0;

		int targetIdx = landingTransitionIdx >= 0 && landingTransitionIdx < Waypoints.Count ? landingTransitionIdx : Waypoints.Count - 1;
		var targetPos = Waypoints[targetIdx].Position;
		var touchXZ = landingTransitionIdx >= 0 ? targetPos : (landingFloorPos ?? targetPos);
		float horizDist = FlatDist(playerPos, targetPos);

		bool closeClear = playerPos.Y - targetPos.Y <= 6.0f
			|| HasClearVerticalDescentRay(_manager.Navmesh?.Volume, playerPos, new Vector3(touchXZ.X, touchXZ.Y + 2.2f, touchXZ.Z));
		if (horizDist <= 1.8f && AreWaypointsNearTargetUpTo(targetIdx, targetPos) && closeClear)
		{
			if (targetIdx > 0)
			{
				Waypoints.RemoveRange(0, targetIdx);
				targetIdx = 0;
			}

			bool stallNudge = landingTransitionIdx < 0 && _landingStallSec >= 0.45f && landingFloorPos.HasValue && FlatDist(targetPos, landingFloorPos.Value) > 0.1f;
			float targetY = MathF.Min(touchXZ.Y - 1.0f, playerPos.Y - 1.5f);
			_movement.DesiredPosition = new Vector3(touchXZ.X, targetY, touchXZ.Z);
			_movement.UseCustomWalkVector = false;
			byte flags = PathTelemetryRecorder.LandingFlagBits.CloseTouchdown;
			if (stallNudge)
				flags |= PathTelemetryRecorder.LandingFlagBits.StallNudge;
			return flags;
		}
		else if (horizDist <= 9.5f && AreWaypointsNearTargetUpTo(targetIdx, targetPos))
		{
			bool hasSafeEarlyFloor = TryFindSafeEarlyTouchdownFloor(playerPos, targetPos, landingFloorPos, out var earlyFloorPt);
			float earlyFloorY = hasSafeEarlyFloor ? earlyFloorPt.Y : _committedEarlyFloorY;
			bool canStartEarly = hasSafeEarlyFloor
				&& horizDist <= Math.Clamp(5.5f + MathF.Max(0f, playerPos.Y - earlyFloorY) * 1.35f, 5.8f, 9.5f);
			bool canContinueCommitted = _earlyTouchdownCommitted
				&& (hasSafeEarlyFloor || (playerPos.Y - _committedEarlyFloorY <= 2.5f && playerPos.Y >= _committedEarlyFloorY - 0.5f));

			if (canStartEarly || canContinueCommitted)
			{
				_earlyTouchdownCommitted = true;
				if (hasSafeEarlyFloor)
					_committedEarlyFloorY = earlyFloorPt.Y;

				if (targetIdx > 0)
				{
					Waypoints.RemoveRange(0, targetIdx);
					targetIdx = 0;
				}

				float diveSlope = horizDist <= 3.5f ? 2.4f : 1.85f;
				float diveDrop = MathF.Max(4.0f, horizDist * diveSlope);
				float targetY = MathF.Min(earlyFloorY - 1.5f, playerPos.Y - diveDrop);
				float aglEst = MathF.Max(0f, playerPos.Y - earlyFloorY);
				float horizPull = aglEst > MathF.Max(1.0f, horizDist * 0.52f)
					? Math.Clamp(horizDist / MathF.Max(aglEst * 1.65f, 1.0f), 0.30f, 1.0f)
					: 1.0f;
				float aimX = playerPos.X + (touchXZ.X - playerPos.X) * horizPull;
				float aimZ = playerPos.Z + (touchXZ.Z - playerPos.Z) * horizPull;
				_movement.DesiredPosition = new Vector3(aimX, targetY, aimZ);
				_movement.UseCustomWalkVector = false;
				return PathTelemetryRecorder.LandingFlagBits.EarlyTouchdown;
			}
		}

		if (IgnoreDeltaY && inFlight && !isDiving && !landingTimedOut)
		{
			var underFloor = _manager.Query?.FindNearestPointOnMesh(playerPos, halfExtentXZ: 1.0f, halfExtentY: 6.0f, allowUnreachable: true);
			if (underFloor.HasValue && FlatDist(playerPos, underFloor.Value) <= 1.0f && playerPos.Y - underFloor.Value.Y is >= 0.05f and <= 6.0f)
			{
				_movement.DesiredPosition = new Vector3(_movement.DesiredPosition.X, MathF.Min(_movement.DesiredPosition.Y, underFloor.Value.Y - 1.0f), _movement.DesiredPosition.Z);
				_movement.UseCustomWalkVector = false;
				return PathTelemetryRecorder.LandingFlagBits.EarlyTouchdown;
			}
		}

		return 0;
	}

	private void RecordLandingTransitionAndSample(float dt, Vector3 playerPos, float playerRot, bool inFlight, bool isDiving, bool needsLanding, byte landingFlags, float speed3D)
	{
		if (landingFlags != _lastTelemetryLandingFlags)
		{
			_lastTelemetryLandingFlags = landingFlags;
			Service.Telemetry.RecordEvent("follow.landing_state", new()
			{
				["pos"] = PathTelemetryRecorder.V3(playerPos),
				["finalPos"] = Waypoints.Count > 0 ? PathTelemetryRecorder.V3(Waypoints[^1].Position) : null,
				["landingFlags"] = landingFlags,
				["stallSec"] = PathTelemetryRecorder.R3(_landingStallSec),
				["inFlight"] = inFlight,
			});
		}

		RecordMotionSampleIfDue(dt, playerPos, playerRot, inFlight, isDiving, needsLanding, landingFlags, speed3D);
	}

	private void RecordMotionSampleIfDue(float dt, Vector3 playerPos, float playerRot, bool inFlight, bool isDiving, bool needsLanding, byte landingFlags, float speed3D)
	{
		_telemetrySampleAccum += dt;
		if (_telemetrySampleAccum < 0.066f)
			return;
		_telemetrySampleAccum = 0f;

		byte stateFlags = 0;
		if (Service.Condition[ConditionFlag.Mounted]) stateFlags |= PathTelemetryRecorder.StateFlagBits.Mounted;
		if (inFlight) stateFlags |= PathTelemetryRecorder.StateFlagBits.InFlight;
		if (isDiving) stateFlags |= PathTelemetryRecorder.StateFlagBits.Diving;
		if (Service.Condition.Any(ConditionFlag.Jumping, ConditionFlag.Jumping61)) stateFlags |= PathTelemetryRecorder.StateFlagBits.Jumping;
		if (IgnoreDeltaY) stateFlags |= PathTelemetryRecorder.StateFlagBits.IgnoreDeltaY;
		if (MovementAllowed) stateFlags |= PathTelemetryRecorder.StateFlagBits.MovementAllowed;
		if (_movement.UseCustomWalkVector) stateFlags |= PathTelemetryRecorder.StateFlagBits.UseCustomWalkVector;
		if (needsLanding) stateFlags |= PathTelemetryRecorder.StateFlagBits.NeedsLanding;

		float floorY = _manager.Query?.FindNearestPointOnMesh(playerPos, 1.0f, 6.0f, true)?.Y ?? float.NaN;
		float esdfDist = float.NaN;
		var esdf = _manager.Navmesh?.Esdf;
		if (esdf != null)
		{
			if ((inFlight || isDiving) && esdf.Has3D && esdf.Sample3DDistance(playerPos, out float d3))
				esdfDist = d3;
			else if (esdf.Has2D && esdf.Sample2D(playerPos, out float d2, out _))
				esdfDist = d2;
		}

		int wpCount = Waypoints.Count;
		Service.Telemetry.RecordMotionSample(new PathTelemetryRecorder.MotionSample
		{
			TimestampUtcTicks = DateTime.UtcNow.Ticks,
			PlayerPos = playerPos,
			PlayerRot = playerRot,
			DesiredPos = _movement.DesiredPosition,
			Waypoint0 = wpCount > 0 ? Waypoints[0].Position : default,
			WaypointLast = wpCount > 0 ? Waypoints[^1].Position : default,
			WaypointCount = wpCount,
			StateFlags = stateFlags,
			LandingFlags = landingFlags,
			Speed3D = speed3D,
			FloorY = floorY,
			EsdfDist = esdfDist,
			Tolerance = Tolerance,
			DestinationTolerance = DestinationTolerance,
			LandingStallSec = _landingStallSec,
		});
	}

	private static bool ShouldTakeOff(Vector3 playerPos, Vector3 desiredPos, List<Waypoint> waypoints)
	{
		if (waypoints.Count == 0)
			return false;

		if (waypoints.Count <= 2)
		{
			var finalPos = waypoints[^1].Position;
			float dx = finalPos.X - playerPos.X;
			float dz = finalPos.Z - playerPos.Z;
			if (dx * dx + dz * dz <= 6.0f * 6.0f)
				return finalPos.Y > playerPos.Y + 1.5f;
		}

		return desiredPos.Y > playerPos.Y + 0.35f;
	}

	private static float DistanceToLineSegment(Vector3 v, Vector3 a, Vector3 b)
	{
		var ab = b - a;
		var av = v - a;

		if (ab.Length() == 0 || Vector3.Dot(av, ab) <= 0)
			return av.Length();

		var bv = v - b;
		if (Vector3.Dot(bv, ab) >= 0)
			return bv.Length();

		return Vector3.Cross(ab, av).Length() / ab.Length();
	}

	private static bool CheckCondition(Navmesh.AreaId areaId, out bool proceed)
	{
		proceed = false;

		switch (areaId)
		{
			case Navmesh.AreaId.Warp:
				// TODO: teleport via aetheryte
				return false;
			case Navmesh.AreaId.ClientPath:
				// 61 is most dungeon clientpaths, 101 is cosmoliners
				proceed = Service.Condition.Any(ConditionFlag.Jumping61, ConditionFlag.Unknown101);
				return true;
			case Navmesh.AreaId.ClientPathEnd:
				// if we don't check the condition here, a path of two consecutive clientpaths will be terminated early (common in cosmic exploration)
				proceed = !Service.Condition.Any(ConditionFlag.Jumping61, ConditionFlag.Unknown101);
				return true;
			default:
				return false;
		}
	}

	public void Stop()
	{
		bool hadWaypoints = Waypoints.Count > 0;
		bool wasGroundPath = IgnoreDeltaY && _startedGroundPathGrounded;
		var playerPos = Service.ObjectTable.LocalPlayer?.Position;
		bool wasNearGroundLandingStop = false;
		if (hadWaypoints && !IgnoreDeltaY && _cachedLandingTargetIsGround && !_movement.UserInput && playerPos.HasValue)
		{
			var finalWp = Waypoints[^1].Position;
			var origFinal = _originalFinalDestination ?? finalWp;
			wasNearGroundLandingStop = FlatDist(playerPos.Value, finalWp) <= 4.5f || FlatDist(playerPos.Value, origFinal) <= 4.5f;
		}

		if (hadWaypoints)
		{
			Service.Telemetry.RecordEvent("follow.stop", new()
			{
				["remainingWaypoints"] = Waypoints.Count,
				["ignoreDeltaY"] = IgnoreDeltaY,
				["pos"] = PathTelemetryRecorder.V3(playerPos),
				["inFlight"] = Service.Condition[ConditionFlag.InFlight],
			});
			_telemetryPostPathSec = 5.0f;
		}
		UpdateSharedState(false);
		_millisecondsWithNoSignificantMovement = 0;
		_stuckAnchorPos = null;
		_millisecondsNearStuckAnchor = 0;
		_movement.UseCustomWalkVector = false;
		_steering.Reset();
		_dynamicCostField.Reset();
		_lastPheromonePos = null;
		_millisecondsWithNoSignificantMovement = 0;
		_stuckAnchorPos = null;
		_millisecondsNearStuckAnchor = 0;
		_recentJumpSec = 0f;
		_portalTransitionWaitSec = 0f;
		_originalFinalDestination = null;
		_originalDestRange = 0f;
		_crowdRetryLevel = 0;
		_wasCrowdRelocatedOnPath = false;
		_proactiveAnchorDispersed = false;
		_arrivalRelocationCount = 0;
		_arrivalRelocationCooldown = 0f;
		_arrivalCheckAccum = 0f;
		_startedGroundPathGrounded = false;
		_postGroundStopWatchSec = 0f;
		_accidentalFlightLandSec = 0f;
		ResetLandingState();
		Waypoints.Clear();

		if (hadWaypoints && wasGroundPath && playerPos.HasValue)
			TryArmPostGroundStopAirborneWatch(playerPos.Value);
		else if (wasNearGroundLandingStop && playerPos.HasValue)
			TryArmPostFlightLandingTouchdown(playerPos.Value);
	}

	private unsafe void ExecuteJump()
	{
		// Unable to jump while diving, prevents spamming error messages.
		if (Service.Condition[ConditionFlag.Diving])
			return;

		if (DateTime.Now >= _nextJump)
		{
			ActionManager.Instance()->UseAction(ActionType.GeneralAction, 2);
			_nextJump = DateTime.Now.AddMilliseconds(100);
		}
	}

	public void Move(List<Waypoint> waypoints, bool ignoreDeltaY, float destTolerance = 0, bool alreadyOrganic = false, Vector3? originalDestination = null, float? originalDestRange = null, int crowdRetryLevel = 0, bool wasCrowdRelocated = false)
	{
		bool restoredFromCache = false;
		bool relaxedRaw = false;
		Vector3? restoredOrigDest = null;
		float? restoredOrigRange = null;
		bool restoredWasCrowdRelocated = false;
		int restoredCrowdRetryLevel = 0;

		if (!alreadyOrganic && waypoints.Count > 0 && _manager.TryRestoreRecentQueryPath(waypoints, out var restored, out var cachedOrigDest, out var cachedOrigRange, out var cachedWasCrowdRelocated, out var cachedCrowdRetryLevel, out var cachedUsedVolumeFallback))
		{
			waypoints = restored;
			// The ground query this came from was answered with a swim/dive path (goal suspended in water): follow it in 3D
			if (cachedUsedVolumeFallback)
				ignoreDeltaY = false;
			alreadyOrganic = true;
			restoredFromCache = true;
			restoredOrigDest = cachedOrigDest;
			restoredOrigRange = cachedOrigRange;
			restoredWasCrowdRelocated = cachedWasCrowdRelocated;
			restoredCrowdRetryLevel = cachedCrowdRetryLevel;
		}

		if (!alreadyOrganic && ignoreDeltaY && waypoints.Count > 0 && _manager.Query != null
			&& !Service.Condition[ConditionFlag.InFlight] && !Service.Condition[ConditionFlag.Diving])
		{
			var cfg = Service.Config.CreateOrganicSnapshot();
			if (cfg.EnableOrganicMovement && cfg.EnableRawPathRelaxation)
			{
				var startPos = Service.ObjectTable.LocalPlayer?.Position ?? waypoints[0].Position;
				var relaxed = _manager.Query.RelaxRawWaypoints(startPos, waypoints, cfg);
				if (!ReferenceEquals(relaxed, waypoints))
				{
					waypoints = relaxed;
					relaxedRaw = true;
				}
			}
		}

		UpdateSharedState(true);
		_millisecondsWithNoSignificantMovement = 0;
		_stuckAnchorPos = null;
		_millisecondsNearStuckAnchor = 0;
		_steering.Reset();
		_recentJumpSec = 0f;
		_portalTransitionWaitSec = 0f;
		_originalFinalDestination = originalDestination ?? restoredOrigDest ?? (waypoints.Count > 0 ? waypoints[^1].Position : null);
		_originalDestRange = originalDestRange ?? restoredOrigRange ?? destTolerance;
		_crowdRetryLevel = crowdRetryLevel != 0 ? crowdRetryLevel : restoredCrowdRetryLevel;
		_wasCrowdRelocatedOnPath = wasCrowdRelocated || restoredWasCrowdRelocated;
		_proactiveAnchorDispersed = false;
		_arrivalRelocationCount = 0;
		_arrivalRelocationCooldown = 0f;
		_arrivalCheckAccum = 0.25f;
		_startedGroundPathGrounded = ignoreDeltaY && !Service.Condition[ConditionFlag.InFlight] && !Service.Condition[ConditionFlag.Diving];
		_postGroundStopWatchSec = 0f;
		_accidentalFlightLandSec = 0f;
		ResetLandingState();
		Waypoints = waypoints;
		IgnoreDeltaY = ignoreDeltaY;
		DestinationTolerance = destTolerance;

		Vector3? landingFloorPos = null;
		bool finalIsGround = Waypoints.Count > 0 && EvaluateFinalLandingTarget(Waypoints[^1].Position, out landingFloorPos);
		Service.Telemetry.RecordFollowMove(ignoreDeltaY, destTolerance, alreadyOrganic, restoredFromCache, relaxedRaw, finalIsGround, landingFloorPos, Waypoints);
		_telemetrySampleAccum = 0.066f;
		_telemetryPostPathSec = 5.0f;
		_lastTelemetryLandingFlags = 0;
		_wasLandingTimedOut = false;
	}

	private void OnNavmeshChanged(Navmesh? navmesh, NavmeshQuery? query)
	{
		UpdateSharedState(false);
		_movement.UseCustomWalkVector = false;
		_steering.Reset();
		_dynamicCostField.Reset();
		_steeringNavQuery = navmesh != null ? new DtNavMeshQuery(navmesh.Mesh) : null;
		_lastPheromonePos = null;
		_millisecondsWithNoSignificantMovement = 0;
		_stuckAnchorPos = null;
		_millisecondsNearStuckAnchor = 0;
		_recentJumpSec = 0f;
		_portalTransitionWaitSec = 0f;
		_originalFinalDestination = null;
		_originalDestRange = 0f;
		_crowdRetryLevel = 0;
		_wasCrowdRelocatedOnPath = false;
		_proactiveAnchorDispersed = false;
		_arrivalRelocationCount = 0;
		_arrivalRelocationCooldown = 0f;
		_arrivalCheckAccum = 0f;
		_startedGroundPathGrounded = false;
		_postGroundStopWatchSec = 0f;
		_accidentalFlightLandSec = 0f;
		ResetLandingState();
		Waypoints.Clear();
	}
}
