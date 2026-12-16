using Dalamud.Game.ClientState.Conditions;
using Dalamud.Plugin;
using Dalamud.Plugin.Services;
using DotRecast.Detour;
using FFXIVClientStructs.FFXIV.Client.Game;
using System;
using System.Collections.Generic;
using System.Numerics;

namespace Navmesh.Movement;

public readonly record struct Waypoint(Vector3 Position, Navmesh.AreaId Type)
{
	public Waypoint(Vector3 Position) : this(Position, Navmesh.AreaId.Default) { }
}

public class FollowPath : IDisposable
{
	public bool MovementAllowed = true;
	public bool IgnoreDeltaY = false;
	public float Tolerance = 0.25f;
	public float DestinationTolerance = 0;
	public List<Waypoint> Waypoints = [];

	private IDalamudPluginInterface _dalamud;
	private NavmeshManager _manager;
	private OverrideCamera _camera = new();
	private OverrideMovement _movement = new();
	private readonly Organic.OrganicSteering _steering = new();
	private readonly Gpu.DynamicEntityCostField _dynamicCostField = new();
	private DtNavMeshQuery? _steeringNavQuery;
	private readonly IDtQueryFilter _steeringNavFilter = new NavmeshQuery.FloodFillAwareFilter();
	private DateTime _nextJump;

	private Vector3? posPreviousFrame;
	private Vector3? _lastPheromonePos;

	private int _millisecondsWithNoSignificantMovement = 0;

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

		while (Waypoints.Count > 0)
		{
			var (a, iid) = Waypoints[0];
			var b = player.Position;
			var c = posPreviousFrame ?? b;

			if (DestinationTolerance > 0 && (b - Waypoints[^1].Position).Length() <= DestinationTolerance)
			{
				Waypoints.Clear();
				break;
			}

			if (CheckCondition(iid, out var proceed))
			{
				if (proceed)
					Waypoints.RemoveAt(0);

				break;
			}

			if (IgnoreDeltaY)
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

			// Advance past intermediate waypoints once crossed during curved pure-pursuit steering
			if (Waypoints.Count > 1 && iid == Navmesh.AreaId.Default)
			{
				var nextPos = Waypoints[1].Position;
				if (IgnoreDeltaY)
					nextPos.Y = 0;
				var seg = nextPos - a;
				if (seg.LengthSquared() > 0.01f && Vector3.Dot(b - a, seg) > 0f && (b - a).Length() <= MathF.Max(Tolerance, 0.85f))
				{
					Waypoints.RemoveAt(0);
					continue;
				}
			}

			break;
		}


		if (Waypoints.Count == 0)
		{
			posPreviousFrame = player.Position;
			_movement.Enabled = _camera.Enabled = false;
			_movement.UseCustomWalkVector = false;
			_camera.SpeedH = _camera.SpeedV = default;
			_movement.DesiredPosition = player.Position;
			_steering.Reset();
			UpdateSharedState(false);
		}
		else
		{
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

				if (_millisecondsWithNoSignificantMovement >= Service.Config.StuckTimeoutMs)
				{
					var destination = Waypoints[^1];
					Stop();
					OnStuck?.Invoke(destination.Position, !IgnoreDeltaY, DestinationTolerance);
					return;
				}
			}

			posPreviousFrame = player.Position;

			if (Service.Config.CancelMoveOnUserInput && _movement.UserInput)
			{
				Stop();
				return;
			}

			var cfg = Service.Config.CreateOrganicSnapshot();
			if (cfg.EnableOrganicMovement && cfg.EnableSimplexPheromone && cfg.PheromoneWeight > 0f && _manager.Query != null)
			{
				if (!_lastPheromonePos.HasValue || Vector3.DistanceSquared(player.Position, _lastPheromonePos.Value) >= 16f)
				{
					_manager.Query.Pheromones.Deposit(player.Position, 0.30f, cfg.PheromoneDecaySeconds);
					_lastPheromonePos = player.Position;
				}
			}

			OverrideAFK.ResetTimers();
			_movement.Enabled = MovementAllowed;

			if (cfg.EnableOrganicMovement && cfg.EnableOrganicSteering)
			{
				float? camDirH = _movement.TryGetCameraDirH(out var dirH) ? dirH : null;
				float dt = (float)fwk.UpdateDelta.TotalSeconds;
				if (IgnoreDeltaY && cfg.EnableDynamicEntityAvoidance)
					_dynamicCostField.UpdateFromObjectTable(player, Waypoints[^1].Position, dt, cfg);

				var steer = _steering.Update(
					player.Position,
					player.Rotation,
					camDirH,
					_movement.LegacyMode,
					!IgnoreDeltaY,
					Waypoints,
					dt,
					Service.Config.AlignCameraHeight.Degrees().Rad,
					cfg,
					IgnoreDeltaY && cfg.EnableDynamicEntityAvoidance ? _dynamicCostField : null,
					_manager.Navmesh?.Esdf,
					_steeringNavQuery,
					_steeringNavFilter);

				_movement.DesiredPosition = steer.SteeringTarget;
				if (IgnoreDeltaY)
				{
					_movement.UseCustomWalkVector = true;
					_movement.CustomLeft = steer.WalkLeft;
					_movement.CustomForward = steer.WalkForward;
					if (steer.ShouldJump && !Service.Condition.Any(ConditionFlag.Jumping, ConditionFlag.Jumping61, ConditionFlag.InFlight, ConditionFlag.Diving))
						ExecuteJump();
				}
				else
				{
					_movement.UseCustomWalkVector = false;
				}

				if (_movement.DesiredPosition.Y > player.Position.Y && !Service.Condition[ConditionFlag.InFlight] && !Service.Condition[ConditionFlag.Diving] && !IgnoreDeltaY) //Only do this bit if on a flying path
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
				if (_movement.DesiredPosition.Y > player.Position.Y && !Service.Condition[ConditionFlag.InFlight] && !Service.Condition[ConditionFlag.Diving] && !IgnoreDeltaY) //Only do this bit if on a flying path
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
				_camera.SpeedH = _camera.SpeedV = 360.Degrees();
				_camera.DesiredAzimuth = Angle.FromDirectionXZ(_movement.DesiredPosition - player.Position) + 180.Degrees();
				_camera.DesiredAltitude = Service.Config.AlignCameraHeight.Degrees();
			}
		}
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
		UpdateSharedState(false);
		_millisecondsWithNoSignificantMovement = 0;
		_movement.UseCustomWalkVector = false;
		_steering.Reset();
		_dynamicCostField.Reset();
		_lastPheromonePos = null;
		Waypoints.Clear();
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

	public void Move(List<Waypoint> waypoints, bool ignoreDeltaY, float destTolerance = 0)
	{
		UpdateSharedState(true);
		_steering.Reset();
		Waypoints = waypoints;
		IgnoreDeltaY = ignoreDeltaY;
		DestinationTolerance = destTolerance;
	}

	private void OnNavmeshChanged(Navmesh? navmesh, NavmeshQuery? query)
	{
		UpdateSharedState(false);
		_movement.UseCustomWalkVector = false;
		_steering.Reset();
		_dynamicCostField.Reset();
		_steeringNavQuery = navmesh != null ? new DtNavMeshQuery(navmesh.Mesh) : null;
		_lastPheromonePos = null;
		Waypoints.Clear();
	}
}
