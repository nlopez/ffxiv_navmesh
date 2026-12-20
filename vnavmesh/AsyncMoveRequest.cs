using Navmesh.Debug;
using Navmesh.Movement;
using System;
using System.Collections.Generic;
using System.Numerics;
using System.Threading.Tasks;

namespace Navmesh;

public class AsyncMoveRequest : IDisposable
{
	private NavmeshManager _manager;
	private FollowPath _follow;
	private Task<PathQueryResult>? _pendingTask;
	private bool _pendingFly;
	private float _pendingDestRange;
	private Vector3 _pendingOriginalDest;
	private Vector3? _activeOriginalDest;
	private float _activeDestRange;

	// Repeat-request escalation: some callers (gatherers, quest helpers) ask for "within range of P" and then judge
	// arrival against something else (the node / NPC itself). If they keep re-issuing the same request while we are
	// idle and already where that request would leave us, they are evidently unsatisfied - so step closer instead of
	// answering with a zero-length path forever.
	private Vector3 _lastRequestDest;
	private float _lastRequestRange;
	private DateTime _lastRequestTime = DateTime.MinValue;
	private int _repeatNoOpCount;
	private int _escalationLevel;
	private Vector3 _escalatedTarget;
	private readonly List<Vector3> _crowdScratch = new();

	public bool TaskInProgress => _pendingTask != null;

	public AsyncMoveRequest(NavmeshManager manager, FollowPath follow)
	{
		_manager = manager;
		_follow = follow;

		_follow.OnStuck += (dest, fly, range) =>
		{
			if (!Service.Config.RetryOnStuck)
				return;

			var retryDest = _activeOriginalDest ?? dest;
			var retryRange = _activeOriginalDest.HasValue ? _activeDestRange : range;
			MoveToInternal(retryDest, fly, retryRange, trackRepeats: false);
		};
	}

	public void Dispose()
	{
		if (_pendingTask != null)
		{
			if (!_pendingTask.IsCompleted)
				_pendingTask.Wait();
			_pendingTask.Dispose();
			_pendingTask = null;
		}
	}

	public void Update()
	{
		if (_pendingTask != null && _pendingTask.IsCompleted)
		{
			Service.Log.Information($"Pathfinding complete");
			try
			{
				var result = _pendingTask.Result;
				_activeOriginalDest = _pendingOriginalDest;
				_activeDestRange = _pendingDestRange;
				float destTolerance = result.TargetDispersed ? 0f : _pendingDestRange;
				_follow.Move(result.Waypoints, !_pendingFly, destTolerance, alreadyOrganic: true, originalDestination: _pendingOriginalDest, originalDestRange: _pendingDestRange, crowdRetryLevel: result.CrowdRetryLevel, wasCrowdRelocated: result.TargetCrowdRelocated);
			}
			catch (Exception ex)
			{
				Plugin.DuoLog(ex, "Failed to find path");
			}
			_pendingTask.Dispose();
			_pendingTask = null;
		}
	}

	public bool MoveTo(Vector3 dest, bool fly, float range = 0) => MoveToInternal(dest, fly, range, trackRepeats: true);

	private bool MoveToInternal(Vector3 dest, bool fly, float range, bool trackRepeats)
	{
		if (_pendingTask != null)
		{
			Service.Log.Error($"Pathfinding task is in progress...");
			return false;
		}

		var playerPos = Service.ObjectTable.LocalPlayer?.Position ?? default;
		var queryDest = dest;
		var queryRange = range;
		if (trackRepeats)
			(queryDest, queryRange) = ApplyRepeatEscalation(playerPos, dest, range);

		var toleranceStr = queryRange > 0 ? $" within {queryRange}y" : "";

		Service.Log.Info($"Queueing {(fly ? "fly" : "move")}-to {queryDest:f3}{toleranceStr}");
		_pendingTask = _manager.QueryPathWithMeta(playerPos, queryDest, fly, range: queryRange);
		_pendingFly = fly;
		_pendingDestRange = queryRange;
		_pendingOriginalDest = queryDest;
		return true;
	}

	private (Vector3 dest, float range) ApplyRepeatEscalation(Vector3 playerPos, Vector3 dest, float range)
	{
		var now = DateTime.UtcNow;
		bool sameRequest = (now - _lastRequestTime).TotalSeconds <= 4.0
			&& Vector3.Distance(dest, _lastRequestDest) <= 0.75f
			&& MathF.Abs(range - _lastRequestRange) <= 0.5f;
		_lastRequestTime = now;
		_lastRequestDest = dest;
		_lastRequestRange = range;

		if (!sameRequest || range <= 0f)
		{
			_repeatNoOpCount = 0;
			_escalationLevel = 0;
			return (dest, range);
		}

		var currentTarget = _escalationLevel == 0 ? dest : _escalatedTarget;
		float currentTolerance = _escalationLevel == 0 ? range : 0.75f;
		bool idle = _follow.Waypoints.Count == 0;
		if (idle && Vector3.Distance(playerPos, currentTarget) <= currentTolerance + 0.25f)
		{
			// The previous identical request already completed here and the caller asked again.
			if (++_repeatNoOpCount >= 2 && _escalationLevel < 2)
			{
				_repeatNoOpCount = 0;
				int prevLevel = _escalationLevel;
				if (_escalationLevel == 0)
				{
					_escalationLevel = 1;
					_escalatedTarget = dest;
				}
				else
				{
					_escalationLevel = 2;
					_escalatedTarget = ComputeAnchorApproach(playerPos, dest) ?? _escalatedTarget;
				}

				Service.Log.Information($"[move] caller repeated request for {dest:f2} within {range:f2}y while already there; escalating {prevLevel}->{_escalationLevel}, target {_escalatedTarget:f2}");
				Service.Telemetry.RecordEvent("ipc.move_escalation", new()
				{
					["dest"] = PathTelemetryRecorder.V3(dest),
					["range"] = PathTelemetryRecorder.R3(range),
					["player"] = PathTelemetryRecorder.V3(playerPos),
					["level"] = _escalationLevel,
					["target"] = PathTelemetryRecorder.V3(_escalatedTarget),
				});
			}
		}

		return _escalationLevel == 0 ? (dest, range) : (_escalatedTarget, 0f);
	}

	// Standing spot just outside the hitbox of the gathering node / interactable the caller's point sits next to,
	// on the caller's side of it.
	private Vector3? ComputeAnchorApproach(Vector3 playerPos, Vector3 dest)
	{
		if (!Gpu.DynamicEntityCostField.TryCaptureArrivalCrowd(dest, includeGathering: true, includeInteractables: true, _crowdScratch, out var anchor)
			|| anchor.Kind == ArrivalAnchorKind.DestinationSpot)
			return null;

		float standDist = MathF.Max(1.0f, Math.Clamp(anchor.HitboxRadius, 0f, 2.2f) + 0.6f);
		var dir = new Vector2(dest.X - anchor.Position.X, dest.Z - anchor.Position.Z);
		if (dir.LengthSquared() < 0.01f)
			dir = new Vector2(playerPos.X - anchor.Position.X, playerPos.Z - anchor.Position.Z);
		float len = dir.Length();
		if (len <= standDist + 0.1f)
			return null;
		dir /= len;
		return new Vector3(anchor.Position.X + dir.X * standDist, dest.Y, anchor.Position.Z + dir.Y * standDist);
	}
}
