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

	private readonly List<Vector3> _crowdScratch = new();
	private readonly MoveRequestEscalator _escalator;
	private readonly DateTime _epoch = DateTime.UtcNow;

	public bool TaskInProgress => _pendingTask != null;

	public AsyncMoveRequest(NavmeshManager manager, FollowPath follow)
	{
		_manager = manager;
		_follow = follow;
		_escalator = new MoveRequestEscalator(dest =>
			Gpu.DynamicEntityCostField.TryCaptureArrivalCrowd(dest, includeGathering: true, includeInteractables: true, _crowdScratch, out var anchor) ? anchor : null);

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
				_follow.Move(result.Waypoints, !_pendingFly && !result.UsedVolumeFallback, destTolerance, alreadyOrganic: true, originalDestination: _pendingOriginalDest, originalDestRange: _pendingDestRange, crowdRetryLevel: result.CrowdRetryLevel, wasCrowdRelocated: result.TargetCrowdRelocated);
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
		var d = _escalator.Apply((DateTime.UtcNow - _epoch).TotalSeconds, playerPos, _follow.Waypoints.Count == 0, dest, range);
		if (d.EscalatedNow)
		{
			Service.Log.Information($"[move] caller repeated request for {dest:f2} within {range:f2}y while already there; escalating to level {d.Level}, target {d.Dest:f2}");
			Service.Telemetry.RecordEvent("ipc.move_escalation", new()
			{
				["dest"] = PathTelemetryRecorder.V3(dest),
				["range"] = PathTelemetryRecorder.R3(range),
				["player"] = PathTelemetryRecorder.V3(playerPos),
				["level"] = d.Level,
				["target"] = PathTelemetryRecorder.V3(d.Dest),
			});
		}
		return (d.Dest, d.Range);
	}
}
