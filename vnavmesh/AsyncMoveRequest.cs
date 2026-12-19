using Navmesh.Movement;
using System;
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
			MoveTo(retryDest, fly, retryRange);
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

	public bool MoveTo(Vector3 dest, bool fly, float range = 0)
	{
		if (_pendingTask != null)
		{
			Service.Log.Error($"Pathfinding task is in progress...");
			return false;
		}

		var toleranceStr = range > 0 ? $" within {range}y" : "";

		Service.Log.Info($"Queueing {(fly ? "fly" : "move")}-to {dest:f3}{toleranceStr}");
		_pendingTask = _manager.QueryPathWithMeta(Service.ObjectTable.LocalPlayer?.Position ?? default, dest, fly, range: range);
		_pendingFly = fly;
		_pendingDestRange = range;
		_pendingOriginalDest = dest;
		return true;
	}
}
