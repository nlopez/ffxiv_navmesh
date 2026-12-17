using Dalamud.Game.ClientState.Conditions;
using FFXIVClientStructs.FFXIV.Common.Component.BGCollision.Math;
using Navmesh.Debug;
using Navmesh.Movement;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using System.Threading;

namespace Navmesh;

class IPCProvider : IDisposable
{
	private List<Action> _disposeActions = new();

	public IPCProvider(NavmeshManager navmeshManager, FollowPath followPath, AsyncMoveRequest move, MainWindow mainWindow, DTRProvider dtr)
	{
		RegisterFunc("Nav.IsReady", () => navmeshManager.Navmesh != null);
		RegisterFunc("Nav.BuildProgress", () => navmeshManager.LoadTaskProgress);
		RegisterFunc("Nav.Reload", () => navmeshManager.Reload(true));
		RegisterFunc("Nav.Rebuild", () => navmeshManager.Reload(false));
		RegisterFunc("Nav.Pathfind", (Vector3 from, Vector3 to, bool fly) =>
		{
			RecordIpcPathfind("Nav.Pathfind", from, to, fly, 0f, null, 0f);
			return navmeshManager.QueryPathBasic(from, to, fly);
		});
		RegisterFunc("Nav.PathfindWithTolerance", (Vector3 from, Vector3 to, bool fly, float range) =>
		{
			RecordIpcPathfind("Nav.PathfindWithTolerance", from, to, fly, range, null, 0f);
			return navmeshManager.QueryPathBasic(from, to, fly, range);
		});
		RegisterFunc("Nav.PathfindAvoid", (Vector3 from, Vector3 to, bool fly, Vector3 avoidCenter, float avoidRadius) =>
		{
			RecordIpcPathfind("Nav.PathfindAvoid", from, to, fly, 0f, avoidCenter, avoidRadius);
			return navmeshManager.QueryPathBasic(from, to, fly, avoidCenter: avoidCenter, avoidRadius: avoidRadius);
		});
		RegisterFunc("Nav.PathfindCancelable", (Vector3 from, Vector3 to, bool fly, CancellationToken cancel) =>
		{
			RecordIpcPathfind("Nav.PathfindCancelable", from, to, fly, 0f, null, 0f);
			return navmeshManager.QueryPathBasic(from, to, fly, externalCancel: cancel);
		});
		RegisterAction("Nav.PathfindCancelAll", () => navmeshManager.Reload(true));
		RegisterFunc("Nav.PathfindInProgress", () => navmeshManager.PathfindInProgress);
		RegisterFunc("Nav.PathfindNumQueued", () => navmeshManager.NumQueuedPathfindRequests);
		RegisterFunc("Nav.IsAutoLoad", () => Service.Config.AutoLoadNavmesh);
		RegisterAction("Nav.SetAutoLoad", (bool v) => { Service.Config.AutoLoadNavmesh = v; Service.Config.NotifyModified(); });
		RegisterFunc("Nav.BuildBitmap", (Vector3 startingPos, string filename, float pixelSize) => navmeshManager.BuildBitmap([startingPos], filename, pixelSize));
		RegisterFunc("Nav.BuildBitmapBounded", (Vector3 startingPos, string filename, float pixelSize, Vector3 minBounds, Vector3 maxBounds) => navmeshManager.BuildBitmap([startingPos], filename, pixelSize, new AABB { Min = minBounds, Max = maxBounds }));
		RegisterFunc("Nav.BuildBitmapMulti", (List<Vector3> starting, string filename, float pixelSize) => navmeshManager.BuildBitmap(starting, filename, pixelSize));
		RegisterFunc("Nav.BuildBitmapMultiBounded", (List<Vector3> starting, string filename, float pixelSize, Vector3 minBounds, Vector3 maxBounds) => navmeshManager.BuildBitmap(starting, filename, pixelSize, new AABB { Min = minBounds, Max = maxBounds }));

		RegisterFunc("Query.Mesh.NearestPoint", (Vector3 p, float halfExtentXZ, float halfExtentY) => navmeshManager.Query?.FindNearestPointOnMesh(p, halfExtentXZ, halfExtentY));
		RegisterFunc("Query.Mesh.IsPointOnMesh", (Vector3 p, float halfExtentY, bool allowUnreachable) => navmeshManager.Query?.IsPointOnMesh(p, halfExtentY, allowUnreachable) == true);
		RegisterFunc("Query.Mesh.NearestPointReachable", (Vector3 p, float halfExtentXZ, float halfExtentY) => navmeshManager.Query?.FindNearestPointOnMesh(p, halfExtentXZ, halfExtentY, false));
		RegisterFunc("Query.Mesh.PointOnFloor", (Vector3 p, bool allowUnlandable, float halfExtentXZ) =>
		{
			var res = navmeshManager.Query?.FindPointOnFloor(p, halfExtentXZ, allowUnlandable);
			Service.Telemetry.RecordPointOnFloor(p, allowUnlandable, halfExtentXZ, res);
			return res;
		});
		RegisterFunc("Query.Mesh.FlagToPoint", () => navmeshManager.Query is { } q ? MapUtils.FlagToPoint(q) : null);

		RegisterAction("Path.MoveTo", (List<Vector3> waypoints, bool fly) =>
		{
			Service.Telemetry.RecordEvent("ipc.move_to", new()
			{
				["fly"] = fly,
				["count"] = waypoints.Count,
				["first"] = waypoints.Count > 0 ? PathTelemetryRecorder.V3(waypoints[0]) : null,
				["last"] = waypoints.Count > 0 ? PathTelemetryRecorder.V3(waypoints[^1]) : null,
			});
			followPath.Move(waypoints.Select(w => new Waypoint(w)).ToList(), !fly);
		});
		RegisterAction("Path.Stop", () =>
		{
			Service.Telemetry.RecordIpcStop(followPath.Waypoints.Count > 0, followPath.Waypoints.Count, Service.ObjectTable.LocalPlayer?.Position, Service.Condition[ConditionFlag.InFlight]);
			followPath.Stop();
		});
		RegisterFunc("Path.IsRunning", () => followPath.Waypoints.Count > 0);
		RegisterFunc("Path.NumWaypoints", () => followPath.Waypoints.Count);
		RegisterFunc("Path.ListWaypoints", () => followPath.Waypoints.Select(w => w.Position).ToList());
		RegisterFunc("Path.GetMovementAllowed", () => followPath.MovementAllowed);
		RegisterAction("Path.SetMovementAllowed", (bool v) => followPath.MovementAllowed = v);
		RegisterFunc("Path.GetAlignCamera", () => Service.Config.AlignCameraToMovement);
		RegisterAction("Path.SetAlignCamera", (bool v) => { Service.Config.AlignCameraToMovement = v; Service.Config.NotifyModified(); });
		RegisterFunc("Path.GetTolerance", () => followPath.Tolerance);
		RegisterAction("Path.SetTolerance", (float v) =>
		{
			if (MathF.Abs(followPath.Tolerance - v) > 1e-4f)
			{
				Service.Telemetry.RecordEvent("ipc.set_tolerance", new()
				{
					["prev"] = PathTelemetryRecorder.R3(followPath.Tolerance),
					["next"] = PathTelemetryRecorder.R3(v),
				});
			}
			followPath.Tolerance = v;
		});

		RegisterFunc("SimpleMove.PathfindAndMoveTo", (Vector3 dest, bool fly) =>
		{
			Service.Telemetry.RecordEvent("ipc.simple_move", new()
			{
				["variant"] = "PathfindAndMoveTo",
				["dest"] = PathTelemetryRecorder.V3(dest),
				["fly"] = fly,
				["range"] = 0f,
			});
			return move.MoveTo(dest, fly);
		});
		RegisterFunc("SimpleMove.PathfindAndMoveCloseTo", (Vector3 dest, bool fly, float range) =>
		{
			Service.Telemetry.RecordEvent("ipc.simple_move", new()
			{
				["variant"] = "PathfindAndMoveCloseTo",
				["dest"] = PathTelemetryRecorder.V3(dest),
				["fly"] = fly,
				["range"] = PathTelemetryRecorder.R3(range),
			});
			return move.MoveTo(dest, fly, range);
		});
		RegisterFunc("SimpleMove.PathfindInProgress", () => move.TaskInProgress);

		RegisterFunc("Window.IsOpen", () => mainWindow.IsOpen);
		RegisterAction("Window.SetOpen", (bool v) => mainWindow.IsOpen = v);

		RegisterFunc("DTR.IsShown", () => Service.Config.EnableDTR);
		RegisterAction("DTR.SetShown", (bool v) => { Service.Config.EnableDTR = v; Service.Config.NotifyModified(); });
	}

	public void Dispose()
	{
		foreach (var a in _disposeActions)
			a();
	}

	private static void RecordIpcPathfind(string variant, Vector3 from, Vector3 to, bool fly, float range, Vector3? avoidCenter, float avoidRadius)
	{
		var data = new Dictionary<string, object?>
		{
			["variant"] = variant,
			["from"] = PathTelemetryRecorder.V3(from),
			["to"] = PathTelemetryRecorder.V3(to),
			["fly"] = fly,
			["range"] = PathTelemetryRecorder.R3(range),
		};
		if (avoidRadius > 0f && avoidCenter.HasValue)
		{
			data["avoidCenter"] = PathTelemetryRecorder.V3(avoidCenter);
			data["avoidRadius"] = PathTelemetryRecorder.R3(avoidRadius);
		}
		Service.Telemetry.RecordEvent("ipc.pathfind", data);
	}

	private void RegisterFunc<TRet>(string name, Func<TRet> func)
	{
		var p = Service.PluginInterface.GetIpcProvider<TRet>("vnavmesh." + name);
		p.RegisterFunc(func);
		_disposeActions.Add(p.UnregisterFunc);
	}

	private void RegisterFunc<TRet, T1>(string name, Func<T1, TRet> func)
	{
		var p = Service.PluginInterface.GetIpcProvider<T1, TRet>("vnavmesh." + name);
		p.RegisterFunc(func);
		_disposeActions.Add(p.UnregisterFunc);
	}

	private void RegisterFunc<TRet, T1, T2>(string name, Func<T1, T2, TRet> func)
	{
		var p = Service.PluginInterface.GetIpcProvider<T1, T2, TRet>("vnavmesh." + name);
		p.RegisterFunc(func);
		_disposeActions.Add(p.UnregisterFunc);
	}

	private void RegisterFunc<TRet, T1, T2, T3>(string name, Func<T1, T2, T3, TRet> func)
	{
		var p = Service.PluginInterface.GetIpcProvider<T1, T2, T3, TRet>("vnavmesh." + name);
		p.RegisterFunc(func);
		_disposeActions.Add(p.UnregisterFunc);
	}

	private void RegisterFunc<TRet, T1, T2, T3, T4>(string name, Func<T1, T2, T3, T4, TRet> func)
	{
		var p = Service.PluginInterface.GetIpcProvider<T1, T2, T3, T4, TRet>("vnavmesh." + name);
		p.RegisterFunc(func);
		_disposeActions.Add(p.UnregisterFunc);
	}

	private void RegisterFunc<TRet, T1, T2, T3, T4, T5>(string name, Func<T1, T2, T3, T4, T5, TRet> func)
	{
		var p = Service.PluginInterface.GetIpcProvider<T1, T2, T3, T4, T5, TRet>("vnavmesh." + name);
		p.RegisterFunc(func);
		_disposeActions.Add(p.UnregisterFunc);
	}

	private void RegisterAction(string name, Action func)
	{
		var p = Service.PluginInterface.GetIpcProvider<object>("vnavmesh." + name);
		p.RegisterAction(func);
		_disposeActions.Add(p.UnregisterAction);
	}

	private void RegisterAction<T1>(string name, Action<T1> func)
	{
		var p = Service.PluginInterface.GetIpcProvider<T1, object>("vnavmesh." + name);
		p.RegisterAction(func);
		_disposeActions.Add(p.UnregisterAction);
	}

	private void RegisterAction<T1, T2>(string name, Action<T1, T2> func)
	{
		var p = Service.PluginInterface.GetIpcProvider<T1, T2, object>("vnavmesh." + name);
		p.RegisterAction(func);
		_disposeActions.Add(p.UnregisterAction);
	}
}
