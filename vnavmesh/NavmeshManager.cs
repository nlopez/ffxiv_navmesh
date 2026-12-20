using Dalamud.Bindings.ImGui;
using Dalamud.Game.ClientState.Conditions;
using DotRecast.Detour;
using FFXIVClientStructs.FFXIV.Client.Game.Control;
using FFXIVClientStructs.FFXIV.Client.LayoutEngine;
using FFXIVClientStructs.FFXIV.Common.Component.BGCollision.Math;
using Navmesh.Movement;
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Runtime;
using System.Runtime.CompilerServices;
using System.Threading;
using System.Threading.Tasks;

namespace Navmesh;

// manager that loads navmesh matching current zone and performs async pathfinding queries
public sealed class NavmeshManager : IDisposable
{
	public bool UseRaycasts = true;
	public bool UseStringPulling = true;

	public string CurrentKey { get; private set; } = ""; // unique string representing currently loaded navmesh
	public string CurrentCachePath { get; private set; } = "";
	public Navmesh? Navmesh { get; private set; }
	public NavmeshQuery? Query { get; private set; }
	public event Action<Navmesh?, NavmeshQuery?>? OnNavmeshChanged;

	private volatile float _loadTaskProgress = -1;
	public float LoadTaskProgress => _loadTaskProgress; // negative if load task is not running, otherwise in [0, 1] range

	private CancellationTokenSource? _currentCTS; // this is signalled when mesh is unloaded, all pathfinding tasks that use it are then cancelled
	private Task _lastLoadQueryTask; // we limit the concurrency to max 1 running task (otherwise we'd need multiple Query objects, which aren't lightweight); note that each task completes on main thread!

	private int _numActivePathfinds;
	public bool PathfindInProgress => _numActivePathfinds > 0;
	public int NumQueuedPathfindRequests => _numActivePathfinds > 0 ? _numActivePathfinds - 1 : 0;

	private readonly List<(List<Waypoint> Path, Vector3 OriginalDest, float OriginalRange, bool TargetCrowdRelocated, int CrowdRetryLevel, bool UsedVolumeFallback, DateTime TimestampUtc)> _recentBasicPaths = new(4);
	private readonly object _recentBasicPathsLock = new();

	private readonly object _crowdRetryLock = new();
	private Vector3 _lastCrowdRelocatedDest;
	private Vector3 _lastCrowdRelocatedTarget;
	private DateTime _lastCrowdRelocatedUtc;
	private int _crowdRelocationRejections;

	private static float FlatDistXZ(Vector3 a, Vector3 b)
	{
		float dx = a.X - b.X;
		float dz = a.Z - b.Z;
		return MathF.Sqrt(dx * dx + dz * dz);
	}

	public int ConsumeCrowdRetryLevel(Vector3 from, Vector3 to)
	{
		lock (_crowdRetryLock)
		{
			if (_lastCrowdRelocatedUtc != default)
			{
				double ageSec = (DateTime.UtcNow - _lastCrowdRelocatedUtc).TotalSeconds;
				if (ageSec <= 12.0 && FlatDistXZ(to, _lastCrowdRelocatedDest) <= 0.5f && FlatDistXZ(from, _lastCrowdRelocatedTarget) <= 2.0f)
				{
					_crowdRelocationRejections++;
					_lastCrowdRelocatedUtc = DateTime.UtcNow;
					return _crowdRelocationRejections;
				}
				if (ageSec > 12.0)
					_crowdRelocationRejections = 0;
			}
			return 0;
		}
	}

	public void RecordCrowdRelocation(Vector3 originalDest, Vector3 relocatedTarget)
	{
		lock (_crowdRetryLock)
		{
			if (_lastCrowdRelocatedUtc == default || FlatDistXZ(originalDest, _lastCrowdRelocatedDest) > 0.5f)
				_crowdRelocationRejections = 0;
			_lastCrowdRelocatedDest = originalDest;
			_lastCrowdRelocatedTarget = relocatedTarget;
			_lastCrowdRelocatedUtc = DateTime.UtcNow;
		}
	}

	public void MarkCrowdRelocationArrived(Vector3 originalDest, Vector3 finalTarget)
	{
		lock (_crowdRetryLock)
		{
			if (_lastCrowdRelocatedUtc != default && FlatDistXZ(originalDest, _lastCrowdRelocatedDest) <= 0.5f)
			{
				_lastCrowdRelocatedTarget = finalTarget;
				_lastCrowdRelocatedUtc = DateTime.UtcNow;
			}
		}
	}

	private readonly DirectoryInfo _legacyCacheDir;

	public unsafe NavmeshManager(DirectoryInfo cacheDir)
	{
		_legacyCacheDir = cacheDir;
		_legacyCacheDir.Create(); // ensure legacy directory exists

		// prepare a task with correct task scheduler that other tasks can be chained off
		_lastLoadQueryTask = Service.Framework.Run(() => Log("Tasks kicked off"));
	}

	public void Dispose()
	{
		Log("Disposing");
		ClearState();
	}

	public void Update()
	{
		var curKey = GetCurrentKey();
		if (curKey != CurrentKey)
		{
			// navmesh needs to be reloaded
			if (!Service.Config.AutoLoadNavmesh)
			{
				if (CurrentKey.Length == 0)
					return; // nothing is loaded, and auto-load is forbidden
				curKey = ""; // just unload existing mesh
			}
			Log($"Starting transition from '{CurrentKey}' to '{curKey}'");
			CurrentKey = curKey;
			Reload(true);
			// mesh load is now in progress
		}
	}

	public bool Reload(bool allowLoadFromCache)
	{
		ClearState();
		if (CurrentKey.Length > 0)
		{
			var cts = _currentCTS = new();
			ExecuteWhenIdle(async cancel =>
			{
				_loadTaskProgress = 0;

				using var resetLoadProgress = new OnDispose(() => _loadTaskProgress = -1);

				var waitStart = DateTime.Now;

				while (InCutscene)
				{
					if ((DateTime.Now - waitStart).TotalSeconds >= 5)
					{
						waitStart = DateTime.Now;
						Log("waiting for cutscene");
					}
					await Service.Framework.DelayTicks(1, cancel);
				}

				var (cacheKey, scene) = await Service.Framework.Run(() =>
				{
					var scene = new SceneDefinition();
					scene.FillFromActiveLayout();
					var cacheKey = GetCacheKey(scene);
					return (cacheKey, scene);
				}, cancel);

				Log($"Kicking off build for '{cacheKey}' (reload={allowLoadFromCache})");
				var navmesh = await Task.Run(() => BuildNavmesh(scene, cacheKey, allowLoadFromCache, cancel), cancel);
				Log($"Mesh loaded: '{cacheKey}'");
				Navmesh = navmesh;
				Query = new(Navmesh);

				var ff = await FloodFill.GetAsync();
				if (ff.TryLookup(scene.TerritoryID, out var points))
					Prune(points);

				OnNavmeshChanged?.Invoke(Navmesh, Query);
			}, cts.Token);
		}
		return true;
	}

	internal void ReplaceMesh(Navmesh mesh)
	{
		Navmesh = mesh;
		Query = new(Navmesh);
		Log($"Mesh replaced");
		OnNavmeshChanged?.Invoke(Navmesh, Query);
	}

	private static bool InCutscene => Service.Condition[ConditionFlag.WatchingCutscene] || Service.Condition[ConditionFlag.OccupiedInCutSceneEvent];

	public async Task<List<Waypoint>> QueryPath(Vector3 from, Vector3 to, bool flying, float range = 0, CancellationToken externalCancel = default, Vector3? avoidCenter = null, float avoidRadius = 0)
		=> (await QueryPathWithMeta(from, to, flying, range, externalCancel, avoidCenter, avoidRadius)).Waypoints;

	public Task<PathQueryResult> QueryPathWithMeta(Vector3 from, Vector3 to, bool flying, float range = 0, CancellationToken externalCancel = default, Vector3? avoidCenter = null, float avoidRadius = 0)
	{
		if (_currentCTS == null)
			throw new Exception($"Can't initiate query - navmesh is not loaded");

		var combined = CancellationTokenSource.CreateLinkedTokenSource(_currentCTS.Token, externalCancel);
		++_numActivePathfinds;
		float? cameraForwardYaw = TryGetActiveCameraForwardYaw();
		return ExecuteWhenIdle(async cancel =>
		{
			using var autoDisposeCombined = combined;
			using var autoDecrementCounter = new OnDispose(() => --_numActivePathfinds);

			LogInfo($"Kicking off pathfind from {from} to {to}");
			combined.Token.ThrowIfCancellationRequested();
			int crowdRetryLevel = ConsumeCrowdRetryLevel(from, to);
			bool isMounted = Service.Condition[ConditionFlag.Mounted];
			var crowdContext = CaptureArrivalContext(to, crowdRetryLevel);
			var res = await Task.Run(() =>
			{
				combined.Token.ThrowIfCancellationRequested();
				if (Query == null)
					throw new Exception($"Can't pathfind, navmesh did not build successfully");
				Log($"Executing pathfind from {from} to {to}");
				if (flying)
					return Query.PathfindVolumeWithMeta(from, to, UseRaycasts, UseStringPulling, combined.Token, avoidCenter, avoidRadius, range, crowdContext, crowdRetryLevel, isMounted);
				IDtQueryFilter? filter = avoidRadius > 0 && avoidCenter is { } center && NavmeshQuery.SegmentEntersAvoid(from, to, center, avoidRadius)
					? new NavmeshQuery.AvoidRadiusFilter(center, avoidRadius) : null;
				return Query.PathfindMeshWithMeta(from, to, UseRaycasts, UseStringPulling, range, combined.Token, filter, cameraForwardYaw, avoidCenter, avoidRadius, crowdContext, crowdRetryLevel, isMounted);
			}, combined.Token);
			if (res.TargetCrowdRelocated && res.Waypoints.Count > 0)
				RecordCrowdRelocation(to, res.Waypoints[^1].Position);
			if (crowdRetryLevel == 1 && !res.TargetCrowdRelocated && FlatDistXZ(from, to) <= 2.5f)
				res = res with { CrowdRetryLevel = 2 };
			Log($"Pathfinding done: {res.Waypoints.Count} waypoints (dispersed={res.TargetDispersed}, crowdRelocated={res.TargetCrowdRelocated}, retry={res.CrowdRetryLevel}, volumeFallback={res.UsedVolumeFallback})");
			return res;
		}, combined.Token);
	}

	// The anchor (gathering node / NPC / object / aetheryte next to the destination) is always captured: arrival
	// dispersion uses it to never scatter a range arrival farther from that object than the caller's own point.
	// Other players are only passed along when crowd avoidance is enabled for that anchor kind and retries remain.
	private static ArrivalCrowdContext? CaptureArrivalContext(Vector3 to, int crowdRetryLevel)
	{
		var config = Service.Config;
		if (!config.EnableOrganicMovement)
			return null;

		var ctx = Gpu.DynamicEntityCostField.CaptureArrivalCrowdContext(to, includeGathering: true, includeInteractables: true);
		if (ctx is not { } c)
			return null;

		bool avoidForKind = c.Anchor is { } a
			? (a.Kind == ArrivalAnchorKind.GatheringPoint ? config.AvoidPlayersAtGatheringNodes : config.AvoidPlayersAtInteractables)
			: config.AvoidPlayersAtGatheringNodes || config.AvoidPlayersAtInteractables;
		if (crowdRetryLevel < 2 && avoidForKind)
			return c;

		// Crowd avoidance off for this anchor: keep only a real object anchor, without players.
		return c.Anchor is { Kind: not ArrivalAnchorKind.DestinationSpot } objAnchor ? new ArrivalCrowdContext(objAnchor, []) : null;
	}

	private static unsafe float? TryGetActiveCameraForwardYaw()
	{
		var camMgr = CameraManager.Instance();
		if (camMgr == null)
			return null;
		var cam = (CameraEx*)camMgr->GetActiveCamera();
		if (cam == null)
			return null;
		return cam->DirH + MathF.PI;
	}

	public async Task<List<Vector3>> QueryPathBasic(Vector3 from, Vector3 to, bool flying, float range = 0, CancellationToken externalCancel = default, Vector3? avoidCenter = null, float avoidRadius = 0)
	{
		var meta = await QueryPathWithMeta(from, to, flying, range, externalCancel, avoidCenter, avoidRadius);
		var result = meta.Waypoints;
		lock (_recentBasicPathsLock)
		{
			if (_recentBasicPaths.Count >= 4)
				_recentBasicPaths.RemoveAt(0);
			_recentBasicPaths.Add((result, to, range, meta.TargetCrowdRelocated, meta.CrowdRetryLevel, meta.UsedVolumeFallback, DateTime.UtcNow));
		}
		return [.. result.Select(w => w.Position)];
	}

	public bool TryRestoreRecentQueryPath(List<Waypoint> rawWaypoints, out List<Waypoint> restored)
		=> TryRestoreRecentQueryPath(rawWaypoints, out restored, out _, out _, out _, out _, out _);

	public bool TryRestoreRecentQueryPath(List<Waypoint> rawWaypoints, out List<Waypoint> restored, out Vector3 originalDest, out float originalRange, out bool wasCrowdRelocated, out int crowdRetryLevel, out bool usedVolumeFallback)
	{
		restored = rawWaypoints;
		originalDest = default;
		originalRange = 0f;
		wasCrowdRelocated = false;
		crowdRetryLevel = 0;
		usedVolumeFallback = false;
		if (rawWaypoints.Count == 0)
			return false;

		var now = DateTime.UtcNow;
		var firstPos = rawWaypoints[0].Position;
		var lastPos = rawWaypoints[^1].Position;

		lock (_recentBasicPathsLock)
		{
			for (int i = _recentBasicPaths.Count - 1; i >= 0; --i)
			{
				var (cached, cachedOrigDest, cachedOrigRange, cachedCrowdRelocated, cachedRetryLevel, cachedVolumeFallback, ts) = _recentBasicPaths[i];
				if ((now - ts).TotalSeconds > 15.0)
				{
					_recentBasicPaths.RemoveAt(i);
					continue;
				}
				if (cached.Count == 0 || Math.Abs(cached.Count - rawWaypoints.Count) > 2)
					continue;
				if (Vector3.DistanceSquared(lastPos, cached[^1].Position) > 0.25f * 0.25f)
					continue;

				bool firstMatches = Vector3.DistanceSquared(firstPos, cached[0].Position) <= 0.5f * 0.5f
					|| (cached.Count > 1 && Vector3.DistanceSquared(firstPos, cached[1].Position) <= 0.5f * 0.5f);
				if (!firstMatches)
					continue;

				restored = new List<Waypoint>(rawWaypoints.Count);
				for (int k = 0; k < rawWaypoints.Count; ++k)
				{
					var wp = rawWaypoints[k];
					var area = wp.Type;
					if (area == Navmesh.AreaId.Default)
					{
						for (int c = 0; c < cached.Count; ++c)
						{
							if (cached[c].Type != Navmesh.AreaId.Default
								&& Vector3.DistanceSquared(wp.Position, cached[c].Position) <= 0.05f * 0.05f)
							{
								area = cached[c].Type;
								break;
							}
						}
					}
					restored.Add(new Waypoint(wp.Position, area));
				}
				originalDest = cachedOrigDest;
				originalRange = cachedOrigRange;
				wasCrowdRelocated = cachedCrowdRelocated;
				crowdRetryLevel = cachedRetryLevel;
				usedVolumeFallback = cachedVolumeFallback;
				return true;
			}
		}

		return false;
	}

	// note: pixelSize should be power-of-2
	public (Vector3 min, Vector3 max) BuildBitmap(List<Vector3> starting, string filename, float pixelSize, AABB? mapBounds = null)
	{
		if (Navmesh == null || Query == null)
			throw new InvalidOperationException($"Can't build bitmap - navmesh creation is in progress");

		bool inBounds(Vector3 vert) => mapBounds is not AABB aabb || vert.X >= aabb.Min.X && vert.Y >= aabb.Min.Y && vert.Z >= aabb.Min.Z && vert.X <= aabb.Max.X && vert.Y <= aabb.Max.Y && vert.Z <= aabb.Max.Z;

		var startPolys = starting.Select(p => Query.FindNearestMeshPoly(p));
		var reachablePolys = Query.FindReachableMeshPolys([.. startPolys]);

		HashSet<long> polysInbounds = [];

		Vector3 min = new(1024), max = new(-1024);
		foreach (var p in reachablePolys)
		{
			Navmesh.Mesh.GetTileAndPolyByRefUnsafe(p, out var tile, out var poly);
			for (int i = 0; i < poly.vertCount; ++i)
			{
				var v = NavmeshBitmap.GetVertex(tile, poly.verts[i]);
				if (!inBounds(v))
					goto cont;

				min = Vector3.Min(min, v);
				max = Vector3.Max(max, v);
				//Service.Log.Debug($"{p:X}.{i}= {v}");
			}

			polysInbounds.Add(p);

		cont:;
		}
		//Service.Log.Debug($"bounds: {min}-{max}");

		var bitmap = new NavmeshBitmap(min, max, pixelSize);
		foreach (var p in polysInbounds)
		{
			bitmap.RasterizePolygon(Navmesh.Mesh, p);
		}
		bitmap.Save(filename);
		Service.Log.Debug($"Generated nav bitmap '{filename}' @ {string.Join(", ", starting)}: {bitmap.MinBounds}-{bitmap.MaxBounds}");
		return (bitmap.MinBounds, bitmap.MaxBounds);
	}

	public void Envelope(Vector3 starting)
	{
		if (Query == null || Navmesh == null)
			return;

		var startPoly = Query.FindNearestMeshPoly(starting);
		var reachablePolys = Query.FindReachableMeshPolys([startPoly]);

		using var mw = new MemoryStream();
		using (var b = new StreamWriter(mw))
		{
			foreach (var p in reachablePolys)
			{
				Navmesh.Mesh.GetTileAndPolyByRefUnsafe(p, out var tile, out var poly);
				for (var i = 0; i < poly.vertCount; i++)
				{
					var v = NavmeshBitmap.GetVertex(tile, poly.verts[i]);
					b.Write($"{v.X:f3},{v.Z:f3};");
				}
				b.Write("\n");
			}

			b.Flush();
		}
		ImGui.SetClipboardText(mw.GetBuffer());
	}

	private static unsafe byte GetHousingDivision(Lumina.Excel.Sheets.TerritoryType? terrRow)
	{
		if (terrRow?.TerritoryIntendedUse.RowId != 13)
			return 0;
		var hm = FFXIVClientStructs.FFXIV.Client.Game.HousingManager.Instance();
		return hm != null ? hm->GetCurrentDivision() : (byte)0;
	}

	// if non-empty string is returned, active layout is ready
	private unsafe string GetCurrentKey()
	{
		var layout = LayoutWorld.Instance()->ActiveLayout;
		if (layout == null || layout->InitState != 7 || layout->FestivalStatus is > 0 and < 5)
			return ""; // layout not ready

		var filter = LayoutUtils.FindFilter(layout);
		var filterKey = filter != null ? filter->Key : 0;

		var terrRow = Service.LuminaRow<Lumina.Excel.Sheets.TerritoryType>(filter != null ? filter->TerritoryTypeId : layout->TerritoryTypeId);

		// CE always has a festival layer (i hope). the non-festival layout is briefly loaded when entering the zone, which triggers a useless mesh build (which is also expensive because the zone is large)
		if (terrRow?.TerritoryIntendedUse.RowId == 60)
		{
			var fest = layout->ActiveFestivals[0];
			if (fest.Id == 0 && fest.Phase == 0)
				return "";
		}

		byte div = 0;
		if (terrRow?.TerritoryIntendedUse.RowId == 13)
		{
			if (Service.Condition[ConditionFlag.BetweenAreas] || Service.Condition[ConditionFlag.BetweenAreas51])
				return ""; // wait until the division transition fade completes

			div = GetHousingDivision(terrRow);
			if (div == 0)
				return "";

			// wait until ActiveLayout finishes swapping to the player's division (Main vs Subdivision are ~700-1000m apart)
			if (Service.ObjectTable.LocalPlayer is { } player && layout->LastUpdatedStreamingOrigin != Vector3.Zero && Vector3.DistanceSquared(layout->LastUpdatedStreamingOrigin, player.Position) > 400f * 400f)
				return "";
		}

		var sgs = LayoutUtils.GetZoneSharedGroupsEnabled(filter != null ? filter->TerritoryTypeId : layout->TerritoryTypeId);

		return $"{terrRow?.Bg}//{filterKey:X}//{LayoutUtils.FestivalsString(layout->ActiveFestivals)}//{string.Join('.', sgs)}{(div != 0 ? $"//div{div}" : "")}";
	}

	internal static unsafe string GetCacheKey(SceneDefinition scene)
	{
		// note: festivals are active globally, but majority of zones don't have festival-specific layers, so we only want real ones in the cache key
		var layout = LayoutWorld.Instance()->ActiveLayout;
		var filter = LayoutUtils.FindFilter(layout);
		var filterKey = filter != null ? filter->Key : 0;
		var terrId = filter != null ? filter->TerritoryTypeId : layout->TerritoryTypeId;
		var terrRow = Service.LuminaRow<Lumina.Excel.Sheets.TerritoryType>(terrId);

		static string numbers<T>(IEnumerable<T> nums) where T : INumber<T> => string.Join('.', nums.Select(n => n.ToString("X", CultureInfo.InvariantCulture)));

		var div = scene.HousingDivision != 0 ? scene.HousingDivision : GetHousingDivision(terrRow);

		return $"{terrRow?.Bg.ToString().Replace('/', '_')}__{filterKey:X}__{numbers(scene.FestivalLayers)}__{numbers(scene.ZoneSGs)}{(div != 0 ? $"__div{div}" : "")}";
	}

	private void ClearState()
	{
		if (_currentCTS == null)
			return; // already cleared

		var cts = _currentCTS;
		_currentCTS = null;
		CurrentCachePath = "";
		lock (_crowdRetryLock)
		{
			_lastCrowdRelocatedUtc = default;
			_crowdRelocationRejections = 0;
		}
		cts.Cancel();
		Log("Queueing state clear");
		ExecuteWhenIdle(() =>
		{
			Log("Clearing state");
			_numActivePathfinds = 0;
			cts.Dispose();
			OnNavmeshChanged?.Invoke(null, null);
			Query = null;
			Navmesh = null;
		}, default);
	}

	private Navmesh BuildNavmesh(SceneDefinition scene, string cacheKey, bool allowLoadFromCache, CancellationToken cancel)
	{
		Log($"Build task started: '{cacheKey}'");
		var customization = NavmeshCustomizationRegistry.ForTerritory(scene.TerritoryID);
		Log($"Customization for '{scene.TerritoryID}': {customization.GetType()}");

		var layers = scene.FestivalLayers.ToList();
		var cfg = Service.Config;
		var activeCacheDir = SharedMeshCache.ResolveCacheDirectory(_legacyCacheDir, cfg.UseSharedMeshCache, cfg.SharedCacheDirectory);
		var configFingerprint = SharedMeshCache.ComputeBuildConfigFingerprint(
			cfg.EnableGpuVoxelization,
			cfg.GpuCellSize,
			cfg.GpuCellHeight,
			cfg.EnableEsdfWallRepulsion,
			cfg.EnableOrganicMovement && cfg.EnableLedgeDropLinks);
		var cacheFileName = SharedMeshCache.GetCacheFileName(cacheKey, configFingerprint);

		var mesh = SharedMeshCache.GetOrBuild(
			activeCacheDir,
			_legacyCacheDir,
			cacheFileName,
			customization.Version,
			allowLoadFromCache,
			progress => _loadTaskProgress = progress,
			(reportProgress, ct) =>
			{
				var built = BuildUncachedNavmesh(scene, customization, reportProgress, ct);
				GCSettings.LargeObjectHeapCompactionMode = GCLargeObjectHeapCompactionMode.CompactOnce;
				GC.Collect(GC.MaxGeneration, GCCollectionMode.Aggressive, blocking: true, compacting: true);
				return built;
			},
			cancel,
			Log);

		customization.CustomizeMesh(mesh, layers);
		CurrentCachePath = Path.Combine(activeCacheDir.FullName, cacheFileName);
		Service.Telemetry.RecordEvent("zone.loaded", new()
		{
			["territoryId"] = scene.TerritoryID,
			["currentKey"] = CurrentKey,
			["cachePath"] = CurrentCachePath,
			["hasVolume"] = mesh.Volume != null,
			["hasEsdf2D"] = mesh.Esdf?.Has2D ?? false,
			["hasEsdf3D"] = mesh.Esdf?.Has3D ?? false,
		});
		_loadTaskProgress = 1.0f;
		return mesh;
	}

	[MethodImpl(MethodImplOptions.NoInlining)]
	private static Navmesh BuildUncachedNavmesh(SceneDefinition scene, NavmeshCustomization customization, Action<float> reportProgress, CancellationToken ct)
	{
		using var builder = new NavmeshBuilder(scene, customization);
		int totalTiles = builder.NumTilesX * builder.NumTilesZ;
		int finishedTiles = 0;
		builder.BuildTiles(() =>
		{
			int done = Interlocked.Increment(ref finishedTiles);
			reportProgress(Math.Clamp(done * 0.99f / totalTiles, 0f, 0.99f));
			ct.ThrowIfCancellationRequested();
		}, ct);
		return builder.Navmesh;
	}

	private void ExecuteWhenIdle(Action task, CancellationToken token)
	{
		var prev = _lastLoadQueryTask;
		_lastLoadQueryTask = Service.Framework.Run(async () =>
		{
			await prev.ConfigureAwait(ConfigureAwaitOptions.SuppressThrowing | ConfigureAwaitOptions.ContinueOnCapturedContext);
			_ = prev.Exception;
			task();
		}, token);
	}

	private void ExecuteWhenIdle(Func<CancellationToken, Task> task, CancellationToken token)
	{
		var prev = _lastLoadQueryTask;
		_lastLoadQueryTask = Service.Framework.Run(async () =>
		{
			await prev.ConfigureAwait(ConfigureAwaitOptions.SuppressThrowing | ConfigureAwaitOptions.ContinueOnCapturedContext);
			_ = prev.Exception;
			var t = task(token);
			await t.ConfigureAwait(ConfigureAwaitOptions.SuppressThrowing | ConfigureAwaitOptions.ContinueOnCapturedContext);
			LogTaskError(t);
		}, token);
	}

	private Task<T> ExecuteWhenIdle<T>(Func<CancellationToken, Task<T>> task, CancellationToken token)
	{
		var prev = _lastLoadQueryTask;
		var res = Service.Framework.Run(async () =>
		{
			await prev.ConfigureAwait(ConfigureAwaitOptions.SuppressThrowing | ConfigureAwaitOptions.ContinueOnCapturedContext);
			_ = prev.Exception;
			var t = task(token);
			await ((Task)t).ConfigureAwait(ConfigureAwaitOptions.SuppressThrowing | ConfigureAwaitOptions.ContinueOnCapturedContext);
			LogTaskError(t);
			return await t.ConfigureAwait(false);
		}, token);
		_lastLoadQueryTask = res;
		return res;
	}

	private static void Log(string message) => Service.Log.Debug($"[NavmeshManager] [{Environment.CurrentManagedThreadId}] {message}");
	private static void LogInfo(string message) => Service.Log.Info($"[NavmeshManager] [{Environment.CurrentManagedThreadId}] {message}");
	private static void LogTaskError(Task task)
	{
		if (task.IsFaulted)
			Service.Log.Error($"[NavmeshManager] Task failed with error: {task.Exception}");
	}

	public void Prune(IEnumerable<Vector3> points)
	{
		if (Navmesh == null || Query == null)
			throw new InvalidOperationException("can't prune, mesh is missing");

		var startPolys = points.Select(pt => Query.FindNearestMeshPoly(pt));
		Log($"seeding from start polys: {string.Join(", ", startPolys.Select(p => p.ToString("X")))}");
		var reachablePolys = Query.FindReachableMeshPolys([.. startPolys]);

		var pruneCount = 0;
		for (var i = 0; i < Navmesh.Mesh.GetMaxTiles(); i++)
		{
			var t = Navmesh.Mesh.GetTile(i);
			if (t.data?.header == null)
				continue;

			var prBase = Navmesh.Mesh.GetPolyRefBase(t);
			for (var j = 0; j < t.data.header.polyCount; j++)
			{
				var pref = prBase | (uint)j;
				if (Navmesh.Mesh.GetPolyFlags(pref, out var fl).Failed())
				{
					Log($"failed to fetch flags for {pref:X}");
					continue;
				}
				if (reachablePolys.Contains(pref))
				{
					if (Navmesh.Mesh.SetPolyFlags(pref, fl & ~Navmesh.FLAG_UNREACHABLE).Failed())
						Log($"failed to set flags for {pref:X}");
				}
				else
				{
					pruneCount++;
					if (Navmesh.Mesh.SetPolyFlags(pref, fl | Navmesh.FLAG_UNREACHABLE).Failed())
						Log($"failed to set flags for {pref:X}");
				}
			}
		}

		Log($"pruned {pruneCount} unreachable polygons");
	}
}
