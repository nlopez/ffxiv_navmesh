using DotRecast.Core.Numerics;
using DotRecast.Detour;
using Navmesh.Movement;
using Navmesh.NavVolume;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using System.Threading;

namespace Navmesh;

// UsedVolumeFallback: a ground request whose goal is suspended in water (no mesh to stand on) was answered with a
// volume path, so it must be followed in 3D even though the caller asked for ground movement.
public readonly record struct PathQueryResult(List<Waypoint> Waypoints, bool TargetDispersed, bool TargetCrowdRelocated = false, int CrowdRetryLevel = 0, bool UsedVolumeFallback = false);

public class NavmeshQuery
{
	private class IntersectQuery : IDtPolyQuery
	{
		public readonly List<long> Result = [];
		public void Process(DtMeshTile tile, DtPoly poly, long refs) => Result.Add(refs);
	}

	public class GoalRadiusHeuristic(float tolerance) : IDtQueryHeuristic
	{
		float IDtQueryHeuristic.GetCost(RcVec3f neighbourPos, RcVec3f endPos)
		{
			var dist = RcVec3f.Distance(neighbourPos, endPos) * DtDefaultQueryHeuristic.H_SCALE;
			return dist < tolerance ? -1 : dist;
		}
	}

	public class TeleportAwareFilter : IDtQueryFilter
	{
		private readonly DtQueryDefaultFilter _f = new();

		public float GetCost(RcVec3f pa, RcVec3f pb, long prevRef, DtMeshTile prevTile, DtPoly prevPoly, long curRef, DtMeshTile curTile, DtPoly curPoly, long nextRef, DtMeshTile nextTile, DtPoly nextPoly)
		{
			var cst = _f.GetCost(pa, pb, prevRef, prevTile, prevPoly, curRef, curTile, curPoly, nextRef, nextTile, nextPoly);

			var costMulti = 10f;

			var curArea = (Navmesh.AreaId)curPoly.GetArea();
			var nextArea = (Navmesh.AreaId)(nextPoly?.GetArea() ?? 0);

			if ((curArea ^ nextArea) == Navmesh.AreaId.Endpoint)
				costMulti = curArea switch
				{
					Navmesh.AreaId.Warp => 1,
					Navmesh.AreaId.ClientPath => 3,
					Navmesh.AreaId.Shortcut => 8,
					_ => costMulti
				};

			return cst * costMulti;
		}


		public virtual bool PassFilter(long refs, DtMeshTile tile, DtPoly poly) => true;
	}

	public class FloodFillAwareFilter : TeleportAwareFilter
	{
		public override bool PassFilter(long refs, DtMeshTile tile, DtPoly poly)
		{
			return (poly.flags & Navmesh.FLAG_UNREACHABLE) == 0;
		}
	}

	public static bool IsOneWayLedgeDrop(DtMeshTile? tile, DtPoly? poly, RcVec3f pa, RcVec3f pb)
	{
		if (tile?.data?.header == null || tile.data.offMeshCons == null || poly == null)
			return false;
		if (poly.GetPolyType() != DtPolyTypes.DT_POLYTYPE_OFFMESH_CONNECTION)
			return false;
		if ((Navmesh.AreaId)poly.GetArea() != Navmesh.AreaId.Default)
			return false;
		int ci = poly.index - tile.data.header.offMeshBase;
		if ((uint)ci >= (uint)tile.data.offMeshCons.Length)
			return false;
		if ((tile.data.offMeshCons[ci].flags & DtNavMesh.DT_OFFMESH_CON_BIDIR) != 0)
			return false;
		return pa.Y - pb.Y >= 0.70f;
	}

	public class FlyableLedgeDropFilter(IDtQueryFilter inner, Vector3? goalPos = null, float basePenalty = 600f, float nearGoalPenalty = 1500f, float nearGoalRadius = 12f) : IDtQueryFilter
	{
		private readonly IDtQueryFilter _inner = inner;
		private readonly Vector3? _goalPos = goalPos;
		private readonly float _basePenalty = basePenalty;
		private readonly float _nearGoalPenalty = nearGoalPenalty;
		private readonly float _nearGoalRadiusSq = nearGoalRadius * nearGoalRadius;

		public bool PassFilter(long refs, DtMeshTile tile, DtPoly poly)
			=> _inner.PassFilter(refs, tile, poly);

		public float GetCost(RcVec3f pa, RcVec3f pb, long prevRef, DtMeshTile prevTile, DtPoly prevPoly, long curRef, DtMeshTile curTile, DtPoly curPoly, long nextRef, DtMeshTile nextTile, DtPoly nextPoly)
		{
			float cost = _inner.GetCost(pa, pb, prevRef, prevTile, prevPoly, curRef, curTile, curPoly, nextRef, nextTile, nextPoly);
			if (IsOneWayLedgeDrop(curTile, curPoly, pa, pb))
			{
				float penalty = _basePenalty;
				if (_goalPos.HasValue)
				{
					float dx = pb.X - _goalPos.Value.X;
					float dz = pb.Z - _goalPos.Value.Z;
					if (dx * dx + dz * dz <= _nearGoalRadiusSq)
						penalty = _nearGoalPenalty;
				}
				return cost + penalty;
			}
			return cost;
		}
	}

	// rejects any polys that intersect a circle XZ. start/end must be outside or FindPath fails
	public class AvoidRadiusFilter(Vector3 center, float radius) : TeleportAwareFilter
	{
		private readonly float _cx = center.X;
		private readonly float _cz = center.Z;
		private readonly float _radius = radius;

		public override bool PassFilter(long refs, DtMeshTile tile, DtPoly poly)
		{
			if (poly.vertCount == 0)
				return true;

			float sumX = 0, sumZ = 0;
			for (int i = 0; i < poly.vertCount; ++i)
			{
				var vi = poly.verts[i] * 3;
				sumX += tile.data.verts[vi];
				sumZ += tile.data.verts[vi + 2];
			}
			var inv = 1f / poly.vertCount;
			var pcx = sumX * inv;
			var pcz = sumZ * inv;

			float extentSq = 0;
			for (int i = 0; i < poly.vertCount; ++i)
			{
				var vi = poly.verts[i] * 3;
				var dx = tile.data.verts[vi] - pcx;
				var dz = tile.data.verts[vi + 2] - pcz;
				extentSq = MathF.Max(extentSq, dx * dx + dz * dz);
			}

			var distX = pcx - _cx;
			var distZ = pcz - _cz;
			var dist = MathF.Sqrt(distX * distX + distZ * distZ);
			// treat poly as a disc around its center
			return dist >= _radius + MathF.Sqrt(extentSq);
		}
	}

	// true if XZ seg passes closer to center than allowed since you may start from inside 
	public static bool SegmentEntersAvoid(Vector3 from, Vector3 to, Vector3 center, float radius)
	{
		var abx = to.X - from.X;
		var abz = to.Z - from.Z;
		var lenSq = abx * abx + abz * abz;
		float t;
		if (lenSq < 1e-6f)
			t = 0;
		else
		{
			t = ((center.X - from.X) * abx + (center.Z - from.Z) * abz) / lenSq;
			t = Math.Clamp(t, 0f, 1f);
		}
		var dx = from.X + abx * t - center.X;
		var dz = from.Z + abz * t - center.Z;
		var fromDx = from.X - center.X;
		var fromDz = from.Z - center.Z;
		var minAllowedSq = MathF.Min(radius * radius, fromDx * fromDx + fromDz * fromDz);
		return dx * dx + dz * dz + 1e-3f < minAllowedSq;
	}

	public DtNavMeshQuery MeshQuery;
	public VoxelPathfind? VolumeQuery;
	public readonly Gpu.EsdfField? Esdf;
	public readonly Organic.PheromoneGrid Pheromones = new();
	private readonly IDtQueryFilter _filter = new DtQueryDefaultFilter();
	private readonly IDtQueryFilter _pathFilter = new TeleportAwareFilter();
	private readonly IDtQueryFilter _reachableFilter = new FloodFillAwareFilter();
	private readonly IDtQueryFilter _groundTailFilter;
	private readonly List<VolumePortal> _volumePortals;
	private readonly float? _diveCeilingY;

	public List<long> LastPath => _lastPath;
	private List<long> _lastPath = [];
	public string LastVolumeStage { get; private set; } = "";
	public ulong LastStartVoxel { get; private set; } = VoxelMap.InvalidVoxel;
	public ulong LastEndVoxel { get; private set; } = VoxelMap.InvalidVoxel;
	public bool LastVolumeReachedGoal { get; private set; }
	public List<Vector3> LastVolumeRawPoints { get; private set; } = [];

	public NavmeshQuery(Navmesh navmesh)
	{
		MeshQuery = new(navmesh.Mesh/*, s => Service.Log.Debug(s)*/);
		Esdf = navmesh.Esdf;
		if (navmesh.Volume != null)
			VolumeQuery = new(navmesh.Volume);
		_groundTailFilter = VolumeQuery != null ? new FlyableLedgeDropFilter(_reachableFilter) : _reachableFilter;
		_volumePortals = navmesh.VolumePortals ?? [];
		_diveCeilingY = !float.IsNaN(navmesh.DiveCeilingY) ? navmesh.DiveCeilingY : null;
	}

	public List<Waypoint> PathfindMesh(Vector3 from, Vector3 to, bool useRaycast, bool useStringPulling, float range, CancellationToken cancel, IDtQueryFilter? filter = null, float? cameraForwardYaw = null, Vector3? avoidCenter = null, float avoidRadius = 0)
		=> PathfindMeshWithMeta(from, to, useRaycast, useStringPulling, range, cancel, filter, cameraForwardYaw, avoidCenter, avoidRadius).Waypoints;

	// Range request next to a real object (node / NPC / event object / aetheryte): the arrival sampler must run even with
	// dispersion off, so it can pin the arrival instead of stopping short on the far side of the caller's point.
	private static bool HasRangeArrivalAnchor(ArrivalCrowdContext? crowdContext, float range)
		=> range > 0f && crowdContext is { Anchor: { Kind: not ArrivalAnchorKind.DestinationSpot } };

	public PathQueryResult PathfindMeshWithMeta(Vector3 from, Vector3 to, bool useRaycast, bool useStringPulling, float range, CancellationToken cancel, IDtQueryFilter? filter = null, float? cameraForwardYaw = null, Vector3? avoidCenter = null, float avoidRadius = 0, ArrivalCrowdContext? crowdContext = null, int crowdRetryLevel = 0, bool isMounted = false)
	{
		filter ??= _pathFilter;
		var cfg = NavRuntime.GetOrganicConfig();
		var rng = Random.Shared;

		var targetPos = to;
		bool targetDispersed = false;
		bool targetCrowdRelocated = false;
		bool hasArrivalCrowd = crowdRetryLevel < 2 && crowdContext is { Anchor: { } anchor, OtherPlayers.Length: > 0 } && cfg.ShouldAvoidPlayersAt(anchor.Kind);
		if (cfg.EnableOrganicMovement && (cfg.EnableArrivalDispersion || hasArrivalCrowd || HasRangeArrivalAnchor(crowdContext, range)))
		{
			(targetPos, targetDispersed, targetCrowdRelocated) = Organic.ArrivalDispersion.SampleGroundTarget(MeshQuery, _reachableFilter, from, to, range, cfg, rng, avoidCenter, avoidRadius, Esdf, crowdContext, crowdRetryLevel, isMounted);
		}

		var startRef = FindNearestMeshPoly(from);
		var endRef = FindNearestMeshPoly(targetPos);
		if (endRef == 0 && targetDispersed)
		{
			targetPos = to;
			targetDispersed = false;
			targetCrowdRelocated = false;
			endRef = FindNearestMeshPoly(targetPos);
		}
		NavRuntime.LogDebug($"[pathfind] poly {startRef:X} -> {endRef:X}");
		if (endRef == 0 && IsSuspendedUnderwaterGoal(to))
		{
			// e.g. a swarm or school mid-water: walking can never get there, only swimming/diving through the volume can
			NavRuntime.LogDebug($"[pathfind] ground goal {to} is suspended underwater with no mesh nearby; falling back to volume pathfind");
			var volumeRes = PathfindVolumeWithMeta(from, to, useRaycast, useStringPulling, cancel, avoidCenter, avoidRadius, range, crowdContext, crowdRetryLevel, isMounted);
			if (volumeRes.Waypoints.Count > 0)
				return volumeRes with { UsedVolumeFallback = true };
		}
		if (startRef == 0 || endRef == 0)
		{
			NavRuntime.LogError($"Failed to find a path from {from} ({startRef:X}) to {targetPos} ({endRef:X}): failed to find polygon on a mesh");
			RecordFailedMeshQuery(from, to, targetPos, targetDispersed, range, avoidCenter, avoidRadius, 0);
			return new([], false, false, crowdRetryLevel);
		}

		var timer = Timer.Create();
		_lastPath.Clear();
		float effectiveRange = targetDispersed ? 0f : range;
		var opt = new DtFindPathOption(effectiveRange > 0 ? new GoalRadiusHeuristic(effectiveRange) : DtDefaultQueryHeuristic.Default, useRaycast ? DtFindPathOptions.DT_FINDPATH_ANY_ANGLE : 0, useRaycast ? float.MaxValue : 0);
		var endPos = targetPos.SystemToRecast();

		bool avoidLedgeDrops = VolumeQuery != null;
		if (avoidLedgeDrops)
			filter = new FlyableLedgeDropFilter(filter, targetPos);

		if (cfg.EnableOrganicMovement)
		{
			var simplex = Organic.RotatedSimplexField.CreateRandom(rng, cfg.SimplexWavelength);
			var phero = Pheromones.CreateSnapshot(cfg.PheromoneDecaySeconds);
			var organicFilter = new Organic.OrganicQueryFilter(filter, cfg, simplex, phero);
			var corridor = Organic.HomotopySampler.FindCorridor(MeshQuery, startRef, endRef, from.SystemToRecast(), endPos, organicFilter, opt, cfg, cameraForwardYaw, rng, avoidLedgeDrops);
			_lastPath.AddRange(corridor);
		}
		else
		{
			MeshQuery.FindPath(startRef, endRef, from.SystemToRecast(), endPos, filter, ref _lastPath, opt);
		}

		if (_lastPath.Count == 0)
		{
			NavRuntime.LogError($"Failed to find a path from {from} ({startRef:X}) to {targetPos} ({endRef:X}): failed to find path on mesh");
			RecordFailedMeshQuery(from, to, targetPos, targetDispersed, range, avoidCenter, avoidRadius, timer.Elapsed().TotalMilliseconds);
			return new([], false, false, crowdRetryLevel);
		}
		NavRuntime.LogDebug($"Pathfind took {timer.Elapsed().TotalSeconds:f3}s: {string.Join(", ", _lastPath.Select(r => r.ToString("X")))}");

		cancel.ThrowIfCancellationRequested();

		List<Waypoint> res;
		if (useStringPulling)
		{
			List<Waypoint>? relaxed = null;
			if (cfg.EnableOrganicMovement && cfg.EnableElasticRelaxation)
				relaxed = Organic.ElasticPortalRelaxer.RelaxPath(MeshQuery, from, targetPos, _lastPath, cfg, rng, avoidCenter, avoidRadius, Esdf);

			if (relaxed != null)
			{
				res = relaxed;
			}
			else
			{
				var straightPath = new List<DtStraightPath>();
				var success = MeshQuery.FindStraightPath(from.SystemToRecast(), endPos, _lastPath, ref straightPath, 1024, 0);
				if (success.Failed())
					NavRuntime.LogError($"Failed to find a path from {from} ({startRef:X}) to {targetPos} ({endRef:X}): failed to find straight path ({success.Value:X})");
				res = straightPath.Select(p => new Waypoint(p.pos.RecastToSystem(), GetAreaId(p.refs))).ToList();
				res.Add(new(targetPos));
			}
		}
		else
		{
			res = _lastPath.Select(r => new Waypoint(MeshQuery.GetAttachedNavMesh().GetPolyCenter(r).RecastToSystem(), GetAreaId(r))).ToList();
			res.Add(new(targetPos));
		}

		NavRuntime.OnPathQuery?.Invoke(new(
			"query.mesh",
			from,
			to,
			targetPos,
			targetDispersed,
			Flying: false,
			range,
			avoidCenter,
			avoidRadius,
			timer.Elapsed().TotalMilliseconds,
			ReachedGoal: _lastPath.Count > 0,
			UsedFallback: false,
			RawPoints: null,
			FinalPoints: res.Select(w => w.Position).ToList()));

		return new(res, targetDispersed, targetCrowdRelocated, crowdRetryLevel);
	}

	// Failed ground queries used to leave no trace in telemetry dumps, only "got 0 points" on the caller's side.
	private static void RecordFailedMeshQuery(Vector3 from, Vector3 to, Vector3 targetPos, bool targetDispersed, float range, Vector3? avoidCenter, float avoidRadius, double elapsedMs)
		=> NavRuntime.OnPathQuery?.Invoke(new("query.mesh", from, to, targetPos, targetDispersed, Flying: false, range, avoidCenter, avoidRadius, elapsedMs, ReachedGoal: false, UsedFallback: false, RawPoints: null, FinalPoints: []));

	// True when a goal hangs in open water below the zone's dive ceiling with no walkable mesh around it, but with open
	// volume next to it (the same voxel search the volume pathfinder uses): a ground path cannot end there, a
	// swim/dive path through the volume can.
	public bool IsSuspendedUnderwaterGoal(Vector3 p)
	{
		if (VolumeQuery == null || _diveCeilingY is not { } ceilingY || p.Y >= ceilingY)
			return false;
		if (FindNearestMeshPoly(p) != 0)
			return false;
		return FindNearestVolumeVoxel(p) != VoxelMap.InvalidVoxel;
	}

	private Navmesh.AreaId GetAreaId(long refs)
	{
		MeshQuery.GetAttachedNavMesh().GetPolyArea(refs, out var area);
		return (Navmesh.AreaId)area;
	}

	public List<Waypoint> PathfindVolume(Vector3 from, Vector3 to, bool useRaycast, bool useStringPulling, CancellationToken cancel, Vector3? avoidCenter = null, float avoidRadius = 0, float range = 0)
		=> PathfindVolumeWithMeta(from, to, useRaycast, useStringPulling, cancel, avoidCenter, avoidRadius, range).Waypoints;

	private readonly record struct VolumeSearchBudget(
		int PrimaryMaxSteps,
		int CoarseMaxExpanded,
		int CoarseMaxStagnation,
		int OctreeMaxPops,
		int UnweightedMaxSteps,
		bool AllowUnweightedRetry);

	private static readonly VolumeSearchBudget StandardVolumeBudget = new(
		PrimaryMaxSteps: 50_000,
		CoarseMaxExpanded: 12_000,
		CoarseMaxStagnation: 4_000,
		OctreeMaxPops: 140_000,
		UnweightedMaxSteps: 30_000,
		AllowUnweightedRetry: true);

	private static readonly VolumeSearchBudget RecoveryVolumeBudget = new(
		PrimaryMaxSteps: 25_000,
		CoarseMaxExpanded: 8_000,
		CoarseMaxStagnation: 3_000,
		OctreeMaxPops: 70_000,
		UnweightedMaxSteps: 0,
		AllowUnweightedRetry: false);

	private static readonly VolumeSearchBudget PortalZoneInitialBudget = new(
		PrimaryMaxSteps: 4_000,
		CoarseMaxExpanded: 6_000,
		CoarseMaxStagnation: 2_000,
		OctreeMaxPops: 0,
		UnweightedMaxSteps: 0,
		AllowUnweightedRetry: false);

	public PathQueryResult PathfindVolumeWithMeta(Vector3 from, Vector3 to, bool useRaycast, bool useStringPulling, CancellationToken cancel, Vector3? avoidCenter = null, float avoidRadius = 0, float range = 0, ArrivalCrowdContext? crowdContext = null, int crowdRetryLevel = 0, bool isMounted = false)
	{
		LastVolumeStage = "";
		LastStartVoxel = VoxelMap.InvalidVoxel;
		LastEndVoxel = VoxelMap.InvalidVoxel;
		LastVolumeReachedGoal = false;
		LastVolumeRawPoints = [];

		if (VolumeQuery == null)
		{
			LastVolumeStage = "failed_no_volume";
			NavRuntime.LogError($"Navmesh was built without volume, MoveTo failed");
			return new([], false, false, crowdRetryLevel);
		}

		var cfg = NavRuntime.GetOrganicConfig();
		var rng = Random.Shared;

		var targetPos = to;
		bool targetDispersed = false;
		bool targetCrowdRelocated = false;
		bool hasArrivalCrowd = crowdRetryLevel < 2 && crowdContext is { Anchor: { } anchor, OtherPlayers.Length: > 0 } && cfg.ShouldAvoidPlayersAt(anchor.Kind);
		if (cfg.EnableOrganicMovement && (cfg.EnableArrivalDispersion || hasArrivalCrowd || HasRangeArrivalAnchor(crowdContext, range)))
		{
			(targetPos, targetDispersed, targetCrowdRelocated) = Organic.ArrivalDispersion.SampleFlightTarget(VolumeQuery.Volume, MeshQuery, _reachableFilter, from, to, range, cfg, rng, avoidCenter, avoidRadius, Esdf, crowdContext, crowdRetryLevel, isMounted);
		}

		var startVoxel = FindNearestVolumeVoxel(from);
		var endVoxel = FindNearestVolumeVoxel(targetPos);
		if (endVoxel == VoxelMap.InvalidVoxel && targetDispersed)
		{
			targetPos = to;
			targetDispersed = false;
			targetCrowdRelocated = false;
			endVoxel = FindNearestVolumeVoxel(targetPos);
		}
		Vector3 activeStartPos = from;
		bool endVoxelRecoveredFromInvalid = false;
		bool triedCoveredFromCurrentStart = false;
		var timer = Timer.Create();

		if (startVoxel == VoxelMap.InvalidVoxel
			&& TryFindOpenAirRecoveryVoxel(from, from.Y - 0.5f, isGoal: false, isExcluded: null, out var openStartVoxel, out var openStartPos))
		{
			NavRuntime.LogDebug($"[pathfind] start voxel invalid at {from}; recovered open-air start voxel {openStartVoxel:X} at {openStartPos}");
			startVoxel = openStartVoxel;
			activeStartPos = openStartPos;
		}

		Organic.FlightProfile? flightProfile = null;
		if (startVoxel != VoxelMap.InvalidVoxel && cfg.EnableOrganicMovement && (cfg.EnableAnisotropicFlight || cfg.EnableSimplexPheromone))
		{
			var simplex = Organic.RotatedSimplexField.CreateRandom(rng, cfg.SimplexWavelength);
			var phero = Pheromones.CreateSnapshot(cfg.PheromoneDecaySeconds);
			flightProfile = new Organic.FlightProfile(VolumeQuery.Volume, activeStartPos, targetPos, cfg, simplex, phero, Esdf, _diveCeilingY);
		}

		if (endVoxel == VoxelMap.InvalidVoxel)
		{
			if (startVoxel != VoxelMap.InvalidVoxel)
			{
				triedCoveredFromCurrentStart = true;
				if (TryBuildCoveredGroundLandingPath(activeStartPos, to, targetPos, targetDispersed, startVoxel, useRaycast, range, cancel, avoidCenter, avoidRadius, cfg, flightProfile, timer, out var invalidEndCoveredResult, crowdContext: crowdContext))
					return invalidEndCoveredResult with { TargetCrowdRelocated = targetCrowdRelocated, CrowdRetryLevel = crowdRetryLevel };
			}

			var endFloor = FindNearestPointOnMesh(targetPos, halfExtentXZ: 1.5f, halfExtentY: 3.5f, allowUnreachable: true);
			float endFloorGuardY = endFloor.HasValue ? MathF.Min(targetPos.Y, endFloor.Value.Y) : targetPos.Y - 0.5f;
			if (TryFindOpenAirRecoveryVoxel(targetPos, endFloorGuardY, isGoal: true, isExcluded: null, out var openEndVoxel, out var openEndPos))
			{
				NavRuntime.LogDebug($"[pathfind] end voxel invalid at {targetPos}; recovered open-air end voxel {openEndVoxel:X} at {openEndPos}");
				endVoxel = openEndVoxel;
				endVoxelRecoveredFromInvalid = true;
			}
		}

		LastStartVoxel = startVoxel;
		LastEndVoxel = endVoxel;
		NavRuntime.LogDebug($"[pathfind] voxel {startVoxel:X} -> {endVoxel:X}");
		if (startVoxel == VoxelMap.InvalidVoxel || endVoxel == VoxelMap.InvalidVoxel)
		{
			LastVolumeStage = "failed_no_voxel";
			NavRuntime.LogError($"Failed to find a path from {from} ({startVoxel:X}) to {targetPos} ({endVoxel:X}): failed to find empty voxel");
			return new([], false, false, crowdRetryLevel);
		}

		if (!triedCoveredFromCurrentStart && !IsGroundGoalVoxelDirectlyAccessible(targetPos, endVoxel))
		{
			triedCoveredFromCurrentStart = true;
			if (TryBuildCoveredGroundLandingPath(activeStartPos, to, targetPos, targetDispersed, startVoxel, useRaycast, range, cancel, avoidCenter, avoidRadius, cfg, flightProfile, timer, out var coveredResult, crowdContext: crowdContext))
				return coveredResult with { TargetCrowdRelocated = targetCrowdRelocated, CrowdRetryLevel = crowdRetryLevel };
		}

		ulong origStartVoxel = startVoxel;
		var initialBudget = _volumePortals.Count > 0 ? PortalZoneInitialBudget : StandardVolumeBudget;
		var voxelPath = FindVolumePathWithFallback(startVoxel, endVoxel, activeStartPos, targetPos, useRaycast, cancel, avoidCenter, avoidRadius, flightProfile, out bool reachedGoal, out bool usedFallback, out bool nodeSpanUsedFallback, initialBudget, allowOctreeFallback: _volumePortals.Count == 0);
		string primaryStage = LastVolumeStage;
		bool startOctreeDisconnected = VolumeQuery.LastOctreeStartDisconnected;
		bool endOctreeDisconnected = VolumeQuery.LastOctreeEndDisconnected;

		if (!reachedGoal && _volumePortals.Count > 0)
		{
			int origNodeCount = VolumeQuery.NodeSpan.Length;
			if (TryBuildVolumePortalPath(activeStartPos, to, targetPos, targetDispersed, startVoxel, endVoxel, useRaycast, range, cancel, avoidCenter, avoidRadius, cfg, timer, out var portalResult))
				return portalResult with { TargetCrowdRelocated = targetCrowdRelocated, CrowdRetryLevel = crowdRetryLevel };

			if (origNodeCount > 256)
			{
				var octreePath = VolumeQuery.FindPathOctreeFallback(startVoxel, endVoxel, activeStartPos, targetPos, cancel, avoidCenter, avoidRadius, maxPops: StandardVolumeBudget.OctreeMaxPops);
				startOctreeDisconnected = VolumeQuery.LastOctreeStartDisconnected || startOctreeDisconnected;
				endOctreeDisconnected = VolumeQuery.LastOctreeEndDisconnected || endOctreeDisconnected;
				if (octreePath.Count > 0)
				{
					NavRuntime.LogDebug($"[pathfind] post-portal octree fallback reached goal voxel {endVoxel:X} ({octreePath.Count} pts)");
					voxelPath = octreePath;
					reachedGoal = true;
					usedFallback = true;
					LastVolumeStage = "octree_bidir";
					primaryStage = LastVolumeStage;
				}
			}

			if (!reachedGoal && !VolumeQuery.LastOctreeRan && flightProfile != null && StandardVolumeBudget.AllowUnweightedRetry)
			{
				NavRuntime.LogDebug($"[pathfind] post-portal weighted flight A* did not reach goal voxel {endVoxel:X}; retrying unweighted");
				var fallbackPath = VolumeQuery.FindPath(startVoxel, endVoxel, activeStartPos, targetPos, useRaycast, false, cancel, avoidCenter, avoidRadius, flightProfile: null, maxSteps: 15_000);
				nodeSpanUsedFallback = true;
				reachedGoal = VolumeQuery.ReachedGoal;
				if (fallbackPath.Count > 0 && (reachedGoal || voxelPath.Count == 0))
				{
					voxelPath = fallbackPath;
					usedFallback = true;
					LastVolumeStage = "unweighted";
					primaryStage = LastVolumeStage;
				}
			}
		}

		if (!reachedGoal && (VolumeQuery.NodeSpan.Length <= 256 || startOctreeDisconnected))
		{
			var trappedVoxels = new HashSet<ulong>(VolumeQuery.NodeSpan.Length + 1) { startVoxel };
			if (VolumeQuery.NodeSpan.Length <= 256)
			{
				foreach (ref readonly var node in VolumeQuery.NodeSpan)
					trappedVoxels.Add(node.Voxel);
			}

			Func<ulong, bool> isStartExcluded = v =>
				trappedVoxels.Contains(v) || (startOctreeDisconnected && VolumeQuery.IsVoxelInLastOctreeClosedF(v));

			var startFloor = FindNearestPointOnMesh(from, halfExtentXZ: 1.5f, halfExtentY: 3.5f, allowUnreachable: true);
			float startFloorGuardY = startFloor.HasValue ? MathF.Min(from.Y, startFloor.Value.Y) : from.Y - 0.5f;

			ulong retryStartVoxel = VoxelMap.InvalidVoxel;
			Vector3 retryStartPos = from;
			if (!TryFindOpenAirRecoveryVoxel(from, startFloorGuardY, isGoal: false, isStartExcluded, out retryStartVoxel, out retryStartPos))
			{
				retryStartVoxel = FindNearestVolumeVoxel(from, halfExtentXZ: 10f, halfExtentY: 8f, excludedVoxels: trappedVoxels, maxScore: 5000f);
				if (retryStartVoxel != VoxelMap.InvalidVoxel)
					retryStartPos = VoxelSearch.FindClosestVoxelPoint(VolumeQuery.Volume, retryStartVoxel, from, 0.1f);
			}

			if (retryStartVoxel != VoxelMap.InvalidVoxel)
			{
				NavRuntime.LogDebug($"[pathfind] volume search from {startVoxel:X} stalled (nodes={VolumeQuery.NodeSpan.Length}, octreeStartDisc={startOctreeDisconnected}); retrying from open-air start voxel {retryStartVoxel:X}");
				var retryPath = FindVolumePathWithFallback(retryStartVoxel, endVoxel, retryStartPos, targetPos, useRaycast, cancel, avoidCenter, avoidRadius, flightProfile, out bool retryReachedGoal, out bool retryUsedFallback, out bool retryNodeSpanUsedFallback, RecoveryVolumeBudget);
				nodeSpanUsedFallback = retryNodeSpanUsedFallback;
				endOctreeDisconnected = VolumeQuery.LastOctreeEndDisconnected || endOctreeDisconnected;
				if (retryPath.Count > 0 && (retryReachedGoal || voxelPath.Count == 0 || Vector3.DistanceSquared(retryPath[^1].p, targetPos) < Vector3.DistanceSquared(voxelPath[^1].p, targetPos)))
				{
					startVoxel = retryStartVoxel;
					activeStartPos = retryStartPos;
					LastStartVoxel = startVoxel;
					voxelPath = retryPath;
					reachedGoal = retryReachedGoal;
					usedFallback = retryUsedFallback;
					LastVolumeStage = "trapped_start_retry";
					if (startVoxel != origStartVoxel)
						triedCoveredFromCurrentStart = false;
				}
				else
				{
					LastVolumeStage = primaryStage;
				}
			}
		}

		if (!reachedGoal && startVoxel != origStartVoxel && !triedCoveredFromCurrentStart)
		{
			triedCoveredFromCurrentStart = true;
			if (TryBuildCoveredGroundLandingPath(activeStartPos, to, targetPos, targetDispersed, startVoxel, useRaycast, range, cancel, avoidCenter, avoidRadius, cfg, flightProfile, timer, out var recoveredCoveredResult, excludeLastOctreeClosedB: endOctreeDisconnected, allowGroundGuided: true, fallbackApproachPos: voxelPath.Count > 0 ? voxelPath[^1].p : null, crowdContext: crowdContext))
				return recoveredCoveredResult with { TargetCrowdRelocated = targetCrowdRelocated, CrowdRetryLevel = crowdRetryLevel };
		}

		bool goalRecoveredToAir = false;
		Vector3 goalRecoveredFinalEndPos = default;
		bool goalRecoveredAppendFinal = false;

		if (voxelPath.Count > 0)
			NavRuntime.LogDebug($"Pathfind took {timer.Elapsed().TotalSeconds:f3}s: {string.Join(", ", voxelPath.Select(r => $"{r.p} {r.voxel:X}"))}");

		if (!reachedGoal && voxelPath.Count > 0)
		{
			var rawVoxelPts = voxelPath.Select(r => r.p).ToList();
			if (TryBuildObstructedLandingTail(targetPos, range, rawVoxelPts, maxAnchorIdx: rawVoxelPts.Count - 1, maxWalkLen: 35.0f, avoidCenter, avoidRadius, cfg, out int airEndIdx, out var hoverPt, out var landPos, out var landVoxel, out var groundTail, out bool snappedToExterior, crowdContext: crowdContext))
			{
				var rawAirPts = new List<Vector3>(airEndIdx + 3);
				for (int i = 0; i <= airEndIdx; ++i)
					rawAirPts.Add(voxelPath[i].p);
				if (hoverPt.HasValue)
					rawAirPts.Add(hoverPt.Value);
				rawAirPts.Add(landPos);

				var airPts = cfg.EnableOrganicMovement && cfg.EnableFlightSmoothing
					? Organic.FlightTrajectorySmoother.Smooth(VolumeQuery.Volume, rawAirPts, cfg, avoidCenter, avoidRadius, Esdf, startVoxel, landVoxel, goalFloorY: landPos.Y, diveCeilingY: _diveCeilingY)
					: rawAirPts;

				if (airPts.Count >= 2 && Organic.FlightTrajectorySmoother.HasFinalDescentObstacle(VolumeQuery.Volume, Esdf, airPts[^2], airPts[^1]))
					airPts = rawAirPts;

				var hybridWaypoints = new List<Waypoint>(airPts.Count + groundTail.Count);
				for (int i = 0; i < airPts.Count - 1; ++i)
					hybridWaypoints.Add(new(airPts[i]));
				hybridWaypoints.Add(new(landPos, Navmesh.AreaId.LandingTransition));
				for (int i = 0; i < groundTail.Count; ++i)
					hybridWaypoints.Add(new(groundTail[i]));

				var rawCombined = new List<Vector3>(rawAirPts.Count + groundTail.Count);
				rawCombined.AddRange(rawAirPts);
				rawCombined.AddRange(groundTail);

				var finalCombined = hybridWaypoints.Select(w => w.Position).ToList();
				bool resultDispersed = targetDispersed || snappedToExterior;

				LastVolumeStage = "obstructed_tail";
				LastVolumeReachedGoal = true;
				LastVolumeRawPoints = rawCombined;

				NavRuntime.OnPathQuery?.Invoke(new(
					"query.volume",
					from,
					to,
					targetPos,
					resultDispersed,
					Flying: true,
					range,
					avoidCenter,
					avoidRadius,
					timer.Elapsed().TotalMilliseconds,
					ReachedGoal: true,
					usedFallback,
					rawCombined,
					finalCombined));

				return new(hybridWaypoints, resultDispersed, targetCrowdRelocated, crowdRetryLevel);
			}
		}

		if (!reachedGoal && endOctreeDisconnected && !triedCoveredFromCurrentStart)
		{
			triedCoveredFromCurrentStart = true;
			if (TryBuildCoveredGroundLandingPath(activeStartPos, to, targetPos, targetDispersed, startVoxel, useRaycast, range, cancel, avoidCenter, avoidRadius, cfg, flightProfile, timer, out var discCoveredResult, excludeLastOctreeClosedB: true, allowGroundGuided: true, fallbackApproachPos: voxelPath.Count > 0 ? voxelPath[^1].p : null, crowdContext: crowdContext))
				return discCoveredResult with { TargetCrowdRelocated = targetCrowdRelocated, CrowdRetryLevel = crowdRetryLevel };
		}

		if (!reachedGoal && voxelPath.Count > 0 && TryRecoverSolidGoalFromVisitedNodes(targetPos, endVoxel, out ulong recoveredEndVoxel, out var recoveredPath, out float recoveredDist))
		{
			NavRuntime.LogDebug($"[pathfind] goal voxel {endVoxel:X} around solid target {targetPos} was unreachable; using visited reachable neighbor {recoveredEndVoxel:X} (dist={recoveredDist:f2}m)");
			endVoxel = recoveredEndVoxel;
			LastEndVoxel = endVoxel;
			voxelPath = recoveredPath;
			reachedGoal = true;
			usedFallback = nodeSpanUsedFallback;
			LastVolumeStage = "visited_recovery";
		}

		if (!reachedGoal)
		{
			var goalFloor = FindNearestPointOnMesh(targetPos, halfExtentXZ: 1.5f, halfExtentY: 3.5f, allowUnreachable: true);
			float goalFloorGuardY = goalFloor.HasValue ? MathF.Min(targetPos.Y, goalFloor.Value.Y) : targetPos.Y - 0.5f;
			bool curOctreeEndDisc = VolumeQuery.LastOctreeEndDisconnected;
			ulong origEndVoxel = endVoxel;
			Func<ulong, bool> isGoalExcluded = v =>
				v == origEndVoxel || (curOctreeEndDisc && VolumeQuery.IsVoxelInLastOctreeClosedB(v));

			if (TryFindOpenAirRecoveryVoxel(targetPos, goalFloorGuardY, isGoal: true, isGoalExcluded, out ulong recEndVoxel, out var recEndPos))
			{
				NavRuntime.LogDebug($"[pathfind] goal voxel {endVoxel:X} unreachable (octreeEndDisc={endOctreeDisconnected}); retrying to open-air recovery voxel {recEndVoxel:X} at {recEndPos}");
				var goalRetryPath = FindVolumePathWithFallback(startVoxel, recEndVoxel, activeStartPos, recEndPos, useRaycast, cancel, avoidCenter, avoidRadius, flightProfile, out bool goalRetryReached, out bool goalRetryUsedFallback, out _, RecoveryVolumeBudget);
				if (goalRetryReached && goalRetryPath.Count > 0)
				{
					if (TryResolveGoalOpenRecoveryEndpoint(recEndVoxel, recEndPos, targetPos, out var recFinalEndPos, out bool appendFinal))
					{
						endVoxel = recEndVoxel;
						LastEndVoxel = endVoxel;
						voxelPath = goalRetryPath;
						reachedGoal = true;
						usedFallback = goalRetryUsedFallback;
						LastVolumeStage = "goal_open_recovery";
						goalRecoveredToAir = true;
						goalRecoveredFinalEndPos = recFinalEndPos;
						goalRecoveredAppendFinal = appendFinal;
					}
					else
					{
						var recAirPts = goalRetryPath.Select(r => r.p).ToList();
						if (Vector3.DistanceSquared(recAirPts[^1], recEndPos) > 0.25f)
							recAirPts.Add(recEndPos);

						if (TryBuildObstructedLandingTail(targetPos, range, recAirPts, maxAnchorIdx: recAirPts.Count - 1, maxWalkLen: 40.0f, avoidCenter, avoidRadius, cfg, out int obsAirEndIdx, out var obsHoverPt, out var obsLandPos, out var obsLandVoxel, out var obsGroundTail, out bool obsSnappedToExterior, crowdContext: crowdContext))
						{
							var rawAirPts = new List<Vector3>(obsAirEndIdx + 3);
							for (int i = 0; i <= obsAirEndIdx; ++i)
								rawAirPts.Add(recAirPts[i]);
							if (obsHoverPt.HasValue)
								rawAirPts.Add(obsHoverPt.Value);
							rawAirPts.Add(obsLandPos);

							var landFloorCheck = CreateWalkableLandingFloorCheck(obsLandPos, obsLandPos.Y);
							var airPts = cfg.EnableOrganicMovement && cfg.EnableFlightSmoothing
								? Organic.FlightTrajectorySmoother.Smooth(VolumeQuery.Volume, rawAirPts, cfg, avoidCenter, avoidRadius, Esdf, startVoxel, obsLandVoxel, goalFloorY: obsLandPos.Y, isWalkableLandingFloor: landFloorCheck, diveCeilingY: _diveCeilingY)
								: rawAirPts;

							if (airPts.Count >= 2 && Organic.FlightTrajectorySmoother.HasFinalDescentObstacle(VolumeQuery.Volume, Esdf, airPts[^2], airPts[^1]))
								airPts = rawAirPts;

							var hybridWaypoints = new List<Waypoint>(airPts.Count + obsGroundTail.Count);
							for (int i = 0; i < airPts.Count - 1; ++i)
								hybridWaypoints.Add(new(airPts[i]));
							hybridWaypoints.Add(new(obsLandPos, Navmesh.AreaId.LandingTransition));
							for (int i = 0; i < obsGroundTail.Count; ++i)
								hybridWaypoints.Add(new(obsGroundTail[i]));

							var rawCombined = new List<Vector3>(rawAirPts.Count + obsGroundTail.Count);
							rawCombined.AddRange(rawAirPts);
							rawCombined.AddRange(obsGroundTail);

							var finalCombined = hybridWaypoints.Select(w => w.Position).ToList();
							bool resultDispersed = targetDispersed || obsSnappedToExterior;

							LastVolumeStage = "goal_recovery_tail";
							LastVolumeReachedGoal = true;
							LastVolumeRawPoints = rawCombined;

							NavRuntime.OnPathQuery?.Invoke(new(
								"query.volume",
								from,
								to,
								targetPos,
								resultDispersed,
								Flying: true,
								range,
								avoidCenter,
								avoidRadius,
								timer.Elapsed().TotalMilliseconds,
								ReachedGoal: true,
								goalRetryUsedFallback,
								rawCombined,
								finalCombined));

							return new(hybridWaypoints, resultDispersed, targetCrowdRelocated, crowdRetryLevel);
						}

						NavRuntime.LogDebug($"[pathfind] goal_open_recovery rejected: recEndPos={recEndPos} too far/unconnected to target {targetPos} (dist3D={Vector3.Distance(recEndPos, targetPos):f2}m, dY={recEndPos.Y - targetPos.Y:f2}m)");
					}
				}
			}
		}

		if (endVoxelRecoveredFromInvalid && reachedGoal && !goalRecoveredToAir && voxelPath.Count > 0)
		{
			var endPt = voxelPath[^1].p;
			if (TryResolveGoalOpenRecoveryEndpoint(endVoxel, endPt, targetPos, out var recFinalEndPos, out bool appendFinal))
			{
				goalRecoveredToAir = true;
				goalRecoveredFinalEndPos = recFinalEndPos;
				goalRecoveredAppendFinal = appendFinal;
			}
			else
			{
				var recAirPts = voxelPath.Select(r => r.p).ToList();
				if (TryBuildObstructedLandingTail(targetPos, range, recAirPts, maxAnchorIdx: recAirPts.Count - 1, maxWalkLen: 40.0f, avoidCenter, avoidRadius, cfg, out int obsAirEndIdx, out var obsHoverPt, out var obsLandPos, out var obsLandVoxel, out var obsGroundTail, out bool obsSnappedToExterior, crowdContext: crowdContext))
				{
					var rawAirPts = new List<Vector3>(obsAirEndIdx + 3);
					for (int i = 0; i <= obsAirEndIdx; ++i)
						rawAirPts.Add(recAirPts[i]);
					if (obsHoverPt.HasValue)
						rawAirPts.Add(obsHoverPt.Value);
					rawAirPts.Add(obsLandPos);

					var landFloorCheck = CreateWalkableLandingFloorCheck(obsLandPos, obsLandPos.Y);
					var airPts = cfg.EnableOrganicMovement && cfg.EnableFlightSmoothing
						? Organic.FlightTrajectorySmoother.Smooth(VolumeQuery.Volume, rawAirPts, cfg, avoidCenter, avoidRadius, Esdf, startVoxel, obsLandVoxel, goalFloorY: obsLandPos.Y, isWalkableLandingFloor: landFloorCheck, diveCeilingY: _diveCeilingY)
						: rawAirPts;

					if (airPts.Count >= 2 && Organic.FlightTrajectorySmoother.HasFinalDescentObstacle(VolumeQuery.Volume, Esdf, airPts[^2], airPts[^1]))
						airPts = rawAirPts;

					var hybridWaypoints = new List<Waypoint>(airPts.Count + obsGroundTail.Count);
					for (int i = 0; i < airPts.Count - 1; ++i)
						hybridWaypoints.Add(new(airPts[i]));
					hybridWaypoints.Add(new(obsLandPos, Navmesh.AreaId.LandingTransition));
					for (int i = 0; i < obsGroundTail.Count; ++i)
						hybridWaypoints.Add(new(obsGroundTail[i]));

					var rawCombined = new List<Vector3>(rawAirPts.Count + obsGroundTail.Count);
					rawCombined.AddRange(rawAirPts);
					rawCombined.AddRange(obsGroundTail);

					var finalCombined = hybridWaypoints.Select(w => w.Position).ToList();
					bool resultDispersed = targetDispersed || obsSnappedToExterior;

					LastVolumeStage = "goal_recovery_tail";
					LastVolumeReachedGoal = true;
					LastVolumeRawPoints = rawCombined;

					NavRuntime.OnPathQuery?.Invoke(new(
						"query.volume",
						from,
						to,
						targetPos,
						resultDispersed,
						Flying: true,
						range,
						avoidCenter,
						avoidRadius,
						timer.Elapsed().TotalMilliseconds,
						ReachedGoal: true,
						usedFallback,
						rawCombined,
						finalCombined));

					return new(hybridWaypoints, resultDispersed, targetCrowdRelocated, crowdRetryLevel);
				}

				reachedGoal = false;
			}
		}

		if (!reachedGoal && !triedCoveredFromCurrentStart)
		{
			triedCoveredFromCurrentStart = true;
			if (TryBuildCoveredGroundLandingPath(activeStartPos, to, targetPos, targetDispersed, startVoxel, useRaycast, range, cancel, avoidCenter, avoidRadius, cfg, flightProfile, timer, out var fallbackCoveredResult, excludeLastOctreeClosedB: VolumeQuery.LastOctreeEndDisconnected, allowGroundGuided: true, fallbackApproachPos: voxelPath.Count > 0 ? voxelPath[^1].p : null, crowdContext: crowdContext))
				return fallbackCoveredResult with { TargetCrowdRelocated = targetCrowdRelocated, CrowdRetryLevel = crowdRetryLevel };
		}

		if (voxelPath.Count == 0)
		{
			LastVolumeStage = "failed_no_path";
			LastVolumeReachedGoal = false;
			LastVolumeRawPoints = [];
			NavRuntime.LogError($"Failed to find a path from {from} ({startVoxel:X}) to {targetPos} ({endVoxel:X}): failed to find path on volume");
			NavRuntime.OnPathQuery?.Invoke(new("query.volume", from, to, targetPos, targetDispersed, Flying: true, range, avoidCenter, avoidRadius, timer.Elapsed().TotalMilliseconds, ReachedGoal: false, usedFallback, RawPoints: null, FinalPoints: []));
			return new([], false, false, crowdRetryLevel);
		}

		if (!reachedGoal)
		{
			var incompleteRaw = voxelPath.Select(r => r.p).ToList();
			LastVolumeStage = "failed_incomplete";
			LastVolumeReachedGoal = false;
			LastVolumeRawPoints = incompleteRaw;
			NavRuntime.LogError($"Failed to find a path from {from} ({startVoxel:X}) to {targetPos} ({endVoxel:X}): volume pathfind did not reach goal (nodes={VolumeQuery.NodeSpan.Length}, waypoints={voxelPath.Count})");
			NavRuntime.OnPathQuery?.Invoke(new("query.volume", from, to, targetPos, targetDispersed, Flying: true, range, avoidCenter, avoidRadius, timer.Elapsed().TotalMilliseconds, ReachedGoal: false, usedFallback, RawPoints: incompleteRaw, FinalPoints: []));
			return new([], false, false, crowdRetryLevel);
		}

		float? goalFloorY = null;
		var directFloor = FindNearestPointOnMesh(targetPos, halfExtentXZ: 1.5f, halfExtentY: 3.5f, allowUnreachable: true);
		if (directFloor.HasValue)
		{
			float dy = targetPos.Y - directFloor.Value.Y;
			if (FlatDistXZ(targetPos, directFloor.Value) <= 1.5f && dy is >= -0.75f and <= 3.5f)
				goalFloorY = directFloor.Value.Y;
		}

		var rawPts = voxelPath.Select(r => r.p).ToList();
		if (goalRecoveredToAir)
		{
			if (goalRecoveredAppendFinal && Vector3.DistanceSquared(rawPts[^1], goalRecoveredFinalEndPos) > 0.25f)
				rawPts.Add(goalRecoveredFinalEndPos);
		}
		else if (!goalFloorY.HasValue && !VolumeQuery.Volume.FindLeafVoxel(targetPos).empty)
		{
			AppendOrReplaceSolidGoalEndpoint(rawPts, endVoxel, targetPos);
		}
		else
		{
			rawPts.Add(targetPos);
		}
		LastVolumeRawPoints = rawPts;
		LastVolumeReachedGoal = true;

		Func<Vector3, float, bool>? isWalkableLandingFloor = goalFloorY.HasValue
			? CreateWalkableLandingFloorCheck(targetPos, goalFloorY.Value)
			: null;

		var pts = cfg.EnableOrganicMovement && cfg.EnableFlightSmoothing
			? Organic.FlightTrajectorySmoother.Smooth(VolumeQuery.Volume, rawPts, cfg, avoidCenter, avoidRadius, Esdf, startVoxel, endVoxel, goalFloorY: goalFloorY, isWalkableLandingFloor: isWalkableLandingFloor, diveCeilingY: _diveCeilingY)
			: rawPts;

		if (reachedGoal && pts.Count >= 2
			&& (Organic.FlightTrajectorySmoother.HasFinalDescentObstacle(VolumeQuery.Volume, Esdf, pts[^2], pts[^1])
				|| (goalFloorY.HasValue && HasUnlandableFinalApproach(pts, targetPos, goalFloorY.Value))))
		{
			if (TryBuildObstructedLandingTail(targetPos, range, pts, maxAnchorIdx: pts.Count - 2, maxWalkLen: 35.0f, avoidCenter, avoidRadius, cfg, out int obsAirEndIdx, out var obsHoverPt, out var obsLandPos, out _, out var obsGroundTail, out bool obsSnappedToExterior, crowdContext: crowdContext))
			{
				var hybridWaypoints = new List<Waypoint>(obsAirEndIdx + obsGroundTail.Count + 3);
				for (int i = 0; i <= obsAirEndIdx; ++i)
					hybridWaypoints.Add(new(pts[i]));
				if (obsHoverPt.HasValue)
					hybridWaypoints.Add(new(obsHoverPt.Value));
				hybridWaypoints.Add(new(obsLandPos, Navmesh.AreaId.LandingTransition));
				for (int i = 0; i < obsGroundTail.Count; ++i)
					hybridWaypoints.Add(new(obsGroundTail[i]));

				bool resultDispersed = targetDispersed || obsSnappedToExterior;

				LastVolumeStage = "obstructed_tail";
				LastVolumeReachedGoal = true;
				LastVolumeRawPoints = rawPts;

				NavRuntime.OnPathQuery?.Invoke(new(
					"query.volume",
					from,
					to,
					targetPos,
					resultDispersed,
					Flying: true,
					range,
					avoidCenter,
					avoidRadius,
					timer.Elapsed().TotalMilliseconds,
					ReachedGoal: true,
					usedFallback,
					rawPts,
					hybridWaypoints.Select(w => w.Position).ToList()));

				return new(hybridWaypoints, resultDispersed, targetCrowdRelocated, crowdRetryLevel);
			}

			if (TryBuildCoveredGroundLandingPath(from, to, targetPos, targetDispersed, startVoxel, useRaycast, range, cancel, avoidCenter, avoidRadius, cfg, flightProfile, timer, out var obsCoveredResult, allowGroundGuided: false, crowdContext: crowdContext))
				return obsCoveredResult with { TargetCrowdRelocated = targetCrowdRelocated, CrowdRetryLevel = crowdRetryLevel };
		}

		NavRuntime.OnPathQuery?.Invoke(new(
			"query.volume",
			from,
			to,
			targetPos,
			targetDispersed,
			Flying: true,
			range,
			avoidCenter,
			avoidRadius,
			timer.Elapsed().TotalMilliseconds,
			reachedGoal,
			usedFallback,
			rawPts,
			pts));

		return new(pts.Select(p => new Waypoint(p)).ToList(), targetDispersed, targetCrowdRelocated, crowdRetryLevel);
	}

	private bool TryBuildVolumePortalPath(
		Vector3 from,
		Vector3 to,
		Vector3 targetPos,
		bool targetDispersed,
		ulong startVoxel,
		ulong endVoxel,
		bool useRaycast,
		float range,
		CancellationToken cancel,
		Vector3? avoidCenter,
		float avoidRadius,
		in Organic.OrganicConfigSnapshot cfg,
		Timer timer,
		out PathQueryResult result)
	{
		result = default;
		if (VolumeQuery == null || _volumePortals.Count == 0)
			return false;

		var candidates = new List<(VolumePortal Portal, Vector3 ApproachPt, ulong ApproachVoxel, ulong DestVoxel, float Leg1Est, float Leg2Est, float Score)>(_volumePortals.Count);
		for (int i = 0; i < _volumePortals.Count; ++i)
		{
			var p = _volumePortals[i];
			if (avoidRadius > 0f && avoidCenter.HasValue
				&& (FlatDistXZ(p.ApproachPos, avoidCenter.Value) < avoidRadius
					|| FlatDistXZ(p.TriggerPos, avoidCenter.Value) < avoidRadius))
			{
				continue;
			}

			ulong approachVoxel = FindNearestVolumeVoxel(p.ApproachPos);
			if (approachVoxel == VoxelMap.InvalidVoxel)
				continue;
			ulong destVoxel = FindNearestVolumeVoxel(p.DestPos);
			if (destVoxel == VoxelMap.InvalidVoxel)
				continue;

			var approachPt = VolumeQuery.Volume.FindLeafVoxel(p.ApproachPos).empty
				? p.ApproachPos
				: VoxelSearch.FindClosestVoxelPoint(VolumeQuery.Volume, approachVoxel, p.ApproachPos, 0.25f);

			float leg1Est = Vector3.Distance(from, approachPt);
			float leg2Est = Vector3.Distance(p.DestPos, targetPos);
			candidates.Add((p, approachPt, approachVoxel, destVoxel, leg1Est, leg2Est, leg1Est + leg2Est));
		}

		if (candidates.Count == 0)
			return false;

		candidates.Sort((a, b) => a.Score.CompareTo(b.Score));

		var cfgLocal = cfg;
		var rng = Random.Shared;
		int maxAttempts = Math.Min(6, candidates.Count);
		for (int i = 0; i < maxAttempts; ++i)
		{
			cancel.ThrowIfCancellationRequested();
			var cand = candidates[i];
			var portal = cand.Portal;

			bool RunLeg(ulong legStartVoxel, ulong legEndVoxel, Vector3 legFrom, Vector3 legTo, float legEst, out List<(ulong voxel, Vector3 p)> legPath)
			{
				if (legEst <= 2.0f)
				{
					legPath = [(legStartVoxel, legFrom), (legEndVoxel, legTo)];
					return true;
				}

				Organic.FlightProfile? legProfile = null;
				if (cfgLocal.EnableOrganicMovement && (cfgLocal.EnableAnisotropicFlight || cfgLocal.EnableSimplexPheromone))
				{
					var simplex = Organic.RotatedSimplexField.CreateRandom(rng, cfgLocal.SimplexWavelength);
					var phero = Pheromones.CreateSnapshot(cfgLocal.PheromoneDecaySeconds);
					legProfile = new Organic.FlightProfile(VolumeQuery.Volume, legFrom, legTo, cfgLocal, simplex, phero, Esdf, _diveCeilingY);
				}

				if (legEst > 60.0f)
				{
					var coarse = VolumeQuery.TryFindCoarsePath(legStartVoxel, legEndVoxel, legFrom, legTo, useRaycast, cancel, avoidCenter, avoidRadius, legProfile, maxExpanded: 4_000, maxStagnation: 1_500);
					if ((coarse == null || coarse.Count == 0) && legProfile != null)
						coarse = VolumeQuery.TryFindCoarsePath(legStartVoxel, legEndVoxel, legFrom, legTo, useRaycast, cancel, avoidCenter, avoidRadius, flightProfile: null, maxExpanded: 4_000, maxStagnation: 1_500);
					if (coarse is { Count: > 0 })
					{
						legPath = coarse;
						return true;
					}

					legPath = VolumeQuery.FindPath(legStartVoxel, legEndVoxel, legFrom, legTo, useRaycast, false, cancel, avoidCenter, avoidRadius, legProfile, maxSteps: 6_000);
					return VolumeQuery.ReachedGoal && legPath.Count > 0;
				}

				legPath = VolumeQuery.FindPath(legStartVoxel, legEndVoxel, legFrom, legTo, useRaycast, false, cancel, avoidCenter, avoidRadius, legProfile, maxSteps: 4_000);
				if (VolumeQuery.ReachedGoal && legPath.Count > 0)
					return true;

				if (VolumeQuery.NodeSpan.Length > 256)
				{
					var coarse = VolumeQuery.TryFindCoarsePath(legStartVoxel, legEndVoxel, legFrom, legTo, useRaycast, cancel, avoidCenter, avoidRadius, legProfile, maxExpanded: 3_000, maxStagnation: 1_000);
					if ((coarse == null || coarse.Count == 0) && legProfile != null)
						coarse = VolumeQuery.TryFindCoarsePath(legStartVoxel, legEndVoxel, legFrom, legTo, useRaycast, cancel, avoidCenter, avoidRadius, flightProfile: null, maxExpanded: 3_000, maxStagnation: 1_000);
					if (coarse is { Count: > 0 })
					{
						legPath = coarse;
						return true;
					}
				}

				return false;
			}

			List<(ulong voxel, Vector3 p)> leg1Path;
			List<(ulong voxel, Vector3 p)> leg2Path;
			if (cand.Leg1Est <= cand.Leg2Est)
			{
				if (!RunLeg(startVoxel, cand.ApproachVoxel, from, cand.ApproachPt, cand.Leg1Est, out leg1Path))
					continue;
				if (!RunLeg(cand.DestVoxel, endVoxel, portal.DestPos, targetPos, cand.Leg2Est, out leg2Path))
					continue;
			}
			else
			{
				if (!RunLeg(cand.DestVoxel, endVoxel, portal.DestPos, targetPos, cand.Leg2Est, out leg2Path))
					continue;
				if (!RunLeg(startVoxel, cand.ApproachVoxel, from, cand.ApproachPt, cand.Leg1Est, out leg1Path))
					continue;
			}

			var leg1Raw = leg1Path.Select(r => r.p).ToList();
			if (Vector3.DistanceSquared(leg1Raw[^1], cand.ApproachPt) > 0.25f)
				leg1Raw.Add(cand.ApproachPt);

			float? goalFloorY = null;
			var directFloor = FindNearestPointOnMesh(targetPos, halfExtentXZ: 1.5f, halfExtentY: 3.5f, allowUnreachable: true);
			if (directFloor.HasValue)
			{
				float dy = targetPos.Y - directFloor.Value.Y;
				if (FlatDistXZ(targetPos, directFloor.Value) <= 1.5f && dy is >= -0.75f and <= 3.5f)
					goalFloorY = directFloor.Value.Y;
			}

			var leg2Raw = leg2Path.Select(r => r.p).ToList();
			if (!goalFloorY.HasValue && !VolumeQuery.Volume.FindLeafVoxel(targetPos).empty)
				AppendOrReplaceSolidGoalEndpoint(leg2Raw, endVoxel, targetPos);
			else if (Vector3.DistanceSquared(leg2Raw[^1], targetPos) > 0.25f)
				leg2Raw.Add(targetPos);

			var leg1Pts = cfg.EnableOrganicMovement && cfg.EnableFlightSmoothing
				? Organic.FlightTrajectorySmoother.Smooth(VolumeQuery.Volume, leg1Raw, cfg, avoidCenter, avoidRadius, Esdf, startVoxel, cand.ApproachVoxel, goalFloorY: null, diveCeilingY: _diveCeilingY)
				: leg1Raw;

			Func<Vector3, float, bool>? isWalkableLandingFloor = goalFloorY.HasValue
				? CreateWalkableLandingFloorCheck(targetPos, goalFloorY.Value)
				: null;

			var leg2Pts = cfg.EnableOrganicMovement && cfg.EnableFlightSmoothing
				? Organic.FlightTrajectorySmoother.Smooth(VolumeQuery.Volume, leg2Raw, cfg, avoidCenter, avoidRadius, Esdf, cand.DestVoxel, endVoxel, goalFloorY: goalFloorY, isWalkableLandingFloor: isWalkableLandingFloor, diveCeilingY: _diveCeilingY)
				: leg2Raw;

			var waypoints = new List<Waypoint>(leg1Pts.Count + leg2Pts.Count + 2);
			for (int k = 0; k < leg1Pts.Count; ++k)
				waypoints.Add(new(leg1Pts[k]));
			waypoints.Add(new(portal.TriggerPos, Navmesh.AreaId.PortalTransition));
			waypoints.Add(new(portal.DestPos, Navmesh.AreaId.PortalDestination));
			for (int k = 0; k < leg2Pts.Count; ++k)
			{
				if (k == 0 && Vector3.DistanceSquared(leg2Pts[k], portal.DestPos) <= 0.25f * 0.25f)
					continue;
				waypoints.Add(new(leg2Pts[k]));
			}

			var rawCombined = new List<Vector3>(leg1Raw.Count + leg2Raw.Count + 2);
			rawCombined.AddRange(leg1Raw);
			rawCombined.Add(portal.TriggerPos);
			rawCombined.Add(portal.DestPos);
			rawCombined.AddRange(leg2Raw);

			var finalCombined = waypoints.Select(w => w.Position).ToList();
			LastVolumeStage = "volume_portal";
			LastVolumeReachedGoal = true;
			LastVolumeRawPoints = rawCombined;

			NavRuntime.LogDebug($"[pathfind] volume portal route via {portal.TriggerPos} -> {portal.DestPos} ({waypoints.Count} pts, {timer.Elapsed().TotalMilliseconds:f1}ms)");
			NavRuntime.OnPathQuery?.Invoke(new(
				"query.volume",
				from,
				to,
				targetPos,
				targetDispersed,
				Flying: true,
				range,
				avoidCenter,
				avoidRadius,
				timer.Elapsed().TotalMilliseconds,
				ReachedGoal: true,
				UsedFallback: true,
				rawCombined,
				finalCombined));

			result = new(waypoints, targetDispersed);
			return true;
		}

		return false;
	}

	private void AppendOrReplaceSolidGoalEndpoint(List<Vector3> pts, ulong endVoxel, Vector3 targetPos)
	{
		var volume = VolumeQuery!.Volume;
		var anchorPt = pts[^1];
		var resolved = ResolveNonGroundSolidEndpoint(volume, endVoxel, anchorPt, targetPos);

		if (pts.Count >= 2 && Vector3.Distance(pts[^1], targetPos) <= 4.0f)
		{
			var prevAnchor = pts[^2];
			var resolvedFromPrev = ResolveNonGroundSolidEndpoint(volume, endVoxel, prevAnchor, targetPos);
			bool prevGood = volume.FindLeafVoxel(resolvedFromPrev).empty;
			bool curGood = volume.FindLeafVoxel(resolved).empty;
			if (prevGood)
			{
				bool prevGoodY = MathF.Abs(resolvedFromPrev.Y - targetPos.Y) <= 1.8f;
				bool curGoodY = curGood && MathF.Abs(resolved.Y - targetPos.Y) <= 1.8f;
				float prevDist = Vector3.Distance(resolvedFromPrev, targetPos);
				float curDist = Vector3.Distance(resolved, targetPos);
				if (!curGood || (prevGoodY && !curGoodY) || (prevGoodY == curGoodY && prevDist < curDist - 0.05f))
				{
					pts[^1] = resolvedFromPrev;
					return;
				}
			}
		}

		if (!volume.FindLeafVoxel(pts[^1]).empty && volume.FindLeafVoxel(resolved).empty)
			pts[^1] = resolved;
		else if (Vector3.DistanceSquared(pts[^1], resolved) > 0.04f)
			pts.Add(resolved);
	}

	private Vector3 ResolveNonGroundSolidEndpoint(VoxelMap volume, ulong endVoxel, Vector3 prevPt, Vector3 targetPos)
	{
		var leaf = volume.FindLeafVoxel(targetPos);
		if (leaf.voxel != VoxelMap.InvalidVoxel && leaf.empty)
			return targetPos;

		var prevLeaf = volume.FindLeafVoxel(prevPt);
		bool hasValidPrev = prevLeaf.voxel != VoxelMap.InvalidVoxel && prevLeaf.empty;

		bool hasBest = false;
		Vector3 bestPt = targetPos;
		bool bestGoodY = false;
		float bestDist = float.MaxValue;
		float bestClear = -1f;

		void Consider(Vector3 c, bool requireLosFromPrev)
		{
			float dist = Vector3.Distance(c, targetPos);
			if (dist > 3.0f)
				return;

			var cLeaf = volume.FindLeafVoxel(c);
			if (cLeaf.voxel == VoxelMap.InvalidVoxel || !cLeaf.empty)
				return;

			float clear = 1.0f;
			if (Esdf != null && Esdf.Has3D && Esdf.Sample3DDistance(c, out float ed))
			{
				clear = ed;
				if (ed < 0.30f)
					return;
			}

			if (requireLosFromPrev && hasValidPrev)
			{
				bool los = false;
				try
				{
					los = VoxelSearch.LineOfSight(volume, prevLeaf.voxel, cLeaf.voxel, prevPt, c);
				}
				catch
				{
					los = false;
				}
				if (!los)
					return;
			}

			bool goodY = MathF.Abs(c.Y - targetPos.Y) <= 1.8f;
			if (!hasBest
				|| (goodY && !bestGoodY)
				|| (goodY == bestGoodY && (dist < bestDist - 0.05f || (MathF.Abs(dist - bestDist) <= 0.05f && clear > bestClear))))
			{
				hasBest = true;
				bestPt = c;
				bestGoodY = goodY;
				bestDist = dist;
				bestClear = clear;
			}
		}

		// Candidate 1: closest point on endVoxel
		if (endVoxel != VoxelMap.InvalidVoxel)
		{
			var c1 = VoxelSearch.FindClosestVoxelPoint(volume, endVoxel, targetPos, 0.25f);
			Consider(c1, requireLosFromPrev: hasValidPrev);
		}

		// Candidate 2: raymarch from prevPt toward targetPos (up to 16m)
		float segLen = Vector3.Distance(prevPt, targetPos);
		if (hasValidPrev && segLen > 0.25f && segLen <= 16.0f)
		{
			var dir = (targetPos - prevPt) / segLen;
			Vector3? lastEmpty = null;
			int steps = (int)MathF.Ceiling(segLen / 0.25f);
			for (int s = 1; s <= steps; ++s)
			{
				float d = MathF.Min(segLen, s * 0.25f);
				var p = prevPt + dir * d;
				var pLeaf = volume.FindLeafVoxel(p);
				if (pLeaf.voxel == VoxelMap.InvalidVoxel || !pLeaf.empty)
				{
					if (lastEmpty.HasValue)
					{
						float backD = MathF.Max(0f, d - 0.45f);
						var steppedBack = prevPt + dir * backD;
						if (volume.FindLeafVoxel(steppedBack).empty)
							Consider(steppedBack, requireLosFromPrev: true);
						else
							Consider(lastEmpty.Value, requireLosFromPrev: true);
					}
					break;
				}
				lastEmpty = p;
			}
			if (lastEmpty.HasValue)
				Consider(lastEmpty.Value, requireLosFromPrev: true);
		}

		// Candidate 3: local search around targetPos
		ReadOnlySpan<float> dys = [0.0f, 0.5f, 1.0f, 1.5f, -0.5f];
		ReadOnlySpan<float> radii = [0.5f, 1.0f, 1.5f, 2.0f];
		const int angles = 8;
		for (int yi = 0; yi < dys.Length; ++yi)
		{
			float dy = dys[yi];
			Consider(new Vector3(targetPos.X, targetPos.Y + dy, targetPos.Z), requireLosFromPrev: hasValidPrev);
			for (int ri = 0; ri < radii.Length; ++ri)
			{
				float r = radii[ri];
				for (int k = 0; k < angles; ++k)
				{
					float rad = k * (MathF.PI * 2f / angles);
					Consider(new Vector3(targetPos.X + MathF.Cos(rad) * r, targetPos.Y + dy, targetPos.Z + MathF.Sin(rad) * r), requireLosFromPrev: hasValidPrev);
				}
			}
		}

		if (hasBest)
			return bestPt;

		// Fallback without LOS requirement if no LOS candidate qualified
		if (endVoxel != VoxelMap.InvalidVoxel)
		{
			var c1 = VoxelSearch.FindClosestVoxelPoint(volume, endVoxel, targetPos, 0.25f);
			Consider(c1, requireLosFromPrev: false);
		}
		for (int yi = 0; yi < dys.Length; ++yi)
		{
			float dy = dys[yi];
			Consider(new Vector3(targetPos.X, targetPos.Y + dy, targetPos.Z), requireLosFromPrev: false);
			for (int ri = 0; ri < radii.Length; ++ri)
			{
				float r = radii[ri];
				for (int k = 0; k < angles; ++k)
				{
					float rad = k * (MathF.PI * 2f / angles);
					Consider(new Vector3(targetPos.X + MathF.Cos(rad) * r, targetPos.Y + dy, targetPos.Z + MathF.Sin(rad) * r), requireLosFromPrev: false);
				}
			}
		}

		return hasBest ? bestPt : targetPos;
	}

	private List<(ulong voxel, Vector3 p)> FindVolumePathWithFallback(
		ulong startVoxel,
		ulong endVoxel,
		Vector3 from,
		Vector3 targetPos,
		bool useRaycast,
		CancellationToken cancel,
		Vector3? avoidCenter,
		float avoidRadius,
		Organic.FlightProfile? flightProfile,
		out bool reachedGoal,
		out bool usedFallback,
		out bool nodeSpanUsedFallback,
		VolumeSearchBudget? budgetOverride = null,
		bool allowOctreeFallback = true)
	{
		var budget = budgetOverride ?? StandardVolumeBudget;
		var voxelPath = VolumeQuery!.FindPath(startVoxel, endVoxel, from, targetPos, useRaycast, false, cancel, avoidCenter, avoidRadius, flightProfile, maxSteps: budget.PrimaryMaxSteps);
		reachedGoal = VolumeQuery.ReachedGoal;
		usedFallback = false;
		nodeSpanUsedFallback = false;
		LastVolumeStage = "primary";

		if (!reachedGoal && VolumeQuery.NodeSpan.Length > 256)
		{
			var coarsePath = VolumeQuery.TryFindCoarsePath(startVoxel, endVoxel, from, targetPos, useRaycast, cancel, avoidCenter, avoidRadius, flightProfile, maxExpanded: budget.CoarseMaxExpanded, maxStagnation: budget.CoarseMaxStagnation);
			if ((coarsePath == null || coarsePath.Count == 0) && flightProfile != null)
				coarsePath = VolumeQuery.TryFindCoarsePath(startVoxel, endVoxel, from, targetPos, useRaycast, cancel, avoidCenter, avoidRadius, flightProfile: null, maxExpanded: budget.CoarseMaxExpanded, maxStagnation: budget.CoarseMaxStagnation);
			if (coarsePath is { Count: > 0 })
			{
				NavRuntime.LogDebug($"[pathfind] coarse L0/L1 volume fallback reached goal voxel {endVoxel:X} ({coarsePath.Count} pts)");
				reachedGoal = true;
				usedFallback = true;
				LastVolumeStage = "coarse_l0l1";
				return coarsePath;
			}

			if (allowOctreeFallback && budget.OctreeMaxPops > 0)
			{
				var octreePath = VolumeQuery.FindPathOctreeFallback(startVoxel, endVoxel, from, targetPos, cancel, avoidCenter, avoidRadius, maxPops: budget.OctreeMaxPops);
				if (octreePath.Count > 0)
				{
					NavRuntime.LogDebug($"[pathfind] octree volume fallback reached goal voxel {endVoxel:X} ({octreePath.Count} pts)");
					reachedGoal = true;
					usedFallback = true;
					LastVolumeStage = "octree_bidir";
					return octreePath;
				}
			}
		}

		if (!reachedGoal && budget.AllowUnweightedRetry && flightProfile != null
			&& !VolumeQuery.LastOctreeRan)
		{
			NavRuntime.LogDebug($"[pathfind] weighted flight A* did not reach goal voxel {endVoxel:X}; retrying unweighted");
			var fallbackPath = VolumeQuery.FindPath(startVoxel, endVoxel, from, targetPos, useRaycast, false, cancel, avoidCenter, avoidRadius, flightProfile: null, maxSteps: budget.UnweightedMaxSteps);
			nodeSpanUsedFallback = true;
			reachedGoal = VolumeQuery.ReachedGoal;
			if (fallbackPath.Count > 0 && (reachedGoal || voxelPath.Count == 0))
			{
				voxelPath = fallbackPath;
				usedFallback = true;
				LastVolumeStage = "unweighted";
			}
		}

		return voxelPath;
	}

	private bool TryResolveGoalOpenRecoveryEndpoint(
		ulong recEndVoxel,
		Vector3 recEndPos,
		Vector3 targetPos,
		out Vector3 finalEndPos,
		out bool shouldAppendFinal)
	{
		finalEndPos = targetPos;
		shouldAppendFinal = false;
		if (VolumeQuery == null)
			return false;

		var volume = VolumeQuery.Volume;
		var candidateEnd = targetPos;
		bool candidateValid = true;
		var targetLeaf = volume.FindLeafVoxel(targetPos);
		if (targetLeaf.voxel == VoxelMap.InvalidVoxel || !targetLeaf.empty)
		{
			candidateValid = false;
			var islandPt = FindNearestPointOnMesh(targetPos, halfExtentXZ: 2.5f, halfExtentY: 3.5f, allowUnreachable: true);
			if (islandPt.HasValue
				&& Vector3.Distance(islandPt.Value, targetPos) <= 2.5f
				&& MathF.Abs(islandPt.Value.Y - targetPos.Y) <= 1.8f)
			{
				candidateEnd = islandPt.Value;
				candidateValid = true;
			}
		}

		if (candidateValid)
		{
			bool descentClear = false;
			try
			{
				var finalLeaf = volume.FindLeafVoxel(candidateEnd);
				if (finalLeaf.voxel != VoxelMap.InvalidVoxel && finalLeaf.empty)
					descentClear = VoxelSearch.FlightLineOfSight(volume, recEndVoxel, finalLeaf.voxel, recEndPos, candidateEnd, requireEndpointLateral: false);
			}
			catch
			{
				descentClear = false;
			}

			if (descentClear)
			{
				finalEndPos = candidateEnd;
				shouldAppendFinal = true;
				return true;
			}
		}

		if (FlatDistXZ(recEndPos, targetPos) <= 3.5f
			&& recEndPos.Y >= targetPos.Y - 0.5f
			&& HasDirectDownwardGoalClearance(recEndVoxel, recEndPos, targetPos))
		{
			finalEndPos = targetPos;
			shouldAppendFinal = true;
			return true;
		}

		return Vector3.Distance(recEndPos, targetPos) <= 3.0f
			&& MathF.Abs(recEndPos.Y - targetPos.Y) <= 1.8f;
	}

	private bool HasDirectDownwardGoalClearance(ulong fromVoxel, Vector3 fromPos, Vector3 targetPos)
	{
		if (VolumeQuery == null)
			return false;

		var volume = VolumeQuery.Volume;
		var aboveTarget = new Vector3(targetPos.X, targetPos.Y + 0.5f, targetPos.Z);
		var targetLeaf = volume.FindLeafVoxel(targetPos);
		var aboveLeaf = volume.FindLeafVoxel(aboveTarget);

		if (aboveLeaf.voxel != VoxelMap.InvalidVoxel && aboveLeaf.empty)
		{
			try
			{
				if (VoxelSearch.FlightLineOfSight(volume, fromVoxel, aboveLeaf.voxel, fromPos, aboveTarget, requireEndpointLateral: false))
					return true;
			}
			catch
			{
			}
		}

		var toVoxel = aboveLeaf.voxel != VoxelMap.InvalidVoxel ? aboveLeaf.voxel : targetLeaf.voxel;
		if (toVoxel == VoxelMap.InvalidVoxel)
			return false;

		try
		{
			foreach (var (voxel, _, empty) in VoxelSearch.EnumerateVoxelsInLine(volume, fromVoxel, toVoxel, fromPos, aboveTarget))
			{
				if (!empty && voxel != targetLeaf.voxel)
					return false;
			}
			return true;
		}
		catch
		{
			return false;
		}
	}

	private bool TryFindOpenAirRecoveryVoxel(
		Vector3 origin,
		float floorGuardY,
		bool isGoal,
		Func<ulong, bool>? isExcluded,
		out ulong recoveredVoxel,
		out Vector3 recoveredPos)
	{
		recoveredVoxel = VoxelMap.InvalidVoxel;
		recoveredPos = default;
		if (VolumeQuery == null)
			return false;

		var volume = VolumeQuery.Volume;
		var seen = new HashSet<ulong>();
		ulong bestVoxel = VoxelMap.InvalidVoxel;
		Vector3 bestPos = default;
		float bestCost = float.MaxValue;
		bool foundOpenSky = false;

		static bool IsCoarseVoxel(ulong v)
		{
			var tmp = v;
			VoxelMap.DecodeIndex(ref tmp);
			VoxelMap.DecodeIndex(ref tmp);
			return VoxelMap.DecodeIndex(ref tmp) == VoxelMap.IndexLevelMask;
		}

		void ConsiderCandidate(Vector3 probe)
		{
			if (probe.Y < floorGuardY - 0.25f)
				return;

			var leaf = volume.FindLeafVoxel(probe);
			if (leaf.voxel == VoxelMap.InvalidVoxel || !leaf.empty)
				return;
			if (!seen.Add(leaf.voxel))
				return;
			if (isExcluded != null && isExcluded(leaf.voxel))
				return;
			if (VoxelSearch.IsIsolatedVoxelPocket(volume, leaf.voxel, 96))
				return;

			var vp = VoxelSearch.FindClosestVoxelPoint(volume, leaf.voxel, probe, 0.1f);
			if (vp.Y < floorGuardY - 0.25f)
				return;

			bool isCoarse = IsCoarseVoxel(leaf.voxel);
			float upClear = isCoarse ? 12f : VoxelSearch.ProbeUpwardClearance(volume, vp, 12f);
			bool openSky = isCoarse || upClear >= 6f;

			if (foundOpenSky && !openSky)
				return;

			float horiz = FlatDistXZ(origin, vp);
			float vert = MathF.Abs(vp.Y - origin.Y);
			float cost = horiz * 1.35f + vert * 0.9f;

			if (upClear >= 8f)
				cost -= 10f;
			else if (upClear >= 6f)
				cost -= 6f;
			else
				cost += 12f;

			if (isCoarse)
				cost -= 3f;

			if (isGoal)
			{
				float dist = Vector3.Distance(vp, origin);
				bool clearDown = false;
				try
				{
					var originLeaf = volume.FindLeafVoxel(origin);
					if (originLeaf.voxel != VoxelMap.InvalidVoxel && originLeaf.empty)
					{
						clearDown = VoxelSearch.FlightLineOfSight(volume, leaf.voxel, originLeaf.voxel, vp, origin, requireEndpointLateral: false);
					}
					else
					{
						var raised = new Vector3(origin.X, MathF.Max(origin.Y + 1.0f, floorGuardY + 0.5f), origin.Z);
						var raisedLeaf = volume.FindLeafVoxel(raised);
						if (raisedLeaf.voxel != VoxelMap.InvalidVoxel && raisedLeaf.empty)
							clearDown = VoxelSearch.FlightLineOfSight(volume, leaf.voxel, raisedLeaf.voxel, vp, raised, requireEndpointLateral: false);
					}
				}
				catch
				{
					clearDown = false;
				}

				if (clearDown)
					cost -= 6f;
				else if (dist <= 6f)
					cost -= 2f;
				else
					cost += 4f;
			}

			if ((!foundOpenSky && openSky) || cost < bestCost)
			{
				if (openSky)
					foundOpenSky = true;
				bestCost = cost;
				bestVoxel = leaf.voxel;
				bestPos = vp;
			}
		}

		// 1. Upward column directly above origin
		ReadOnlySpan<float> colDys = [2f, 4f, 6f, 8f, 10f, 12f, 16f];
		for (int i = 0; i < colDys.Length; ++i)
			ConsiderCandidate(new Vector3(origin.X, origin.Y + colDys[i], origin.Z));

		// 2. Expanding rings (8 directions) at multiple heights
		ReadOnlySpan<float> radii = [2.0f, 4.0f, 6.5f, 9.5f];
		ReadOnlySpan<float> ringDys = [1.5f, 4.0f, 7.0f, 11.0f];
		const int angleCount = 8;
		for (int rIdx = 0; rIdx < radii.Length; ++rIdx)
		{
			float r = radii[rIdx];
			for (int dIdx = 0; dIdx < ringDys.Length; ++dIdx)
			{
				float py = origin.Y + ringDys[dIdx];
				if (py < floorGuardY - 0.25f)
					continue;
				for (int k = 0; k < angleCount; ++k)
				{
					float rad = k * (MathF.PI * 2f / angleCount);
					ConsiderCandidate(new Vector3(origin.X + MathF.Cos(rad) * r, py, origin.Z + MathF.Sin(rad) * r));
				}
			}
		}

		if (bestVoxel != VoxelMap.InvalidVoxel)
		{
			recoveredVoxel = bestVoxel;
			recoveredPos = bestPos;
			return true;
		}
		return false;
	}

	private bool TryRecoverSolidGoalFromVisitedNodes(
		Vector3 targetPos,
		ulong endVoxel,
		out ulong recoveredEndVoxel,
		out List<(ulong voxel, Vector3 p)> recoveredPath,
		out float recoveredDist)
	{
		recoveredEndVoxel = VoxelMap.InvalidVoxel;
		recoveredPath = [];
		recoveredDist = 0f;

		if (VolumeQuery == null || VolumeQuery.NodeSpan.Length == 0)
			return false;

		var volume = VolumeQuery.Volume;
		var targetLeaf = volume.FindLeafVoxel(targetPos);
		if (targetLeaf.voxel == VoxelMap.InvalidVoxel || targetLeaf.empty)
			return false;

		float endSnapDist = Vector3.Distance(VoxelSearch.FindClosestVoxelPoint(volume, endVoxel, targetPos, 0f), targetPos);
		float maxAcceptDist = MathF.Min(MathF.Max(endSnapDist + 2.5f, 3.5f), 5.0f);
		float maxAcceptDistSq = maxAcceptDist * maxAcceptDist;

		Vector3? targetFloor = FindNearestPointOnMesh(targetPos, halfExtentXZ: 1.5f, halfExtentY: 3.5f, allowUnreachable: true);
		float floorGuardY = targetFloor.HasValue ? MathF.Min(targetPos.Y, targetFloor.Value.Y) - 0.5f : float.NegativeInfinity;

		var nodes = VolumeQuery.NodeSpan;
		var nearby = new List<(float DistSq, int NodeIdx, ulong Voxel)>();
		for (int i = 0; i < nodes.Length; ++i)
		{
			ref readonly var node = ref nodes[i];
			var closest = VoxelSearch.FindClosestVoxelPoint(volume, node.Voxel, targetPos, 0f);
			if (closest.Y < floorGuardY)
				continue;

			float distSq = Vector3.DistanceSquared(closest, targetPos);
			if (distSq <= maxAcceptDistSq && volume.IsEmpty(node.Voxel))
				nearby.Add((distSq, i, node.Voxel));
		}

		if (nearby.Count == 0)
			return false;

		nearby.Sort((a, b) => a.DistSq.CompareTo(b.DistSq));
		foreach (var cand in nearby)
		{
			if (VoxelSearch.IsIsolatedVoxelPocket(volume, cand.Voxel))
				continue;

			var path = VolumeQuery.BuildPathToNode(cand.NodeIdx, returnIntermediatePoints: false);
			if (path.Count > 0)
			{
				recoveredEndVoxel = cand.Voxel;
				recoveredPath = path;
				recoveredDist = MathF.Sqrt(cand.DistSq);
				return true;
			}
		}

		return false;
	}

	private HashSet<long>? TryFindSmallNavIsland(long startPoly, int maxPolys)
	{
		if (startPoly == 0)
			return null;

		var nav = MeshQuery.GetAttachedNavMesh();
		var visited = new HashSet<long> { startPoly };
		var queue = new Queue<long>();
		queue.Enqueue(startPoly);

		while (queue.Count > 0 && visited.Count <= maxPolys)
		{
			long cur = queue.Dequeue();
			if (nav.GetTileAndPolyByRef(cur, out var tile, out var poly).Failed())
				continue;

			for (int l = tile.polyLinks[poly.index]; l != DtNavMesh.DT_NULL_LINK; l = tile.links[l].next)
			{
				long nr = tile.links[l].refs;
				if (nr != 0 && visited.Add(nr))
				{
					queue.Enqueue(nr);
					if (visited.Count > maxPolys)
						return null;
				}
			}
		}

		return visited.Count <= maxPolys ? visited : null;
	}

	private bool TryResolveExteriorGroundGoal(Vector3 targetPos, HashSet<long> island, Vector3 endMeshPos, float extSearchXZ, float maxDeltaY, int maxIslandPolys, out long extRef, out Vector3 extPos)
	{
		extRef = 0;
		extPos = targetPos;

		var nearPolys = FindIntersectingMeshPolys(targetPos, new(extSearchXZ, 4.0f, extSearchXZ), allowUnreachable: false);
		long bestPr = 0;
		Vector3 bestClosest = default;
		float bestDist = float.MaxValue;

		for (int i = 0; i < nearPolys.Count; ++i)
		{
			long pr = nearPolys[i];
			if (island.Contains(pr) || TryFindSmallNavIsland(pr, maxPolys: maxIslandPolys) != null)
				continue;

			var closestOpt = FindNearestPointOnMeshPoly(targetPos, pr);
			if (!closestOpt.HasValue)
				continue;

			var closest = closestOpt.Value;
			if (MathF.Abs(closest.Y - endMeshPos.Y) > maxDeltaY)
				continue;

			float d = Vector3.Distance(closest, targetPos);
			if (d < bestDist)
			{
				bestDist = d;
				bestPr = pr;
				bestClosest = closest;
			}
		}

		if (bestPr != 0)
		{
			extRef = bestPr;
			extPos = bestClosest;
			return true;
		}

		return false;
	}

	private bool TryResolveWalkableGroundGoal(Vector3 targetPos, float range, out long walkGoalRef, out Vector3 walkGoalPos, out bool snappedToExterior)
	{
		walkGoalRef = 0;
		walkGoalPos = targetPos;
		snappedToExterior = false;

		long endMeshRef = FindNearestMeshPoly(targetPos, halfExtentXZ: 2.0f, halfExtentY: 3.5f, allowUnreachable: false);
		if (endMeshRef == 0)
			endMeshRef = FindNearestMeshPoly(targetPos, halfExtentXZ: 2.0f, halfExtentY: 3.5f, allowUnreachable: true);
		if (endMeshRef == 0)
			return false;

		var endMeshPosOpt = FindNearestPointOnMeshPoly(targetPos, endMeshRef);
		if (!endMeshPosOpt.HasValue)
			return false;

		var endMeshPos = endMeshPosOpt.Value;
		float dy = targetPos.Y - endMeshPos.Y;
		if (FlatDistXZ(targetPos, endMeshPos) > 2.0f || dy < -2.0f || dy > 3.5f)
			return false;

		var island = TryFindSmallNavIsland(endMeshRef, maxPolys: 64);
		if (island == null)
		{
			walkGoalRef = endMeshRef;
			walkGoalPos = targetPos;
			return true;
		}

		float extSearchXZ = MathF.Max(range + 3.0f, 6.0f);
		if (TryResolveExteriorGroundGoal(targetPos, island, endMeshPos, extSearchXZ, maxDeltaY: 2.5f, maxIslandPolys: 64, out long bestPr, out var bestClosest))
		{
			walkGoalRef = bestPr;
			walkGoalPos = bestClosest;
			snappedToExterior = true;
			return true;
		}

		walkGoalRef = endMeshRef;
		walkGoalPos = targetPos;
		return true;
	}

	private readonly record struct CoveredLandingCandidate(Vector3 LandPos, Vector3 AirPos, List<Vector3> GroundTail, float Cost);

	private bool IsGroundGoalVoxelDirectlyAccessible(Vector3 targetPos, ulong endVoxel)
	{
		if (VolumeQuery == null || endVoxel == VoxelMap.InvalidVoxel)
			return true;

		var volume = VolumeQuery.Volume;
		if (VoxelSearch.IsIsolatedVoxelPocket(volume, endVoxel))
			return false;

		var leaf = volume.FindLeafVoxel(targetPos);
		if (leaf.voxel != VoxelMap.InvalidVoxel && leaf.empty)
			return true;

		long pPolyRef = FindNearestMeshPoly(targetPos, halfExtentXZ: 1.5f, halfExtentY: 2.0f, allowUnreachable: true);
		Vector3? pOnMesh = pPolyRef != 0 ? FindNearestPointOnMeshPoly(targetPos, pPolyRef) : null;
		if (pPolyRef == 0 || !pOnMesh.HasValue || Vector3.DistanceSquared(targetPos, pOnMesh.Value) > 2.5f * 2.5f)
			return true;

		var closest = VoxelSearch.FindClosestVoxelPoint(volume, endVoxel, targetPos, 0f);
		float floorMinY = MathF.Min(targetPos.Y, pOnMesh.Value.Y);
		float floorMaxY = MathF.Max(targetPos.Y, pOnMesh.Value.Y);
		float cellY = volume.Levels.Length > 0 ? volume.Levels[^1].CellSize.Y : 2.0f;

		if (closest.Y < floorMinY - 0.5f)
			return false;

		if (closest.Y > floorMaxY + cellY + 0.5f)
		{
			if (Esdf == null || !Esdf.Has3D || !Esdf.Sample3DDistance(new Vector3(targetPos.X, floorMaxY + 1.5f, targetPos.Z), out float headD) || headD < 0.65f)
				return false;
		}

		if (closest.X != targetPos.X || closest.Z != targetPos.Z)
		{
			var interior = VoxelSearch.FindClosestVoxelPoint(volume, endVoxel, targetPos, 0.1f);
			var targetRc = new Vector3(interior.X, pOnMesh.Value.Y, interior.Z).SystemToRecast();
			var rayScratch = new List<long>(16);
			var hit = new DtRaycastHit { path = rayScratch };
			var status = MeshQuery.Raycast(pPolyRef, pOnMesh.Value.SystemToRecast(), targetRc, _filter, 0, ref hit, 0);
			if (!status.Succeeded() || hit.t < 0.999f)
				return false;
		}

		return true;
	}

	private static float ComputeLandingPadCrowdPenalty(Vector3 flr, ArrivalCrowdContext? crowdContext)
	{
		if (crowdContext is not { OtherPlayers.Length: > 0 } ctx)
			return 0f;

		float minDistSq = float.PositiveInfinity;
		for (int i = 0; i < ctx.OtherPlayers.Length; ++i)
		{
			var p = ctx.OtherPlayers[i];
			if (MathF.Abs(p.Y - flr.Y) > 5.0f)
				continue;
			float dx = p.X - flr.X;
			float dz = p.Z - flr.Z;
			float dSq = dx * dx + dz * dz;
			if (dSq < minDistSq)
				minDistSq = dSq;
		}
		if (minDistSq < 2.0f * 2.0f)
			return 4.0f;
		if (minDistSq < 3.0f * 3.0f)
			return 1.5f;
		return 0f;
	}

	private bool TryBuildCoveredGroundLandingPath(
		Vector3 from,
		Vector3 to,
		Vector3 targetPos,
		bool targetDispersed,
		ulong startVoxel,
		bool useRaycast,
		float range,
		CancellationToken cancel,
		Vector3? avoidCenter,
		float avoidRadius,
		in Organic.OrganicConfigSnapshot cfg,
		Organic.FlightProfile? flightProfile,
		Timer timer,
		out PathQueryResult result,
		bool excludeLastOctreeClosedB = false,
		bool allowGroundGuided = true,
		Vector3? fallbackApproachPos = null,
		ArrivalCrowdContext? crowdContext = null)
	{
		result = default;
		if (VolumeQuery == null)
			return false;

		if (!TryResolveWalkableGroundGoal(targetPos, range, out long walkGoalRef, out var walkGoalPos, out bool snappedToExterior))
			return false;

		var opt = new DtFindPathOption(DtDefaultQueryHeuristic.Default, 0, 0);
		var corridor = new List<long>(64);
		var straight = new List<DtStraightPath>(64);
		var walkGoalRc = walkGoalPos.SystemToRecast();
		bool resultDispersed = targetDispersed || snappedToExterior;

		MeshQuery.FindNearestPoly(from.SystemToRecast(), new(1.0f, 1.5f, 1.0f), _reachableFilter, out long fromRef, out var fromRc, out bool fromOver);
		if (fromRef != 0 && fromOver && MathF.Abs(from.Y - fromRc.Y) <= 1.2f)
		{
			var fromOnMesh = fromRc.RecastToSystem();
			corridor.Clear();
			MeshQuery.FindPath(fromRef, walkGoalRef, fromRc, walkGoalRc, _groundTailFilter, ref corridor, opt);
			if (corridor.Count > 0 && corridor[^1] == walkGoalRef)
			{
				straight.Clear();
				if (!MeshQuery.FindStraightPath(fromRc, walkGoalRc, corridor, ref straight, 256, 0).Failed() && straight.Count > 0)
				{
					var directTail = BuildGroundTailFromStraight(fromOnMesh, walkGoalPos, straight, maxLength: 20.0f, out float directWalkLen);
					if (directTail != null && directWalkLen <= 20.0f
						&& (avoidRadius <= 0f || !avoidCenter.HasValue || !TailEntersAvoid(fromOnMesh, directTail, avoidCenter.Value, avoidRadius)))
					{
						var waypoints = new List<Waypoint>(directTail.Count + 1)
						{
							new(fromOnMesh, Navmesh.AreaId.LandingTransition)
						};
						for (int i = 0; i < directTail.Count; ++i)
							waypoints.Add(new(directTail[i]));

						var directPositions = waypoints.Select(w => w.Position).ToList();
						LastVolumeStage = "covered_landing";
						LastVolumeReachedGoal = true;
						LastVolumeRawPoints = directPositions;
						NavRuntime.OnPathQuery?.Invoke(new(
							"query.volume",
							from,
							to,
							targetPos,
							resultDispersed,
							Flying: true,
							range,
							avoidCenter,
							avoidRadius,
							timer.Elapsed().TotalMilliseconds,
							ReachedGoal: true,
							UsedFallback: false,
							directPositions,
							directPositions));

						result = new(waypoints, resultDispersed);
						return true;
					}
				}
			}
		}

		var volume = VolumeQuery.Volume;
		float cellY = volume.Levels.Length > 0 ? volume.Levels[^1].CellSize.Y : 2.0f;
		var probeHalfExt = new RcVec3f(0.5f, 10.0f, 0.5f);
		ReadOnlySpan<float> radii = [3.5f, 5.0f, 6.5f, 8.5f, 11.0f, 14.5f];
		const int angleCount = 16;
		float minSafeRangeDist = range > 0f ? MathF.Max(range + 1.1f, 3.8f) : 0f;
		bool dispersePad = cfg.EnableOrganicMovement && cfg.EnableArrivalDispersion && cfg.RandomnessMultiplier > 0.01f;
		float randomnessMultiplier = cfg.RandomnessMultiplier;
		float anglePhase = dispersePad ? Random.Shared.NextSingle() * (MathF.PI * 2f / angleCount) : 0f;

		void CollectCandidates(ReadOnlySpan<float> probeRadii, long goalRef, Vector3 goalPos, RcVec3f goalRc, List<CoveredLandingCandidate> list)
		{
			for (int rIdx = 0; rIdx < probeRadii.Length; ++rIdx)
			{
				float r = probeRadii[rIdx];
				for (int k = 0; k < angleCount; ++k)
				{
					float rad = anglePhase + k * (MathF.PI * 2f / angleCount);
					var probe = new Vector3(goalPos.X + MathF.Cos(rad) * r, goalPos.Y, goalPos.Z + MathF.Sin(rad) * r);
					MeshQuery.FindNearestPoly(probe.SystemToRecast(), probeHalfExt, _reachableFilter, out long landRef, out var landRc, out bool isOverPoly);
					if (landRef == 0 || !isOverPoly)
						continue;

					var flr = landRc.RecastToSystem();
					if (MathF.Abs(flr.Y - goalPos.Y) > 10.0f)
						continue;

					float esdf2 = 1.0f;
					if (Esdf != null && Esdf.Has2D && (!Esdf.Sample2D(flr, out esdf2, out _) || esdf2 < 0.45f))
						continue;

					if (!TryFindClearAirAbove(volume, flr, cellY, out var candAir))
						continue;

					ulong candAirVoxel = volume.FindLeafVoxel(candAir).voxel;
					if (candAirVoxel == VoxelMap.InvalidVoxel)
						continue;
					if (excludeLastOctreeClosedB && VolumeQuery.IsVoxelInLastOctreeClosedB(candAirVoxel))
						continue;

					if (Esdf != null && Esdf.Has3D && (!Esdf.Sample3DDistance(candAir, out float esdf3) || esdf3 < 0.9f))
						continue;

					if (avoidRadius > 0f && avoidCenter.HasValue && FlatDistXZ(flr, avoidCenter.Value) < avoidRadius)
						continue;

					corridor.Clear();
					MeshQuery.FindPath(landRef, goalRef, landRc, goalRc, _groundTailFilter, ref corridor, opt);
					if (corridor.Count == 0 || corridor[^1] != goalRef)
						continue;

					straight.Clear();
					if (MeshQuery.FindStraightPath(landRc, goalRc, corridor, ref straight, 256, 0).Failed() || straight.Count == 0)
						continue;

					var tail = BuildGroundTailFromStraight(flr, goalPos, straight, maxLength: 40.0f, out float walkLen);
					if (tail == null)
						continue;

					if (avoidRadius > 0f && avoidCenter.HasValue && TailEntersAvoid(flr, tail, avoidCenter.Value, avoidRadius))
						continue;

					bool sky1 = volume.FindLeafVoxel(candAir + new Vector3(0f, 2f, 0f)).empty;
					bool sky2 = sky1 && volume.FindLeafVoxel(candAir + new Vector3(0f, 4f, 0f)).empty;
					float closePenalty = minSafeRangeDist > 0f && FlatDistXZ(flr, targetPos) < minSafeRangeDist ? 4.0f : 0f;
					float openBonus = MathF.Min(esdf2, 2.0f) * 0.05f + (sky1 ? 0.15f : 0f) + (sky2 ? 0.15f : 0f);
					float crowdPenalty = ComputeLandingPadCrowdPenalty(flr, crowdContext);
					float padJitter = dispersePad ? Random.Shared.NextSingle() * 0.22f * randomnessMultiplier : 0f;
					float cost = Vector3.Distance(from, flr) / 20.0f + walkLen / 12.0f + closePenalty + crowdPenalty + padJitter - openBonus;

					list.Add(new(flr, candAir, tail, cost));
				}
			}
		}

		var candidates = new List<CoveredLandingCandidate>(radii.Length * angleCount);
		CollectCandidates(radii, walkGoalRef, walkGoalPos, walkGoalRc, candidates);

		if (candidates.Count == 0 && !snappedToExterior)
		{
			var island = TryFindSmallNavIsland(walkGoalRef, maxPolys: 256);
			if (island != null)
			{
				float maxEndDist = MathF.Max(range + 2.5f, 3.5f);
				float maxEndDeltaY = range <= 0.1f ? 2.0f : 2.5f;
				if (TryResolveExteriorGroundGoal(targetPos, island, walkGoalPos, extSearchXZ: maxEndDist, maxDeltaY: maxEndDeltaY, maxIslandPolys: 256, out long extRef, out var extPos)
					&& Vector3.Distance(extPos, targetPos) <= maxEndDist)
				{
					walkGoalRef = extRef;
					walkGoalPos = extPos;
					walkGoalRc = extPos.SystemToRecast();
					snappedToExterior = true;
					resultDispersed = true;
					CollectCandidates(radii, walkGoalRef, walkGoalPos, walkGoalRc, candidates);
				}
			}
		}

		bool TryFlyToCandidates(List<CoveredLandingCandidate> list, in Organic.OrganicConfigSnapshot cfgLocal, out PathQueryResult builtResult)
		{
			builtResult = default;
			list.Sort((a, b) => a.Cost.CompareTo(b.Cost));

			var failedLandPositions = new List<Vector3>(3);
			for (int i = 0; i < list.Count && failedLandPositions.Count < 3; ++i)
			{
				var cand = list[i];
				bool tooCloseToFailed = false;
				for (int f = 0; f < failedLandPositions.Count; ++f)
				{
					if (FlatDistXZ(cand.LandPos, failedLandPositions[f]) < 2.5f)
					{
						tooCloseToFailed = true;
						break;
					}
				}
				if (tooCloseToFailed)
					continue;

				ulong landVoxel = volume.FindLeafVoxel(cand.AirPos).voxel;
				if (landVoxel == VoxelMap.InvalidVoxel)
					continue;

				var airVoxelPath = FindVolumePathWithFallback(startVoxel, landVoxel, from, cand.AirPos, useRaycast, cancel, avoidCenter, avoidRadius, flightProfile, out bool airReachedGoal, out bool usedFallback, out _, RecoveryVolumeBudget);

				if (!airReachedGoal || airVoxelPath.Count == 0)
				{
					failedLandPositions.Add(cand.LandPos);
					continue;
				}

				var rawAirPts = airVoxelPath.Select(r => r.p).ToList();
				if (Vector3.DistanceSquared(rawAirPts[^1], cand.AirPos) > 0.25f)
					rawAirPts.Add(cand.AirPos);
				rawAirPts.Add(cand.LandPos);

				var landFloorCheck = CreateWalkableLandingFloorCheck(cand.LandPos, cand.LandPos.Y);
				var airPts = cfgLocal.EnableOrganicMovement && cfgLocal.EnableFlightSmoothing
					? Organic.FlightTrajectorySmoother.Smooth(volume, rawAirPts, cfgLocal, avoidCenter, avoidRadius, Esdf, startVoxel, landVoxel, goalFloorY: cand.LandPos.Y, isWalkableLandingFloor: landFloorCheck, diveCeilingY: _diveCeilingY)
					: rawAirPts;

				if (airPts.Count >= 2 && Organic.FlightTrajectorySmoother.HasFinalDescentObstacle(volume, Esdf, airPts[^2], airPts[^1]))
					airPts = rawAirPts;

				var hybridWaypoints = new List<Waypoint>(airPts.Count + cand.GroundTail.Count);
				for (int k = 0; k < airPts.Count - 1; ++k)
					hybridWaypoints.Add(new(airPts[k]));
				hybridWaypoints.Add(new(cand.LandPos, Navmesh.AreaId.LandingTransition));
				for (int k = 0; k < cand.GroundTail.Count; ++k)
					hybridWaypoints.Add(new(cand.GroundTail[k]));

				var rawCombined = new List<Vector3>(rawAirPts.Count + cand.GroundTail.Count);
				rawCombined.AddRange(rawAirPts);
				rawCombined.AddRange(cand.GroundTail);

				var finalCombined = hybridWaypoints.Select(w => w.Position).ToList();

				LastVolumeStage = "covered_landing";
				LastVolumeReachedGoal = true;
				LastVolumeRawPoints = rawCombined;

				NavRuntime.OnPathQuery?.Invoke(new(
					"query.volume",
					from,
					to,
					targetPos,
					resultDispersed,
					Flying: true,
					range,
					avoidCenter,
					avoidRadius,
					timer.Elapsed().TotalMilliseconds,
					ReachedGoal: true,
					usedFallback,
					rawCombined,
					finalCombined));

				builtResult = new(hybridWaypoints, resultDispersed);
				return true;
			}

			return false;
		}

		bool TryBuildGroundGuidedCandidates(
			long goalRef,
			Vector3 goalPos,
			RcVec3f goalRc,
			bool useOctreeClosedSets,
			List<CoveredLandingCandidate> list,
			out List<Vector3>? directGroundedTail,
			out Vector3 directGroundedStart)
		{
			directGroundedTail = null;
			directGroundedStart = default;

			MeshQuery.FindNearestPoly(from.SystemToRecast(), new(4.0f, 12.0f, 4.0f), _reachableFilter, out long groundStartRef, out var groundStartRc, out _);
			if (groundStartRef == 0)
				MeshQuery.FindNearestPoly(from.SystemToRecast(), new(8.0f, 160.0f, 8.0f), _reachableFilter, out groundStartRef, out groundStartRc, out _);
			if (groundStartRef == 0 && fallbackApproachPos.HasValue)
				MeshQuery.FindNearestPoly(fallbackApproachPos.Value.SystemToRecast(), new(8.0f, 60.0f, 8.0f), _reachableFilter, out groundStartRef, out groundStartRc, out _);
			if (groundStartRef == 0)
				return false;

			corridor.Clear();
			MeshQuery.FindPath(groundStartRef, goalRef, groundStartRc, goalRc, _groundTailFilter, ref corridor, opt);
			if (corridor.Count == 0 || corridor[^1] != goalRef)
				return false;

			straight.Clear();
			if (MeshQuery.FindStraightPath(groundStartRc, goalRc, corridor, ref straight, 512, 0).Failed() || straight.Count < 2)
				return false;

			float walkDist = 0f;
			int openSkyCount = 0;
			bool doneWalking = false;

			for (int i = straight.Count - 1; i >= 1 && !doneWalking; --i)
			{
				var segEnd = straight[i].pos.RecastToSystem();
				var segStart = straight[i - 1].pos.RecastToSystem();
				float segLen = Vector3.Distance(segEnd, segStart);
				int steps = segLen > 4.0f ? (int)MathF.Ceiling(segLen / 4.0f) : 1;
				float stepLen = steps > 0 ? segLen / steps : 0f;

				for (int s = 0; s < steps; ++s)
				{
					if (s > 0)
						walkDist += stepLen;

					if (walkDist > 260.0f || (list.Count >= 12 && openSkyCount >= 3))
					{
						doneWalking = true;
						break;
					}

					var pt = steps > 1 ? Vector3.Lerp(segEnd, segStart, (float)s / steps) : segEnd;

					bool tooClose = false;
					for (int c = 0; c < list.Count; ++c)
					{
						if (FlatDistXZ(pt, list[c].LandPos) < 3.0f)
						{
							tooClose = true;
							break;
						}
					}
					if (tooClose)
						continue;

					MeshQuery.FindNearestPoly(pt.SystemToRecast(), new(0.6f, 2.5f, 0.6f), _reachableFilter, out long snapRef, out var snapRc, out bool snapOver);
					if (snapRef == 0 || !snapOver)
						continue;

					var flr = snapRc.RecastToSystem();
					float esdf2 = 1.0f;
					if (Esdf != null && Esdf.Has2D && (!Esdf.Sample2D(flr, out esdf2, out _) || esdf2 < 0.45f))
						continue;

					if (!TryFindClearAirAbove(volume, flr, cellY, out var candAir))
						continue;

					if (Esdf != null && Esdf.Has3D && (!Esdf.Sample3DDistance(candAir, out float esdf3) || esdf3 < 0.9f))
						continue;

					ulong candAirVoxel = volume.FindLeafVoxel(candAir).voxel;
					if (candAirVoxel == VoxelMap.InvalidVoxel)
						continue;
					if (useOctreeClosedSets && excludeLastOctreeClosedB && VolumeQuery.IsVoxelInLastOctreeClosedB(candAirVoxel))
						continue;

					bool inClosedF = useOctreeClosedSets && VolumeQuery.IsVoxelInLastOctreeClosedF(candAirVoxel);
					float upClear = VoxelSearch.ProbeUpwardClearance(volume, candAir, 12.0f);
					if (!inClosedF && upClear < 6.0f)
						continue;

					if (avoidRadius > 0f && avoidCenter.HasValue && FlatDistXZ(flr, avoidCenter.Value) < avoidRadius)
						continue;

					var tail = BuildGroundTailFromStraightSlice(flr, goalPos, straight, i, out float tailLen);
					if (avoidRadius > 0f && avoidCenter.HasValue && TailEntersAvoid(flr, tail, avoidCenter.Value, avoidRadius))
						continue;

					float cost = Vector3.Distance(from, flr) / 20.0f + tailLen / 12.0f - (inClosedF ? 3.0f : 0f) - (upClear >= 10.0f ? 0.5f : 0f) - MathF.Min(esdf2, 2.0f) * 0.05f;
					list.Add(new(flr, candAir, tail, cost));
					if (inClosedF || upClear >= 10.0f)
						openSkyCount++;
				}

				if (steps > 0)
					walkDist += stepLen;
			}

			if (list.Count == 0 && fromRef != 0 && fromOver && MathF.Abs(from.Y - fromRc.Y) <= 1.2f && groundStartRef == fromRef)
			{
				var fromOnMesh = fromRc.RecastToSystem();
				var fullTail = BuildGroundTailFromStraight(fromOnMesh, goalPos, straight, maxLength: 200.0f, out _);
				if (fullTail != null && (avoidRadius <= 0f || !avoidCenter.HasValue || !TailEntersAvoid(fromOnMesh, fullTail, avoidCenter.Value, avoidRadius)))
				{
					directGroundedTail = fullTail;
					directGroundedStart = fromOnMesh;
				}
			}

			return list.Count > 0 || directGroundedTail != null;
		}

		if (candidates.Count > 0 && TryFlyToCandidates(candidates, cfg, out result))
			return true;

		if (allowGroundGuided)
		{
			bool octreeSetsIntact = candidates.Count == 0;
			var guidedCandidates = new List<CoveredLandingCandidate>(16);
			if (TryBuildGroundGuidedCandidates(walkGoalRef, walkGoalPos, walkGoalRc, octreeSetsIntact, guidedCandidates, out var directTail, out var directStart))
			{
				if (guidedCandidates.Count > 0 && TryFlyToCandidates(guidedCandidates, cfg, out result))
					return true;

				if (directTail != null)
				{
					var waypoints = new List<Waypoint>(directTail.Count + 1)
					{
						new(directStart, Navmesh.AreaId.LandingTransition)
					};
					for (int i = 0; i < directTail.Count; ++i)
						waypoints.Add(new(directTail[i]));

					var directPositions = waypoints.Select(w => w.Position).ToList();
					LastVolumeStage = "covered_landing";
					LastVolumeReachedGoal = true;
					LastVolumeRawPoints = directPositions;
					NavRuntime.OnPathQuery?.Invoke(new(
						"query.volume",
						from,
						to,
						targetPos,
						resultDispersed,
						Flying: true,
						range,
						avoidCenter,
						avoidRadius,
						timer.Elapsed().TotalMilliseconds,
						ReachedGoal: true,
						UsedFallback: false,
						directPositions,
						directPositions));

					result = new(waypoints, resultDispersed);
					return true;
				}
			}
		}

		return false;
	}

	private bool IsConnectedWalkableFloor(Vector3 p, float floorY, Vector3 goalPos, Vector3 goalOnMesh, RcVec3f goalRc, List<long> rayScratch)
	{
		MeshQuery.FindNearestPoly(new Vector3(p.X, floorY, p.Z).SystemToRecast(), new(0.45f, 3.5f, 0.45f), _reachableFilter, out long pr, out var nr, out bool isOver);
		if (pr == 0 || !isOver || MathF.Abs(nr.Y - floorY) > 2.5f)
			return false;

		rayScratch.Clear();
		var hit = new DtRaycastHit { path = rayScratch };
		var status = MeshQuery.Raycast(pr, nr, goalRc, _reachableFilter, 0, ref hit, 0);
		if (!status.Succeeded())
			return false;
		if (hit.t < 0.999f)
		{
			var hitPos = Vector3.Lerp(nr.RecastToSystem(), goalOnMesh, Math.Clamp(hit.t, 0f, 1f));
			if (FlatDistXZ(hitPos, goalPos) > 2.0f || MathF.Abs(nr.Y - goalOnMesh.Y) > 1.5f)
				return false;
		}
		return true;
	}

	private Func<Vector3, float, bool>? CreateWalkableLandingFloorCheck(Vector3 goalPos, float goalFloorY)
	{
		long goalPolyRef = FindNearestMeshPoly(goalPos, halfExtentXZ: 1.5f, halfExtentY: 3.5f, allowUnreachable: false);
		if (goalPolyRef == 0)
			return null;

		var goalOnMesh = FindNearestPointOnMeshPoly(goalPos, goalPolyRef) ?? goalPos;
		var goalRc = goalOnMesh.SystemToRecast();
		var rayScratch = new List<long>(16);

		return (Vector3 p, float floorY) => IsConnectedWalkableFloor(p, floorY, goalPos, goalOnMesh, goalRc, rayScratch);
	}

	private bool HasUnlandableFinalApproach(List<Vector3> pts, Vector3 targetPos, float goalFloorY)
	{
		if (pts.Count < 2)
			return false;

		long goalPolyRef = FindNearestMeshPoly(targetPos, halfExtentXZ: 1.5f, halfExtentY: 3.5f, allowUnreachable: false);
		if (goalPolyRef == 0)
			return false;

		var goalOnMesh = FindNearestPointOnMeshPoly(targetPos, goalPolyRef) ?? targetPos;
		var goalRc = goalOnMesh.SystemToRecast();
		var rayScratch = new List<long>(16);

		const float stepSize = 0.5f;
		const float maxPolyDist = 8.0f;
		bool highNearGoal = false;
		int runwayTotal = 0;
		int runwayWalkable = 0;

		float polyDist = 0f;
		float prevCarry = 0f;
		bool done = false;

		for (int i = pts.Count - 1; i > 0 && !done; --i)
		{
			var segEnd = pts[i];
			var segStart = pts[i - 1];
			float segLen = Vector3.Distance(segEnd, segStart);
			if (segLen < 1e-4f)
				continue;

			float along = stepSize - prevCarry;
			while (along <= segLen)
			{
				if (polyDist + along > maxPolyDist)
				{
					done = true;
					break;
				}

				var sample = Vector3.Lerp(segEnd, segStart, along / segLen);
				float distXZ = FlatDistXZ(sample, targetPos);
				if (distXZ > 6.0f)
				{
					done = true;
					break;
				}

				if (distXZ >= 1.2f && distXZ <= 2.6f && sample.Y > goalFloorY + 1.8f)
					highNearGoal = true;

				if (distXZ >= 2.3f && distXZ <= 5.5f)
				{
					++runwayTotal;
					if (IsConnectedWalkableFloor(sample, goalFloorY, targetPos, goalOnMesh, goalRc, rayScratch))
						++runwayWalkable;
				}

				along += stepSize;
			}

			if (!done)
			{
				float lastSampleAlong = along - stepSize;
				prevCarry = lastSampleAlong > 0f ? segLen - lastSampleAlong : prevCarry + segLen;
				polyDist += segLen;
				if (polyDist >= maxPolyDist)
					break;
			}
		}

		return highNearGoal && runwayTotal > 0 && runwayWalkable == 0;
	}

	private bool TryBuildObstructedLandingTail(
		Vector3 targetPos,
		float range,
		List<Vector3> airPts,
		int maxAnchorIdx,
		float maxWalkLen,
		Vector3? avoidCenter,
		float avoidRadius,
		in Organic.OrganicConfigSnapshot cfg,
		out int airEndIdx,
		out Vector3? hoverPt,
		out Vector3 landPos,
		out ulong landVoxel,
		out List<Vector3> groundTail,
		out bool snappedToExterior,
		ArrivalCrowdContext? crowdContext = null)
	{
		airEndIdx = -1;
		hoverPt = null;
		landPos = default;
		landVoxel = VoxelMap.InvalidVoxel;
		groundTail = [];
		snappedToExterior = false;

		maxAnchorIdx = Math.Min(maxAnchorIdx, airPts.Count - 1);
		if (VolumeQuery == null || maxAnchorIdx < 0)
			return false;

		if (!TryResolveWalkableGroundGoal(targetPos, range, out long walkGoalRef, out var walkGoalPos, out snappedToExterior))
			return false;

		int minIdx = maxAnchorIdx;
		int stepsBack = 0;
		float backDist = 0f;
		while (minIdx > 0 && stepsBack < 12)
		{
			float seg = Vector3.Distance(airPts[minIdx - 1], airPts[minIdx]);
			if (stepsBack >= 4 && backDist + seg > 35.0f)
				break;
			backDist += seg;
			--minIdx;
			++stepsBack;
		}
		int anchorCount = maxAnchorIdx - minIdx + 1;
		Span<float> airPrefixDist = stackalloc float[anchorCount];
		airPrefixDist[0] = 0f;
		for (int i = minIdx + 1; i <= maxAnchorIdx; ++i)
			airPrefixDist[i - minIdx] = airPrefixDist[i - minIdx - 1] + Vector3.Distance(airPts[i - 1], airPts[i]);

		var volume = VolumeQuery.Volume;
		float cellY = volume.Levels.Length > 0 ? volume.Levels[^1].CellSize.Y : 2.0f;
		var opt = new DtFindPathOption(DtDefaultQueryHeuristic.Default, 0, 0);
		var corridor = new List<long>(64);
		var straight = new List<DtStraightPath>(64);
		var walkGoalRc = walkGoalPos.SystemToRecast();
		var probeHalfExt = new RcVec3f(0.5f, 10.0f, 0.5f);

		var probeList = new List<Vector3>(112);
		ReadOnlySpan<float> radii = [3.5f, 5.0f, 6.5f, 8.5f, 11.0f, 14.5f];
		const int angleCount = 16;
		bool dispersePad = cfg.EnableOrganicMovement && cfg.EnableArrivalDispersion && cfg.RandomnessMultiplier > 0.01f;
		float anglePhase = dispersePad ? Random.Shared.NextSingle() * (MathF.PI * 2f / angleCount) : 0f;
		for (int rIdx = 0; rIdx < radii.Length; ++rIdx)
		{
			float r = radii[rIdx];
			for (int k = 0; k < angleCount; ++k)
			{
				float rad = anglePhase + k * (MathF.PI * 2f / angleCount);
				probeList.Add(new Vector3(walkGoalPos.X + MathF.Cos(rad) * r, walkGoalPos.Y, walkGoalPos.Z + MathF.Sin(rad) * r));
			}
		}
		for (int idx = maxAnchorIdx; idx >= minIdx; --idx)
		{
			if (Vector3.Distance(airPts[idx], walkGoalPos) <= 28.0f)
				probeList.Add(new Vector3(airPts[idx].X, walkGoalPos.Y, airPts[idx].Z));
		}

		bool hasDirect = false;
		float bestDirectCost = float.MaxValue;
		int bestDirectIdx = -1;
		Vector3 bestDirectLand = default;
		ulong bestDirectLandVoxel = VoxelMap.InvalidVoxel;
		List<Vector3>? bestDirectTail = null;

		bool hasHover = false;
		float bestHoverCost = float.MaxValue;
		int bestHoverIdx = -1;
		Vector3 bestHoverPt = default;
		Vector3 bestHoverLand = default;
		ulong bestHoverLandVoxel = VoxelMap.InvalidVoxel;
		List<Vector3>? bestHoverTail = null;

		float minSafeRangeDist = range > 0f ? MathF.Max(range + 1.1f, 3.8f) : 0f;

		for (int pIdx = 0; pIdx < probeList.Count; ++pIdx)
		{
			var probe = probeList[pIdx];
			MeshQuery.FindNearestPoly(probe.SystemToRecast(), probeHalfExt, _reachableFilter, out long landRef, out var landRc, out bool isOverPoly);
			if (landRef == 0 || !isOverPoly)
				continue;

			var flr = landRc.RecastToSystem();
			if (MathF.Abs(flr.Y - walkGoalPos.Y) > 10.0f)
				continue;

			float esdf2 = 1.0f;
			if (Esdf != null && Esdf.Has2D && (!Esdf.Sample2D(flr, out esdf2, out _) || esdf2 < 0.45f))
				continue;

			if (!TryFindClearAirAbove(volume, flr, cellY, out var candAir))
				continue;

			if (Esdf != null && Esdf.Has3D && (!Esdf.Sample3DDistance(candAir, out float esdf3) || esdf3 < 0.9f))
				continue;

			int probeDirectIdx = -1;
			float probeDirectFly = float.MaxValue;
			int probeHoverIdx = -1;
			float probeHoverFly = float.MaxValue;
			Vector3 probeHoverPt = default;

			bool checkTargetLow = FlatDistXZ(flr, targetPos) >= 3.2f;
			bool SegmentClearsTargetLow(Vector3 a, Vector3 b)
			{
				for (int s = 1; s < 16; ++s)
				{
					var p = Vector3.Lerp(a, b, s / 16f);
					if (p.Y > walkGoalPos.Y + 0.8f && Vector3.Distance(p, targetPos) < 3.2f)
						return false;
				}
				return true;
			}

			for (int idx = maxAnchorIdx; idx >= minIdx; --idx)
			{
				var ap = airPts[idx];
				if (Vector3.Distance(ap, flr) > 35.0f)
					continue;

				float prefix = airPrefixDist[idx - minIdx];

				bool directAvoidOk = avoidRadius <= 0f || !avoidCenter.HasValue || !SegmentEntersAvoid(ap, flr, avoidCenter.Value, avoidRadius);
				bool directTargetClear = !checkTargetLow || SegmentClearsTargetLow(ap, flr);
				bool directOk = directAvoidOk
					&& directTargetClear
					&& HasClearVoxelLine(volume, ap, candAir)
					&& !Organic.FlightTrajectorySmoother.HasFinalDescentObstacle(volume, Esdf, ap, flr);
				if (directOk)
				{
					float segXZ = FlatDistXZ(ap, flr);
					if (segXZ > 2.5f)
					{
						float bt = 2.2f / segXZ;
						var backPt = new Vector3(flr.X + (ap.X - flr.X) * bt, flr.Y, flr.Z + (ap.Z - flr.Z) * bt);
						MeshQuery.FindNearestPoly(backPt.SystemToRecast(), new(0.45f, 3.5f, 0.45f), _reachableFilter, out long backRef, out var backRc, out bool backOver);
						directOk = backRef != 0 && backOver && MathF.Abs(backRc.Y - flr.Y) <= 2.0f;
					}
				}
				if (directOk)
				{
					float flyCost = prefix + Vector3.Distance(ap, flr);
					if (flyCost < probeDirectFly)
					{
						probeDirectFly = flyCost;
						probeDirectIdx = idx;
					}
				}
				else if (!hasDirect && probeDirectIdx < 0)
				{
					Vector3? slopedApproach = null;
					float segXZ = FlatDistXZ(ap, flr);
					if (segXZ > 6.0f)
					{
						ReadOnlySpan<float> backDists = [4.5f, 6.5f];
						ReadOnlySpan<float> heights = [2.2f, 3.5f];
						for (int bi = 0; bi < backDists.Length && !slopedApproach.HasValue; ++bi)
						{
							float bd = backDists[bi];
							if (bd >= segXZ - 1.0f)
								continue;
							float frac = bd / segXZ;
							float ax = flr.X + (ap.X - flr.X) * frac;
							float az = flr.Z + (ap.Z - flr.Z) * frac;
							for (int hi = 0; hi < heights.Length; ++hi)
							{
								var candApproach = new Vector3(ax, flr.Y + heights[hi], az);
								var (apVox, apEmpty) = volume.FindLeafVoxel(candApproach);
								if (apVox == VoxelMap.InvalidVoxel || !apEmpty)
									continue;
								if (!HasClearVoxelLine(volume, ap, candApproach) || !HasClearVoxelLine(volume, candApproach, candAir))
									continue;
								bool appAvoidOk = avoidRadius <= 0f || !avoidCenter.HasValue
									|| (!SegmentEntersAvoid(ap, candApproach, avoidCenter.Value, avoidRadius)
										&& !SegmentEntersAvoid(candApproach, flr, avoidCenter.Value, avoidRadius));
								bool appTargetClear = !checkTargetLow || SegmentClearsTargetLow(ap, candApproach);
								if (appAvoidOk && appTargetClear && !Organic.FlightTrajectorySmoother.HasFinalDescentObstacle(volume, Esdf, ap, candApproach))
								{
									slopedApproach = candApproach;
									break;
								}
							}
						}
					}

					var candHover = slopedApproach ?? new Vector3(flr.X, MathF.Max(ap.Y, candAir.Y), flr.Z);
					if (candHover.Y - flr.Y <= 12.0f)
					{
						bool hoverAvoidOk = avoidRadius <= 0f || !avoidCenter.HasValue
							|| (!SegmentEntersAvoid(ap, candHover, avoidCenter.Value, avoidRadius)
								&& !SegmentEntersAvoid(candHover, flr, avoidCenter.Value, avoidRadius));
						bool hoverTargetClear = !checkTargetLow || SegmentClearsTargetLow(ap, candHover);
						if (hoverAvoidOk
							&& hoverTargetClear
							&& HasClearVoxelLine(volume, ap, candHover)
							&& HasClearVoxelLine(volume, candHover, candAir)
							&& !Organic.FlightTrajectorySmoother.HasFinalDescentObstacle(volume, Esdf, ap, candHover))
						{
							float flyCost = prefix + Vector3.Distance(ap, candHover) + Vector3.Distance(candHover, flr);
							if (flyCost < probeHoverFly)
							{
								probeHoverFly = flyCost;
								probeHoverIdx = idx;
								probeHoverPt = candHover;
							}
						}
					}
				}
			}

			if (probeDirectIdx < 0 && (hasDirect || probeHoverIdx < 0))
				continue;

			corridor.Clear();
			MeshQuery.FindPath(landRef, walkGoalRef, landRc, walkGoalRc, _groundTailFilter, ref corridor, opt);
			if (corridor.Count == 0 || corridor[^1] != walkGoalRef)
				continue;

			straight.Clear();
			if (MeshQuery.FindStraightPath(landRc, walkGoalRc, corridor, ref straight, 256, 0).Failed() || straight.Count == 0)
				continue;

			var tail = BuildGroundTailFromStraight(flr, walkGoalPos, straight, maxLength: maxWalkLen, out float walkLen);
			if (tail == null)
				continue;

			if (avoidRadius > 0f && avoidCenter.HasValue && TailEntersAvoid(flr, tail, avoidCenter.Value, avoidRadius))
				continue;

			float closePenalty = minSafeRangeDist > 0f && FlatDistXZ(flr, targetPos) < minSafeRangeDist ? 4.0f : 0f;
			float openBonus = MathF.Min(esdf2, 2.0f) * 0.05f;
			float crowdPenalty = ComputeLandingPadCrowdPenalty(flr, crowdContext);
			float padJitter = dispersePad ? Random.Shared.NextSingle() * 0.22f * cfg.RandomnessMultiplier : 0f;
			ulong airVoxel = volume.FindLeafVoxel(candAir).voxel;

			if (probeDirectIdx >= 0)
			{
				float cost = probeDirectFly / 20.0f + walkLen / 12.0f + closePenalty + crowdPenalty + padJitter - openBonus;
				if (cost < bestDirectCost)
				{
					hasDirect = true;
					bestDirectCost = cost;
					bestDirectIdx = probeDirectIdx;
					bestDirectLand = flr;
					bestDirectLandVoxel = airVoxel;
					bestDirectTail = tail;
				}
			}
			else if (!hasDirect && probeHoverIdx >= 0)
			{
				float cost = probeHoverFly / 20.0f + walkLen / 12.0f + closePenalty + crowdPenalty + padJitter - openBonus;
				if (cost < bestHoverCost)
				{
					hasHover = true;
					bestHoverCost = cost;
					bestHoverIdx = probeHoverIdx;
					bestHoverPt = probeHoverPt;
					bestHoverLand = flr;
					bestHoverLandVoxel = airVoxel;
					bestHoverTail = tail;
				}
			}
		}

		if (hasDirect && bestDirectTail != null)
		{
			airEndIdx = bestDirectIdx;
			hoverPt = null;
			landPos = bestDirectLand;
			landVoxel = bestDirectLandVoxel;
			groundTail = bestDirectTail;
			return true;
		}

		if (hasHover && bestHoverTail != null)
		{
			airEndIdx = bestHoverIdx;
			hoverPt = bestHoverPt;
			landPos = bestHoverLand;
			landVoxel = bestHoverLandVoxel;
			groundTail = bestHoverTail;
			return true;
		}

		return false;
	}

	private static bool TryFindClearAirAbove(VoxelMap volume, Vector3 floorPos, float cellY, out Vector3 airPt)
	{
		float baseY = floorPos.Y + MathF.Max(cellY + 0.5f, 2.5f);
		airPt = new Vector3(floorPos.X, baseY, floorPos.Z);
		var leaf = volume.FindLeafVoxel(airPt);
		if (leaf.voxel != VoxelMap.InvalidVoxel && leaf.empty)
			return true;

		if (leaf.voxel != VoxelMap.InvalidVoxel && !leaf.empty)
		{
			float raisedY = volume.VoxelBounds(leaf.voxel, 0f).max.Y + 0.35f;
			if (raisedY <= floorPos.Y + cellY + 1.5f)
			{
				var lifted = new Vector3(floorPos.X, raisedY, floorPos.Z);
				var liftedLeaf = volume.FindLeafVoxel(lifted);
				if (liftedLeaf.voxel != VoxelMap.InvalidVoxel && liftedLeaf.empty)
				{
					airPt = lifted;
					return true;
				}
			}
		}

		airPt = default;
		return false;
	}

	private static bool HasClearVoxelLine(VoxelMap volume, Vector3 a, Vector3 b)
	{
		var va = volume.FindLeafVoxel(a);
		var vb = volume.FindLeafVoxel(b);
		if (va.voxel == VoxelMap.InvalidVoxel || vb.voxel == VoxelMap.InvalidVoxel || !va.empty || !vb.empty)
			return false;
		if (va.voxel == vb.voxel)
			return true;

		try
		{
			return VoxelSearch.LineOfSight(volume, va.voxel, vb.voxel, a, b);
		}
		catch (PathfindLoopException)
		{
			return false;
		}
	}

	private static List<Vector3> BuildGroundTailFromStraightSlice(Vector3 startPos, Vector3 targetPos, List<DtStraightPath> straight, int startIndex, out float groundLen)
	{
		var tail = new List<Vector3>(Math.Max(1, straight.Count - startIndex + 1));
		var prevPt = startPos;
		groundLen = 0f;
		for (int s = Math.Max(0, startIndex); s < straight.Count; ++s)
		{
			var pt = straight[s].pos.RecastToSystem();
			float seg = Vector3.Distance(prevPt, pt);
			if (seg <= 0.30f)
				continue;
			groundLen += seg;
			tail.Add(pt);
			prevPt = pt;
		}
		float finalSeg = Vector3.Distance(prevPt, targetPos);
		if (finalSeg > 0.25f)
		{
			groundLen += finalSeg;
			tail.Add(targetPos);
		}
		else if (tail.Count > 0)
		{
			tail[^1] = targetPos;
		}
		else
		{
			tail.Add(targetPos);
		}
		return tail;
	}

	private static List<Vector3>? BuildGroundTailFromStraight(Vector3 startPos, Vector3 targetPos, List<DtStraightPath> straight, float maxLength, out float groundLen)
	{
		var tail = new List<Vector3>(straight.Count + 1);
		var prevPt = startPos;
		groundLen = 0f;
		for (int s = 0; s < straight.Count; ++s)
		{
			var pt = straight[s].pos.RecastToSystem();
			float seg = Vector3.Distance(prevPt, pt);
			if (seg <= 0.30f)
				continue;
			groundLen += seg;
			tail.Add(pt);
			prevPt = pt;
		}
		float finalSeg = Vector3.Distance(prevPt, targetPos);
		if (finalSeg > 0.25f)
		{
			groundLen += finalSeg;
			tail.Add(targetPos);
		}
		else if (tail.Count > 0)
		{
			tail[^1] = targetPos;
		}
		else
		{
			tail.Add(targetPos);
		}

		return groundLen <= maxLength ? tail : null;
	}

	private static bool TailEntersAvoid(Vector3 startPos, List<Vector3> tail, Vector3 avoidCenter, float avoidRadius)
	{
		var prev = startPos;
		for (int i = 0; i < tail.Count; ++i)
		{
			if (SegmentEntersAvoid(prev, tail[i], avoidCenter, avoidRadius))
				return true;
			prev = tail[i];
		}
		return false;
	}

	private static float FlatDistXZ(Vector3 a, Vector3 b)
	{
		float dx = a.X - b.X;
		float dz = a.Z - b.Z;
		return MathF.Sqrt(dx * dx + dz * dz);
	}

	/// <summary>
	/// Re-projects and portal-relaxes raw ground waypoint lists passed directly via Path.MoveTo IPC
	/// while preserving tight intermediate triggers and exact final coordinates.
	/// </summary>
	public List<Waypoint> RelaxRawWaypoints(Vector3 startPos, List<Waypoint> rawWaypoints, in Organic.OrganicConfigSnapshot cfg)
	{
		if (rawWaypoints.Count == 0 || !cfg.EnableOrganicMovement || !cfg.EnableRawPathRelaxation || !cfg.EnableElasticRelaxation)
			return rawWaypoints;

		var query = new DtNavMeshQuery(MeshQuery.GetAttachedNavMesh());
		var opt = new DtFindPathOption(DtDefaultQueryHeuristic.Default, 0, 0);
		var rng = Random.Shared;
		var output = new List<Waypoint>(rawWaypoints.Count * 2);
		var curFrom = startPos;
		var segCorridor = new List<long>(32);

		for (int i = 0; i < rawWaypoints.Count; ++i)
		{
			var wp = rawWaypoints[i];
			float segDist = Vector3.Distance(curFrom, wp.Position);

			if (wp.Type != Navmesh.AreaId.Default || segDist < 3.5f || segDist > 50f || MathF.Abs(curFrom.Y - wp.Position.Y) > 12f)
			{
				output.Add(wp);
				curFrom = wp.Position;
				continue;
			}

			query.FindNearestPoly(curFrom.SystemToRecast(), new(2f, 4f, 2f), _reachableFilter, out long rStart, out _, out _);
			query.FindNearestPoly(wp.Position.SystemToRecast(), new(2f, 4f, 2f), _reachableFilter, out long rEnd, out _, out _);
			if (rStart == 0 || rEnd == 0)
			{
				output.Add(wp);
				curFrom = wp.Position;
				continue;
			}

			segCorridor.Clear();
			query.FindPath(rStart, rEnd, curFrom.SystemToRecast(), wp.Position.SystemToRecast(), _reachableFilter, ref segCorridor, opt);
			if (segCorridor.Count <= 1 || segCorridor[^1] != rEnd)
			{
				output.Add(wp);
				curFrom = wp.Position;
				continue;
			}

			var relaxed = Organic.ElasticPortalRelaxer.RelaxPath(query, curFrom, wp.Position, segCorridor, cfg, rng, esdf: Esdf);
			if (relaxed == null || relaxed.Count < 2)
			{
				output.Add(wp);
				curFrom = wp.Position;
				continue;
			}

			// Guard against detours around triggers: only accept if relaxed arc stays within 1.07x raw chord distance
			float relaxedLen = 0f;
			for (int k = 1; k < relaxed.Count; ++k)
				relaxedLen += Vector3.Distance(relaxed[k - 1].Position, relaxed[k].Position);

			if (relaxedLen > segDist * 1.07f)
			{
				output.Add(wp);
				curFrom = wp.Position;
				continue;
			}

			// Skip relaxed[0] (clamped curFrom) and append relaxed intermediates + caller's exact waypoint
			for (int k = 1; k < relaxed.Count - 1; ++k)
				output.Add(relaxed[k]);
			output.Add(wp);
			curFrom = wp.Position;
		}

		if (output.Count > 0)
		{
			bool changed = output.Count != rawWaypoints.Count;
			if (!changed)
			{
				for (int i = 0; i < output.Count; ++i)
				{
					if (Vector3.DistanceSquared(output[i].Position, rawWaypoints[i].Position) > 1e-4f)
					{
						changed = true;
						break;
					}
				}
			}
			if (changed)
			{
				NavRuntime.OnEvent?.Invoke("query.relax_raw", new()
				{
					["startPos"] = NavRuntime.V3(startPos),
					["inCount"] = rawWaypoints.Count,
					["outCount"] = output.Count,
					["first"] = NavRuntime.V3(output[0].Position),
					["last"] = NavRuntime.V3(output[^1].Position),
				});
			}
		}

		return output.Count > 0 ? output : rawWaypoints;
	}

	public bool IsPointOnMesh(Vector3 p, float halfExtentY = 5, bool allowUnreachable = true)
	{
		MeshQuery.FindNearestPoly(p.SystemToRecast(), new(0, halfExtentY, 0), allowUnreachable ? _filter : _reachableFilter, out _, out _, out var isOverPoly);
		return isOverPoly;
	}

	// returns 0 if not found, otherwise polygon ref
	public long FindNearestMeshPoly(Vector3 p, float halfExtentXZ = 5, float halfExtentY = 5, bool allowUnreachable = true)
	{
		MeshQuery.FindNearestPoly(p.SystemToRecast(), new(halfExtentXZ, halfExtentY, halfExtentXZ), allowUnreachable ? _filter : _reachableFilter, out var nearestRef, out _, out _);
		return nearestRef;
	}

	public List<long> FindIntersectingMeshPolys(Vector3 p, Vector3 halfExtent, bool allowUnreachable = true)
	{
		IntersectQuery query = new();
		MeshQuery.QueryPolygons(p.SystemToRecast(), halfExtent.SystemToRecast(), allowUnreachable ? _filter : _reachableFilter, query);
		return query.Result;
	}

	public Vector3? FindNearestPointOnMeshPoly(Vector3 p, long poly) => MeshQuery.ClosestPointOnPoly(poly, p.SystemToRecast(), out var closest, out _).Succeeded() ? closest.RecastToSystem() : null;

	public Vector3? FindNearestPointOnMesh(Vector3 p, float halfExtentXZ = 5, float halfExtentY = 5, bool allowUnreachable = true) => FindNearestPointOnMeshPoly(p, FindNearestMeshPoly(p, halfExtentXZ, halfExtentY, allowUnreachable));

	// finds the point on the mesh within specified x/z tolerance and with largest Y that is still smaller than p.Y
	public Vector3? FindPointOnFloor(Vector3 p, float halfExtentXZ = 5, bool allowUnreachable = true)
	{
		IEnumerable<long> polys = FindIntersectingMeshPolys(p, new(halfExtentXZ, 2048, halfExtentXZ), allowUnreachable);
		return polys.Select(poly => FindNearestPointOnMeshPoly(p, poly)).Where(pt => pt != null && pt.Value.Y <= p.Y).MaxBy(pt => pt!.Value.Y);
	}

	// returns VoxelMap.InvalidVoxel if not found, otherwise voxel index
	public ulong FindNearestVolumeVoxel(Vector3 p, float halfExtentXZ = 5, float halfExtentY = 5, HashSet<ulong>? excludedVoxels = null, float maxScore = float.MaxValue)
	{
		if (VolumeQuery == null)
			return VoxelMap.InvalidVoxel;

		const float isolatedPocketPenalty = 5000f;
		const float smallIslandPenalty = 2500f;
		var volume = VolumeQuery.Volume;
		var cv = volume.FindLeafVoxel(p);
		bool centerAllowed = cv.empty && (excludedVoxels == null || !excludedVoxels.Contains(cv.voxel));
		if (centerAllowed && !VoxelSearch.IsIsolatedVoxelPocket(volume, cv.voxel))
			return cv.voxel;

		var candidates = new List<(float BaseScore, ulong Voxel, bool KnownIsolated, bool MovedXZ)>();
		bool addedCenter = false;
		if (centerAllowed && isolatedPocketPenalty < maxScore)
		{
			candidates.Add((0f, cv.voxel, true, false));
			addedCenter = true;
		}

		long pPolyRef = FindNearestMeshPoly(p, halfExtentXZ: 1.5f, halfExtentY: 2.0f, allowUnreachable: true);
		Vector3? pOnMesh = pPolyRef != 0 ? FindNearestPointOnMeshPoly(p, pPolyRef) : null;
		if (pOnMesh.HasValue && Vector3.DistanceSquared(p, pOnMesh.Value) > 2.5f * 2.5f)
		{
			pPolyRef = 0;
			pOnMesh = null;
		}

		var halfExtent = new Vector3(halfExtentXZ, halfExtentY, halfExtentXZ);
		var rayScratch = pPolyRef != 0 ? new List<long>(16) : null;
		var pMeshRc = pOnMesh.HasValue ? pOnMesh.Value.SystemToRecast() : default;
		float cellY = volume.Levels.Length > 0 ? volume.Levels[^1].CellSize.Y : 2.0f;

		foreach (var v in volume.RootTile.EnumerateLeafVoxels(p - halfExtent, p + halfExtent))
		{
			if (!v.empty || (excludedVoxels != null && excludedVoxels.Contains(v.index)))
				continue;
			if (addedCenter && v.index == cv.voxel)
				continue;

			var closest = VoxelSearch.FindClosestVoxelPoint(volume, v.index, p, 0f);
			var d = closest - p;
			var dist = d.LengthSquared();
			bool movedXZ = d.X != 0f || d.Z != 0f;
			if (movedXZ)
				dist += 100f;
			if (d.Y < 0f)
				dist += 400f;

			if (pPolyRef != 0 && pOnMesh.HasValue)
			{
				float floorMinY = MathF.Min(p.Y, pOnMesh.Value.Y);
				float floorMaxY = MathF.Max(p.Y, pOnMesh.Value.Y);
				bool belowFloor = closest.Y < floorMinY - 0.5f;
				if (belowFloor)
				{
					dist += 50000f;
				}
				else if (movedXZ)
				{
					var interior = VoxelSearch.FindClosestVoxelPoint(volume, v.index, p, 0.1f);
					var targetRc = new Vector3(interior.X, pOnMesh.Value.Y, interior.Z).SystemToRecast();
					rayScratch!.Clear();
					var hit = new DtRaycastHit { path = rayScratch };
					var status = MeshQuery.Raycast(pPolyRef, pMeshRc, targetRc, _filter, 0, ref hit, 0);
					if (!status.Succeeded() || hit.t < 0.999f)
						dist += 10000f;
				}
				else if (closest.Y > floorMaxY + cellY + 0.5f)
				{
					bool blockedAbove = Esdf != null && Esdf.Has3D
						? (Esdf.Sample3DDistance(new Vector3(p.X, floorMaxY + 1.5f, p.Z), out float headD) && headD < 0.65f)
						: closest.Y > floorMaxY + cellY * 1.5f;
					if (blockedAbove)
						dist += 10000f;
				}
			}

			if (dist < maxScore)
				candidates.Add((dist, v.index, false, movedXZ));
		}

		candidates.Sort((a, b) => a.BaseScore.CompareTo(b.BaseScore));

		float bestScore = maxScore;
		ulong bestVoxel = VoxelMap.InvalidVoxel;
		Dictionary<long, bool>? smallIslandCache = null;
		foreach (var cand in candidates)
		{
			if (cand.BaseScore >= bestScore)
				break;

			bool isolated = cand.KnownIsolated || VoxelSearch.IsIsolatedVoxelPocket(volume, cand.Voxel);
			float adjScore = cand.BaseScore + (isolated ? isolatedPocketPenalty : 0f);
			if (cand.MovedXZ && adjScore < bestScore)
			{
				var (min, max) = volume.VoxelBounds(cand.Voxel, 0f);
				var center = (min + max) * 0.5f;
				MeshQuery.FindNearestPoly(center.SystemToRecast(), new(0.5f, 12.0f, 0.5f), _reachableFilter, out long floorRef, out var floorRc, out _);
				if (floorRef != 0 && center.Y >= floorRc.Y - 1.0f && FlatDistXZ(center, floorRc.RecastToSystem()) <= 2.0f)
				{
					smallIslandCache ??= new();
					if (!smallIslandCache.TryGetValue(floorRef, out bool isSmallIsland))
					{
						isSmallIsland = TryFindSmallNavIsland(floorRef, maxPolys: 64) != null;
						smallIslandCache[floorRef] = isSmallIsland;
					}
					if (isSmallIsland)
						adjScore += smallIslandPenalty;
				}
			}
			if (adjScore < bestScore)
			{
				bestScore = adjScore;
				bestVoxel = cand.Voxel;
			}
		}

		return bestVoxel;
	}

	// collect all mesh polygons reachable from specified polygon
	public HashSet<long> FindReachableMeshPolys(params long[] starting)
	{
		HashSet<long> result = [];

		List<long> queue = [.. starting];
		queue.RemoveAll(s => s == 0);

		while (queue.Count > 0)
		{
			var next = queue[^1];
			queue.RemoveAt(queue.Count - 1);

			if (!result.Add(next))
				continue; // already visited

			MeshQuery.GetAttachedNavMesh().GetTileAndPolyByRefUnsafe(next, out var nextTile, out var nextPoly);
			for (int i = nextTile.polyLinks[nextPoly.index]; i != DtNavMesh.DT_NULL_LINK; i = nextTile.links[i].next)
			{
				long neighbourRef = nextTile.links[i].refs;
				if (neighbourRef != 0)
					queue.Add(neighbourRef);
			}
		}

		return result;
	}
}
