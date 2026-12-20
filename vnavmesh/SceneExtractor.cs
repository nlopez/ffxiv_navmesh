using FFXIVClientStructs.FFXIV.Client.LayoutEngine;
using FFXIVClientStructs.FFXIV.Common.Component.BGCollision;
using FFXIVClientStructs.FFXIV.Common.Component.BGCollision.Math;
using System;
using System.Collections.Generic;
using System.Numerics;
using System.Threading.Tasks;

namespace Navmesh;

// extract geometry from scene definition; does not interact with game state, so safe to run in background
public class SceneExtractor
{
	[Flags]
	public enum MeshType
	{
		None = 0,
		Terrain = 1 << 0,
		FileMesh = 1 << 1,
		CylinderMesh = 1 << 2,
		AnalyticShape = 1 << 3,
		AnalyticPlane = 1 << 4,

		All = (1 << 5) - 1
	}

	[Flags]
	public enum PrimitiveFlags
	{
		None = 0,
		ForceUnwalkable = 1 << 0, // this primitive can't be walked on, even if normal is fine
		FlyThrough = 1 << 1, // this primitive should not be present in voxel map
		Unlandable = 1 << 2, // this primitive can't be landed on (fly->walk transition)
		ForceWalkable = 1 << 3, // this primitive can be walked on, even though it isn't landable
		Fishable = 1 << 4, // player can fish if they have line of sight on this primitive
	}

	public record struct Primitive(int V1, int V2, int V3, PrimitiveFlags Flags, ulong Material = 0);

	public class MeshPart
	{
		public List<Vector3> Vertices = [];
		public List<Primitive> Primitives = [];
	}

	public class MeshInstance(ulong id, Matrix4x3 worldTransform, AABB worldBounds, ulong material, PrimitiveFlags forceSetPrimFlags, PrimitiveFlags forceClearPrimFlags)
	{
		public ulong Id = id;
		public ulong Material = material;
		public Matrix4x3 WorldTransform = worldTransform;
		public AABB WorldBounds = worldBounds;
		public PrimitiveFlags ForceSetPrimFlags = forceSetPrimFlags;
		public PrimitiveFlags ForceClearPrimFlags = forceClearPrimFlags;
	}

	public class Mesh
	{
		public List<MeshPart> Parts = [];
		public List<MeshInstance> Instances = [];
		public MeshType MeshType;
		public AABB LocalBounds = new() { Min = new(float.MaxValue), Max = new(float.MinValue) };
	}

	public Dictionary<string, Mesh> Meshes { get; private set; } = [];
	public List<VolumePortal> VolumePortals { get; private set; } = [];
	public float DiveCeilingY = float.NaN;

	private const string _keyAnalyticBox = "<box>";
	private const string _keyAnalyticSphere = "<sphere>";
	private const string _keyAnalyticCylinder = "<cylinder>";
	private const string _keyAnalyticPlaneSingle = "<plane one-sided>";
	private const string _keyAnalyticPlaneDouble = "<plane two-sided>";
	private const string _keyMeshCylinder = "<mesh cylinder>";

	private static List<MeshPart> _meshBox;
	private static List<MeshPart> _meshSphere;
	private static List<MeshPart> _meshCylinder;
	private static List<MeshPart> _meshPlane;
	private static readonly AABB _boundsUnit = new() { Min = new(-1, -1, -1), Max = new(1, 1, 1) };
	private static readonly AABB _boundsPlane = new() { Min = new(-1, -1, 0), Max = new(1, 1, 0) };

	static SceneExtractor()
	{
		_meshBox = BuildBoxMesh();
		_meshSphere = BuildSphereMesh(16);
		_meshCylinder = BuildCylinderMesh(16);
		_meshPlane = BuildPlaneMesh();
	}

	public unsafe SceneExtractor(SceneDefinition scene)
	{
		Meshes[_keyAnalyticBox] = new() { Parts = _meshBox, MeshType = MeshType.AnalyticShape, LocalBounds = _boundsUnit };
		Meshes[_keyAnalyticSphere] = new() { Parts = _meshSphere, MeshType = MeshType.AnalyticShape, LocalBounds = _boundsUnit };
		Meshes[_keyAnalyticCylinder] = new() { Parts = _meshCylinder, MeshType = MeshType.AnalyticShape, LocalBounds = _boundsUnit };
		Meshes[_keyAnalyticPlaneSingle] = new() { Parts = _meshPlane, MeshType = MeshType.AnalyticPlane, LocalBounds = _boundsPlane };
		Meshes[_keyAnalyticPlaneDouble] = new() { Parts = _meshPlane, MeshType = MeshType.AnalyticPlane, LocalBounds = _boundsPlane };
		Meshes[_keyMeshCylinder] = new() { Parts = _meshCylinder, MeshType = MeshType.CylinderMesh, LocalBounds = _boundsUnit };

		var pendingParses = new List<(Mesh Mesh, byte[] Data)>(scene.MeshPaths.Count + 64);

		void QueueMeshFile(string path, MeshType type, out Mesh mesh)
		{
			if (Meshes.TryGetValue(path, out var existing))
			{
				mesh = existing;
				return;
			}
			mesh = new Mesh { MeshType = type };
			Meshes[path] = mesh;
			var f = Service.DataManager.GetFile(path);
			if (f != null && f.Data.Length > 0)
				pendingParses.Add((mesh, f.Data));
		}

		foreach (var path in scene.MeshPaths.Values)
			QueueMeshFile(path, MeshType.FileMesh, out _);

		foreach (var terr in scene.Terrains)
		{
			var list = Service.DataManager.GetFile(terr + "/list.pcb");
			if (list != null && list.Data.Length > 0)
			{
				fixed (byte* data = &list.Data[0])
				{
					var header = (ColliderStreamed.FileHeader*)data;
					foreach (ref var entry in new Span<ColliderStreamed.FileEntry>(header + 1, header->NumMeshes))
					{
						QueueMeshFile($"{terr}/tr{entry.MeshId:d4}.pcb", MeshType.Terrain, out var mesh);
						AddInstance(mesh, 0, ref Matrix4x3.Identity, ref entry.Bounds, 0);
					}
				}
			}
		}

		VolumePortals = [.. scene.VolumePortals];
		if (pendingParses.Count > 0)
		{
			Parallel.For(0, pendingParses.Count, i =>
			{
				var (mesh, rawBytes) = pendingParses[i];
				ParseMeshBytes(mesh, rawBytes);
			});
		}

		float minDiveY = float.PositiveInfinity;
		int diveTriCount = 0;
		foreach (var mesh in Meshes.Values)
		{
			if (mesh.MeshType != MeshType.Terrain)
				continue;
			foreach (var part in mesh.Parts)
			{
				var verts = part.Vertices;
				foreach (var p in part.Primitives)
				{
					if ((p.Material & 0x1000000UL) != 0)
					{
						float cy = (verts[p.V1].Y + verts[p.V2].Y + verts[p.V3].Y) * (1f / 3f);
						if (cy < minDiveY)
							minDiveY = cy;
						diveTriCount++;
					}
				}
			}
		}
		if (diveTriCount > 0)
			DiveCeilingY = minDiveY;

		foreach (var part in scene.BgParts)
		{
			var info = ExtractBgPartInfo(scene, part.key, part.transform, part.crc, part.analytic);
			if (info.path.Length > 0)
				AddInstance(Meshes[info.path], part.key, ref info.transform, ref info.bounds, part.matId);
		}

		foreach (var coll in scene.Colliders)
		{
			// try to filter out all colliders that become inactive under normal conditions (0x400)
			// excluding the invisible walls surrounding overworld zones, which additionally have bit 0x10 set
			if ((coll.matId & 0x410) == 0x400)
				continue;

			var info = ExtractColliderInfo(scene, coll.key, coll.transform, coll.crc, coll.type);
			if (info.path.Length > 0)
				AddInstance(Meshes[info.path], coll.key, ref info.transform, ref info.bounds, coll.matId);
		}

		// add fake colliders on overworld zone transitions to prevent fly pathfind from trying to go OOB there
		foreach (var ex in scene.ExitRanges)
		{
			var transform = new Matrix4x3(ex.transform.Compose());
			var bounds = CalculateBoxBounds(ref transform);
			AddInstance(Meshes[_keyAnalyticBox], ex.key, ref transform, ref bounds, 0x202411);
		}
	}

	public (string path, Matrix4x3 transform, AABB bounds) ExtractBgPartInfo(SceneDefinition scene, ulong key, Transform instanceTransform, uint crc, bool analytic)
	{
		if (analytic)
		{
			if (scene.AnalyticShapes.TryGetValue(crc, out var shape))
			{
				// see Client::LayoutEngine::Layer::BgPartsLayoutInstance_calculateSRT
				// S1*T1 * S*R*T = (S1*S*R,    0
				//                  T1*SR + T, 1)
				var scaleVector = (shape.bbMax - shape.bbMin) * 0.5f;
				if (shape.transform.Type == (int)FileLayerGroupAnalyticCollider.Type.Cylinder)
					// z component is ignored for cylinder meshes and possibly others
					scaleVector.Z = scaleVector.X;

				var mtxBounds = Matrix4x4.CreateScale(scaleVector);
				mtxBounds.Translation = (shape.bbMin + shape.bbMax) * 0.5f;
				var fullTransform = mtxBounds * shape.transform.Compose() * instanceTransform.Compose();
				var resultingTransform = new Matrix4x3(fullTransform);
				var (path, bounds) = (FileLayerGroupAnalyticCollider.Type)shape.transform.Type switch
				{
					FileLayerGroupAnalyticCollider.Type.Box => (_keyAnalyticBox, CalculateBoxBounds(ref resultingTransform)),
					FileLayerGroupAnalyticCollider.Type.Sphere => (_keyAnalyticSphere, CalculateSphereBounds(key, ref resultingTransform)),
					FileLayerGroupAnalyticCollider.Type.Cylinder => (_keyMeshCylinder, CalculateBoxBounds(ref resultingTransform)), // TODO: we can probably do a tighter fit for cylinders...
					FileLayerGroupAnalyticCollider.Type.Plane => (_keyAnalyticPlaneSingle, CalculatePlaneBounds(ref resultingTransform)),
					_ => ("", default)
				};
				return (path, resultingTransform, bounds);
			}
			return ("", Matrix4x3.Identity, default);
		}
		else
		{
			var path = scene.MeshPaths[crc];
			var transform = new Matrix4x3(instanceTransform.Compose());
			var bounds = CalculateMeshBounds(Meshes[path], ref transform);
			return (path, transform, bounds);
		}
	}

	public (string path, Matrix4x3 transform, AABB bounds) ExtractColliderInfo(SceneDefinition scene, ulong key, Transform instanceTransform, uint crc, FFXIVClientStructs.FFXIV.Client.LayoutEngine.Layer.ColliderType type)
	{
		var transform = new Matrix4x3(instanceTransform.Compose());
		var (path, bounds) = type switch
		{
			FFXIVClientStructs.FFXIV.Client.LayoutEngine.Layer.ColliderType.Box => (_keyAnalyticBox, CalculateBoxBounds(ref transform)),
			FFXIVClientStructs.FFXIV.Client.LayoutEngine.Layer.ColliderType.Sphere => (_keyAnalyticSphere, CalculateSphereBounds(key, ref transform)),
			FFXIVClientStructs.FFXIV.Client.LayoutEngine.Layer.ColliderType.Cylinder => (_keyAnalyticCylinder, CalculateBoxBounds(ref transform)),
			FFXIVClientStructs.FFXIV.Client.LayoutEngine.Layer.ColliderType.Plane => (_keyAnalyticPlaneSingle, CalculatePlaneBounds(ref transform)),
			FFXIVClientStructs.FFXIV.Client.LayoutEngine.Layer.ColliderType.Mesh => (scene.MeshPaths[crc], CalculateMeshBounds(Meshes[scene.MeshPaths[crc]], ref transform)),
			FFXIVClientStructs.FFXIV.Client.LayoutEngine.Layer.ColliderType.PlaneTwoSided => (_keyAnalyticPlaneDouble, CalculatePlaneBounds(ref transform)),
			_ => ("", default)
		};
		return (path, transform, bounds);
	}

	private static unsafe void ParseMeshBytes(Mesh mesh, byte[] rawBytes)
	{
		var localBounds = new AABB { Min = new(float.MaxValue), Max = new(float.MinValue) };
		fixed (byte* rawData = &rawBytes[0])
		{
			var data = (MeshPCB.FileHeader*)rawData;
			if (data->Version is 1 or 4)
			{
				FillFromFileNode(mesh.Parts, (MeshPCB.FileNode*)(data + 1), ref localBounds);
			}
		}
		mesh.LocalBounds = localBounds;
	}

	private void AddInstance(Mesh mesh, ulong id, ref Matrix4x3 worldTransform, ref AABB worldBounds, ulong matId)
	{
		var instance = new MeshInstance(id, worldTransform, worldBounds, matId, ExtractMaterialFlags(matId), default);
		mesh.Instances.Add(instance);
	}

	private static AABB CalculateBoxBounds(ref Matrix4x3 world)
	{
		var res = new AABB() { Min = new(float.MaxValue), Max = new(float.MinValue) };
		for (int i = 0; i < 8; ++i)
		{
			var p = ((i & 1) != 0 ? world.Row0 : -world.Row0) + ((i & 2) != 0 ? world.Row1 : -world.Row1) + ((i & 4) != 0 ? world.Row2 : -world.Row2) + world.Row3;
			res.Min = Vector3.Min(res.Min, p);
			res.Max = Vector3.Max(res.Max, p);
		}
		return res;
	}

	private static AABB CalculateSphereBounds(ulong id, ref Matrix4x3 world)
	{
		var scale = world.Row0.Length(); // note: a lot of code assumes it's uniform...
		if (Math.Abs(scale - world.Row1.Length()) > 0.1 || Math.Abs(scale - world.Row2.Length()) > 0.1)
			Service.Log.Error($"Sphere {id:X} has non-uniform scale");
		var vscale = new Vector3(scale);
		return new AABB() { Min = world.Row3 - vscale, Max = world.Row3 + vscale };
	}

	private static AABB CalculateMeshBounds(Mesh mesh, ref Matrix4x3 world)
	{
		var bmin = mesh.LocalBounds.Min;
		var bmax = mesh.LocalBounds.Max;
		if (bmin.X > bmax.X)
			return mesh.LocalBounds;

		var center = (bmin + bmax) * 0.5f;
		var ext = (bmax - bmin) * 0.5f;
		var worldCenter = world.TransformCoordinate(center);
		var worldExt = Vector3.Abs(world.Row0) * ext.X + Vector3.Abs(world.Row1) * ext.Y + Vector3.Abs(world.Row2) * ext.Z;
		return new AABB { Min = worldCenter - worldExt, Max = worldCenter + worldExt };
	}

	private static AABB CalculatePlaneBounds(ref Matrix4x3 world)
	{
		var res = new AABB() { Min = new(float.MaxValue), Max = new(float.MinValue) };
		for (int i = 0; i < 4; ++i)
		{
			var p = ((i & 1) != 0 ? world.Row0 : -world.Row0) + ((i & 2) != 0 ? world.Row1 : -world.Row1) + world.Row3;
			res.Min = Vector3.Min(res.Min, p);
			res.Max = Vector3.Max(res.Max, p);
		}
		return res;
	}

	private static unsafe void FillFromFileNode(List<MeshPart> parts, MeshPCB.FileNode* node, ref AABB localBounds)
	{
		if (node == null)
			return;
		parts.Add(BuildMeshFromNode(node, ref localBounds));
		FillFromFileNode(parts, node->Child1, ref localBounds);
		FillFromFileNode(parts, node->Child2, ref localBounds);
	}

	private static unsafe MeshPart BuildMeshFromNode(MeshPCB.FileNode* node, ref AABB localBounds)
	{
		int numVerts = node->NumVertsRaw + node->NumVertsCompressed;
		var prims = node->Primitives;
		var part = new MeshPart
		{
			Vertices = new List<Vector3>(numVerts),
			Primitives = new List<Primitive>(prims.Length),
		};
		for (int i = 0; i < numVerts; ++i)
		{
			var v = node->Vertex(i);
			part.Vertices.Add(v);
			localBounds.Min = Vector3.Min(localBounds.Min, v);
			localBounds.Max = Vector3.Max(localBounds.Max, v);
		}
		foreach (ref var p in prims)
			part.Primitives.Add(new(p.V1, p.V2, p.V3, ExtractMaterialFlags(p.Material), p.Material));
		return part;
	}

	private static ulong[] _materialsFlyThrough = [
		0x100000, // generally set on the invisible walls surrounding walkable areas that can be flown from
        0x1000000, // if this bit is set, flying upwards into the surface will trigger dive -> fly (or swim) transition
        0x800000, // not really sure what this is, appears on invisible roof of divable zones

        // 0xBC00 can be dived into, but 0xB800 cannot. both allow fishing
        // 0x400 is some kind of generic "this collider is conditionally active" flag, but it's set on zone walls, so we can't skip it
        0xB400,
	];

	private static PrimitiveFlags ExtractMaterialFlags(ulong mat)
	{
		var res = PrimitiveFlags.None;
		foreach (var fly in _materialsFlyThrough)
			if ((mat & fly) == fly)
				res |= PrimitiveFlags.FlyThrough;

		if ((mat & 0x200000) != 0)
			res |= PrimitiveFlags.Unlandable;

		// i've only seen this on holes in arenas
		if ((mat & 0x2000000) != 0)
			res |= PrimitiveFlags.ForceUnwalkable;

		// 0x11 is set on all the invisible walls surrounding every zone; some are not marked as unlandable so we can't just use that
		// some regular terrain materials have 0x10 set as well (see flowers in il mheg) which is why we check for both bits here
		if ((mat & 0x1F) == 0x11)
			res |= PrimitiveFlags.Unlandable | PrimitiveFlags.ForceUnwalkable;

		if ((mat & 0x8000) != 0)
			res |= PrimitiveFlags.Fishable;

		return res;
	}

	public static List<MeshPart> BuildBoxMesh()
	{
		var mesh = new MeshPart();
		mesh.Vertices.Add(new(-1, -1, -1));
		mesh.Vertices.Add(new(-1, -1, +1));
		mesh.Vertices.Add(new(+1, -1, -1));
		mesh.Vertices.Add(new(+1, -1, +1));
		mesh.Vertices.Add(new(-1, +1, -1));
		mesh.Vertices.Add(new(-1, +1, +1));
		mesh.Vertices.Add(new(+1, +1, -1));
		mesh.Vertices.Add(new(+1, +1, +1));
		// bottom (y=-1)
		mesh.Primitives.Add(new(0, 2, 1, PrimitiveFlags.None));
		mesh.Primitives.Add(new(1, 2, 3, PrimitiveFlags.None));
		// top (y=+1)
		mesh.Primitives.Add(new(5, 7, 4, PrimitiveFlags.None));
		mesh.Primitives.Add(new(4, 7, 6, PrimitiveFlags.None));
		// left (x=-1)
		mesh.Primitives.Add(new(0, 1, 4, PrimitiveFlags.None));
		mesh.Primitives.Add(new(4, 1, 5, PrimitiveFlags.None));
		// right (x=1)
		mesh.Primitives.Add(new(2, 6, 3, PrimitiveFlags.None));
		mesh.Primitives.Add(new(3, 6, 7, PrimitiveFlags.None));
		// front (z=-1)
		mesh.Primitives.Add(new(0, 4, 2, PrimitiveFlags.None));
		mesh.Primitives.Add(new(2, 4, 6, PrimitiveFlags.None));
		// back (z=1)
		mesh.Primitives.Add(new(1, 3, 5, PrimitiveFlags.None));
		mesh.Primitives.Add(new(5, 3, 7, PrimitiveFlags.None));
		return [mesh];
	}

	private static List<MeshPart> BuildSphereMesh(int numSegments)
	{
		var mesh = new MeshPart();
		var angle = 360.Degrees() / numSegments;
		var maxParallel = numSegments / 4 - 1;
		for (int p = -maxParallel; p <= maxParallel; ++p)
		{
			var r = (p * angle).ToDirection();
			for (int i = 0; i < numSegments; ++i)
			{
				var v = (i * angle).ToDirection() * r.Y;
				mesh.Vertices.Add(new(v.X, r.X, v.Y));
			}
		}
		var icap = mesh.Vertices.Count;
		mesh.Vertices.Add(new(0, -1, 0));
		mesh.Vertices.Add(new(0, +1, 0));
		// sides
		for (int p = 0; p < maxParallel * 2; ++p)
		{
			var ip = p * numSegments;
			for (int i = 0; i < numSegments - 1; ++i)
			{
				var iv = ip + i;
				mesh.Primitives.Add(new(iv, iv + 1, iv + numSegments, PrimitiveFlags.None));
				mesh.Primitives.Add(new(iv + numSegments, iv + 1, iv + numSegments + 1, PrimitiveFlags.None));
			}
			mesh.Primitives.Add(new(ip + numSegments - 1, ip, ip + numSegments * 2 - 1, PrimitiveFlags.None));
			mesh.Primitives.Add(new(ip + numSegments * 2 - 1, ip, ip + numSegments, PrimitiveFlags.None));
		}
		// bottom
		for (int i = 0; i < numSegments - 1; ++i)
			mesh.Primitives.Add(new(i + 1, i, icap, PrimitiveFlags.None));
		mesh.Primitives.Add(new(0, numSegments - 1, icap, PrimitiveFlags.None));
		// top
		var itop = icap - numSegments;
		for (int i = 0; i < numSegments - 1; ++i)
			mesh.Primitives.Add(new(itop + i, itop + i + 1, icap + 1, PrimitiveFlags.None));
		mesh.Primitives.Add(new(itop + numSegments - 1, itop, icap + 1, PrimitiveFlags.None));
		return [mesh];
	}

	private static List<MeshPart> BuildCylinderMesh(int numSegments)
	{
		var mesh = new MeshPart();
		var angle = 360.Degrees() / numSegments;
		for (int i = 0; i < numSegments; ++i)
		{
			// note: we try to emulate hardcoded pcb mesh, that's why we do an extra +5 here...
			var p = ((i + 5) * angle).ToDirection();
			mesh.Vertices.Add(new(p.X, -1, p.Y));
			mesh.Vertices.Add(new(p.X, +1, p.Y));
		}
		mesh.Vertices.Add(new(0, -1, 0));
		mesh.Vertices.Add(new(0, +1, 0));
		// sides
		for (int i = 0; i < numSegments - 1; ++i)
		{
			var iv = i * 2;
			mesh.Primitives.Add(new(iv, iv + 2, iv + 1, PrimitiveFlags.None));
			mesh.Primitives.Add(new(iv + 1, iv + 2, iv + 3, PrimitiveFlags.None));
		}
		var ivn = (numSegments - 1) * 2;
		mesh.Primitives.Add(new(ivn, 0, ivn + 1, PrimitiveFlags.None));
		mesh.Primitives.Add(new(ivn + 1, 0, 1, PrimitiveFlags.None));
		// bottom
		var bcenter = numSegments * 2;
		for (int i = 0; i < numSegments - 1; ++i)
		{
			var iv = i * 2;
			mesh.Primitives.Add(new(iv + 2, iv, bcenter, PrimitiveFlags.None));
		}
		mesh.Primitives.Add(new(0, ivn, bcenter, PrimitiveFlags.None));
		// top
		var tcenter = bcenter + 1;
		for (int i = 0; i < numSegments - 1; ++i)
		{
			var iv = i * 2 + 1;
			mesh.Primitives.Add(new(iv, iv + 2, tcenter, PrimitiveFlags.None));
		}
		mesh.Primitives.Add(new(ivn + 1, 1, tcenter, PrimitiveFlags.None));
		return [mesh];
	}

	private static List<MeshPart> BuildPlaneMesh()
	{
		var mesh = new MeshPart();
		mesh.Vertices.Add(new(-1, +1, 0));
		mesh.Vertices.Add(new(-1, -1, 0));
		mesh.Vertices.Add(new(+1, -1, 0));
		mesh.Vertices.Add(new(+1, +1, 0));
		mesh.Primitives.Add(new(0, 1, 2, PrimitiveFlags.None));
		mesh.Primitives.Add(new(0, 2, 3, PrimitiveFlags.None));
		return [mesh];
	}
}
