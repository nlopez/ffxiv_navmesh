using DotRecast.Detour;
using Navmesh.NavVolume;
using System;
using System.Buffers;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Threading.Tasks;

namespace Navmesh;

public readonly record struct VolumePortal(Vector3 TriggerPos, Vector3 ApproachPos, Vector3 DestPos);

// full set of data needed for navigation in the zone
public record class Navmesh(
	int CustomizationVersion,
	DtNavMesh Mesh,
	VoxelMap? Volume,
	Gpu.EsdfField? Esdf = null,
	List<VolumePortal>? VolumePortals = null,
	float DiveCeilingY = float.NaN)
{
	public static readonly uint Magic = 0x444D564E; // 'NVMD'
	public static readonly uint Version = 31;
	public const uint LegacyVersion30 = 30;
	public const uint LegacyVersion29 = 29;
	public const uint LegacyVersion = 28;
	public const int FLAG_UNREACHABLE = 0x10;
	public const int CURB_SHIFT = 5;
	public const int CURB_MASK = 0x00E0;
	public const int FLAG_HAS_TERRAIN_METRICS = 0x8000;
	public const int CLEARANCE_SHIFT = 8;
	public const int CLEARANCE_MASK = 0x0F00;
	public const int ROUGHNESS_SHIFT = 12;
	public const int ROUGHNESS_MASK = 0x7000;

	public static int EncodeTerrainMetrics(int baseFlags, float clearance01, float roughness01, float curbHeight = 0f)
	{
		var clearQ = Math.Clamp((int)MathF.Round(clearance01 * 15f), 0, 15);
		var roughQ = Math.Clamp((int)MathF.Round(roughness01 * 7f), 0, 7);
		var curbQ = Math.Clamp((int)MathF.Round(curbHeight / 0.20f, MidpointRounding.AwayFromZero), 0, 7);
		return (baseFlags & 0x001F) | FLAG_HAS_TERRAIN_METRICS | (curbQ << CURB_SHIFT) | (clearQ << CLEARANCE_SHIFT) | (roughQ << ROUGHNESS_SHIFT);
	}

	public static bool TryGetTerrainMetrics(int polyFlags, out float clearance01, out float roughness01)
	{
		if ((polyFlags & FLAG_HAS_TERRAIN_METRICS) == 0)
		{
			clearance01 = 1f;
			roughness01 = 0f;
			return false;
		}
		clearance01 = ((polyFlags & CLEARANCE_MASK) >> CLEARANCE_SHIFT) / 15f;
		roughness01 = ((polyFlags & ROUGHNESS_MASK) >> ROUGHNESS_SHIFT) / 7f;
		return true;
	}

	public static bool TryGetCurbHeight(int polyFlags, out float curbHeight)
	{
		int q = (polyFlags & CURB_MASK) >> CURB_SHIFT;
		if (q == 0)
		{
			curbHeight = 0f;
			return false;
		}
		curbHeight = q * 0.20f;
		return true;
	}
	public readonly List<(Vector3 Start, Vector3 End)> Links = []; // not serialized! actual links are added directly to the DtNavMesh, this field exists for visualization purposes

	[Flags]
	public enum AreaId
	{
		None = 0,
		Warp = 0x01, // direct teleportation, i.e. aetheryte (not implemented)
		ClientPath = 0x02, // predefined path activated by walking into a triggerbox (e.g. cosmoliner, some transitions in dungeons, etc)
		Shortcut = 0x04, // regular shortcut followed at normal movement speed, faster due to a shorter overall path (e.g. dropping down from a ledge or walking through a gap that recast thinks is too narrow)
		LandingTransition = 0x08, // in-memory hybrid flight->ground touchdown point for covered/indoor ground targets

		Endpoint = 0x10, // these need to be marked for FollowPath logic and heuristic purposes
		ClientPathEnd = ClientPath | Endpoint,

		Default = 0x3F,

		PortalTransition = 0x40, // in-memory flight/dive portal trigger (e.g. underwater bubble ExitRange)
		PortalDestination = PortalTransition | Endpoint, // 0x50: post-teleport destination of PortalTransition
	}

	// throws an exception on failure
	public static Navmesh Deserialize(BinaryReader reader, int expectedCustomizationVersion)
		=> Deserialize(reader, (int?)expectedCustomizationVersion);

	// throws an exception on failure
	public static Navmesh Deserialize(BinaryReader reader, int? expectedCustomizationVersion)
	{
		if (!BitConverter.IsLittleEndian)
			throw new NotSupportedException("Big-endian platforms are not supported");

		var magic = reader.ReadUInt32();
		var version = reader.ReadUInt32();
		if (magic != Magic || (version != Version && version != LegacyVersion30 && version != LegacyVersion29 && version != LegacyVersion))
			throw new Exception("Incorrect header");
		var customizationVersion = reader.ReadInt32();
		if (expectedCustomizationVersion.HasValue && customizationVersion != expectedCustomizationVersion.Value)
			throw new Exception("Outdated customization version");

		if (version == LegacyVersion)
		{
			using var brotli = new BrotliStream(reader.BaseStream, CompressionMode.Decompress, true);
			using var buffered = new BufferedStream(brotli, 65536);
			using var compressedReader = new BinaryReader(buffered);
			var mesh = DeserializeMeshV28(compressedReader);
			var volume = DeserializeVolumeV28(compressedReader);
			var esdf = compressedReader.ReadBoolean() ? Gpu.EsdfField.Deserialize(compressedReader) : null;
			return new(customizationVersion, mesh, volume, esdf);
		}

		if (version == LegacyVersion29)
		{
			using var deflate = new DeflateStream(reader.BaseStream, CompressionMode.Decompress, true);
			using var fastBuffered = new BufferedStream(deflate, 65536);
			using var fastReader = new BinaryReader(fastBuffered);
			var mesh29 = DeserializeMesh(fastReader);
			var volume29 = DeserializeVolume(fastReader);
			var esdf29 = fastReader.ReadBoolean() ? Gpu.EsdfField.Deserialize(fastReader) : null;
			return new(customizationVersion, mesh29, volume29, esdf29);
		}

		using var pds = new ParallelDeflateReadStream(reader.BaseStream);
		using var v30Reader = new BinaryReader(pds);
		var fastMesh = DeserializeMesh(v30Reader);
		var fastVolume = DeserializeVolume(v30Reader);
		var fastEsdf = v30Reader.ReadBoolean() ? Gpu.EsdfField.Deserialize(v30Reader) : null;
		if (version == LegacyVersion30)
			return new(customizationVersion, fastMesh, fastVolume, fastEsdf);

		int portalCount = v30Reader.ReadInt32();
		List<VolumePortal>? volumePortals = null;
		if (portalCount > 0)
		{
			volumePortals = new List<VolumePortal>(portalCount);
			for (int i = 0; i < portalCount; ++i)
			{
				var triggerPos = DeserializeVector3(v30Reader);
				var approachPos = DeserializeVector3(v30Reader);
				var destPos = DeserializeVector3(v30Reader);
				volumePortals.Add(new VolumePortal(triggerPos, approachPos, destPos));
			}
		}
		float diveCeilingY = v30Reader.ReadSingle();
		return new(customizationVersion, fastMesh, fastVolume, fastEsdf, volumePortals, diveCeilingY);
	}

	public void Serialize(BinaryWriter writer)
	{
		if (!BitConverter.IsLittleEndian)
			throw new NotSupportedException("Big-endian platforms are not supported");

		writer.Write(Magic);
		writer.Write(Version);
		writer.Write(CustomizationVersion);

		using var pds = new ParallelDeflateWriteStream(writer.BaseStream);
		using var compressedWriter = new BinaryWriter(pds);
		SerializeMesh(compressedWriter, Mesh);
		SerializeVolume(compressedWriter, Volume);
		compressedWriter.Write(Esdf != null);
		Esdf?.Serialize(compressedWriter);
		int portalCount = VolumePortals?.Count ?? 0;
		compressedWriter.Write(portalCount);
		if (VolumePortals != null)
		{
			for (int i = 0; i < portalCount; ++i)
			{
				var portal = VolumePortals[i];
				SerializeVector3(compressedWriter, portal.TriggerPos);
				SerializeVector3(compressedWriter, portal.ApproachPos);
				SerializeVector3(compressedWriter, portal.DestPos);
			}
		}
		compressedWriter.Write(DiveCeilingY);
		compressedWriter.Flush();
		pds.FlushFinal();
	}

	private static DtNavMesh DeserializeMesh(BinaryReader reader)
	{
		var numTiles = reader.ReadInt32();
		var opts = DeserializeMeshParams(reader);
		var result = new DtNavMesh(opts, reader.ReadInt32());
		for (int i = 0; i < numTiles; ++i)
		{
			var tileRef = reader.ReadInt64();
			var tile = DeserializeMeshTile(reader);
			result.AddTile(tile, i, tileRef);
		}
		return result;
	}

	private static DtNavMesh DeserializeMeshV28(BinaryReader reader)
	{
		var numTiles = reader.ReadInt32();
		var opts = DeserializeMeshParams(reader);
		var result = new DtNavMesh(opts, reader.ReadInt32());
		for (int i = 0; i < numTiles; ++i)
		{
			var tileRef = reader.ReadInt64();
			var tile = DeserializeMeshTileV28(reader);
			result.AddTile(tile, i, tileRef);
		}
		return result;
	}

	private static void SerializeMesh(BinaryWriter writer, DtNavMesh mesh)
	{
		int tileCount = 0;
		for (int i = 0; i < mesh.GetMaxTiles(); ++i)
		{
			DtMeshTile tile = mesh.GetTile(i);
			if (tile?.data?.header != null)
				tileCount++;
		}
		writer.Write(tileCount);
		SerializeMeshParams(writer, mesh.GetParams());
		writer.Write(mesh.GetMaxVertsPerPoly());

		for (int i = 0; i < mesh.GetMaxTiles(); ++i)
		{
			DtMeshTile tile = mesh.GetTile(i);
			if (tile?.data?.header == null)
				continue;
			writer.Write(mesh.GetTileRef(tile));
			SerializeMeshTile(writer, tile.data);
		}
	}

	private static DtNavMeshParams DeserializeMeshParams(BinaryReader reader) => new()
	{
		orig = DeserializeVector3(reader).SystemToRecast(),
		tileWidth = reader.ReadSingle(),
		tileHeight = reader.ReadSingle(),
		maxTiles = reader.ReadInt32(),
		maxPolys = reader.ReadInt32()
	};

	private static void SerializeMeshParams(BinaryWriter writer, DtNavMeshParams opt)
	{
		SerializeVector3(writer, opt.orig.RecastToSystem());
		writer.Write(opt.tileWidth);
		writer.Write(opt.tileHeight);
		writer.Write(opt.maxTiles);
		writer.Write(opt.maxPolys);
	}

	private static DtMeshData DeserializeMeshTile(BinaryReader reader)
	{
		var tile = new DtMeshData();
		tile.header = new();
		tile.header.magic = DtNavMesh.DT_NAVMESH_MAGIC;
		tile.header.version = DtNavMesh.DT_NAVMESH_VERSION;
		tile.header.x = reader.ReadInt32();
		tile.header.y = reader.ReadInt32();
		tile.header.layer = reader.ReadInt32();
		tile.header.userId = reader.ReadInt32();
		tile.header.walkableHeight = reader.ReadSingle();
		tile.header.walkableRadius = reader.ReadSingle();
		tile.header.walkableClimb = reader.ReadSingle();
		var bounds = DeserializeBounds(reader);
		tile.header.bmin = bounds.min.SystemToRecast();
		tile.header.bmax = bounds.max.SystemToRecast();

		int vertCount = tile.header.vertCount = reader.ReadInt32();
		tile.verts = new float[vertCount * 3];
		if (vertCount > 0)
			reader.BaseStream.ReadExactly(MemoryMarshal.AsBytes(tile.verts.AsSpan()));

		int polyCount = tile.header.polyCount = reader.ReadInt32();
		tile.polys = new DtPoly[polyCount];
		for (int i = 0; i < polyCount; ++i)
		{
			var nv = reader.ReadByte();
			var poly = tile.polys[i] = new DtPoly(i, nv);
			poly.vertCount = nv;
			poly.areaAndtype = reader.ReadByte();
			poly.flags = reader.ReadUInt16();
			for (int j = 0; j < nv; ++j)
				poly.verts[j] = reader.ReadUInt16();
			for (int j = 0; j < nv; ++j)
				poly.neis[j] = reader.ReadUInt16();
		}

		int detailMeshCount = tile.header.detailMeshCount = reader.ReadInt32();
		tile.detailMeshes = new DtPolyDetail[detailMeshCount];
		for (int i = 0; i < detailMeshCount; ++i)
			tile.detailMeshes[i] = new(reader.ReadInt32(), reader.ReadInt32(), reader.ReadByte(), reader.ReadByte());

		int detailVertCount = tile.header.detailVertCount = reader.ReadInt32();
		tile.detailVerts = new float[detailVertCount * 3];
		if (detailVertCount > 0)
			reader.BaseStream.ReadExactly(MemoryMarshal.AsBytes(tile.detailVerts.AsSpan()));

		int detailTriCount = tile.header.detailTriCount = reader.ReadInt32();
		int detailTriLen = detailTriCount * 4;
		tile.detailTris = new int[detailTriLen];
		if (detailTriLen > 0)
		{
			var triBytes = ArrayPool<byte>.Shared.Rent(detailTriLen);
			try
			{
				reader.BaseStream.ReadExactly(triBytes.AsSpan(0, detailTriLen));
				for (int i = 0; i < detailTriLen; ++i)
					tile.detailTris[i] = triBytes[i];
			}
			finally
			{
				ArrayPool<byte>.Shared.Return(triBytes);
			}
		}

		tile.header.bvQuantFactor = reader.ReadSingle();
		int bvNodeCount = tile.header.bvNodeCount = reader.ReadInt32();
		tile.bvTree = new DtBVNode[bvNodeCount];
		if (bvNodeCount > 0)
		{
			int bvIntCount = bvNodeCount * 7;
			var bvInts = ArrayPool<int>.Shared.Rent(bvIntCount);
			try
			{
				reader.BaseStream.ReadExactly(MemoryMarshal.AsBytes(bvInts.AsSpan(0, bvIntCount)));
				for (int i = 0; i < bvNodeCount; ++i)
				{
					int b = i * 7;
					var node = tile.bvTree[i] = new();
					node.bmin[0] = bvInts[b + 0];
					node.bmin[1] = bvInts[b + 1];
					node.bmin[2] = bvInts[b + 2];
					node.bmax[0] = bvInts[b + 3];
					node.bmax[1] = bvInts[b + 4];
					node.bmax[2] = bvInts[b + 5];
					node.i = bvInts[b + 6];
				}
			}
			finally
			{
				ArrayPool<int>.Shared.Return(bvInts);
			}
		}

		tile.header.offMeshBase = reader.ReadInt32();
		tile.header.offMeshConCount = reader.ReadInt32();
		tile.offMeshCons = new DtOffMeshConnection[tile.header.offMeshConCount];
		for (int i = 0; i < tile.header.offMeshConCount; i++)
		{
			var conn = tile.offMeshCons[i] = new();
			conn.pos[0] = DeserializeVector3(reader).SystemToRecast();
			conn.pos[1] = DeserializeVector3(reader).SystemToRecast();
			conn.rad = reader.ReadSingle();
			conn.poly = reader.ReadUInt16();
			conn.flags = reader.ReadByte();
			conn.side = reader.ReadByte();
			conn.userId = reader.ReadInt32();
		}

		return tile;
	}

	private static DtMeshData DeserializeMeshTileV28(BinaryReader reader)
	{
		var tile = new DtMeshData();
		tile.header = new();
		tile.header.magic = DtNavMesh.DT_NAVMESH_MAGIC;
		tile.header.version = DtNavMesh.DT_NAVMESH_VERSION;
		tile.header.x = reader.ReadInt32();
		tile.header.y = reader.ReadInt32();
		tile.header.layer = reader.ReadInt32();
		tile.header.userId = reader.ReadInt32();
		tile.header.walkableHeight = reader.ReadSingle();
		tile.header.walkableRadius = reader.ReadSingle();
		tile.header.walkableClimb = reader.ReadSingle();
		var bounds = DeserializeBounds(reader);
		tile.header.bmin = bounds.min.SystemToRecast();
		tile.header.bmax = bounds.max.SystemToRecast();

		tile.header.vertCount = reader.ReadInt32();
		tile.verts = new float[tile.header.vertCount * 3];
		for (int i = 0; i < tile.verts.Length; ++i)
			tile.verts[i] = reader.ReadSingle();

		tile.header.polyCount = reader.ReadInt32();
		tile.polys = new DtPoly[tile.header.polyCount];
		for (int i = 0; i < tile.header.polyCount; ++i)
		{
			var nv = reader.ReadByte();
			var poly = tile.polys[i] = new DtPoly(i, nv);
			poly.vertCount = nv;
			poly.areaAndtype = reader.ReadByte();
			poly.flags = reader.ReadUInt16();
			for (int j = 0; j < nv; ++j)
				poly.verts[j] = reader.ReadUInt16();
			for (int j = 0; j < nv; ++j)
				poly.neis[j] = reader.ReadUInt16();
		}

		tile.header.detailMeshCount = reader.ReadInt32();
		tile.detailMeshes = new DtPolyDetail[tile.header.detailMeshCount];
		for (int i = 0; i < tile.header.detailMeshCount; ++i)
			tile.detailMeshes[i] = new(reader.ReadInt32(), reader.ReadInt32(), reader.ReadByte(), reader.ReadByte());

		tile.header.detailVertCount = reader.ReadInt32();
		tile.detailVerts = new float[tile.header.detailVertCount * 3];
		for (int i = 0; i < tile.detailVerts.Length; ++i)
			tile.detailVerts[i] = reader.ReadSingle();

		tile.header.detailTriCount = reader.ReadInt32();
		tile.detailTris = new int[tile.header.detailTriCount * 4];
		for (int i = 0; i < tile.detailTris.Length; ++i)
			tile.detailTris[i] = reader.ReadByte();

		tile.header.bvQuantFactor = reader.ReadSingle();
		tile.header.bvNodeCount = reader.ReadInt32();
		tile.bvTree = new DtBVNode[tile.header.bvNodeCount];
		for (int i = 0; i < tile.header.bvNodeCount; ++i)
		{
			var node = tile.bvTree[i] = new();
			node.bmin[0] = reader.ReadInt32();
			node.bmin[1] = reader.ReadInt32();
			node.bmin[2] = reader.ReadInt32();
			node.bmax[0] = reader.ReadInt32();
			node.bmax[1] = reader.ReadInt32();
			node.bmax[2] = reader.ReadInt32();
			node.i = reader.ReadInt32();
		}

		tile.header.offMeshBase = reader.ReadInt32();
		tile.header.offMeshConCount = reader.ReadInt32();
		tile.offMeshCons = new DtOffMeshConnection[tile.header.offMeshConCount];
		for (int i = 0; i < tile.header.offMeshConCount; i++)
		{
			var conn = tile.offMeshCons[i] = new();
			conn.pos[0] = DeserializeVector3(reader).SystemToRecast();
			conn.pos[1] = DeserializeVector3(reader).SystemToRecast();
			conn.rad = reader.ReadSingle();
			conn.poly = reader.ReadUInt16();
			conn.flags = reader.ReadByte();
			conn.side = reader.ReadByte();
			conn.userId = reader.ReadInt32();
		}

		return tile;
	}

	private static void SerializeMeshTile(BinaryWriter writer, DtMeshData tile)
	{
		writer.Write(tile.header.x);
		writer.Write(tile.header.y);
		writer.Write(tile.header.layer);
		writer.Write(tile.header.userId);
		writer.Write(tile.header.walkableHeight);
		writer.Write(tile.header.walkableRadius);
		writer.Write(tile.header.walkableClimb);
		SerializeBounds(writer, tile.header.bmin.RecastToSystem(), tile.header.bmax.RecastToSystem());

		int vertCount = tile.header.vertCount;
		writer.Write(vertCount);
		if (vertCount > 0)
			writer.Write(MemoryMarshal.AsBytes(tile.verts.AsSpan(0, vertCount * 3)));

		writer.Write(tile.header.polyCount);
		for (int i = 0; i < tile.header.polyCount; ++i)
		{
			var poly = tile.polys[i];
			writer.Write((byte)poly.vertCount);
			writer.Write((byte)poly.areaAndtype);
			writer.Write((ushort)poly.flags);
			for (int j = 0; j < poly.vertCount; ++j)
				writer.Write((ushort)poly.verts[j]);
			for (int j = 0; j < poly.vertCount; ++j)
				writer.Write((ushort)poly.neis[j]);
		}

		writer.Write(tile.header.detailMeshCount);
		for (int i = 0; i < tile.header.detailMeshCount; ++i)
		{
			ref var mesh = ref tile.detailMeshes[i];
			writer.Write(mesh.vertBase);
			writer.Write(mesh.triBase);
			writer.Write((byte)mesh.vertCount);
			writer.Write((byte)mesh.triCount);
		}

		int detailVertCount = tile.header.detailVertCount;
		writer.Write(detailVertCount);
		if (detailVertCount > 0)
			writer.Write(MemoryMarshal.AsBytes(tile.detailVerts.AsSpan(0, detailVertCount * 3)));

		int detailTriCount = tile.header.detailTriCount;
		int detailTriLen = detailTriCount * 4;
		writer.Write(detailTriCount);
		if (detailTriLen > 0)
		{
			var triBytes = ArrayPool<byte>.Shared.Rent(detailTriLen);
			try
			{
				for (int i = 0; i < detailTriLen; ++i)
					triBytes[i] = (byte)tile.detailTris[i];
				writer.Write(triBytes.AsSpan(0, detailTriLen));
			}
			finally
			{
				ArrayPool<byte>.Shared.Return(triBytes);
			}
		}

		writer.Write(tile.header.bvQuantFactor);
		int bvNodeCount = tile.header.bvNodeCount;
		writer.Write(bvNodeCount);
		if (bvNodeCount > 0)
		{
			int bvIntCount = bvNodeCount * 7;
			var bvInts = ArrayPool<int>.Shared.Rent(bvIntCount);
			try
			{
				for (int i = 0; i < bvNodeCount; ++i)
				{
					int b = i * 7;
					var node = tile.bvTree[i];
					bvInts[b + 0] = node.bmin[0];
					bvInts[b + 1] = node.bmin[1];
					bvInts[b + 2] = node.bmin[2];
					bvInts[b + 3] = node.bmax[0];
					bvInts[b + 4] = node.bmax[1];
					bvInts[b + 5] = node.bmax[2];
					bvInts[b + 6] = node.i;
				}
				writer.Write(MemoryMarshal.AsBytes(bvInts.AsSpan(0, bvIntCount)));
			}
			finally
			{
				ArrayPool<int>.Shared.Return(bvInts);
			}
		}

		writer.Write(tile.header.offMeshBase);
		writer.Write(tile.header.offMeshConCount);
		for (int i = 0; i < tile.header.offMeshConCount; i++)
		{
			var conn = tile.offMeshCons[i];
			SerializeVector3(writer, conn.pos[0].RecastToSystem());
			SerializeVector3(writer, conn.pos[1].RecastToSystem());
			writer.Write(conn.rad);
			writer.Write((ushort)conn.poly);
			writer.Write((byte)conn.flags);
			writer.Write((byte)conn.side);
			writer.Write(conn.userId);
		}
	}

	private static VoxelMap? DeserializeVolume(BinaryReader reader)
	{
		var numLevels = reader.ReadInt32();
		if (numLevels == 0)
			return null;

		var tilesPerLevel = new int[numLevels];
		foreach (ref var l in tilesPerLevel.AsSpan())
			l = reader.ReadInt32();
		var (min, max) = DeserializeBounds(reader);
		var volume = new VoxelMap(min, max, tilesPerLevel);
		DeserializeVolumeTile(reader, volume.RootTile);
		return volume;
	}

	private static VoxelMap? DeserializeVolumeV28(BinaryReader reader)
	{
		var numLevels = reader.ReadInt32();
		if (numLevels == 0)
			return null;

		var tilesPerLevel = new int[numLevels];
		foreach (ref var l in tilesPerLevel.AsSpan())
			l = reader.ReadInt32();
		var (min, max) = DeserializeBounds(reader);
		var volume = new VoxelMap(min, max, tilesPerLevel);
		DeserializeVolumeTileV28(reader, volume.RootTile);
		return volume;
	}

	private static void SerializeVolume(BinaryWriter writer, VoxelMap? volume)
	{
		if (volume == null)
		{
			writer.Write(0); // 0 levels;
			return;
		}

		writer.Write(volume.Levels.Length);
		foreach (ref var l in volume.Levels.AsSpan())
			writer.Write(l.NumCellsX); // note: current assumption is that all dimensions are identical

		SerializeBounds(writer, volume.RootTile.BoundsMin, volume.RootTile.BoundsMax);
		SerializeVolumeTile(writer, volume.RootTile);
	}

	private static void DeserializeVolumeTile(BinaryReader reader, VoxelMap.Tile tile)
	{
		reader.BaseStream.ReadExactly(MemoryMarshal.AsBytes(tile.Contents.AsSpan()));

		var numSubtiles = reader.ReadInt32();
		tile.Subdivision.Capacity = Math.Max(tile.Subdivision.Capacity, numSubtiles);
		for (int i = 0; i < numSubtiles; ++i)
		{
			var subBounds = DeserializeBounds(reader);
			var subTile = new VoxelMap.Tile(tile.Owner, subBounds.min, subBounds.max, tile.Level + 1);
			DeserializeVolumeTile(reader, subTile);
			tile.Subdivision.Add(subTile);
		}
	}

	private static unsafe void DeserializeVolumeTileV28(BinaryReader reader, VoxelMap.Tile tile)
	{
		for (int i = 0; i < tile.Contents.Length; ++i)
		{
			var v = tile.Contents[i] = reader.ReadUInt16();
			if (v == 0 || v == ushort.MaxValue)
			{
				var run = reader.ReadUInt16();
				while (run-- != 0)
					tile.Contents[++i] = v;
			}
		}

		var numSubtiles = reader.ReadInt32();
		for (int i = 0; i < numSubtiles; ++i)
		{
			var subBounds = DeserializeBounds(reader);
			var subTile = new VoxelMap.Tile(tile.Owner, subBounds.min, subBounds.max, tile.Level + 1);
			DeserializeVolumeTileV28(reader, subTile);
			tile.Subdivision.Add(subTile);
		}
	}

	private static void SerializeVolumeTile(BinaryWriter writer, VoxelMap.Tile tile)
	{
		writer.Write(MemoryMarshal.AsBytes(tile.Contents.AsSpan()));

		writer.Write(tile.Subdivision.Count);
		foreach (var sub in tile.Subdivision)
		{
			SerializeBounds(writer, sub.BoundsMin, sub.BoundsMax);
			SerializeVolumeTile(writer, sub);
		}
	}

	private static (Vector3 min, Vector3 max) DeserializeBounds(BinaryReader reader) => (DeserializeVector3(reader), DeserializeVector3(reader));
	private static void SerializeBounds(BinaryWriter writer, Vector3 min, Vector3 max)
	{
		SerializeVector3(writer, min);
		SerializeVector3(writer, max);
	}

	private static Vector3 DeserializeVector3(BinaryReader reader) => new(reader.ReadSingle(), reader.ReadSingle(), reader.ReadSingle());
	private static void SerializeVector3(BinaryWriter writer, Vector3 v)
	{
		writer.Write(v.X);
		writer.Write(v.Y);
		writer.Write(v.Z);
	}

	private sealed class ParallelDeflateWriteStream : Stream
	{
		private const int ChunkSize = 4 * 1024 * 1024;
		private readonly Stream _output;
		private readonly int _batchSize = Math.Clamp(Environment.ProcessorCount / 2, 1, 6);
		private readonly List<(byte[] Buffer, int Length)> _batch = new(6);
		private byte[] _curBuf;
		private int _curPos;
		private bool _finalized;

		public ParallelDeflateWriteStream(Stream output)
		{
			_output = output;
			_curBuf = ArrayPool<byte>.Shared.Rent(ChunkSize);
		}

		public override bool CanRead => false;
		public override bool CanSeek => false;
		public override bool CanWrite => true;
		public override long Length => throw new NotSupportedException();
		public override long Position { get => throw new NotSupportedException(); set => throw new NotSupportedException(); }
		public override void Flush() { }
		public override int Read(byte[] buffer, int offset, int count) => throw new NotSupportedException();
		public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
		public override void SetLength(long value) => throw new NotSupportedException();

		public override void WriteByte(byte value)
		{
			if (_curPos == ChunkSize)
				CommitCurrentChunk();
			_curBuf[_curPos++] = value;
		}

		public override void Write(byte[] buffer, int offset, int count)
			=> Write(buffer.AsSpan(offset, count));

		public override void Write(ReadOnlySpan<byte> buffer)
		{
			while (!buffer.IsEmpty)
			{
				if (_curPos == ChunkSize)
					CommitCurrentChunk();

				int space = ChunkSize - _curPos;
				int toCopy = Math.Min(space, buffer.Length);
				buffer.Slice(0, toCopy).CopyTo(_curBuf.AsSpan(_curPos, toCopy));
				_curPos += toCopy;
				buffer = buffer.Slice(toCopy);
			}
		}

		private void CommitCurrentChunk()
		{
			if (_curPos == 0)
				return;

			_batch.Add((_curBuf, _curPos));
			_curBuf = ArrayPool<byte>.Shared.Rent(ChunkSize);
			_curPos = 0;

			if (_batch.Count >= _batchSize)
				FlushBatch();
		}

		private void FlushBatch()
		{
			int count = _batch.Count;
			if (count == 0)
				return;

			var compStreams = new MemoryStream[count];
			try
			{
				if (count == 1)
				{
					compStreams[0] = CompressChunk(_batch[0].Buffer, _batch[0].Length);
				}
				else
				{
					Parallel.For(0, count, i =>
					{
						compStreams[i] = CompressChunk(_batch[i].Buffer, _batch[i].Length);
					});
				}

				Span<byte> header = stackalloc byte[8];
				for (int i = 0; i < count; ++i)
				{
					int rawLen = _batch[i].Length;
					var ms = compStreams[i];
					ms.TryGetBuffer(out var seg);
					int compLen = seg.Count;
					BitConverter.TryWriteBytes(header.Slice(0, 4), rawLen);
					BitConverter.TryWriteBytes(header.Slice(4, 4), compLen);
					_output.Write(header);
					_output.Write(seg.Array!, seg.Offset, compLen);
				}
			}
			finally
			{
				for (int i = 0; i < count; ++i)
				{
					compStreams[i]?.Dispose();
					ArrayPool<byte>.Shared.Return(_batch[i].Buffer);
				}
				_batch.Clear();
			}
		}

		private static MemoryStream CompressChunk(byte[] rawBuf, int rawLen)
		{
			var ms = new MemoryStream(Math.Max(1024, rawLen / 3));
			using (var ds = new DeflateStream(ms, CompressionLevel.Fastest, true))
				ds.Write(rawBuf, 0, rawLen);
			return ms;
		}

		public void FlushFinal()
		{
			if (_finalized)
				return;
			_finalized = true;

			if (_curPos > 0)
			{
				_batch.Add((_curBuf, _curPos));
				_curPos = 0;
			}
			else
			{
				ArrayPool<byte>.Shared.Return(_curBuf);
			}
			_curBuf = [];

			FlushBatch();

			Span<byte> eof = stackalloc byte[4];
			eof.Clear();
			_output.Write(eof);
		}

		protected override void Dispose(bool disposing)
		{
			if (disposing)
			{
				for (int i = 0; i < _batch.Count; ++i)
					ArrayPool<byte>.Shared.Return(_batch[i].Buffer);
				_batch.Clear();
				if (_curBuf.Length > 0)
				{
					ArrayPool<byte>.Shared.Return(_curBuf);
					_curBuf = [];
				}
			}
			base.Dispose(disposing);
		}
	}

	private sealed class ParallelDeflateReadStream : Stream
	{
		private readonly Stream _input;
		private readonly int _batchSize = Math.Clamp(Environment.ProcessorCount / 2, 1, 6);
		private readonly Queue<(byte[] Buffer, int Length)> _ready = new();
		private byte[]? _curBuf;
		private int _curPos;
		private int _curLen;
		private bool _eof;

		public ParallelDeflateReadStream(Stream input)
		{
			_input = input;
		}

		public override bool CanRead => true;
		public override bool CanSeek => false;
		public override bool CanWrite => false;
		public override long Length => throw new NotSupportedException();
		public override long Position { get => throw new NotSupportedException(); set => throw new NotSupportedException(); }
		public override void Flush() { }
		public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
		public override void SetLength(long value) => throw new NotSupportedException();
		public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();

		public override int ReadByte()
		{
			if (_curPos >= _curLen && !AdvanceChunk())
				return -1;
			return _curBuf![_curPos++];
		}

		public override int Read(byte[] buffer, int offset, int count)
			=> Read(buffer.AsSpan(offset, count));

		public override int Read(Span<byte> buffer)
		{
			int total = 0;
			while (!buffer.IsEmpty)
			{
				if (_curPos >= _curLen && !AdvanceChunk())
					break;

				int avail = _curLen - _curPos;
				int toCopy = Math.Min(avail, buffer.Length);
				_curBuf.AsSpan(_curPos, toCopy).CopyTo(buffer.Slice(0, toCopy));
				_curPos += toCopy;
				buffer = buffer.Slice(toCopy);
				total += toCopy;
			}
			return total;
		}

		private bool AdvanceChunk()
		{
			if (_curBuf != null)
			{
				ArrayPool<byte>.Shared.Return(_curBuf);
				_curBuf = null;
			}
			_curPos = 0;
			_curLen = 0;

			if (_ready.Count == 0)
			{
				if (_eof)
					return false;
				FillBatch();
				if (_ready.Count == 0)
					return false;
			}

			var next = _ready.Dequeue();
			_curBuf = next.Buffer;
			_curLen = next.Length;
			return true;
		}

		private void FillBatch()
		{
			var compressed = new (byte[] CompBuf, int CompLen, int RawLen)[_batchSize];
			int count = 0;
			Span<byte> header = stackalloc byte[8];

			try
			{
				for (int i = 0; i < _batchSize; ++i)
				{
					_input.ReadExactly(header.Slice(0, 4));
					int rawLen = BitConverter.ToInt32(header.Slice(0, 4));
					if (rawLen <= 0)
					{
						_eof = true;
						break;
					}

					_input.ReadExactly(header.Slice(4, 4));
					int compLen = BitConverter.ToInt32(header.Slice(4, 4));
					if (compLen <= 0 || compLen > 64 * 1024 * 1024 || rawLen > 64 * 1024 * 1024)
						throw new InvalidDataException($"Corrupt navmesh chunk header: rawLen={rawLen}, compLen={compLen}");

					byte[] compBuf = ArrayPool<byte>.Shared.Rent(compLen);
					compressed[count++] = (compBuf, compLen, rawLen);
					_input.ReadExactly(compBuf.AsSpan(0, compLen));
				}

				if (count == 0)
					return;

				var rawResults = new byte[count][];
				try
				{
					if (count == 1)
					{
						rawResults[0] = DecompressChunk(compressed[0].CompBuf, compressed[0].CompLen, compressed[0].RawLen);
					}
					else
					{
						Parallel.For(0, count, i =>
						{
							rawResults[i] = DecompressChunk(compressed[i].CompBuf, compressed[i].CompLen, compressed[i].RawLen);
						});
					}

					for (int i = 0; i < count; ++i)
					{
						_ready.Enqueue((rawResults[i], compressed[i].RawLen));
						rawResults[i] = null!;
					}
				}
				catch
				{
					for (int i = 0; i < count; ++i)
					{
						if (rawResults[i] != null)
							ArrayPool<byte>.Shared.Return(rawResults[i]);
					}
					throw;
				}
			}
			finally
			{
				for (int i = 0; i < count; ++i)
					ArrayPool<byte>.Shared.Return(compressed[i].CompBuf);
			}
		}

		private static byte[] DecompressChunk(byte[] compBuf, int compLen, int rawLen)
		{
			byte[] rawBuf = ArrayPool<byte>.Shared.Rent(rawLen);
			try
			{
				using var ms = new MemoryStream(compBuf, 0, compLen, writable: false);
				using var ds = new DeflateStream(ms, CompressionMode.Decompress);
				ds.ReadExactly(rawBuf.AsSpan(0, rawLen));
				return rawBuf;
			}
			catch
			{
				ArrayPool<byte>.Shared.Return(rawBuf);
				throw;
			}
		}

		protected override void Dispose(bool disposing)
		{
			if (disposing)
			{
				if (_curBuf != null)
				{
					ArrayPool<byte>.Shared.Return(_curBuf);
					_curBuf = null;
				}
				while (_ready.Count > 0)
					ArrayPool<byte>.Shared.Return(_ready.Dequeue().Buffer);
			}
			base.Dispose(disposing);
		}
	}
}
