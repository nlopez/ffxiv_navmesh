using FFXIVClientStructs.FFXIV.Client.Game;
using FFXIVClientStructs.FFXIV.Client.LayoutEngine;
using FFXIVClientStructs.FFXIV.Client.LayoutEngine.Layer;
using Lumina.Excel.Sheets;
using System;
using System.Collections.Generic;
using System.Numerics;

namespace Navmesh;

// compact scene definition as extracted from the game's layout
// the goal is to fill it quickly on main thread, and then extract real data in background thread
public class SceneDefinition
{
	public uint TerritoryID;
	public uint CFCID;
	public byte HousingDivision;
	public SortedSet<uint> FestivalLayers = new();
	public List<uint> ZoneSGs = new();
	public List<string> Terrains = new();
	public Dictionary<uint, (Transform transform, Vector3 bbMin, Vector3 bbMax)> AnalyticShapes = new(); // key = crc; used by bgparts
	public Dictionary<uint, string> MeshPaths = new(); // key = crc, value = pcb path; used by all colliders
	public List<(ulong key, Transform transform, uint crc, ulong matId, ulong matMask, bool analytic)> BgParts = new();
	public List<(ulong key, Transform transform, uint crc, ulong matId, ulong matMask, ColliderType type)> Colliders = new();
	public List<(ulong key, Transform transform)> ExitRanges = new();
	public List<VolumePortal> VolumePortals = new();

	public unsafe void FillFromActiveLayout()
	{
		FillFromLayout(LayoutWorld.Instance()->GlobalLayout);
		FillFromLayout(LayoutWorld.Instance()->ActiveLayout);
	}

	public unsafe void FillFromLayout(LayoutManager* layout)
	{
		if (layout == null || layout->InitState != 7 || layout->FestivalStatus is > 0 and < 5)
			return;

		var filter = LayoutUtils.FindFilter(layout);
		TerritoryID = filter != null ? filter->TerritoryTypeId : layout->TerritoryTypeId;
		CFCID = filter != null ? filter->CfcId : layout->CfcId;
		ZoneSGs.AddRange(LayoutUtils.GetZoneSharedGroupsEnabled(TerritoryID));

		var intendedUse = Service.LuminaRow<TerritoryType>(TerritoryID)?.TerritoryIntendedUse.RowId;
		var isDeepDungeon = intendedUse == 31;
		var isHousingArea = intendedUse == 13;
		if (isHousingArea)
		{
			var hm = HousingManager.Instance();
			HousingDivision = hm != null ? hm->GetCurrentDivision() : (byte)0;
		}

		int bgAdded = 0;
		float bgMinX = float.PositiveInfinity, bgMaxX = float.NegativeInfinity;
		float bgMinZ = float.PositiveInfinity, bgMaxZ = float.NegativeInfinity;
		int collAdded = 0;

		foreach (var (k, v) in layout->Layers)
		{
			if (v.Value->FestivalId != 0)
			{
				FestivalLayers.Add(((uint)v.Value->FestivalSubId << 16) | v.Value->FestivalId);
			}
		}

		foreach (var (k, v) in layout->CrcToAnalyticShapeData)
		{
			AnalyticShapes[k.Key] = (v.Transform, v.BoundsMin, v.BoundsMax);
		}

		foreach (var (k, v) in layout->Terrains)
		{
			Terrains.Add($"{v.Value->PathString}/collision");
		}

		var bgParts = LayoutUtils.FindPtr(ref layout->InstancesByType, InstanceType.BgPart);
		if (bgParts != null)
		{
			foreach (var (k, v) in *bgParts)
			{
				var cast = (BgPartsLayoutInstance*)v.Value;
				// this is some bgpart-specific "is active" flag
				if ((cast->Flags3 & 0x10) == 0)
				{
					// hack: per-room colliders are toggled by the active flag, but for e.g. bitmap generation, they should always be accounted for (vnav isn't useful on its own in deep dungeons anyway)
					if (!isDeepDungeon)
						continue;
				}

				if (cast->AnalyticShapeDataCrc != 0)
				{
					var transform = *v.Value->GetTransformImpl();
					BgParts.Add((k, transform, cast->AnalyticShapeDataCrc, ((ulong)cast->CollisionMaterialIdHigh << 32) | cast->CollisionMaterialIdLow, ((ulong)cast->CollisionMaterialMaskHigh << 32) | cast->CollisionMaterialMaskLow, true));
					if (isHousingArea)
					{
						bgAdded++;
						if (transform.Translation.X < bgMinX) bgMinX = transform.Translation.X;
						if (transform.Translation.X > bgMaxX) bgMaxX = transform.Translation.X;
						if (transform.Translation.Z < bgMinZ) bgMinZ = transform.Translation.Z;
						if (transform.Translation.Z > bgMaxZ) bgMaxZ = transform.Translation.Z;
					}
				}
				else if (cast->CollisionMeshPathCrc != 0)
				{
					if (!MeshPaths.ContainsKey(cast->CollisionMeshPathCrc))
						MeshPaths[cast->CollisionMeshPathCrc] = LayoutUtils.ReadString(LayoutUtils.FindPtr(ref layout->CrcToPath, cast->CollisionMeshPathCrc));
					var transform = *v.Value->GetTransformImpl();
					BgParts.Add((k, transform, cast->CollisionMeshPathCrc, ((ulong)cast->CollisionMaterialIdHigh << 32) | cast->CollisionMaterialIdLow, ((ulong)cast->CollisionMaterialMaskHigh << 32) | cast->CollisionMaterialMaskLow, false));
					if (isHousingArea)
					{
						bgAdded++;
						if (transform.Translation.X < bgMinX) bgMinX = transform.Translation.X;
						if (transform.Translation.X > bgMaxX) bgMaxX = transform.Translation.X;
						if (transform.Translation.Z < bgMinZ) bgMinZ = transform.Translation.Z;
						if (transform.Translation.Z > bgMaxZ) bgMaxZ = transform.Translation.Z;
					}
				}
			}
		}

		var colliders = LayoutUtils.FindPtr(ref layout->InstancesByType, InstanceType.CollisionBox);
		if (colliders != null)
		{
			foreach (var (k, v) in *colliders)
			{
				var cast = (CollisionBoxLayoutInstance*)v.Value;
				if ((cast->Flags3 & 0x10) == 0)
					continue;

				if (cast->PcbPathCrc != 0 && !MeshPaths.ContainsKey(cast->PcbPathCrc))
					MeshPaths[cast->PcbPathCrc] = LayoutUtils.ReadString(LayoutUtils.FindPtr(ref layout->CrcToPath, cast->PcbPathCrc));
				Colliders.Add((k, cast->Transform, cast->PcbPathCrc, ((ulong)cast->MaterialIdHigh << 32) | cast->MaterialIdLow, ((ulong)cast->MaterialMaskHigh << 32) | cast->MaterialMaskLow, cast->TriggerBoxLayoutInstance.Type));
				if (isHousingArea)
				{
					collAdded++;
				}
			}
		}

		var exitRanges = LayoutUtils.FindPtr(ref layout->InstancesByType, InstanceType.ExitRange);
		if (exitRanges != null)
		{
			var popPositions = new Dictionary<uint, Vector3>();
			var popRanges = LayoutUtils.FindPtr(ref layout->InstancesByType, InstanceType.PopRange);
			if (popRanges != null)
			{
				foreach (var (_, pv) in *popRanges)
				{
					popPositions[pv.Value->Id.InstanceKey] = pv.Value->GetTransformImpl()->Translation;
				}
			}

			foreach (var (k, v) in *exitRanges)
			{
				var cast = (ExitRangeLayoutInstance*)v.Value;
				var xform = *v.Value->GetTransformImpl();
				if (cast->ExitType == ExitRangeType.ZoneLine)
				{
					ExitRanges.Add((k, xform));
				}
				else if (cast->ExitType == ExitRangeType.Invisible
					&& cast->TerritoryType == 0
					&& cast->DestInstanceId != 0
					&& popPositions.TryGetValue(cast->DestInstanceId, out var destPos))
				{
					var triggerPos = xform.Translation;
					if (Vector3.Distance(triggerPos, destPos) >= 8.0f
						&& MathF.Max(MathF.Abs(xform.Scale.X), MathF.Abs(xform.Scale.Y)) >= 2.0f)
					{
						var approachPos = triggerPos;
						if (cast->ReturnInstanceId != 0
							&& popPositions.TryGetValue(cast->ReturnInstanceId, out var returnPos))
						{
							float returnDist = Vector3.Distance(returnPos, triggerPos);
							if (returnDist > 0.5f)
								approachPos = triggerPos + Vector3.Normalize(returnPos - triggerPos) * MathF.Min(4.0f, returnDist * 0.5f);
						}
						VolumePortals.Add(new VolumePortal(triggerPos, approachPos, destPos));
					}
				}
			}
		}

		if (isHousingArea)
		{
			var bounds = bgAdded > 0 ? $"X=[{bgMinX:F1}..{bgMaxX:F1}] Z=[{bgMinZ:F1}..{bgMaxZ:F1}]" : "none";
			Service.Log.Debug($"[HousingScene] Territory {TerritoryID} div={HousingDivision}: BgParts={bgAdded} {bounds}, Colliders={collAdded}");
		}
	}
}
