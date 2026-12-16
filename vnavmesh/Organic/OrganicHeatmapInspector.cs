using Dalamud.Bindings.ImGui;
using DotRecast.Core.Numerics;
using DotRecast.Detour;
using Navmesh.Movement;
using System;
using System.Numerics;

namespace Navmesh.Organic;

public static class OrganicHeatmapInspector
{
    private const int SampleRes = 48;
    private const float CanvasSizePx = 240f;
    private const float WorldSpan = 64f;

    public static void Draw(
        OrganicHeatmapMode mode,
        NavmeshManager? manager,
        FollowPath? follow,
        in OrganicConfigSnapshot cfg)
    {
        if (mode == OrganicHeatmapMode.Off)
            return;

        var player = Service.ObjectTable.LocalPlayer;
        if (player == null || manager?.Navmesh == null || manager.Query == null)
        {
            ImGui.TextDisabled("Heatmap waiting for local player and active zone navmesh...");
            return;
        }

        var center = player.Position;
        var drawList = ImGui.GetWindowDrawList();
        var canvasMin = ImGui.GetCursorScreenPos();
        var canvasMax = canvasMin + new Vector2(CanvasSizePx, CanvasSizePx);
        ImGui.InvisibleButton("##organic_heatmap_canvas", new Vector2(CanvasSizePx, CanvasSizePx));

        drawList.AddRectFilled(canvasMin, canvasMax, ImGui.ColorConvertFloat4ToU32(new Vector4(0.06f, 0.07f, 0.09f, 1.0f)), 4f);

        float cellPx = CanvasSizePx / SampleRes;
        float stepWorld = WorldSpan / SampleRes;
        float minWorldX = center.X - WorldSpan * 0.5f;
        float minWorldZ = center.Z - WorldSpan * 0.5f;

        var phero = mode == OrganicHeatmapMode.SimplexAndPheromone
            ? manager.Query.Pheromones.CreateSnapshot(cfg.PheromoneDecaySeconds)
            : PheromoneSnapshot.Empty;
        var previewSimplex = new RotatedSimplexField(
            Vector3.UnitX, Vector3.UnitY, Vector3.UnitZ, Vector3.Zero, 1f / MathF.Max(1f, cfg.SimplexWavelength), 1337L);

        var nav = manager.Navmesh.Mesh;
        var meshQuery = manager.Query.MeshQuery;
        var esdf = manager.Navmesh.Esdf;
        var crowd = follow?.DynamicCostField;
        var filter = new DtQueryDefaultFilter();
        var halfExt = new RcVec3f(1.0f, 3.0f, 1.0f);

        for (int gz = 0; gz < SampleRes; ++gz)
        {
            float wz = minWorldZ + (gz + 0.5f) * stepWorld;
            float py0 = canvasMin.Y + gz * cellPx;
            float py1 = py0 + cellPx + 0.5f;

            for (int gx = 0; gx < SampleRes; ++gx)
            {
                float wx = minWorldX + (gx + 0.5f) * stepWorld;
                float px0 = canvasMin.X + gx * cellPx;
                float px1 = px0 + cellPx + 0.5f;
                var samplePos = new Vector3(wx, center.Y, wz);

                float val01 = 0f;
                bool valid = true;

                switch (mode)
                {
                    case OrganicHeatmapMode.SimplexAndPheromone:
                        float s01 = 0.5f * (previewSimplex.Sample(samplePos) + 1f) * cfg.SimplexAmplitude;
                        float h01 = cfg.PheromoneWeight * phero.Sample(samplePos);
                        val01 = Math.Clamp((s01 + h01) / 1.1f, 0f, 1f);
                        break;

                    case OrganicHeatmapMode.TerrainDesirePath:
                        meshQuery.FindNearestPoly(samplePos.SystemToRecast(), halfExt, filter, out var pRef, out _, out bool over);
                        if (pRef == 0 || !over || nav.GetPolyFlags(pRef, out int flags).Failed())
                        {
                            valid = false;
                        }
                        else if (Navmesh.TryGetTerrainMetrics(flags, out float clr, out float rgh))
                        {
                            float edge = 1f - clr;
                            float pen = edge * edge * cfg.TerrainClearanceWeight + rgh * cfg.TerrainRoughnessWeight;
                            val01 = Math.Clamp(pen / 1.0f, 0f, 1f);
                        }
                        break;

                    case OrganicHeatmapMode.Esdf2D:
                        if (esdf != null && esdf.Has2D && esdf.Sample2D(samplePos, out float wallD, out _))
                            val01 = 1f - Math.Clamp(wallD / MathF.Max(0.5f, cfg.EsdfGroundRepulsionRadius), 0f, 1f);
                        else
                            valid = false;
                        break;

                    case OrganicHeatmapMode.CrowdAvoidance:
                        if (crowd != null && crowd.HasEntities && crowd.Sample(samplePos, out float cCost, out _))
                            val01 = Math.Clamp(cCost / 2.5f, 0f, 1f);
                        break;
                }

                if (!valid)
                    continue;

                uint col = ColorRampTurbo(val01, alpha: 0.82f);
                drawList.AddRectFilled(new Vector2(px0, py0), new Vector2(px1, py1), col);
            }
        }

        // Overlay active waypoints & Pure Pursuit lookahead target
        Vector2 WorldToCanvas(Vector3 w) => new(
            canvasMin.X + ((w.X - minWorldX) / WorldSpan) * CanvasSizePx,
            canvasMin.Y + ((w.Z - minWorldZ) / WorldSpan) * CanvasSizePx);

        if (follow != null && follow.Waypoints.Count > 0)
        {
            uint pathCol = ImGui.ColorConvertFloat4ToU32(new Vector4(0.95f, 0.95f, 1.0f, 0.95f));
            Vector2 prev = WorldToCanvas(center);
            for (int i = 0; i < follow.Waypoints.Count; ++i)
            {
                Vector2 cur = WorldToCanvas(follow.Waypoints[i].Position);
                if (IsInside(prev, canvasMin, canvasMax) || IsInside(cur, canvasMin, canvasMax))
                    drawList.AddLine(prev, cur, pathCol, 1.8f);
                drawList.AddCircleFilled(cur, 2.5f, pathCol);
                prev = cur;
            }

            Vector2 steerPt = WorldToCanvas(follow.LastSteeringTarget);
            if (IsInside(steerPt, canvasMin, canvasMax))
            {
                uint steerCol = ImGui.ColorConvertFloat4ToU32(new Vector4(0.2f, 1.0f, 0.55f, 1.0f));
                drawList.AddLine(WorldToCanvas(center), steerPt, steerCol, 2.0f);
                drawList.AddCircleFilled(steerPt, 4.0f, steerCol);
            }
        }

        // Player marker at center
        var pCanvas = WorldToCanvas(center);
        var fwd = new Vector2(MathF.Sin(player.Rotation), MathF.Cos(player.Rotation));
        uint playerCol = ImGui.ColorConvertFloat4ToU32(new Vector4(1.0f, 1.0f, 1.0f, 1.0f));
        drawList.AddCircleFilled(pCanvas, 4.0f, playerCol);
        drawList.AddLine(pCanvas, pCanvas + fwd * 10f, playerCol, 2.0f);
        drawList.AddRect(canvasMin, canvasMax, ImGui.ColorConvertFloat4ToU32(new Vector4(0.35f, 0.38f, 0.44f, 1.0f)), 4f);
    }

    private static bool IsInside(Vector2 p, Vector2 min, Vector2 max)
        => p.X >= min.X && p.X <= max.X && p.Y >= min.Y && p.Y <= max.Y;

    private static uint ColorRampTurbo(float t, float alpha)
    {
        t = Math.Clamp(t, 0f, 1f);
        var c = t < 0.33f
            ? Vector3.Lerp(new Vector3(0.10f, 0.16f, 0.36f), new Vector3(0.12f, 0.65f, 0.68f), t / 0.33f)
            : t < 0.66f
                ? Vector3.Lerp(new Vector3(0.12f, 0.65f, 0.68f), new Vector3(0.94f, 0.78f, 0.18f), (t - 0.33f) / 0.33f)
                : Vector3.Lerp(new Vector3(0.94f, 0.78f, 0.18f), new Vector3(0.92f, 0.20f, 0.16f), (t - 0.66f) / 0.34f);
        return ImGui.ColorConvertFloat4ToU32(new Vector4(c.X, c.Y, c.Z, alpha));
    }
}
