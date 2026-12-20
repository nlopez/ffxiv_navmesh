using Dalamud.Bindings.ImGui;
using Dalamud.Interface.Components;
using Dalamud.Interface.Utility.Raii;
using Newtonsoft.Json.Linq;
using System;
using System.Diagnostics;
using System.IO;

namespace Navmesh;

public class Config
{
    private const int _version = 5;

    public bool AutoLoadNavmesh = true;
    public bool EnableDTR = true;
    public bool ShowQueryStatusInDTR = true;
    public bool AlignCameraToMovement;
    public float AlignCameraHeight = -15;
    public bool ShowWaypoints;
    public bool ForceShowGameCollision;
    public bool CancelMoveOnUserInput;
    public bool StopOnStuck = false;
    public float StuckTolerance = 0.05f;
    public int StuckTimeoutMs = 500;
    public bool RetryOnStuck = true;
    public float RandomnessMultiplier = 1f;
    public int BuildMaxCores = 1;
    public bool UseSharedMeshCache = true;
    public string SharedCacheDirectory = "";

    public bool EnableOrganicMovement = true;
    public bool EnableSimplexPheromone = true;
    public float SimplexAmplitude = 0.28f;
    public float SimplexWavelength = 32f;
    public float PheromoneWeight = 0.65f;
    public float PheromoneDecaySeconds = 120f;
    public bool EnableHomotopySampling = true;
    public float HomotopyPenalty = 1.6f;
    public float HomotopyLengthTolerance = 1.10f;
    public float HomotopyTemperature = 14f;
    public float HomotopyCameraBias = 0.6f;
    public bool EnableElasticRelaxation = true;
    public float PortalMargin = 0.55f;
    public float ElasticCurvatureWeight = 2.5f;
    public float ElasticDriftWeight = 0.15f;
    public float ElasticDriftSigma = 0.22f;
    public bool EnableTerrainDesirePath = true;
    public float TerrainClearanceWeight = 0.45f;
    public float TerrainRoughnessWeight = 0.35f;
    public bool EnableOrganicSteering = true;
    public float SaccadicCameraLeadMs = 300f;
    public float ChordDeadbandDeg = 12f;
    public bool EnableArrivalDispersion = true;
    public float ExactTargetJitter = 0.20f;
    public bool EnableAnisotropicFlight = true;
    public float FlightCruiseClearance = 16f;
    public float FlightGroundPenaltyWeight = 1.4f;
    public float FlightCeilingPenaltyWeight = 0.25f;
    public bool EnableFlightSmoothing = true;

    public bool EnableGpuVoxelization = true;
    public float GpuCellSize = 0.25f;
    public float GpuCellHeight = 0.125f;
    public bool EnableAnticipatoryCurbJump = false;

    public bool EnableEsdfWallRepulsion = true;
    public float EsdfGroundRepulsionRadius = 3.5f;
    public float EsdfGroundRepulsionWeight = 1.8f;
    public float EsdfFlightRepulsionRadius = 8.0f;
    public float EsdfFlightRepulsionWeight = 2.2f;

    public bool EnableDynamicEntityAvoidance = true;
    public float DynamicEntityPersonalSpace = 0.85f;
    public float DynamicEntityAvoidanceWeight = 1.6f;
    public float DynamicEntityMaxDeflection = 2.5f;
    public bool AvoidPlayersAtGatheringNodes = true;
    public bool AvoidPlayersAtInteractables = true;

    public Organic.OrganicPreset OrganicPreset = Organic.OrganicPreset.Natural;
    public Organic.OrganicHeatmapMode HeatmapMode = Organic.OrganicHeatmapMode.Off;
    public bool EnableRawPathRelaxation = true;
    public bool EnableLedgeDropLinks = true;
    public bool AutoDumpTelemetryOnAnomaly = true;

    [NonSerialized, Newtonsoft.Json.JsonIgnore] public NavmeshManager? ActiveManager;
    [NonSerialized, Newtonsoft.Json.JsonIgnore] public Movement.FollowPath? ActiveFollowPath;

    public void ApplyOrganicPreset(Organic.OrganicPreset preset)
    {
        OrganicPreset = preset;
        switch (preset)
        {
            case Organic.OrganicPreset.Subtle:
                RandomnessMultiplier = 0.45f;
                SimplexAmplitude = 0.14f;
                SimplexWavelength = 38f;
                PheromoneWeight = 0.35f;
                HomotopyLengthTolerance = 1.06f;
                PortalMargin = 0.45f;
                ElasticCurvatureWeight = 2.0f;
                ElasticDriftSigma = 0.10f;
                SaccadicCameraLeadMs = 220f;
                ChordDeadbandDeg = 8f;
                ExactTargetJitter = 0.12f;
                break;

            case Organic.OrganicPreset.Natural:
                RandomnessMultiplier = 0.85f;
                SimplexAmplitude = 0.24f;
                SimplexWavelength = 32f;
                PheromoneWeight = 0.60f;
                HomotopyLengthTolerance = 1.10f;
                PortalMargin = 0.55f;
                ElasticCurvatureWeight = 2.5f;
                ElasticDriftSigma = 0.20f;
                SaccadicCameraLeadMs = 320f;
                ChordDeadbandDeg = 12f;
                ExactTargetJitter = 0.20f;
                break;

            case Organic.OrganicPreset.HighVariance:
                RandomnessMultiplier = 1.00f;
                SimplexAmplitude = 0.38f;
                SimplexWavelength = 26f;
                PheromoneWeight = 0.95f;
                HomotopyLengthTolerance = 1.16f;
                PortalMargin = 0.70f;
                ElasticCurvatureWeight = 3.2f;
                ElasticDriftSigma = 0.30f;
                SaccadicCameraLeadMs = 420f;
                ChordDeadbandDeg = 15f;
                ExactTargetJitter = 0.23f;
                break;
        }
        NotifyModified();
    }

    public Organic.OrganicConfigSnapshot CreateOrganicSnapshot() => new(
        EnableOrganicMovement,
        Math.Clamp(RandomnessMultiplier, 0f, 1f),
        EnableSimplexPheromone,
        SimplexAmplitude,
        SimplexWavelength,
        PheromoneWeight,
        PheromoneDecaySeconds,
        EnableHomotopySampling,
        HomotopyPenalty,
        HomotopyLengthTolerance,
        HomotopyTemperature,
        HomotopyCameraBias,
        EnableElasticRelaxation,
        PortalMargin,
        ElasticCurvatureWeight,
        ElasticDriftWeight,
        ElasticDriftSigma,
        EnableRawPathRelaxation,
        EnableTerrainDesirePath,
        TerrainClearanceWeight,
        TerrainRoughnessWeight,
        EnableLedgeDropLinks,
        EnableOrganicSteering,
        SaccadicCameraLeadMs,
        ChordDeadbandDeg,
        EnableArrivalDispersion,
        ExactTargetJitter,
        EnableAnisotropicFlight,
        FlightCruiseClearance,
        FlightGroundPenaltyWeight,
        FlightCeilingPenaltyWeight,
        EnableFlightSmoothing,
        EnableGpuVoxelization,
        GpuCellSize,
        GpuCellHeight,
        EnableAnticipatoryCurbJump,
        EnableEsdfWallRepulsion,
        EsdfGroundRepulsionRadius,
        EsdfGroundRepulsionWeight,
        EsdfFlightRepulsionRadius,
        EsdfFlightRepulsionWeight,
        EnableDynamicEntityAvoidance,
        DynamicEntityPersonalSpace,
        DynamicEntityAvoidanceWeight,
        DynamicEntityMaxDeflection,
        AvoidPlayersAtGatheringNodes,
        AvoidPlayersAtInteractables);

    private static readonly int realMaxCores = Environment.ProcessorCount;

    public event Action? Modified;

    public void NotifyModified() => Modified?.Invoke();

    public void Draw()
    {
        if (ImGui.Checkbox("Automatically load/build navigation data when changing zones", ref AutoLoadNavmesh))
            NotifyModified();
        if (ImGui.Checkbox("Enable DTR bar", ref EnableDTR))
            NotifyModified();
        if (ImGui.Checkbox("Show detailed query status in DTR", ref ShowQueryStatusInDTR))
            NotifyModified();
        if (ImGui.Checkbox("Align camera to movement direction", ref AlignCameraToMovement))
            NotifyModified();
        using (ImRaii.Disabled(!AlignCameraToMovement))
        {
            ImGui.SetNextItemWidth(200);
            if (ImGui.SliderFloat("Camera height (degrees)", ref AlignCameraHeight, -75, 75))
                NotifyModified();
        }
        if (ImGui.Checkbox("Show active waypoints", ref ShowWaypoints))
            NotifyModified();
        if (ImGui.Checkbox("Always visualize game collision", ref ForceShowGameCollision))
            NotifyModified();
        if (ImGui.Checkbox("Cancel current path on player movement input", ref CancelMoveOnUserInput))
            NotifyModified();
        if (ImGui.Checkbox("Stop pathing when stuck", ref StopOnStuck))
            NotifyModified();

        ImGui.SetNextItemWidth(200);
        if (ImGui.SliderInt("Max cores used during mesh build", ref BuildMaxCores, -8, realMaxCores))
            NotifyModified();
        ImGuiComponents.HelpMarker("0 = use all available; positive number = use that many cores; negative number = leave that many cores idle");

        if (ImGui.Checkbox("Share navmesh cache across characters on this machine", ref UseSharedMeshCache))
            NotifyModified();
        using (ImRaii.Disabled(!UseSharedMeshCache))
        {
            ImGui.SetNextItemWidth(300);
            if (ImGui.InputText("Shared cache directory (blank = default)", ref SharedCacheDirectory, 260))
                NotifyModified();
            ImGuiComponents.HelpMarker($"Default: {SharedMeshCache.DefaultSharedCacheDirectory}");
        }

        if (StopOnStuck)
        {
            if (ImGui.SliderFloat("Stuck tolerance (yalms/second)", ref StuckTolerance, 0.5f, 3f))
                NotifyModified();
            if (ImGui.IsItemHovered())
                ImGui.SetTooltip("The minimum distance the object must move each frame to avoid being considered stuck.");

            if (ImGui.SliderInt("Stuck timeout (ms)", ref StuckTimeoutMs, 100, 10_000))
                NotifyModified();
            if (ImGui.IsItemHovered())
                ImGui.SetTooltip("How long you can remain under the stuck threshold before stopping.");

            if (ImGui.Checkbox("Retry pathing after stop", ref RetryOnStuck))
                NotifyModified();
            if (ImGui.IsItemHovered())
                ImGui.SetTooltip("If enabled, the agent will attempt to re-path after being considered stuck.");
        }

        ImGui.SetNextItemWidth(200);
        if (ImGui.SliderFloat("Randomness Multiplier", ref RandomnessMultiplier, 0f, 1.0f, "%.2f"))
            NotifyModified();

        if (ImGui.CollapsingHeader("Organic Pathing & Movement"))
        {
            if (ImGui.Checkbox("Enable organic pathing and steering", ref EnableOrganicMovement))
                NotifyModified();

            using (ImRaii.Disabled(!EnableOrganicMovement))
            {
                ImGui.TextUnformatted("Movement Profile:");
                ImGui.SameLine();
                if (ImGui.RadioButton("Subtle", OrganicPreset == Organic.OrganicPreset.Subtle))
                    ApplyOrganicPreset(Organic.OrganicPreset.Subtle);
                ImGui.SameLine();
                if (ImGui.RadioButton("Natural", OrganicPreset == Organic.OrganicPreset.Natural))
                    ApplyOrganicPreset(Organic.OrganicPreset.Natural);
                ImGui.SameLine();
                if (ImGui.RadioButton("High Variance", OrganicPreset == Organic.OrganicPreset.HighVariance))
                    ApplyOrganicPreset(Organic.OrganicPreset.HighVariance);
                if (OrganicPreset == Organic.OrganicPreset.Custom)
                {
                    ImGui.SameLine();
                    ImGui.TextDisabled("(Custom)");
                }

                void MarkCustomAndNotify()
                {
                    OrganicPreset = Organic.OrganicPreset.Custom;
                    NotifyModified();
                }

                if (ImGui.Checkbox("Relax raw Path.MoveTo IPC waypoints", ref EnableRawPathRelaxation))
                    NotifyModified();
                if (ImGui.Checkbox("Spontaneous terrace drop-links (rebuild mesh)", ref EnableLedgeDropLinks))
                    NotifyModified();
                if (ImGui.Checkbox("Real-time SIMD crowd avoidance", ref EnableDynamicEntityAvoidance))
                    NotifyModified();
                if (ImGui.Checkbox("Avoid landing on players at gathering nodes", ref AvoidPlayersAtGatheringNodes))
                    NotifyModified();
                if (ImGui.Checkbox("Avoid standing on players at NPCs / vendors / interactables", ref AvoidPlayersAtInteractables))
                    NotifyModified();

                ImGui.SetNextItemWidth(220);
                int hm = (int)HeatmapMode;
                string[] hmLabels = ["Off", "Simplex + Pheromone Heat", "Terrain Desire-Path Penalty", "Stitched 2D ESDF Wall Field", "SIMD Crowd Gaussians"];
                if (ImGui.Combo("Live 64x64y Heatmap Radar", ref hm, hmLabels, hmLabels.Length))
                    HeatmapMode = (Organic.OrganicHeatmapMode)hm;

                if (HeatmapMode != Organic.OrganicHeatmapMode.Off)
                    Organic.OrganicHeatmapInspector.Draw(HeatmapMode, ActiveManager, ActiveFollowPath, CreateOrganicSnapshot());

                if (ImGui.TreeNode("Advanced Tuning"))
                {
                    if (ImGui.Checkbox("Coherent 3D Simplex + Pheromone repulsion", ref EnableSimplexPheromone)) NotifyModified();
                    using (ImRaii.Disabled(!EnableSimplexPheromone))
                    {
                        ImGui.SetNextItemWidth(200);
                        if (ImGui.SliderFloat("Simplex amplitude", ref SimplexAmplitude, 0f, 0.6f, "%.2f")) MarkCustomAndNotify();
                        ImGui.SetNextItemWidth(200);
                        if (ImGui.SliderFloat("Simplex wavelength (yalms)", ref SimplexWavelength, 20f, 60f, "%.1f")) MarkCustomAndNotify();
                        ImGui.SetNextItemWidth(200);
                        if (ImGui.SliderFloat("Pheromone weight", ref PheromoneWeight, 0f, 2.0f, "%.2f")) MarkCustomAndNotify();
                        ImGui.SetNextItemWidth(200);
                        if (ImGui.SliderFloat("Pheromone decay (s)", ref PheromoneDecaySeconds, 30f, 300f, "%.0f")) NotifyModified();
                    }

                    if (ImGui.Checkbox("Penalty-inflated homotopy sampling", ref EnableHomotopySampling)) NotifyModified();
                    using (ImRaii.Disabled(!EnableHomotopySampling))
                    {
                        ImGui.SetNextItemWidth(200);
                        if (ImGui.SliderFloat("Homotopy penalty", ref HomotopyPenalty, 1.2f, 2.2f, "%.2f")) NotifyModified();
                        ImGui.SetNextItemWidth(200);
                        if (ImGui.SliderFloat("Homotopy max length ratio", ref HomotopyLengthTolerance, 1.0f, 1.30f, "%.2f")) MarkCustomAndNotify();
                        ImGui.SetNextItemWidth(200);
                        if (ImGui.SliderFloat("Homotopy temperature (beta)", ref HomotopyTemperature, 2f, 30f, "%.1f")) NotifyModified();
                        ImGui.SetNextItemWidth(200);
                        if (ImGui.SliderFloat("Homotopy camera bias", ref HomotopyCameraBias, 0f, 2.0f, "%.2f")) NotifyModified();
                    }

                    if (ImGui.Checkbox("Elastic portal relaxation", ref EnableElasticRelaxation)) NotifyModified();
                    using (ImRaii.Disabled(!EnableElasticRelaxation))
                    {
                        ImGui.SetNextItemWidth(200);
                        if (ImGui.SliderFloat("Portal edge margin (yalms)", ref PortalMargin, 0f, 1.5f, "%.2f")) MarkCustomAndNotify();
                        ImGui.SetNextItemWidth(200);
                        if (ImGui.SliderFloat("Elastic curvature weight", ref ElasticCurvatureWeight, 0f, 8.0f, "%.2f")) MarkCustomAndNotify();
                        ImGui.SetNextItemWidth(200);
                        if (ImGui.SliderFloat("Elastic drift weight", ref ElasticDriftWeight, 0f, 1.0f, "%.2f")) NotifyModified();
                        ImGui.SetNextItemWidth(200);
                        if (ImGui.SliderFloat("Elastic drift sigma", ref ElasticDriftSigma, 0f, 0.4f, "%.2f")) MarkCustomAndNotify();
                    }

                    if (ImGui.Checkbox("Implicit desire-path terrain bias", ref EnableTerrainDesirePath)) NotifyModified();
                    using (ImRaii.Disabled(!EnableTerrainDesirePath))
                    {
                        ImGui.SetNextItemWidth(200);
                        if (ImGui.SliderFloat("Clearance bias weight", ref TerrainClearanceWeight, 0f, 1.5f, "%.2f")) NotifyModified();
                        ImGui.SetNextItemWidth(200);
                        if (ImGui.SliderFloat("Roughness bias weight", ref TerrainRoughnessWeight, 0f, 1.5f, "%.2f")) NotifyModified();
                    }

                    if (ImGui.Checkbox("Organic steering & minimum-jerk saccades", ref EnableOrganicSteering)) NotifyModified();
                    using (ImRaii.Disabled(!EnableOrganicSteering))
                    {
                        ImGui.SetNextItemWidth(200);
                        if (ImGui.SliderFloat("Saccadic camera lead (ms)", ref SaccadicCameraLeadMs, 0f, 600f, "%.0f")) MarkCustomAndNotify();
                        ImGui.SetNextItemWidth(200);
                        if (ImGui.SliderFloat("Chord deadband (deg)", ref ChordDeadbandDeg, 0f, 20f, "%.1f")) MarkCustomAndNotify();
                    }

                    if (ImGui.Checkbox("Annular LoS-checked arrival dispersion", ref EnableArrivalDispersion)) NotifyModified();
                    using (ImRaii.Disabled(!EnableArrivalDispersion))
                    {
                        ImGui.SetNextItemWidth(200);
                        if (ImGui.SliderFloat("Exact-target jitter (yalms)", ref ExactTargetJitter, 0f, 0.4f, "%.2f")) MarkCustomAndNotify();
                    }

                    if (ImGui.Checkbox("Anisotropic 3D flight profile", ref EnableAnisotropicFlight)) NotifyModified();
                    using (ImRaii.Disabled(!EnableAnisotropicFlight))
                    {
                        ImGui.SetNextItemWidth(200);
                        if (ImGui.SliderFloat("Flight cruise clearance (yalms)", ref FlightCruiseClearance, 6f, 35f, "%.1f")) NotifyModified();
                        ImGui.SetNextItemWidth(200);
                        if (ImGui.SliderFloat("Flight ground penalty weight", ref FlightGroundPenaltyWeight, 0f, 3.0f, "%.2f")) NotifyModified();
                        ImGui.SetNextItemWidth(200);
                        if (ImGui.SliderFloat("Flight ceiling penalty weight", ref FlightCeilingPenaltyWeight, 0f, 1.0f, "%.2f")) NotifyModified();
                    }
                    if (ImGui.Checkbox("Banked arc & flare flight smoothing", ref EnableFlightSmoothing)) NotifyModified();

                    ImGui.Separator();
                    ImGui.TextUnformatted("GPU Voxelizer & Stitched ESDF (Rebuild via /vnav rebuild)");
                    if (ImGui.Checkbox("High-res orthographic GPU voxelization", ref EnableGpuVoxelization)) NotifyModified();
                    using (ImRaii.Disabled(!EnableGpuVoxelization))
                    {
                        ImGui.SetNextItemWidth(200);
                        if (ImGui.SliderFloat("GPU cell size XZ (yalms)", ref GpuCellSize, 0.08f, 0.25f, "%.2f")) NotifyModified();
                        ImGui.SetNextItemWidth(200);
                        if (ImGui.SliderFloat("GPU cell height Y (yalms)", ref GpuCellHeight, 0.05f, 0.25f, "%.3f")) NotifyModified();
                    }
                    if (ImGui.Checkbox("Anticipatory running jump over curbs", ref EnableAnticipatoryCurbJump)) NotifyModified();

                    if (ImGui.Checkbox("GPU JFA ESDF continuous wall repulsion", ref EnableEsdfWallRepulsion)) NotifyModified();
                    using (ImRaii.Disabled(!EnableEsdfWallRepulsion))
                    {
                        ImGui.SetNextItemWidth(200);
                        if (ImGui.SliderFloat("ESDF ground repulsion radius (yalms)", ref EsdfGroundRepulsionRadius, 1.0f, 8.0f, "%.1f")) NotifyModified();
                        ImGui.SetNextItemWidth(200);
                        if (ImGui.SliderFloat("ESDF ground repulsion weight", ref EsdfGroundRepulsionWeight, 0f, 5.0f, "%.2f")) NotifyModified();
                        ImGui.SetNextItemWidth(200);
                        if (ImGui.SliderFloat("ESDF flight repulsion radius (yalms)", ref EsdfFlightRepulsionRadius, 2.0f, 16.0f, "%.1f")) NotifyModified();
                        ImGui.SetNextItemWidth(200);
                        if (ImGui.SliderFloat("ESDF flight repulsion weight", ref EsdfFlightRepulsionWeight, 0f, 6.0f, "%.2f")) NotifyModified();
                    }

                    using (ImRaii.Disabled(!EnableDynamicEntityAvoidance))
                    {
                        ImGui.SetNextItemWidth(200);
                        if (ImGui.SliderFloat("Personal space padding (yalms)", ref DynamicEntityPersonalSpace, 0.2f, 2.5f, "%.2f")) NotifyModified();
                        ImGui.SetNextItemWidth(200);
                        if (ImGui.SliderFloat("Crowd avoidance weight", ref DynamicEntityAvoidanceWeight, 0f, 4.0f, "%.2f")) NotifyModified();
                        ImGui.SetNextItemWidth(200);
                        if (ImGui.SliderFloat("Max lateral deflection (yalms)", ref DynamicEntityMaxDeflection, 0.5f, 5.0f, "%.2f")) NotifyModified();
                    }

                    ImGui.TreePop();
                }
            }
        }

        if (ImGui.CollapsingHeader("Telemetry & Diagnostics"))
        {
            if (ImGui.Checkbox("Auto-dump telemetry on stuck / landing timeout", ref AutoDumpTelemetryOnAnomaly))
                NotifyModified();

            using (ImRaii.Disabled(ActiveManager == null || ActiveFollowPath == null))
            {
                if (ImGui.Button("Dump Telemetry Snapshot") && ActiveManager != null && ActiveFollowPath != null)
                {
                    var dumpPath = Service.Telemetry.SaveDump(ActiveManager, ActiveFollowPath, "ui", "manual");
                    if (dumpPath != null)
                        Service.ChatGui.Print($"[{Service.PluginInterface.Manifest.Name}] Saved telemetry dump: {dumpPath}");
                }
            }

            ImGui.SameLine();
            if (ImGui.Button("Open Dumps Folder"))
            {
                try
                {
                    var dir = Service.Telemetry.DumpDirectory;
                    if (!string.IsNullOrWhiteSpace(dir))
                    {
                        Directory.CreateDirectory(dir);
                        Process.Start(new ProcessStartInfo { FileName = dir, UseShellExecute = true });
                    }
                }
                catch (Exception ex)
                {
                    Service.Log.Error(ex, "[Telemetry] Failed to open dumps folder");
                }
            }

            var lastDump = Service.Telemetry.LastDumpPath;
            ImGui.TextUnformatted(string.IsNullOrEmpty(lastDump) ? "Last dump: None yet" : $"Last dump: {Path.GetFileName(lastDump)}");
        }
    }

    public void Save(FileInfo file)
    {
        try
        {
            JObject jContents = new()
            {
                { "Version", _version },
                { "Payload", JObject.FromObject(this) }
            };
            File.WriteAllText(file.FullName, jContents.ToString());
        }
        catch (Exception e)
        {
            Service.Log.Error($"Failed to save config to {file.FullName}: {e}");
        }
    }

    public void Load(FileInfo file)
    {
        try
        {
            var contents = File.ReadAllText(file.FullName);
            var json = JObject.Parse(contents);
            var version = (int?)json["Version"] ?? 0;
            if (json["Payload"] is JObject payload)
            {
                payload = ConvertConfig(payload, version);
                var thisType = GetType();
                foreach (var (f, data) in payload)
                {
                    var thisField = thisType.GetField(f);
                    if (thisField != null)
                    {
                        var value = data?.ToObject(thisField.FieldType);
                        if (value != null)
                        {
                            thisField.SetValue(this, value);
                        }
                    }
                }
                if (version < _version)
                    Save(file);
            }
        }
        catch (Exception e)
        {
            Service.Log.Error($"Failed to load config from {file.FullName}: {e}");
        }
    }

    private static JObject ConvertConfig(JObject payload, int version)
    {
        if (version < 2)
        {
            if ((float?)payload["GpuCellSize"] is float cs && MathF.Abs(cs - 0.10f) < 1e-3f)
                payload["GpuCellSize"] = 0.25f;
            if ((float?)payload["GpuCellHeight"] is float ch && MathF.Abs(ch - 0.10f) < 1e-3f)
                payload["GpuCellHeight"] = 0.125f;
        }
        if (version < 3)
        {
            if ((int?)payload["BuildMaxCores"] is int cores && cores == 1)
                payload["BuildMaxCores"] = 0;
        }
        if (version < 4)
        {
            if ((int?)payload["BuildMaxCores"] is int cores && cores == 0)
                payload["BuildMaxCores"] = 1;
        }
        if (version < 5)
        {
            if ((bool?)payload["EnableAnticipatoryCurbJump"] == true)
                payload["EnableAnticipatoryCurbJump"] = false;
        }
        return payload;
    }
}
