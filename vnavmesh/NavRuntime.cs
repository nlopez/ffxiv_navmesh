using System;
using System.Collections.Generic;
using System.Numerics;

namespace Navmesh;

public enum ArrivalAnchorKind : byte
{
    GatheringPoint = 0,
    InteractableNpc = 1,
    InteractableObject = 2,
    Aetheryte = 3,
    DestinationSpot = 4,
}

public readonly record struct ArrivalAnchorInfo(
    Vector3 Position,
    float HitboxRadius,
    ArrivalAnchorKind Kind);

public readonly record struct ArrivalCrowdContext(
    ArrivalAnchorInfo? Anchor,
    Vector3[] OtherPlayers);

public readonly record struct PathQueryTelemetryEvent(
    string Kind,
    Vector3 From,
    Vector3 To,
    Vector3 TargetPos,
    bool TargetDispersed,
    bool Flying,
    float Range,
    Vector3? AvoidCenter,
    float AvoidRadius,
    double ElapsedMs,
    bool ReachedGoal,
    bool UsedFallback,
    IReadOnlyList<Vector3>? RawPoints,
    IReadOnlyList<Vector3> FinalPoints);

public static class NavRuntime
{
    public static Action<string> LogDebug { get; set; } = static _ => { };
    public static Action<string> LogError { get; set; } = static _ => { };
    public static Func<Organic.OrganicConfigSnapshot> GetOrganicConfig { get; set; } = static () => DefaultOrganicConfig();
    public static Func<Vector3, Vector3, float, bool>? WorldCollisionLineOfSight { get; set; }
    public static Action<PathQueryTelemetryEvent>? OnPathQuery { get; set; }
    public static Action<string, Dictionary<string, object?>>? OnEvent { get; set; }

    public static float[] V3(Vector3 v) => [MathF.Round(v.X, 3), MathF.Round(v.Y, 3), MathF.Round(v.Z, 3)];

    private static Organic.OrganicConfigSnapshot DefaultOrganicConfig() => new(
        EnableOrganicMovement: true,
        RandomnessMultiplier: 1f,
        EnableSimplexPheromone: true,
        SimplexAmplitude: 0.28f,
        SimplexWavelength: 32f,
        PheromoneWeight: 0.65f,
        PheromoneDecaySeconds: 120f,
        EnableHomotopySampling: true,
        HomotopyPenalty: 1.6f,
        HomotopyLengthTolerance: 1.10f,
        HomotopyTemperature: 14f,
        HomotopyCameraBias: 0.6f,
        EnableElasticRelaxation: true,
        PortalMargin: 0.55f,
        ElasticCurvatureWeight: 2.5f,
        ElasticDriftWeight: 0.15f,
        ElasticDriftSigma: 0.22f,
        EnableRawPathRelaxation: true,
        EnableTerrainDesirePath: true,
        TerrainClearanceWeight: 0.45f,
        TerrainRoughnessWeight: 0.35f,
        EnableLedgeDropLinks: true,
        EnableOrganicSteering: true,
        SaccadicCameraLeadMs: 300f,
        ChordDeadbandDeg: 12f,
        EnableArrivalDispersion: true,
        ExactTargetJitter: 0.20f,
        EnableAnisotropicFlight: true,
        FlightCruiseClearance: 16f,
        FlightGroundPenaltyWeight: 1.4f,
        FlightCeilingPenaltyWeight: 0.25f,
        EnableFlightSmoothing: true,
        EnableGpuVoxelization: true,
        GpuCellSize: 0.25f,
        GpuCellHeight: 0.125f,
        EnableAnticipatoryCurbJump: false,
        EnableEsdfWallRepulsion: true,
        EsdfGroundRepulsionRadius: 3.5f,
        EsdfGroundRepulsionWeight: 1.8f,
        EsdfFlightRepulsionRadius: 8.0f,
        EsdfFlightRepulsionWeight: 2.2f,
        EnableDynamicEntityAvoidance: true,
        DynamicEntityPersonalSpace: 0.85f,
        DynamicEntityAvoidanceWeight: 1.6f,
        DynamicEntityMaxDeflection: 2.5f,
        AvoidPlayersAtGatheringNodes: true,
        AvoidPlayersAtInteractables: true);
}
