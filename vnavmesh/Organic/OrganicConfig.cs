namespace Navmesh.Organic;

public enum OrganicPreset
{
    Subtle = 0,
    Natural = 1,
    HighVariance = 2,
    Custom = 3,
}

public enum OrganicHeatmapMode
{
    Off = 0,
    SimplexAndPheromone = 1,
    TerrainDesirePath = 2,
    Esdf2D = 3,
    CrowdAvoidance = 4,
}

public readonly record struct OrganicConfigSnapshot(
    bool EnableOrganicMovement,
    float RandomnessMultiplier,
    bool EnableSimplexPheromone,
    float SimplexAmplitude,
    float SimplexWavelength,
    float PheromoneWeight,
    float PheromoneDecaySeconds,
    bool EnableHomotopySampling,
    float HomotopyPenalty,
    float HomotopyLengthTolerance,
    float HomotopyTemperature,
    float HomotopyCameraBias,
    bool EnableElasticRelaxation,
    float PortalMargin,
    float ElasticCurvatureWeight,
    float ElasticDriftWeight,
    float ElasticDriftSigma,
    bool EnableRawPathRelaxation,
    bool EnableTerrainDesirePath,
    float TerrainClearanceWeight,
    float TerrainRoughnessWeight,
    bool EnableLedgeDropLinks,
    bool EnableOrganicSteering,
    float SaccadicCameraLeadMs,
    float ChordDeadbandDeg,
    bool EnableArrivalDispersion,
    float ExactTargetJitter,
    bool EnableAnisotropicFlight,
    float FlightCruiseClearance,
    float FlightGroundPenaltyWeight,
    float FlightCeilingPenaltyWeight,
    bool EnableFlightSmoothing,
    bool EnableGpuVoxelization,
    float GpuCellSize,
    float GpuCellHeight,
    bool EnableAnticipatoryCurbJump,
    bool EnableEsdfWallRepulsion,
    float EsdfGroundRepulsionRadius,
    float EsdfGroundRepulsionWeight,
    float EsdfFlightRepulsionRadius,
    float EsdfFlightRepulsionWeight,
    bool EnableDynamicEntityAvoidance,
    float DynamicEntityPersonalSpace,
    float DynamicEntityAvoidanceWeight,
    float DynamicEntityMaxDeflection,
    bool AvoidPlayersAtGatheringNodes = true,
    bool AvoidPlayersAtInteractables = true)
{
    public bool ShouldAvoidPlayersAt(ArrivalAnchorKind kind) => kind switch
    {
        ArrivalAnchorKind.GatheringPoint => AvoidPlayersAtGatheringNodes,
        ArrivalAnchorKind.InteractableNpc or ArrivalAnchorKind.InteractableObject or ArrivalAnchorKind.Aetheryte or ArrivalAnchorKind.DestinationSpot => AvoidPlayersAtInteractables,
        _ => false,
    };
}
