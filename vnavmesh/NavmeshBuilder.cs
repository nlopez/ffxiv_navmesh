using DotRecast.Core;
using DotRecast.Core.Numerics;
using DotRecast.Detour;
using DotRecast.Detour.Extras.Jumplink;
using DotRecast.Recast;
using Navmesh.NavVolume;
using System;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;

namespace Navmesh;

// utility for building a navmesh from scene data
// individual tiles can be built concurrently
public class NavmeshBuilder : IDisposable
{
    public record struct Intermediates(RcHeightfield SolidHeightfield, RcCompactHeightfield CompactHeightfield, RcContourSet ContourSet, RcPolyMesh PolyMesh, RcPolyMeshDetail? DetailMesh);

    private struct TileBuildOutput
    {
        public DtMeshData? MeshData;
        public Voxelizer? RawVolume;
        public bool PooledVoxelWords;
        public VoxelMap? BuiltVolume;
        public RcBuilderResult? RcResult;
        public Gpu.TileEsdf2D? Esdf2D;
        public Gpu.TileEsdf3D? Esdf3D;
    }

    public RcContext Telemetry = new();
    public NavmeshSettings Settings;
    public SceneExtractor Scene;
    public Vector3 BoundsMin;
    public Vector3 BoundsMax;
    public int NumTilesX;
    public int NumTilesZ;
    public Navmesh Navmesh; // should not be accessed while building tiles

    private NavmeshCustomization customization;
    private Gpu.GpuComputeDevice? _gpu;
    private Gpu.GpuVoxelizer? _gpuVoxelizer;
    private Gpu.GpuJumpFlood? _gpuJumpFlood;

    private float _cellSize;
    private float _cellHeight;
    private int _walkableClimbVoxels;
    private int _walkableHeightVoxels;
    private int _walkableRadiusVoxels;
    private float _walkableNormalThreshold;
    private int _borderSizeVoxels;
    private float _borderSizeWorld;
    private int _tileSizeXVoxels;
    private int _tileSizeZVoxels;
    private int _voxelizerNumX = 1;
    private int _voxelizerNumY = 1;
    private int _voxelizerNumZ = 1;
    private int[] _tileWeights = [];

    public NavmeshBuilder(SceneDefinition scene, NavmeshCustomization customization)
        : this(CreateScene(scene, customization), customization, customization.IsFlyingSupported(scene))
    {
    }

    internal NavmeshBuilder(SceneExtractor prebuiltScene, NavmeshCustomization customization, bool flyable)
    {
        Settings = customization.Settings;
        this.customization = customization;
        Scene = prebuiltScene;

        BoundsMin = new(-1024);
        BoundsMax = new(1024);
        NumTilesX = NumTilesZ = Settings.NumTiles[0];
        Service.Log?.Debug($"starting building {NumTilesX}x{NumTilesZ} navmesh, customization = {customization.GetType()} v{customization.Version}");

        // create empty navmesh
        var navmeshParams = new DtNavMeshParams();
        navmeshParams.orig = BoundsMin.SystemToRecast();
        navmeshParams.tileWidth = (BoundsMax.X - BoundsMin.X) / NumTilesX;
        navmeshParams.tileHeight = (BoundsMax.Z - BoundsMin.Z) / NumTilesZ;
        navmeshParams.maxTiles = NumTilesX * NumTilesZ;
        navmeshParams.maxPolys = 1 << DtNavMesh.DT_POLY_BITS;

        var navmesh = new DtNavMesh(navmeshParams, Settings.PolyMaxVerts);
        var volume = flyable ? new VoxelMap(BoundsMin, BoundsMax, Settings.NumTiles) : null;
        var esdf = Service.Config.EnableEsdfWallRepulsion ? new Gpu.EsdfField(BoundsMin, BoundsMax, NumTilesX, NumTilesZ, flyable) : null;
        Navmesh = new(
            customization.Version,
            navmesh,
            volume,
            esdf,
            flyable && prebuiltScene.VolumePortals.Count > 0 ? [.. prebuiltScene.VolumePortals] : null,
            flyable ? prebuiltScene.DiveCeilingY : float.NaN);

        bool useGpuVoxel = Service.Config.EnableGpuVoxelization;
        _cellSize = useGpuVoxel && MathF.Abs(Settings.CellSize - 0.25f) < 1e-4f
            ? Math.Clamp(Service.Config.GpuCellSize, 0.08f, 0.25f)
            : Settings.CellSize;
        _cellHeight = useGpuVoxel && MathF.Abs(Settings.CellHeight - 0.25f) < 1e-4f
            ? Math.Clamp(Service.Config.GpuCellHeight, 0.05f, 0.25f)
            : Settings.CellHeight;

        // calculate derived parameters
        _walkableClimbVoxels = (int)MathF.Floor(Settings.AgentMaxClimb / _cellHeight);
        _walkableHeightVoxels = (int)MathF.Ceiling(Settings.AgentHeight / _cellHeight);
        _walkableRadiusVoxels = (int)MathF.Ceiling(Settings.AgentRadius / _cellSize);
        _walkableNormalThreshold = Settings.AgentMaxSlopeDeg.Degrees().Cos();
        _borderSizeVoxels = 3 + _walkableRadiusVoxels;
        _borderSizeWorld = _borderSizeVoxels * _cellSize;
        _tileSizeXVoxels = (int)MathF.Ceiling(navmeshParams.tileWidth / _cellSize) + 2 * _borderSizeVoxels;
        _tileSizeZVoxels = (int)MathF.Ceiling(navmeshParams.tileHeight / _cellSize) + 2 * _borderSizeVoxels;
        if (volume != null)
        {
            _voxelizerNumY = Settings.NumTiles[0];
            for (int i = 1; i < Settings.NumTiles.Length; ++i)
            {
                var n = Settings.NumTiles[i];
                _voxelizerNumX *= n;
                _voxelizerNumY *= n;
                _voxelizerNumZ *= n;
            }
        }

        _tileWeights = ComputeTileWeights(navmeshParams.tileWidth, navmeshParams.tileHeight);

        if (useGpuVoxel || Service.Config.EnableEsdfWallRepulsion)
            _gpu = Gpu.GpuComputeDevice.GetOrCreateShared();
        if (_gpu != null && useGpuVoxel)
            _gpuVoxelizer = new Gpu.GpuVoxelizer(
                _gpu, Scene, _tileSizeXVoxels, _tileSizeZVoxels, _voxelizerNumX, _voxelizerNumY, _voxelizerNumZ,
                volume != null, BoundsMin, navmeshParams.tileWidth, navmeshParams.tileHeight, NumTilesX, NumTilesZ, _borderSizeWorld);
        if (Service.Config.EnableEsdfWallRepulsion)
            _gpuJumpFlood = new Gpu.GpuJumpFlood(_gpu);
    }

    private static SceneExtractor CreateScene(SceneDefinition scene, NavmeshCustomization customization)
    {
        var extracted = new SceneExtractor(scene);
        customization.CustomizeScene(extracted);
        return extracted;
    }

    private int[] ComputeTileWeights(float tileWidth, float tileHeight)
    {
        var weights = new int[NumTilesX * NumTilesZ];
        foreach (var mesh in Scene.Meshes.Values)
        {
            if (mesh.Parts.Count == 0 || mesh.Instances.Count == 0)
                continue;

            int triCount = 0;
            foreach (var part in mesh.Parts)
                triCount += part.Primitives.Count;
            if (triCount == 0)
                continue;

            foreach (var inst in mesh.Instances)
            {
                var wbMin = inst.WorldBounds.Min;
                var wbMax = inst.WorldBounds.Max;
                int tx0 = Math.Max(0, (int)MathF.Floor((wbMin.X - _borderSizeWorld - BoundsMin.X) / tileWidth));
                int tx1 = Math.Min(NumTilesX - 1, (int)MathF.Floor((wbMax.X + _borderSizeWorld - BoundsMin.X) / tileWidth));
                int tz0 = Math.Max(0, (int)MathF.Floor((wbMin.Z - _borderSizeWorld - BoundsMin.Z) / tileHeight));
                int tz1 = Math.Min(NumTilesZ - 1, (int)MathF.Floor((wbMax.Z + _borderSizeWorld - BoundsMin.Z) / tileHeight));

                for (int tz = tz0; tz <= tz1; ++tz)
                {
                    float tMinZ = BoundsMin.Z + tz * tileHeight - _borderSizeWorld;
                    float tMaxZ = tMinZ + tileHeight + 2f * _borderSizeWorld;
                    if (wbMax.Z <= tMinZ || wbMin.Z >= tMaxZ)
                        continue;

                    for (int tx = tx0; tx <= tx1; ++tx)
                    {
                        float tMinX = BoundsMin.X + tx * tileWidth - _borderSizeWorld;
                        float tMaxX = tMinX + tileWidth + 2f * _borderSizeWorld;
                        if (wbMax.X <= tMinX || wbMin.X >= tMaxX)
                            continue;

                        weights[tz * NumTilesX + tx] += triCount;
                    }
                }
            }
        }
        return weights;
    }

    public void Dispose()
    {
        _gpuJumpFlood?.Dispose();
        _gpuJumpFlood = null;
        _gpuVoxelizer?.Dispose();
        _gpuVoxelizer = null;
        // _gpu is persistent and shared across builds; disposed on Plugin.Dispose()
        _gpu = null;
    }

    public List<RcBuilderResult> BuildTiles(Action? onTileFinished = null, CancellationToken cancel = default, bool keepIntermediates = false)
    {
        int maxThreads = Environment.ProcessorCount;
        int wantedThreads = Service.Config.BuildMaxCores;
        int threadCount = wantedThreads <= 0 ? maxThreads + wantedThreads : wantedThreads;
        threadCount = Math.Clamp(threadCount, 1, maxThreads);

        int totalTiles = NumTilesX * NumTilesZ;
        var activeTiles = new List<(int X, int Z, int Weight)>(totalTiles);

        for (int z = 0; z < NumTilesZ; z++)
        {
            for (int x = 0; x < NumTilesX; x++)
            {
                cancel.ThrowIfCancellationRequested();
                int weight = _tileWeights[z * NumTilesX + x];
                if (!keepIntermediates && weight == 0)
                {
                    onTileFinished?.Invoke();
                    continue;
                }
                activeTiles.Add((x, z, weight));
            }
        }

        // Schedule heaviest tiles first to eliminate parallel tail latency
        activeTiles.Sort(static (a, b) => b.Weight.CompareTo(a.Weight));

        using var _ = BuildArrayPools.BeginScope(threadCount);

        var results = new List<RcBuilderResult>(keepIntermediates ? totalTiles : 0);

        if (threadCount == 1 && !keepIntermediates && _gpuVoxelizer != null && activeTiles.Count > 1)
        {
            float widthWorld = Navmesh.Mesh.GetParams().tileWidth;
            float heightWorld = Navmesh.Mesh.GetParams().tileHeight;
            bool hasVolume = Navmesh.Volume != null;
            float voxelSize3D = hasVolume && _voxelizerNumX > 0 ? (BoundsMax.X - BoundsMin.X) / (NumTilesX * _voxelizerNumX) : 0f;

            Task<(bool Ok, Gpu.GpuTileData? Data)>? pendingGpu = StartPrefetchGpu(activeTiles[0].X, activeTiles[0].Z, widthWorld, heightWorld, hasVolume, voxelSize3D);
            try
            {
                for (int idx = 0; idx < activeTiles.Count; ++idx)
                {
                    cancel.ThrowIfCancellationRequested();
                    var tileCoord = activeTiles[idx];

                    var (gpuOk, gpuData) = pendingGpu!.GetAwaiter().GetResult();
                    pendingGpu = null;

                    if (idx + 1 < activeTiles.Count && !cancel.IsCancellationRequested)
                    {
                        var nextCoord = activeTiles[idx + 1];
                        pendingGpu = StartPrefetchGpu(nextCoord.X, nextCoord.Z, widthWorld, heightWorld, hasVolume, voxelSize3D);
                    }

                    BuildTileFromGpuData(tileCoord.X, tileCoord.Z, keepIntermediates, poolVoxelWords: true, gpuOk, gpuData, out var output);
                    BuildVolumeForOutput(tileCoord.X, tileCoord.Z, cancel, ref output);
                    MergeTileOutput(tileCoord.X, tileCoord.Z, in output, results);
                    onTileFinished?.Invoke();
                }
            }
            finally
            {
                if (pendingGpu != null)
                {
                    try
                    {
                        var leftover = pendingGpu.GetAwaiter().GetResult();
                        leftover.Data?.Dispose();
                    }
                    catch
                    {
                    }
                }
            }
        }
        else
        {
            var mergeLock = new object();
            var options = new ParallelOptions
            {
                MaxDegreeOfParallelism = threadCount,
                CancellationToken = cancel,
            };

            Parallel.ForEach(activeTiles, options, tileCoord =>
            {
                cancel.ThrowIfCancellationRequested();
                BuildTileInternal(tileCoord.X, tileCoord.Z, keepIntermediates, poolVoxelWords: true, out var output);
                BuildVolumeForOutput(tileCoord.X, tileCoord.Z, cancel, ref output);

                lock (mergeLock)
                    MergeTileOutput(tileCoord.X, tileCoord.Z, in output, results);

                onTileFinished?.Invoke();
            });
        }

        Navmesh.Esdf?.StitchTileSeams();
        return results;
    }

    private Task<(bool Ok, Gpu.GpuTileData? Data)> StartPrefetchGpu(
        int x, int z, float widthWorld, float heightWorld, bool hasVolume, float voxelSize3D)
    {
        return Task.Run(() =>
        {
            ComputeTileBounds(x, z, widthWorld, heightWorld, out var bmin, out var bmax);
            bool ok = _gpuVoxelizer!.RasterizeTileRaw(
                x, z, bmin, bmax, _cellSize, _cellHeight, _borderSizeVoxels,
                _walkableNormalThreshold, _walkableClimbVoxels, _walkableHeightVoxels,
                Settings.Filtering, hasVolume, out var data, poolVoxelWords: true,
                buildGpuCompact: true,
                erosionRadius: _walkableRadiusVoxels,
                buildEsdf2D: Navmesh.Esdf != null,
                buildEsdf3D: Navmesh.Esdf != null && hasVolume,
                tileWidthWorld: widthWorld,
                voxelSize3D: voxelSize3D) && data != null;
            return (ok, data);
        });
    }

    private void ComputeTileBounds(int x, int z, float widthWorld, float heightWorld, out Vector3 tileBoundsMin, out Vector3 tileBoundsMax)
    {
        tileBoundsMin = new Vector3(BoundsMin.X + x * widthWorld, BoundsMin.Y, BoundsMin.Z + z * heightWorld);
        tileBoundsMax = new Vector3(tileBoundsMin.X + widthWorld, BoundsMax.Y, tileBoundsMin.Z + heightWorld);
        tileBoundsMin.X -= _borderSizeWorld;
        tileBoundsMin.Z -= _borderSizeWorld;
        tileBoundsMax.X += _borderSizeWorld;
        tileBoundsMax.Z += _borderSizeWorld;
    }

    private void BuildVolumeForOutput(int tileX, int tileZ, CancellationToken cancel, ref TileBuildOutput output)
    {
        if (output.RawVolume == null)
            return;
        try
        {
            if (!cancel.IsCancellationRequested)
            {
                var thisVolume = new VoxelMap(BoundsMin, BoundsMax, Settings.NumTiles);
                thisVolume.Build(output.RawVolume, tileX, tileZ);
                output.BuiltVolume = thisVolume;
            }
        }
        finally
        {
            if (output.PooledVoxelWords)
                BuildArrayPools.Get<uint>().Return(output.RawVolume.Words);
            output.RawVolume = null;
        }
    }

    private void MergeTileOutput(int tileX, int tileZ, in TileBuildOutput output, List<RcBuilderResult> results)
    {
        if (output.MeshData != null)
            Navmesh.Mesh.AddTile(output.MeshData, 0, 0);
        if (Navmesh.Volume != null && output.BuiltVolume != null)
            MergeTile(Navmesh.Volume, tileX, tileZ, output.BuiltVolume);
        if (Navmesh.Esdf != null)
        {
            if (output.Esdf2D != null)
                Navmesh.Esdf.SetTile2D(tileX, tileZ, output.Esdf2D);
            if (output.Esdf3D != null)
                Navmesh.Esdf.SetTile3D(tileX, tileZ, output.Esdf3D);
        }
        if (output.RcResult != null)
            results.Add(output.RcResult);
    }

    private static void MergeTile(VoxelMap parent, int x, int z, VoxelMap child)
    {
        var shift = parent.RootTile.Subdivision.Count;
        int ny = parent.Levels[0].NumCellsY;
        ushort idx = parent.Levels[0].VoxelToIndex(x, 0, z);
        var srcContents = child.RootTile.Contents;
        var dstContents = parent.RootTile.Contents;

        for (int ty = 0; ty < ny; ++ty, ++idx)
        {
            var contents = srcContents[idx];
            if ((contents & VoxelMap.VoxelOccupiedBit) == 0)
                continue; // empty

            if ((contents & VoxelMap.VoxelIdMask) != VoxelMap.VoxelIdMask)
                contents += (ushort)shift;

            dstContents[idx] = contents;
        }
        parent.RootTile.Subdivision.AddRange(child.RootTile.Subdivision);
    }

    // this can be called concurrently; returns intermediate data that can be discarded if not used
    public (DtMeshData?, Voxelizer?, RcBuilderResult?) BuildTile(int x, int z, bool keepIntermediates = true)
    {
        BuildTileInternal(x, z, keepIntermediates, poolVoxelWords: false, out var output);
        if (Navmesh.Esdf != null)
        {
            if (output.Esdf2D != null)
                Navmesh.Esdf.SetTile2D(x, z, output.Esdf2D);
            if (output.Esdf3D != null)
                Navmesh.Esdf.SetTile3D(x, z, output.Esdf3D);
        }
        return (output.MeshData, output.RawVolume, output.RcResult);
    }

    private void BuildTileInternal(int x, int z, bool keepIntermediates, bool poolVoxelWords, out TileBuildOutput output)
    {
        output = default;
        float widthWorld = Navmesh.Mesh.GetParams().tileWidth;
        float heightWorld = Navmesh.Mesh.GetParams().tileHeight;
        ComputeTileBounds(x, z, widthWorld, heightWorld, out var tileBoundsMin, out var tileBoundsMax);

        if (_tileWeights[z * NumTilesX + x] == 0)
        {
            if (!keepIntermediates)
                return;
            var emptyShf = new RcHeightfield(_tileSizeXVoxels, _tileSizeZVoxels, tileBoundsMin.SystemToRecast(), tileBoundsMax.SystemToRecast(), _cellSize, _cellHeight, _borderSizeVoxels);
            var emptyChf = FastRecast.BuildCompactHeightfieldFromHeightfield(Telemetry, _walkableHeightVoxels, _walkableClimbVoxels, emptyShf);
            var emptyCset = FastRecast.BuildContours(Telemetry, emptyChf, Settings.PolyMaxSimplificationError, (int)(Settings.PolyMaxEdgeLen / _cellSize), RcBuildContoursFlags.RC_CONTOUR_TESS_WALL_EDGES);
            var emptyPmesh = FastRecast.BuildPolyMesh(Telemetry, emptyCset, Settings.PolyMaxVerts);
            output.RcResult = new RcBuilderResult(x, z, emptyShf, emptyChf, emptyCset, emptyPmesh, null, Telemetry);
            return;
        }

        bool hasVolume = Navmesh.Volume != null;
        float voxelSize3D = hasVolume && _voxelizerNumX > 0 ? (BoundsMax.X - BoundsMin.X) / (NumTilesX * _voxelizerNumX) : 0f;
        bool buildGpuCompact = !keepIntermediates;
        Gpu.GpuTileData? gpuData = null;
        bool gpuOk = _gpuVoxelizer != null && _gpuVoxelizer.RasterizeTileRaw(
            x, z, tileBoundsMin, tileBoundsMax, _cellSize, _cellHeight, _borderSizeVoxels,
            _walkableNormalThreshold, _walkableClimbVoxels, _walkableHeightVoxels,
            Settings.Filtering, hasVolume, out gpuData, poolVoxelWords,
            buildGpuCompact: buildGpuCompact,
            erosionRadius: _walkableRadiusVoxels,
            buildEsdf2D: Navmesh.Esdf != null,
            buildEsdf3D: Navmesh.Esdf != null && hasVolume,
            tileWidthWorld: widthWorld,
            voxelSize3D: voxelSize3D) && gpuData != null;

        BuildTileFromGpuData(x, z, keepIntermediates, poolVoxelWords, gpuOk, gpuData, out output);
    }

    private void BuildTileFromGpuData(
        int x,
        int z,
        bool keepIntermediates,
        bool poolVoxelWords,
        bool gpuOk,
        Gpu.GpuTileData? gpuData,
        out TileBuildOutput output)
    {
        output = default;
        var timer = Timer.Create();
        float widthWorld = Navmesh.Mesh.GetParams().tileWidth;
        float heightWorld = Navmesh.Mesh.GetParams().tileHeight;
        ComputeTileBounds(x, z, widthWorld, heightWorld, out var tileBoundsMin, out var tileBoundsMax);
        bool hasVolume = Navmesh.Volume != null;
        float voxelSize3D = hasVolume && _voxelizerNumX > 0 ? (BoundsMax.X - BoundsMin.X) / (NumTilesX * _voxelizerNumX) : 0f;

        RcHeightfield? shf = null;
        Voxelizer? vox = null;
        RcCompactCell[]? pooledChfCells = null;
        RcCompactHeightfield chf;

        try
        {
            if (gpuOk)
            {
                if (gpuData!.VoxelWords != null)
                {
                    vox = new Voxelizer(_voxelizerNumX, _voxelizerNumY, _voxelizerNumZ, gpuData.VoxelWords);
                    output.PooledVoxelWords = poolVoxelWords;
                }

                if (keepIntermediates)
                {
                    shf = new RcHeightfield(_tileSizeXVoxels, _tileSizeZVoxels, tileBoundsMin.SystemToRecast(), tileBoundsMax.SystemToRecast(), _cellSize, _cellHeight, _borderSizeVoxels);
                    Gpu.GpuVoxelizer.PopulateHeightfield(shf, gpuData);
                    if (!gpuData.FiltersApplied)
                        ApplyHeightfieldFilters(shf);
                    chf = FastRecast.BuildCompactHeightfieldFromHeightfield(Telemetry, _walkableHeightVoxels, _walkableClimbVoxels, shf);
                }
                else
                {
                    chf = FastRecast.BuildCompactHeightfieldFromGpuPooled(gpuData!, _walkableHeightVoxels, _walkableClimbVoxels, out pooledChfCells);
                }
            }
            else
            {
                gpuData?.Dispose();
                gpuData = null;

                shf = new RcHeightfield(_tileSizeXVoxels, _tileSizeZVoxels, tileBoundsMin.SystemToRecast(), tileBoundsMax.SystemToRecast(), _cellSize, _cellHeight, _borderSizeVoxels);
                vox = hasVolume ? new Voxelizer(_voxelizerNumX, _voxelizerNumY, _voxelizerNumZ) : null;
                var rasterizer = new NavmeshRasterizer(shf, _walkableNormalThreshold, _walkableClimbVoxels, _walkableHeightVoxels, Settings.Filtering.HasFlag(NavmeshSettings.Filter.Interiors), vox, Telemetry);
                rasterizer.Rasterize(Scene, SceneExtractor.MeshType.FileMesh | SceneExtractor.MeshType.CylinderMesh | SceneExtractor.MeshType.AnalyticShape, true, true);
                rasterizer.Rasterize(Scene, SceneExtractor.MeshType.Terrain | SceneExtractor.MeshType.AnalyticPlane, false, true);
                ApplyHeightfieldFilters(shf);
                chf = FastRecast.BuildCompactHeightfieldFromHeightfield(Telemetry, _walkableHeightVoxels, _walkableClimbVoxels, shf);
            }

            // 4. Erode walkable area by agent radius (skipped when already eroded on GPU)
            if (gpuData?.ErosionApplied != true)
                FastRecast.ErodeWalkableArea(Telemetry, _walkableRadiusVoxels, chf);

            if (Navmesh.Esdf != null)
            {
                output.Esdf2D = gpuData?.Esdf2D ?? _gpuJumpFlood?.ComputeTile2D(chf, widthWorld);
                if (vox != null)
                    output.Esdf3D = gpuData?.Esdf3D ?? _gpuJumpFlood?.ComputeTile3D(vox, voxelSize3D);
            }

            // 5. Build connected regions
            var resScale = _cellSize < 0.25f ? (0.25f / _cellSize) : 1.0f;
            var regionMinArea = (int)(Settings.RegionMinSize * Settings.RegionMinSize * resScale * resScale);
            var regionMergeArea = (int)(Settings.RegionMergeSize * Settings.RegionMergeSize * resScale * resScale);
            if (Settings.Partitioning == RcPartition.WATERSHED)
            {
                FastRecast.BuildDistanceField(Telemetry, chf);
                FastRecast.BuildRegions(Telemetry, chf, regionMinArea, regionMergeArea);
            }
            else if (Settings.Partitioning == RcPartition.MONOTONE)
            {
                FastRecast.BuildRegionsMonotone(Telemetry, chf, regionMinArea, regionMergeArea);
            }
            else
            {
                FastRecast.BuildLayerRegions(Telemetry, chf, regionMinArea);
            }

            if (chf.dist == null && output.Esdf2D == null)
                FastRecast.BuildDistanceField(Telemetry, chf);

            // 6. Build contours
            var polyMaxEdgeLenVoxels = (int)(Settings.PolyMaxEdgeLen / _cellSize);
            var cset = FastRecast.BuildContours(Telemetry, chf, Settings.PolyMaxSimplificationError, polyMaxEdgeLenVoxels, RcBuildContoursFlags.RC_CONTOUR_TESS_WALL_EDGES);

            // 7. Build polygon mesh + bake terrain metrics
            var pmesh = FastRecast.BuildPolyMesh(Telemetry, cset, Settings.PolyMaxVerts);
            Organic.TerrainMetricsBaker.BakePolygonFlags(chf, pmesh, gpuData, output.Esdf2D);

            // 8. Build detail mesh
            var detailSampleDist = Settings.DetailSampleDist < 0.9f ? 0 : MathF.Max(_cellSize < 0.25f ? 1.5f : 0f, _cellSize * Settings.DetailSampleDist);
            var detailSampleMaxError = _cellHeight * Settings.DetailMaxSampleError;
            RcPolyMeshDetail? dmesh = FastRecast.BuildPolyMeshDetail(Telemetry, pmesh, chf, detailSampleDist, detailSampleMaxError);

            // 9. Create Detour navmesh data
            var navmeshConfig = new DtNavMeshCreateParams()
            {
                verts = pmesh.verts,
                vertCount = pmesh.nverts,
                polys = pmesh.polys,
                polyFlags = pmesh.flags,
                polyAreas = pmesh.areas,
                polyCount = pmesh.npolys,
                nvp = pmesh.nvp,

                detailMeshes = dmesh?.meshes,
                detailVerts = dmesh?.verts,
                detailVertsCount = dmesh?.nverts ?? 0,
                detailTris = dmesh?.tris,
                detailTriCount = dmesh?.ntris ?? 0,

                tileX = x,
                tileZ = z,
                tileLayer = 0,
                bmin = pmesh.bmin,
                bmax = pmesh.bmax,

                walkableHeight = Settings.AgentHeight,
                walkableRadius = Settings.AgentRadius,
                walkableClimb = Settings.AgentMaxClimb,
                cs = _cellSize,
                ch = _cellHeight,

                buildBvTree = true,
            };
            customization.CustomizeSettings(navmeshConfig);

            bool generateLedgeDrops = Settings.GenerateEdgeClimbLinks
                || (Service.Config.EnableOrganicMovement && Service.Config.EnableLedgeDropLinks);
            var builderResult = keepIntermediates
                ? new RcBuilderResult(x, z, shf, chf, cset, pmesh, dmesh, Telemetry)
                : null;

            if (generateLedgeDrops || Settings.GenerateEdgeJumpLinks)
            {
                using var bl = gpuData != null
                    ? new FastJumpLinkBuilder(gpuData, pmesh, dmesh, chf)
                    : new FastJumpLinkBuilder(shf!, pmesh, dmesh, chf);
                var offMeshConns = new List<(Vector3 A, Vector3 B, float Radius, bool Bidir, int UserId)>(32);

                float climbDist = Settings.GenerateEdgeClimbLinks ? Settings.ClimbDownDistance : MathF.Max(Settings.ClimbDownDistance, 0.55f);
                float minDrop = Settings.GenerateEdgeClimbLinks && Settings.ClimbDownMinHeight > 0f
                    ? Settings.ClimbDownMinHeight
                    : MathF.Max(0.80f, Settings.AgentMaxClimb + 0.25f);
                float maxDrop = Settings.GenerateEdgeClimbLinks && Settings.ClimbDownMaxHeight > minDrop
                    ? Settings.ClimbDownMaxHeight
                    : 4.50f;

                if (generateLedgeDrops)
                {
                    var cfg = new JumpLinkBuilderConfig(
                        _cellSize,
                        _cellHeight,
                        Settings.AgentRadius,
                        Settings.AgentHeight,
                        Settings.AgentMaxClimb,
                        Settings.GroundTolerance,
                        -Settings.AgentRadius * 0.2f,
                        _cellSize + 2 * Settings.AgentRadius + climbDist,
                        -maxDrop,
                        -minDrop,
                        0
                    );
                    bl.BuildConnections(cfg, JumpLinkType.EDGE_CLIMB_DOWN, Settings.AgentRadius, offMeshConns);
                }

                if (Settings.GenerateEdgeJumpLinks)
                {
                    var cfg = new JumpLinkBuilderConfig(
                        _cellSize,
                        _cellHeight,
                        Settings.AgentRadius,
                        Settings.AgentHeight,
                        Settings.AgentMaxClimb,
                        Settings.GroundTolerance,
                        -Settings.AgentRadius * 0.2f,
                        Settings.EdgeJumpEndDistance,
                        -Settings.EdgeJumpMaxDrop,
                        -Settings.EdgeJumpMinDrop,
                        Settings.EdgeJumpHeight
                    );
                    bl.BuildConnections(cfg, JumpLinkType.EDGE_JUMP, Settings.AgentRadius, offMeshConns);
                }

                for (int i = offMeshConns.Count - 1; i >= 0; --i)
                {
                    var (a, b, _, _, _) = offMeshConns[i];
                    if (!InsideTileBounds(navmeshConfig, a) || !InsideTileBounds(navmeshConfig, b))
                        offMeshConns.RemoveAt(i);
                }

                if (offMeshConns.Count > 0)
                    navmeshConfig.AddOffMeshConnections(CollectionsMarshal.AsSpan(offMeshConns));
            }

            output.MeshData = DtNavMeshBuilder.CreateNavMeshData(navmeshConfig);
            output.RawVolume = vox;
            output.RcResult = builderResult;
            Service.Log?.Debug($"built navmesh tile {x}x{z} in {timer.Value().TotalMilliseconds}ms");
        }
        finally
        {
            if (pooledChfCells != null)
                BuildArrayPools.Get<RcCompactCell>().Return(pooledChfCells);
            gpuData?.Dispose();
        }
    }

    private static bool InsideTileBounds(DtNavMeshCreateParams config, Vector3 p)
        => p.X >= config.bmin.X && p.Y >= config.bmin.Y && p.Z >= config.bmin.Z
        && p.X <= config.bmax.X && p.Y <= config.bmax.Y && p.Z <= config.bmax.Z;

    private void ApplyHeightfieldFilters(RcHeightfield shf)
    {
        if (Settings.Filtering.HasFlag(NavmeshSettings.Filter.LowHangingObstacles))
            RcFilters.FilterLowHangingWalkableObstacles(Telemetry, _walkableClimbVoxels, shf);
        if (Settings.Filtering.HasFlag(NavmeshSettings.Filter.LedgeSpans))
            RcFilters.FilterLedgeSpans(Telemetry, _walkableHeightVoxels, _walkableClimbVoxels, shf);
        if (Settings.Filtering.HasFlag(NavmeshSettings.Filter.WalkableLowHeightSpans))
            RcFilters.FilterWalkableLowHeightSpans(Telemetry, _walkableHeightVoxels, shf);
    }
}
