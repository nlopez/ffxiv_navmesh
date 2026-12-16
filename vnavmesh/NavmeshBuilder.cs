using DotRecast.Core;
using DotRecast.Core.Numerics;
using DotRecast.Detour;
using DotRecast.Detour.Extras.Jumplink;
using DotRecast.Recast;
using Navmesh.NavVolume;
using System;
using System.Collections.Generic;
using System.Numerics;
using System.Threading;
using System.Threading.Tasks;

namespace Navmesh;

// utility for building a navmesh from scene data
// individual tiles can be built concurrently
public class NavmeshBuilder : IDisposable
{
    public record struct Intermediates(RcHeightfield SolidHeightfield, RcCompactHeightfield CompactHeightfield, RcContourSet ContourSet, RcPolyMesh PolyMesh, RcPolyMeshDetail? DetailMesh);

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

    public NavmeshBuilder(SceneDefinition scene, NavmeshCustomization customization)
    {
        Settings = customization.Settings;
        var flyable = customization.IsFlyingSupported(scene);
        this.customization = customization;

        // load all meshes
        Scene = new(scene);
        customization.CustomizeScene(Scene);

        BoundsMin = new(-1024);
        BoundsMax = new(1024);
        NumTilesX = NumTilesZ = Settings.NumTiles[0];
        Service.Log.Debug($"starting building {NumTilesX}x{NumTilesZ} navmesh, customization = {customization.GetType()} v{customization.Version}");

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
        Navmesh = new(customization.Version, navmesh, volume, esdf);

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

        if (useGpuVoxel || Service.Config.EnableEsdfWallRepulsion)
            _gpu = Gpu.GpuComputeDevice.TryCreate();
        if (_gpu != null && useGpuVoxel)
            _gpuVoxelizer = new Gpu.GpuVoxelizer(_gpu, Scene, _tileSizeXVoxels, _tileSizeZVoxels, _voxelizerNumX, _voxelizerNumY, _voxelizerNumZ, volume != null);
        if (Service.Config.EnableEsdfWallRepulsion)
            _gpuJumpFlood = new Gpu.GpuJumpFlood(_gpu);
    }

    public void Dispose()
    {
        _gpuJumpFlood?.Dispose();
        _gpuJumpFlood = null;
        _gpuVoxelizer?.Dispose();
        _gpuVoxelizer = null;
        _gpu?.Dispose();
        _gpu = null;
    }

    // TODO this is kinda more complicated than it needs to be because we're trying to maintain tile order in the output mesh
    public List<RcBuilderResult> BuildTiles(Action? onTileFinished = null, CancellationToken cancel = default, bool keepIntermediates = false)
    {
        var tasks = new List<Task<(int tileX, int tileZ, DtMeshData? tile, VoxelMap? volume, RcBuilderResult? rc)>>();

        int threadCount;

        var maxThreads = Environment.ProcessorCount;
        var wantedThreads = Service.Config.BuildMaxCores;
        if (wantedThreads <= 0)
            threadCount = maxThreads + wantedThreads;
        else
            threadCount = wantedThreads;
        threadCount = Math.Clamp(threadCount, 1, maxThreads);

        using var sem = new SemaphoreSlim(threadCount, threadCount);

        for (var z = 0; z < NumTilesZ; z++)
        {
            for (var x = 0; x < NumTilesX; x++)
            {
                var z0 = z;
                var x0 = x;
                tasks.Add(Task.Run(async () =>
                {
                    if (cancel.IsCancellationRequested)
                        return (x0, z0, (DtMeshData?)null, (VoxelMap?)null, (RcBuilderResult?)null);
                    await sem.WaitAsync(cancel);
                    try
                    {
                        cancel.ThrowIfCancellationRequested();
                        var (tile, vox, rc) = BuildTile(x0, z0, keepIntermediates);

                        VoxelMap? thisVolume = null;
                        if (vox != null)
                        {
                            if (!cancel.IsCancellationRequested)
                            {
                                thisVolume = new VoxelMap(BoundsMin, BoundsMax, Settings.NumTiles);
                                thisVolume.Build(vox, x0, z0);
                            }
                        }

                        onTileFinished?.Invoke();
                        return (x0, z0, tile, thisVolume, rc);
                    }
                    finally
                    {
                        sem.Release();
                    }
                }));
            }
        }

        var results = new List<RcBuilderResult>();

        try
        {
            foreach (var t in tasks)
        {
            t.Wait(cancel);
            var (tileX, tileZ, tile, vox, result) = t.Result;
            if (result == null && tile == null && vox == null)
                continue;
            if (tile != null)
                Navmesh.Mesh.AddTile(tile, 0, 0);
            if (Navmesh.Volume != null && vox != null)
                MergeTile(Navmesh.Volume, tileX, tileZ, vox);

            if (result != null)
                results.Add(result);
        }

            Navmesh.Esdf?.StitchTileSeams();
            return results;
        }
        finally
        {
            try
            {
                Task.WhenAll(tasks).GetAwaiter().GetResult();
            }
            catch
            {
                // Cancellation or task fault propagates from the try block; ensure every worker finishes before Dispose().
            }
        }
    }

    private static void MergeTile(VoxelMap parent, int x, int z, VoxelMap child)
    {
        var shift = parent.RootTile.Subdivision.Count;

        for (ushort i = 0; i < child.RootTile.Contents.Length; i++)
        {
            var contents = child.RootTile.Contents[i];
            if ((contents & VoxelMap.VoxelOccupiedBit) == 0)
                continue; // empty

            if ((contents & VoxelMap.VoxelIdMask) != VoxelMap.VoxelIdMask)
                contents += (ushort)shift;

            parent.RootTile.Contents[i] = contents;
        }
        parent.RootTile.Subdivision.AddRange(child.RootTile.Subdivision);
    }

    // this can be called concurrently; returns intermediate data that can be discarded if not used
    public (DtMeshData?, Voxelizer?, RcBuilderResult?) BuildTile(int x, int z, bool keepIntermediates = true)
    {
        var timer = Timer.Create();

        // 0. calculate tile bounds
        // we expand the heighfield bounding box by border size to find the extents of geometry we need to build this tile
        // this is done in order to make sure that the navmesh tiles connect correctly at the borders, and the obstacles close to the border work correctly with the dilation process
        // no polygons (or contours) will be created on the border area
        float widthWorld = Navmesh.Mesh.GetParams().tileWidth;
        float heightWorld = Navmesh.Mesh.GetParams().tileHeight;
        var tileBoundsMin = new Vector3(BoundsMin.X + x * widthWorld, BoundsMin.Y, BoundsMin.Z + z * heightWorld);
        var tileBoundsMax = new Vector3(tileBoundsMin.X + widthWorld, BoundsMax.Y, tileBoundsMin.Z + heightWorld);
        tileBoundsMin.X -= _borderSizeWorld;
        tileBoundsMin.Z -= _borderSizeWorld;
        tileBoundsMax.X += _borderSizeWorld;
        tileBoundsMax.Z += _borderSizeWorld;

        if (!SceneHasOverlap(tileBoundsMin, tileBoundsMax))
        {
            if (!keepIntermediates)
                return (null, null, null);
            var emptyShf = new RcHeightfield(_tileSizeXVoxels, _tileSizeZVoxels, tileBoundsMin.SystemToRecast(), tileBoundsMax.SystemToRecast(), _cellSize, _cellHeight, _borderSizeVoxels);
            var emptyChf = RcCompacts.BuildCompactHeightfield(Telemetry, _walkableHeightVoxels, _walkableClimbVoxels, emptyShf);
            var emptyCset = RcContours.BuildContours(Telemetry, emptyChf, Settings.PolyMaxSimplificationError, (int)(Settings.PolyMaxEdgeLen / _cellSize), RcBuildContoursFlags.RC_CONTOUR_TESS_WALL_EDGES);
            var emptyPmesh = RcMeshs.BuildPolyMesh(Telemetry, emptyCset, Settings.PolyMaxVerts);
            return (null, null, new RcBuilderResult(x, z, emptyShf, emptyChf, emptyCset, emptyPmesh, null, Telemetry));
        }

        // 1. voxelize raw geometry
        // this creates a 'solid heightfield', which is a grid of sorted linked lists of spans
        // each span contains an 'area id', which is either walkable (if normal is good) or not (otherwise); areas outside spans contains no geometry at all
        var shf = new RcHeightfield(_tileSizeXVoxels, _tileSizeZVoxels, tileBoundsMin.SystemToRecast(), tileBoundsMax.SystemToRecast(), _cellSize, _cellHeight, _borderSizeVoxels);
        var vox = Navmesh.Volume != null ? new Voxelizer(_voxelizerNumX, _voxelizerNumY, _voxelizerNumZ) : null;
        Gpu.GpuSurfaceField? surfaceField = null;
        bool fillInteriors = Settings.Filtering.HasFlag(NavmeshSettings.Filter.Interiors);
        bool gpuOk = _gpuVoxelizer != null && _gpuVoxelizer.RasterizeTile(shf, _walkableNormalThreshold, _walkableClimbVoxels, _walkableHeightVoxels, fillInteriors, vox, out surfaceField);
        if (!gpuOk)
        {
            shf = new RcHeightfield(_tileSizeXVoxels, _tileSizeZVoxels, tileBoundsMin.SystemToRecast(), tileBoundsMax.SystemToRecast(), _cellSize, _cellHeight, _borderSizeVoxels);
            vox = Navmesh.Volume != null ? new Voxelizer(_voxelizerNumX, _voxelizerNumY, _voxelizerNumZ) : null;
            var rasterizer = new NavmeshRasterizer(shf, _walkableNormalThreshold, _walkableClimbVoxels, _walkableHeightVoxels, Settings.Filtering.HasFlag(NavmeshSettings.Filter.Interiors), vox, Telemetry);
            rasterizer.Rasterize(Scene, SceneExtractor.MeshType.FileMesh | SceneExtractor.MeshType.CylinderMesh | SceneExtractor.MeshType.AnalyticShape, true, true); // rasterize normal geometry
            rasterizer.Rasterize(Scene, SceneExtractor.MeshType.Terrain | SceneExtractor.MeshType.AnalyticPlane, false, true); // rasterize terrain and bounding planes
        }

        // 2. perform a bunch of postprocessing on a heightfield
        if (Settings.Filtering.HasFlag(NavmeshSettings.Filter.LowHangingObstacles))
        {
            // mark non-walkable spans as walkable if their maximum is within climb distance of the span below
            // this allows climbing stairs, walking over curbs, etc
            RcFilters.FilterLowHangingWalkableObstacles(Telemetry, _walkableClimbVoxels, shf);
        }

        if (Settings.Filtering.HasFlag(NavmeshSettings.Filter.LedgeSpans))
        {
            // mark 'ledge' spans as non-walkable - spans that have too large height distance to the neighbour
            // this reduces the impact of voxelization error
            RcFilters.FilterLedgeSpans(Telemetry, _walkableHeightVoxels, _walkableClimbVoxels, shf);
        }

        if (Settings.Filtering.HasFlag(NavmeshSettings.Filter.WalkableLowHeightSpans))
        {
            // mark walkable spans of very low height (smaller than agent height) as non-walkable (TODO: do we still need it?)
            RcFilters.FilterWalkableLowHeightSpans(Telemetry, _walkableHeightVoxels, shf);
        }

        // 3. create a 'compact heightfield' structure
        // this is very similar to a normal heightfield, except that spans are now stored in a single array, and grid cells just contain consecutive ranges
        // this also contains connectivity data (links to neighbouring cells)
        // note that spans from null areas are not added to the compact heightfield
        // also note that for each span, y is equal to the solid span's smax (makes sense - in solid, walkable voxel is one containing walkable geometry, so free area is 'above')
        // h is not really used beyond connectivity calculations (it's a distance to the next span - potentially of null area - or to maxheight)
        var chf = RcCompacts.BuildCompactHeightfield(Telemetry, _walkableHeightVoxels, _walkableClimbVoxels, shf);

        // 4. mark spans that are too close to unwalkable as unwalkable, to account for actor's non-zero radius
        // this changes area of some spans from walkable to non-walkable
        // note that before this step, compact heightfield has no non-walkable spans
        RcAreas.ErodeWalkableArea(Telemetry, _walkableRadiusVoxels, chf);
        // note: this is the good time to mark convex poly areas with custom area ids

        if (Navmesh.Esdf != null && _gpuJumpFlood != null)
        {
            Navmesh.Esdf.SetTile2D(x, z, _gpuJumpFlood.ComputeTile2D(chf, widthWorld));
            if (vox != null)
            {
                float voxelSize3D = (BoundsMax.X - BoundsMin.X) / (NumTilesX * _voxelizerNumX);
                Navmesh.Esdf.SetTile3D(x, z, _gpuJumpFlood.ComputeTile3D(vox, voxelSize3D));
            }
        }

        // 5. build connected regions; this assigns region ids to spans in the compact heightfield
        // there are different algorithms with different tradeoffs
        var resScale = _cellSize < 0.25f ? (0.25f / _cellSize) : 1.0f;
        var regionMinArea = (int)(Settings.RegionMinSize * Settings.RegionMinSize * resScale * resScale);
        var regionMergeArea = (int)(Settings.RegionMergeSize * Settings.RegionMergeSize * resScale * resScale);
        if (Settings.Partitioning == RcPartition.WATERSHED)
        {
            RcRegions.BuildDistanceField(Telemetry, chf);
            RcRegions.BuildRegions(Telemetry, chf, regionMinArea, regionMergeArea);
        }
        else if (Settings.Partitioning == RcPartition.MONOTONE)
        {
            RcRegions.BuildRegionsMonotone(Telemetry, chf, regionMinArea, regionMergeArea);
        }
        else
        {
            RcRegions.BuildLayerRegions(Telemetry, chf, regionMinArea);
        }

        if (chf.dist == null)
            RcRegions.BuildDistanceField(Telemetry, chf);

        // 6. build contours around regions, then simplify them to reduce vertex count
        // contour set is just a list of contours, each of which is (when projected to XZ plane) a simple non-convex polygon that belong to a single region with a single area id
        var polyMaxEdgeLenVoxels = (int)(Settings.PolyMaxEdgeLen / _cellSize);
        var cset = RcContours.BuildContours(Telemetry, chf, Settings.PolyMaxSimplificationError, polyMaxEdgeLenVoxels, RcBuildContoursFlags.RC_CONTOUR_TESS_WALL_EDGES);

        // 7. triangulate contours to build a mesh of convex polygons with adjacency information
        var pmesh = RcMeshs.BuildPolyMesh(Telemetry, cset, Settings.PolyMaxVerts);
        Organic.TerrainMetricsBaker.BakePolygonFlags(chf, pmesh, surfaceField);

        // 8. split polygonal mesh into triangular mesh with correct height
        // this step is optional
        var detailSampleDist = Settings.DetailSampleDist < 0.9f ? 0 : MathF.Max(_cellSize < 0.25f ? 1.5f : 0f, _cellSize * Settings.DetailSampleDist);
        var detailSampleMaxError = _cellHeight * Settings.DetailMaxSampleError;
        RcPolyMeshDetail? dmesh = RcMeshDetails.BuildPolyMeshDetail(Telemetry, pmesh, chf, detailSampleDist, detailSampleMaxError);

        // 9. create detour navmesh data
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
            tileLayer = 0, // TODO: do we care to use layers?..
            bmin = pmesh.bmin,
            bmax = pmesh.bmax,

            walkableHeight = Settings.AgentHeight,
            walkableRadius = Settings.AgentRadius,
            walkableClimb = Settings.AgentMaxClimb,
            cs = _cellSize,
            ch = _cellHeight,

            buildBvTree = true, // TODO: false if using layers?
        };
        customization.CustomizeSettings(navmeshConfig);

        bool generateLedgeDrops = Settings.GenerateEdgeClimbLinks
            || (Service.Config.EnableOrganicMovement && Service.Config.EnableLedgeDropLinks);
        var builderResult = keepIntermediates
            ? new RcBuilderResult(x, z, shf, chf, cset, pmesh, dmesh, Telemetry)
            : null;
        var bl = (generateLedgeDrops || Settings.GenerateEdgeJumpLinks)
            ? new FastJumpLinkBuilder(shf, pmesh, dmesh)
            : null;

        void addConnections(List<JumpLink> links)
        {
            foreach (var link in links)
            {
                RcVec3f prev = default;
                for (var i = 0; i < link.startSamples.Length; i++)
                {
                    var p = link.startSamples[i].p;
                    var q = link.endSamples[i].p;
                    if (i == 0 || RcVecUtils.Dist2D(prev, p) > Settings.AgentRadius)
                    {
                        navmeshConfig.AddOffMeshConnection(p.RecastToSystem(), q.RecastToSystem(), Settings.AgentRadius, false);
                        prev = p;
                    }
                }
            }
        }

        float climbDist = Settings.GenerateEdgeClimbLinks ? Settings.ClimbDownDistance : MathF.Max(Settings.ClimbDownDistance, 0.55f);
        float minDrop = Settings.GenerateEdgeClimbLinks && Settings.ClimbDownMinHeight > 0f
            ? Settings.ClimbDownMinHeight
            : MathF.Max(0.80f, Settings.AgentMaxClimb + 0.25f);
        float maxDrop = Settings.GenerateEdgeClimbLinks && Settings.ClimbDownMaxHeight > minDrop
            ? Settings.ClimbDownMaxHeight
            : 4.50f;
        // generateLedgeDrops computed above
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
            addConnections(bl!.Build(cfg, JumpLinkType.EDGE_CLIMB_DOWN));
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
            addConnections(bl!.Build(cfg, JumpLinkType.EDGE_JUMP));
        }

        var navmeshData = DtNavMeshBuilder.CreateNavMeshData(navmeshConfig);

        Service.Log.Debug($"built navmesh tile {x}x{z} in {timer.Value().TotalMilliseconds}ms");
        return (navmeshData, vox, keepIntermediates ? builderResult : null);
    }

    private bool SceneHasOverlap(Vector3 bmin, Vector3 bmax)
    {
        foreach (var mesh in Scene.Meshes.Values)
        {
            if (mesh.Parts.Count == 0)
                continue;
            foreach (var inst in mesh.Instances)
            {
                if (inst.WorldBounds.Max.X > bmin.X && inst.WorldBounds.Min.X < bmax.X &&
                    inst.WorldBounds.Max.Z > bmin.Z && inst.WorldBounds.Min.Z < bmax.Z)
                    return true;
            }
        }
        return false;
    }
}
