using DotRecast.Recast;
using Navmesh.NavVolume;
using SharpDX.Direct3D;
using SharpDX.Direct3D11;
using SharpDX.DXGI;
using SharpDX.Mathematics.Interop;
using System;
using System.Buffers;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Buffer = SharpDX.Direct3D11.Buffer;

namespace Navmesh.Gpu;

[StructLayout(LayoutKind.Sequential)]
internal struct GpuMergedSpan
{
    public int Smin;
    public int Smax;
    public uint Area;
    public uint PackedNormalAndVar;
    public float PreciseMaxY;
}

[StructLayout(LayoutKind.Sequential)]
internal struct GpuCompactSpan
{
    public int Y;
    public int Reg;
    public int Con;
    public int H;
}

[StructLayout(LayoutKind.Sequential)]
internal struct GpuCompactMetrics
{
    public uint PackedRoughCurb;
    public uint PackedNormalAndVar;
}

internal sealed class GpuTileData : IDisposable
{
    public int Width { get; }
    public int Height { get; }
    public int BorderSize { get; }
    public int MaxY { get; }
    public Vector3 BMin { get; }
    public Vector3 BMax { get; }
    public float CellSize { get; }
    public float CellHeight { get; }
    public uint[] CellRanges { get; }
    public GpuMergedSpan[] MergedSpans { get; }
    public int MergedSpanCount { get; }
    public uint[]? VoxelWords { get; set; }
    public bool FiltersApplied { get; }

    public bool HasGpuCompact { get; }
    public bool ErosionApplied { get; }
    public uint[]? CompactCellRanges { get; }
    public RcCompactSpan[]? CompactSpans { get; }
    public int CompactSpanCount { get; }
    public int[]? CompactAreas { get; }
    public GpuCompactMetrics[]? CompactMetrics { get; }
    public uint[]? SolidMinMax { get; }
    public TileEsdf2D? Esdf2D { get; }
    public TileEsdf3D? Esdf3D { get; }

    private ArrayPool<uint>? _rangesPool;
    private ArrayPool<GpuMergedSpan>? _spansPool;
    private ArrayPool<uint>? _compactRangesPool;
    private ArrayPool<RcCompactSpan>? _compactSpansPool;
    private ArrayPool<int>? _compactAreasPool;
    private ArrayPool<GpuCompactMetrics>? _compactMetricsPool;
    private ArrayPool<uint>? _solidMinMaxPool;

    public GpuTileData(
        int width,
        int height,
        int borderSize,
        int maxY,
        Vector3 bmin,
        Vector3 bmax,
        float cellSize,
        float cellHeight,
        uint[] cellRanges,
        ArrayPool<uint>? rangesPool,
        GpuMergedSpan[] mergedSpans,
        int mergedSpanCount,
        ArrayPool<GpuMergedSpan>? spansPool,
        uint[]? voxelWords,
        bool filtersApplied,
        bool hasGpuCompact = false,
        bool erosionApplied = false,
        uint[]? compactCellRanges = null,
        ArrayPool<uint>? compactRangesPool = null,
        RcCompactSpan[]? compactSpans = null,
        int compactSpanCount = 0,
        ArrayPool<RcCompactSpan>? compactSpansPool = null,
        int[]? compactAreas = null,
        ArrayPool<int>? compactAreasPool = null,
        GpuCompactMetrics[]? compactMetrics = null,
        ArrayPool<GpuCompactMetrics>? compactMetricsPool = null,
        uint[]? solidMinMax = null,
        ArrayPool<uint>? solidMinMaxPool = null,
        TileEsdf2D? esdf2D = null,
        TileEsdf3D? esdf3D = null)
    {
        Width = width;
        Height = height;
        BorderSize = borderSize;
        MaxY = maxY;
        BMin = bmin;
        BMax = bmax;
        CellSize = cellSize;
        CellHeight = cellHeight;
        CellRanges = cellRanges;
        _rangesPool = rangesPool;
        MergedSpans = mergedSpans;
        MergedSpanCount = mergedSpanCount;
        _spansPool = spansPool;
        VoxelWords = voxelWords;
        FiltersApplied = filtersApplied;
        HasGpuCompact = hasGpuCompact;
        ErosionApplied = erosionApplied;
        CompactCellRanges = compactCellRanges;
        _compactRangesPool = compactRangesPool;
        CompactSpans = compactSpans;
        CompactSpanCount = compactSpanCount;
        _compactSpansPool = compactSpansPool;
        CompactAreas = compactAreas;
        _compactAreasPool = compactAreasPool;
        CompactMetrics = compactMetrics;
        _compactMetricsPool = compactMetricsPool;
        SolidMinMax = solidMinMax;
        _solidMinMaxPool = solidMinMaxPool;
        Esdf2D = esdf2D;
        Esdf3D = esdf3D;
    }

    public bool TryFindSpanSemantics(int gx, int gz, int compactSpanY, out GpuSurfaceField.SpanSemantics sem)
    {
        sem = default;
        if ((uint)gx >= (uint)Width || (uint)gz >= (uint)Height)
            return false;

        uint packed = CellRanges[gz * Width + gx];
        int count = (int)(packed & 0xFFu);
        if (count <= 0)
            return false;

        int offset = (int)(packed >> 8);
        int end = Math.Min(MergedSpanCount, offset + count);
        int bestDelta = int.MaxValue;
        int bestIdx = -1;

        for (int i = offset; i < end; ++i)
        {
            int delta = Math.Abs(MergedSpans[i].Smax - compactSpanY);
            if (delta <= 2 && delta < bestDelta)
            {
                bestDelta = delta;
                bestIdx = i;
                if (delta == 0)
                    break;
            }
        }

        if (bestIdx < 0)
            return false;

        sem = GpuVoxelizer.UnpackSemantics(in MergedSpans[bestIdx]);
        return true;
    }

    public void Dispose()
    {
        if (_rangesPool != null)
        {
            var pool = _rangesPool;
            _rangesPool = null;
            pool.Return(CellRanges);
        }
        if (_spansPool != null)
        {
            var pool = _spansPool;
            _spansPool = null;
            pool.Return(MergedSpans);
        }
        if (_compactRangesPool != null && CompactCellRanges != null)
        {
            var pool = _compactRangesPool;
            _compactRangesPool = null;
            pool.Return(CompactCellRanges);
        }
        if (_compactSpansPool != null && CompactSpans != null)
        {
            var pool = _compactSpansPool;
            _compactSpansPool = null;
            pool.Return(CompactSpans);
        }
        if (_compactAreasPool != null && CompactAreas != null)
        {
            var pool = _compactAreasPool;
            _compactAreasPool = null;
            pool.Return(CompactAreas);
        }
        if (_compactMetricsPool != null && CompactMetrics != null)
        {
            var pool = _compactMetricsPool;
            _compactMetricsPool = null;
            pool.Return(CompactMetrics);
        }
        if (_solidMinMaxPool != null && SolidMinMax != null)
        {
            var pool = _solidMinMaxPool;
            _solidMinMaxPool = null;
            pool.Return(SolidMinMax);
        }
    }
}

/// <summary>
/// Orthographic D3D11 GPU voxelizer + compute-shader span merger and heightfield filterer.
/// Rasterizes BGCollision triangles into a per-pixel linked list (PPLL) at sub-millisecond speed,
/// merges and filters spans on the GPU, and exports flat span arrays + surface semantics.
/// </summary>
public sealed class GpuVoxelizer : IDisposable
{
    private const int InitialNodeCapacity = 4 * 1024 * 1024;
    private const int MaxNodeCapacity = 16 * 1024 * 1024;
    private const int InitialMergedCapacity = 2 * 1024 * 1024;
    private const int MaxMergedCapacity = 8 * 1024 * 1024;

    [StructLayout(LayoutKind.Sequential)]
    private struct TileConstants
    {
        public Vector3 BMin;
        public float CellSize;
        public Vector3 BMax;
        public float CellHeight;
        public float InvCellSize;
        public float InvCellHeight;
        public float WalkableNormalY;
        public uint HasVolume;
        public uint Width;
        public uint Height;
        public uint MaxY;
        public uint BorderSize;
        public uint MinSpanGap;
        public uint WalkableClimb;
        public uint MaxNodes;
        public uint MaxMergedSpans;
        public uint VoxNumX;
        public uint VoxNumY;
        public uint VoxNumZ;
        public uint FillInteriors;
        public uint FilterFlags;
        public uint WalkableHeight;
        public uint ErosionRadius;
        public uint BuildGpuCompact;
        public uint BuildEsdf2D;
        public uint BuildEsdf3D;
        public float Esdf2DTexelSize;
        public float Esdf2DMaxDist;
        public uint Esdf2DRadius;
        public float Esdf3DVoxelSize;
        public float Esdf3DMaxDist;
        public uint Esdf3DStride;
        public uint Esdf3DRadius;
        public uint Esdf3DNx;
        public uint Esdf3DNy;
        public uint PadExtra;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct DrawConstants
    {
        public uint PrimFlagsOffset;
        public uint MeshBatchTag;
        public uint Pad1;
        public uint Pad2;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct InstanceData
    {
        public Vector4 WorldColX;
        public Vector4 WorldColY;
        public Vector4 WorldColZ;
        public uint ForceSetFlags;
        public uint ForceClearFlags;
        public uint Pad0;
        public uint Pad1;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct GpuFragmentNode
    {
        public uint Next;
        public uint PackedY;
        public uint PackedMeta;
        public uint PreciseYBits;
    }

    private sealed record MeshBatch(SceneExtractor.Mesh Mesh, int FirstVertex, int FirstIndex, int IndexCount, int PrimFlagsOffset);
    private sealed record TileDrawEntry(int BatchIndex, int FirstInst, int InstCount);
    private sealed record TileBucket(List<TileDrawEntry> Draws, InstanceData[] Instances);

    private readonly GpuComputeDevice _gpu;
    private readonly int _width;
    private readonly int _height;
    private readonly int _voxNumX;
    private readonly int _voxNumY;
    private readonly int _voxNumZ;
    private readonly bool _hasVolume;
    private readonly int _numTilesX;
    private readonly int _numTilesZ;
    private readonly float _tileWidthWorld;
    private readonly int _esdf3DStride;
    private readonly int _esdf3DNx;
    private readonly int _esdf3DNy;
    private readonly int _esdf3DMaxVoxels;
    private readonly TileBucket?[]? _tileBuckets;

    private readonly List<MeshBatch> _batches = new();
    private readonly Buffer _vertexBuffer;
    private readonly Buffer _indexBuffer;
    private readonly Buffer _primFlagsBuffer;
    private readonly ShaderResourceView _primFlagsSrv;

    private Buffer _instanceBuffer;
    private int _instanceCapacity;

    private readonly VertexShader _vs;
    private readonly GeometryShader _gs;
    private readonly PixelShader _ps;
    private readonly ComputeShader _csMerge;
    private readonly ComputeShader _csFilterLedges;
    private readonly ComputeShader _csCompactRowScan;
    private readonly ComputeShader _csCompactRowOffsets;
    private readonly ComputeShader _csBuildCompact;
    private readonly ComputeShader _csLinkCompact;
    private readonly ComputeShader _csErodeInit;
    private readonly ComputeShader _csErodeStep;
    private readonly ComputeShader _csErodeApply;
    private readonly ComputeShader _csTerrainMetrics;
    private readonly ComputeShader _csDilateCurbPass1;
    private readonly ComputeShader _csDilateCurbPass2;
    private readonly ComputeShader _csEsdf2DSeed;
    private readonly ComputeShader _csEsdf2DPassZ;
    private readonly ComputeShader _csEsdf2DPassX;
    private readonly ComputeShader? _csEsdf3DBounds;
    private readonly ComputeShader? _csEsdf3DPassX;
    private readonly ComputeShader? _csEsdf3DPassZ;
    private readonly ComputeShader? _csEsdf3DPassY;
    private readonly InputLayout _inputLayout;
    private readonly RasterizerState _rasterState;
    private readonly DepthStencilState _depthState;
    private readonly BlendState _blendState;

    private readonly Buffer _cbTile;
    private readonly Buffer _cbDraw;

    private readonly Texture2D _dummyTex;
    private readonly RenderTargetView _dummyRtv;

    private readonly Buffer _headBuffer;
    private readonly ShaderResourceView _headSrv;
    private readonly UnorderedAccessView _headUav;

    private Buffer _nodeBuffer;
    private ShaderResourceView _nodeSrv;
    private UnorderedAccessView _nodeUav;
    private int _nodeCapacity;

    private readonly Buffer _counterBuffer;
    private readonly ShaderResourceView _counterSrv;
    private readonly UnorderedAccessView _counterUav;
    private readonly Buffer _counterStaging;

    private readonly Buffer _esdfMetaBuffer;
    private readonly ShaderResourceView _esdfMetaSrv;
    private readonly UnorderedAccessView _esdfMetaUav;
    private readonly Buffer _esdfMetaStaging;

    private readonly Buffer _cellRangeBuffer;
    private readonly ShaderResourceView _cellRangeSrv;
    private readonly UnorderedAccessView _cellRangeUav;
    private readonly Buffer _cellRangeStaging;

    private Buffer _mergedSpanBuffer;
    private ShaderResourceView _mergedSpanSrv;
    private UnorderedAccessView _mergedSpanUav;
    private Buffer _mergedSpanStaging;
    private int _mergedCapacity;
    private int _speculativeCopySpans = 524_288;

    private readonly Buffer _compactCellRangeBuffer;
    private readonly ShaderResourceView _compactCellRangeSrv;
    private readonly UnorderedAccessView _compactCellRangeUav;
    private readonly Buffer _compactCellRangeStaging;

    private readonly Buffer _rowTotalsBuffer;
    private readonly ShaderResourceView _rowTotalsSrv;
    private readonly UnorderedAccessView _rowTotalsUav;

    private readonly Buffer _rowOffsetsBuffer;
    private readonly ShaderResourceView _rowOffsetsSrv;
    private readonly UnorderedAccessView _rowOffsetsUav;

    private Buffer _compactSpanBuffer;
    private ShaderResourceView _compactSpanSrv;
    private UnorderedAccessView _compactSpanUav;
    private Buffer _compactSpanStaging;

    private Buffer _compactAreaBuffer;
    private ShaderResourceView _compactAreaSrv;
    private UnorderedAccessView _compactAreaUav;
    private Buffer _compactAreaStaging;

    private Buffer _compactSrcIdxBuffer;
    private ShaderResourceView _compactSrcIdxSrv;
    private UnorderedAccessView _compactSrcIdxUav;

    private Buffer _erodeTmpABuffer;
    private ShaderResourceView _erodeTmpASrv;
    private UnorderedAccessView _erodeTmpAUav;

    private Buffer _erodeTmpBBuffer;
    private ShaderResourceView _erodeTmpBSrv;
    private UnorderedAccessView _erodeTmpBUav;

    private Buffer _compactMetricsBuffer;
    private UnorderedAccessView _compactMetricsUav;
    private Buffer _compactMetricsStaging;

    private Buffer _solidMinMaxBuffer;
    private UnorderedAccessView _solidMinMaxUav;
    private Buffer _solidMinMaxStaging;

    private int _speculativeCopyCompactSpans = 524_288;

    private readonly Buffer _esdf2DTmpBuffer;
    private readonly ShaderResourceView _esdf2DTmpSrv;
    private readonly UnorderedAccessView _esdf2DTmpUav;
    private readonly Buffer _esdf2DOutBuffer;
    private readonly UnorderedAccessView _esdf2DOutUav;
    private readonly Buffer _esdf2DStaging;

    private readonly Buffer? _voxelBitsBuffer;
    private readonly ShaderResourceView? _voxelBitsSrv;
    private readonly UnorderedAccessView? _voxelBitsUav;
    private readonly Buffer? _voxelBitsStaging;
    private readonly int _voxelWordCount;

    private readonly Buffer? _esdf3DTmpABuffer;
    private readonly ShaderResourceView? _esdf3DTmpASrv;
    private readonly UnorderedAccessView? _esdf3DTmpAUav;
    private readonly Buffer? _esdf3DTmpBBuffer;
    private readonly ShaderResourceView? _esdf3DTmpBSrv;
    private readonly UnorderedAccessView? _esdf3DTmpBUav;
    private readonly Buffer? _esdf3DOutBuffer;
    private readonly UnorderedAccessView? _esdf3DOutUav;
    private readonly Buffer? _esdf3DStaging;
    private int _speculativeCopyEsdf3DBytes = 256 * 1024;

    // CPU-side scratch reused under _gpu.SyncRoot
    private InstanceData[] _instanceScratch = new InstanceData[1024];
    private volatile bool _disposed;

    public GpuVoxelizer(
        GpuComputeDevice gpu,
        SceneExtractor scene,
        int tileWidthCells,
        int tileHeightCells,
        int voxNumX,
        int voxNumY,
        int voxNumZ,
        bool hasVolume,
        Vector3? gridBoundsMin = null,
        float tileWidthWorld = 0f,
        float tileHeightWorld = 0f,
        int numTilesX = 0,
        int numTilesZ = 0,
        float borderSizeWorld = 0f)
        : this(gpu, scene.Meshes, tileWidthCells, tileHeightCells, voxNumX, voxNumY, voxNumZ, hasVolume,
            gridBoundsMin, tileWidthWorld, tileHeightWorld, numTilesX, numTilesZ, borderSizeWorld)
    {
    }

    public unsafe GpuVoxelizer(
        GpuComputeDevice gpu,
        IReadOnlyDictionary<string, SceneExtractor.Mesh> meshes,
        int tileWidthCells,
        int tileHeightCells,
        int voxNumX,
        int voxNumY,
        int voxNumZ,
        bool hasVolume,
        Vector3? gridBoundsMin = null,
        float tileWidthWorld = 0f,
        float tileHeightWorld = 0f,
        int numTilesX = 0,
        int numTilesZ = 0,
        float borderSizeWorld = 0f)
    {
        _gpu = gpu;
        _width = tileWidthCells;
        _height = tileHeightCells;
        _voxNumX = voxNumX;
        _voxNumY = voxNumY;
        _voxNumZ = voxNumZ;
        _hasVolume = hasVolume;
        _numTilesX = numTilesX;
        _numTilesZ = numTilesZ;
        _tileWidthWorld = tileWidthWorld;

        if (_hasVolume && _voxNumX > 0 && _voxNumX == _voxNumZ)
        {
            float defaultVoxSize = tileWidthWorld > 0f ? tileWidthWorld / _voxNumX : 0f;
            _esdf3DStride = ComputeEsdf3DStride(_voxNumX, defaultVoxSize);
            _esdf3DNx = _voxNumX / _esdf3DStride;
            _esdf3DNy = (_voxNumY + _esdf3DStride - 1) / _esdf3DStride;
            _esdf3DMaxVoxels = _esdf3DNx * _esdf3DNx * _esdf3DNy;
        }

        var allVerts = new List<Vector3>(65536);
        var allIndices = new List<uint>(131072);
        var allPrimFlags = new List<uint>(65536);

        foreach (var mesh in meshes.Values)
        {
            if (mesh.Instances.Count == 0 || mesh.Parts.Count == 0)
                continue;

            int meshFirstVert = allVerts.Count;
            int meshFirstIdx = allIndices.Count;
            int meshPrimFlagsOffset = allPrimFlags.Count;

            foreach (var part in mesh.Parts)
            {
                if (part.Vertices.Count == 0 || part.Primitives.Count == 0)
                    continue;

                uint localVertOffset = (uint)(allVerts.Count - meshFirstVert);
                allVerts.AddRange(part.Vertices);

                foreach (var p in part.Primitives)
                {
                    allIndices.Add((uint)p.V1 + localVertOffset);
                    allIndices.Add((uint)p.V2 + localVertOffset);
                    allIndices.Add((uint)p.V3 + localVertOffset);
                    allPrimFlags.Add((uint)p.Flags);
                }
            }

            int meshIdxCount = allIndices.Count - meshFirstIdx;
            if (meshIdxCount > 0)
                _batches.Add(new MeshBatch(mesh, meshFirstVert, meshFirstIdx, meshIdxCount, meshPrimFlagsOffset));
        }

        if (gridBoundsMin is { } bminGrid && numTilesX > 0 && numTilesZ > 0 && tileWidthWorld > 0f && tileHeightWorld > 0f)
        {
            int totalTiles = numTilesX * numTilesZ;
            var perTileBatchLists = new List<TileDrawEntry>[totalTiles];
            var perTileInstLists = new List<InstanceData>[totalTiles];

            for (int bIdx = 0; bIdx < _batches.Count; ++bIdx)
            {
                var insts = _batches[bIdx].Mesh.Instances;
                for (int i = 0; i < insts.Count; ++i)
                {
                    var inst = insts[i];
                    var wbMin = inst.WorldBounds.Min;
                    var wbMax = inst.WorldBounds.Max;

                    int tx0 = Math.Max(0, (int)MathF.Floor((wbMin.X - borderSizeWorld - bminGrid.X) / tileWidthWorld));
                    int tx1 = Math.Min(numTilesX - 1, (int)MathF.Floor((wbMax.X + borderSizeWorld - bminGrid.X) / tileWidthWorld));
                    int tz0 = Math.Max(0, (int)MathF.Floor((wbMin.Z - borderSizeWorld - bminGrid.Z) / tileHeightWorld));
                    int tz1 = Math.Min(numTilesZ - 1, (int)MathF.Floor((wbMax.Z + borderSizeWorld - bminGrid.Z) / tileHeightWorld));
                    if (tx0 > tx1 || tz0 > tz1)
                        continue;

                    var w = inst.WorldTransform;
                    var instData = new InstanceData
                    {
                        WorldColX = new(w.M11, w.M21, w.M31, w.M41),
                        WorldColY = new(w.M12, w.M22, w.M32, w.M42),
                        WorldColZ = new(w.M13, w.M23, w.M33, w.M43),
                        ForceSetFlags = (uint)inst.ForceSetPrimFlags,
                        ForceClearFlags = (uint)inst.ForceClearPrimFlags,
                    };

                    for (int tz = tz0; tz <= tz1; ++tz)
                    {
                        float tileMinZ = bminGrid.Z + tz * tileHeightWorld - borderSizeWorld;
                        float tileMaxZ = tileMinZ + tileHeightWorld + 2f * borderSizeWorld;
                        if (wbMax.Z <= tileMinZ || wbMin.Z >= tileMaxZ)
                            continue;

                        for (int tx = tx0; tx <= tx1; ++tx)
                        {
                            float tileMinX = bminGrid.X + tx * tileWidthWorld - borderSizeWorld;
                            float tileMaxX = tileMinX + tileWidthWorld + 2f * borderSizeWorld;
                            if (wbMax.X <= tileMinX || wbMin.X >= tileMaxX)
                                continue;

                            int tIdx = tz * numTilesX + tx;
                            var instList = perTileInstLists[tIdx] ??= new List<InstanceData>(32);
                            var drawList = perTileBatchLists[tIdx] ??= new List<TileDrawEntry>(16);

                            int instOffset = instList.Count;
                            instList.Add(instData);

                            if (drawList.Count > 0 && drawList[^1].BatchIndex == bIdx)
                            {
                                var last = drawList[^1];
                                drawList[^1] = last with { InstCount = last.InstCount + 1 };
                            }
                            else
                            {
                                drawList.Add(new TileDrawEntry(bIdx, instOffset, 1));
                            }
                        }
                    }
                }
            }

            _tileBuckets = new TileBucket?[totalTiles];
            for (int t = 0; t < totalTiles; ++t)
            {
                if (perTileInstLists[t] is { Count: > 0 } instList && perTileBatchLists[t] is { Count: > 0 } drawList)
                    _tileBuckets[t] = new TileBucket(drawList, instList.ToArray());
            }
        }

        if (allVerts.Count == 0)
            allVerts.Add(Vector3.Zero);
        if (allIndices.Count == 0)
        {
            allIndices.Add(0);
            allIndices.Add(0);
            allIndices.Add(0);
        }
        if (allPrimFlags.Count == 0)
            allPrimFlags.Add(0);

        var vertSpan = CollectionsMarshal.AsSpan(allVerts);
        fixed (Vector3* vp = vertSpan)
        {
            _vertexBuffer = new Buffer(gpu.Device, (nint)vp, new BufferDescription
            {
                SizeInBytes = vertSpan.Length * sizeof(Vector3),
                Usage = ResourceUsage.Immutable,
                BindFlags = BindFlags.VertexBuffer,
            });
        }

        var idxSpan = CollectionsMarshal.AsSpan(allIndices);
        fixed (uint* ip = idxSpan)
        {
            _indexBuffer = new Buffer(gpu.Device, (nint)ip, new BufferDescription
            {
                SizeInBytes = idxSpan.Length * sizeof(uint),
                Usage = ResourceUsage.Immutable,
                BindFlags = BindFlags.IndexBuffer,
            });
        }

        _primFlagsBuffer = gpu.CreateStructuredBuffer<uint>(CollectionsMarshal.AsSpan(allPrimFlags), out _primFlagsSrv);

        _instanceCapacity = 2048;
        _instanceBuffer = CreateDynamicInstanceBuffer(_instanceCapacity);

        (_vs, var vsBytes) = gpu.CompileVertexShader(RasterShaderSource, "vs");
        _gs = gpu.CompileGeometryShader(RasterShaderSource, "gs");
        _ps = gpu.CompilePixelShader(RasterShaderSource, "ps");
        _csMerge = gpu.CompileComputeShader(MergeShaderSource, "cs");
        _csFilterLedges = gpu.CompileComputeShader(FilterLedgesShaderSource, "csFilterLedges");
        _csCompactRowScan = gpu.CompileComputeShader(CompactAndMetricsShaderSource, "csCompactRowScan");
        _csCompactRowOffsets = gpu.CompileComputeShader(CompactAndMetricsShaderSource, "csCompactRowOffsets");
        _csBuildCompact = gpu.CompileComputeShader(CompactAndMetricsShaderSource, "csBuildCompact");
        _csLinkCompact = gpu.CompileComputeShader(CompactAndMetricsShaderSource, "csLinkCompact");
        _csErodeInit = gpu.CompileComputeShader(CompactAndMetricsShaderSource, "csErodeInit");
        _csErodeStep = gpu.CompileComputeShader(CompactAndMetricsShaderSource, "csErodeStep");
        _csErodeApply = gpu.CompileComputeShader(CompactAndMetricsShaderSource, "csErodeApply");
        _csTerrainMetrics = gpu.CompileComputeShader(CompactAndMetricsShaderSource, "csTerrainMetrics");
        _csDilateCurbPass1 = gpu.CompileComputeShader(CompactAndMetricsShaderSource, "csDilateCurbPass1");
        _csDilateCurbPass2 = gpu.CompileComputeShader(CompactAndMetricsShaderSource, "csDilateCurbPass2");
        _csEsdf2DSeed = gpu.CompileComputeShader(EsdfComputeShaderSource, "csEsdf2D_Seed");
        _csEsdf2DPassZ = gpu.CompileComputeShader(EsdfComputeShaderSource, "csEsdf2D_PassZ");
        _csEsdf2DPassX = gpu.CompileComputeShader(EsdfComputeShaderSource, "csEsdf2D_PassX");
        if (_hasVolume && _esdf3DMaxVoxels > 0 && _esdf3DNx <= 64)
        {
            _csEsdf3DBounds = gpu.CompileComputeShader(EsdfComputeShaderSource, "csEsdf3D_Bounds");
            _csEsdf3DPassX = gpu.CompileComputeShader(EsdfComputeShaderSource, "csEsdf3D_PassX");
            _csEsdf3DPassZ = gpu.CompileComputeShader(EsdfComputeShaderSource, "csEsdf3D_PassZ");
            _csEsdf3DPassY = gpu.CompileComputeShader(EsdfComputeShaderSource, "csEsdf3D_PassY");
        }

        _inputLayout = new InputLayout(gpu.Device, vsBytes,
        [
            new InputElement("POSITION", 0, Format.R32G32B32_Float, 0, 0, InputClassification.PerVertexData, 0),
            new InputElement("WORLD", 0, Format.R32G32B32A32_Float, 0, 1, InputClassification.PerInstanceData, 1),
            new InputElement("WORLD", 1, Format.R32G32B32A32_Float, 16, 1, InputClassification.PerInstanceData, 1),
            new InputElement("WORLD", 2, Format.R32G32B32A32_Float, 32, 1, InputClassification.PerInstanceData, 1),
            new InputElement("FLAGS", 0, Format.R32G32_UInt, 48, 1, InputClassification.PerInstanceData, 1),
        ]);

        var rsDesc = RasterizerStateDescription.Default();
        rsDesc.FillMode = FillMode.Solid;
        rsDesc.CullMode = CullMode.None;
        rsDesc.IsDepthClipEnabled = false;
        _rasterState = new RasterizerState(gpu.Device, rsDesc);

        var dsDesc = DepthStencilStateDescription.Default();
        dsDesc.IsDepthEnabled = false;
        dsDesc.IsStencilEnabled = false;
        _depthState = new DepthStencilState(gpu.Device, dsDesc);

        var blendDesc = BlendStateDescription.Default();
        blendDesc.RenderTarget[0].RenderTargetWriteMask = 0;
        _blendState = new BlendState(gpu.Device, blendDesc);

        _cbTile = gpu.CreateConstantBuffer<TileConstants>();
        _cbDraw = gpu.CreateConstantBuffer<DrawConstants>();

        _dummyTex = new Texture2D(gpu.Device, new Texture2DDescription
        {
            Width = _width,
            Height = _height,
            MipLevels = 1,
            ArraySize = 1,
            Format = Format.R8_UNorm,
            SampleDescription = new SampleDescription(1, 0),
            Usage = ResourceUsage.Default,
            BindFlags = BindFlags.RenderTarget,
        });
        _dummyRtv = new RenderTargetView(gpu.Device, _dummyTex);

        int numCells = _width * _height;

        _headBuffer = gpu.CreateTypedUIntBuffer(numCells, out _headSrv, out _headUav);

        _nodeCapacity = InitialNodeCapacity;
        _nodeBuffer = gpu.CreateRWStructuredBuffer<GpuFragmentNode>(_nodeCapacity, out _nodeSrv, out _nodeUav);

        _counterBuffer = gpu.CreateTypedUIntBuffer(4, out _counterSrv, out _counterUav);
        _counterStaging = gpu.CreateStagingBuffer(4 * sizeof(uint));

        _esdfMetaBuffer = gpu.CreateTypedUIntBuffer(4, out _esdfMetaSrv, out _esdfMetaUav);
        _esdfMetaStaging = gpu.CreateStagingBuffer(4 * sizeof(uint));

        _cellRangeBuffer = gpu.CreateTypedUIntBuffer(numCells, out _cellRangeSrv, out _cellRangeUav);
        _cellRangeStaging = gpu.CreateStagingBuffer(numCells * sizeof(uint));

        _compactCellRangeBuffer = gpu.CreateTypedUIntBuffer(numCells, out _compactCellRangeSrv, out _compactCellRangeUav);
        _compactCellRangeStaging = gpu.CreateStagingBuffer(numCells * sizeof(uint));

        _rowTotalsBuffer = gpu.CreateTypedUIntBuffer(_height, out _rowTotalsSrv, out _rowTotalsUav);
        _rowOffsetsBuffer = gpu.CreateTypedUIntBuffer(_height, out _rowOffsetsSrv, out _rowOffsetsUav);

        _mergedCapacity = InitialMergedCapacity;
        (_mergedSpanBuffer, _mergedSpanSrv, _mergedSpanUav) = CreateMergedBufferPair<GpuMergedSpan>(_mergedCapacity);
        _mergedSpanStaging = gpu.CreateStagingBuffer(_mergedCapacity * sizeof(GpuMergedSpan));

        (_compactSpanBuffer, _compactSpanSrv, _compactSpanUav) = CreateMergedBufferPair<GpuCompactSpan>(_mergedCapacity);
        _compactSpanStaging = gpu.CreateStagingBuffer(_mergedCapacity * sizeof(GpuCompactSpan));

        _compactAreaBuffer = gpu.CreateTypedUIntBuffer(_mergedCapacity, out _compactAreaSrv, out _compactAreaUav);
        _compactAreaStaging = gpu.CreateStagingBuffer(_mergedCapacity * sizeof(uint));

        _compactSrcIdxBuffer = gpu.CreateTypedUIntBuffer(_mergedCapacity, out _compactSrcIdxSrv, out _compactSrcIdxUav);
        _erodeTmpABuffer = gpu.CreateTypedUIntBuffer(_mergedCapacity, out _erodeTmpASrv, out _erodeTmpAUav);
        _erodeTmpBBuffer = gpu.CreateTypedUIntBuffer(_mergedCapacity, out _erodeTmpBSrv, out _erodeTmpBUav);

        _compactMetricsBuffer = gpu.CreateRWStructuredBuffer<GpuCompactMetrics>(_mergedCapacity, out _, out _compactMetricsUav);
        _compactMetricsStaging = gpu.CreateStagingBuffer(_mergedCapacity * sizeof(GpuCompactMetrics));

        _solidMinMaxBuffer = gpu.CreateTypedUIntBuffer(_mergedCapacity, out _, out _solidMinMaxUav);
        _solidMinMaxStaging = gpu.CreateStagingBuffer(_mergedCapacity * sizeof(uint));

        int numEsdf2D = GpuJumpFlood.Grid2DRes * GpuJumpFlood.Grid2DRes;
        _esdf2DTmpBuffer = gpu.CreateTypedUIntBuffer(numEsdf2D, out _esdf2DTmpSrv, out _esdf2DTmpUav);
        _esdf2DOutBuffer = gpu.CreateTypedUIntBuffer(numEsdf2D / 4, out _, out _esdf2DOutUav);
        _esdf2DStaging = gpu.CreateStagingBuffer(numEsdf2D);

        if (_hasVolume)
        {
            int totalVoxels = _voxNumX * _voxNumY * _voxNumZ;
            _voxelWordCount = (totalVoxels + 31) / 32;
            _voxelBitsBuffer = gpu.CreateTypedUIntBuffer(_voxelWordCount, out _voxelBitsSrv, out _voxelBitsUav);
            _voxelBitsStaging = gpu.CreateStagingBuffer(_voxelWordCount * sizeof(uint));

            if (_esdf3DMaxVoxels > 0 && _esdf3DNx <= 64)
            {
                _esdf3DTmpABuffer = gpu.CreateTypedUIntBuffer(_esdf3DMaxVoxels, out _esdf3DTmpASrv, out _esdf3DTmpAUav);
                _esdf3DTmpBBuffer = gpu.CreateTypedUIntBuffer(_esdf3DMaxVoxels, out _esdf3DTmpBSrv, out _esdf3DTmpBUav);
                int out3DWORDS = (_esdf3DMaxVoxels + 3) / 4;
                _esdf3DOutBuffer = gpu.CreateTypedUIntBuffer(out3DWORDS, out _, out _esdf3DOutUav);
                _esdf3DStaging = gpu.CreateStagingBuffer(out3DWORDS * sizeof(uint));
            }
        }
    }

    private (Buffer Buf, ShaderResourceView Srv, UnorderedAccessView Uav) CreateMergedBufferPair<T>(int count) where T : unmanaged
    {
        var buf = _gpu.CreateRWStructuredBuffer<T>(count, out var srv, out var uav);
        return (buf, srv, uav);
    }

    private void ResizeMergedCapacityBuffers(int newCap)
    {
        _mergedSpanSrv.Dispose();
        _mergedSpanUav.Dispose();
        _mergedSpanBuffer.Dispose();
        _mergedSpanStaging.Dispose();

        _compactSpanSrv.Dispose();
        _compactSpanUav.Dispose();
        _compactSpanBuffer.Dispose();
        _compactSpanStaging.Dispose();

        _compactAreaSrv.Dispose();
        _compactAreaUav.Dispose();
        _compactAreaBuffer.Dispose();
        _compactAreaStaging.Dispose();

        _compactSrcIdxSrv.Dispose();
        _compactSrcIdxUav.Dispose();
        _compactSrcIdxBuffer.Dispose();

        _erodeTmpASrv.Dispose();
        _erodeTmpAUav.Dispose();
        _erodeTmpABuffer.Dispose();

        _erodeTmpBSrv.Dispose();
        _erodeTmpBUav.Dispose();
        _erodeTmpBBuffer.Dispose();

        _compactMetricsUav.Dispose();
        _compactMetricsBuffer.Dispose();
        _compactMetricsStaging.Dispose();

        _solidMinMaxUav.Dispose();
        _solidMinMaxBuffer.Dispose();
        _solidMinMaxStaging.Dispose();

        _mergedCapacity = newCap;

        (_mergedSpanBuffer, _mergedSpanSrv, _mergedSpanUav) = CreateMergedBufferPair<GpuMergedSpan>(_mergedCapacity);
        _mergedSpanStaging = _gpu.CreateStagingBuffer(_mergedCapacity * Unsafe.SizeOf<GpuMergedSpan>());

        (_compactSpanBuffer, _compactSpanSrv, _compactSpanUav) = CreateMergedBufferPair<GpuCompactSpan>(_mergedCapacity);
        _compactSpanStaging = _gpu.CreateStagingBuffer(_mergedCapacity * Unsafe.SizeOf<GpuCompactSpan>());

        _compactAreaBuffer = _gpu.CreateTypedUIntBuffer(_mergedCapacity, out _compactAreaSrv, out _compactAreaUav);
        _compactAreaStaging = _gpu.CreateStagingBuffer(_mergedCapacity * sizeof(uint));

        _compactSrcIdxBuffer = _gpu.CreateTypedUIntBuffer(_mergedCapacity, out _compactSrcIdxSrv, out _compactSrcIdxUav);
        _erodeTmpABuffer = _gpu.CreateTypedUIntBuffer(_mergedCapacity, out _erodeTmpASrv, out _erodeTmpAUav);
        _erodeTmpBBuffer = _gpu.CreateTypedUIntBuffer(_mergedCapacity, out _erodeTmpBSrv, out _erodeTmpBUav);

        _compactMetricsBuffer = _gpu.CreateRWStructuredBuffer<GpuCompactMetrics>(_mergedCapacity, out _, out _compactMetricsUav);
        _compactMetricsStaging = _gpu.CreateStagingBuffer(_mergedCapacity * Unsafe.SizeOf<GpuCompactMetrics>());

        _solidMinMaxBuffer = _gpu.CreateTypedUIntBuffer(_mergedCapacity, out _, out _solidMinMaxUav);
        _solidMinMaxStaging = _gpu.CreateStagingBuffer(_mergedCapacity * sizeof(uint));
    }

    internal static int ComputeEsdf3DStride(int rawNx, float voxelSize3D)
    {
        if (voxelSize3D <= 0f || rawNx <= 0)
            return 1;
        for (int cand = 4; cand >= 2; cand >>= 1)
        {
            if (voxelSize3D * cand <= 1.25f && (rawNx % cand) == 0)
                return cand;
        }
        return 1;
    }

    internal static void ComputeEsdf3DSlabBounds(int minSolidY, int maxSolidY, int ny, float dsVoxelSize, out int slabMinY, out int slabY)
    {
        int padBelow = Math.Max(4, (int)MathF.Ceiling(8f / dsVoxelSize));
        int padAbove = Math.Max(8, (int)MathF.Ceiling(24f / dsVoxelSize));
        slabMinY = Math.Max(0, minSolidY - padBelow);
        int slabMaxY = Math.Min(ny - 1, maxSolidY + padAbove);
        slabY = ((slabMaxY - slabMinY + 1 + 3) / 4) * 4;
        slabY = Math.Min(ny - slabMinY, Math.Max(4, slabY));
        if ((slabY & 3) != 0)
        {
            slabMinY = Math.Max(0, slabMinY - (4 - (slabY & 3)));
            slabY = Math.Min(ny - slabMinY, (slabY + 3) & ~3);
        }
    }

    private Buffer CreateDynamicInstanceBuffer(int capacity)
    {
        return new Buffer(_gpu.Device, new BufferDescription
        {
            SizeInBytes = capacity * Marshal.SizeOf<InstanceData>(),
            Usage = ResourceUsage.Dynamic,
            BindFlags = BindFlags.VertexBuffer,
            CpuAccessFlags = CpuAccessFlags.Write,
        });
    }

    public bool SceneHasOverlap(Vector3 bmin, Vector3 bmax)
    {
        foreach (var batch in _batches)
        {
            foreach (var inst in batch.Mesh.Instances)
            {
                if (inst.WorldBounds.Max.X > bmin.X && inst.WorldBounds.Min.X < bmax.X &&
                    inst.WorldBounds.Max.Z > bmin.Z && inst.WorldBounds.Min.Z < bmax.Z)
                    return true;
            }
        }
        return false;
    }

    public bool RasterizeTile(
        RcHeightfield shf,
        float walkableNormalThreshold,
        int walkableClimbVoxels,
        int minSpanGap,
        bool fillInteriors,
        Voxelizer? vox,
        out GpuSurfaceField? surfaceField)
    {
        surfaceField = null;
        var bmin = shf.bmin.RecastToSystem();
        var bmax = shf.bmax.RecastToSystem();
        var filtering = fillInteriors ? NavmeshSettings.Filter.Interiors : NavmeshSettings.Filter.None;

        if (!RasterizeTileRaw(-1, -1, bmin, bmax, shf.cs, shf.ch, shf.borderSize, walkableNormalThreshold,
            walkableClimbVoxels, minSpanGap, filtering, vox != null, out var data) || data == null)
        {
            return false;
        }

        using (data)
        {
            PopulateHeightfield(shf, data);
            if (vox != null && data.VoxelWords != null)
                vox.Words = data.VoxelWords;
            surfaceField = BuildSurfaceField(data);
            return true;
        }
    }

    internal bool RasterizeTileRaw(
        int tileX,
        int tileZ,
        Vector3 bmin,
        Vector3 bmax,
        float cellSize,
        float cellHeight,
        int borderSize,
        float walkableNormalThreshold,
        int walkableClimbVoxels,
        int walkableHeightVoxels,
        NavmeshSettings.Filter filtering,
        bool buildVolume,
        out GpuTileData? tileData,
        bool poolVoxelWords = false,
        bool buildGpuCompact = false,
        int erosionRadius = 0,
        bool buildEsdf2D = false,
        bool buildEsdf3D = false,
        float tileWidthWorld = 0f,
        float voxelSize3D = 0f)
    {
        tileData = null;
        if (_disposed)
            return false;

        int maxY = (int)((bmax.Y - bmin.Y) / cellHeight);
        bool fillInteriors = filtering.HasFlag(NavmeshSettings.Filter.Interiors);

        lock (_gpu.SyncRoot)
        {
            if (_disposed || _gpu.IsDisposed)
                return false;

            return RasterizeTileLocked(
                tileX, tileZ, bmin, bmax, cellSize, cellHeight, maxY, borderSize,
                walkableNormalThreshold, walkableClimbVoxels, walkableHeightVoxels,
                filtering, fillInteriors, buildVolume, poolVoxelWords,
                buildGpuCompact, erosionRadius, buildEsdf2D, buildEsdf3D, tileWidthWorld, voxelSize3D,
                out tileData);
        }
    }

    internal static void PopulateHeightfield(RcHeightfield shf, GpuTileData data)
    {
        int numCells = data.Width * data.Height;
        for (int cellIdx = 0; cellIdx < numCells; ++cellIdx)
        {
            uint packed = data.CellRanges[cellIdx];
            int count = (int)(packed & 0xFFu);
            if (count == 0)
                continue;

            int offset = (int)(packed >> 8);
            uint prevSpan = 0;
            for (int i = 0; i < count; ++i)
            {
                ref readonly var ms = ref data.MergedSpans[offset + i];
                uint spanIdx = shf.spanPool.Alloc();
                shf.Span(spanIdx) = new RcSpan
                {
                    smin = ms.Smin,
                    smax = ms.Smax,
                    area = (int)ms.Area,
                    next = 0,
                };

                if (prevSpan == 0)
                    shf.spans[cellIdx] = spanIdx;
                else
                    shf.Span(prevSpan).next = spanIdx;
                prevSpan = spanIdx;
            }
        }
    }

    internal static GpuSurfaceField BuildSurfaceField(GpuTileData data)
    {
        int numCells = data.Width * data.Height;
        var cellRangesCopy = new uint[numCells];
        Array.Copy(data.CellRanges, cellRangesCopy, numCells);

        int totalMerged = data.MergedSpanCount;
        var semantics = totalMerged > 0
            ? new GpuSurfaceField.SpanSemantics[totalMerged]
            : [];

        for (int i = 0; i < totalMerged; ++i)
            semantics[i] = UnpackSemantics(in data.MergedSpans[i]);

        return new GpuSurfaceField(data.Width, data.Height, data.CellSize, data.CellHeight, data.BMin.Y, cellRangesCopy, semantics);
    }

    private unsafe bool RasterizeTileLocked(
        int tileX,
        int tileZ,
        Vector3 bmin,
        Vector3 bmax,
        float cellSize,
        float cellHeight,
        int maxY,
        int borderSize,
        float walkableNormalThreshold,
        int walkableClimbVoxels,
        int walkableHeightVoxels,
        NavmeshSettings.Filter filtering,
        bool fillInteriors,
        bool buildVolume,
        bool poolVoxelWords,
        bool buildGpuCompact,
        int erosionRadius,
        bool buildEsdf2D,
        bool buildEsdf3D,
        float tileWidthWorld,
        float voxelSize3D,
        out GpuTileData? tileData)
    {
        tileData = null;

        List<TileDrawEntry>? visibleDraws = null;
        InstanceData[]? uploadSrcArray = null;
        int totalVisibleInsts = 0;

        if (_tileBuckets != null && (uint)tileX < (uint)_numTilesX && (uint)tileZ < (uint)_numTilesZ)
        {
            var bucket = _tileBuckets[tileZ * _numTilesX + tileX];
            if (bucket != null)
            {
                visibleDraws = bucket.Draws;
                uploadSrcArray = bucket.Instances;
                totalVisibleInsts = bucket.Instances.Length;
            }
        }
        else
        {
            visibleDraws = new List<TileDrawEntry>(64);
            for (int bIdx = 0; bIdx < _batches.Count; ++bIdx)
            {
                var batch = _batches[bIdx];
                int firstInst = totalVisibleInsts;
                foreach (var inst in batch.Mesh.Instances)
                {
                    if (inst.WorldBounds.Max.X <= bmin.X || inst.WorldBounds.Max.Z <= bmin.Z ||
                        inst.WorldBounds.Min.X >= bmax.X || inst.WorldBounds.Min.Z >= bmax.Z)
                        continue;

                    if (totalVisibleInsts >= _instanceScratch.Length)
                        Array.Resize(ref _instanceScratch, _instanceScratch.Length * 2);

                    var w = inst.WorldTransform;
                    _instanceScratch[totalVisibleInsts++] = new InstanceData
                    {
                        WorldColX = new(w.M11, w.M21, w.M31, w.M41),
                        WorldColY = new(w.M12, w.M22, w.M32, w.M42),
                        WorldColZ = new(w.M13, w.M23, w.M33, w.M43),
                        ForceSetFlags = (uint)inst.ForceSetPrimFlags,
                        ForceClearFlags = (uint)inst.ForceClearPrimFlags,
                    };
                }

                int instCount = totalVisibleInsts - firstInst;
                if (instCount > 0)
                    visibleDraws.Add(new TileDrawEntry(bIdx, firstInst, instCount));
            }
            uploadSrcArray = _instanceScratch;
        }

        int numCells = _width * _height;
        if (totalVisibleInsts == 0 || visibleDraws == null || uploadSrcArray == null)
        {
            var uintPool = BuildArrayPools.Get<uint>();
            var emptyRanges = uintPool.Rent(numCells);
            Array.Clear(emptyRanges, 0, numCells);
            uint[]? emptyCompactRanges = null;
            if (buildGpuCompact)
            {
                emptyCompactRanges = uintPool.Rent(numCells);
                Array.Clear(emptyCompactRanges, 0, numCells);
            }
            tileData = new GpuTileData(
                _width, _height, borderSize, maxY, bmin, bmax, cellSize, cellHeight,
                emptyRanges, uintPool, [], 0, null, null, true,
                hasGpuCompact: buildGpuCompact,
                erosionApplied: buildGpuCompact,
                compactCellRanges: emptyCompactRanges,
                compactRangesPool: buildGpuCompact ? uintPool : null,
                compactSpans: buildGpuCompact ? [] : null,
                compactSpanCount: 0,
                compactAreas: buildGpuCompact ? [] : null,
                compactMetrics: buildGpuCompact ? [] : null,
                solidMinMax: buildGpuCompact ? [] : null);
            return true;
        }

        if (totalVisibleInsts > _instanceCapacity)
        {
            _instanceBuffer.Dispose();
            _instanceCapacity = Math.Max(_instanceCapacity * 2, totalVisibleInsts);
            _instanceBuffer = CreateDynamicInstanceBuffer(_instanceCapacity);
        }

        var mapBox = _gpu.Context.MapSubresource(_instanceBuffer, 0, MapMode.WriteDiscard, SharpDX.Direct3D11.MapFlags.None);
        try
        {
            fixed (InstanceData* src = uploadSrcArray)
                System.Buffer.MemoryCopy(src, (void*)mapBox.DataPointer, _instanceCapacity * sizeof(InstanceData), totalVisibleInsts * sizeof(InstanceData));
        }
        finally
        {
            _gpu.Context.UnmapSubresource(_instanceBuffer, 0);
        }

        bool needVolume = _hasVolume && buildVolume && _voxelBitsUav != null && _voxelBitsBuffer != null && _voxelBitsStaging != null;
        uint filterBits = (uint)(filtering & (NavmeshSettings.Filter.LowHangingObstacles | NavmeshSettings.Filter.LedgeSpans | NavmeshSettings.Filter.WalkableLowHeightSpans));

        bool runCompact = buildGpuCompact && FastRecast.DirectSpanLayoutOk;
        bool runEsdf2D = runCompact && buildEsdf2D && tileWidthWorld > 0f;
        float esdf2DTexelSize = tileWidthWorld > 0f ? tileWidthWorld / GpuJumpFlood.Grid2DRes : 0.5f;
        int esdf2DRadius = runEsdf2D ? (int)MathF.Ceiling(GpuJumpFlood.MaxDist2D / esdf2DTexelSize) : 0;

        float effVoxSize3D = voxelSize3D > 0f ? voxelSize3D : (_tileWidthWorld > 0f && _voxNumX > 0 ? _tileWidthWorld / _voxNumX : 0f);
        float dsVoxSize3D = effVoxSize3D * Math.Max(1, _esdf3DStride);
        int esdf3DRadius = dsVoxSize3D > 0f ? (int)MathF.Ceiling(GpuJumpFlood.MaxDist3D / dsVoxSize3D) : 0;
        bool runEsdf3D = runCompact && buildEsdf3D && needVolume && _csEsdf3DPassY != null && _esdf3DTmpABuffer != null && _esdf3DOutBuffer != null
            && effVoxSize3D > 0f && _voxNumX > 0 && ComputeEsdf3DStride(_voxNumX, effVoxSize3D) == _esdf3DStride && esdf3DRadius <= 64 && _esdf3DNx <= 64;

        Span<uint> counters = stackalloc uint[4];
        Span<uint> esdfMeta = stackalloc uint[4];
        for (int attempt = 0; attempt < 2; ++attempt)
        {
            var ctx = _gpu.Context;
            ctx.ClearState();

            _gpu.UpdateConstantBuffer(_cbTile, new TileConstants
            {
                BMin = bmin,
                CellSize = cellSize,
                BMax = bmax,
                CellHeight = cellHeight,
                InvCellSize = 1.0f / cellSize,
                InvCellHeight = 1.0f / cellHeight,
                WalkableNormalY = walkableNormalThreshold,
                HasVolume = needVolume ? 1u : 0u,
                Width = (uint)_width,
                Height = (uint)_height,
                MaxY = (uint)maxY,
                BorderSize = (uint)borderSize,
                MinSpanGap = (uint)walkableHeightVoxels,
                WalkableClimb = (uint)walkableClimbVoxels,
                MaxNodes = (uint)_nodeCapacity,
                MaxMergedSpans = (uint)_mergedCapacity,
                VoxNumX = (uint)_voxNumX,
                VoxNumY = (uint)_voxNumY,
                VoxNumZ = (uint)_voxNumZ,
                FillInteriors = fillInteriors ? 1u : 0u,
                FilterFlags = filterBits,
                WalkableHeight = (uint)walkableHeightVoxels,
                ErosionRadius = (uint)Math.Max(0, erosionRadius),
                BuildGpuCompact = runCompact ? 1u : 0u,
                BuildEsdf2D = runEsdf2D ? 1u : 0u,
                BuildEsdf3D = runEsdf3D ? 1u : 0u,
                Esdf2DTexelSize = esdf2DTexelSize,
                Esdf2DMaxDist = GpuJumpFlood.MaxDist2D,
                Esdf2DRadius = (uint)esdf2DRadius,
                Esdf3DVoxelSize = dsVoxSize3D,
                Esdf3DMaxDist = GpuJumpFlood.MaxDist3D,
                Esdf3DStride = (uint)_esdf3DStride,
                Esdf3DRadius = (uint)esdf3DRadius,
                Esdf3DNx = (uint)_esdf3DNx,
                Esdf3DNy = (uint)_esdf3DNy,
            });

            ctx.ClearUnorderedAccessView(_headUav, new RawInt4(-1, -1, -1, -1));
            ctx.ClearUnorderedAccessView(_counterUav, new RawInt4(0, 0, 0, 0));
            ctx.ClearUnorderedAccessView(_cellRangeUav, new RawInt4(0, 0, 0, 0));
            if (runCompact)
            {
                ctx.ClearUnorderedAccessView(_compactCellRangeUav, new RawInt4(0, 0, 0, 0));
                if (runEsdf2D || runEsdf3D)
                    ctx.ClearUnorderedAccessView(_esdfMetaUav, new RawInt4(0, 0, 0, 0));
            }
            if (needVolume)
                ctx.ClearUnorderedAccessView(_voxelBitsUav!, new RawInt4(0, 0, 0, 0));

            // 1. Orthographic PPLL Rasterization Pass (1 draw call per visible mesh)
            ctx.InputAssembler.PrimitiveTopology = PrimitiveTopology.TriangleList;
            ctx.InputAssembler.InputLayout = _inputLayout;
            ctx.InputAssembler.SetVertexBuffers(0,
                new VertexBufferBinding(_vertexBuffer, sizeof(Vector3), 0),
                new VertexBufferBinding(_instanceBuffer, sizeof(InstanceData), 0));
            ctx.InputAssembler.SetIndexBuffer(_indexBuffer, Format.R32_UInt, 0);

            ctx.VertexShader.Set(_vs);
            ctx.VertexShader.SetConstantBuffer(0, _cbTile);
            ctx.VertexShader.SetConstantBuffer(1, _cbDraw);

            ctx.GeometryShader.Set(_gs);
            ctx.GeometryShader.SetConstantBuffer(0, _cbTile);
            ctx.GeometryShader.SetConstantBuffer(1, _cbDraw);
            ctx.GeometryShader.SetShaderResource(0, _primFlagsSrv);

            ctx.Rasterizer.State = _rasterState;
            ctx.Rasterizer.SetViewport(0, 0, _width, _height);

            ctx.PixelShader.Set(_ps);
            ctx.PixelShader.SetConstantBuffer(0, _cbTile);

            ctx.OutputMerger.SetDepthStencilState(_depthState);
            ctx.OutputMerger.SetBlendState(_blendState);
            ctx.OutputMerger.SetTargets((DepthStencilView?)null, _dummyRtv, 1, [_headUav, _nodeUav, _counterUav]);

            uint batchOrdinal = 1u;
            foreach (var draw in visibleDraws)
            {
                var batch = _batches[draw.BatchIndex];
                _gpu.UpdateConstantBuffer(_cbDraw, new DrawConstants
                {
                    PrimFlagsOffset = (uint)batch.PrimFlagsOffset,
                    MeshBatchTag = batchOrdinal++,
                });
                ctx.DrawIndexedInstanced(batch.IndexCount, draw.InstCount, batch.FirstIndex, batch.FirstVertex, draw.FirstInst);
            }

            ctx.OutputMerger.ResetTargets();
            ctx.GeometryShader.Set(null);
            ctx.PixelShader.Set(null);

            // 2. GPU Compute Span Merge + LowHanging/WalkableLowHeight Filters + Volume Bit-Packing
            ctx.ComputeShader.Set(_csMerge);
            ctx.ComputeShader.SetConstantBuffer(0, _cbTile);
            ctx.ComputeShader.SetShaderResources(0, [_headSrv, _nodeSrv]);
            ctx.ComputeShader.SetUnorderedAccessViews(0, [_cellRangeUav, _mergedSpanUav, _counterUav, _voxelBitsUav]);

            int groupsX = (_width + 7) / 8;
            int groupsY = (_height + 7) / 8;
            ctx.Dispatch(groupsX, groupsY, 1);

            ctx.ComputeShader.SetUnorderedAccessViews(0, [null, null, null, null]);
            ctx.ComputeShader.SetShaderResources(0, [null, null]);

            // 3. Optional GPU Ledge Span Filter Pass
            if ((filterBits & 2u) != 0u)
            {
                ctx.ComputeShader.Set(_csFilterLedges);
                ctx.ComputeShader.SetConstantBuffer(0, _cbTile);
                ctx.ComputeShader.SetShaderResources(0, [_cellRangeSrv, _counterSrv]);
                ctx.ComputeShader.SetUnorderedAccessView(0, _mergedSpanUav);
                ctx.Dispatch(groupsX, groupsY, 1);
                ctx.ComputeShader.SetUnorderedAccessView(0, null);
                ctx.ComputeShader.SetShaderResources(0, [null, null]);
            }

            // 4. GPU CompactHeightfield Build, Neighbor Link, Walkable Erosion, Surface Metrics & ESDF
            if (runCompact)
            {
                // 4a. Row-major prefix sum + Build Compact spans + SolidMinMax
                ctx.ComputeShader.Set(_csCompactRowScan);
                ctx.ComputeShader.SetConstantBuffer(0, _cbTile);
                ctx.ComputeShader.SetShaderResources(0, [_cellRangeSrv, _mergedSpanSrv, _counterSrv]);
                ctx.ComputeShader.SetUnorderedAccessViews(0, [_compactCellRangeUav, _solidMinMaxUav, _rowTotalsUav]);
                ctx.Dispatch(_height, 1, 1);
                ctx.ComputeShader.SetUnorderedAccessViews(0, [null, null, null]);
                ctx.ComputeShader.SetShaderResources(0, [null, null, null]);

                ctx.ComputeShader.Set(_csCompactRowOffsets);
                ctx.ComputeShader.SetConstantBuffer(0, _cbTile);
                ctx.ComputeShader.SetShaderResources(0, [_rowTotalsSrv]);
                ctx.ComputeShader.SetUnorderedAccessViews(0, [_rowOffsetsUav, _counterUav]);
                ctx.Dispatch(1, 1, 1);
                ctx.ComputeShader.SetUnorderedAccessViews(0, [null, null]);
                ctx.ComputeShader.SetShaderResources(0, [null]);

                ctx.ComputeShader.Set(_csBuildCompact);
                ctx.ComputeShader.SetConstantBuffer(0, _cbTile);
                ctx.ComputeShader.SetShaderResources(0, [_cellRangeSrv, _mergedSpanSrv, _rowOffsetsSrv, _counterSrv]);
                ctx.ComputeShader.SetUnorderedAccessViews(0, [_compactCellRangeUav, _compactSpanUav, _compactAreaUav, _compactSrcIdxUav]);
                ctx.Dispatch(groupsX, groupsY, 1);
                ctx.ComputeShader.SetUnorderedAccessViews(0, [null, null, null, null]);
                ctx.ComputeShader.SetShaderResources(0, [null, null, null, null]);

                // 4b. Link Compact Neighbor Connections
                ctx.ComputeShader.Set(_csLinkCompact);
                ctx.ComputeShader.SetConstantBuffer(0, _cbTile);
                ctx.ComputeShader.SetShaderResources(0, [_compactCellRangeSrv]);
                ctx.ComputeShader.SetUnorderedAccessViews(0, [_compactSpanUav, _counterUav]);
                ctx.Dispatch(groupsX, groupsY, 1);
                ctx.ComputeShader.SetUnorderedAccessViews(0, [null, null]);
                ctx.ComputeShader.SetShaderResources(0, [null]);

                // 4c. Walkable Area Erosion (ping-pong)
                if (erosionRadius > 0)
                {
                    ctx.ComputeShader.Set(_csErodeInit);
                    ctx.ComputeShader.SetConstantBuffer(0, _cbTile);
                    ctx.ComputeShader.SetShaderResources(0, [_compactCellRangeSrv, _compactSpanSrv, _compactAreaSrv, _counterSrv]);
                    ctx.ComputeShader.SetUnorderedAccessView(0, _erodeTmpAUav);
                    ctx.Dispatch(groupsX, groupsY, 1);
                    ctx.ComputeShader.SetUnorderedAccessView(0, null);
                    ctx.ComputeShader.SetShaderResources(0, [null, null, null, null]);

                    bool aIsSrc = true;
                    ctx.ComputeShader.Set(_csErodeStep);
                    ctx.ComputeShader.SetConstantBuffer(0, _cbTile);
                    for (int pass = 0; pass < erosionRadius; ++pass)
                    {
                        ctx.ComputeShader.SetShaderResources(0, [_compactCellRangeSrv, _compactSpanSrv, aIsSrc ? _erodeTmpASrv : _erodeTmpBSrv, _counterSrv]);
                        ctx.ComputeShader.SetUnorderedAccessView(0, aIsSrc ? _erodeTmpBUav : _erodeTmpAUav);
                        ctx.Dispatch(groupsX, groupsY, 1);
                        ctx.ComputeShader.SetUnorderedAccessView(0, null);
                        ctx.ComputeShader.SetShaderResources(0, [null, null, null, null]);
                        aIsSrc = !aIsSrc;
                    }

                    ctx.ComputeShader.Set(_csErodeApply);
                    ctx.ComputeShader.SetConstantBuffer(0, _cbTile);
                    ctx.ComputeShader.SetShaderResources(0, [_compactCellRangeSrv, aIsSrc ? _erodeTmpASrv : _erodeTmpBSrv, _counterSrv]);
                    ctx.ComputeShader.SetUnorderedAccessView(0, _compactAreaUav);
                    ctx.Dispatch(groupsX, groupsY, 1);
                    ctx.ComputeShader.SetUnorderedAccessView(0, null);
                    ctx.ComputeShader.SetShaderResources(0, [null, null, null]);
                }

                // 4d. Per-Span Terrain Metrics + 2-Pass Curb Dilation (reuses _erodeTmpA/_erodeTmpB as float scratch)
                ctx.ComputeShader.Set(_csTerrainMetrics);
                ctx.ComputeShader.SetConstantBuffer(0, _cbTile);
                ctx.ComputeShader.SetShaderResources(0, [_compactCellRangeSrv, _compactSpanSrv, _compactAreaSrv, _compactSrcIdxSrv, _mergedSpanSrv, _counterSrv]);
                ctx.ComputeShader.SetUnorderedAccessViews(0, [_compactMetricsUav, _erodeTmpAUav]);
                ctx.Dispatch(groupsX, groupsY, 1);
                ctx.ComputeShader.SetUnorderedAccessViews(0, [null, null]);
                ctx.ComputeShader.SetShaderResources(0, [null, null, null, null, null, null]);

                ctx.ComputeShader.Set(_csDilateCurbPass1);
                ctx.ComputeShader.SetConstantBuffer(0, _cbTile);
                ctx.ComputeShader.SetShaderResources(0, [_compactCellRangeSrv, _compactSpanSrv, _compactAreaSrv, _erodeTmpASrv, _counterSrv]);
                ctx.ComputeShader.SetUnorderedAccessView(0, _erodeTmpBUav);
                ctx.Dispatch(groupsX, groupsY, 1);
                ctx.ComputeShader.SetUnorderedAccessView(0, null);
                ctx.ComputeShader.SetShaderResources(0, [null, null, null, null, null]);

                ctx.ComputeShader.Set(_csDilateCurbPass2);
                ctx.ComputeShader.SetConstantBuffer(0, _cbTile);
                ctx.ComputeShader.SetShaderResources(0, [_compactCellRangeSrv, _compactSpanSrv, _compactAreaSrv, _erodeTmpBSrv, _counterSrv]);
                ctx.ComputeShader.SetUnorderedAccessView(0, _compactMetricsUav);
                ctx.Dispatch(groupsX, groupsY, 1);
                ctx.ComputeShader.SetUnorderedAccessView(0, null);
                ctx.ComputeShader.SetShaderResources(0, [null, null, null, null, null]);

                // 4e. Exact Separable 2D ESDF
                if (runEsdf2D)
                {
                    ctx.ComputeShader.Set(_csEsdf2DSeed);
                    ctx.ComputeShader.SetConstantBuffer(0, _cbTile);
                    ctx.ComputeShader.SetShaderResources(0, [_compactCellRangeSrv, _compactSpanSrv, _compactAreaSrv, _counterSrv]);
                    ctx.ComputeShader.SetUnorderedAccessViews(0, [_esdf2DTmpUav, _esdfMetaUav]);
                    int esdfGroups = (GpuJumpFlood.Grid2DRes + 7) / 8;
                    ctx.Dispatch(esdfGroups, esdfGroups, 1);
                    ctx.ComputeShader.SetUnorderedAccessViews(0, [null, null]);
                    ctx.ComputeShader.SetShaderResources(0, [null, null, null, null]);

                    ctx.ComputeShader.Set(_csEsdf2DPassZ);
                    ctx.ComputeShader.SetConstantBuffer(0, _cbTile);
                    ctx.ComputeShader.SetShaderResources(0, [_esdfMetaSrv, _counterSrv]);
                    ctx.ComputeShader.SetUnorderedAccessView(0, _esdf2DTmpUav);
                    ctx.Dispatch(GpuJumpFlood.Grid2DRes, 1, 1);
                    ctx.ComputeShader.SetUnorderedAccessView(0, null);
                    ctx.ComputeShader.SetShaderResources(0, [null, null]);

                    ctx.ComputeShader.Set(_csEsdf2DPassX);
                    ctx.ComputeShader.SetConstantBuffer(0, _cbTile);
                    ctx.ComputeShader.SetShaderResources(0, [_esdf2DTmpSrv, _esdfMetaSrv, _counterSrv]);
                    ctx.ComputeShader.SetUnorderedAccessView(0, _esdf2DOutUav);
                    ctx.Dispatch(GpuJumpFlood.Grid2DRes, 1, 1);
                    ctx.ComputeShader.SetUnorderedAccessView(0, null);
                    ctx.ComputeShader.SetShaderResources(0, [null, null, null]);
                }

                // 4f. Exact Separable 3D ESDF
                if (runEsdf3D)
                {
                    ctx.ComputeShader.Set(_csEsdf3DBounds!);
                    ctx.ComputeShader.SetConstantBuffer(0, _cbTile);
                    ctx.ComputeShader.SetShaderResources(0, [_voxelBitsSrv, _counterSrv]);
                    ctx.ComputeShader.SetUnorderedAccessView(0, _esdfMetaUav);
                    ctx.Dispatch((_voxelWordCount + 63) / 64, 1, 1);
                    ctx.ComputeShader.SetUnorderedAccessView(0, null);
                    ctx.ComputeShader.SetShaderResources(0, [null, null]);

                    ctx.ComputeShader.Set(_csEsdf3DPassX!);
                    ctx.ComputeShader.SetConstantBuffer(0, _cbTile);
                    ctx.ComputeShader.SetShaderResources(0, [_voxelBitsSrv, _esdfMetaSrv, _counterSrv]);
                    ctx.ComputeShader.SetUnorderedAccessView(0, _esdf3DTmpAUav);
                    ctx.Dispatch(_esdf3DNx, _esdf3DNy, 1);
                    ctx.ComputeShader.SetUnorderedAccessView(0, null);
                    ctx.ComputeShader.SetShaderResources(0, [null, null, null]);

                    ctx.ComputeShader.Set(_csEsdf3DPassZ!);
                    ctx.ComputeShader.SetConstantBuffer(0, _cbTile);
                    ctx.ComputeShader.SetShaderResources(0, [_esdf3DTmpASrv, _esdfMetaSrv, _counterSrv]);
                    ctx.ComputeShader.SetUnorderedAccessView(0, _esdf3DTmpBUav);
                    ctx.Dispatch(_esdf3DNx, _esdf3DNy, 1);
                    ctx.ComputeShader.SetUnorderedAccessView(0, null);
                    ctx.ComputeShader.SetShaderResources(0, [null, null, null]);

                    ctx.ComputeShader.Set(_csEsdf3DPassY!);
                    ctx.ComputeShader.SetConstantBuffer(0, _cbTile);
                    ctx.ComputeShader.SetShaderResources(0, [_esdf3DTmpBSrv, _esdfMetaSrv, _counterSrv]);
                    ctx.ComputeShader.SetUnorderedAccessView(0, _esdf3DOutUav);
                    ctx.Dispatch(_esdf3DNx, _esdf3DNx, (_esdf3DNy + 63) / 64);
                    ctx.ComputeShader.SetUnorderedAccessView(0, null);
                    ctx.ComputeShader.SetShaderResources(0, [null, null, null]);
                }
            }

            // Enqueue all copies (with speculative prefixes) before mapping _counterStaging so GPU executes everything in ONE sync!
            int specSpans = Math.Min(_speculativeCopySpans, _mergedCapacity);
            int specCompact = Math.Min(_speculativeCopyCompactSpans, _mergedCapacity);
            int specEsdf3DBytes = Math.Min(_speculativeCopyEsdf3DBytes, _esdf3DMaxVoxels);
            if ((specEsdf3DBytes & 3) != 0)
                specEsdf3DBytes = Math.Min(_esdf3DMaxVoxels, (specEsdf3DBytes + 3) & ~3);

            ctx.CopySubresourceRegion(_counterBuffer, 0, new ResourceRegion(0, 0, 0, 4 * sizeof(uint), 1, 1), _counterStaging, 0);
            ctx.CopySubresourceRegion(_cellRangeBuffer, 0, new ResourceRegion(0, 0, 0, numCells * sizeof(uint), 1, 1), _cellRangeStaging, 0);
            if (needVolume)
                ctx.CopySubresourceRegion(_voxelBitsBuffer!, 0, new ResourceRegion(0, 0, 0, _voxelWordCount * sizeof(uint), 1, 1), _voxelBitsStaging!, 0);

            if (runCompact)
            {
                ctx.CopySubresourceRegion(_compactCellRangeBuffer, 0, new ResourceRegion(0, 0, 0, numCells * sizeof(uint), 1, 1), _compactCellRangeStaging, 0);
                if (specCompact > 0)
                {
                    ctx.CopySubresourceRegion(_compactSpanBuffer, 0, new ResourceRegion(0, 0, 0, specCompact * sizeof(GpuCompactSpan), 1, 1), _compactSpanStaging, 0);
                    ctx.CopySubresourceRegion(_compactAreaBuffer, 0, new ResourceRegion(0, 0, 0, specCompact * sizeof(uint), 1, 1), _compactAreaStaging, 0);
                    ctx.CopySubresourceRegion(_compactMetricsBuffer, 0, new ResourceRegion(0, 0, 0, specCompact * sizeof(GpuCompactMetrics), 1, 1), _compactMetricsStaging, 0);
                }
                if (specSpans > 0)
                    ctx.CopySubresourceRegion(_solidMinMaxBuffer, 0, new ResourceRegion(0, 0, 0, specSpans * sizeof(uint), 1, 1), _solidMinMaxStaging, 0);
                if (runEsdf2D || runEsdf3D)
                    ctx.CopySubresourceRegion(_esdfMetaBuffer, 0, new ResourceRegion(0, 0, 0, 4 * sizeof(uint), 1, 1), _esdfMetaStaging, 0);
                if (runEsdf2D)
                    ctx.CopySubresourceRegion(_esdf2DOutBuffer, 0, new ResourceRegion(0, 0, 0, GpuJumpFlood.Grid2DRes * GpuJumpFlood.Grid2DRes, 1, 1), _esdf2DStaging, 0);
                if (runEsdf3D && specEsdf3DBytes > 0)
                    ctx.CopySubresourceRegion(_esdf3DOutBuffer!, 0, new ResourceRegion(0, 0, 0, specEsdf3DBytes, 1, 1), _esdf3DStaging!, 0);
            }
            else if (specSpans > 0)
            {
                ctx.CopySubresourceRegion(_mergedSpanBuffer, 0, new ResourceRegion(0, 0, 0, specSpans * sizeof(GpuMergedSpan), 1, 1), _mergedSpanStaging, 0);
            }

            counters.Clear();
            var counterBox = ctx.MapSubresource(_counterStaging, 0, MapMode.Read, SharpDX.Direct3D11.MapFlags.None);
            try
            {
                fixed (uint* dstPtr = counters)
                    System.Buffer.MemoryCopy((void*)counterBox.DataPointer, dstPtr, 4 * sizeof(uint), 4 * sizeof(uint));
            }
            finally
            {
                ctx.UnmapSubresource(_counterStaging, 0);
            }

            uint errFlags = counters[1];
            if ((errFlags & (2u | 16u)) != 0u)
            {
                // MAX_COL_FRAGS or MAX_LAYERS overflow; safely fall back to CPU rasterizer
                return false;
            }

            if ((errFlags & (1u | 4u | 8u)) != 0u)
            {
                if (attempt == 0)
                {
                    bool resized = false;
                    if ((errFlags & 1u) != 0u && _nodeCapacity < MaxNodeCapacity)
                    {
                        int newCap = Math.Min(MaxNodeCapacity, Math.Max(_nodeCapacity * 2, (int)counters[0] + 1024));
                        _nodeSrv.Dispose();
                        _nodeUav.Dispose();
                        _nodeBuffer.Dispose();
                        _nodeCapacity = newCap;
                        _nodeBuffer = _gpu.CreateRWStructuredBuffer<GpuFragmentNode>(_nodeCapacity, out _nodeSrv, out _nodeUav);
                        resized = true;
                    }
                    if ((errFlags & (4u | 8u)) != 0u && _mergedCapacity < MaxMergedCapacity)
                    {
                        int needed = (int)Math.Max(counters[2], counters[3]) + 1024;
                        int newCap = Math.Min(MaxMergedCapacity, Math.Max(_mergedCapacity * 2, needed));
                        ResizeMergedCapacityBuffers(newCap);
                        resized = true;
                    }
                    if (resized)
                        continue;
                }
                return false;
            }

            int totalMerged = (int)counters[2];
            int totalCompact = runCompact ? (int)counters[3] : 0;

            if (runCompact && (runEsdf2D || runEsdf3D))
            {
                esdfMeta.Clear();
                var metaBox = ctx.MapSubresource(_esdfMetaStaging, 0, MapMode.Read, SharpDX.Direct3D11.MapFlags.None);
                try
                {
                    fixed (uint* dstPtr = esdfMeta)
                        System.Buffer.MemoryCopy((void*)metaBox.DataPointer, dstPtr, 4 * sizeof(uint), 4 * sizeof(uint));
                }
                finally
                {
                    ctx.UnmapSubresource(_esdfMetaStaging, 0);
                }
            }

            var uintPool = BuildArrayPools.Get<uint>();
            var cellRanges = uintPool.Rent(numCells);
            uint[]? voxelWords = needVolume ? (poolVoxelWords ? uintPool.Rent(_voxelWordCount) : new uint[_voxelWordCount]) : null;

            ArrayPool<GpuMergedSpan>? spanPool = null;
            GpuMergedSpan[] mergedSpans = [];
            ArrayPool<uint>? compactRangesPool = null;
            uint[]? compactCellRanges = null;
            ArrayPool<RcCompactSpan>? compactSpansPool = null;
            RcCompactSpan[]? compactSpans = null;
            ArrayPool<int>? compactAreasPool = null;
            int[]? compactAreas = null;
            ArrayPool<GpuCompactMetrics>? compactMetricsPool = null;
            GpuCompactMetrics[]? compactMetrics = null;
            ArrayPool<uint>? solidMinMaxPool = null;
            uint[]? solidMinMax = null;

            try
            {
                var rangeBox = ctx.MapSubresource(_cellRangeStaging, 0, MapMode.Read, SharpDX.Direct3D11.MapFlags.None);
                try
                {
                    fixed (uint* dstPtr = cellRanges)
                        System.Buffer.MemoryCopy((void*)rangeBox.DataPointer, dstPtr, numCells * sizeof(uint), numCells * sizeof(uint));
                }
                finally
                {
                    ctx.UnmapSubresource(_cellRangeStaging, 0);
                }

                TileEsdf2D? esdf2D = null;
                TileEsdf3D? esdf3D = null;

                if (runCompact)
                {
                    compactRangesPool = uintPool;
                    compactCellRanges = uintPool.Rent(numCells);
                    var cRangeBox = ctx.MapSubresource(_compactCellRangeStaging, 0, MapMode.Read, SharpDX.Direct3D11.MapFlags.None);
                    try
                    {
                        fixed (uint* dstPtr = compactCellRanges)
                            System.Buffer.MemoryCopy((void*)cRangeBox.DataPointer, dstPtr, numCells * sizeof(uint), numCells * sizeof(uint));
                    }
                    finally
                    {
                        ctx.UnmapSubresource(_compactCellRangeStaging, 0);
                    }

                    if (totalMerged > 0)
                    {
                        solidMinMaxPool = uintPool;
                        solidMinMax = uintPool.Rent(totalMerged);
                        if (totalMerged > specSpans)
                        {
                            var tailRegion = new ResourceRegion(specSpans * sizeof(uint), 0, 0, totalMerged * sizeof(uint), 1, 1);
                            ctx.CopySubresourceRegion(_solidMinMaxBuffer, 0, tailRegion, _solidMinMaxStaging, 0, specSpans * sizeof(uint), 0, 0);
                            _speculativeCopySpans = Math.Min(_mergedCapacity, Math.Max(_speculativeCopySpans, totalMerged + 65536));
                        }
                        var mmBox = ctx.MapSubresource(_solidMinMaxStaging, 0, MapMode.Read, SharpDX.Direct3D11.MapFlags.None);
                        try
                        {
                            long bytes = (long)totalMerged * sizeof(uint);
                            fixed (uint* dstPtr = solidMinMax)
                                System.Buffer.MemoryCopy((void*)mmBox.DataPointer, dstPtr, bytes, bytes);
                        }
                        finally
                        {
                            ctx.UnmapSubresource(_solidMinMaxStaging, 0);
                        }
                    }
                    else
                    {
                        solidMinMax = [];
                    }

                    if (totalCompact > 0)
                    {
                        compactSpansPool = BuildArrayPools.Get<RcCompactSpan>();
                        compactSpans = compactSpansPool.Rent(totalCompact);
                        compactAreasPool = BuildArrayPools.Get<int>();
                        compactAreas = compactAreasPool.Rent(totalCompact);
                        compactMetricsPool = BuildArrayPools.Get<GpuCompactMetrics>();
                        compactMetrics = compactMetricsPool.Rent(totalCompact);

                        if (totalCompact > specCompact)
                        {
                            var csTail = new ResourceRegion(specCompact * sizeof(GpuCompactSpan), 0, 0, totalCompact * sizeof(GpuCompactSpan), 1, 1);
                            ctx.CopySubresourceRegion(_compactSpanBuffer, 0, csTail, _compactSpanStaging, 0, specCompact * sizeof(GpuCompactSpan), 0, 0);

                            var caTail = new ResourceRegion(specCompact * sizeof(uint), 0, 0, totalCompact * sizeof(uint), 1, 1);
                            ctx.CopySubresourceRegion(_compactAreaBuffer, 0, caTail, _compactAreaStaging, 0, specCompact * sizeof(uint), 0, 0);

                            var cmTail = new ResourceRegion(specCompact * sizeof(GpuCompactMetrics), 0, 0, totalCompact * sizeof(GpuCompactMetrics), 1, 1);
                            ctx.CopySubresourceRegion(_compactMetricsBuffer, 0, cmTail, _compactMetricsStaging, 0, specCompact * sizeof(GpuCompactMetrics), 0, 0);

                            _speculativeCopyCompactSpans = Math.Min(_mergedCapacity, Math.Max(_speculativeCopyCompactSpans, totalCompact + 65536));
                        }

                        var csBox = ctx.MapSubresource(_compactSpanStaging, 0, MapMode.Read, SharpDX.Direct3D11.MapFlags.None);
                        try
                        {
                            long bytes = (long)totalCompact * sizeof(GpuCompactSpan);
                            fixed (RcCompactSpan* dstPtr = compactSpans)
                                System.Buffer.MemoryCopy((void*)csBox.DataPointer, dstPtr, bytes, bytes);
                        }
                        finally
                        {
                            ctx.UnmapSubresource(_compactSpanStaging, 0);
                        }

                        var caBox = ctx.MapSubresource(_compactAreaStaging, 0, MapMode.Read, SharpDX.Direct3D11.MapFlags.None);
                        try
                        {
                            long bytes = (long)totalCompact * sizeof(int);
                            fixed (int* dstPtr = compactAreas)
                                System.Buffer.MemoryCopy((void*)caBox.DataPointer, dstPtr, bytes, bytes);
                        }
                        finally
                        {
                            ctx.UnmapSubresource(_compactAreaStaging, 0);
                        }

                        var cmBox = ctx.MapSubresource(_compactMetricsStaging, 0, MapMode.Read, SharpDX.Direct3D11.MapFlags.None);
                        try
                        {
                            long bytes = (long)totalCompact * sizeof(GpuCompactMetrics);
                            fixed (GpuCompactMetrics* dstPtr = compactMetrics)
                                System.Buffer.MemoryCopy((void*)cmBox.DataPointer, dstPtr, bytes, bytes);
                        }
                        finally
                        {
                            ctx.UnmapSubresource(_compactMetricsStaging, 0);
                        }
                    }
                    else
                    {
                        compactSpans = [];
                        compactAreas = [];
                        compactMetrics = [];
                    }

                    if (runEsdf2D && (esdfMeta[0] & 1u) != 0u)
                    {
                        int len2D = GpuJumpFlood.Grid2DRes * GpuJumpFlood.Grid2DRes;
                        var data2D = new byte[len2D];
                        if ((esdfMeta[0] & 2u) == 0u)
                        {
                            Array.Fill(data2D, (byte)255);
                        }
                        else
                        {
                            var box2D = ctx.MapSubresource(_esdf2DStaging, 0, MapMode.Read, SharpDX.Direct3D11.MapFlags.None);
                            try
                            {
                                fixed (byte* dstPtr = data2D)
                                    System.Buffer.MemoryCopy((void*)box2D.DataPointer, dstPtr, len2D, len2D);
                            }
                            finally
                            {
                                ctx.UnmapSubresource(_esdf2DStaging, 0);
                            }
                        }
                        esdf2D = new TileEsdf2D(GpuJumpFlood.Grid2DRes, GpuJumpFlood.MaxDist2D, data2D);
                    }

                    if (runEsdf3D && (esdfMeta[0] & 4u) != 0u)
                    {
                        int minSolidY = (int)(0xFFFFu - esdfMeta[1]);
                        int maxSolidY = (int)esdfMeta[2];
                        if (minSolidY <= maxSolidY)
                        {
                            ComputeEsdf3DSlabBounds(minSolidY, maxSolidY, _esdf3DNy, dsVoxSize3D, out int slabMinY, out int slabY);
                            int bytes3D = _esdf3DNx * slabY * _esdf3DNx;
                            if (bytes3D > specEsdf3DBytes)
                            {
                                int paddedBytes = Math.Min(_esdf3DMaxVoxels, (bytes3D + 3) & ~3);
                                var tailRegion = new ResourceRegion(specEsdf3DBytes, 0, 0, paddedBytes, 1, 1);
                                ctx.CopySubresourceRegion(_esdf3DOutBuffer!, 0, tailRegion, _esdf3DStaging!, 0, specEsdf3DBytes, 0, 0);
                                _speculativeCopyEsdf3DBytes = Math.Max(_speculativeCopyEsdf3DBytes, paddedBytes);
                            }

                            var data3D = new byte[bytes3D];
                            var box3D = ctx.MapSubresource(_esdf3DStaging!, 0, MapMode.Read, SharpDX.Direct3D11.MapFlags.None);
                            try
                            {
                                fixed (byte* dstPtr = data3D)
                                    System.Buffer.MemoryCopy((void*)box3D.DataPointer, dstPtr, bytes3D, bytes3D);
                            }
                            finally
                            {
                                ctx.UnmapSubresource(_esdf3DStaging!, 0);
                            }
                            esdf3D = new TileEsdf3D(_esdf3DNx, slabY, slabMinY, dsVoxSize3D, GpuJumpFlood.MaxDist3D, data3D);
                        }
                    }
                }
                else if (totalMerged > 0)
                {
                    spanPool = BuildArrayPools.Get<GpuMergedSpan>();
                    mergedSpans = spanPool.Rent(totalMerged);

                    if (totalMerged > specSpans)
                    {
                        int spanStride = sizeof(GpuMergedSpan);
                        var tailRegion = new ResourceRegion(specSpans * spanStride, 0, 0, totalMerged * spanStride, 1, 1);
                        ctx.CopySubresourceRegion(_mergedSpanBuffer, 0, tailRegion, _mergedSpanStaging, 0, specSpans * spanStride, 0, 0);
                        _speculativeCopySpans = Math.Min(_mergedCapacity, Math.Max(_speculativeCopySpans, totalMerged + 65536));
                    }

                    var spanBox = ctx.MapSubresource(_mergedSpanStaging, 0, MapMode.Read, SharpDX.Direct3D11.MapFlags.None);
                    try
                    {
                        long bytes = (long)totalMerged * sizeof(GpuMergedSpan);
                        fixed (GpuMergedSpan* dstPtr = mergedSpans)
                            System.Buffer.MemoryCopy((void*)spanBox.DataPointer, dstPtr, bytes, bytes);
                    }
                    finally
                    {
                        ctx.UnmapSubresource(_mergedSpanStaging, 0);
                    }
                }

                if (needVolume && voxelWords != null)
                {
                    var voxBox = ctx.MapSubresource(_voxelBitsStaging!, 0, MapMode.Read, SharpDX.Direct3D11.MapFlags.None);
                    try
                    {
                        fixed (uint* dstPtr = voxelWords)
                            System.Buffer.MemoryCopy((void*)voxBox.DataPointer, dstPtr, _voxelWordCount * sizeof(uint), _voxelWordCount * sizeof(uint));
                    }
                    finally
                    {
                        ctx.UnmapSubresource(_voxelBitsStaging!, 0);
                    }
                }

                tileData = new GpuTileData(
                    _width, _height, borderSize, maxY, bmin, bmax, cellSize, cellHeight,
                    cellRanges, uintPool, mergedSpans, totalMerged, spanPool, voxelWords, true,
                    hasGpuCompact: runCompact,
                    erosionApplied: runCompact,
                    compactCellRanges: compactCellRanges,
                    compactRangesPool: compactRangesPool,
                    compactSpans: compactSpans,
                    compactSpanCount: totalCompact,
                    compactSpansPool: compactSpansPool,
                    compactAreas: compactAreas,
                    compactAreasPool: compactAreasPool,
                    compactMetrics: compactMetrics,
                    compactMetricsPool: compactMetricsPool,
                    solidMinMax: solidMinMax,
                    solidMinMaxPool: solidMinMaxPool,
                    esdf2D: esdf2D,
                    esdf3D: esdf3D);
                return true;
            }
            catch
            {
                if (poolVoxelWords && voxelWords != null)
                    uintPool.Return(voxelWords);
                uintPool.Return(cellRanges);
                if (spanPool != null && mergedSpans.Length > 0)
                    spanPool.Return(mergedSpans);
                if (compactRangesPool != null && compactCellRanges != null)
                    compactRangesPool.Return(compactCellRanges);
                if (compactSpansPool != null && compactSpans != null)
                    compactSpansPool.Return(compactSpans);
                if (compactAreasPool != null && compactAreas != null)
                    compactAreasPool.Return(compactAreas);
                if (compactMetricsPool != null && compactMetrics != null)
                    compactMetricsPool.Return(compactMetrics);
                if (solidMinMaxPool != null && solidMinMax != null)
                    solidMinMaxPool.Return(solidMinMax);
                throw;
            }
        }

        return false;
    }

    internal static GpuSurfaceField.SpanSemantics UnpackSemantics(in GpuMergedSpan ms)
    {
        uint p = ms.PackedNormalAndVar;
        float nx = ((p & 0xFFu) / 255.0f) * 2.0f - 1.0f;
        float ny = (((p >> 8) & 0xFFu) / 255.0f) * 2.0f - 1.0f;
        float nz = (((p >> 16) & 0xFFu) / 255.0f) * 2.0f - 1.0f;
        float intraVar = ((p >> 24) & 0xFFu) / 255.0f;
        var n = new Vector3(nx, ny, nz);
        float len = n.Length();
        n = len > 1e-4f ? n / len : Vector3.UnitY;
        return new GpuSurfaceField.SpanSemantics(ms.Smin, ms.Smax, n, intraVar, ms.PreciseMaxY);
    }

    public void Dispose()
    {
        lock (_gpu.SyncRoot)
        {
            if (_disposed)
                return;
            _disposed = true;

            _esdf3DStaging?.Dispose();
            _esdf3DOutUav?.Dispose();
            _esdf3DOutBuffer?.Dispose();
            _esdf3DTmpBUav?.Dispose();
            _esdf3DTmpBSrv?.Dispose();
            _esdf3DTmpBBuffer?.Dispose();
            _esdf3DTmpAUav?.Dispose();
            _esdf3DTmpASrv?.Dispose();
            _esdf3DTmpABuffer?.Dispose();

            _voxelBitsStaging?.Dispose();
            _voxelBitsUav?.Dispose();
            _voxelBitsSrv?.Dispose();
            _voxelBitsBuffer?.Dispose();

            _esdf2DStaging.Dispose();
            _esdf2DOutUav.Dispose();
            _esdf2DOutBuffer.Dispose();
            _esdf2DTmpUav.Dispose();
            _esdf2DTmpSrv.Dispose();
            _esdf2DTmpBuffer.Dispose();

            _solidMinMaxStaging.Dispose();
            _solidMinMaxUav.Dispose();
            _solidMinMaxBuffer.Dispose();
            _compactMetricsStaging.Dispose();
            _compactMetricsUav.Dispose();
            _compactMetricsBuffer.Dispose();
            _erodeTmpBUav.Dispose();
            _erodeTmpBSrv.Dispose();
            _erodeTmpBBuffer.Dispose();
            _erodeTmpAUav.Dispose();
            _erodeTmpASrv.Dispose();
            _erodeTmpABuffer.Dispose();
            _compactSrcIdxUav.Dispose();
            _compactSrcIdxSrv.Dispose();
            _compactSrcIdxBuffer.Dispose();
            _compactAreaStaging.Dispose();
            _compactAreaUav.Dispose();
            _compactAreaSrv.Dispose();
            _compactAreaBuffer.Dispose();
            _compactSpanStaging.Dispose();
            _compactSpanUav.Dispose();
            _compactSpanSrv.Dispose();
            _compactSpanBuffer.Dispose();
            _rowOffsetsUav.Dispose();
            _rowOffsetsSrv.Dispose();
            _rowOffsetsBuffer.Dispose();
            _rowTotalsUav.Dispose();
            _rowTotalsSrv.Dispose();
            _rowTotalsBuffer.Dispose();
            _compactCellRangeStaging.Dispose();
            _compactCellRangeUav.Dispose();
            _compactCellRangeSrv.Dispose();
            _compactCellRangeBuffer.Dispose();

            _mergedSpanStaging.Dispose();
            _mergedSpanUav.Dispose();
            _mergedSpanSrv.Dispose();
            _mergedSpanBuffer.Dispose();
            _cellRangeStaging.Dispose();
            _cellRangeUav.Dispose();
            _cellRangeSrv.Dispose();
            _cellRangeBuffer.Dispose();
            _esdfMetaStaging.Dispose();
            _esdfMetaUav.Dispose();
            _esdfMetaSrv.Dispose();
            _esdfMetaBuffer.Dispose();
            _counterStaging.Dispose();
            _counterUav.Dispose();
            _counterSrv.Dispose();
            _counterBuffer.Dispose();
            _nodeUav.Dispose();
            _nodeSrv.Dispose();
            _nodeBuffer.Dispose();
            _headUav.Dispose();
            _headSrv.Dispose();
            _headBuffer.Dispose();
            _dummyRtv.Dispose();
            _dummyTex.Dispose();
            _cbDraw.Dispose();
            _cbTile.Dispose();
            _blendState.Dispose();
            _depthState.Dispose();
            _rasterState.Dispose();
            _inputLayout.Dispose();
            _csEsdf3DPassY?.Dispose();
            _csEsdf3DPassZ?.Dispose();
            _csEsdf3DPassX?.Dispose();
            _csEsdf3DBounds?.Dispose();
            _csEsdf2DPassX.Dispose();
            _csEsdf2DPassZ.Dispose();
            _csEsdf2DSeed.Dispose();
            _csDilateCurbPass2.Dispose();
            _csDilateCurbPass1.Dispose();
            _csTerrainMetrics.Dispose();
            _csErodeApply.Dispose();
            _csErodeStep.Dispose();
            _csErodeInit.Dispose();
            _csLinkCompact.Dispose();
            _csBuildCompact.Dispose();
            _csCompactRowOffsets.Dispose();
            _csCompactRowScan.Dispose();
            _csFilterLedges.Dispose();
            _csMerge.Dispose();
            _ps.Dispose();
            _gs.Dispose();
            _vs.Dispose();
            _instanceBuffer.Dispose();
            _primFlagsSrv.Dispose();
            _primFlagsBuffer.Dispose();
            _indexBuffer.Dispose();
            _vertexBuffer.Dispose();
        }
    }

    private const string TileConstantsHlsl = """
        cbuffer TileConstants : register(b0)
        {
            float3 cBMin;
            float cCellSize;
            float3 cBMax;
            float cCellHeight;
            float cInvCellSize;
            float cInvCellHeight;
            float cWalkableNormalY;
            uint cHasVolume;
            uint cWidth;
            uint cHeight;
            uint cMaxY;
            uint cBorderSize;
            uint cMinSpanGap;
            uint cWalkableClimb;
            uint cMaxNodes;
            uint cMaxMergedSpans;
            uint cVoxNumX;
            uint cVoxNumY;
            uint cVoxNumZ;
            uint cFillInteriors;
            uint cFilterFlags;
            uint cWalkableHeight;
            uint cErosionRadius;
            uint cBuildGpuCompact;
            uint cBuildEsdf2D;
            uint cBuildEsdf3D;
            float cEsdf2DTexelSize;
            float cEsdf2DMaxDist;
            uint cEsdf2DRadius;
            float cEsdf3DVoxelSize;
            float cEsdf3DMaxDist;
            uint cEsdf3DStride;
            uint cEsdf3DRadius;
            uint cEsdf3DNx;
            uint cEsdf3DNy;
            uint cPadExtra;
        };

        """;

    private static readonly string RasterShaderSource = TileConstantsHlsl + """
        cbuffer DrawConstants : register(b1)
        {
            uint cPrimFlagsOffset;
            uint cMeshBatchTag;
            uint cDrawPad1;
            uint cDrawPad2;
        };

        StructuredBuffer<uint> gPrimFlags : register(t0);

        struct VSIn
        {
            float3 pos : POSITION;
            float4 worldColX : WORLD0;
            float4 worldColY : WORLD1;
            float4 worldColZ : WORLD2;
            uint2 flags : FLAGS;
        };

        struct VSOut
        {
            float3 worldPos : TEXCOORD0;
            uint2 instFlags : TEXCOORD1;
            uint instTag : TEXCOORD2;
        };

        struct GSOut
        {
            float4 pos : SV_Position;
            nointerpolation float3 v0 : TEXCOORD0;
            nointerpolation float3 v1 : TEXCOORD1;
            nointerpolation float3 v2 : TEXCOORD2;
            nointerpolation float3 normal : TEXCOORD3;
            nointerpolation float2 yBounds : TEXCOORD4;
            nointerpolation uint packedFlags : TEXCOORD5;
            nointerpolation uint instTag : TEXCOORD6;
        };

        VSOut vs(VSIn input, uint instID : SV_InstanceID)
        {
            VSOut o;
            float4 lp = float4(input.pos, 1.0);
            o.worldPos = float3(
                dot(lp, input.worldColX),
                dot(lp, input.worldColY),
                dot(lp, input.worldColZ));
            o.instFlags = input.flags;
            o.instTag = (((cMeshBatchTag * 16777619u) ^ ((instID + 1u) * 2654435761u)) % 254u) + 1u;
            return o;
        }

        float4 WorldXZToClip(float2 xz)
        {
            float spanX = (float)cWidth * cCellSize;
            float spanZ = (float)cHeight * cCellSize;
            float nx = ((xz.x - cBMin.x) / spanX) * 2.0 - 1.0;
            float ny = 1.0 - ((xz.y - cBMin.z) / spanZ) * 2.0;
            return float4(nx, ny, 0.5, 1.0);
        }

        void EmitQuad(GSOut tpl, float2 p0, float2 p1, float2 p2, float2 p3, inout TriangleStream<GSOut> stream)
        {
            tpl.pos = WorldXZToClip(p0); stream.Append(tpl);
            tpl.pos = WorldXZToClip(p1); stream.Append(tpl);
            tpl.pos = WorldXZToClip(p2); stream.Append(tpl);
            tpl.pos = WorldXZToClip(p3); stream.Append(tpl);
            stream.RestartStrip();
        }

        [maxvertexcount(4)]
        void gs(triangle VSOut input[3], uint primID : SV_PrimitiveID, inout TriangleStream<GSOut> stream)
        {
            float3 w0 = input[0].worldPos;
            float3 w1 = input[1].worldPos;
            float3 w2 = input[2].worldPos;

            float triMinY = min(w0.y, min(w1.y, w2.y));
            float triMaxY = max(w0.y, max(w1.y, w2.y));
            if (triMaxY < cBMin.y || triMinY >= cBMax.y)
                return;

            float spanX = (float)cWidth * cCellSize;
            float spanZ = (float)cHeight * cCellSize;
            float triMinX = min(w0.x, min(w1.x, w2.x));
            float triMaxX = max(w0.x, max(w1.x, w2.x));
            float triMinZ = min(w0.z, min(w1.z, w2.z));
            float triMaxZ = max(w0.z, max(w1.z, w2.z));
            if (triMaxX <= cBMin.x || triMinX >= cBMin.x + spanX || triMaxZ <= cBMin.z || triMinZ >= cBMin.z + spanZ)
                return;

            float3 e12 = w1 - w0;
            float3 e13 = w2 - w0;
            float3 crossV = cross(e12, e13);
            float crossLen = length(crossV);
            if (crossLen < 1e-8)
                return;

            float3 normal = crossV / crossLen;
            uint primFlags = gPrimFlags[cPrimFlagsOffset + primID];
            uint flags = (primFlags & ~input[0].instFlags.y) | input[0].instFlags.x;

            bool realSolid = (flags & 2u) == 0u;
            bool unwalkable = ((flags & 1u) != 0u)
                || (normal.y < cWalkableNormalY)
                || (cHasVolume != 0u && (flags & 4u) != 0u && (flags & 8u) == 0u);
            uint areaId = unwalkable ? 0u : 63u;
            uint normalDown = (realSolid && normal.y < -1e-4) ? 1u : 0u;

            GSOut tpl;
            tpl.v0 = w0;
            tpl.v1 = w1;
            tpl.v2 = w2;
            tpl.normal = normal;
            tpl.yBounds = float2(triMinY, triMaxY);
            tpl.packedFlags = areaId | (realSolid ? 64u : 0u) | (normalDown ? 128u : 0u);
            tpl.instTag = input[0].instTag;

            float2 p0 = w0.xz;
            float2 p1 = w1.xz;
            float2 p2 = w2.xz;
            float pad = cCellSize * 0.75;

            float area2 = (p1.x - p0.x) * (p2.y - p0.y) - (p1.y - p0.y) * (p2.x - p0.x);
            if (abs(normal.y) < 1e-4 || abs(area2) < cCellSize * cCellSize * 1e-3)
            {
                float2 d01 = p1 - p0;
                float2 d12 = p2 - p1;
                float2 d20 = p0 - p2;
                float l01 = dot(d01, d01);
                float l12 = dot(d12, d12);
                float l20 = dot(d20, d20);

                float2 a = p0;
                float2 b = p1;
                float maxL = l01;
                if (l12 > maxL) { maxL = l12; a = p1; b = p2; }
                if (l20 > maxL) { maxL = l20; a = p2; b = p0; }

                if (maxL < 1e-10)
                {
                    EmitQuad(tpl,
                        float2(p0.x - pad, p0.y - pad),
                        float2(p0.x + pad, p0.y - pad),
                        float2(p0.x - pad, p0.y + pad),
                        float2(p0.x + pad, p0.y + pad),
                        stream);
                }
                else
                {
                    float2 dir = (b - a) / sqrt(maxL);
                    float2 perp = float2(-dir.y, dir.x);
                    EmitQuad(tpl,
                        a - dir * pad - perp * pad,
                        a - dir * pad + perp * pad,
                        b + dir * pad - perp * pad,
                        b + dir * pad + perp * pad,
                        stream);
                }
                return;
            }

            float2 q0 = p0;
            float2 q1 = area2 >= 0.0 ? p1 : p2;
            float2 q2 = area2 >= 0.0 ? p2 : p1;

            float2 se0 = q1 - q0;
            float2 se1 = q2 - q1;
            float2 se2 = q0 - q2;
            float2 n0 = normalize(float2(se0.y, -se0.x));
            float2 n1 = normalize(float2(se1.y, -se1.x));
            float2 n2 = normalize(float2(se2.y, -se2.x));

            float d0 = 1.0 + dot(n2, n0);
            float d1 = 1.0 + dot(n0, n1);
            float d2 = 1.0 + dot(n1, n2);

            if (min(d0, min(d1, d2)) >= 0.25)
            {
                float2 op0 = q0 + pad * (n2 + n0) / d0;
                float2 op1 = q1 + pad * (n0 + n1) / d1;
                float2 op2 = q2 + pad * (n1 + n2) / d2;
                tpl.pos = WorldXZToClip(op0); stream.Append(tpl);
                tpl.pos = WorldXZToClip(op1); stream.Append(tpl);
                tpl.pos = WorldXZToClip(op2); stream.Append(tpl);
                stream.RestartStrip();
            }
            else
            {
                EmitQuad(tpl,
                    float2(triMinX - pad, triMinZ - pad),
                    float2(triMaxX + pad, triMinZ - pad),
                    float2(triMinX - pad, triMaxZ + pad),
                    float2(triMaxX + pad, triMaxZ + pad),
                    stream);
            }
        }

        struct GpuFragmentNode
        {
            uint next;
            uint packedY;
            uint packedMeta;
            uint preciseYBits;
        };

        RWBuffer<uint> gHeadBuffer : register(u1);
        RWStructuredBuffer<GpuFragmentNode> gNodes : register(u2);
        RWBuffer<uint> gCounter : register(u3);

        bool ClipTriangleToCell3D(
            float3 v0, float3 v1, float3 v2,
            float cx0, float cx1, float cz0, float cz1,
            out float outMinY, out float outMaxY, out float outMeanY)
        {
            outMinY = 0.0;
            outMaxY = 0.0;
            outMeanY = 0.0;

            const float eps = 1e-5;
            float minX = cx0 - eps;
            float maxX = cx1 + eps;
            float minZ = cz0 - eps;
            float maxZ = cz1 + eps;

            float3 a[8];
            float3 b[8];
            [unroll] for (uint clr = 0u; clr < 8u; ++clr) { a[clr] = 0.0; b[clr] = 0.0; }
            a[0] = v0; a[1] = v1; a[2] = v2;
            uint na = 3u;

            uint nb = 0u;
            float3 prev = a[na - 1u];
            float prevD = prev.x - minX;
            for (uint i0 = 0u; i0 < na; ++i0)
            {
                float3 cur = a[i0];
                float curD = cur.x - minX;
                if ((prevD >= 0.0) != (curD >= 0.0))
                    b[nb++] = lerp(prev, cur, saturate(prevD / (prevD - curD)));
                if (curD >= 0.0)
                    b[nb++] = cur;
                prev = cur; prevD = curD;
            }
            if (nb == 0u) return false;

            na = 0u;
            prev = b[nb - 1u];
            prevD = maxX - prev.x;
            for (uint i1 = 0u; i1 < nb; ++i1)
            {
                float3 cur = b[i1];
                float curD = maxX - cur.x;
                if ((prevD >= 0.0) != (curD >= 0.0))
                    a[na++] = lerp(prev, cur, saturate(prevD / (prevD - curD)));
                if (curD >= 0.0)
                    a[na++] = cur;
                prev = cur; prevD = curD;
            }
            if (na == 0u) return false;

            nb = 0u;
            prev = a[na - 1u];
            prevD = prev.z - minZ;
            for (uint i2 = 0u; i2 < na; ++i2)
            {
                float3 cur = a[i2];
                float curD = cur.z - minZ;
                if ((prevD >= 0.0) != (curD >= 0.0))
                    b[nb++] = lerp(prev, cur, saturate(prevD / (prevD - curD)));
                if (curD >= 0.0)
                    b[nb++] = cur;
                prev = cur; prevD = curD;
            }
            if (nb == 0u) return false;

            na = 0u;
            prev = b[nb - 1u];
            prevD = maxZ - prev.z;
            for (uint i3 = 0u; i3 < nb; ++i3)
            {
                float3 cur = b[i3];
                float curD = maxZ - cur.z;
                if ((prevD >= 0.0) != (curD >= 0.0))
                    a[na++] = lerp(prev, cur, saturate(prevD / (prevD - curD)));
                if (curD >= 0.0)
                    a[na++] = cur;
                prev = cur; prevD = curD;
            }
            if (na == 0u) return false;

            outMinY = a[0].y;
            outMaxY = a[0].y;
            float sumY = a[0].y;
            for (uint k = 1u; k < na; ++k)
            {
                outMinY = min(outMinY, a[k].y);
                outMaxY = max(outMaxY, a[k].y);
                sumY += a[k].y;
            }
            outMeanY = sumY / (float)na;
            return true;
        }

        void ps(GSOut input)
        {
            int px = (int)input.pos.x;
            int pz = (int)input.pos.y;
            if (px < 0 || pz < 0 || px >= (int)cWidth || pz >= (int)cHeight)
                return;

            float cx0 = cBMin.x + (float)px * cCellSize;
            float cx1 = cx0 + cCellSize;
            float cz0 = cBMin.z + (float)pz * cCellSize;
            float cz1 = cz0 + cCellSize;

            float cellMinY, cellMaxY, clipMeanY;
            if (!ClipTriangleToCell3D(input.v0, input.v1, input.v2, cx0, cx1, cz0, cz1, cellMinY, cellMaxY, clipMeanY))
                return;

            float triMinY = input.yBounds.x;
            float triMaxY = input.yBounds.y;
            float3 n = input.normal;

            cellMinY = clamp(cellMinY, triMinY, triMaxY);
            cellMaxY = clamp(cellMaxY, cellMinY, triMaxY);
            float preciseY = abs(n.y) > 0.2 ? clamp(clipMeanY, cellMinY, cellMaxY) : cellMaxY;

            if (cellMaxY < cBMin.y || cellMinY >= cBMax.y)
                return;

            int y0 = clamp((int)floor((cellMinY - cBMin.y) * cInvCellHeight), 0, (int)cMaxY - 1);
            int y1 = clamp((int)ceil((cellMaxY - cBMin.y) * cInvCellHeight), y0, (int)cMaxY - 1);

            uint idx;
            InterlockedAdd(gCounter[0], 1u, idx);
            if (idx >= cMaxNodes)
            {
                InterlockedOr(gCounter[1], 1u);
                return;
            }

            uint nxQ = (uint)clamp(round((n.x * 0.5 + 0.5) * 255.0), 0.0, 255.0);
            uint nyQ = (uint)clamp(round((n.y * 0.5 + 0.5) * 255.0), 0.0, 255.0);
            uint nzQ = (uint)clamp(round((n.z * 0.5 + 0.5) * 255.0), 0.0, 255.0);

            uint cellIdx = (uint)pz * cWidth + (uint)px;
            uint prev;
            InterlockedExchange(gHeadBuffer[cellIdx], idx, prev);

            GpuFragmentNode node;
            node.next = prev;
            node.packedY = ((uint)y0 & 0xFFFFu) | (((uint)y1 & 0xFFFFu) << 16);
            node.packedMeta = (input.packedFlags & 0xFFu) | (nxQ << 8) | (nyQ << 16) | (nzQ << 24);
            node.preciseYBits = (asuint(preciseY) & 0xFFFFFF00u) | (input.instTag & 0xFFu);
            gNodes[idx] = node;
        }
        """;

    private static readonly string MergeShaderSource = TileConstantsHlsl + """
        struct GpuFragmentNode
        {
            uint next;
            uint packedY;
            uint packedMeta;
            uint preciseYBits;
        };

        struct GpuMergedSpan
        {
            int smin;
            int smax;
            uint area;
            uint packedNormalAndVar;
            float preciseMaxY;
        };

        Buffer<uint> gHeadBuffer : register(t0);
        StructuredBuffer<GpuFragmentNode> gNodes : register(t1);

        RWBuffer<uint> gCellRange : register(u0);
        RWStructuredBuffer<GpuMergedSpan> gMergedSpans : register(u1);
        RWBuffer<uint> gCounter : register(u2);
        RWBuffer<uint> gVoxelBits : register(u3);

        #define MAX_COL_FRAGS 64
        #define RC_SPAN_MAX_HEIGHT 1048575

        float3 UnpackNormal(uint meta)
        {
            float nx = ((float)((meta >> 8) & 0xFFu) / 255.0) * 2.0 - 1.0;
            float ny = ((float)((meta >> 16) & 0xFFu) / 255.0) * 2.0 - 1.0;
            float nz = ((float)((meta >> 24) & 0xFFu) / 255.0) * 2.0 - 1.0;
            float len = length(float3(nx, ny, nz));
            return len > 1e-4 ? float3(nx, ny, nz) / len : float3(0.0, 1.0, 0.0);
        }

        uint PackNormalAndVar(float3 n, float intraVar)
        {
            uint nxQ = (uint)clamp(round((n.x * 0.5 + 0.5) * 255.0), 0.0, 255.0);
            uint nyQ = (uint)clamp(round((n.y * 0.5 + 0.5) * 255.0), 0.0, 255.0);
            uint nzQ = (uint)clamp(round((n.z * 0.5 + 0.5) * 255.0), 0.0, 255.0);
            uint varQ = (uint)clamp(round(saturate(intraVar) * 255.0), 0.0, 255.0);
            return nxQ | (nyQ << 8) | (nzQ << 16) | (varQ << 24);
        }

        void MarkVolumeSpan(int px, int pz, int y0, int y1)
        {
            int ix = px - (int)cBorderSize;
            int iz = pz - (int)cBorderSize;
            int innerW = (int)cWidth - 2 * (int)cBorderSize;
            int innerH = (int)cHeight - 2 * (int)cBorderSize;
            if (ix < 0 || iz < 0 || ix >= innerW || iz >= innerH)
                return;

            int vx = (int)floor((float)ix * (float)cVoxNumX / (float)innerW);
            int vz = (int)floor((float)iz * (float)cVoxNumZ / (float)innerH);
            if (vx < 0 || vz < 0 || vx >= (int)cVoxNumX || vz >= (int)cVoxNumZ)
                return;

            int vy0 = clamp((int)floor((float)(y0 - (int)cMinSpanGap) * (float)cVoxNumY / (float)cMaxY), 0, (int)cVoxNumY - 1);
            int vy1 = clamp((int)floor((float)y1 * (float)cVoxNumY / (float)cMaxY), vy0, (int)cVoxNumY - 1);

            uint baseIdx = ((uint)vz * cVoxNumX + (uint)vx) * cVoxNumY;
            for (int vy = vy0; vy <= vy1; ++vy)
            {
                uint vIdx = baseIdx + (uint)vy;
                InterlockedOr(gVoxelBits[vIdx >> 5], 1u << (vIdx & 31u));
            }
        }

        [numthreads(8, 8, 1)]
        void cs(uint3 DTid : SV_DispatchThreadID)
        {
            if (DTid.x >= cWidth || DTid.y >= cHeight)
                return;

            if ((gCounter[1] & 1u) != 0u)
                return;

            uint cellIdx = DTid.y * cWidth + DTid.x;
            uint ptr = gHeadBuffer[cellIdx];
            if (ptr == 0xFFFFFFFFu)
                return;

            uint fragY[MAX_COL_FRAGS];
            uint fragMeta[MAX_COL_FRAGS];
            uint fragPreciseBits[MAX_COL_FRAGS];
            uint count = 0;

            while (ptr != 0xFFFFFFFFu)
            {
                if (count >= MAX_COL_FRAGS)
                {
                    InterlockedOr(gCounter[1], 2u);
                    return;
                }

                GpuFragmentNode node = gNodes[ptr];
                fragY[count] = node.packedY;
                fragMeta[count] = node.packedMeta;
                fragPreciseBits[count] = node.preciseYBits;
                count++;
                ptr = node.next;
            }

            if (count == 0)
                return;

            for (uint i = 1; i < count; ++i)
            {
                uint ky = fragY[i];
                uint km = fragMeta[i];
                uint kp = fragPreciseBits[i];
                uint ky0 = ky & 0xFFFFu;
                uint ky1 = ky >> 16;

                int j = (int)i - 1;
                while (j >= 0)
                {
                    uint jy = fragY[j];
                    uint jy0 = jy & 0xFFFFu;
                    uint jy1 = jy >> 16;
                    if (jy0 < ky0 || (jy0 == ky0 && jy1 <= ky1))
                        break;
                    fragY[j + 1] = jy;
                    fragMeta[j + 1] = fragMeta[j];
                    fragPreciseBits[j + 1] = fragPreciseBits[j];
                    j--;
                }
                fragY[j + 1] = ky;
                fragMeta[j + 1] = km;
                fragPreciseBits[j + 1] = kp;
            }

            if (cFillInteriors != 0u)
            {
                uint openTag[4] = { 0u, 0u, 0u, 0u };
                int openY0[4] = { 0, 0, 0, 0 };

                for (uint fi = 0u; fi < count; ++fi)
                {
                    uint meta = fragMeta[fi];
                    if ((meta & 64u) == 0u)
                        continue;

                    uint tag = fragPreciseBits[fi] & 0xFFu;
                    if (tag == 0u)
                        continue;

                    int y0 = (int)(fragY[fi] & 0xFFFFu);
                    int y1 = (int)(fragY[fi] >> 16);
                    bool isDown = (meta & 128u) != 0u;

                    if (isDown)
                    {
                        int slot = -1;
                        [unroll]
                        for (int s = 0; s < 4; ++s)
                        {
                            if (openTag[s] == tag) { slot = s; break; }
                            if (slot < 0 && openTag[s] == 0u) slot = s;
                        }
                        if (slot >= 0 && openTag[slot] == 0u)
                        {
                            openTag[slot] = tag;
                            openY0[slot] = y0;
                        }
                    }
                    else
                    {
                        [unroll]
                        for (int s = 0; s < 4; ++s)
                        {
                            if (openTag[s] == tag)
                            {
                                if (y1 >= openY0[s])
                                {
                                    int bridgedY0 = min(y0, openY0[s]);
                                    fragY[fi] = ((uint)bridgedY0 & 0xFFFFu) | (((uint)y1 & 0xFFFFu) << 16);
                                }
                                openTag[s] = 0u;
                                break;
                            }
                        }
                    }
                }

                for (uint ri = 1u; ri < count; ++ri)
                {
                    uint ky = fragY[ri];
                    uint km = fragMeta[ri];
                    uint kp = fragPreciseBits[ri];
                    uint ky0 = ky & 0xFFFFu;
                    uint ky1 = ky >> 16;

                    int rj = (int)ri - 1;
                    while (rj >= 0)
                    {
                        uint jy = fragY[rj];
                        uint jy0 = jy & 0xFFFFu;
                        uint jy1 = jy >> 16;
                        if (jy0 < ky0 || (jy0 == ky0 && jy1 <= ky1))
                            break;
                        fragY[rj + 1] = jy;
                        fragMeta[rj + 1] = fragMeta[rj];
                        fragPreciseBits[rj + 1] = fragPreciseBits[rj];
                        rj--;
                    }
                    fragY[rj + 1] = ky;
                    fragMeta[rj + 1] = km;
                    fragPreciseBits[rj + 1] = kp;
                }
            }

            if (cHasVolume != 0u)
            {
                for (uint vi = 0u; vi < count; ++vi)
                {
                    if ((fragMeta[vi] & 64u) != 0u)
                    {
                        int vy0 = (int)(fragY[vi] & 0xFFFFu);
                        int vy1 = (int)(fragY[vi] >> 16);
                        MarkVolumeSpan((int)DTid.x, (int)DTid.y, vy0, vy1);
                    }
                }
            }

            GpuMergedSpan merged[MAX_COL_FRAGS];
            uint mergedCount = 0;

            int curMin = (int)(fragY[0] & 0xFFFFu);
            int curMax = (int)(fragY[0] >> 16);
            uint curArea = fragMeta[0] & 63u;
            float curPreciseMaxY = asfloat(fragPreciseBits[0] & 0xFFFFFF00u);
            float3 firstN = UnpackNormal(fragMeta[0]);
            float3 sumN = curArea != 0u ? firstN : float3(0.0, 0.0, 0.0);
            uint walkCount = curArea != 0u ? 1u : 0u;
            float3 fallbackN = firstN;

            for (uint k = 1; k < count; ++k)
            {
                int fy0 = (int)(fragY[k] & 0xFFFFu);
                int fy1 = (int)(fragY[k] >> 16);
                uint farea = fragMeta[k] & 63u;
                float fprecise = asfloat(fragPreciseBits[k] & 0xFFFFFF00u);
                float3 fn = UnpackNormal(fragMeta[k]);

                if (fy0 <= curMax + (int)cMinSpanGap + 1)
                {
                    int heightDiff = curMax - fy1;
                    if (heightDiff > (int)cWalkableClimb || (heightDiff >= -(int)cWalkableClimb && curArea > farea))
                        farea = curArea;

                    curArea = farea;
                    curMin = min(curMin, fy0);
                    curMax = max(curMax, fy1);
                    curPreciseMaxY = max(curPreciseMaxY, fprecise);

                    if ((fragMeta[k] & 63u) != 0u)
                    {
                        sumN += fn;
                        walkCount++;
                    }
                    else if (walkCount == 0u)
                    {
                        fallbackN = fn;
                    }
                }
                else
                {
                    float3 avgN = walkCount > 0u ? sumN : fallbackN;
                    float avgLen = length(avgN);
                    float3 unitN = avgLen > 1e-4 ? avgN / avgLen : float3(0.0, 1.0, 0.0);
                    float intraVar = walkCount > 1u ? saturate(1.0 - avgLen / (float)walkCount) : 0.0;

                    merged[mergedCount].smin = curMin;
                    merged[mergedCount].smax = curMax;
                    merged[mergedCount].area = curArea;
                    merged[mergedCount].packedNormalAndVar = PackNormalAndVar(unitN, intraVar);
                    merged[mergedCount].preciseMaxY = curPreciseMaxY;
                    mergedCount++;

                    curMin = fy0;
                    curMax = fy1;
                    curArea = farea;
                    curPreciseMaxY = fprecise;
                    sumN = farea != 0u ? fn : float3(0.0, 0.0, 0.0);
                    walkCount = farea != 0u ? 1u : 0u;
                    fallbackN = fn;
                }
            }

            {
                float3 avgN = walkCount > 0u ? sumN : fallbackN;
                float avgLen = length(avgN);
                float3 unitN = avgLen > 1e-4 ? avgN / avgLen : float3(0.0, 1.0, 0.0);
                float intraVar = walkCount > 1u ? saturate(1.0 - avgLen / (float)walkCount) : 0.0;

                merged[mergedCount].smin = curMin;
                merged[mergedCount].smax = curMax;
                merged[mergedCount].area = curArea;
                merged[mergedCount].packedNormalAndVar = PackNormalAndVar(unitN, intraVar);
                merged[mergedCount].preciseMaxY = curPreciseMaxY;
                mergedCount++;
            }

            // Filter.LowHangingObstacles (bit 0)
            if ((cFilterFlags & 1u) != 0u)
            {
                bool prevWalkable = false;
                uint prevArea = 0u;
                int prevSmax = 0;
                for (uint m = 0u; m < mergedCount; ++m)
                {
                    bool walkable = merged[m].area != 0u;
                    if (!walkable && prevWalkable && (merged[m].smax - prevSmax) <= (int)cWalkableClimb)
                        merged[m].area = prevArea;
                    prevWalkable = walkable;
                    prevArea = merged[m].area;
                    prevSmax = merged[m].smax;
                }
            }

            // Filter.WalkableLowHeightSpans (bit 2)
            if ((cFilterFlags & 4u) != 0u)
            {
                for (uint m = 0u; m < mergedCount; ++m)
                {
                    int floorY = merged[m].smax;
                    int ceiling = (m + 1u < mergedCount) ? merged[m + 1u].smin : RC_SPAN_MAX_HEIGHT;
                    if ((ceiling - floorY) < (int)cWalkableHeight)
                        merged[m].area = 0u;
                }
            }

            uint baseOffset;
            InterlockedAdd(gCounter[2], mergedCount, baseOffset);
            if (baseOffset + mergedCount > cMaxMergedSpans)
            {
                InterlockedOr(gCounter[1], 4u);
                return;
            }

            for (uint m = 0; m < mergedCount; ++m)
                gMergedSpans[baseOffset + m] = merged[m];

            gCellRange[cellIdx] = (baseOffset << 8) | (mergedCount & 0xFFu);
        }
        """;

    private static readonly string FilterLedgesShaderSource = TileConstantsHlsl + """
        struct GpuMergedSpan
        {
            int smin;
            int smax;
            uint area;
            uint packedNormalAndVar;
            float preciseMaxY;
        };

        Buffer<uint> gCellRange : register(t0);
        Buffer<uint> gCounterIn : register(t1);
        RWStructuredBuffer<GpuMergedSpan> gMergedSpans : register(u0);

        #define RC_SPAN_MAX_HEIGHT 1048575

        static const int kDx[4] = { -1, 0, 1, 0 };
        static const int kDz[4] = { 0, 1, 0, -1 };

        [numthreads(8, 8, 1)]
        void csFilterLedges(uint3 DTid : SV_DispatchThreadID)
        {
            if (DTid.x >= cWidth || DTid.y >= cHeight)
                return;

            if ((gCounterIn[1] & 7u) != 0u)
                return;

            uint packed = gCellRange[DTid.y * cWidth + DTid.x];
            uint count = packed & 0xFFu;
            if (count == 0u)
                return;

            uint offset = packed >> 8;
            int climb = (int)cWalkableClimb;
            int wHeight = (int)cWalkableHeight;

            for (uint m = 0u; m < count; ++m)
            {
                uint spanIdx = offset + m;
                GpuMergedSpan sp = gMergedSpans[spanIdx];
                if (sp.area == 0u)
                    continue;

                int floorY = sp.smax;
                int ceiling = (m + 1u < count) ? gMergedSpans[spanIdx + 1u].smin : RC_SPAN_MAX_HEIGHT;

                int lowestNeighborFloorDifference = RC_SPAN_MAX_HEIGHT;
                int lowestTraversableNeighborFloor = sp.smax;
                int highestTraversableNeighborFloor = sp.smax;

                [unroll]
                for (int dir = 0; dir < 4; ++dir)
                {
                    int nx = (int)DTid.x + kDx[dir];
                    int nz = (int)DTid.y + kDz[dir];
                    if (nx < 0 || nz < 0 || nx >= (int)cWidth || nz >= (int)cHeight)
                    {
                        lowestNeighborFloorDifference = -climb - 1;
                        break;
                    }

                    uint nPacked = gCellRange[(uint)nz * cWidth + (uint)nx];
                    uint nCount = nPacked & 0xFFu;
                    uint nOffset = nPacked >> 8;

                    int neighborCeiling = (nCount > 0u) ? gMergedSpans[nOffset].smin : RC_SPAN_MAX_HEIGHT;
                    if (min(ceiling, neighborCeiling) - floorY >= wHeight)
                    {
                        lowestNeighborFloorDifference = -climb - 1;
                        break;
                    }

                    for (uint nm = 0u; nm < nCount; ++nm)
                    {
                        uint nIdx = nOffset + nm;
                        GpuMergedSpan nsp = gMergedSpans[nIdx];
                        int neighborFloor = nsp.smax;
                        int nCeil = (nm + 1u < nCount) ? gMergedSpans[nIdx + 1u].smin : RC_SPAN_MAX_HEIGHT;

                        if (min(ceiling, nCeil) - max(floorY, neighborFloor) < wHeight)
                            continue;

                        int diff = neighborFloor - floorY;
                        lowestNeighborFloorDifference = min(lowestNeighborFloorDifference, diff);

                        if (abs(diff) <= climb)
                        {
                            lowestTraversableNeighborFloor = min(lowestTraversableNeighborFloor, neighborFloor);
                            highestTraversableNeighborFloor = max(highestTraversableNeighborFloor, neighborFloor);
                        }
                        else if (diff < -climb)
                        {
                            break;
                        }
                    }
                }

                if (lowestNeighborFloorDifference < -climb || (highestTraversableNeighborFloor - lowestTraversableNeighborFloor) > climb)
                {
                    gMergedSpans[spanIdx].area = 0u;
                }
            }
        }
        """;

    private static readonly string CompactAndMetricsShaderSource = TileConstantsHlsl + """
        struct GpuMergedSpan
        {
            int smin;
            int smax;
            uint area;
            uint packedNormalAndVar;
            float preciseMaxY;
        };

        struct GpuCompactSpan
        {
            int y;
            int reg;
            int con;
            int h;
        };

        struct GpuCompactMetrics
        {
            uint packedRoughCurb;
            uint packedNormalAndVar;
        };

        #define RC_SPAN_MAX_HEIGHT 1048575
        #define RC_NOT_CONNECTED 63
        #define ALL_NOT_CONNECTED 0x00FFFFFF

        static const int kDx[4] = { -1, 0, 1, 0 };
        static const int kDz[4] = { 0, 1, 0, -1 };

        // ---- 1. Row-major prefix sum & csBuildCompact ----
        Buffer<uint> gCellRange : register(t0);
        StructuredBuffer<GpuMergedSpan> gMergedSpans : register(t1);
        Buffer<uint> gCounterScan : register(t2);

        RWBuffer<uint> gCompactCellRange : register(u0);
        RWBuffer<uint> gSolidMinMaxScan : register(u1);
        RWBuffer<uint> gRowTotalsUAV : register(u2);

        groupshared uint sRowCellScan[256];

        [numthreads(256, 1, 1)]
        void csCompactRowScan(uint3 Gid : SV_GroupID, uint3 GTid : SV_GroupThreadID)
        {
            uint y = Gid.x;
            if (y >= cHeight)
                return;

            bool ok = (gCounterScan[1] & 7u) == 0u;
            uint rowRunning = 0u;
            uint rowBase = y * cWidth;

            for (uint xBase = 0u; xBase < cWidth; xBase += 256u)
            {
                uint x = xBase + GTid.x;
                uint walkCount = 0u;
                uint cellIdx = rowBase + x;
                if (ok && x < cWidth)
                {
                    uint packed = gCellRange[cellIdx];
                    uint count = packed & 0xFFu;
                    if (count > 0u)
                    {
                        uint offset = packed >> 8;
                        for (uint k = 0u; k < count; ++k)
                        {
                            GpuMergedSpan ms = gMergedSpans[offset + k];
                            gSolidMinMaxScan[offset + k] = ((uint)ms.smin & 0xFFFFu) | (((uint)ms.smax & 0xFFFFu) << 16);
                            if (ms.area != 0u)
                                walkCount++;
                        }
                    }
                }

                sRowCellScan[GTid.x] = walkCount;
                GroupMemoryBarrierWithGroupSync();

                for (uint stride = 1u; stride < 256u; stride <<= 1)
                {
                    uint addVal = GTid.x >= stride ? sRowCellScan[GTid.x - stride] : 0u;
                    GroupMemoryBarrierWithGroupSync();
                    sRowCellScan[GTid.x] += addVal;
                    GroupMemoryBarrierWithGroupSync();
                }

                uint localOff = sRowCellScan[GTid.x] - walkCount;
                if (ok && x < cWidth)
                    gCompactCellRange[cellIdx] = ((rowRunning + localOff) << 8) | (walkCount & 0xFFu);

                rowRunning += sRowCellScan[255];
                GroupMemoryBarrierWithGroupSync();
            }

            if (ok && GTid.x == 0u)
                gRowTotalsUAV[y] = rowRunning;
        }

        Buffer<uint> gRowTotalsSRV : register(t0);
        RWBuffer<uint> gRowOffsetsUAV : register(u0);
        RWBuffer<uint> gCounterOffsets : register(u1);

        groupshared uint sRowTotScan[256];

        [numthreads(256, 1, 1)]
        void csCompactRowOffsets(uint3 GTid : SV_GroupThreadID)
        {
            bool ok = (gCounterOffsets[1] & 7u) == 0u;
            uint totalRunning = 0u;
            for (uint yBase = 0u; yBase < cHeight; yBase += 256u)
            {
                uint y = yBase + GTid.x;
                uint rt = (ok && y < cHeight) ? gRowTotalsSRV[y] : 0u;
                sRowTotScan[GTid.x] = rt;
                GroupMemoryBarrierWithGroupSync();

                for (uint stride = 1u; stride < 256u; stride <<= 1)
                {
                    uint addVal = GTid.x >= stride ? sRowTotScan[GTid.x - stride] : 0u;
                    GroupMemoryBarrierWithGroupSync();
                    sRowTotScan[GTid.x] += addVal;
                    GroupMemoryBarrierWithGroupSync();
                }

                uint localOff = sRowTotScan[GTid.x] - rt;
                if (ok && y < cHeight)
                    gRowOffsetsUAV[y] = totalRunning + localOff;

                totalRunning += sRowTotScan[255];
                GroupMemoryBarrierWithGroupSync();
            }

            if (ok && GTid.x == 0u)
            {
                gCounterOffsets[3] = totalRunning;
                if (totalRunning > cMaxMergedSpans)
                    InterlockedOr(gCounterOffsets[1], 8u);
            }
        }

        Buffer<uint> gRowOffsetsSRV : register(t2);
        Buffer<uint> gCounterBuild : register(t3);

        RWStructuredBuffer<GpuCompactSpan> gCompactSpans : register(u1);
        RWBuffer<uint> gCompactAreas : register(u2);
        RWBuffer<uint> gCompactSrcIdx : register(u3);

        [numthreads(8, 8, 1)]
        void csBuildCompact(uint3 DTid : SV_DispatchThreadID)
        {
            if (DTid.x >= cWidth || DTid.y >= cHeight)
                return;

            if ((gCounterBuild[1] & 15u) != 0u)
                return;

            uint cellIdx = DTid.y * cWidth + DTid.x;
            uint cPacked = gCompactCellRange[cellIdx];
            uint walkCount = cPacked & 0xFFu;
            if (walkCount == 0u)
            {
                gCompactCellRange[cellIdx] = 0u;
                return;
            }

            uint baseIdx = gRowOffsetsSRV[DTid.y] + (cPacked >> 8);
            gCompactCellRange[cellIdx] = (baseIdx << 8) | walkCount;

            uint packed = gCellRange[cellIdx];
            uint count = packed & 0xFFu;
            uint offset = packed >> 8;

            uint ci = baseIdx;
            for (uint k = 0u; k < count; ++k)
            {
                GpuMergedSpan ms = gMergedSpans[offset + k];
                if (ms.area == 0u)
                    continue;

                int bot = ms.smax;
                int top = (k + 1u < count) ? gMergedSpans[offset + k + 1u].smin : RC_SPAN_MAX_HEIGHT;
                GpuCompactSpan cs;
                cs.y = clamp(bot, 0, RC_SPAN_MAX_HEIGHT);
                cs.reg = 0;
                cs.con = ALL_NOT_CONNECTED;
                cs.h = clamp(top - bot, 0, RC_SPAN_MAX_HEIGHT);
                gCompactSpans[ci] = cs;
                gCompactAreas[ci] = ms.area;
                gCompactSrcIdx[ci] = offset + k;
                ci++;
            }
        }

        // ---- 2. csLinkCompact ----
        Buffer<uint> gCompactCellRangeSRV : register(t0);
        RWStructuredBuffer<GpuCompactSpan> gCompactSpansUAV : register(u0);
        RWBuffer<uint> gCounterLink : register(u1);

        [numthreads(8, 8, 1)]
        void csLinkCompact(uint3 DTid : SV_DispatchThreadID)
        {
            if (DTid.x >= cWidth || DTid.y >= cHeight)
                return;

            if ((gCounterLink[1] & 15u) != 0u)
                return;

            uint packed = gCompactCellRangeSRV[DTid.y * cWidth + DTid.x];
            uint count = packed & 0xFFu;
            if (count == 0u)
                return;

            uint baseIdx = packed >> 8;
            int climb = (int)cWalkableClimb;
            int wHeight = (int)cWalkableHeight;

            for (uint i = 0u; i < count; ++i)
            {
                uint si = baseIdx + i;
                GpuCompactSpan sp = gCompactSpansUAV[si];
                int sY = sp.y;
                int sTop = sY + sp.h;
                int con = ALL_NOT_CONNECTED;
                bool tooManyLayers = false;

                for (int dir = 0; dir < 4; ++dir)
                {
                    int nx = (int)DTid.x + kDx[dir];
                    int nz = (int)DTid.y + kDz[dir];
                    if (nx < 0 || nz < 0 || nx >= (int)cWidth || nz >= (int)cHeight)
                        continue;

                    uint nPacked = gCompactCellRangeSRV[(uint)nz * cWidth + (uint)nx];
                    uint nCount = nPacked & 0xFFu;
                    uint nBase = nPacked >> 8;
                    for (uint k = 0u; k < nCount; ++k)
                    {
                        GpuCompactSpan nsp = gCompactSpansUAV[nBase + k];
                        int ny = nsp.y;
                        if (abs(ny - sY) > climb)
                            continue;
                        int bot = max(sY, ny);
                        int top = min(sTop, ny + nsp.h);
                        if (top - bot >= wHeight)
                        {
                            if (k > 62u)
                            {
                                tooManyLayers = true;
                                break;
                            }
                            int shift = dir * 6;
                            con = (con & ~(0x3F << shift)) | ((int)k << shift);
                            break;
                        }
                    }
                }

                if (tooManyLayers)
                    InterlockedOr(gCounterLink[1], 16u);
                gCompactSpansUAV[si].con = con;
            }
        }

        // ---- 3. csErodeInit / csErodeStep / csErodeApply ----
        StructuredBuffer<GpuCompactSpan> gCompactSpansSRV : register(t1);
        Buffer<uint> gCompactAreasSRV : register(t2);
        Buffer<uint> gCounterErode : register(t3);
        RWBuffer<uint> gErodeOut : register(u0);

        [numthreads(8, 8, 1)]
        void csErodeInit(uint3 DTid : SV_DispatchThreadID)
        {
            if (DTid.x >= cWidth || DTid.y >= cHeight)
                return;
            if ((gCounterErode[1] & 31u) != 0u)
                return;

            uint cellIdx = DTid.y * cWidth + DTid.x;
            uint packed = gCompactCellRangeSRV[cellIdx];
            uint count = packed & 0xFFu;
            if (count == 0u)
                return;

            uint baseIdx = packed >> 8;
            for (uint i = 0u; i < count; ++i)
            {
                uint si = baseIdx + i;
                if (gCompactAreasSRV[si] == 0u)
                {
                    gErodeOut[si] = 0u;
                    continue;
                }

                int con = gCompactSpansSRV[si].con;
                uint d = 255u;

                int c0 = con & 0x3F;
                int c1 = (con >> 6) & 0x3F;
                int c2 = (con >> 12) & 0x3F;
                int c3 = (con >> 18) & 0x3F;
                if (c0 == RC_NOT_CONNECTED || c1 == RC_NOT_CONNECTED || c2 == RC_NOT_CONNECTED || c3 == RC_NOT_CONNECTED)
                {
                    d = 0u;
                }
                else
                {
                    uint a0 = gCompactAreasSRV[(gCompactCellRangeSRV[cellIdx - 1u] >> 8) + (uint)c0];
                    uint a1 = gCompactAreasSRV[(gCompactCellRangeSRV[cellIdx + cWidth] >> 8) + (uint)c1];
                    uint a2 = gCompactAreasSRV[(gCompactCellRangeSRV[cellIdx + 1u] >> 8) + (uint)c2];
                    uint a3 = gCompactAreasSRV[(gCompactCellRangeSRV[cellIdx - cWidth] >> 8) + (uint)c3];
                    if (a0 == 0u || a1 == 0u || a2 == 0u || a3 == 0u)
                        d = 0u;
                }
                gErodeOut[si] = d;
            }
        }

        Buffer<uint> gErodeIn : register(t2);

        [numthreads(8, 8, 1)]
        void csErodeStep(uint3 DTid : SV_DispatchThreadID)
        {
            if (DTid.x >= cWidth || DTid.y >= cHeight)
                return;
            if ((gCounterErode[1] & 31u) != 0u)
                return;

            uint cellIdx = DTid.y * cWidth + DTid.x;
            uint packed = gCompactCellRangeSRV[cellIdx];
            uint count = packed & 0xFFu;
            if (count == 0u)
                return;

            uint baseIdx = packed >> 8;
            for (uint i = 0u; i < count; ++i)
            {
                uint si = baseIdx + i;
                uint dCur = gErodeIn[si];
                if (dCur <= 2u)
                {
                    gErodeOut[si] = dCur;
                    continue;
                }

                int con = gCompactSpansSRV[si].con;

                int c0 = con & 0x3F;
                if (c0 != RC_NOT_CONNECTED)
                {
                    uint aCell = cellIdx - 1u;
                    uint ai = (gCompactCellRangeSRV[aCell] >> 8) + (uint)c0;
                    dCur = min(dCur, gErodeIn[ai] + 2u);
                    int ac3 = (gCompactSpansSRV[ai].con >> 18) & 0x3F;
                    if (ac3 != RC_NOT_CONNECTED)
                        dCur = min(dCur, gErodeIn[(gCompactCellRangeSRV[aCell - cWidth] >> 8) + (uint)ac3] + 3u);
                }

                int c3 = (con >> 18) & 0x3F;
                if (c3 != RC_NOT_CONNECTED)
                {
                    uint aCell = cellIdx - cWidth;
                    uint ai = (gCompactCellRangeSRV[aCell] >> 8) + (uint)c3;
                    dCur = min(dCur, gErodeIn[ai] + 2u);
                    int ac2 = (gCompactSpansSRV[ai].con >> 12) & 0x3F;
                    if (ac2 != RC_NOT_CONNECTED)
                        dCur = min(dCur, gErodeIn[(gCompactCellRangeSRV[aCell + 1u] >> 8) + (uint)ac2] + 3u);
                }

                int c2 = (con >> 12) & 0x3F;
                if (c2 != RC_NOT_CONNECTED)
                {
                    uint aCell = cellIdx + 1u;
                    uint ai = (gCompactCellRangeSRV[aCell] >> 8) + (uint)c2;
                    dCur = min(dCur, gErodeIn[ai] + 2u);
                    int ac1 = (gCompactSpansSRV[ai].con >> 6) & 0x3F;
                    if (ac1 != RC_NOT_CONNECTED)
                        dCur = min(dCur, gErodeIn[(gCompactCellRangeSRV[aCell + cWidth] >> 8) + (uint)ac1] + 3u);
                }

                int c1 = (con >> 6) & 0x3F;
                if (c1 != RC_NOT_CONNECTED)
                {
                    uint aCell = cellIdx + cWidth;
                    uint ai = (gCompactCellRangeSRV[aCell] >> 8) + (uint)c1;
                    dCur = min(dCur, gErodeIn[ai] + 2u);
                    int ac0 = gCompactSpansSRV[ai].con & 0x3F;
                    if (ac0 != RC_NOT_CONNECTED)
                        dCur = min(dCur, gErodeIn[(gCompactCellRangeSRV[aCell - 1u] >> 8) + (uint)ac0] + 3u);
                }

                gErodeOut[si] = dCur;
            }
        }

        Buffer<uint> gErodeFinalIn : register(t1);
        Buffer<uint> gCounterApply : register(t2);
        RWBuffer<uint> gCompactAreasUAV : register(u0);

        [numthreads(8, 8, 1)]
        void csErodeApply(uint3 DTid : SV_DispatchThreadID)
        {
            if (DTid.x >= cWidth || DTid.y >= cHeight)
                return;
            if ((gCounterApply[1] & 31u) != 0u)
                return;

            uint packed = gCompactCellRangeSRV[DTid.y * cWidth + DTid.x];
            uint count = packed & 0xFFu;
            if (count == 0u)
                return;

            uint baseIdx = packed >> 8;
            uint minDist = cErosionRadius * 2u;
            for (uint i = 0u; i < count; ++i)
            {
                uint si = baseIdx + i;
                if (gErodeFinalIn[si] < minDist)
                    gCompactAreasUAV[si] = 0u;
            }
        }

        // ---- 4. csTerrainMetrics + csDilateCurbPass1 + csDilateCurbPass2 ----
        Buffer<uint> gCompactSrcIdxSRV : register(t3);
        StructuredBuffer<GpuMergedSpan> gMergedSpansMetricsSRV : register(t4);
        Buffer<uint> gCounterMetrics : register(t5);

        RWStructuredBuffer<GpuCompactMetrics> gCompactMetricsUAV : register(u0);
        RWBuffer<uint> gCurbOut : register(u1);

        float3 UnpackUnitNormal(uint p, out float intraVar)
        {
            float nx = ((float)(p & 0xFFu) / 255.0) * 2.0 - 1.0;
            float ny = ((float)((p >> 8) & 0xFFu) / 255.0) * 2.0 - 1.0;
            float nz = ((float)((p >> 16) & 0xFFu) / 255.0) * 2.0 - 1.0;
            intraVar = (float)((p >> 24) & 0xFFu) / 255.0;
            float3 n = float3(nx, ny, nz);
            float len = length(n);
            return len > 1e-4 ? n / len : float3(0.0, 1.0, 0.0);
        }

        [numthreads(8, 8, 1)]
        void csTerrainMetrics(uint3 DTid : SV_DispatchThreadID)
        {
            if (DTid.x >= cWidth || DTid.y >= cHeight)
                return;
            if ((gCounterMetrics[1] & 31u) != 0u)
                return;

            uint cellIdx = DTid.y * cWidth + DTid.x;
            uint packed = gCompactCellRangeSRV[cellIdx];
            uint count = packed & 0xFFu;
            if (count == 0u)
                return;

            uint baseIdx = packed >> 8;
            float curbSlopeLimit = cCellSize * 1.15;

            for (uint i = 0u; i < count; ++i)
            {
                uint si = baseIdx + i;
                if (gCompactAreasSRV[si] == 0u)
                {
                    GpuCompactMetrics zeroM;
                    zeroM.packedRoughCurb = 0u;
                    zeroM.packedNormalAndVar = 0u;
                    gCompactMetricsUAV[si] = zeroM;
                    gCurbOut[si] = 0u;
                    continue;
                }

                GpuMergedSpan ms0 = gMergedSpansMetricsSRV[gCompactSrcIdxSRV[si]];
                float intraVar;
                float3 n0 = UnpackUnitNormal(ms0.packedNormalAndVar, intraVar);
                float y0 = ms0.preciseMaxY;
                int con = gCompactSpansSRV[si].con;

                float sumNormalDiff = 0.0;
                int connCount = 0;
                float maxCurb = 0.0;

                for (int dir = 0; dir < 4; ++dir)
                {
                    int nx = (int)DTid.x + kDx[dir];
                    int nz = (int)DTid.y + kDz[dir];
                    if (nx < 0 || nz < 0 || nx >= (int)cWidth || nz >= (int)cHeight)
                        continue;

                    uint adjCellIdx = (uint)nz * cWidth + (uint)nx;
                    uint c = (uint)((con >> (dir * 6)) & 0x3F);
                    if (c != RC_NOT_CONNECTED)
                    {
                        uint ai = (gCompactCellRangeSRV[adjCellIdx] >> 8) + c;
                        GpuMergedSpan msA = gMergedSpansMetricsSRV[gCompactSrcIdxSRV[ai]];
                        float dummyVar;
                        float3 nA = UnpackUnitNormal(msA.packedNormalAndVar, dummyVar);
                        sumNormalDiff += 1.0 - clamp(dot(n0, nA), -1.0, 1.0);
                        connCount++;

                        float rawDy = msA.preciseMaxY - y0;
                        float stepY = abs(rawDy);
                        if (stepY >= 0.25)
                        {
                            float expectedDy = n0.y > 0.2
                                ? -(n0.x * (float)kDx[dir] * cCellSize + n0.z * (float)kDz[dir] * cCellSize) / n0.y
                                : 0.0;
                            float residual = abs(rawDy - expectedDy);
                            if (stepY > curbSlopeLimit || residual >= 0.22)
                                maxCurb = max(maxCurb, stepY);
                        }
                    }
                    else
                    {
                        uint nPacked = gCompactCellRangeSRV[adjCellIdx];
                        uint nCount = nPacked & 0xFFu;
                        uint nBase = nPacked >> 8;
                        for (uint ak = 0u; ak < nCount; ++ak)
                        {
                            uint ai = nBase + ak;
                            if (gCompactAreasSRV[ai] == 0u)
                                continue;
                            float stepY = abs(gMergedSpansMetricsSRV[gCompactSrcIdxSRV[ai]].preciseMaxY - y0);
                            if (stepY >= 0.25 && stepY <= 1.25)
                                maxCurb = max(maxCurb, stepY);
                        }
                    }
                }

                float avgNormalDiff = connCount > 0 ? sumNormalDiff / (float)connCount : 0.0;
                float rough = 0.75 * avgNormalDiff + 0.65 * intraVar;
                uint roughQ = (uint)clamp(round(saturate(rough * 0.25) * 65535.0), 0.0, 65535.0);

                GpuCompactMetrics outM;
                outM.packedRoughCurb = roughQ;
                outM.packedNormalAndVar = ms0.packedNormalAndVar;
                gCompactMetricsUAV[si] = outM;
                gCurbOut[si] = asuint(maxCurb);
            }
        }

        Buffer<uint> gCurbIn : register(t3);
        Buffer<uint> gCounterDilate : register(t4);

        [numthreads(8, 8, 1)]
        void csDilateCurbPass1(uint3 DTid : SV_DispatchThreadID)
        {
            if (DTid.x >= cWidth || DTid.y >= cHeight)
                return;
            if ((gCounterDilate[1] & 31u) != 0u)
                return;

            uint cellIdx = DTid.y * cWidth + DTid.x;
            uint packed = gCompactCellRangeSRV[cellIdx];
            uint count = packed & 0xFFu;
            if (count == 0u)
                return;

            uint baseIdx = packed >> 8;
            for (uint i = 0u; i < count; ++i)
            {
                uint si = baseIdx + i;
                if (gCompactAreasSRV[si] == 0u)
                {
                    gErodeOut[si] = 0u;
                    continue;
                }

                float c = asfloat(gCurbIn[si]);
                int con = gCompactSpansSRV[si].con;

                int c0 = con & 0x3F;
                if (c0 != RC_NOT_CONNECTED)
                    c = max(c, asfloat(gCurbIn[(gCompactCellRangeSRV[cellIdx - 1u] >> 8) + (uint)c0]));
                int c1 = (con >> 6) & 0x3F;
                if (c1 != RC_NOT_CONNECTED)
                    c = max(c, asfloat(gCurbIn[(gCompactCellRangeSRV[cellIdx + cWidth] >> 8) + (uint)c1]));
                int c2 = (con >> 12) & 0x3F;
                if (c2 != RC_NOT_CONNECTED)
                    c = max(c, asfloat(gCurbIn[(gCompactCellRangeSRV[cellIdx + 1u] >> 8) + (uint)c2]));
                int c3 = (con >> 18) & 0x3F;
                if (c3 != RC_NOT_CONNECTED)
                    c = max(c, asfloat(gCurbIn[(gCompactCellRangeSRV[cellIdx - cWidth] >> 8) + (uint)c3]));

                gErodeOut[si] = asuint(c);
            }
        }

        [numthreads(8, 8, 1)]
        void csDilateCurbPass2(uint3 DTid : SV_DispatchThreadID)
        {
            if (DTid.x >= cWidth || DTid.y >= cHeight)
                return;
            if ((gCounterDilate[1] & 31u) != 0u)
                return;

            uint cellIdx = DTid.y * cWidth + DTid.x;
            uint packed = gCompactCellRangeSRV[cellIdx];
            uint count = packed & 0xFFu;
            if (count == 0u)
                return;

            uint baseIdx = packed >> 8;
            for (uint i = 0u; i < count; ++i)
            {
                uint si = baseIdx + i;
                if (gCompactAreasSRV[si] == 0u)
                    continue;

                float c = asfloat(gCurbIn[si]);
                int con = gCompactSpansSRV[si].con;

                int c0 = con & 0x3F;
                if (c0 != RC_NOT_CONNECTED)
                    c = max(c, asfloat(gCurbIn[(gCompactCellRangeSRV[cellIdx - 1u] >> 8) + (uint)c0]));
                int c1 = (con >> 6) & 0x3F;
                if (c1 != RC_NOT_CONNECTED)
                    c = max(c, asfloat(gCurbIn[(gCompactCellRangeSRV[cellIdx + cWidth] >> 8) + (uint)c1]));
                int c2 = (con >> 12) & 0x3F;
                if (c2 != RC_NOT_CONNECTED)
                    c = max(c, asfloat(gCurbIn[(gCompactCellRangeSRV[cellIdx + 1u] >> 8) + (uint)c2]));
                int c3 = (con >> 18) & 0x3F;
                if (c3 != RC_NOT_CONNECTED)
                    c = max(c, asfloat(gCurbIn[(gCompactCellRangeSRV[cellIdx - cWidth] >> 8) + (uint)c3]));

                uint curbQ = (uint)clamp(round(saturate(c * 0.25) * 65535.0), 0.0, 65535.0);
                uint packedRC = (gCompactMetricsUAV[si].packedRoughCurb & 0xFFFFu) | (curbQ << 16);
                gCompactMetricsUAV[si].packedRoughCurb = packedRC;
            }
        }
        """;

    private static readonly string EsdfComputeShaderSource = TileConstantsHlsl + """
        #define ESDF_2D_RES 256
        #define ESDF_INF 0x0FFFFFFFu

        struct GpuCompactSpan
        {
            int y;
            int reg;
            int con;
            int h;
        };

        // ---- 2D ESDF ----
        Buffer<uint> gCompactCellRange : register(t0);
        StructuredBuffer<GpuCompactSpan> gCompactSpans : register(t1);
        Buffer<uint> gCompactAreas : register(t2);
        Buffer<uint> gCounter2D : register(t3);

        RWBuffer<uint> gEsdf2DTmp : register(u0);
        RWBuffer<uint> gEsdfMeta : register(u1);

        [numthreads(8, 8, 1)]
        void csEsdf2D_Seed(uint3 DTid : SV_DispatchThreadID)
        {
            uint tx = DTid.x;
            uint tz = DTid.y;
            if (tx >= ESDF_2D_RES || tz >= ESDF_2D_RES)
                return;

            if ((gCounter2D[1] & 31u) != 0u)
                return;

            int bs = (int)cBorderSize;
            int innerW = (int)cWidth - 2 * bs;
            int innerH = (int)cHeight - 2 * bs;
            if (innerW <= 0 || innerH <= 0)
            {
                gEsdf2DTmp[tz * ESDF_2D_RES + tx] = 0u;
                return;
            }

            int gx0 = clamp(bs + ((int)tx * innerW) / ESDF_2D_RES, bs, (int)cWidth - bs - 1);
            int gx1 = clamp(bs + max(((int)tx * innerW) / ESDF_2D_RES, (((int)tx + 1) * innerW - 1) / ESDF_2D_RES), gx0, (int)cWidth - bs - 1);
            int gz0 = clamp(bs + ((int)tz * innerH) / ESDF_2D_RES, bs, (int)cHeight - bs - 1);
            int gz1 = clamp(bs + max(((int)tz * innerH) / ESDF_2D_RES, (((int)tz + 1) * innerH - 1) / ESDF_2D_RES), gz0, (int)cHeight - bs - 1);

            bool hasAnyWalkable = false;
            bool isBoundaryOrEmpty = false;

            for (int gz = gz0; gz <= gz1; ++gz)
            {
                uint rowBase = (uint)gz * cWidth;
                for (int gx = gx0; gx <= gx1; ++gx)
                {
                    uint packed = gCompactCellRange[rowBase + (uint)gx];
                    uint count = packed & 0xFFu;
                    uint offset = packed >> 8;
                    bool cellWalkable = false;

                    for (uint i = 0u; i < count; ++i)
                    {
                        uint si = offset + i;
                        if (gCompactAreas[si] == 0u)
                            continue;

                        cellWalkable = true;
                        hasAnyWalkable = true;
                        int con = gCompactSpans[si].con;
                        if ((con & 0x3F) == 63 || ((con >> 6) & 0x3F) == 63 || ((con >> 12) & 0x3F) == 63 || ((con >> 18) & 0x3F) == 63)
                        {
                            isBoundaryOrEmpty = true;
                            break;
                        }
                    }

                    if (!cellWalkable)
                        isBoundaryOrEmpty = true;
                }
            }

            uint metaFlags = (hasAnyWalkable ? 1u : 0u) | (isBoundaryOrEmpty ? 2u : 0u);
            if (metaFlags != 0u)
                InterlockedOr(gEsdfMeta[0], metaFlags);

            gEsdf2DTmp[tz * ESDF_2D_RES + tx] = isBoundaryOrEmpty ? 0u : ESDF_INF;
        }

        Buffer<uint> gEsdfMetaIn : register(t0);
        Buffer<uint> gCounter2DIn : register(t1);

        groupshared uint sCol2D[256];

        [numthreads(256, 1, 1)]
        void csEsdf2D_PassZ(uint3 Gid : SV_GroupID, uint3 GTid : SV_GroupThreadID)
        {
            if ((gCounter2DIn[1] & 31u) != 0u || (gEsdfMetaIn[0] & 3u) != 3u)
                return;

            uint tx = Gid.x;
            uint tz = GTid.x;
            sCol2D[tz] = gEsdf2DTmp[tz * ESDF_2D_RES + tx];
            GroupMemoryBarrierWithGroupSync();

            uint best = ESDF_INF;
            int r = (int)cEsdf2DRadius;
            int z0 = max(0, (int)tz - r);
            int z1 = min(255, (int)tz + r);
            for (int z = z0; z <= z1; ++z)
            {
                if (sCol2D[z] == 0u)
                {
                    uint dz = (uint)abs((int)tz - z);
                    best = min(best, dz * dz);
                }
            }

            gEsdf2DTmp[tz * ESDF_2D_RES + tx] = best;
        }

        Buffer<uint> gEsdf2DTmpIn : register(t0);
        Buffer<uint> gEsdfMetaInX : register(t1);
        Buffer<uint> gCounter2DInX : register(t2);
        RWBuffer<uint> gEsdf2DOut : register(u0);

        groupshared uint sRow2D[256];
        groupshared uint sByte2D[256];

        [numthreads(256, 1, 1)]
        void csEsdf2D_PassX(uint3 Gid : SV_GroupID, uint3 GTid : SV_GroupThreadID)
        {
            if ((gCounter2DInX[1] & 31u) != 0u || (gEsdfMetaInX[0] & 3u) != 3u)
                return;

            uint tz = Gid.x;
            uint tx = GTid.x;
            sRow2D[tx] = gEsdf2DTmpIn[tz * ESDF_2D_RES + tx];
            GroupMemoryBarrierWithGroupSync();

            uint best = ESDF_INF;
            int r = (int)cEsdf2DRadius;
            int x0 = max(0, (int)tx - r);
            int x1 = min(255, (int)tx + r);
            for (int x = x0; x <= x1; ++x)
            {
                uint v = sRow2D[x];
                if (v < ESDF_INF)
                {
                    uint dx = (uint)abs((int)tx - x);
                    best = min(best, v + dx * dx);
                }
            }

            uint maxDistSq = (uint)(r * r);
            float scale = (cEsdf2DTexelSize / cEsdf2DMaxDist) * 255.0;
            uint q = best >= maxDistSq ? 255u : min(255u, (uint)round(sqrt((float)best) * scale));
            sByte2D[tx] = q;
            GroupMemoryBarrierWithGroupSync();

            if ((tx & 3u) == 0u)
            {
                uint packed = sByte2D[tx] | (sByte2D[tx + 1u] << 8) | (sByte2D[tx + 2u] << 16) | (sByte2D[tx + 3u] << 24);
                gEsdf2DOut[(tz * ESDF_2D_RES + tx) >> 2] = packed;
            }
        }

        // ---- 3D ESDF ----
        Buffer<uint> gVoxelBitsIn : register(t0);
        Buffer<uint> gCounter3DBounds : register(t1);
        RWBuffer<uint> gEsdfMeta3DBounds : register(u0);

        [numthreads(64, 1, 1)]
        void csEsdf3D_Bounds(uint3 DTid : SV_DispatchThreadID)
        {
            if ((gCounter3DBounds[1] & 31u) != 0u)
                return;

            uint totalWords = (cVoxNumX * cVoxNumY * cVoxNumZ + 31u) >> 5;
            uint idx = DTid.x;
            if (idx >= totalWords)
                return;

            uint w = gVoxelBitsIn[idx];
            if (w == 0u)
                return;

            uint lowBit = firstbitlow(w);
            uint highBit = firstbithigh(w);
            uint yLow, yHigh;

            if ((cVoxNumY & 31u) == 0u)
            {
                uint wordsPerCol = cVoxNumY >> 5;
                uint wy = idx % wordsPerCol;
                yLow = ((wy << 5) + lowBit) / cEsdf3DStride;
                yHigh = ((wy << 5) + highBit) / cEsdf3DStride;
            }
            else
            {
                yLow = (((idx << 5) + lowBit) % cVoxNumY) / cEsdf3DStride;
                yHigh = (((idx << 5) + highBit) % cVoxNumY) / cEsdf3DStride;
            }

            InterlockedOr(gEsdfMeta3DBounds[0], 4u);
            InterlockedMax(gEsdfMeta3DBounds[1], 0xFFFFu - yLow);
            InterlockedMax(gEsdfMeta3DBounds[2], yHigh);
        }

        void ComputeSlabBounds3D(uint minSolidY, uint maxSolidY, out int slabMinY, out int slabY)
        {
            int ny = (int)cEsdf3DNy;
            int padBelow = max(4, (int)ceil(8.0 / cEsdf3DVoxelSize));
            int padAbove = max(8, (int)ceil(24.0 / cEsdf3DVoxelSize));
            slabMinY = max(0, (int)minSolidY - padBelow);
            int slabMaxY = min(ny - 1, (int)maxSolidY + padAbove);
            slabY = ((slabMaxY - slabMinY + 1 + 3) / 4) * 4;
            slabY = min(ny - slabMinY, max(4, slabY));
            if ((slabY & 3) != 0)
            {
                slabMinY = max(0, slabMinY - (4 - (slabY & 3)));
                slabY = min(ny - slabMinY, (slabY + 3) & ~3);
            }
        }

        bool IsDownsampledVoxelSolid(uint x, uint y, uint z)
        {
            if (cEsdf3DStride == 1u)
            {
                uint vIdx = (z * cVoxNumX + x) * cVoxNumY + y;
                return (gVoxelBitsIn[vIdx >> 5] & (1u << (vIdx & 31u))) != 0u;
            }

            uint rz0 = z * cEsdf3DStride;
            uint rx0 = x * cEsdf3DStride;
            uint ry0 = y * cEsdf3DStride;
            uint ry1 = min(cVoxNumY, ry0 + cEsdf3DStride);
            for (uint rz = rz0; rz < rz0 + cEsdf3DStride; ++rz)
            {
                for (uint rx = rx0; rx < rx0 + cEsdf3DStride; ++rx)
                {
                    uint colBase = (rz * cVoxNumX + rx) * cVoxNumY;
                    for (uint ry = ry0; ry < ry1; ++ry)
                    {
                        uint vIdx = colBase + ry;
                        if ((gVoxelBitsIn[vIdx >> 5] & (1u << (vIdx & 31u))) != 0u)
                            return true;
                    }
                }
            }
            return false;
        }

        Buffer<uint> gEsdfMeta3D : register(t1);
        Buffer<uint> gCounter3D : register(t2);
        RWBuffer<uint> gEsdf3DTmpA : register(u0);

        groupshared uint sRow3D[64];

        [numthreads(64, 1, 1)]
        void csEsdf3D_PassX(uint3 Gid : SV_GroupID, uint3 GTid : SV_GroupThreadID)
        {
            if ((gCounter3D[1] & 31u) != 0u || (gEsdfMeta3D[0] & 4u) == 0u)
                return;

            int slabMinY, slabY;
            uint minSolidY = 0xFFFFu - gEsdfMeta3D[1];
            ComputeSlabBounds3D(minSolidY, gEsdfMeta3D[2], slabMinY, slabY);
            uint y = Gid.y;
            if ((int)y < slabMinY || (int)y >= slabMinY + slabY)
                return;

            uint z = Gid.x;
            uint x = GTid.x;
            sRow3D[x] = (x < cEsdf3DNx && IsDownsampledVoxelSolid(x, y, z)) ? 1u : 0u;
            GroupMemoryBarrierWithGroupSync();

            if (x >= cEsdf3DNx)
                return;

            uint best = ESDF_INF;
            int r = (int)cEsdf3DRadius;
            int x0 = max(0, (int)x - r);
            int x1 = min((int)cEsdf3DNx - 1, (int)x + r);
            for (int sx = x0; sx <= x1; ++sx)
            {
                if (sRow3D[sx] != 0u)
                {
                    uint dx = (uint)abs((int)x - sx);
                    best = min(best, dx * dx);
                }
            }

            gEsdf3DTmpA[(z * cEsdf3DNx + x) * cEsdf3DNy + y] = best;
        }

        Buffer<uint> gEsdf3DTmpAIn : register(t0);
        RWBuffer<uint> gEsdf3DTmpB : register(u0);

        groupshared uint sCol3D[64];

        [numthreads(64, 1, 1)]
        void csEsdf3D_PassZ(uint3 Gid : SV_GroupID, uint3 GTid : SV_GroupThreadID)
        {
            if ((gCounter3D[1] & 31u) != 0u || (gEsdfMeta3D[0] & 4u) == 0u)
                return;

            int slabMinY, slabY;
            uint minSolidY = 0xFFFFu - gEsdfMeta3D[1];
            ComputeSlabBounds3D(minSolidY, gEsdfMeta3D[2], slabMinY, slabY);
            uint y = Gid.y;
            if ((int)y < slabMinY || (int)y >= slabMinY + slabY)
                return;

            uint x = Gid.x;
            uint z = GTid.x;
            sCol3D[z] = z < cEsdf3DNx ? gEsdf3DTmpAIn[(z * cEsdf3DNx + x) * cEsdf3DNy + y] : ESDF_INF;
            GroupMemoryBarrierWithGroupSync();

            if (z >= cEsdf3DNx)
                return;

            uint best = ESDF_INF;
            int r = (int)cEsdf3DRadius;
            int z0 = max(0, (int)z - r);
            int z1 = min((int)cEsdf3DNx - 1, (int)z + r);
            for (int sz = z0; sz <= z1; ++sz)
            {
                uint v = sCol3D[sz];
                if (v < ESDF_INF)
                {
                    uint dz = (uint)abs((int)z - sz);
                    best = min(best, v + dz * dz);
                }
            }

            gEsdf3DTmpB[(z * cEsdf3DNx + x) * cEsdf3DNy + y] = best;
        }

        Buffer<uint> gEsdf3DTmpBIn : register(t0);
        RWBuffer<uint> gEsdf3DOut : register(u0);

        groupshared uint sY3D[192];
        groupshared uint sByte3D[64];

        [numthreads(64, 1, 1)]
        void csEsdf3D_PassY(uint3 Gid : SV_GroupID, uint3 GTid : SV_GroupThreadID)
        {
            if ((gCounter3D[1] & 31u) != 0u || (gEsdfMeta3D[0] & 4u) == 0u)
                return;

            int slabMinY, slabY;
            uint minSolidY = 0xFFFFu - gEsdfMeta3D[1];
            ComputeSlabBounds3D(minSolidY, gEsdfMeta3D[2], slabMinY, slabY);
            int lyChunk = (int)Gid.z * 64;
            if (lyChunk >= slabY)
                return;

            uint x = Gid.x;
            uint z = Gid.y;
            uint colBase = (z * cEsdf3DNx + x) * cEsdf3DNy;
            int r = (int)cEsdf3DRadius;
            uint needed = 64u + 2u * (uint)r;

            for (uint slot = GTid.x; slot < needed; slot += 64u)
            {
                int srcLy = lyChunk + (int)slot - r;
                int srcGy = slabMinY + srcLy;
                sY3D[slot] = (srcLy >= 0 && srcLy < slabY) ? gEsdf3DTmpBIn[colBase + (uint)srcGy] : ESDF_INF;
            }
            GroupMemoryBarrierWithGroupSync();

            int ly = lyChunk + (int)GTid.x;
            if (ly < slabY)
            {
                int center = (int)GTid.x + r;
                uint best = ESDF_INF;
                for (int dy = -r; dy <= r; ++dy)
                {
                    uint v = sY3D[center + dy];
                    if (v < ESDF_INF)
                        best = min(best, v + (uint)(dy * dy));
                }

                uint maxDistSq = (uint)(r * r);
                float scale = (cEsdf3DVoxelSize / cEsdf3DMaxDist) * 255.0;
                uint q = best >= maxDistSq ? 255u : min(255u, (uint)round(sqrt((float)best) * scale));
                sByte3D[GTid.x] = q;
            }
            else
            {
                sByte3D[GTid.x] = 0u;
            }
            GroupMemoryBarrierWithGroupSync();

            if ((GTid.x & 3u) == 0u && ly < slabY)
            {
                uint packed = sByte3D[GTid.x] | (sByte3D[GTid.x + 1u] << 8) | (sByte3D[GTid.x + 2u] << 16) | (sByte3D[GTid.x + 3u] << 24);
                gEsdf3DOut[((z * cEsdf3DNx + x) * (uint)slabY + (uint)ly) >> 2] = packed;
            }
        }
        """;
}
