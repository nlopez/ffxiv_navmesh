using DotRecast.Recast;
using FFXIVClientStructs.FFXIV.Common.Component.BGCollision.Math;
using Navmesh.NavVolume;
using SharpDX.Direct3D;
using SharpDX.Direct3D11;
using SharpDX.DXGI;
using SharpDX.Mathematics.Interop;
using System;
using System.Collections;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.InteropServices;
using Buffer = SharpDX.Direct3D11.Buffer;

namespace Navmesh.Gpu;

/// <summary>
/// Orthographic D3D11 GPU voxelizer + compute-shader span merger.
/// Rasterizes BGCollision triangles into a per-pixel linked list (PPLL) at sub-millisecond speed,
/// merges spans on the GPU, populates RcHeightfield + Voxelizer, and preserves surface normals
/// and exact top heights in GpuSurfaceField.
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

    [StructLayout(LayoutKind.Sequential)]
    private struct GpuMergedSpan
    {
        public int Smin;
        public int Smax;
        public uint Area;
        public uint PackedNormalAndVar;
        public float PreciseMaxY;
    }

    private readonly record struct PartEntry(int FirstVertex, int FirstIndex, int IndexCount, int PrimFlagsOffset);
    private sealed record MeshBatch(SceneExtractor.Mesh Mesh, List<PartEntry> Parts);

    private readonly GpuComputeDevice _gpu;
    private readonly int _width;
    private readonly int _height;
    private readonly int _voxNumX;
    private readonly int _voxNumY;
    private readonly int _voxNumZ;
    private readonly bool _hasVolume;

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
    private readonly UnorderedAccessView _counterUav;
    private readonly Buffer _counterStaging;

    private readonly Buffer _cellRangeBuffer;
    private readonly UnorderedAccessView _cellRangeUav;
    private readonly Buffer _cellRangeStaging;

    private Buffer _mergedSpanBuffer;
    private UnorderedAccessView _mergedSpanUav;
    private Buffer _mergedSpanStaging;
    private int _mergedCapacity;

    private readonly Buffer? _voxelBitsBuffer;
    private readonly UnorderedAccessView? _voxelBitsUav;
    private readonly Buffer? _voxelBitsStaging;
    private readonly int _voxelWordCount;

    // CPU-side scratch reused under _gpu.SyncRoot
    private InstanceData[] _instanceScratch = new InstanceData[1024];
    private readonly uint[] _cellRangeScratch;
    private GpuMergedSpan[] _mergedSpanScratch = new GpuMergedSpan[262144];
    private int[]? _voxelWordsScratch;
    private volatile bool _disposed;

    public GpuVoxelizer(
        GpuComputeDevice gpu,
        SceneExtractor scene,
        int tileWidthCells,
        int tileHeightCells,
        int voxNumX,
        int voxNumY,
        int voxNumZ,
        bool hasVolume)
        : this(gpu, scene.Meshes, tileWidthCells, tileHeightCells, voxNumX, voxNumY, voxNumZ, hasVolume)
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
        bool hasVolume)
    {
        _gpu = gpu;
        _width = tileWidthCells;
        _height = tileHeightCells;
        _voxNumX = voxNumX;
        _voxNumY = voxNumY;
        _voxNumZ = voxNumZ;
        _hasVolume = hasVolume;

        var allVerts = new List<Vector3>(65536);
        var allIndices = new List<uint>(131072);
        var allPrimFlags = new List<uint>(65536);

        foreach (var mesh in meshes.Values)
        {
            if (mesh.Instances.Count == 0 || mesh.Parts.Count == 0)
                continue;

            var parts = new List<PartEntry>(mesh.Parts.Count);
            foreach (var part in mesh.Parts)
            {
                if (part.Vertices.Count == 0 || part.Primitives.Count == 0)
                    continue;

                int firstVert = allVerts.Count;
                allVerts.AddRange(part.Vertices);

                int firstIdx = allIndices.Count;
                int primFlagsOffset = allPrimFlags.Count;
                foreach (var p in part.Primitives)
                {
                    allIndices.Add((uint)p.V1);
                    allIndices.Add((uint)p.V2);
                    allIndices.Add((uint)p.V3);
                    allPrimFlags.Add((uint)p.Flags);
                }

                parts.Add(new PartEntry(firstVert, firstIdx, part.Primitives.Count * 3, primFlagsOffset));
            }

            if (parts.Count > 0)
                _batches.Add(new MeshBatch(mesh, parts));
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

        var vertArr = allVerts.ToArray();
        fixed (Vector3* vp = vertArr)
        {
            _vertexBuffer = new Buffer(gpu.Device, (nint)vp, new BufferDescription
            {
                SizeInBytes = vertArr.Length * sizeof(Vector3),
                Usage = ResourceUsage.Immutable,
                BindFlags = BindFlags.VertexBuffer,
            });
        }

        var idxArr = allIndices.ToArray();
        fixed (uint* ip = idxArr)
        {
            _indexBuffer = new Buffer(gpu.Device, (nint)ip, new BufferDescription
            {
                SizeInBytes = idxArr.Length * sizeof(uint),
                Usage = ResourceUsage.Immutable,
                BindFlags = BindFlags.IndexBuffer,
            });
        }

        _primFlagsBuffer = gpu.CreateStructuredBuffer<uint>(allPrimFlags.ToArray(), out _primFlagsSrv);

        _instanceCapacity = 2048;
        _instanceBuffer = CreateDynamicInstanceBuffer(_instanceCapacity);

        (_vs, var vsBytes) = gpu.CompileVertexShader(RasterShaderSource, "vs");
        _gs = gpu.CompileGeometryShader(RasterShaderSource, "gs");
        _ps = gpu.CompilePixelShader(RasterShaderSource, "ps");
        _csMerge = gpu.CompileComputeShader(MergeShaderSource, "cs");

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
        _cellRangeScratch = new uint[numCells];

        _headBuffer = gpu.CreateTypedUIntBuffer(numCells, out _headSrv, out _headUav);

        _nodeCapacity = InitialNodeCapacity;
        _nodeBuffer = gpu.CreateRWStructuredBuffer<GpuFragmentNode>(_nodeCapacity, out _nodeSrv, out _nodeUav);

        _counterBuffer = gpu.CreateTypedUIntBuffer(4, out _, out _counterUav);
        _counterStaging = gpu.CreateStagingBuffer(4 * sizeof(uint));

        _cellRangeBuffer = gpu.CreateTypedUIntBuffer(numCells, out _, out _cellRangeUav);
        _cellRangeStaging = gpu.CreateStagingBuffer(numCells * sizeof(uint));

        _mergedCapacity = InitialMergedCapacity;
        _mergedSpanBuffer = gpu.CreateRWStructuredBuffer<GpuMergedSpan>(_mergedCapacity, out _, out _mergedSpanUav);
        _mergedSpanStaging = gpu.CreateStagingBuffer(_mergedCapacity * sizeof(GpuMergedSpan));

        if (_hasVolume)
        {
            int totalVoxels = _voxNumX * _voxNumY * _voxNumZ;
            _voxelWordCount = (totalVoxels + 31) / 32;
            _voxelBitsBuffer = gpu.CreateTypedUIntBuffer(_voxelWordCount, out _, out _voxelBitsUav);
            _voxelBitsStaging = gpu.CreateStagingBuffer(_voxelWordCount * sizeof(uint));
            _voxelWordsScratch = new int[_voxelWordCount];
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
        if (_disposed)
            return false;

        lock (_gpu.SyncRoot)
        {
            if (_disposed || _gpu.IsDisposed)
                return false;
            return RasterizeTileLocked(shf, walkableNormalThreshold, walkableClimbVoxels, minSpanGap, fillInteriors, vox, out surfaceField);
        }
    }

    private unsafe bool RasterizeTileLocked(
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
        int maxY = (int)((bmax.Y - bmin.Y) / shf.ch);

        // Gather overlapping instances per batch
        var visibleBatches = new List<(MeshBatch Batch, int FirstInst, int InstCount)>();
        int totalVisibleInsts = 0;

        foreach (var batch in _batches)
        {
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
                visibleBatches.Add((batch, firstInst, instCount));
        }

        if (totalVisibleInsts == 0)
        {
            surfaceField = new GpuSurfaceField(_width, _height, shf.cs, shf.ch, bmin.Y, new uint[_width * _height], []);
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
            fixed (InstanceData* src = _instanceScratch)
                System.Buffer.MemoryCopy(src, (void*)mapBox.DataPointer, _instanceCapacity * sizeof(InstanceData), totalVisibleInsts * sizeof(InstanceData));
        }
        finally
        {
            _gpu.Context.UnmapSubresource(_instanceBuffer, 0);
        }

        for (int attempt = 0; attempt < 2; ++attempt)
        {
            var ctx = _gpu.Context;
            ctx.ClearState();

            _gpu.UpdateConstantBuffer(_cbTile, new TileConstants
            {
                BMin = bmin,
                CellSize = shf.cs,
                BMax = bmax,
                CellHeight = shf.ch,
                InvCellSize = 1.0f / shf.cs,
                InvCellHeight = 1.0f / shf.ch,
                WalkableNormalY = walkableNormalThreshold,
                HasVolume = (uint)(_hasVolume && vox != null ? 1 : 0),
                Width = (uint)_width,
                Height = (uint)_height,
                MaxY = (uint)maxY,
                BorderSize = (uint)shf.borderSize,
                MinSpanGap = (uint)minSpanGap,
                WalkableClimb = (uint)walkableClimbVoxels,
                MaxNodes = (uint)_nodeCapacity,
                MaxMergedSpans = (uint)_mergedCapacity,
                VoxNumX = (uint)_voxNumX,
                VoxNumY = (uint)_voxNumY,
                VoxNumZ = (uint)_voxNumZ,
                FillInteriors = fillInteriors ? 1u : 0u,
            });

            ctx.ClearUnorderedAccessView(_headUav, new RawInt4(-1, -1, -1, -1));
            ctx.ClearUnorderedAccessView(_counterUav, new RawInt4(0, 0, 0, 0));

            // 1. Orthographic PPLL Rasterization Pass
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
            foreach (var (batch, firstInst, instCount) in visibleBatches)
            {
                foreach (var part in batch.Parts)
                {
                    _gpu.UpdateConstantBuffer(_cbDraw, new DrawConstants
                    {
                        PrimFlagsOffset = (uint)part.PrimFlagsOffset,
                        MeshBatchTag = batchOrdinal,
                    });
                    ctx.DrawIndexedInstanced(part.IndexCount, instCount, part.FirstIndex, part.FirstVertex, firstInst);
                }
                batchOrdinal++;
            }

            ctx.OutputMerger.ResetTargets();
            ctx.GeometryShader.Set(null);
            ctx.PixelShader.Set(null);

            Span<uint> counters = stackalloc uint[4];
            _gpu.Readback(_counterBuffer, _counterStaging, counters);
            if ((counters[1] & 1u) != 0)
            {
                if (attempt == 0 && _nodeCapacity < MaxNodeCapacity)
                {
                    int newCap = Math.Min(MaxNodeCapacity, Math.Max(_nodeCapacity * 2, (int)counters[0] + 1024));
                    _nodeSrv.Dispose();
                    _nodeUav.Dispose();
                    _nodeBuffer.Dispose();
                    _nodeCapacity = newCap;
                    _nodeBuffer = _gpu.CreateRWStructuredBuffer<GpuFragmentNode>(_nodeCapacity, out _nodeSrv, out _nodeUav);
                    continue;
                }
                return false;
            }

            // 2. GPU Compute Span Merge + Volume Bit-Packing
            ctx.ClearUnorderedAccessView(_counterUav, new RawInt4(0, 0, 0, 0));
            ctx.ClearUnorderedAccessView(_cellRangeUav, new RawInt4(0, 0, 0, 0));
            if (_hasVolume && vox != null && _voxelBitsUav != null)
                ctx.ClearUnorderedAccessView(_voxelBitsUav, new RawInt4(0, 0, 0, 0));

            ctx.ComputeShader.Set(_csMerge);
            ctx.ComputeShader.SetConstantBuffer(0, _cbTile);
            ctx.ComputeShader.SetShaderResource(0, _headSrv);
            ctx.ComputeShader.SetShaderResource(1, _nodeSrv);
            ctx.ComputeShader.SetUnorderedAccessViews(0, [_cellRangeUav, _mergedSpanUav, _counterUav, _voxelBitsUav]);

            ctx.Dispatch((_width + 7) / 8, (_height + 7) / 8, 1);

            ctx.ComputeShader.SetUnorderedAccessViews(0, [null, null, null, null]);
            ctx.ComputeShader.SetShaderResources(0, [null, null]);

            _gpu.Readback(_counterBuffer, _counterStaging, counters);
            if ((counters[1] & 2u) != 0)
            {
                // A column exceeded MAX_COL_FRAGS; safely fall back to CPU rasterizer
                return false;
            }
            if ((counters[1] & 1u) != 0)
            {
                if (attempt == 0 && _mergedCapacity < MaxMergedCapacity)
                {
                    int newCap = Math.Min(MaxMergedCapacity, Math.Max(_mergedCapacity * 2, (int)counters[0] + 1024));
                    _mergedSpanUav.Dispose();
                    _mergedSpanBuffer.Dispose();
                    _mergedSpanStaging.Dispose();
                    _mergedCapacity = newCap;
                    _mergedSpanBuffer = _gpu.CreateRWStructuredBuffer<GpuMergedSpan>(_mergedCapacity, out _, out _mergedSpanUav);
                    _mergedSpanStaging = _gpu.CreateStagingBuffer(_mergedCapacity * sizeof(GpuMergedSpan));
                    continue;
                }
                return false;
            }

            int totalMerged = (int)counters[0];
            _gpu.Readback(_cellRangeBuffer, _cellRangeStaging, _cellRangeScratch.AsSpan());

            if (totalMerged > _mergedSpanScratch.Length)
                _mergedSpanScratch = new GpuMergedSpan[Math.Max(_mergedSpanScratch.Length * 2, totalMerged)];

            if (totalMerged > 0)
                _gpu.Readback(_mergedSpanBuffer, _mergedSpanStaging, _mergedSpanScratch.AsSpan(0, totalMerged));

            if (_hasVolume && vox != null && _voxelBitsBuffer != null && _voxelBitsStaging != null && _voxelWordsScratch != null)
            {
                _gpu.Readback(_voxelBitsBuffer, _voxelBitsStaging, _voxelWordsScratch.AsSpan());
                vox.Contents = new BitArray(_voxelWordsScratch);
            }

            // 3. Populate RcHeightfield + GpuSurfaceField
            var semantics = new GpuSurfaceField.SpanSemantics[totalMerged];
            int numCells = _width * _height;
            for (int cellIdx = 0; cellIdx < numCells; ++cellIdx)
            {
                uint packed = _cellRangeScratch[cellIdx];
                int count = (int)(packed & 0xFFu);
                if (count == 0)
                    continue;

                int offset = (int)(packed >> 8);
                uint prevSpan = 0;
                for (int i = 0; i < count; ++i)
                {
                    int idx = offset + i;
                    ref readonly var ms = ref _mergedSpanScratch[idx];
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

                    semantics[idx] = UnpackSemantics(ms);
                }
            }

            var cellRangesCopy = new uint[numCells];
            Array.Copy(_cellRangeScratch, cellRangesCopy, numCells);
            surfaceField = new GpuSurfaceField(_width, _height, shf.cs, shf.ch, bmin.Y, cellRangesCopy, semantics);
            return true;
        }

        return false;
    }

    private static GpuSurfaceField.SpanSemantics UnpackSemantics(in GpuMergedSpan ms)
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

            _voxelBitsStaging?.Dispose();
            _voxelBitsUav?.Dispose();
            _voxelBitsBuffer?.Dispose();
            _mergedSpanStaging.Dispose();
            _mergedSpanUav.Dispose();
            _mergedSpanBuffer.Dispose();
            _cellRangeStaging.Dispose();
            _cellRangeUav.Dispose();
            _cellRangeBuffer.Dispose();
            _counterStaging.Dispose();
            _counterUav.Dispose();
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

    private const string RasterShaderSource = """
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
        };

        cbuffer DrawConstants : register(b1)
        {
            uint cPrimFlagsOffset;
            uint cMeshBatchTag;
            uint cPad1;
            uint cPad2;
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

        // Exact 3D Sutherland-Hodgman polygon clipper against cell XZ bounds [cx0, cx1] x [cz0, cz1].
        // Eliminates infinite-plane corner extrapolation and vertical-triangle full-AABB Y-extrusion.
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

            // Plane 1: x >= minX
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

            // Plane 2: x <= maxX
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

            // Plane 3: z >= minZ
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

            // Plane 4: z <= maxZ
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
            // Store 8-bit non-zero mesh-instance tag in bottom 8 mantissa bits of preciseY (retaining 15-bit mantissa precision)
            node.preciseYBits = (asuint(preciseY) & 0xFFFFFF00u) | (input.instTag & 0xFFu);
            gNodes[idx] = node;
        }
        """;

    private const string MergeShaderSource = """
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
        };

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

            // Insertion sort ascending by (y0, y1)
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

            // Per-instance Filter.Interiors: pair downward-facing solid bottom shell with matching-instance upward top shell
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

                // Re-sort after interior y0 extensions so merged span walk remains strictly monotonic in y0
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

            uint baseOffset;
            InterlockedAdd(gCounter[0], mergedCount, baseOffset);
            if (baseOffset + mergedCount > cMaxMergedSpans)
            {
                InterlockedOr(gCounter[1], 1u);
                return;
            }

            for (uint m = 0; m < mergedCount; ++m)
                gMergedSpans[baseOffset + m] = merged[m];

            gCellRange[cellIdx] = (baseOffset << 8) | (mergedCount & 0xFFu);
        }
        """;
}
