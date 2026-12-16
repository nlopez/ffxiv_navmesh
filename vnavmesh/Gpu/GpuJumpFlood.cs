using DotRecast.Recast;
using Navmesh.NavVolume;
using SharpDX.Direct3D11;
using System;
using System.Runtime.InteropServices;
using Buffer = SharpDX.Direct3D11.Buffer;

namespace Navmesh.Gpu;

/// <summary>
/// GPU Jump Flooding Algorithm (JFA+1) solver for per-tile 2D walkable-boundary ESDF
/// and 3D flight-volume ESDF, with exact O(N) Felzenszwalb-Huttenlocher CPU fallback.
/// </summary>
public sealed class GpuJumpFlood : IDisposable
{
    public const int Grid2DRes = 256;
    public const float MaxDist2D = 16.0f;
    public const float MaxDist3D = 32.0f;

    [StructLayout(LayoutKind.Sequential)]
    private struct Jfa2DConstants
    {
        public uint Size;
        public uint Step;
        public float TexelSize;
        public float MaxDist;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct Jfa3DConstants
    {
        public uint SizeXZ;
        public uint SizeY;
        public uint Step;
        public float VoxelSize;
        public float MaxDist;
        public uint TotalVoxels;
        public uint Pad0;
        public uint Pad1;
    }

    private readonly GpuComputeDevice? _gpu;

    // 2D GPU resources
    private readonly ComputeShader? _csInit2D;
    private readonly ComputeShader? _csStep2D;
    private readonly ComputeShader? _csFinal2D;
    private readonly Buffer? _cb2D;
    private readonly Buffer? _seed2DBuf;
    private readonly ShaderResourceView? _seed2DSrv;
    private readonly Buffer? _ping2DBuf;
    private readonly ShaderResourceView? _ping2DSrv;
    private readonly UnorderedAccessView? _ping2DUav;
    private readonly Buffer? _pong2DBuf;
    private readonly ShaderResourceView? _pong2DSrv;
    private readonly UnorderedAccessView? _pong2DUav;
    private readonly Buffer? _out2DBuf;
    private readonly UnorderedAccessView? _out2DUav;
    private readonly Buffer? _out2DStaging;

    // 3D GPU resources (lazily sized to tile voxel dimensions)
    private readonly ComputeShader? _csInit3D;
    private readonly ComputeShader? _csStep3D;
    private readonly ComputeShader? _csFinal3D;
    private readonly Buffer? _cb3D;
    private Buffer? _seed3DBuf;
    private ShaderResourceView? _seed3DSrv;
    private int _seed3DWordCap;
    private Buffer? _ping3DBuf;
    private ShaderResourceView? _ping3DSrv;
    private UnorderedAccessView? _ping3DUav;
    private Buffer? _pong3DBuf;
    private ShaderResourceView? _pong3DSrv;
    private UnorderedAccessView? _pong3DUav;
    private Buffer? _out3DBuf;
    private UnorderedAccessView? _out3DUav;
    private Buffer? _out3DStaging;
    private int _voxel3DCap;

    private readonly uint[] _seed2DScratch = new uint[Grid2DRes * Grid2DRes];
    private readonly uint[] _packed2DScratch = new uint[(Grid2DRes * Grid2DRes) / 4];
    private uint[] _seed3DWordsScratch = Array.Empty<uint>();
    private uint[] _packed3DScratch = Array.Empty<uint>();
    private volatile bool _disposed;

    public GpuJumpFlood(GpuComputeDevice? gpu)
    {
        _gpu = gpu;
        if (gpu == null)
            return;

        _csInit2D = gpu.CompileComputeShader(Jfa2DShaderSource, "InitSeed2D");
        _csStep2D = gpu.CompileComputeShader(Jfa2DShaderSource, "StepJfa2D");
        _csFinal2D = gpu.CompileComputeShader(Jfa2DShaderSource, "FinalizeEsdf2D");
        _cb2D = gpu.CreateConstantBuffer<Jfa2DConstants>();

        int num2D = Grid2DRes * Grid2DRes;
        _seed2DBuf = gpu.CreateStructuredBuffer<uint>(new uint[num2D], out _seed2DSrv);
        _ping2DBuf = gpu.CreateRWStructuredBuffer<uint>(num2D, out _ping2DSrv, out _ping2DUav);
        _pong2DBuf = gpu.CreateRWStructuredBuffer<uint>(num2D, out _pong2DSrv, out _pong2DUav);
        _out2DBuf = gpu.CreateRWStructuredBuffer<uint>(num2D / 4, out _, out _out2DUav);
        _out2DStaging = gpu.CreateStagingBuffer((num2D / 4) * sizeof(uint));

        _csInit3D = gpu.CompileComputeShader(Jfa3DShaderSource, "InitSeed3D");
        _csStep3D = gpu.CompileComputeShader(Jfa3DShaderSource, "StepJfa3D");
        _csFinal3D = gpu.CompileComputeShader(Jfa3DShaderSource, "FinalizeEsdf3D");
        _cb3D = gpu.CreateConstantBuffer<Jfa3DConstants>();
    }

    public TileEsdf2D? ComputeTile2D(RcCompactHeightfield chf, float tileWidthWorld)
    {
        if (chf.spanCount <= 0 || chf.width <= 0 || chf.height <= 0)
            return null;

        int bs = chf.borderSize;
        int innerW = chf.width - 2 * bs;
        int innerH = chf.height - 2 * bs;
        if (innerW <= 0 || innerH <= 0)
            return null;

        bool hasAnyWalkable = false;
        bool hasAnySeed = false;

        uint[] seedMask = new uint[Grid2DRes * Grid2DRes];
        for (int tz = 0; tz < Grid2DRes; ++tz)
        {
            int gz0 = bs + (tz * innerH) / Grid2DRes;
            int gz1 = bs + Math.Max((tz * innerH) / Grid2DRes, ((tz + 1) * innerH - 1) / Grid2DRes);
            gz0 = Math.Clamp(gz0, bs, chf.height - bs - 1);
            gz1 = Math.Clamp(gz1, gz0, chf.height - bs - 1);

            for (int tx = 0; tx < Grid2DRes; ++tx)
            {
                int gx0 = bs + (tx * innerW) / Grid2DRes;
                int gx1 = bs + Math.Max((tx * innerW) / Grid2DRes, ((tx + 1) * innerW - 1) / Grid2DRes);
                gx0 = Math.Clamp(gx0, bs, chf.width - bs - 1);
                gx1 = Math.Clamp(gx1, gx0, chf.width - bs - 1);

                bool isBoundaryOrEmpty = false;
                for (int gz = gz0; gz <= gz1 && !isBoundaryOrEmpty; ++gz)
                {
                    for (int gx = gx0; gx <= gx1; ++gx)
                    {
                        ref RcCompactCell cell = ref chf.cells[gx + gz * chf.width];
                        bool cellWalkable = false;
                        for (int i = cell.index, ni = cell.index + cell.count; i < ni; ++i)
                        {
                            if (chf.areas[i] == RcConstants.RC_NULL_AREA)
                                continue;

                            cellWalkable = true;
                            hasAnyWalkable = true;
                            ref RcCompactSpan s = ref chf.spans[i];
                            for (int dir = 0; dir < 4; ++dir)
                            {
                                if (RcCommons.GetCon(ref s, dir) == RcConstants.RC_NOT_CONNECTED)
                                {
                                    isBoundaryOrEmpty = true;
                                    break;
                                }
                            }
                            if (isBoundaryOrEmpty)
                                break;
                        }

                        if (!cellWalkable)
                        {
                            isBoundaryOrEmpty = true;
                            break;
                        }
                    }
                }

                if (isBoundaryOrEmpty)
                {
                    seedMask[tz * Grid2DRes + tx] = 1u;
                    hasAnySeed = true;
                }
            }
        }

        if (!hasAnyWalkable)
            return null;

        byte[] data = new byte[Grid2DRes * Grid2DRes];
        if (!hasAnySeed)
        {
            Array.Fill(data, (byte)255);
            return new TileEsdf2D(Grid2DRes, MaxDist2D, data);
        }

        float texelSize = tileWidthWorld / Grid2DRes;
        bool ranGpu = false;
        if (_gpu != null && !_disposed)
        {
            lock (_gpu.SyncRoot)
            {
                if (!_disposed && !_gpu.IsDisposed)
                {
                    RunGpu2D(seedMask, texelSize, data);
                    ranGpu = true;
                }
            }
        }
        if (!ranGpu)
        {
            ComputeTile2DCpu(seedMask, Grid2DRes, texelSize, MaxDist2D, data);
        }

        return new TileEsdf2D(Grid2DRes, MaxDist2D, data);
    }

    private void RunGpu2D(uint[] seedMask, float texelSize, byte[] outData)
    {
        var gpu = _gpu!;
        var ctx = gpu.Context;
        ctx.ClearState();

        gpu.UploadBuffer<uint>(_seed2DBuf!, seedMask);
        var consts = new Jfa2DConstants
        {
            Size = Grid2DRes,
            Step = 0,
            TexelSize = texelSize,
            MaxDist = MaxDist2D,
        };
        gpu.UpdateConstantBuffer(_cb2D!, consts);

        int groups = (Grid2DRes + 7) / 8;
        ctx.ComputeShader.SetConstantBuffer(0, _cb2D);

        // Init
        ctx.ComputeShader.Set(_csInit2D);
        ctx.ComputeShader.SetShaderResource(0, _seed2DSrv);
        ctx.ComputeShader.SetUnorderedAccessView(0, _ping2DUav);
        ctx.Dispatch(groups, groups, 1);
        ctx.ComputeShader.SetUnorderedAccessView(0, null);
        ctx.ComputeShader.SetShaderResource(0, null);

        // JFA+1 passes: 128, 64, 32, 16, 8, 4, 2, 1, 1
        bool pingIsSrc = true;
        ctx.ComputeShader.Set(_csStep2D);
        for (int step = Grid2DRes / 2; step >= 1; step >>= 1)
        {
            DispatchStep2D(ctx, consts, step, ref pingIsSrc);
        }
        DispatchStep2D(ctx, consts, 1, ref pingIsSrc);

        // Finalize & pack 4 bytes per uint
        ctx.ComputeShader.Set(_csFinal2D);
        ctx.ComputeShader.SetShaderResource(0, pingIsSrc ? _ping2DSrv : _pong2DSrv);
        ctx.ComputeShader.SetUnorderedAccessView(0, _out2DUav);
        int finalGroups = ((Grid2DRes * Grid2DRes) / 4 + 63) / 64;
        ctx.Dispatch(finalGroups, 1, 1);
        ctx.ComputeShader.SetUnorderedAccessView(0, null);
        ctx.ComputeShader.SetShaderResource(0, null);

        gpu.Readback(_out2DBuf!, _out2DStaging!, _packed2DScratch.AsSpan());
        System.Buffer.BlockCopy(_packed2DScratch, 0, outData, 0, outData.Length);
    }

    private void DispatchStep2D(DeviceContext ctx, Jfa2DConstants consts, int step, ref bool pingIsSrc)
    {
        consts.Step = (uint)step;
        _gpu!.UpdateConstantBuffer(_cb2D!, consts);
        ctx.ComputeShader.SetShaderResource(0, pingIsSrc ? _ping2DSrv : _pong2DSrv);
        ctx.ComputeShader.SetUnorderedAccessView(0, pingIsSrc ? _pong2DUav : _ping2DUav);
        int groups = (Grid2DRes + 7) / 8;
        ctx.Dispatch(groups, groups, 1);
        ctx.ComputeShader.SetUnorderedAccessView(0, null);
        ctx.ComputeShader.SetShaderResource(0, null);
        pingIsSrc = !pingIsSrc;
    }

    public TileEsdf3D? ComputeTile3D(Voxelizer vox, float voxelSize)
    {
        int rawNx = vox.NumX;
        int rawNy = vox.NumY;
        int rawNz = vox.NumZ;
        if (rawNx <= 0 || rawNy <= 0 || rawNz <= 0 || rawNx != rawNz)
            return null;

        // Downsample fine flight volumes toward ~1.0 yalm ESDF voxels (cuts RAM and cache size by 8x-64x)
        int stride = 1;
        for (int cand = 4; cand >= 2; cand >>= 1)
        {
            if (voxelSize * cand <= 1.25f && (rawNx % cand) == 0)
            {
                stride = cand;
                break;
            }
        }

        int nx = rawNx / stride;
        int ny = (rawNy + stride - 1) / stride;
        float dsVoxelSize = voxelSize * stride;

        int minSolidY = int.MaxValue;
        int maxSolidY = int.MinValue;

        for (int rz = 0; rz < rawNz; ++rz)
        {
            for (int rx = 0; rx < rawNx; ++rx)
            {
                for (int ry = 0; ry < rawNy; ++ry)
                {
                    if (vox.Get(rx, ry, rz).solid)
                    {
                        int dy = ry / stride;
                        if (dy < minSolidY) minSolidY = dy;
                        if (dy > maxSolidY) maxSolidY = dy;
                    }
                }
            }
        }

        if (minSolidY > maxSolidY)
            return null;

        int padBelow = Math.Max(4, (int)MathF.Ceiling(8f / dsVoxelSize));
        int padAbove = Math.Max(8, (int)MathF.Ceiling(24f / dsVoxelSize));
        int slabMinY = Math.Max(0, minSolidY - padBelow);
        int slabMaxY = Math.Min(ny - 1, maxSolidY + padAbove);
        int slabY = ((slabMaxY - slabMinY + 1 + 3) / 4) * 4;
        slabY = Math.Min(ny - slabMinY, Math.Max(4, slabY));
        if ((slabY & 3) != 0)
        {
            slabMinY = Math.Max(0, slabMinY - (4 - (slabY & 3)));
            slabY = Math.Min(ny - slabMinY, (slabY + 3) & ~3);
        }

        int totalVoxels = nx * slabY * nx;
        int wordCount = (totalVoxels + 31) / 32;
        var seedBits = new uint[wordCount];

        for (int z = 0; z < nx; ++z)
        {
            for (int x = 0; x < nx; ++x)
            {
                int baseLinear = (z * nx + x) * slabY;
                for (int ly = 0; ly < slabY; ++ly)
                {
                    int gy = slabMinY + ly;
                    bool blockSolid = false;
                    int rx0 = x * stride, rx1 = Math.Min(rawNx, rx0 + stride);
                    int ry0 = gy * stride, ry1 = Math.Min(rawNy, ry0 + stride);
                    int rz0 = z * stride, rz1 = Math.Min(rawNz, rz0 + stride);

                    for (int rz = rz0; rz < rz1 && !blockSolid; ++rz)
                        for (int rx = rx0; rx < rx1 && !blockSolid; ++rx)
                            for (int ry = ry0; ry < ry1; ++ry)
                                if (vox.Get(rx, ry, rz).solid)
                                {
                                    blockSolid = true;
                                    break;
                                }

                    if (blockSolid)
                    {
                        int vIdx = baseLinear + ly;
                        seedBits[vIdx >> 5] |= 1u << (vIdx & 31);
                    }
                }
            }
        }

        byte[] outData = new byte[totalVoxels];
        bool ranGpu = false;
        if (_gpu != null && !_disposed)
        {
            lock (_gpu.SyncRoot)
            {
                if (!_disposed && !_gpu.IsDisposed)
                {
                    RunGpu3D(seedBits, nx, slabY, dsVoxelSize, outData);
                    ranGpu = true;
                }
            }
        }
        if (!ranGpu)
        {
            ComputeTile3DCpu(seedBits, nx, slabY, dsVoxelSize, MaxDist3D, outData);
        }

        return new TileEsdf3D(nx, slabY, slabMinY, dsVoxelSize, MaxDist3D, outData);
    }

    private void Ensure3DBuffers(int totalVoxels, int wordCount)
    {
        var gpu = _gpu!;
        if (wordCount > _seed3DWordCap)
        {
            _seed3DSrv?.Dispose();
            _seed3DBuf?.Dispose();
            _seed3DWordCap = Math.Max(_seed3DWordCap * 2, wordCount);
            _seed3DBuf = gpu.CreateStructuredBuffer<uint>(new uint[_seed3DWordCap], out _seed3DSrv);
        }

        if (totalVoxels > _voxel3DCap)
        {
            _ping3DUav?.Dispose();
            _ping3DSrv?.Dispose();
            _ping3DBuf?.Dispose();
            _pong3DUav?.Dispose();
            _pong3DSrv?.Dispose();
            _pong3DBuf?.Dispose();
            _out3DUav?.Dispose();
            _out3DBuf?.Dispose();
            _out3DStaging?.Dispose();

            _voxel3DCap = Math.Max(_voxel3DCap * 2, totalVoxels);
            _ping3DBuf = gpu.CreateRWStructuredBuffer<uint>(_voxel3DCap, out _ping3DSrv, out _ping3DUav);
            _pong3DBuf = gpu.CreateRWStructuredBuffer<uint>(_voxel3DCap, out _pong3DSrv, out _pong3DUav);
            int packedCount = (_voxel3DCap + 3) / 4;
            _out3DBuf = gpu.CreateRWStructuredBuffer<uint>(packedCount, out _, out _out3DUav);
            _out3DStaging = gpu.CreateStagingBuffer(packedCount * sizeof(uint));
        }

        if (_packed3DScratch.Length < (totalVoxels + 3) / 4)
            _packed3DScratch = new uint[(totalVoxels + 3) / 4];
    }

    private void RunGpu3D(uint[] seedBits, int sizeXZ, int sizeY, float voxelSize, byte[] outData)
    {
        int totalVoxels = sizeXZ * sizeY * sizeXZ;
        Ensure3DBuffers(totalVoxels, seedBits.Length);

        var gpu = _gpu!;
        var ctx = gpu.Context;
        ctx.ClearState();

        gpu.UploadBuffer<uint>(_seed3DBuf!, seedBits);
        var consts = new Jfa3DConstants
        {
            SizeXZ = (uint)sizeXZ,
            SizeY = (uint)sizeY,
            Step = 0,
            VoxelSize = voxelSize,
            MaxDist = MaxDist3D,
            TotalVoxels = (uint)totalVoxels,
        };
        gpu.UpdateConstantBuffer(_cb3D!, consts);

        int gx = (sizeXZ + 3) / 4;
        int gy = (sizeY + 3) / 4;
        int gz = (sizeXZ + 3) / 4;

        ctx.ComputeShader.SetConstantBuffer(0, _cb3D);

        // Init
        ctx.ComputeShader.Set(_csInit3D);
        ctx.ComputeShader.SetShaderResource(0, _seed3DSrv);
        ctx.ComputeShader.SetUnorderedAccessView(0, _ping3DUav);
        ctx.Dispatch(gx, gy, gz);
        ctx.ComputeShader.SetUnorderedAccessView(0, null);
        ctx.ComputeShader.SetShaderResource(0, null);

        // JFA+1 passes
        int maxDim = Math.Max(sizeXZ, sizeY);
        int startStep = 1;
        while (startStep * 2 < maxDim)
            startStep <<= 1;

        bool pingIsSrc = true;
        ctx.ComputeShader.Set(_csStep3D);
        for (int step = startStep; step >= 1; step >>= 1)
            DispatchStep3D(ctx, consts, gx, gy, gz, step, ref pingIsSrc);
        DispatchStep3D(ctx, consts, gx, gy, gz, 1, ref pingIsSrc);

        // Finalize & pack 4 bytes per uint
        int packedUints = (totalVoxels + 3) / 4;
        ctx.ComputeShader.Set(_csFinal3D);
        ctx.ComputeShader.SetShaderResource(0, pingIsSrc ? _ping3DSrv : _pong3DSrv);
        ctx.ComputeShader.SetUnorderedAccessView(0, _out3DUav);
        ctx.Dispatch((packedUints + 63) / 64, 1, 1);
        ctx.ComputeShader.SetUnorderedAccessView(0, null);
        ctx.ComputeShader.SetShaderResource(0, null);

        gpu.Readback(_out3DBuf!, _out3DStaging!, _packed3DScratch.AsSpan(0, packedUints));
        System.Buffer.BlockCopy(_packed3DScratch, 0, outData, 0, outData.Length);
    }

    private void DispatchStep3D(DeviceContext ctx, Jfa3DConstants consts, int gx, int gy, int gz, int step, ref bool pingIsSrc)
    {
        consts.Step = (uint)step;
        _gpu!.UpdateConstantBuffer(_cb3D!, consts);
        ctx.ComputeShader.SetShaderResource(0, pingIsSrc ? _ping3DSrv : _pong3DSrv);
        ctx.ComputeShader.SetUnorderedAccessView(0, pingIsSrc ? _pong3DUav : _ping3DUav);
        ctx.Dispatch(gx, gy, gz);
        ctx.ComputeShader.SetUnorderedAccessView(0, null);
        ctx.ComputeShader.SetShaderResource(0, null);
        pingIsSrc = !pingIsSrc;
    }

    internal static void Edt1D(ReadOnlySpan<float> f, Span<float> d, int n, Span<int> v, Span<float> z)
    {
        const float Inf = 1e20f;
        int k = 0;
        v[0] = 0;
        z[0] = -Inf;
        z[1] = Inf;

        for (int q = 1; q < n; ++q)
        {
            float fq = f[q];
            if (fq >= Inf)
                continue;

            float s;
            while (true)
            {
                int vk = v[k];
                float fvk = f[vk];
                s = fvk >= Inf ? -Inf : ((fq + q * (float)q) - (fvk + vk * (float)vk)) / (2f * (q - vk));
                if (s > z[k])
                    break;
                if (k == 0)
                    break;
                --k;
            }
            ++k;
            v[k] = q;
            z[k] = s;
            z[k + 1] = Inf;
        }

        k = 0;
        for (int q = 0; q < n; ++q)
        {
            while (z[k + 1] < q)
                ++k;
            int vk = v[k];
            float fvk = f[vk];
            float diff = q - vk;
            d[q] = fvk >= Inf ? Inf : diff * diff + fvk;
        }
    }

    private static void ComputeTile2DCpu(uint[] seedMask, int res, float texelSize, float maxDist, byte[] outData)
    {
        const float Inf = 1e20f;
        float[] grid = new float[res * res];
        for (int i = 0; i < grid.Length; ++i)
            grid[i] = seedMask[i] != 0 ? 0f : Inf;

        float[] f = new float[res];
        float[] d = new float[res];
        int[] v = new int[res];
        float[] z = new float[res + 1];

        for (int row = 0; row < res; ++row)
        {
            int off = row * res;
            grid.AsSpan(off, res).CopyTo(f);
            Edt1D(f, d, res, v, z);
            d.AsSpan().CopyTo(grid.AsSpan(off, res));
        }

        for (int col = 0; col < res; ++col)
        {
            for (int row = 0; row < res; ++row)
                f[row] = grid[row * res + col];
            Edt1D(f, d, res, v, z);
            for (int row = 0; row < res; ++row)
            {
                float dist = MathF.Sqrt(MathF.Max(0f, d[row])) * texelSize;
                outData[row * res + col] = (byte)Math.Clamp((int)MathF.Round(dist / maxDist * 255f), 0, 255);
            }
        }
    }

    private static void ComputeTile3DCpu(uint[] seedBits, int sizeXZ, int sizeY, float voxelSize, float maxDist, byte[] outData)
    {
        const float Inf = 1e20f;
        int total = sizeXZ * sizeY * sizeXZ;
        float[] grid = new float[total];
        for (int i = 0; i < total; ++i)
        {
            bool solid = (seedBits[i >> 5] & (1u << (i & 31))) != 0;
            grid[i] = solid ? 0f : Inf;
        }

        int maxN = Math.Max(sizeXZ, sizeY);
        float[] f = new float[maxN];
        float[] d = new float[maxN];
        int[] v = new int[maxN];
        float[] z = new float[maxN + 1];

        // Pass 1: Y
        for (int lz = 0; lz < sizeXZ; ++lz)
        {
            for (int lx = 0; lx < sizeXZ; ++lx)
            {
                int off = (lz * sizeXZ + lx) * sizeY;
                grid.AsSpan(off, sizeY).CopyTo(f);
                Edt1D(f, d, sizeY, v, z);
                d.AsSpan(0, sizeY).CopyTo(grid.AsSpan(off, sizeY));
            }
        }

        // Pass 2: X
        for (int lz = 0; lz < sizeXZ; ++lz)
        {
            for (int ly = 0; ly < sizeY; ++ly)
            {
                for (int lx = 0; lx < sizeXZ; ++lx)
                    f[lx] = grid[(lz * sizeXZ + lx) * sizeY + ly];
                Edt1D(f, d, sizeXZ, v, z);
                for (int lx = 0; lx < sizeXZ; ++lx)
                    grid[(lz * sizeXZ + lx) * sizeY + ly] = d[lx];
            }
        }

        // Pass 3: Z
        for (int lx = 0; lx < sizeXZ; ++lx)
        {
            for (int ly = 0; ly < sizeY; ++ly)
            {
                for (int lz = 0; lz < sizeXZ; ++lz)
                    f[lz] = grid[(lz * sizeXZ + lx) * sizeY + ly];
                Edt1D(f, d, sizeXZ, v, z);
                for (int lz = 0; lz < sizeXZ; ++lz)
                {
                    float dist = MathF.Sqrt(MathF.Max(0f, d[lz])) * voxelSize;
                    outData[(lz * sizeXZ + lx) * sizeY + ly] = (byte)Math.Clamp((int)MathF.Round(dist / maxDist * 255f), 0, 255);
                }
            }
        }
    }

    public void Dispose()
    {
        if (_gpu != null)
        {
            lock (_gpu.SyncRoot)
            {
                DisposeLocked();
            }
        }
        else
        {
            DisposeLocked();
        }
    }

    private void DisposeLocked()
    {
        if (_disposed)
            return;
        _disposed = true;

        _out3DStaging?.Dispose();
        _out3DUav?.Dispose();
        _out3DBuf?.Dispose();
        _pong3DUav?.Dispose();
        _pong3DSrv?.Dispose();
        _pong3DBuf?.Dispose();
        _ping3DUav?.Dispose();
        _ping3DSrv?.Dispose();
        _ping3DBuf?.Dispose();
        _seed3DSrv?.Dispose();
        _seed3DBuf?.Dispose();
        _cb3D?.Dispose();
        _csFinal3D?.Dispose();
        _csStep3D?.Dispose();
        _csInit3D?.Dispose();

        _out2DStaging?.Dispose();
        _out2DUav?.Dispose();
        _out2DBuf?.Dispose();
        _pong2DUav?.Dispose();
        _pong2DSrv?.Dispose();
        _pong2DBuf?.Dispose();
        _ping2DUav?.Dispose();
        _ping2DSrv?.Dispose();
        _ping2DBuf?.Dispose();
        _seed2DSrv?.Dispose();
        _seed2DBuf?.Dispose();
        _cb2D?.Dispose();
        _csFinal2D?.Dispose();
        _csStep2D?.Dispose();
        _csInit2D?.Dispose();
    }

    private const string Jfa2DShaderSource = """
        cbuffer Jfa2DConstants : register(b0)
        {
            uint cSize;
            uint cStep;
            float cTexelSize;
            float cMaxDist;
        };

        StructuredBuffer<uint> gSeedMask : register(t0);
        StructuredBuffer<uint> gSrc : register(t0);
        RWStructuredBuffer<uint> gDst : register(u0);

        [numthreads(8, 8, 1)]
        void InitSeed2D(uint3 DTid : SV_DispatchThreadID)
        {
            if (DTid.x >= cSize || DTid.y >= cSize)
                return;
            uint idx = DTid.y * cSize + DTid.x;
            gDst[idx] = gSeedMask[idx] != 0u ? ((DTid.x & 0xFFFFu) | ((DTid.y & 0xFFFFu) << 16)) : 0xFFFFFFFFu;
        }

        [numthreads(8, 8, 1)]
        void StepJfa2D(uint3 DTid : SV_DispatchThreadID)
        {
            if (DTid.x >= cSize || DTid.y >= cSize)
                return;

            int x = (int)DTid.x;
            int z = (int)DTid.y;
            int s = (int)cStep;
            int size = (int)cSize;

            uint bestPacked = 0xFFFFFFFFu;
            uint bestDistSq = 0xFFFFFFFFu;

            [unroll]
            for (int dz = -1; dz <= 1; ++dz)
            {
                int nz = z + dz * s;
                if (nz < 0 || nz >= size)
                    continue;
                [unroll]
                for (int dx = -1; dx <= 1; ++dx)
                {
                    int nx = x + dx * s;
                    if (nx < 0 || nx >= size)
                        continue;

                    uint cand = gSrc[(uint)nz * cSize + (uint)nx];
                    if (cand == 0xFFFFFFFFu)
                        continue;

                    int sx = (int)(cand & 0xFFFFu);
                    int sz = (int)(cand >> 16);
                    int ddx = x - sx;
                    int ddz = z - sz;
                    uint distSq = (uint)(ddx * ddx + ddz * ddz);
                    if (distSq < bestDistSq)
                    {
                        bestDistSq = distSq;
                        bestPacked = cand;
                    }
                }
            }

            gDst[DTid.y * cSize + DTid.x] = bestPacked;
        }

        [numthreads(64, 1, 1)]
        void FinalizeEsdf2D(uint3 DTid : SV_DispatchThreadID)
        {
            uint totalOut = (cSize * cSize) / 4u;
            if (DTid.x >= totalOut)
                return;

            uint baseIdx = DTid.x * 4u;
            uint packed = 0u;
            [unroll]
            for (uint k = 0; k < 4u; ++k)
            {
                uint idx = baseIdx + k;
                uint x = idx % cSize;
                uint z = idx / cSize;
                uint cand = gSrc[idx];
                uint q = 255u;
                if (cand != 0xFFFFFFFFu)
                {
                    int sx = (int)(cand & 0xFFFFu);
                    int sz = (int)(cand >> 16);
                    float dx = (float)((int)x - sx);
                    float dz = (float)((int)z - sz);
                    float dist = sqrt(dx * dx + dz * dz) * cTexelSize;
                    q = (uint)clamp(round(dist / cMaxDist * 255.0), 0.0, 255.0);
                }
                packed |= (q << (k * 8u));
            }
            gDst[DTid.x] = packed;
        }
        """;

    private const string Jfa3DShaderSource = """
        cbuffer Jfa3DConstants : register(b0)
        {
            uint cSizeXZ;
            uint cSizeY;
            uint cStep;
            float cVoxelSize;
            float cMaxDist;
            uint cTotalVoxels;
            uint cPad0;
            uint cPad1;
        };

        StructuredBuffer<uint> gSeedBits : register(t0);
        StructuredBuffer<uint> gSrc : register(t0);
        RWStructuredBuffer<uint> gDst : register(u0);

        uint PackCoord(uint x, uint y, uint z)
        {
            return (x & 0x3FFu) | ((y & 0xFFFu) << 10) | ((z & 0x3FFu) << 22);
        }

        [numthreads(4, 4, 4)]
        void InitSeed3D(uint3 DTid : SV_DispatchThreadID)
        {
            if (DTid.x >= cSizeXZ || DTid.y >= cSizeY || DTid.z >= cSizeXZ)
                return;

            uint idx = (DTid.z * cSizeXZ + DTid.x) * cSizeY + DTid.y;
            uint word = gSeedBits[idx >> 5];
            bool solid = ((word >> (idx & 31u)) & 1u) != 0u;
            gDst[idx] = solid ? PackCoord(DTid.x, DTid.y, DTid.z) : 0xFFFFFFFFu;
        }

        [numthreads(4, 4, 4)]
        void StepJfa3D(uint3 DTid : SV_DispatchThreadID)
        {
            if (DTid.x >= cSizeXZ || DTid.y >= cSizeY || DTid.z >= cSizeXZ)
                return;

            int x = (int)DTid.x;
            int y = (int)DTid.y;
            int z = (int)DTid.z;
            int s = (int)cStep;
            int szXZ = (int)cSizeXZ;
            int szY = (int)cSizeY;

            uint bestPacked = 0xFFFFFFFFu;
            uint bestDistSq = 0xFFFFFFFFu;

            for (int dz = -1; dz <= 1; ++dz)
            {
                int nz = z + dz * s;
                if (nz < 0 || nz >= szXZ)
                    continue;
                for (int dx = -1; dx <= 1; ++dx)
                {
                    int nx = x + dx * s;
                    if (nx < 0 || nx >= szXZ)
                        continue;
                    int baseCol = (nz * szXZ + nx) * (int)cSizeY;
                    for (int dy = -1; dy <= 1; ++dy)
                    {
                        int ny = y + dy * s;
                        if (ny < 0 || ny >= szY)
                            continue;

                        uint cand = gSrc[baseCol + ny];
                        if (cand == 0xFFFFFFFFu)
                            continue;

                        int sx = (int)(cand & 0x3FFu);
                        int sy = (int)((cand >> 10) & 0xFFFu);
                        int sz = (int)((cand >> 22) & 0x3FFu);
                        int ddx = x - sx;
                        int ddy = y - sy;
                        int ddz = z - sz;
                        uint distSq = (uint)(ddx * ddx + ddy * ddy + ddz * ddz);
                        if (distSq < bestDistSq)
                        {
                            bestDistSq = distSq;
                            bestPacked = cand;
                        }
                    }
                }
            }

            uint outIdx = (DTid.z * cSizeXZ + DTid.x) * cSizeY + DTid.y;
            gDst[outIdx] = bestPacked;
        }

        [numthreads(64, 1, 1)]
        void FinalizeEsdf3D(uint3 DTid : SV_DispatchThreadID)
        {
            uint totalOut = (cTotalVoxels + 3u) / 4u;
            if (DTid.x >= totalOut)
                return;

            uint baseIdx = DTid.x * 4u;
            uint packed = 0u;
            [unroll]
            for (uint k = 0; k < 4u; ++k)
            {
                uint idx = baseIdx + k;
                if (idx >= cTotalVoxels)
                    break;

                uint ly = idx % cSizeY;
                uint xz = idx / cSizeY;
                uint lx = xz % cSizeXZ;
                uint lz = xz / cSizeXZ;

                uint cand = gSrc[idx];
                uint q = 255u;
                if (cand != 0xFFFFFFFFu)
                {
                    int sx = (int)(cand & 0x3FFu);
                    int sy = (int)((cand >> 10) & 0xFFFu);
                    int sz = (int)((cand >> 22) & 0x3FFu);
                    float dx = (float)((int)lx - sx);
                    float dy = (float)((int)ly - sy);
                    float dz = (float)((int)lz - sz);
                    float dist = sqrt(dx * dx + dy * dy + dz * dz) * cVoxelSize;
                    q = (uint)clamp(round(dist / cMaxDist * 255.0), 0.0, 255.0);
                }
                packed |= (q << (k * 8u));
            }
            gDst[DTid.x] = packed;
        }
        """;
}
