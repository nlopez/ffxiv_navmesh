using System;
using System.Buffers;
using System.IO;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;

namespace Navmesh.Gpu;

public sealed class TileEsdf2D
{
    public int Resolution { get; }
    public float MaxDist { get; }
    public byte[] Data { get; }

    public TileEsdf2D(int resolution, float maxDist, byte[] data)
    {
        Resolution = resolution;
        MaxDist = maxDist;
        Data = data;
    }

    public float SampleTexel(int x, int z) => (Data[z * Resolution + x] / 255.0f) * MaxDist;
}

public sealed class TileEsdf3D
{
    public int SizeXZ { get; }
    public int SizeY { get; }
    public int SlabMinVoxelY { get; }
    public float VoxelSize { get; }
    public float MaxDist { get; }
    public byte[] Data { get; }
    internal float DistScale { get; }

    public TileEsdf3D(int sizeXZ, int sizeY, int slabMinVoxelY, float voxelSize, float maxDist, byte[] data)
    {
        SizeXZ = sizeXZ;
        SizeY = sizeY;
        SlabMinVoxelY = slabMinVoxelY;
        VoxelSize = voxelSize;
        MaxDist = maxDist;
        Data = data;
        DistScale = maxDist * (1f / 255.0f);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float SampleVoxel(int lx, int ly, int lz)
        => Data[(lz * SizeXZ + lx) * SizeY + ly] * DistScale;
}

/// <summary>
/// Per-zone quantized 2D (walkable boundary) and 3D (flight volume) Euclidean Signed Distance Field
/// with seamless cross-tile bilinear/trilinear distance and gradient queries.
/// </summary>
public sealed class EsdfField
{
    public Vector3 BoundsMin { get; }
    public Vector3 BoundsMax { get; }
    public int NumTilesX { get; }
    public int NumTilesZ { get; }
    public float TileWidthWorld { get; }
    public float TileHeightWorld { get; }

    public TileEsdf2D?[] Tiles2D { get; }
    public TileEsdf3D?[]? Tiles3D { get; }

    private volatile bool _has2D;
    private volatile bool _has3D;
    private int _res2D;
    private int _size3DXZ;
    private float _voxelSize3D;
    private float _invVoxelSize3D;
    private int _maxGlobal3DXZ;
    private int _maxGlobal3DZZ;

    public bool Has2D => _has2D;
    public bool Has3D => _has3D;

    public EsdfField(Vector3 boundsMin, Vector3 boundsMax, int numTilesX, int numTilesZ, bool support3D)
    {
        BoundsMin = boundsMin;
        BoundsMax = boundsMax;
        NumTilesX = numTilesX;
        NumTilesZ = numTilesZ;
        TileWidthWorld = (boundsMax.X - boundsMin.X) / numTilesX;
        TileHeightWorld = (boundsMax.Z - boundsMin.Z) / numTilesZ;
        Tiles2D = new TileEsdf2D?[numTilesX * numTilesZ];
        Tiles3D = support3D ? new TileEsdf3D?[numTilesX * numTilesZ] : null;
    }

    public void SetTile2D(int tx, int tz, TileEsdf2D? tile)
    {
        Tiles2D[tz * NumTilesX + tx] = tile;
        if (tile != null)
        {
            _res2D = tile.Resolution;
            _has2D = true;
        }
    }

    public void SetTile3D(int tx, int tz, TileEsdf3D? tile)
    {
        if (Tiles3D == null)
            return;
        Tiles3D[tz * NumTilesX + tx] = tile;
        if (tile != null)
        {
            _size3DXZ = tile.SizeXZ;
            _voxelSize3D = tile.VoxelSize;
            _invVoxelSize3D = tile.VoxelSize > 0f ? 1f / tile.VoxelSize : 0f;
            _maxGlobal3DXZ = NumTilesX * tile.SizeXZ;
            _maxGlobal3DZZ = NumTilesZ * tile.SizeXZ;
            _has3D = true;
        }
    }

    public bool Sample2D(Vector3 pos, out float distWorld, out Vector2 gradXZ)
    {
        distWorld = 0f;
        gradXZ = Vector2.Zero;
        if (!_has2D || _res2D <= 0)
            return false;

        int res = _res2D;
        float texelX = TileWidthWorld / res;
        float texelZ = TileHeightWorld / res;
        float gx = (pos.X - BoundsMin.X) / texelX - 0.5f;
        float gz = (pos.Z - BoundsMin.Z) / texelZ - 0.5f;

        if (!Sample2DBilinear(gx, gz, res, out distWorld))
            return false;

        float dPlusX = Sample2DBilinear(gx + 1f, gz, res, out float px) ? px : distWorld;
        float dMinusX = Sample2DBilinear(gx - 1f, gz, res, out float mx) ? mx : distWorld;
        float dPlusZ = Sample2DBilinear(gx, gz + 1f, res, out float pz) ? pz : distWorld;
        float dMinusZ = Sample2DBilinear(gx, gz - 1f, res, out float mz) ? mz : distWorld;

        var g = new Vector2((dPlusX - dMinusX) / (2f * texelX), (dPlusZ - dMinusZ) / (2f * texelZ));
        float len = g.Length();
        gradXZ = len > 1e-4f ? g / len : Vector2.Zero;
        return true;
    }

    private bool Sample2DBilinear(float gx, float gz, int res, out float dist)
    {
        dist = 0f;
        int x0 = (int)MathF.Floor(gx);
        int z0 = (int)MathF.Floor(gz);
        float fx = gx - x0;
        float fz = gz - z0;

        int cx = (int)MathF.Round(gx);
        int cz = (int)MathF.Round(gz);
        if (!TryRead2DTexel(cx, cz, res, out float center))
            return false;

        float d00 = TryRead2DTexel(x0, z0, res, out float v00) ? v00 : center;
        float d10 = TryRead2DTexel(x0 + 1, z0, res, out float v10) ? v10 : center;
        float d01 = TryRead2DTexel(x0, z0 + 1, res, out float v01) ? v01 : center;
        float d11 = TryRead2DTexel(x0 + 1, z0 + 1, res, out float v11) ? v11 : center;

        float a = d00 + (d10 - d00) * fx;
        float b = d01 + (d11 - d01) * fx;
        dist = a + (b - a) * fz;
        return true;
    }

    private bool TryRead2DTexel(int tx, int tz, int res, out float dist)
    {
        dist = 0f;
        int maxGlobalX = NumTilesX * res;
        int maxGlobalZ = NumTilesZ * res;
        if ((uint)tx >= (uint)maxGlobalX || (uint)tz >= (uint)maxGlobalZ)
            return false;

        int tileX = tx / res;
        int tileZ = tz / res;
        var tile = Tiles2D[tileZ * NumTilesX + tileX];
        if (tile == null)
            return false;

        dist = tile.SampleTexel(tx - tileX * res, tz - tileZ * res);
        return true;
    }

    /// <summary>
    /// Samples trilinearly interpolated 3D ESDF distance without computing the finite-difference gradient.
    /// </summary>
    public bool Sample3DDistance(Vector3 pos, out float distWorld)
    {
        distWorld = 0f;
        if (!_has3D || Tiles3D == null || _size3DXZ <= 0 || _voxelSize3D <= 0f)
            return false;

        float invVs = _invVoxelSize3D;
        float gx = (pos.X - BoundsMin.X) * invVs - 0.5f;
        float gy = (pos.Y - BoundsMin.Y) * invVs - 0.5f;
        float gz = (pos.Z - BoundsMin.Z) * invVs - 0.5f;
        return Sample3DTrilinear(gx, gy, gz, _size3DXZ, _voxelSize3D, out distWorld);
    }

    /// <summary>
    /// Nearest-voxel 3D ESDF distance lookup for high-frequency A* edge evaluations.
    /// </summary>
    public bool Sample3DDistanceFast(Vector3 pos, out float distWorld)
    {
        distWorld = 0f;
        if (!_has3D || Tiles3D == null || _size3DXZ <= 0 || _voxelSize3D <= 0f)
            return false;

        float invVs = _invVoxelSize3D;
        int vx = (int)MathF.Floor((pos.X - BoundsMin.X) * invVs);
        int vy = (int)MathF.Floor((pos.Y - BoundsMin.Y) * invVs);
        int vz = (int)MathF.Floor((pos.Z - BoundsMin.Z) * invVs);
        return TryRead3DVoxel(vx, vy, vz, _size3DXZ, _voxelSize3D, out distWorld);
    }

    public bool Sample3D(Vector3 pos, out float distWorld, out Vector3 gradXYZ)
    {
        distWorld = 0f;
        gradXYZ = Vector3.Zero;
        if (!_has3D || Tiles3D == null || _size3DXZ <= 0 || _voxelSize3D <= 0f)
            return false;

        int sizeXZ = _size3DXZ;
        float vs = _voxelSize3D;
        float invVs = _invVoxelSize3D;
        float gx = (pos.X - BoundsMin.X) * invVs - 0.5f;
        float gy = (pos.Y - BoundsMin.Y) * invVs - 0.5f;
        float gz = (pos.Z - BoundsMin.Z) * invVs - 0.5f;

        if (!Sample3DTrilinear(gx, gy, gz, sizeXZ, vs, out distWorld))
            return false;

        float dpx = Sample3DTrilinear(gx + 1f, gy, gz, sizeXZ, vs, out float px) ? px : distWorld;
        float dmx = Sample3DTrilinear(gx - 1f, gy, gz, sizeXZ, vs, out float mx) ? mx : distWorld;
        float dpy = Sample3DTrilinear(gx, gy + 1f, gz, sizeXZ, vs, out float py) ? py : distWorld;
        float dmy = Sample3DTrilinear(gx, gy - 1f, gz, sizeXZ, vs, out float my) ? my : distWorld;
        float dpz = Sample3DTrilinear(gx, gy, gz + 1f, sizeXZ, vs, out float pz) ? pz : distWorld;
        float dmz = Sample3DTrilinear(gx, gy, gz - 1f, sizeXZ, vs, out float mz) ? mz : distWorld;

        float inv2Vs = 0.5f * invVs;
        var g = new Vector3((dpx - dmx) * inv2Vs, (dpy - dmy) * inv2Vs, (dpz - dmz) * inv2Vs);
        float len = g.Length();
        gradXYZ = len > 1e-4f ? g / len : Vector3.Zero;
        return true;
    }

    private bool Sample3DTrilinear(float gx, float gy, float gz, int sizeXZ, float voxelSize, out float dist)
    {
        dist = 0f;
        int x0 = (int)MathF.Floor(gx);
        int y0 = (int)MathF.Floor(gy);
        int z0 = (int)MathF.Floor(gz);
        float fx = gx - x0;
        float fy = gy - y0;
        float fz = gz - z0;

        int maxGlobalX = _maxGlobal3DXZ;
        int maxGlobalZ = _maxGlobal3DZZ;
        if (x0 >= 0 && x0 + 1 < maxGlobalX && z0 >= 0 && z0 + 1 < maxGlobalZ)
        {
            int tileX = x0 / sizeXZ;
            int tileZ = z0 / sizeXZ;
            if ((x0 + 1) / sizeXZ == tileX && (z0 + 1) / sizeXZ == tileZ)
            {
                var tile = Tiles3D![tileZ * NumTilesX + tileX];
                if (tile == null)
                    return false;

                int ly0 = y0 - tile.SlabMinVoxelY;
                if (ly0 >= 0 && ly0 + 1 < tile.SizeY)
                {
                    int lx0 = x0 - tileX * sizeXZ;
                    int lz0 = z0 - tileZ * sizeXZ;
                    int strideX = tile.SizeY;
                    int strideZ = sizeXZ * strideX;
                    int baseIdx = (lz0 * sizeXZ + lx0) * strideX + ly0;
                    byte[] data = tile.Data;
                    float scale = tile.DistScale;

                    float c000 = data[baseIdx] * scale;
                    float c100 = data[baseIdx + strideX] * scale;
                    float c010 = data[baseIdx + 1] * scale;
                    float c110 = data[baseIdx + strideX + 1] * scale;
                    float c001 = data[baseIdx + strideZ] * scale;
                    float c101 = data[baseIdx + strideZ + strideX] * scale;
                    float c011 = data[baseIdx + strideZ + 1] * scale;
                    float c111 = data[baseIdx + strideZ + strideX + 1] * scale;

                    float tx00 = c000 + (c100 - c000) * fx;
                    float tx10 = c010 + (c110 - c010) * fx;
                    float tx01 = c001 + (c101 - c001) * fx;
                    float tx11 = c011 + (c111 - c011) * fx;

                    float ty00 = tx00 + (tx10 - tx00) * fy;
                    float ty11 = tx01 + (tx11 - tx01) * fy;
                    dist = ty00 + (ty11 - ty00) * fz;
                    return true;
                }
            }
        }

        int cx = (int)MathF.Round(gx);
        int cy = (int)MathF.Round(gy);
        int cz = (int)MathF.Round(gz);
        if (!TryRead3DVoxel(cx, cy, cz, sizeXZ, voxelSize, out float center))
            return false;

        float d000 = TryRead3DVoxel(x0, y0, z0, sizeXZ, voxelSize, out float v000) ? v000 : center;
        float d100 = TryRead3DVoxel(x0 + 1, y0, z0, sizeXZ, voxelSize, out float v100) ? v100 : center;
        float d010 = TryRead3DVoxel(x0, y0 + 1, z0, sizeXZ, voxelSize, out float v010) ? v010 : center;
        float d110 = TryRead3DVoxel(x0 + 1, y0 + 1, z0, sizeXZ, voxelSize, out float v110) ? v110 : center;
        float d001 = TryRead3DVoxel(x0, y0, z0 + 1, sizeXZ, voxelSize, out float v001) ? v001 : center;
        float d101 = TryRead3DVoxel(x0 + 1, y0, z0 + 1, sizeXZ, voxelSize, out float v101) ? v101 : center;
        float d011 = TryRead3DVoxel(x0, y0 + 1, z0 + 1, sizeXZ, voxelSize, out float v011) ? v011 : center;
        float d111 = TryRead3DVoxel(x0 + 1, y0 + 1, z0 + 1, sizeXZ, voxelSize, out float v111) ? v111 : center;

        float x00 = d000 + (d100 - d000) * fx;
        float x10 = d010 + (d110 - d010) * fx;
        float x01 = d001 + (d101 - d001) * fx;
        float x11 = d011 + (d111 - d011) * fx;

        float y00 = x00 + (x10 - x00) * fy;
        float y11 = x01 + (x11 - x01) * fy;
        dist = y00 + (y11 - y00) * fz;
        return true;
    }

    private bool TryRead3DVoxel(int vx, int vy, int vz, int sizeXZ, float voxelSize, out float dist)
    {
        dist = 0f;
        if (Tiles3D == null)
            return false;

        int maxGlobalXZ = NumTilesX * sizeXZ;
        int maxGlobalZZ = NumTilesZ * sizeXZ;
        if ((uint)vx >= (uint)maxGlobalXZ || (uint)vz >= (uint)maxGlobalZZ)
            return false;

        int tileX = vx / sizeXZ;
        int tileZ = vz / sizeXZ;
        var tile = Tiles3D[tileZ * NumTilesX + tileX];
        if (tile == null)
            return false;

        int lx = vx - tileX * sizeXZ;
        int lz = vz - tileZ * sizeXZ;
        int ly = vy - tile.SlabMinVoxelY;

        if (ly < 0)
        {
            dist = tile.SampleVoxel(lx, 0, lz);
            return true;
        }
        if (ly >= tile.SizeY)
        {
            float top = tile.SampleVoxel(lx, tile.SizeY - 1, lz);
            dist = top + (ly - (tile.SizeY - 1)) * voxelSize;
            return true;
        }

        dist = tile.SampleVoxel(lx, ly, lz);
        return true;
    }

    /// <summary>
    /// Propagates exact Euclidean distances across all 2D and 3D tile borders via separable 1D
    /// Felzenszwalb-Huttenlocher lower-envelope sweeps so cross-tile gradients have zero seam spikes.
    /// </summary>
    public void StitchTileSeams()
    {
        StitchSeams2D();
        StitchSeams3D();
    }

    private void StitchSeams2D()
    {
        if (!_has2D || _res2D <= 0 || (NumTilesX <= 1 && NumTilesZ <= 1))
            return;

        int res = _res2D;
        float texelX = TileWidthWorld / res;
        float texelZ = TileHeightWorld / res;
        float invTexelX = 1f / MathF.Max(1e-4f, texelX);
        float invTexelZ = 1f / MathF.Max(1e-4f, texelZ);

        int bandX = Math.Min(res, (int)MathF.Ceiling(GpuJumpFlood.MaxDist2D * invTexelX) + 2);
        int bandZ = Math.Min(res, (int)MathF.Ceiling(GpuJumpFlood.MaxDist2D * invTexelZ) + 2);

        float[] lutX = BuildUnitSqLut(GpuJumpFlood.MaxDist2D, invTexelX);
        float[] lutZ = BuildUnitSqLut(GpuJumpFlood.MaxDist2D, invTexelZ);

        // Pass 1: X-seams (rows tz are independent)
        if (NumTilesX > 1)
        {
            int len = 2 * bandX;
            int leftStart = res - bandX;
            float outScaleX = texelX / GpuJumpFlood.MaxDist2D * 255f;
            float maxDistUnitX = GpuJumpFlood.MaxDist2D * invTexelX;
            float maxDistUnitSqX = maxDistUnitX * maxDistUnitX;

            Parallel.For(0, NumTilesZ, tz =>
            {
                var floatPool = BuildArrayPools.Get<float>();
                var intPool = BuildArrayPools.Get<int>();
                float[] fArr = floatPool.Rent(len);
                float[] dArr = floatPool.Rent(len);
                int[] vArr = intPool.Rent(len);
                float[] zArr = floatPool.Rent(len + 1);
                try
                {
                    Span<float> f = fArr.AsSpan(0, len);
                    Span<float> d = dArr.AsSpan(0, len);
                    Span<int> v = vArr.AsSpan(0, len);
                    Span<float> z = zArr.AsSpan(0, len + 1);

                    for (int dir = 0; dir < 2; ++dir)
                    {
                        for (int step = 0; step < NumTilesX - 1; ++step)
                        {
                            int seamTileX = dir == 0 ? step : (NumTilesX - 2 - step);
                            var leftTile = Tiles2D[tz * NumTilesX + seamTileX];
                            var rightTile = Tiles2D[tz * NumTilesX + seamTileX + 1];
                            if (leftTile == null && rightTile == null)
                                continue;

                            byte[]? leftData = leftTile?.Data;
                            byte[]? rightData = rightTile?.Data;

                            for (int lz = 0; lz < res; ++lz)
                            {
                                int rowOff = lz * res;
                                if (leftData != null && rightData != null
                                    && leftData[rowOff + res - 1] == 255
                                    && rightData[rowOff] == 255)
                                    continue;

                                if (leftData != null)
                                {
                                    for (int q = 0; q < bandX; ++q)
                                        f[q] = lutX[leftData[rowOff + leftStart + q]];
                                }
                                else
                                {
                                    f.Slice(0, bandX).Clear();
                                }

                                if (rightData != null)
                                {
                                    for (int q = 0; q < bandX; ++q)
                                        f[bandX + q] = lutX[rightData[rowOff + q]];
                                }
                                else
                                {
                                    f.Slice(bandX, bandX).Clear();
                                }

                                GpuJumpFlood.Edt1D(f, d, len, v, z);

                                if (leftData != null)
                                {
                                    for (int q = 0; q < bandX; ++q)
                                    {
                                        float dq = d[q];
                                        if (dq >= maxDistUnitSqX)
                                            continue;
                                        byte qByte = (byte)Math.Clamp((int)MathF.Round(MathF.Sqrt(MathF.Max(0f, dq)) * outScaleX), 0, 255);
                                        int cellIdx = rowOff + leftStart + q;
                                        if (qByte < leftData[cellIdx])
                                            leftData[cellIdx] = qByte;
                                    }
                                }

                                if (rightData != null)
                                {
                                    for (int q = 0; q < bandX; ++q)
                                    {
                                        float dq = d[bandX + q];
                                        if (dq >= maxDistUnitSqX)
                                            continue;
                                        byte qByte = (byte)Math.Clamp((int)MathF.Round(MathF.Sqrt(MathF.Max(0f, dq)) * outScaleX), 0, 255);
                                        int cellIdx = rowOff + q;
                                        if (qByte < rightData[cellIdx])
                                            rightData[cellIdx] = qByte;
                                    }
                                }
                            }
                        }
                    }
                }
                finally
                {
                    floatPool.Return(zArr);
                    intPool.Return(vArr);
                    floatPool.Return(dArr);
                    floatPool.Return(fArr);
                }
            });
        }

        // Pass 2: Z-seams (columns tx are independent)
        if (NumTilesZ > 1)
        {
            int len = 2 * bandZ;
            int topStart = res - bandZ;
            float outScaleZ = texelZ / GpuJumpFlood.MaxDist2D * 255f;
            float maxDistUnitZ = GpuJumpFlood.MaxDist2D * invTexelZ;
            float maxDistUnitSqZ = maxDistUnitZ * maxDistUnitZ;

            Parallel.For(0, NumTilesX, tx =>
            {
                var floatPool = BuildArrayPools.Get<float>();
                var intPool = BuildArrayPools.Get<int>();
                float[] fArr = floatPool.Rent(len);
                float[] dArr = floatPool.Rent(len);
                int[] vArr = intPool.Rent(len);
                float[] zArr = floatPool.Rent(len + 1);
                try
                {
                    Span<float> f = fArr.AsSpan(0, len);
                    Span<float> d = dArr.AsSpan(0, len);
                    Span<int> v = vArr.AsSpan(0, len);
                    Span<float> z = zArr.AsSpan(0, len + 1);

                    for (int dir = 0; dir < 2; ++dir)
                    {
                        for (int step = 0; step < NumTilesZ - 1; ++step)
                        {
                            int seamTileZ = dir == 0 ? step : (NumTilesZ - 2 - step);
                            var topTile = Tiles2D[seamTileZ * NumTilesX + tx];
                            var botTile = Tiles2D[(seamTileZ + 1) * NumTilesX + tx];
                            if (topTile == null && botTile == null)
                                continue;

                            byte[]? topData = topTile?.Data;
                            byte[]? botData = botTile?.Data;

                            for (int lx = 0; lx < res; ++lx)
                            {
                                if (topData != null && botData != null
                                    && topData[(res - 1) * res + lx] == 255
                                    && botData[lx] == 255)
                                    continue;

                                if (topData != null)
                                {
                                    for (int q = 0; q < bandZ; ++q)
                                        f[q] = lutZ[topData[(topStart + q) * res + lx]];
                                }
                                else
                                {
                                    f.Slice(0, bandZ).Clear();
                                }

                                if (botData != null)
                                {
                                    for (int q = 0; q < bandZ; ++q)
                                        f[bandZ + q] = lutZ[botData[q * res + lx]];
                                }
                                else
                                {
                                    f.Slice(bandZ, bandZ).Clear();
                                }

                                GpuJumpFlood.Edt1D(f, d, len, v, z);

                                if (topData != null)
                                {
                                    for (int q = 0; q < bandZ; ++q)
                                    {
                                        float dq = d[q];
                                        if (dq >= maxDistUnitSqZ)
                                            continue;
                                        byte qByte = (byte)Math.Clamp((int)MathF.Round(MathF.Sqrt(MathF.Max(0f, dq)) * outScaleZ), 0, 255);
                                        int cellIdx = (topStart + q) * res + lx;
                                        if (qByte < topData[cellIdx])
                                            topData[cellIdx] = qByte;
                                    }
                                }

                                if (botData != null)
                                {
                                    for (int q = 0; q < bandZ; ++q)
                                    {
                                        float dq = d[bandZ + q];
                                        if (dq >= maxDistUnitSqZ)
                                            continue;
                                        byte qByte = (byte)Math.Clamp((int)MathF.Round(MathF.Sqrt(MathF.Max(0f, dq)) * outScaleZ), 0, 255);
                                        int cellIdx = q * res + lx;
                                        if (qByte < botData[cellIdx])
                                            botData[cellIdx] = qByte;
                                    }
                                }
                            }
                        }
                    }
                }
                finally
                {
                    floatPool.Return(zArr);
                    intPool.Return(vArr);
                    floatPool.Return(dArr);
                    floatPool.Return(fArr);
                }
            });
        }
    }

    private void StitchSeams3D()
    {
        if (!_has3D || Tiles3D == null || _size3DXZ <= 0 || _voxelSize3D <= 0f || (NumTilesX <= 1 && NumTilesZ <= 1))
            return;

        int res = _size3DXZ;
        float vs = _voxelSize3D;
        float invVs = 1f / vs;
        int band = Math.Min(res, (int)MathF.Ceiling(GpuJumpFlood.MaxDist3D * invVs) + 2);
        int len = 2 * band;
        float maxDistUnit = GpuJumpFlood.MaxDist3D * invVs;
        float maxDistUnitSq = maxDistUnit * maxDistUnit;
        float outScale = vs / GpuJumpFlood.MaxDist3D * 255f;
        float[] lut = BuildUnitSqLut(GpuJumpFlood.MaxDist3D, invVs);

        // Pass 1: X-seams (rows tz are independent)
        if (NumTilesX > 1)
        {
            int leftStart = res - band;
            Parallel.For(0, NumTilesZ, tz =>
            {
                var floatPool = BuildArrayPools.Get<float>();
                var intPool = BuildArrayPools.Get<int>();
                float[] fArr = floatPool.Rent(len);
                float[] dArr = floatPool.Rent(len);
                int[] vArr = intPool.Rent(len);
                float[] zArr = floatPool.Rent(len + 1);
                try
                {
                    Span<float> f = fArr.AsSpan(0, len);
                    Span<float> d = dArr.AsSpan(0, len);
                    Span<int> v = vArr.AsSpan(0, len);
                    Span<float> z = zArr.AsSpan(0, len + 1);

                    for (int seamTileX = 0; seamTileX < NumTilesX - 1; ++seamTileX)
                    {
                        var tA = Tiles3D[tz * NumTilesX + seamTileX];
                        var tB = Tiles3D[tz * NumTilesX + seamTileX + 1];
                        if (tA == null && tB == null)
                            continue;

                        int minY = Math.Min(tA?.SlabMinVoxelY ?? int.MaxValue, tB?.SlabMinVoxelY ?? int.MaxValue);
                        int maxY = Math.Max(
                            tA != null ? tA.SlabMinVoxelY + tA.SizeY : int.MinValue,
                            tB != null ? tB.SlabMinVoxelY + tB.SizeY : int.MinValue);

                        byte[]? dataA = tA?.Data;
                        int slabMinA = tA?.SlabMinVoxelY ?? 0;
                        int sizeYA = tA?.SizeY ?? 0;

                        byte[]? dataB = tB?.Data;
                        int slabMinB = tB?.SlabMinVoxelY ?? 0;
                        int sizeYB = tB?.SizeY ?? 0;

                        for (int lz = 0; lz < res; ++lz)
                        {
                            int lzBase = lz * res;
                            for (int vy = minY; vy < maxY; ++vy)
                            {
                                int lyA = vy - slabMinA;
                                int lyB = vy - slabMinB;
                                if (dataA != null && dataB != null && (uint)lyA < (uint)sizeYA && (uint)lyB < (uint)sizeYB
                                    && dataA[(lzBase + res - 1) * sizeYA + lyA] == 255
                                    && dataB[lzBase * sizeYB + lyB] == 255)
                                    continue;

                                if (dataA == null)
                                {
                                    f.Slice(0, band).Fill(maxDistUnitSq);
                                }
                                else if ((uint)lyA < (uint)sizeYA)
                                {
                                    int idxBase = (lzBase + leftStart) * sizeYA + lyA;
                                    for (int q = 0; q < band; ++q)
                                        f[q] = lut[dataA[idxBase + q * sizeYA]];
                                }
                                else if (lyA < 0)
                                {
                                    int idxBase = (lzBase + leftStart) * sizeYA;
                                    for (int q = 0; q < band; ++q)
                                        f[q] = lut[dataA[idxBase + q * sizeYA]];
                                }
                                else
                                {
                                    int extra = lyA - (sizeYA - 1);
                                    int idxBase = (lzBase + leftStart) * sizeYA + (sizeYA - 1);
                                    float distScaleA = tA!.MaxDist / 255f * invVs;
                                    for (int q = 0; q < band; ++q)
                                    {
                                        float u = dataA[idxBase + q * sizeYA] * distScaleA + extra;
                                        f[q] = u * u;
                                    }
                                }

                                if (dataB == null)
                                {
                                    f.Slice(band, band).Fill(maxDistUnitSq);
                                }
                                else if ((uint)lyB < (uint)sizeYB)
                                {
                                    int idxBase = lzBase * sizeYB + lyB;
                                    for (int q = 0; q < band; ++q)
                                        f[band + q] = lut[dataB[idxBase + q * sizeYB]];
                                }
                                else if (lyB < 0)
                                {
                                    int idxBase = lzBase * sizeYB;
                                    for (int q = 0; q < band; ++q)
                                        f[band + q] = lut[dataB[idxBase + q * sizeYB]];
                                }
                                else
                                {
                                    int extra = lyB - (sizeYB - 1);
                                    int idxBase = lzBase * sizeYB + (sizeYB - 1);
                                    float distScaleB = tB!.MaxDist / 255f * invVs;
                                    for (int q = 0; q < band; ++q)
                                    {
                                        float u = dataB[idxBase + q * sizeYB] * distScaleB + extra;
                                        f[band + q] = u * u;
                                    }
                                }

                                GpuJumpFlood.Edt1D(f, d, len, v, z);

                                if (dataA != null && (uint)lyA < (uint)sizeYA)
                                {
                                    int idxBase = (lzBase + leftStart) * sizeYA + lyA;
                                    for (int q = 0; q < band; ++q)
                                    {
                                        float dq = d[q];
                                        if (dq >= maxDistUnitSq)
                                            continue;
                                        byte qByte = (byte)Math.Clamp((int)MathF.Round(MathF.Sqrt(MathF.Max(0f, dq)) * outScale), 0, 255);
                                        int vIdx = idxBase + q * sizeYA;
                                        if (qByte < dataA[vIdx])
                                            dataA[vIdx] = qByte;
                                    }
                                }

                                if (dataB != null && (uint)lyB < (uint)sizeYB)
                                {
                                    int idxBase = lzBase * sizeYB + lyB;
                                    for (int q = 0; q < band; ++q)
                                    {
                                        float dq = d[band + q];
                                        if (dq >= maxDistUnitSq)
                                            continue;
                                        byte qByte = (byte)Math.Clamp((int)MathF.Round(MathF.Sqrt(MathF.Max(0f, dq)) * outScale), 0, 255);
                                        int vIdx = idxBase + q * sizeYB;
                                        if (qByte < dataB[vIdx])
                                            dataB[vIdx] = qByte;
                                    }
                                }
                            }
                        }
                    }
                }
                finally
                {
                    floatPool.Return(zArr);
                    intPool.Return(vArr);
                    floatPool.Return(dArr);
                    floatPool.Return(fArr);
                }
            });
        }

        // Pass 2: Z-seams (columns tx are independent)
        if (NumTilesZ > 1)
        {
            int topStart = res - band;
            Parallel.For(0, NumTilesX, tx =>
            {
                var floatPool = BuildArrayPools.Get<float>();
                var intPool = BuildArrayPools.Get<int>();
                float[] fArr = floatPool.Rent(len);
                float[] dArr = floatPool.Rent(len);
                int[] vArr = intPool.Rent(len);
                float[] zArr = floatPool.Rent(len + 1);
                try
                {
                    Span<float> f = fArr.AsSpan(0, len);
                    Span<float> d = dArr.AsSpan(0, len);
                    Span<int> v = vArr.AsSpan(0, len);
                    Span<float> z = zArr.AsSpan(0, len + 1);

                    for (int seamTileZ = 0; seamTileZ < NumTilesZ - 1; ++seamTileZ)
                    {
                        var tA = Tiles3D[seamTileZ * NumTilesX + tx];
                        var tB = Tiles3D[(seamTileZ + 1) * NumTilesX + tx];
                        if (tA == null && tB == null)
                            continue;

                        int minY = Math.Min(tA?.SlabMinVoxelY ?? int.MaxValue, tB?.SlabMinVoxelY ?? int.MaxValue);
                        int maxY = Math.Max(
                            tA != null ? tA.SlabMinVoxelY + tA.SizeY : int.MinValue,
                            tB != null ? tB.SlabMinVoxelY + tB.SizeY : int.MinValue);

                        byte[]? dataA = tA?.Data;
                        int slabMinA = tA?.SlabMinVoxelY ?? 0;
                        int sizeYA = tA?.SizeY ?? 0;

                        byte[]? dataB = tB?.Data;
                        int slabMinB = tB?.SlabMinVoxelY ?? 0;
                        int sizeYB = tB?.SizeY ?? 0;

                        for (int lx = 0; lx < res; ++lx)
                        {
                            for (int vy = minY; vy < maxY; ++vy)
                            {
                                int lyA = vy - slabMinA;
                                int lyB = vy - slabMinB;
                                if (dataA != null && dataB != null && (uint)lyA < (uint)sizeYA && (uint)lyB < (uint)sizeYB
                                    && dataA[((res - 1) * res + lx) * sizeYA + lyA] == 255
                                    && dataB[lx * sizeYB + lyB] == 255)
                                    continue;

                                int strideA = res * sizeYA;
                                if (dataA == null)
                                {
                                    f.Slice(0, band).Fill(maxDistUnitSq);
                                }
                                else if ((uint)lyA < (uint)sizeYA)
                                {
                                    int idxBase = (topStart * res + lx) * sizeYA + lyA;
                                    for (int q = 0; q < band; ++q)
                                        f[q] = lut[dataA[idxBase + q * strideA]];
                                }
                                else if (lyA < 0)
                                {
                                    int idxBase = (topStart * res + lx) * sizeYA;
                                    for (int q = 0; q < band; ++q)
                                        f[q] = lut[dataA[idxBase + q * strideA]];
                                }
                                else
                                {
                                    int extra = lyA - (sizeYA - 1);
                                    int idxBase = (topStart * res + lx) * sizeYA + (sizeYA - 1);
                                    float distScaleA = tA!.MaxDist / 255f * invVs;
                                    for (int q = 0; q < band; ++q)
                                    {
                                        float u = dataA[idxBase + q * strideA] * distScaleA + extra;
                                        f[q] = u * u;
                                    }
                                }

                                int strideB = res * sizeYB;
                                if (dataB == null)
                                {
                                    f.Slice(band, band).Fill(maxDistUnitSq);
                                }
                                else if ((uint)lyB < (uint)sizeYB)
                                {
                                    int idxBase = lx * sizeYB + lyB;
                                    for (int q = 0; q < band; ++q)
                                        f[band + q] = lut[dataB[idxBase + q * strideB]];
                                }
                                else if (lyB < 0)
                                {
                                    int idxBase = lx * sizeYB;
                                    for (int q = 0; q < band; ++q)
                                        f[band + q] = lut[dataB[idxBase + q * strideB]];
                                }
                                else
                                {
                                    int extra = lyB - (sizeYB - 1);
                                    int idxBase = lx * sizeYB + (sizeYB - 1);
                                    float distScaleB = tB!.MaxDist / 255f * invVs;
                                    for (int q = 0; q < band; ++q)
                                    {
                                        float u = dataB[idxBase + q * strideB] * distScaleB + extra;
                                        f[band + q] = u * u;
                                    }
                                }

                                GpuJumpFlood.Edt1D(f, d, len, v, z);

                                if (dataA != null && (uint)lyA < (uint)sizeYA)
                                {
                                    int idxBase = (topStart * res + lx) * sizeYA + lyA;
                                    for (int q = 0; q < band; ++q)
                                    {
                                        float dq = d[q];
                                        if (dq >= maxDistUnitSq)
                                            continue;
                                        byte qByte = (byte)Math.Clamp((int)MathF.Round(MathF.Sqrt(MathF.Max(0f, dq)) * outScale), 0, 255);
                                        int vIdx = idxBase + q * strideA;
                                        if (qByte < dataA[vIdx])
                                            dataA[vIdx] = qByte;
                                    }
                                }

                                if (dataB != null && (uint)lyB < (uint)sizeYB)
                                {
                                    int idxBase = lx * sizeYB + lyB;
                                    for (int q = 0; q < band; ++q)
                                    {
                                        float dq = d[band + q];
                                        if (dq >= maxDistUnitSq)
                                            continue;
                                        byte qByte = (byte)Math.Clamp((int)MathF.Round(MathF.Sqrt(MathF.Max(0f, dq)) * outScale), 0, 255);
                                        int vIdx = idxBase + q * strideB;
                                        if (qByte < dataB[vIdx])
                                            dataB[vIdx] = qByte;
                                    }
                                }
                            }
                        }
                    }
                }
                finally
                {
                    floatPool.Return(zArr);
                    intPool.Return(vArr);
                    floatPool.Return(dArr);
                    floatPool.Return(fArr);
                }
            });
        }
    }

    private static float[] BuildUnitSqLut(float maxDist, float invUnit)
    {
        var lut = new float[256];
        float scale = maxDist / 255f * invUnit;
        for (int i = 0; i < 256; ++i)
        {
            float u = i * scale;
            lut[i] = u * u;
        }
        return lut;
    }

    public void Serialize(BinaryWriter writer)
    {
        WriteVec3(writer, BoundsMin);
        WriteVec3(writer, BoundsMax);
        writer.Write(NumTilesX);
        writer.Write(NumTilesZ);
        writer.Write(TileWidthWorld);
        writer.Write(TileHeightWorld);

        int count2D = 0;
        for (int i = 0; i < Tiles2D.Length; ++i)
            if (Tiles2D[i] != null)
                count2D++;
        writer.Write(count2D);
        for (int i = 0; i < Tiles2D.Length; ++i)
        {
            var t = Tiles2D[i];
            if (t == null)
                continue;
            writer.Write(i);
            writer.Write(t.Resolution);
            writer.Write(t.MaxDist);
            writer.Write(t.Data.Length);
            writer.Write(t.Data);
        }

        writer.Write(Tiles3D != null);
        if (Tiles3D != null)
        {
            int count3D = 0;
            for (int i = 0; i < Tiles3D.Length; ++i)
                if (Tiles3D[i] != null)
                    count3D++;
            writer.Write(count3D);
            for (int i = 0; i < Tiles3D.Length; ++i)
            {
                var t = Tiles3D[i];
                if (t == null)
                    continue;
                writer.Write(i);
                writer.Write(t.SizeXZ);
                writer.Write(t.SizeY);
                writer.Write(t.SlabMinVoxelY);
                writer.Write(t.VoxelSize);
                writer.Write(t.MaxDist);
                writer.Write(t.Data.Length);
                writer.Write(t.Data);
            }
        }
    }

    public static EsdfField Deserialize(BinaryReader reader)
    {
        var bmin = ReadVec3(reader);
        var bmax = ReadVec3(reader);
        int nx = reader.ReadInt32();
        int nz = reader.ReadInt32();
        _ = reader.ReadSingle();
        _ = reader.ReadSingle();

        int count2D = reader.ReadInt32();
        var temp2D = new (int idx, TileEsdf2D tile)[count2D];
        for (int i = 0; i < count2D; ++i)
        {
            int idx = reader.ReadInt32();
            int res = reader.ReadInt32();
            float maxDist = reader.ReadSingle();
            int len = reader.ReadInt32();
            var data = reader.ReadBytes(len);
            temp2D[i] = (idx, new TileEsdf2D(res, maxDist, data));
        }

        bool has3D = reader.ReadBoolean();
        var field = new EsdfField(bmin, bmax, nx, nz, has3D);
        foreach (var (idx, tile) in temp2D)
            field.SetTile2D(idx % nx, idx / nx, tile);

        if (has3D)
        {
            int count3D = reader.ReadInt32();
            for (int i = 0; i < count3D; ++i)
            {
                int idx = reader.ReadInt32();
                int sizeXZ = reader.ReadInt32();
                int sizeY = reader.ReadInt32();
                int slabMinY = reader.ReadInt32();
                float voxelSize = reader.ReadSingle();
                float maxDist = reader.ReadSingle();
                int len = reader.ReadInt32();
                var data = reader.ReadBytes(len);
                field.SetTile3D(idx % nx, idx / nx, new TileEsdf3D(sizeXZ, sizeY, slabMinY, voxelSize, maxDist, data));
            }
        }

        return field;
    }

    private static void WriteVec3(BinaryWriter w, Vector3 v)
    {
        w.Write(v.X);
        w.Write(v.Y);
        w.Write(v.Z);
    }

    private static Vector3 ReadVec3(BinaryReader r)
        => new(r.ReadSingle(), r.ReadSingle(), r.ReadSingle());
}
