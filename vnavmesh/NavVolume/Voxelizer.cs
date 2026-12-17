using System;
using System.Numerics;
using System.Runtime.CompilerServices;

namespace Navmesh.NavVolume;

// raw 1/2-bit-per-voxel container
// for downsampled mips, w is 0 for 'has solids', 1 for 'has non-solids'
public class Voxelizer
{
    public int NumX;
    public int NumY;
    public int NumZ;
    public int NumW; // 1 (if each voxel is solid or empty) or 2 (if it can be partially filled)
    public uint[] Words; // order is (w,y,x,z)

    public Voxelizer(int nx, int ny, int nz, bool partial = false)
    {
        if (!BitOperations.IsPow2(nx) || !BitOperations.IsPow2(ny) || !BitOperations.IsPow2(nz))
            throw new Exception($"Non-power-of-two size not supported: {nx}x{ny}x{nz}");
        NumX = nx;
        NumY = ny;
        NumZ = nz;
        NumW = partial ? 2 : 1;
        long totalBits = (long)nx * ny * nz * NumW;
        Words = new uint[(totalBits + 31) >> 5];
    }

    public Voxelizer(int nx, int ny, int nz, uint[] rawWords)
    {
        if (!BitOperations.IsPow2(nx) || !BitOperations.IsPow2(ny) || !BitOperations.IsPow2(nz))
            throw new Exception($"Non-power-of-two size not supported: {nx}x{ny}x{nz}");
        int neededWords = (nx * ny * nz + 31) >> 5;
        if (rawWords.Length < neededWords)
            throw new ArgumentException($"Word buffer too small: {rawWords.Length} < {neededWords}", nameof(rawWords));
        NumX = nx;
        NumY = ny;
        NumZ = nz;
        NumW = 1;
        Words = rawWords;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public int VoxelToIndex(int x, int y, int z) => (((z * NumX) + x) * NumY + y) * NumW;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public (bool solid, bool empty) Get(int idx)
    {
        bool solid = (Words[idx >> 5] & (1u << (idx & 31))) != 0;
        bool empty = NumW > 1 ? (Words[(idx + 1) >> 5] & (1u << ((idx + 1) & 31))) != 0 : !solid;
        return (solid, empty);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public (bool solid, bool empty) Get(int x, int y, int z) => Get(VoxelToIndex(x, y, z));

    public void AddSpan(int x, int z, int y0, int y1)
    {
        y0 = Math.Max(0, y0);
        y1 = Math.Min(NumY - 1, y1);
        if (y0 > y1)
            return;

        int idx0 = VoxelToIndex(x, y0, z);
        if (NumW == 1)
        {
            int idx1 = idx0 + (y1 - y0);
            int w0 = idx0 >> 5;
            int b0 = idx0 & 31;
            int w1 = idx1 >> 5;
            int b1 = idx1 & 31;
            uint endMask = b1 == 31 ? 0xFFFFFFFFu : ((1u << (b1 + 1)) - 1u);
            if (w0 == w1)
            {
                Words[w0] |= (~0u << b0) & endMask;
            }
            else
            {
                Words[w0] |= ~0u << b0;
                for (int w = w0 + 1; w < w1; ++w)
                    Words[w] = 0xFFFFFFFFu;
                Words[w1] |= endMask;
            }
            return;
        }

        for (int y = y0; y <= y1; ++y, idx0 += NumW)
            Words[idx0 >> 5] |= 1u << (idx0 & 31);
    }

    public Voxelizer Downsample(int dx, int dy, int dz)
    {
        var result = new Voxelizer(NumX / dx, NumY / dy, NumZ / dz, true);
        int shiftX = BitOperations.Log2((uint)dx);
        int shiftY = BitOperations.Log2((uint)dy);
        int shiftZ = BitOperations.Log2((uint)dz);

        // Fast word-level block path for 1-bit input volumes (e.g. L3 1024 -> L2 128)
        if (NumW == 1 && dy <= 32 && (32 % dy) == 0 && (NumY % 32) == 0)
        {
            int wordsPerCol = NumY >> 5;
            int outPerWord = 32 / dy;
            uint dyMask = dy == 32 ? 0xFFFFFFFFu : ((1u << dy) - 1u);
            int rNx = result.NumX;
            int rNy = result.NumY;
            int rNz = result.NumZ;
            uint[] srcWords = Words;
            uint[] dstWords = result.Words;

            uint emptyRunPattern = 0u;
            uint solidRunPattern = 0u;
            for (int k = 0; k < outPerWord; ++k)
            {
                emptyRunPattern |= 2u << (k * 2);
                solidRunPattern |= 1u << (k * 2);
            }
            bool canPackWord = ((rNy * 2) & 31) == 0 && ((outPerWord * 2) <= 32);

            if (canPackWord && wordsPerCol <= 32)
            {
                Span<uint> orWords = stackalloc uint[wordsPerCol];
                Span<uint> andWords = stackalloc uint[wordsPerCol];

                for (int rz = 0; rz < rNz; ++rz)
                {
                    int z0 = rz << shiftZ;
                    int z1 = z0 + dz;
                    for (int rx = 0; rx < rNx; ++rx)
                    {
                        int x0 = rx << shiftX;
                        int x1 = x0 + dx;
                        int dstColBase = ((rz * rNx) + rx) * rNy * 2;

                        orWords.Clear();
                        andWords.Fill(0xFFFFFFFFu);

                        for (int z = z0; z < z1; ++z)
                        {
                            int rowColBase = z * NumX;
                            for (int x = x0; x < x1; ++x)
                            {
                                int srcBase = (rowColBase + x) * wordsPerCol;
                                for (int wy = 0; wy < wordsPerCol; ++wy)
                                {
                                    uint w = srcWords[srcBase + wy];
                                    orWords[wy] |= w;
                                    andWords[wy] &= w;
                                }
                            }
                        }

                        for (int wy = 0; wy < wordsPerCol; ++wy)
                        {
                            uint orWord = orWords[wy];
                            uint andWord = andWords[wy];
                            int dstBitBase = dstColBase + wy * outPerWord * 2;
                            if (orWord == 0u)
                            {
                                dstWords[dstBitBase >> 5] |= emptyRunPattern << (dstBitBase & 31);
                            }
                            else if (andWord == 0xFFFFFFFFu)
                            {
                                dstWords[dstBitBase >> 5] |= solidRunPattern << (dstBitBase & 31);
                            }
                            else
                            {
                                uint outMask = 0u;
                                for (int k = 0; k < outPerWord; ++k)
                                {
                                    int sh = k * dy;
                                    if (((orWord >> sh) & dyMask) != 0u)
                                        outMask |= 1u << (k * 2);
                                    if (((andWord >> sh) & dyMask) != dyMask)
                                        outMask |= 2u << (k * 2);
                                }
                                dstWords[dstBitBase >> 5] |= outMask << (dstBitBase & 31);
                            }
                        }
                    }
                }
                return result;
            }
            else if (canPackWord)
            {
                for (int rz = 0; rz < rNz; ++rz)
                {
                    int z0 = rz << shiftZ;
                    int z1 = z0 + dz;
                    for (int rx = 0; rx < rNx; ++rx)
                    {
                        int x0 = rx << shiftX;
                        int x1 = x0 + dx;
                        int dstColBase = ((rz * rNx) + rx) * rNy * 2;

                        for (int wy = 0; wy < wordsPerCol; ++wy)
                        {
                            uint orWord = 0u;
                            uint andWord = 0xFFFFFFFFu;
                            for (int z = z0; z < z1; ++z)
                            {
                                int rowColBase = z * NumX;
                                for (int x = x0; x < x1; ++x)
                                {
                                    uint w = srcWords[(rowColBase + x) * wordsPerCol + wy];
                                    orWord |= w;
                                    andWord &= w;
                                }
                            }

                            int dstBitBase = dstColBase + wy * outPerWord * 2;
                            if (orWord == 0u)
                            {
                                dstWords[dstBitBase >> 5] |= emptyRunPattern << (dstBitBase & 31);
                            }
                            else if (andWord == 0xFFFFFFFFu)
                            {
                                dstWords[dstBitBase >> 5] |= solidRunPattern << (dstBitBase & 31);
                            }
                            else
                            {
                                uint outMask = 0u;
                                for (int k = 0; k < outPerWord; ++k)
                                {
                                    int sh = k * dy;
                                    if (((orWord >> sh) & dyMask) != 0u)
                                        outMask |= 1u << (k * 2);
                                    if (((andWord >> sh) & dyMask) != dyMask)
                                        outMask |= 2u << (k * 2);
                                }
                                dstWords[dstBitBase >> 5] |= outMask << (dstBitBase & 31);
                            }
                        }
                    }
                }
                return result;
            }

            int wIdx = 0;
            for (int z = 0; z < NumZ; ++z)
            {
                int rz = z >> shiftZ;
                for (int x = 0; x < NumX; ++x)
                {
                    int rx = x >> shiftX;
                    int dstColBase = ((rz * rNx) + rx) * rNy * 2;

                    for (int wy = 0; wy < wordsPerCol; ++wy, ++wIdx)
                    {
                        uint word = srcWords[wIdx];
                        int ryBase = wy * outPerWord;
                        if (word == 0u)
                        {
                            for (int k = 0; k < outPerWord; ++k)
                            {
                                int db = dstColBase + ((ryBase + k) << 1) + 1;
                                dstWords[db >> 5] |= 1u << (db & 31);
                            }
                            continue;
                        }
                        if (word == 0xFFFFFFFFu)
                        {
                            for (int k = 0; k < outPerWord; ++k)
                            {
                                int db = dstColBase + ((ryBase + k) << 1);
                                dstWords[db >> 5] |= 1u << (db & 31);
                            }
                            continue;
                        }

                        for (int k = 0; k < outPerWord; ++k)
                        {
                            uint sub = (word >> (k * dy)) & dyMask;
                            int db = dstColBase + ((ryBase + k) << 1);
                            if (sub != 0u)
                                dstWords[db >> 5] |= 1u << (db & 31);
                            if (sub != dyMask)
                                dstWords[(db + 1) >> 5] |= 1u << ((db + 1) & 31);
                        }
                    }
                }
            }
            return result;
        }

        // Fast word-level path for 2-bit partial volumes (e.g. L2 128 -> L1 16, L1 16 -> L0 16)
        if (NumW == 2 && dy <= 16 && (16 % dy) == 0 && (NumY % 16) == 0)
        {
            int wordsPerCol = NumY >> 4;
            int outPerWord = 16 / dy;
            uint groupBaseMask = dy == 16 ? 0xFFFFFFFFu : ((1u << (dy * 2)) - 1u);
            int rNx = result.NumX;
            int rNy = result.NumY;
            uint[] srcWords = Words;
            uint[] dstWords = result.Words;

            int wIdx = 0;
            for (int z = 0; z < NumZ; ++z)
            {
                int rz = z >> shiftZ;
                for (int x = 0; x < NumX; ++x)
                {
                    int rx = x >> shiftX;
                    int dstColBase = ((rz * rNx) + rx) * rNy * 2;
                    for (int wy = 0; wy < wordsPerCol; ++wy, ++wIdx)
                    {
                        uint word = srcWords[wIdx];
                        if (word == 0u)
                            continue;

                        uint hasSolid = word & 0x55555555u;
                        uint hasEmpty = word & 0xAAAAAAAAu;
                        int ryBase = wy * outPerWord;
                        for (int k = 0; k < outPerWord; ++k)
                        {
                            uint gMask = groupBaseMask << (k * dy * 2);
                            int db = dstColBase + ((ryBase + k) << 1);
                            if ((hasSolid & gMask) != 0u)
                                dstWords[db >> 5] |= 1u << (db & 31);
                            if ((hasEmpty & gMask) != 0u)
                                dstWords[(db + 1) >> 5] |= 1u << ((db + 1) & 31);
                        }
                    }
                }
            }
            return result;
        }

        // General fallback
        int idx = 0;
        for (int z = 0; z < NumZ; ++z)
        {
            for (int x = 0; x < NumX; ++x)
            {
                for (int y = 0; y < NumY; ++y, idx += NumW)
                {
                    var (solid, empty) = Get(idx);
                    int resIndex = result.VoxelToIndex(x >> shiftX, y >> shiftY, z >> shiftZ);
                    if (solid)
                        result.Words[resIndex >> 5] |= 1u << (resIndex & 31);
                    if (empty)
                        result.Words[(resIndex + 1) >> 5] |= 1u << ((resIndex + 1) & 31);
                }
            }
        }
        return result;
    }
}
