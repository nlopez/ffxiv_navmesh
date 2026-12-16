using System;
using System.Numerics;
using System.Runtime.CompilerServices;

namespace Navmesh.Organic;

public static class OpenSimplex2
{
    private const float Root3Over3 = 0.577350269189626f;
    private const float Skew3D = 2f / 3f;
    private const float Norm3D = 1f / 0.0192f;

    // 24 unit-length-normalized 3D edge gradients (padded to 32 for bitmasking)
    private static readonly Vector3[] Gradients3D = BuildGradients();

    private static Vector3[] BuildGradients()
    {
        var raw = new Vector3[]
        {
            new( 1, 1, 0), new(-1, 1, 0), new( 1,-1, 0), new(-1,-1, 0),
            new( 1, 0, 1), new(-1, 0, 1), new( 1, 0,-1), new(-1, 0,-1),
            new( 0, 1, 1), new( 0,-1, 1), new( 0, 1,-1), new( 0,-1,-1),
            new( 1, 1, 0), new(-1, 1, 0), new( 1,-1, 0), new(-1,-1, 0),
            new( 1, 0, 1), new(-1, 0, 1), new( 1, 0,-1), new(-1, 0,-1),
            new( 0, 1, 1), new( 0,-1, 1), new( 0, 1,-1), new( 0,-1,-1),
            new( 1, 1, 1), new(-1, 1, 1), new( 1,-1, 1), new(-1,-1, 1),
            new( 1, 1,-1), new(-1, 1,-1), new( 1,-1,-1), new(-1,-1,-1),
        };
        for (int i = 0; i < raw.Length; ++i)
            raw[i] = Vector3.Normalize(raw[i]);
        return raw;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int FastRound(float x) => x >= 0f ? (int)(x + 0.5f) : (int)(x - 0.5f);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float GradDot(long seed, int ix, int iy, int iz, float dx, float dy, float dz)
    {
        ulong h = (ulong)seed;
        h ^= (ulong)(uint)ix * 0x9E3779B97F4A7C15UL;
        h ^= (ulong)(uint)iy * 0xBF58476D1CE4E5B9UL;
        h ^= (ulong)(uint)iz * 0x94D049BB133111EBUL;
        h ^= h >> 30;
        h *= 0xBF58476D1CE4E5B9UL;
        h ^= h >> 27;
        h *= 0x94D049BB133111EBUL;
        h ^= h >> 31;
        ref readonly var g = ref Gradients3D[(int)(h & 31UL)];
        return g.X * dx + g.Y * dy + g.Z * dz;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float Contrib(long seed, int ix, int iy, int iz, float dx, float dy, float dz)
    {
        float attn = 0.5f - (dx * dx + dy * dy + dz * dz);
        if (attn <= 0f)
            return 0f;
        float a2 = attn * attn;
        return a2 * a2 * GradDot(seed, ix, iy, iz, dx, dy, dz);
    }

    /// <summary>
    /// Evaluates smooth 3D OpenSimplex2 BCC-lattice gradient noise in [-1, 1].
    /// </summary>
    public static float Noise3(long seed, float x, float y, float z)
    {
        // Skew into BCC (two staggered simple cubic lattices)
        float r = (x + y + z) * Skew3D;
        float xr = r - x;
        float yr = r - y;
        float zr = r - z;

        // First simple cubic lattice
        int i1 = FastRound(xr);
        int j1 = FastRound(yr);
        int k1 = FastRound(zr);
        float dx1 = xr - i1;
        float dy1 = yr - j1;
        float dz1 = zr - k1;

        // Second simple cubic lattice (shifted by +0.5)
        float xr2 = xr + 0.5f;
        float yr2 = yr + 0.5f;
        float zr2 = zr + 0.5f;
        int i2 = FastRound(xr2);
        int j2 = FastRound(yr2);
        int k2 = FastRound(zr2);
        float dx2 = xr2 - i2;
        float dy2 = yr2 - j2;
        float dz2 = zr2 - k2;

        float value = 0f;
        value += Contrib(seed, i1, j1, k1, dx1, dy1, dz1);
        value += Contrib(seed ^ 0x517CC1B727220A95L, i2, j2, k2, dx2, dy2, dz2);

        // Closest axis-aligned neighbors on lattice 1 and lattice 2 inside the support radius
        int sx1 = dx1 >= 0f ? 1 : -1;
        int sy1 = dy1 >= 0f ? 1 : -1;
        int sz1 = dz1 >= 0f ? 1 : -1;
        value += Contrib(seed, i1 + sx1, j1, k1, dx1 - sx1, dy1, dz1);
        value += Contrib(seed, i1, j1 + sy1, k1, dx1, dy1 - sy1, dz1);
        value += Contrib(seed, i1, j1, k1 + sz1, dx1, dy1, dz1 - sz1);

        int sx2 = dx2 >= 0f ? 1 : -1;
        int sy2 = dy2 >= 0f ? 1 : -1;
        int sz2 = dz2 >= 0f ? 1 : -1;
        value += Contrib(seed ^ 0x517CC1B727220A95L, i2 + sx2, j2, k2, dx2 - sx2, dy2, dz2);
        value += Contrib(seed ^ 0x517CC1B727220A95L, i2, j2 + sy2, k2, dx2, dy2 - sy2, dz2);
        value += Contrib(seed ^ 0x517CC1B727220A95L, i2, j2, k2 + sz2, dx2, dy2, dz2 - sz2);

        _ = Root3Over3;
        return Math.Clamp(value * Norm3D, -1f, 1f);
    }
}

public readonly struct RotatedSimplexField
{
    public readonly Vector3 Row0;
    public readonly Vector3 Row1;
    public readonly Vector3 Row2;
    public readonly Vector3 PhaseOffset;
    public readonly float InvWavelength;
    public readonly long Seed;

    public RotatedSimplexField(Vector3 row0, Vector3 row1, Vector3 row2, Vector3 phaseOffset, float invWavelength, long seed)
    {
        Row0 = row0;
        Row1 = row1;
        Row2 = row2;
        PhaseOffset = phaseOffset;
        InvWavelength = invWavelength;
        Seed = seed;
    }

    public static RotatedSimplexField CreateRandom(Random rng, float wavelength)
    {
        float u1 = rng.NextSingle();
        float u2 = rng.NextSingle() * (MathF.PI * 2f);
        float u3 = rng.NextSingle() * (MathF.PI * 2f);

        float sq1 = MathF.Sqrt(1f - u1);
        float sq2 = MathF.Sqrt(u1);
        var q = new Quaternion(
            sq1 * MathF.Sin(u2),
            sq1 * MathF.Cos(u2),
            sq2 * MathF.Sin(u3),
            sq2 * MathF.Cos(u3));

        var m = Matrix4x4.CreateFromQuaternion(q);
        var row0 = new Vector3(m.M11, m.M12, m.M13);
        var row1 = new Vector3(m.M21, m.M22, m.M23);
        var row2 = new Vector3(m.M31, m.M32, m.M33);
        var phase = new Vector3(
            (rng.NextSingle() * 2f - 1f) * 512f,
            (rng.NextSingle() * 2f - 1f) * 512f,
            (rng.NextSingle() * 2f - 1f) * 512f);
        long seed = rng.NextInt64();
        float invLen = 1f / MathF.Max(1f, wavelength);
        return new RotatedSimplexField(row0, row1, row2, phase, invLen, seed);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float Sample(Vector3 pos)
    {
        var p = pos * InvWavelength;
        float qx = Vector3.Dot(Row0, p) + PhaseOffset.X;
        float qy = Vector3.Dot(Row1, p) + PhaseOffset.Y;
        float qz = Vector3.Dot(Row2, p) + PhaseOffset.Z;
        return OpenSimplex2.Noise3(Seed, qx, qy, qz);
    }
}
