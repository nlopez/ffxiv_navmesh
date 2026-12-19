using System;

namespace Navmesh.Gpu;

/// <summary>
/// Pure-C# offline shim providing the constants and 1D Felzenszwalb-Huttenlocher EDT
/// routine referenced by <see cref="EsdfField"/> without pulling in SharpDX/D3D11.
/// </summary>
internal static class GpuJumpFlood
{
    public const int Grid2DRes = 256;
    public const float MaxDist2D = 16.0f;
    public const float MaxDist3D = 32.0f;

    private static readonly float[] Inv2Delta = BuildInv2Delta(1025);

    private static float[] BuildInv2Delta(int len)
    {
        var arr = new float[len];
        for (int i = 1; i < len; ++i)
            arr[i] = 0.5f / i;
        return arr;
    }

    internal static void Edt1D(ReadOnlySpan<float> f, Span<float> d, int n, Span<int> v, Span<float> z)
    {
        const float Inf = 1e20f;
        int k = 0;
        v[0] = 0;
        z[0] = -Inf;
        z[1] = Inf;

        float[] inv2 = Inv2Delta;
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
                if (fvk >= Inf)
                {
                    s = -Inf;
                }
                else
                {
                    int delta = q - vk;
                    float mul = delta < inv2.Length ? inv2[delta] : (0.5f / delta);
                    s = ((fq + q * (float)q) - (fvk + vk * (float)vk)) * mul;
                }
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
}
