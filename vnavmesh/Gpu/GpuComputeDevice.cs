using SharpDX.D3DCompiler;
using SharpDX.Direct3D;
using SharpDX.Direct3D11;
using SharpDX.DXGI;
using System;
using System.Collections.Concurrent;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Buffer = SharpDX.Direct3D11.Buffer;
using Device = SharpDX.Direct3D11.Device;

namespace Navmesh.Gpu;

/// <summary>
/// Isolated standalone Direct3D 11 compute/rasterization device safe for off-thread background builds
/// and independent per-frame tactical grids without touching the game's render context.
/// </summary>
public sealed class GpuComputeDevice : IDisposable
{
    public Device Device { get; }
    public DeviceContext Context { get; }
    public object SyncRoot { get; } = new();
    public bool IsWarp { get; }

    private volatile bool _disposed;
    public bool IsDisposed => _disposed;

    private static readonly ConcurrentDictionary<(string Source, string Entry, string Profile), byte[]> _shaderCache = new();
    private static readonly object _sharedLock = new();
    private static GpuComputeDevice? _sharedInstance;

    private GpuComputeDevice(Device device, bool isWarp)
    {
        Device = device;
        Context = device.ImmediateContext;
        IsWarp = isWarp;
    }

    public static GpuComputeDevice? GetOrCreateShared(bool allowWarpFallback = true)
    {
        lock (_sharedLock)
        {
            if (_sharedInstance != null && !_sharedInstance._disposed)
                return _sharedInstance;

            _sharedInstance = TryCreate(allowWarpFallback);
            return _sharedInstance;
        }
    }

    public static void ShutdownShared()
    {
        GpuComputeDevice? toDispose;
        lock (_sharedLock)
        {
            toDispose = _sharedInstance;
            _sharedInstance = null;
        }
        toDispose?.Dispose();
    }

    public static GpuComputeDevice? TryCreate(bool allowWarpFallback = true)
    {
        var levels = new[] { FeatureLevel.Level_11_0 };
        try
        {
            var dev = new Device(DriverType.Hardware, DeviceCreationFlags.None, levels);
            Service.Log?.Debug($"[GpuComputeDevice] Initialized D3D11 hardware device ({dev.FeatureLevel})");
            return new GpuComputeDevice(dev, isWarp: false);
        }
        catch (Exception ex)
        {
            Service.Log?.Warning($"[GpuComputeDevice] Hardware D3D11 device creation failed: {ex.Message}");
        }

        if (allowWarpFallback)
        {
            try
            {
                var dev = new Device(DriverType.Warp, DeviceCreationFlags.None, levels);
                Service.Log?.Debug($"[GpuComputeDevice] Initialized D3D11 WARP fallback device ({dev.FeatureLevel})");
                return new GpuComputeDevice(dev, isWarp: true);
            }
            catch (Exception ex)
            {
                Service.Log?.Warning($"[GpuComputeDevice] WARP D3D11 device creation failed: {ex.Message}");
            }
        }

        return null;
    }

    public (VertexShader Shader, byte[] Bytecode) CompileVertexShader(string source, string entryPoint = "vs")
    {
        byte[] bytes = GetOrCompileBytecode(source, entryPoint, "vs_5_0");
        return (new VertexShader(Device, bytes), bytes);
    }

    public GeometryShader CompileGeometryShader(string source, string entryPoint = "gs")
        => new(Device, GetOrCompileBytecode(source, entryPoint, "gs_5_0"));

    public PixelShader CompilePixelShader(string source, string entryPoint = "ps")
        => new(Device, GetOrCompileBytecode(source, entryPoint, "ps_5_0"));

    public ComputeShader CompileComputeShader(string source, string entryPoint = "cs")
        => new(Device, GetOrCompileBytecode(source, entryPoint, "cs_5_0"));

    private static byte[] GetOrCompileBytecode(string source, string entryPoint, string profile)
    {
        return _shaderCache.GetOrAdd((source, entryPoint, profile), static key =>
        {
            using var res = CompileShader(key.Source, key.Entry, key.Profile);
            return res.Bytecode.Data;
        });
    }

    private static CompilationResult CompileShader(string source, string entryPoint, string profile)
    {
        var res = ShaderBytecode.Compile(source, entryPoint, profile, ShaderFlags.OptimizationLevel3);
        if (res.HasErrors || res.Bytecode == null)
        {
            var msg = res.Message ?? "Unknown HLSL compilation error";
            res.Dispose();
            throw new InvalidOperationException($"HLSL compile failed ({profile} {entryPoint}): {msg}");
        }
        return res;
    }

    public Buffer CreateConstantBuffer<T>() where T : unmanaged
    {
        int size = ((Unsafe.SizeOf<T>() + 15) / 16) * 16;
        return new Buffer(Device, new BufferDescription
        {
            SizeInBytes = size,
            Usage = ResourceUsage.Default,
            BindFlags = BindFlags.ConstantBuffer,
            CpuAccessFlags = CpuAccessFlags.None,
            OptionFlags = ResourceOptionFlags.None,
        });
    }

    public void UpdateConstantBuffer<T>(Buffer cb, in T value) where T : unmanaged
    {
        var copy = value;
        Context.UpdateSubresource(ref copy, cb);
    }

    public unsafe Buffer CreateStructuredBuffer<T>(ReadOnlySpan<T> data, out ShaderResourceView srv) where T : unmanaged
    {
        int stride = Unsafe.SizeOf<T>();
        int count = Math.Max(1, data.Length);
        var desc = new BufferDescription
        {
            SizeInBytes = count * stride,
            Usage = ResourceUsage.Default,
            BindFlags = BindFlags.ShaderResource,
            CpuAccessFlags = CpuAccessFlags.None,
            OptionFlags = ResourceOptionFlags.BufferStructured,
            StructureByteStride = stride,
        };

        Buffer buf;
        if (data.IsEmpty)
        {
            var dummy = new T[1];
            fixed (T* ptr = dummy)
                buf = new Buffer(Device, (nint)ptr, desc);
        }
        else
        {
            fixed (T* ptr = data)
                buf = new Buffer(Device, (nint)ptr, desc);
        }

        srv = new ShaderResourceView(Device, buf, new ShaderResourceViewDescription
        {
            Format = Format.Unknown,
            Dimension = ShaderResourceViewDimension.Buffer,
            Buffer = new ShaderResourceViewDescription.BufferResource
            {
                FirstElement = 0,
                ElementCount = count,
            },
        });
        return buf;
    }

    public Buffer CreateRWStructuredBuffer<T>(int count, out ShaderResourceView srv, out UnorderedAccessView uav) where T : unmanaged
    {
        int stride = Unsafe.SizeOf<T>();
        count = Math.Max(1, count);
        var buf = new Buffer(Device, new BufferDescription
        {
            SizeInBytes = count * stride,
            Usage = ResourceUsage.Default,
            BindFlags = BindFlags.UnorderedAccess | BindFlags.ShaderResource,
            CpuAccessFlags = CpuAccessFlags.None,
            OptionFlags = ResourceOptionFlags.BufferStructured,
            StructureByteStride = stride,
        });

        srv = new ShaderResourceView(Device, buf, new ShaderResourceViewDescription
        {
            Format = Format.Unknown,
            Dimension = ShaderResourceViewDimension.Buffer,
            Buffer = new ShaderResourceViewDescription.BufferResource
            {
                FirstElement = 0,
                ElementCount = count,
            },
        });

        uav = new UnorderedAccessView(Device, buf, new UnorderedAccessViewDescription
        {
            Format = Format.Unknown,
            Dimension = UnorderedAccessViewDimension.Buffer,
            Buffer = new UnorderedAccessViewDescription.BufferResource
            {
                FirstElement = 0,
                ElementCount = count,
            },
        });
        return buf;
    }

    public Buffer CreateTypedUIntBuffer(int count, out ShaderResourceView srv, out UnorderedAccessView uav)
    {
        count = Math.Max(1, count);
        var buf = new Buffer(Device, new BufferDescription
        {
            SizeInBytes = count * sizeof(uint),
            Usage = ResourceUsage.Default,
            BindFlags = BindFlags.UnorderedAccess | BindFlags.ShaderResource,
            CpuAccessFlags = CpuAccessFlags.None,
            OptionFlags = ResourceOptionFlags.None,
        });

        srv = new ShaderResourceView(Device, buf, new ShaderResourceViewDescription
        {
            Format = Format.R32_UInt,
            Dimension = ShaderResourceViewDimension.Buffer,
            Buffer = new ShaderResourceViewDescription.BufferResource
            {
                FirstElement = 0,
                ElementCount = count,
            },
        });

        uav = new UnorderedAccessView(Device, buf, new UnorderedAccessViewDescription
        {
            Format = Format.R32_UInt,
            Dimension = UnorderedAccessViewDimension.Buffer,
            Buffer = new UnorderedAccessViewDescription.BufferResource
            {
                FirstElement = 0,
                ElementCount = count,
            },
        });
        return buf;
    }

    public unsafe void UploadBuffer<T>(Buffer gpuBuf, ReadOnlySpan<T> data, int dstOffsetElements = 0) where T : unmanaged
    {
        if (data.IsEmpty)
            return;
        int stride = Unsafe.SizeOf<T>();
        int byteOffset = dstOffsetElements * stride;
        var region = new ResourceRegion(byteOffset, 0, 0, byteOffset + data.Length * stride, 1, 1);
        fixed (T* ptr = data)
            Context.UpdateSubresource(gpuBuf, 0, region, (nint)ptr, 0, 0);
    }

    public Buffer CreateStagingBuffer(int sizeInBytes)
    {
        return new Buffer(Device, new BufferDescription
        {
            SizeInBytes = Math.Max(4, sizeInBytes),
            Usage = ResourceUsage.Staging,
            BindFlags = BindFlags.None,
            CpuAccessFlags = CpuAccessFlags.Read,
            OptionFlags = ResourceOptionFlags.None,
        });
    }

    public unsafe void Readback<T>(Buffer gpuBuf, Buffer stagingBuf, Span<T> dest, int elementOffset = 0) where T : unmanaged
    {
        if (dest.IsEmpty)
            return;

        int stride = Unsafe.SizeOf<T>();
        int byteSize = dest.Length * stride;
        var srcRegion = new ResourceRegion(elementOffset * stride, 0, 0, (elementOffset + dest.Length) * stride, 1, 1);
        Context.CopySubresourceRegion(gpuBuf, 0, srcRegion, stagingBuf, 0);

        var box = Context.MapSubresource(stagingBuf, 0, MapMode.Read, SharpDX.Direct3D11.MapFlags.None);
        try
        {
            fixed (T* dstPtr = dest)
                BufferCopy(box.DataPointer, (nint)dstPtr, byteSize);
        }
        finally
        {
            Context.UnmapSubresource(stagingBuf, 0);
        }
    }

    private static unsafe void BufferCopy(nint src, nint dst, int bytes)
        => System.Buffer.MemoryCopy((void*)src, (void*)dst, bytes, bytes);

    public void Dispose()
    {
        lock (SyncRoot)
        {
            if (_disposed)
                return;
            _disposed = true;
            Context.ClearState();
            Context.Flush();
            Context.Dispose();
            Device.Dispose();
        }
    }
}
