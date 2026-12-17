using Dalamud.Hooking;
using Dalamud.Utility.Signatures;
using FFXIVClientStructs.FFXIV.Client.System.Framework;
using System;
using System.Runtime.InteropServices;

namespace Navmesh.Movement;

[StructLayout(LayoutKind.Explicit, Size = 0x2B0)]
public unsafe struct CameraEx
{
    [FieldOffset(0x140)] public float DirH; // 0 is north, increases CW
    [FieldOffset(0x144)] public float DirV; // 0 is horizontal, positive is looking up, negative looking down
    [FieldOffset(0x148)] public float InputDeltaHAdjusted;
    [FieldOffset(0x14C)] public float InputDeltaVAdjusted;
    [FieldOffset(0x150)] public float InputDeltaH;
    [FieldOffset(0x154)] public float InputDeltaV;
    [FieldOffset(0x158)] public float DirVMin; // -85deg by default
    [FieldOffset(0x15C)] public float DirVMax; // +45deg by default
}

public unsafe class OverrideCamera : IDisposable
{
    public bool Enabled
    {
        get => _rmiCameraHook.IsEnabled;
        set
        {
            if (value)
            {
                if (!_rmiCameraHook.IsEnabled)
                    ResetSmoothing();
                _rmiCameraHook.Enable();
            }
            else
            {
                _rmiCameraHook.Disable();
                ResetSmoothing();
            }
        }
    }

    public bool IgnoreUserInput; // if true - override even if user tries to change camera orientation, otherwise override only if user does nothing
    public Angle DesiredAzimuth;
    public Angle DesiredAltitude;
    public Angle SpeedH = 145.Degrees(); // per second
    public Angle SpeedV = 90.Degrees(); // per second
    public float SmoothTimeH = 0.28f;
    public float SmoothTimeV = 0.32f;
    public float TargetFilterTauH = 0.12f;
    public float TargetFilterTauV = 0.14f;

    private float _velH;
    private float _velV;
    private float _filteredAz;
    private float _filteredAlt;
    private bool _hasFilterState;

    private delegate void RMICameraDelegate(CameraEx* self, int inputMode, float speedH, float speedV);
    [Signature("48 8B C4 53 48 81 EC ?? ?? ?? ?? 44 0F 29 50 ??")]
    private Hook<RMICameraDelegate> _rmiCameraHook = null!;

    public OverrideCamera()
    {
        Service.Hook.InitializeFromAttributes(this);
        Service.Log.Information($"RMICamera address: 0x{_rmiCameraHook.Address:X}");
    }

    public void Dispose()
    {
        _rmiCameraHook.Dispose();
    }

    public void ResetSmoothing()
    {
        _velH = 0f;
        _velV = 0f;
        _hasFilterState = false;
    }

    private void RMICameraDetour(CameraEx* self, int inputMode, float speedH, float speedV)
    {
        _rmiCameraHook.Original(self, inputMode, speedH, speedV);
        if (IgnoreUserInput || inputMode == 0) // let user override...
        {
            float dt = Math.Clamp(Framework.Instance()->FrameDeltaTime, 1f / 300f, 0.05f);
            float curH = self->DirH;
            float curV = self->DirV;
            float targetH = DesiredAzimuth.Rad;
            float targetV = Math.Clamp(DesiredAltitude.Rad, self->DirVMin, self->DirVMax);

            if (!_hasFilterState)
            {
                _filteredAz = curH;
                _filteredAlt = curV;
                _velH = 0f;
                _velV = 0f;
                _hasFilterState = true;
            }

            float errFilterH = NormalizeRad(targetH - _filteredAz);
            if (MathF.Abs(errFilterH) > 2.88f && MathF.Abs(_velH) > 0.05f && MathF.Sign(errFilterH) != MathF.Sign(_velH))
                errFilterH = MathF.CopySign(2f * MathF.PI - MathF.Abs(errFilterH), _velH);

            float alphaH = TargetFilterTauH > 1e-4f ? 1f - MathF.Exp(-dt / TargetFilterTauH) : 1f;
            _filteredAz = NormalizeRad(_filteredAz + errFilterH * alphaH);

            float alphaV = TargetFilterTauV > 1e-4f ? 1f - MathF.Exp(-dt / TargetFilterTauV) : 1f;
            _filteredAlt += (targetV - _filteredAlt) * alphaV;

            self->InputDeltaH = StepCriticallyDampedAngle(curH, _filteredAz, ref _velH, SmoothTimeH, MathF.Max(0f, SpeedH.Rad), dt);
            self->InputDeltaV = StepCriticallyDampedLinear(curV, _filteredAlt, ref _velV, SmoothTimeV, MathF.Max(0f, SpeedV.Rad), dt);
        }
        else
        {
            _velH = 0f;
            _velV = 0f;
            _filteredAz = self->DirH;
            _filteredAlt = self->DirV;
            _hasFilterState = true;
        }
    }

    private static float NormalizeRad(float rad)
    {
        while (rad < -MathF.PI)
            rad += 2f * MathF.PI;
        while (rad > MathF.PI)
            rad -= 2f * MathF.PI;
        return rad;
    }

    private static float StepCriticallyDampedAngle(float current, float target, ref float velocity, float smoothTime, float maxSpeed, float dt)
    {
        if (maxSpeed <= 1e-5f)
        {
            velocity = 0f;
            return 0f;
        }

        float err = NormalizeRad(target - current);
        if (MathF.Abs(err) > 2.88f && MathF.Abs(velocity) > 0.05f && MathF.Sign(err) != MathF.Sign(velocity))
            err = MathF.CopySign(2f * MathF.PI - MathF.Abs(err), velocity);

        return StepCriticallyDampedDelta(err, ref velocity, smoothTime, maxSpeed, dt);
    }

    private static float StepCriticallyDampedLinear(float current, float target, ref float velocity, float smoothTime, float maxSpeed, float dt)
    {
        if (maxSpeed <= 1e-5f)
        {
            velocity = 0f;
            return 0f;
        }

        return StepCriticallyDampedDelta(target - current, ref velocity, smoothTime, maxSpeed, dt);
    }

    private static float StepCriticallyDampedDelta(float err, ref float velocity, float smoothTime, float maxSpeed, float dt)
    {
        if (MathF.Abs(err) < 1e-4f && MathF.Abs(velocity) < 1e-4f)
        {
            velocity = 0f;
            return 0f;
        }

        float st = MathF.Max(0.01f, smoothTime);
        float omega = 2f / st;
        float x = Math.Clamp(-err, -maxSpeed * st, maxSpeed * st);
        float exp = MathF.Exp(-omega * dt);
        float temp = (velocity + omega * x) * dt;
        velocity = (velocity - omega * temp) * exp;
        float xNew = (x + temp) * exp;
        float step = Math.Clamp(xNew - x, -maxSpeed * dt, maxSpeed * dt);
        velocity = Math.Clamp(velocity, -maxSpeed, maxSpeed);
        return step;
    }
}
