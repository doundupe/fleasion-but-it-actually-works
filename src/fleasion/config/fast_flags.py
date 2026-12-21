"""The FastFlags Fleasion may write, and the ones a shared config may carry.

Roblox only honours an allowlist of FastFlags from ClientAppSettings.json.
These mirror Fishstrap's ``FastFlagManager.cs`` presets. Configs are shared
between people, so a config's FastFlags are limited to this list.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from collections.abc import Mapping

# Preset flag name mapping (mirrors Fishstrap PresetFlags)

PRESET_FLAGS: dict[str, str] = {
    'Rendering.ManualFullscreen': 'FFlagHandleAltEnterFullscreenManually',
    'Rendering.DisableScaling': 'DFFlagDisableDPIScale',
    'Rendering.MSAA': 'FIntDebugForceMSAASamples',
    'Rendering.FRMQualityOverride': 'DFIntDebugFRMQualityLevelOverride',
    'Rendering.Mode.DisableD3D11': 'FFlagDebugGraphicsDisableDirect3D11',
    'Rendering.Mode.D3D11': 'FFlagDebugGraphicsPreferD3D11',
    'Rendering.Mode.Vulkan': 'FFlagDebugGraphicsPreferVulkan',
    'Rendering.Mode.OpenGL': 'FFlagDebugGraphicsPreferOpenGL',
    'Geometry.MeshLOD.Static': 'DFIntCSGLevelOfDetailSwitchingDistanceStatic',
    'Geometry.MeshLOD.L0': 'DFIntCSGLevelOfDetailSwitchingDistance',
    'Geometry.MeshLOD.L12': 'DFIntCSGLevelOfDetailSwitchingDistanceL12',
    'Geometry.MeshLOD.L23': 'DFIntCSGLevelOfDetailSwitchingDistanceL23',
    'Geometry.MeshLOD.L34': 'DFIntCSGLevelOfDetailSwitchingDistanceL34',
    'Rendering.TextureQuality.OverrideEnabled': 'DFFlagTextureQualityOverrideEnabled',
    'Rendering.TextureQuality.Level': 'DFIntTextureQualityOverride',
}

# Additional standalone toggles not in the preset dict above
EXTRA_FLAGS: dict[str, str] = {
    'grey_sky': 'FFlagDebugSkyGray',
    'pause_voxelizer': 'DFFlagDebugPauseVoxelizer',
    'grass_max': 'FIntFRMMaxGrassDistance',
    'grass_min': 'FIntFRMMinGrassDistance',
    'grass_motion': 'FIntGrassMovementReducedMotionFactor',
}

ALLOWLISTED_FLAGS: frozenset[str] = frozenset({*PRESET_FLAGS.values(), *EXTRA_FLAGS.values()})


def _flag_text(value: object) -> str | None:
    if isinstance(value, bool):
        return 'True' if value else 'False'
    if isinstance(value, int | float):
        return str(int(value)) if float(value).is_integer() else str(value)
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def normalize_fast_flags(raw: object) -> dict[str, str]:
    """Allowlisted flags from *raw* as ClientAppSettings strings; drop anything else."""
    if not isinstance(raw, dict):
        return {}
    flags: dict[str, str] = {}
    for name, value in cast('Mapping[Any, object]', raw).items():
        if not isinstance(name, str) or name not in ALLOWLISTED_FLAGS:
            continue
        text = _flag_text(value)
        if text is not None:
            flags[name] = text
    return flags
