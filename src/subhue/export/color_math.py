from __future__ import annotations

import math


def hex_to_rgb(color: str) -> tuple[int, int, int]:
    value = color.strip().lstrip("#")
    if len(value) != 6:
        raise ValueError(f"invalid hex color: {color}")
    return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)


def rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return "#{:02X}{:02X}{:02X}".format(*(max(0, min(255, round(c))) for c in rgb))


def srgb_to_linear(c: float) -> float:
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def linear_to_srgb(c: float) -> float:
    if c <= 0.0031308:
        return max(0.0, min(1.0, 12.92 * c))
    return max(0.0, min(1.0, 1.055 * (max(c, 0.0) ** (1 / 2.4)) - 0.055))


def rgb_to_oklab(rgb: tuple[float, float, float]) -> tuple[float, float, float]:
    r, g, b = (srgb_to_linear(c / 255.0) for c in rgb)
    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    l_ = math.copysign(abs(l) ** (1 / 3), l)
    m_ = math.copysign(abs(m) ** (1 / 3), m)
    s_ = math.copysign(abs(s) ** (1 / 3), s)
    return (
        0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
        1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
        0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
    )


def oklab_to_rgb(lab: tuple[float, float, float]) -> tuple[int, int, int]:
    L, a, b = lab
    l_ = L + 0.3963377774 * a + 0.2158037573 * b
    m_ = L - 0.1055613458 * a - 0.0638541728 * b
    s_ = L - 0.0894841775 * a - 1.2914855480 * b
    l = l_**3
    m = m_**3
    s = s_**3
    r = 4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    bl = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s

    def _ch(c: float) -> int:
        return round(linear_to_srgb(max(0.0, min(1.0, c))) * 255)

    return (_ch(r), _ch(g), _ch(bl))


def gradient_color(colors: list[str], t: float) -> str:
    if not colors:
        return "#FFFFFF"
    if len(colors) == 1:
        return colors[0].upper()
    t = max(0.0, min(1.0, t))
    scaled = t * (len(colors) - 1)
    idx = min(int(scaled), len(colors) - 2)
    local_t = scaled - idx
    c1 = rgb_to_oklab(hex_to_rgb(colors[idx]))
    c2 = rgb_to_oklab(hex_to_rgb(colors[idx + 1]))
    lab = (
        c1[0] + (c2[0] - c1[0]) * local_t,
        c1[1] + (c2[1] - c1[1]) * local_t,
        c1[2] + (c2[2] - c1[2]) * local_t,
    )
    return rgb_to_hex(oklab_to_rgb(lab))


def relative_luminance(color: str) -> float:
    r, g, b = (srgb_to_linear(c / 255.0) for c in hex_to_rgb(color))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast_color(colors: list[str], dark: str = "#101010", light: str = "#FFFFFF") -> str:
    if not colors:
        return dark
    lum = sum(relative_luminance(c) for c in colors) / len(colors)
    return dark if lum > 0.35 else light


def ass_bgr(color: str) -> str:
    r, g, b = hex_to_rgb(color)
    return f"{b:02X}{g:02X}{r:02X}"


def ass_color_tag(color: str, field: int | None = None) -> str:
    """field: 1 primary, 3 outline, 4 shadow"""
    prefix = f"\\{field}c" if field else "\\c"
    return f"{{{prefix}&H{ass_bgr(color)}&}}"


def ass_style_color(color: str) -> str:
    return f"&H00{ass_bgr(color)}"


def mix_colors(colors: list[str]) -> str:
    if not colors:
        return "#FFFFFF"
    return gradient_color(colors, 0.5)


def tint_outline(color: str, *, lightness_scale: float = 0.62, chroma_scale: float = 0.85) -> str:
    """Derive a same-hue darkened/softened outline color in Oklab to avoid hue clashes."""
    L, a, b = rgb_to_oklab(hex_to_rgb(color))
    new_L = max(0.18, min(0.88, L * lightness_scale))
    return rgb_to_hex(oklab_to_rgb((new_L, a * chroma_scale, b * chroma_scale)))
