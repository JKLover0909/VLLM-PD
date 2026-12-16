"""Sinh ảnh thương hiệu cho trang Chainlit (chạy lại khi cần đổi tên/màu).

    agent/.venv/bin/python agent/apps/msm/public/make_assets.py
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PUBLIC = Path(__file__).resolve().parent
FONT_REGULAR = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
TEAL = (14, 128, 119)
WHITE = (255, 255, 255)
LOGO_TEXT = "MSM Agent · dùng thử"


def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


def _centered(draw: ImageDraw.ImageDraw, size: tuple[int, int], text: str,
              font: ImageFont.FreeTypeFont, fill) -> None:
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    x = (size[0] - (right - left)) // 2 - left
    y = (size[1] - (bottom - top)) // 2 - top
    draw.text((x, y), text, font=font, fill=fill)


def make_avatar() -> Path:
    path = PUBLIC / "avatars" / "msm_agent.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (64, 64), TEAL)
    draw = ImageDraw.Draw(image)
    _centered(draw, (64, 64), "MSM", _font(FONT_BOLD, 20), WHITE)
    image.save(path)
    return path


def make_logo(theme: str, color) -> Path:
    path = PUBLIC / f"logo_{theme}.png"
    image = Image.new("RGBA", (360, 80), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    _centered(draw, (360, 80), LOGO_TEXT, _font(FONT_REGULAR, 28), color)
    image.save(path)
    return path


def main() -> None:
    print(make_avatar())
    print(make_logo("light", TEAL + (255,)))
    print(make_logo("dark", WHITE + (255,)))


if __name__ == "__main__":
    main()
