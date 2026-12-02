//! 真字形描边：把平台抽出的 outline 喂进 PathBuilder::stroke，先描边后填字身。
//!
//! 平台没有 outline 通道时调用方回退到旧的图集偏移近似（见 `paint_glyph_with_stroke`）。

use crate::{
    GlyphOutline, GlyphOutlineSegment, Path, PathBuilder, Pixels, Point, Window, point, px,
};

fn push_outline(builder: &mut PathBuilder, outline: &GlyphOutline, origin: Point<Pixels>, scale: f32) {
    let at = |x: f32, y: f32| point(origin.x + px(x * scale), origin.y - px(y * scale));
    for seg in &outline.segments {
        match *seg {
            GlyphOutlineSegment::Move { x, y } => builder.move_to(at(x, y)),
            GlyphOutlineSegment::Line { x, y } => builder.line_to(at(x, y)),
            GlyphOutlineSegment::Quad { cx, cy, x, y } => {
                builder.curve_to(at(x, y), at(cx, cy))
            }
            GlyphOutlineSegment::Cubic {
                c1x, c1y, c2x, c2y, x, y,
            } => builder.cubic_bezier_to(at(x, y), at(c1x, c1y), at(c2x, c2y)),
            GlyphOutlineSegment::Close => builder.close(),
        }
    }
}

fn build_path(
    outline: &GlyphOutline,
    origin: Point<Pixels>,
    scale: f32,
    width: Option<Pixels>,
) -> Option<Path> {
    let mut builder = match width {
        Some(w) => PathBuilder::stroke(w),
        None => PathBuilder::fill(),
    };
    push_outline(&mut builder, outline, origin, scale);
    builder.build().ok()
}

/// 画真描边 + 填字身。成功返回 true；任一步失败由调用方回退近似。
pub(crate) fn paint_outline_stroke(
    window: &mut Window,
    outline: &GlyphOutline,
    origin: Point<Pixels>,
    font_size: Pixels,
    stroke_width: Pixels,
    stroke_color: crate::Hsla,
    fill_color: crate::Hsla,
) -> bool {
    let scale = font_size.0 / outline.units_per_em.max(1) as f32;
    let (Some(stroke), Some(fill)) = (
        build_path(outline, origin, scale, Some(stroke_width)),
        build_path(outline, origin, scale, None),
    ) else {
        return false;
    };
    window.paint_path(stroke, stroke_color);
    window.paint_path(fill, fill_color);
    true
}
