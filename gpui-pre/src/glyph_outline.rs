//! 从 sfnt 字节抽字形轮廓，供真描边（PathBuilder::stroke）使用。
//!
//! 平台后端只需交出字体字节与 face index；这里统一用 ttf-parser 生成
//! [`GlyphOutlineSegment`]，坐标保持 font units，绘制期按 `units_per_em` 缩放。
//! 位图字形 / 解析失败返回 unsupported，调用方回退到旧的图集偏移近似。

use crate::platform::{GlyphOutline, GlyphOutlineSegment};

struct OutlineSink {
    segments: Vec<GlyphOutlineSegment>,
}

impl ttf_parser::OutlineBuilder for OutlineSink {
    fn move_to(&mut self, x: f32, y: f32) {
        self.segments.push(GlyphOutlineSegment::Move { x, y });
    }
    fn line_to(&mut self, x: f32, y: f32) {
        self.segments.push(GlyphOutlineSegment::Line { x, y });
    }
    fn quad_to(&mut self, cx: f32, cy: f32, x: f32, y: f32) {
        self.segments
            .push(GlyphOutlineSegment::Quad { cx, cy, x, y });
    }
    fn curve_to(&mut self, c1x: f32, c1y: f32, c2x: f32, c2y: f32, x: f32, y: f32) {
        self.segments.push(GlyphOutlineSegment::Cubic {
            c1x, c1y, c2x, c2y, x, y,
        });
    }
    fn close(&mut self) {
        self.segments.push(GlyphOutlineSegment::Close);
    }
}

/// 从字体字节抽一个字形的轮廓。
pub fn glyph_outline_from_bytes(
    bytes: &[u8],
    face_index: u32,
    glyph_id: u32,
) -> GlyphOutline {
    let Ok(face) = ttf_parser::Face::parse(bytes, face_index) else {
        return GlyphOutline::unsupported();
    };
    let units_per_em = face.units_per_em();
    if units_per_em == 0 {
        return GlyphOutline::unsupported();
    }
    let Ok(gid16) = u16::try_from(glyph_id) else {
        return GlyphOutline::unsupported();
    };
    let gid = ttf_parser::GlyphId(gid16);
    let mut sink = OutlineSink {
        segments: Vec::new(),
    };
    let outlined = face.outline_glyph(gid, &mut sink);
    if outlined.is_none() || sink.segments.is_empty() {
        return GlyphOutline::unsupported();
    }
    GlyphOutline {
        units_per_em,
        segments: sink.segments,
    }
}

#[cfg(test)]
mod tests {
    use super::glyph_outline_from_bytes;

    #[test]
    fn empty_bytes_are_unsupported() {
        assert!(!glyph_outline_from_bytes(&[], 0, 0).is_supported());
    }
}
