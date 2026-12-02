//! 真描边的字形轮廓抽取：用一枚最小 TTF 钉住「能拿到 outline」这条数据契约。

use gpui::glyph_outline_from_bytes;

#[test]
fn extracts_outline_from_a_real_font() {
    let bytes = include_bytes!("fixtures/glyf-min.ttf");
    // glyf-min 是为 miekg/dns 之类做的极小字体，至少 glyph 0 应能解出轮廓。
    let outline = glyph_outline_from_bytes(bytes, 0, 1);
    assert!(
        outline.is_supported(),
        "真字体应解出轮廓：upem={}, segs={}",
        outline.units_per_em,
        outline.segments.len()
    );
    assert!(outline.units_per_em > 0);
    assert!(!outline.segments.is_empty());
}

#[test]
fn unsupported_inputs_fall_back() {
    assert!(!glyph_outline_from_bytes(&[], 0, 0).is_supported());
    assert!(!glyph_outline_from_bytes(b"not a font", 0, 0).is_supported());
}
