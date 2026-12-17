//! Writing SVG by hand: a canvas that collects elements as text.
//!
//! Text is set in the KaTeX fonts, which are Computer Modern, the LaTeX
//! default and the same face the book's formulas use. A figure is shown
//! through `<img>`, which cannot reach the page's fonts, so the two font
//! files travel inside every SVG as base64 data. That costs about 57 kB per
//! figure and makes it look the same in any browser.
//!
//! In a label, text between `$…$` is set as maths: the KaTeX math italic,
//! as LaTeX sets a variable. `"$τ$ = 1"` comes out as an italic τ and an
//! upright "= 1". Write the Greek letter itself, not a TeX command.

pub const INK: &str = "#191919";
pub const INK2: &str = "#666666";
pub const GRID: &str = "#e7e7e7";
pub const AXIS: &str = "#c2c2c2";
pub const BLUE: &str = "#257de0";
pub const ORANGE: &str = "#f47230";
/// One hue, light to dark, for an ordered quantity such as depth.
pub const RAMP: [&str; 4] = ["#84b9f3", "#519ced", "#2370cd", "#0e3d7e"];
const WHITE: &str = "#ffffff";

const MAIN_FONT: &[u8] = include_bytes!("../fonts/KaTeX_Main-Regular.woff2");
const MATH_FONT: &[u8] = include_bytes!("../fonts/KaTeX_Math-Italic.woff2");
/// KaTeX first; if the embedded fonts fail to load, other Computer Modern
/// families, then any serif.
const FONT_STACK: &str = "KaTeX_Main, 'Latin Modern Roman', 'CMU Serif', serif";

/// What sits behind the figure.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Background {
    /// A white card with a light border; reads on any page.
    White,
    /// Nothing: the page shows through. Text and lines stay dark, so this
    /// is for light pages. The white rings around dots are left out, since
    /// they would show as white circles on a coloured page.
    Transparent,
}

#[derive(Clone, Copy)]
pub enum Anchor {
    Start,
    Middle,
    End,
}

impl Anchor {
    fn svg(self) -> &'static str {
        match self {
            Anchor::Start => "start",
            Anchor::Middle => "middle",
            Anchor::End => "end",
        }
    }
}

/// The rectangle the data is drawn in, in pixels: left, right, top, bottom.
#[derive(Clone, Copy)]
pub struct Area {
    pub l: f64,
    pub r: f64,
    pub t: f64,
    pub b: f64,
}

/// One figure being drawn. Every method appends an element; `finish` wraps
/// them in the `<svg>` element.
pub struct Canvas {
    width: f64,
    height: f64,
    background: Background,
    body: String,
}

impl Canvas {
    pub fn new(width: f64, height: f64, background: Background) -> Canvas {
        Canvas {
            width,
            height,
            background,
            body: String::new(),
        }
    }

    pub fn text(&mut self, x: f64, y: f64, s: &str, anchor: Anchor, ink: &str, size: f64) {
        self.body.push_str(&format!(
            "<text x=\"{x:.1}\" y=\"{y:.1}\" text-anchor=\"{}\" fill=\"{ink}\" font-size=\"{size}\">{}</text>\n",
            anchor.svg(),
            rich(s)
        ));
    }

    /// Text turned a quarter left, centred on `(x, y)`: the y-axis title.
    pub fn text_up(&mut self, x: f64, y: f64, s: &str, ink: &str, size: f64) {
        self.body.push_str(&format!(
            "<text transform=\"translate({x:.1},{y:.1}) rotate(-90)\" text-anchor=\"middle\" fill=\"{ink}\" font-size=\"{size}\">{}</text>\n",
            rich(s)
        ));
    }

    pub fn line(&mut self, x1: f64, y1: f64, x2: f64, y2: f64, color: &str, dashed: bool) {
        let dash = if dashed {
            " stroke-dasharray=\"4 4\""
        } else {
            ""
        };
        self.body.push_str(&format!(
            "<line x1=\"{x1:.1}\" y1=\"{y1:.1}\" x2=\"{x2:.1}\" y2=\"{y2:.1}\" stroke=\"{color}\"{dash}/>\n"
        ));
    }

    /// A 2 px line through the points. `clip` names a clip path made with
    /// [`Canvas::clip_to`], so a curve that leaves the plot is cut at its edge.
    pub fn polyline(&mut self, points: &[(f64, f64)], color: &str, clip: Option<&str>) {
        let mut pts = String::new();
        for (i, (x, y)) in points.iter().enumerate() {
            if i > 0 {
                pts.push(' ');
            }
            pts.push_str(&format!("{x:.1},{y:.1}"));
        }
        let clip = match clip {
            Some(id) => format!(" clip-path=\"url(#{id})\""),
            None => String::new(),
        };
        self.body.push_str(&format!(
            "<polyline fill=\"none\" stroke=\"{color}\" stroke-width=\"2\" stroke-linejoin=\"round\" stroke-linecap=\"round\"{clip} points=\"{pts}\"/>\n"
        ));
    }

    pub fn clip_to(&mut self, id: &str, area: Area) {
        self.body.push_str(&format!(
            "<clipPath id=\"{id}\"><rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"{:.1}\"/></clipPath>\n",
            area.l,
            area.t,
            area.r - area.l,
            area.b - area.t
        ));
    }

    /// A data point. On white it gets a white ring, which keeps it apart
    /// from a line or a neighbouring dot beneath it.
    pub fn dot(&mut self, x: f64, y: f64, color: &str, r: f64) {
        let ring = match self.background {
            Background::White => format!(" stroke=\"{WHITE}\" stroke-width=\"2\""),
            Background::Transparent => String::new(),
        };
        self.body.push_str(&format!(
            "<circle cx=\"{x:.1}\" cy=\"{y:.1}\" r=\"{r}\" fill=\"{color}\"{ring}/>\n"
        ));
    }

    /// A square, for a legend key.
    pub fn key(&mut self, x: f64, y: f64, color: &str) {
        self.body.push_str(&format!(
            "<rect x=\"{x:.1}\" y=\"{y:.1}\" width=\"10\" height=\"10\" rx=\"2\" fill=\"{color}\"/>\n"
        ));
    }

    /// A vertical bar standing on `base`, `h` tall, with its top corners
    /// rounded by 4 px: the data end is rounded, the baseline end square.
    pub fn bar_up(&mut self, x: f64, base: f64, w: f64, h: f64, color: &str) {
        if h <= 0.0 {
            return;
        }
        let r = 4f64.min(h).min(w / 2.0);
        self.body.push_str(&format!(
            "<path d=\"M{x:.1},{base:.1} v{:.1} a{r},{r} 0 0 1 {r},{} h{:.1} a{r},{r} 0 0 1 {r},{r} v{:.1} z\" fill=\"{color}\"/>\n",
            -(h - r),
            -r,
            w - 2.0 * r,
            h - r
        ));
    }

    /// A horizontal bar growing right from `x`, `w` long and `h` thick,
    /// with its right-hand corners rounded.
    pub fn bar_right(&mut self, x: f64, y: f64, w: f64, h: f64, color: &str) {
        if w <= 0.0 {
            return;
        }
        let r = 4f64.min(w).min(h / 2.0);
        self.body.push_str(&format!(
            "<path d=\"M{x:.1},{y:.1} h{:.1} a{r},{r} 0 0 1 {r},{r} v{:.1} a{r},{r} 0 0 1 {},{r} h{:.1} z\" fill=\"{color}\"/>\n",
            w - r,
            h - 2.0 * r,
            -r,
            -(w - r)
        ));
    }

    /// The finished document. `title` and `desc` are what a screen reader
    /// announces, so `desc` should carry the figure's numbers.
    pub fn finish(self, title: &str, desc: &str) -> String {
        let (w, h) = (self.width, self.height);
        let card = match self.background {
            Background::White => format!(
                "<rect x=\"0.5\" y=\"0.5\" width=\"{}\" height=\"{}\" rx=\"8\" fill=\"{WHITE}\" stroke=\"{GRID}\"/>\n",
                w - 1.0,
                h - 1.0
            ),
            Background::Transparent => String::new(),
        };
        format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {w} {h}\" width=\"{w}\" height=\"{h}\" font-family=\"{FONT_STACK}\" role=\"img\" aria-labelledby=\"t d\">\n\
             <title id=\"t\">{}</title><desc id=\"d\">{}</desc>\n\
             {}\n{card}{}</svg>\n",
            escape(title),
            escape(desc),
            font_faces(),
            self.body
        )
    }
}

/// The two `@font-face` rules, fonts inlined as base64 `data:` URLs.
fn font_faces() -> String {
    format!(
        "<style>\
         @font-face{{font-family:KaTeX_Main;font-style:normal;font-weight:normal;src:url(data:font/woff2;base64,{}) format(\"woff2\")}}\
         @font-face{{font-family:KaTeX_Math;font-style:italic;font-weight:normal;src:url(data:font/woff2;base64,{}) format(\"woff2\")}}\
         </style>",
        base64(MAIN_FONT),
        base64(MATH_FONT)
    )
}

/// Label text with `$…$` set as maths, everything else escaped for XML.
pub fn rich(s: &str) -> String {
    let mut out = String::new();
    // Splitting on `$` alternates: even pieces are prose, odd pieces maths.
    for (i, piece) in s.split('$').enumerate() {
        if i % 2 == 0 {
            out.push_str(&escape(piece));
        } else {
            out.push_str("<tspan font-family=\"KaTeX_Math\" font-style=\"italic\">");
            out.push_str(&escape(piece));
            out.push_str("</tspan>");
        }
    }
    out
}

/// Makes text safe inside an XML element: `&` and `<` would otherwise start
/// markup.
pub fn escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Standard base64 (RFC 4648) with `=` padding.
///
/// Every 3 bytes (24 bits) become 4 characters of 6 bits each. A last group
/// of 1 or 2 bytes is padded with zero bits and marked with `==` or `=`.
pub fn base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for group in bytes.chunks(3) {
        let b0 = group[0] as u32;
        let b1 = if group.len() > 1 { group[1] as u32 } else { 0 };
        let b2 = if group.len() > 2 { group[2] as u32 } else { 0 };
        let bits = (b0 << 16) | (b1 << 8) | b2;
        out.push(ALPHABET[(bits >> 18) as usize & 63] as char);
        out.push(ALPHABET[(bits >> 12) as usize & 63] as char);
        if group.len() > 1 {
            out.push(ALPHABET[(bits >> 6) as usize & 63] as char);
        } else {
            out.push('=');
        }
        if group.len() > 2 {
            out.push(ALPHABET[bits as usize & 63] as char);
        } else {
            out.push('=');
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_matches_the_rfc_examples() {
        // RFC 4648, section 10.
        assert_eq!(base64(b""), "");
        assert_eq!(base64(b"f"), "Zg==");
        assert_eq!(base64(b"fo"), "Zm8=");
        assert_eq!(base64(b"foo"), "Zm9v");
        assert_eq!(base64(b"foob"), "Zm9vYg==");
        assert_eq!(base64(b"fooba"), "Zm9vYmE=");
        assert_eq!(base64(b"foobar"), "Zm9vYmFy");
    }

    #[test]
    fn the_embedded_fonts_are_woff2() {
        assert_eq!(&MAIN_FONT[..4], b"wOF2");
        assert_eq!(&MATH_FONT[..4], b"wOF2");
    }

    #[test]
    fn escape_protects_markup() {
        assert_eq!(escape("a < b & c"), "a &lt; b &amp; c");
    }

    #[test]
    fn dollars_switch_to_math_italic() {
        let s = rich("$τ$ = 1");
        assert!(s.starts_with("<tspan font-family=\"KaTeX_Math\" font-style=\"italic\">τ</tspan>"));
        assert!(s.ends_with(" = 1"));
        assert_eq!(rich("no maths"), "no maths");
    }

    #[test]
    fn transparent_leaves_out_every_white_fill() {
        let mut c = Canvas::new(100.0, 50.0, Background::Transparent);
        c.dot(10.0, 10.0, BLUE, 4.0);
        let s = c.finish("t", "d");
        assert!(!s.contains(WHITE));

        let mut c = Canvas::new(100.0, 50.0, Background::White);
        c.dot(10.0, 10.0, BLUE, 4.0);
        assert!(c.finish("t", "d").contains(WHITE));
    }

    #[test]
    fn a_bar_with_no_height_draws_nothing() {
        let mut c = Canvas::new(100.0, 50.0, Background::White);
        c.bar_up(0.0, 40.0, 10.0, 0.0, BLUE);
        c.bar_right(0.0, 0.0, 0.0, 10.0, BLUE);
        assert!(!c.finish("t", "d").contains("<path"));
    }
}
