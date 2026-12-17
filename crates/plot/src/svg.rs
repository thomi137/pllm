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

/// The colours of one theme. Every value is from the dataviz reference
/// palette, light and dark columns, checked with its validator (design.md
/// D12): text inks, chrome greys, categorical slots 1 and 2, and a blue
/// ramp for an ordered quantity.
#[derive(Debug, PartialEq, Eq)]
pub struct Colors {
    /// The card behind the figure, and the ring around a dot.
    pub surface: &'static str,
    /// Titles, labels, values.
    pub ink: &'static str,
    /// Tick labels, axis titles, reference lines.
    pub ink2: &'static str,
    /// Gridlines and the card's border.
    pub grid: &'static str,
    /// The baseline.
    pub axis: &'static str,
    /// Categorical slot 1.
    pub blue: &'static str,
    /// Categorical slot 2.
    pub orange: &'static str,
    /// One hue for an ordered quantity such as depth: the first step is the
    /// weakest, the last the strongest, which on light is darkest and on
    /// dark is lightest.
    pub ramp: [&'static str; 4],
}

pub const LIGHT: Colors = Colors {
    surface: "#ffffff",
    ink: "#191919",
    ink2: "#666666",
    grid: "#e7e7e7",
    axis: "#c2c2c2",
    blue: "#257de0",
    orange: "#f47230",
    ramp: ["#84b9f3", "#519ced", "#2370cd", "#0e3d7e"],
};

/// The same hues stepped for the dark surface: a dark theme is chosen, not
/// a light one inverted. The ramp runs dark to light, so "more" stays "more
/// contrast"; its darkest step clears 3:1 on the surface.
pub const DARK: Colors = Colors {
    surface: "#191919",
    ink: "#efefef",
    ink2: "#9c9c9c",
    grid: "#303030",
    axis: "#474747",
    blue: "#338ced",
    orange: "#e76624",
    ramp: ["#1b64be", "#338ced", "#6aabf1", "#b6d5f8"],
};

/// Which page the figure is for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Theme {
    Light,
    Dark,
}

impl Theme {
    pub fn colors(self) -> &'static Colors {
        match self {
            Theme::Light => &LIGHT,
            Theme::Dark => &DARK,
        }
    }
}

const MAIN_FONT: &[u8] = include_bytes!("../fonts/KaTeX_Main-Regular.woff2");
const MATH_FONT: &[u8] = include_bytes!("../fonts/KaTeX_Math-Italic.woff2");
/// KaTeX first; if the embedded fonts fail to load, other Computer Modern
/// families, then any serif.
const FONT_STACK: &str = "KaTeX_Main, 'Latin Modern Roman', 'CMU Serif', serif";

/// What sits behind the figure.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Background {
    /// A card in the theme's surface colour, with a hairline border.
    Card,
    /// Nothing: the page shows through. The surface-coloured rings around
    /// dots are left out too, since on another ground they would show as
    /// circles of the wrong colour.
    Transparent,
}

/// How a figure is drawn: for which theme, on what.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Style {
    pub theme: Theme,
    pub background: Background,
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
    colors: &'static Colors,
    body: String,
}

impl Canvas {
    pub fn new(width: f64, height: f64, style: Style) -> Canvas {
        Canvas {
            width,
            height,
            background: style.background,
            colors: style.theme.colors(),
            body: String::new(),
        }
    }

    /// The theme's colours, for the figure to draw with.
    pub fn colors(&self) -> &'static Colors {
        self.colors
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

    /// A hairline, or with `dashed` a reference line: 1.5 px, 6 on 4 off,
    /// the dataviz spec for a limit, target or baseline to read against.
    pub fn line(&mut self, x1: f64, y1: f64, x2: f64, y2: f64, color: &str, dashed: bool) {
        let dash = if dashed {
            " stroke-width=\"1.5\" stroke-dasharray=\"6 4\""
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
            Background::Card => format!(" stroke=\"{}\" stroke-width=\"2\"", self.colors.surface),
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
            Background::Card => format!(
                "<rect x=\"0.5\" y=\"0.5\" width=\"{}\" height=\"{}\" rx=\"8\" fill=\"{}\" stroke=\"{}\"/>\n",
                w - 1.0,
                h - 1.0,
                self.colors.surface,
                self.colors.grid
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

    const CARD_LIGHT: Style = Style {
        theme: Theme::Light,
        background: Background::Card,
    };

    #[test]
    fn transparent_leaves_out_every_surface_fill() {
        for theme in [Theme::Light, Theme::Dark] {
            let surface = theme.colors().surface;
            let mut c = Canvas::new(
                100.0,
                50.0,
                Style {
                    theme,
                    background: Background::Transparent,
                },
            );
            c.dot(10.0, 10.0, theme.colors().blue, 4.0);
            assert!(!c.finish("t", "d").contains(surface), "{theme:?}");

            let mut c = Canvas::new(
                100.0,
                50.0,
                Style {
                    theme,
                    background: Background::Card,
                },
            );
            c.dot(10.0, 10.0, theme.colors().blue, 4.0);
            assert!(c.finish("t", "d").contains(surface), "{theme:?}");
        }
    }

    #[test]
    fn the_dark_theme_is_its_own_palette_not_an_inversion() {
        // Same roles, different steps: nothing is shared between the two
        // except by deliberate choice (the dark ramp reuses light slot 1's
        // neighbour #338ced as a ramp step, which is the dark slot 1).
        assert_ne!(LIGHT.surface, DARK.surface);
        assert_ne!(LIGHT.ink, DARK.ink);
        assert_ne!(LIGHT.blue, DARK.blue);
        assert_eq!(DARK.ramp[1], DARK.blue);
        // Each theme's text ink is the other's surface, near enough to
        // read: the card and the type swap, they are not tinted.
        assert_eq!(LIGHT.ink, DARK.surface);
    }

    #[test]
    fn a_bar_with_no_height_draws_nothing() {
        let mut c = Canvas::new(100.0, 50.0, CARD_LIGHT);
        c.bar_up(0.0, 40.0, 10.0, 0.0, LIGHT.blue);
        c.bar_right(0.0, 0.0, 0.0, 10.0, LIGHT.blue);
        assert!(!c.finish("t", "d").contains("<path"));
    }
}
