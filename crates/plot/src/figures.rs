//! The figures of the experiments page, E1 to E6. Each function takes the numbers it draws, already
//! read and averaged, and returns one SVG document.
//!
//! Layout is in pixels of a 640-wide figure. Each function reads top to
//! bottom in drawing order: what is drawn later sits on top.

use crate::scale::{Linear, ceil_to, floor_to, max, min, ticks};
use crate::svg::{Anchor, Area, Canvas, Style};

/// The M3 bigram's val loss: the line every transformer is read against.
pub const BIGRAM: f64 = 4.58;

/// Font sizes. Computer Modern runs smaller than a sans serif at the same
/// size, so these are one step up from the usual 13/12/11.
const TITLE: f64 = 14.0;
const LABEL: f64 = 13.0;
const TICK: f64 = 12.0;

/// Widest bar a figure draws (dataviz: never fill the slot). The histogram
/// is the exception: its bins touch, as a histogram's must.
const BAR_MAX: f64 = 24.0;
/// Space between the two bars of a German/English pair.
const PAIR_GAP: f64 = 8.0;
/// Radius of a data dot: 8 px across, the dataviz minimum.
const DOT_R: f64 = 4.0;
/// Radius of a highlighted dot (τ = 1, the minimum).
const MARK_R: f64 = 4.5;

/// Whether two highlighted dots `dx` px apart would merge into one blob:
/// closer than two marks with their 2 px rings, plus a 4 px gap. Then only
/// one is drawn, and the other's label gets a leader line instead.
fn marks_collide(dx: f64) -> bool {
    dx.abs() < 2.0 * (MARK_R + 2.0) + 4.0
}

/// What a chart's frame shows: both scales, the tick values with their
/// labels, and the two axis titles.
struct Axes<'a> {
    x: &'a Linear,
    y: &'a Linear,
    xticks: Vec<(f64, String)>,
    yticks: Vec<(f64, String)>,
    xtitle: &'a str,
    ytitle: &'a str,
}

/// Gridlines, tick labels, the x axis line and both axis titles.
fn frame(c: &mut Canvas, a: Area, axes: &Axes) {
    let k = c.colors();
    let (x, y) = (axes.x, axes.y);
    for (v, label) in &axes.yticks {
        let py = y.at(*v);
        c.line(a.l, py, a.r, py, k.grid, false);
        c.text(a.l - 8.0, py + 4.0, label, Anchor::End, k.ink2, TICK);
    }
    c.line(a.l, a.b, a.r, a.b, k.axis, false);
    for (v, label) in &axes.xticks {
        c.text(x.at(*v), a.b + 18.0, label, Anchor::Middle, k.ink2, TICK);
    }
    c.text(
        (a.l + a.r) / 2.0,
        a.b + 38.0,
        axes.xtitle,
        Anchor::Middle,
        k.ink2,
        LABEL,
    );
    c.text_up(a.l - 48.0, (a.t + a.b) / 2.0, axes.ytitle, k.ink2, LABEL);
}

/// A dashed horizontal reference line with its label above it, at the left
/// or right end.
fn reference(c: &mut Canvas, a: Area, py: f64, label: &str, left: bool) {
    let k = c.colors();
    c.line(a.l, py, a.r, py, k.ink2, true);
    if left {
        c.text(a.l + 4.0, py - 6.0, label, Anchor::Start, k.ink2, TICK);
    } else {
        c.text(a.r - 4.0, py - 6.0, label, Anchor::End, k.ink2, TICK);
    }
}

fn labelled(values: &[f64], decimals: usize) -> Vec<(f64, String)> {
    let mut out = Vec::new();
    for &v in values {
        out.push((v, format!("{v:.decimals$}")));
    }
    out
}

/// E1a: val loss of softmax(logits / τ) against τ. `points` are
/// `(τ, loss)`, ascending in τ, and include τ = 1.
pub fn temperature(points: &[(f64, f64)], bg: Style) -> String {
    let a = Area {
        l: 72.0,
        r: 610.0,
        t: 40.0,
        b: 300.0,
    };
    let mut c = Canvas::new(640.0, 360.0, bg);
    let k = c.colors();
    let losses: Vec<f64> = points.iter().map(|p| p.1).collect();
    let (lo, hi) = (floor_to(min(&losses), 0.5), ceil_to(max(&losses), 0.5));
    let x = Linear::new((0.3, 2.0), (a.l, a.r));
    let y = Linear::new((lo, hi), (a.b, a.t));

    let mut xticks = Vec::new();
    for (v, s) in [
        (0.3, "0.3"),
        (0.5, "0.5"),
        (0.75, "0.75"),
        (1.0, "1.0"),
        (1.25, "1.25"),
        (1.5, "1.5"),
        (1.75, "1.75"),
        (2.0, "2.0"),
    ] {
        xticks.push((v, s.to_string()));
    }
    let yticks = labelled(&ticks(lo, hi, 0.5), 1);
    let axes = Axes {
        x: &x,
        y: &y,
        xticks,
        yticks,
        xtitle: "temperature $τ$",
        ytitle: "val loss (nats/token)",
    };
    frame(&mut c, a, &axes);

    let curve: Vec<(f64, f64)> = points.iter().map(|&(t, l)| (x.at(t), y.at(l))).collect();
    c.polyline(&curve, k.blue, None);

    let mut best = points[0];
    for &p in points {
        if p.1 < best.1 {
            best = p;
        }
    }
    let one = points
        .iter()
        .copied()
        .find(|p| (p.0 - 1.0).abs() < 1e-9)
        .expect("temperature.csv has a row for τ = 1");
    c.dot(x.at(one.0), y.at(one.1), k.blue, MARK_R);
    c.text(
        x.at(one.0),
        y.at(one.1) + 22.0,
        &format!("$τ$ = 1: {:.3}", one.1),
        Anchor::Middle,
        k.ink,
        LABEL,
    );
    if (best.0 - 1.0).abs() > 1e-9 {
        let (bx, by) = (x.at(best.0), y.at(best.1));
        if marks_collide(bx - x.at(one.0)) {
            // A leader from the label down to the curve, instead of a
            // second dot that would fuse with the first.
            c.line(bx, by - 26.0, bx, by - 3.0, k.ink2, false);
        } else {
            c.dot(bx, by, k.blue, MARK_R);
        }
        c.text(
            bx,
            by - 30.0,
            &format!("minimum {:.3} at $τ$ = {:.2}", best.1, best.0),
            Anchor::Middle,
            k.ink,
            LABEL,
        );
    }
    c.text(
        a.l,
        24.0,
        "Val loss of softmax(logits / $τ$), same 102,400 predictions at every $τ$",
        Anchor::Start,
        k.ink,
        TITLE,
    );
    c.finish(
        "Val loss against sampling temperature",
        &format!(
            "Loss is {:.3} at temperature 1 and lowest, {:.3}, at {:.2}.",
            one.1, best.1, best.0
        ),
    )
}

/// How a sampler name from `repetition.csv` is shown: τ, k and p set as
/// maths. Names it does not know are shown as written.
pub fn sampler_label(name: &str) -> String {
    if let Some(t) = name.strip_prefix("tau ") {
        format!("$τ$ = {t}")
    } else if let Some(k) = name.strip_prefix("top-k ") {
        format!("top-$k$ {k}")
    } else if let Some(p) = name.strip_prefix("top-p ") {
        format!("top-$p$ {p}")
    } else {
        name.to_string()
    }
}

/// E1b: share of repeated 4-grams per sampler, with real text as a dashed
/// line. `rows` are `(sampler, share)` in drawing order, top first.
pub fn repetition(real: f64, rows: &[(String, f64)], bg: Style) -> String {
    let (bar, gap) = (22.0, 8.0);
    let a = Area {
        l: 110.0,
        r: 590.0,
        t: 64.0,
        b: 64.0 + rows.len() as f64 * (bar + gap),
    };
    let mut c = Canvas::new(640.0, a.b + 50.0, bg);
    let k = c.colors();
    let mut shares: Vec<f64> = rows.iter().map(|r| r.1).collect();
    shares.push(real);
    let top = ceil_to(max(&shares), 0.1);
    let x = Linear::new((0.0, top), (a.l, a.r));

    c.text(
        20.0,
        24.0,
        "Share of 4-grams that already occurred earlier in the same 200-token sample",
        Anchor::Start,
        k.ink,
        TITLE,
    );
    for t in ticks(0.0, top, 0.1) {
        c.line(x.at(t), a.t - 6.0, x.at(t), a.b, k.grid, false);
        let pct = format!("{}%", (t * 100.0).round());
        c.text(x.at(t), a.b + 18.0, &pct, Anchor::Middle, k.ink2, TICK);
    }
    // The reference line goes first, so the bars are drawn over it.
    c.line(x.at(real), a.t - 10.0, x.at(real), a.b, k.ink2, true);
    let real_label = format!("real text {:.1}%", real * 100.0);
    c.text(
        x.at(real) + 4.0,
        a.t - 12.0,
        &real_label,
        Anchor::Start,
        k.ink,
        TICK,
    );

    for (i, (name, share)) in rows.iter().enumerate() {
        let top_y = a.t + i as f64 * (bar + gap);
        // At least 1 px, so a share of 0 still shows where its bar would be.
        let w = (x.at(*share) - a.l).max(1.0);
        c.bar_right(a.l, top_y, w, bar, k.blue);
        let mid = top_y + bar / 2.0 + 4.0;
        c.text(
            a.l - 10.0,
            mid,
            &sampler_label(name),
            Anchor::End,
            k.ink,
            LABEL,
        );
        let value = format!("{:.1}%", share * 100.0);
        let label_x = value_label_x(a.l + w + 6.0, value_width(&value), x.at(real));
        c.text(label_x, mid, &value, Anchor::Start, k.ink, TICK);
    }
    let greedy = rows.first().map_or(0.0, |r| r.1);
    c.finish(
        "Repetition by sampler",
        &format!(
            "Greedy repeats {:.0}% of its 4-grams; real text {:.1}%.",
            greedy * 100.0,
            real * 100.0
        ),
    )
}

/// Rough width of a short label at the tick size: Computer Modern digits and
/// "%" are about 0.55 em wide.
fn value_width(s: &str) -> f64 {
    s.chars().count() as f64 * 0.55 * TICK
}

/// Where a value label starts, so that it never sits across the dashed
/// line at `line_x`: if it would, it moves to just right of the line.
fn value_label_x(x: f64, width: f64, line_x: f64) -> f64 {
    let clearance = 4.0;
    let crosses = x < line_x + clearance && x + width > line_x - clearance;
    if crosses { line_x + clearance + 2.0 } else { x }
}

/// One bar of the nucleus histogram: positions whose nucleus held `from`
/// to `to` tokens. `to = None` is the open last bin.
pub struct Bin {
    pub from: u32,
    pub to: Option<u32>,
    pub positions: u32,
}

impl Bin {
    pub fn label(&self) -> String {
        match self.to {
            None => format!("{}+", self.from),
            Some(to) if to == self.from => format!("{to}"),
            Some(to) => format!("{}–{to}", self.from),
        }
    }
}

/// Bins to draw: empty bins at the top end are dropped, so the axis ends
/// at the largest nucleus that occurred.
pub fn trim_empty_tail(bins: &[Bin]) -> &[Bin] {
    let mut last = bins.len();
    while last > 1 && bins[last - 1].positions == 0 {
        last -= 1;
    }
    &bins[..last]
}

/// E2: histogram of nucleus sizes at p = 0.9.
pub fn nucleus(bins: &[Bin], bg: Style) -> String {
    let bins = trim_empty_tail(bins);
    let a = Area {
        l: 72.0,
        r: 610.0,
        t: 48.0,
        b: 280.0,
    };
    let mut c = Canvas::new(640.0, 340.0, bg);
    let k = c.colors();
    let mut total = 0.0;
    for b in bins {
        total += b.positions as f64;
    }
    let shares: Vec<f64> = bins.iter().map(|b| b.positions as f64 / total).collect();
    let top = ceil_to(max(&shares), 0.05);
    let y = Linear::new((0.0, top), (a.b, a.t));
    let slot = (a.r - a.l) / bins.len() as f64;
    let width = slot - 2.0;

    c.text(
        a.l,
        24.0,
        "Tokens in the top-$p$ = 0.9 nucleus, over 102,400 val positions ($τ$ = 1)",
        Anchor::Start,
        k.ink,
        TITLE,
    );
    for t in ticks(0.0, top, 0.05) {
        c.line(a.l, y.at(t), a.r, y.at(t), k.grid, false);
        let pct = format!("{}%", (t * 100.0).round());
        c.text(a.l - 8.0, y.at(t) + 4.0, &pct, Anchor::End, k.ink2, TICK);
    }
    for (i, b) in bins.iter().enumerate() {
        let x0 = a.l + i as f64 * slot + 1.0;
        c.bar_up(x0, a.b, width, a.b - y.at(shares[i]), k.blue);
        c.text(
            x0 + width / 2.0,
            a.b + 18.0,
            &b.label(),
            Anchor::Middle,
            k.ink2,
            TICK,
        );
    }
    c.line(a.l, a.b, a.r, a.b, k.axis, false);
    c.text(
        (a.l + a.r) / 2.0,
        a.b + 40.0,
        "tokens needed to cover 90% of the probability",
        Anchor::Middle,
        k.ink2,
        LABEL,
    );
    c.finish(
        "Nucleus sizes at p = 0.9",
        "Histogram of how many tokens the top-p nucleus holds per position.",
    )
}

/// E3: final val loss against width at zero blocks. `runs` holds one
/// `(C, loss)` per run; `means` one `(C, mean loss)` per width, ascending.
pub fn width(runs: &[(f64, f64)], means: &[(f64, f64)], bg: Style) -> String {
    let a = Area {
        l: 72.0,
        r: 560.0,
        t: 40.0,
        b: 300.0,
    };
    let mut c = Canvas::new(640.0, 360.0, bg);
    let k = c.colors();
    let widths: [f64; 5] = [32.0, 64.0, 128.0, 256.0, 512.0];
    // Log scale: each doubling of C is the same distance along the axis.
    let lx = Linear::new((32f64.log2(), 512f64.log2()), (a.l + 20.0, a.r - 20.0));
    let x = |cw: f64| lx.at(cw.log2());
    let mut values: Vec<f64> = runs.iter().map(|r| r.1).collect();
    values.push(BIGRAM);
    let lo = floor_to(min(&values), 0.2) - 0.1;
    let hi = ceil_to(max(&values), 0.2);
    let y = Linear::new((lo, hi), (a.b, a.t));

    // The frame takes a data-space x scale; for a log axis, hand it the
    // log2 values and place the tick labels at log2(C).
    let mut xticks = Vec::new();
    for w in widths {
        xticks.push((w.log2(), format!("{w}")));
    }
    let yticks = labelled(&ticks(ceil_to(lo, 0.2), hi, 0.2), 1);
    let axes = Axes {
        x: &lx,
        y: &y,
        xticks,
        yticks,
        xtitle: "width $C$ (log scale)",
        ytitle: "val loss after 1500 steps",
    };
    frame(&mut c, a, &axes);
    reference(
        &mut c,
        a,
        y.at(BIGRAM),
        &format!("bigram (M3, rank $V$) {BIGRAM}"),
        true,
    );

    let line: Vec<(f64, f64)> = means.iter().map(|&(cw, v)| (x(cw), y.at(v))).collect();
    // One series: the first categorical slot, as every single-series
    // figure here.
    c.polyline(&line, k.blue, None);
    for &(cw, v) in runs {
        c.dot(x(cw), y.at(v), k.blue, 4.0);
    }
    if let Some(&(cw, v)) = means.last() {
        c.text(
            x(cw) + 10.0,
            y.at(v) + 4.0,
            "0 blocks",
            Anchor::Start,
            k.ink,
            LABEL,
        );
    }
    c.text(
        a.l,
        24.0,
        "Bigram through a rank-$C$ bottleneck: val loss against width, two runs per $C$",
        Anchor::Start,
        k.ink,
        TITLE,
    );
    let mut desc = Vec::new();
    for (cw, v) in means {
        desc.push(format!("C {cw}: {v:.3}"));
    }
    c.finish("Width sweep at zero layers", &desc.join("; "))
}

/// One depth's val curve, averaged over its runs.
pub struct DepthCurve {
    pub layers: usize,
    /// `(step, mean val loss)`.
    pub points: Vec<(f64, f64)>,
}

/// E5: mean val loss against step, one line per depth.
pub fn depth(curves: &[DepthCurve], bg: Style) -> String {
    let a = Area {
        l: 72.0,
        r: 540.0,
        t: 40.0,
        b: 320.0,
    };
    let mut c = Canvas::new(640.0, 380.0, bg);
    let k = c.colors();
    let x = Linear::new((0.0, 1500.0), (a.l, a.r));
    let y = Linear::new((3.8, 5.4), (a.b, a.t));
    let axes = Axes {
        x: &x,
        y: &y,
        xticks: labelled(&ticks(0.0, 1500.0, 250.0), 0),
        yticks: labelled(&ticks(3.8, 5.2, 0.2), 1),
        xtitle: "step",
        ytitle: "val loss (mean of two runs)",
    };
    frame(&mut c, a, &axes);
    reference(
        &mut c,
        a,
        y.at(BIGRAM),
        &format!("bigram (M3) {BIGRAM}"),
        true,
    );
    // Step 0 (about 7) lies far above the axis; the curves are cut at the
    // top edge instead of stretching the axis for one point.
    c.clip_to("plot", a);

    let depths = [0, 1, 2, 4];
    for curve in curves {
        let shade = depths.iter().position(|&d| d == curve.layers).unwrap_or(3);
        let color = k.ramp[shade];
        let line: Vec<(f64, f64)> = curve
            .points
            .iter()
            .map(|&(s, v)| (x.at(s), y.at(v)))
            .collect();
        c.polyline(&line, color, Some("plot"));
        if let Some(&(s, v)) = curve.points.last() {
            c.dot(x.at(s), y.at(v), color, DOT_R);
            let blocks = if curve.layers == 1 { "block" } else { "blocks" };
            let label = format!("{} {blocks}  {v:.3}", curve.layers);
            c.text(
                x.at(s) + 10.0,
                y.at(v) + 4.0,
                &label,
                Anchor::Start,
                k.ink,
                LABEL,
            );
        }
    }
    c.text(
        a.l,
        24.0,
        "Val loss by depth, $C$ = 256, $T$ = 64; step 0 (ln $V$ ≈ 7.05) is off the top",
        Anchor::Start,
        k.ink,
        TITLE,
    );
    let mut desc = Vec::new();
    for curve in curves {
        if let Some(&(_, v)) = curve.points.last() {
            desc.push(format!("{} blocks: {v:.3}", curve.layers));
        }
    }
    c.finish("Depth sweep", &desc.join("; "))
}

/// One group of the language comparison: bits per byte in German and
/// English for one model.
pub struct LanguagePair {
    pub name: String,
    pub de: f64,
    pub en: f64,
}

/// E4: bits per byte, German against English, grouped by model.
pub fn corpus(groups: &[LanguagePair], bg: Style) -> String {
    let a = Area {
        l: 72.0,
        r: 610.0,
        t: 56.0,
        b: 280.0,
    };
    let mut c = Canvas::new(640.0, 340.0, bg);
    let k = c.colors();
    let mut all = Vec::new();
    for g in groups {
        all.push(g.de);
        all.push(g.en);
    }
    let top = ceil_to(max(&all), 0.5);
    let y = Linear::new((0.0, top), (a.b, a.t));

    c.text(
        a.l,
        24.0,
        "Bits per byte of val text (lower is better), mean of two runs",
        Anchor::Start,
        k.ink,
        TITLE,
    );
    for t in ticks(0.0, top, 0.5) {
        c.line(a.l, y.at(t), a.r, y.at(t), k.grid, false);
        c.text(
            a.l - 8.0,
            y.at(t) + 4.0,
            &format!("{t:.1}"),
            Anchor::End,
            k.ink2,
            TICK,
        );
    }
    let slot = (a.r - a.l) / groups.len() as f64;
    // Bars at the dataviz cap of 24 px. The pair stands PAIR_GAP apart
    // rather than 2 px, so the two value labels above it do not touch.
    let bar = BAR_MAX;
    for (i, g) in groups.iter().enumerate() {
        let centre = a.l + slot * (i as f64 + 0.5);
        // German left of the centre, English right.
        for (value, color, x0) in [
            (g.de, k.blue, centre - bar - PAIR_GAP / 2.0),
            (g.en, k.orange, centre + PAIR_GAP / 2.0),
        ] {
            c.bar_up(x0, a.b, bar, a.b - y.at(value), color);
            c.text(
                x0 + bar / 2.0,
                y.at(value) - 6.0,
                &format!("{value:.2}"),
                Anchor::Middle,
                k.ink,
                TICK,
            );
        }
        c.text(centre, a.b + 20.0, &g.name, Anchor::Middle, k.ink, LABEL);
    }
    c.line(a.l, a.b, a.r, a.b, k.axis, false);
    c.key(a.r - 150.0, 36.0, k.blue);
    c.text(a.r - 134.0, 45.0, "German", Anchor::Start, k.ink, TICK);
    c.key(a.r - 76.0, 36.0, k.orange);
    c.text(a.r - 60.0, 45.0, "English", Anchor::Start, k.ink, TICK);
    let mut desc = Vec::new();
    for g in groups {
        desc.push(format!("{}: de {:.2}, en {:.2}", g.name, g.de, g.en));
    }
    c.finish("German against English in bits per byte", &desc.join("; "))
}

/// One corpus's val curve, in bits per byte.
pub struct CorpusCurve {
    pub name: String,
    /// `(step, bits per byte)`.
    pub points: Vec<(f64, f64)>,
}

/// E6: bits per byte against step, one long run per corpus.
pub fn news_novels(news: &CorpusCurve, novels: &CorpusCurve, bg: Style) -> String {
    let a = Area {
        l: 72.0,
        r: 530.0,
        t: 40.0,
        b: 320.0,
    };
    let mut c = Canvas::new(640.0, 380.0, bg);
    let k = c.colors();
    let x = Linear::new((0.0, 10000.0), (a.l, a.r));
    let y = Linear::new((1.7, 2.6), (a.b, a.t));
    let axes = Axes {
        x: &x,
        y: &y,
        xticks: labelled(&ticks(0.0, 10000.0, 2000.0), 0),
        yticks: labelled(&ticks(1.7, 2.6, 0.1), 1),
        xtitle: "step",
        ytitle: "val loss (bits per byte)",
    };
    frame(&mut c, a, &axes);
    // Step 0 (about 3.6) is off the top, as in the depth figure.
    c.clip_to("plot", a);

    let mut desc = Vec::new();
    // German news keeps the blue it has in E4.
    for (curve, color) in [(news, k.blue), (novels, k.orange)] {
        let line: Vec<(f64, f64)> = curve
            .points
            .iter()
            .map(|&(s, v)| (x.at(s), y.at(v)))
            .collect();
        c.polyline(&line, color, Some("plot"));
        if let Some(&(s, v)) = curve.points.last() {
            c.dot(x.at(s), y.at(v), color, DOT_R);
            c.text(
                x.at(s) + 10.0,
                y.at(v) + 4.0,
                &format!("{}  {v:.3}", curve.name),
                Anchor::Start,
                k.ink,
                LABEL,
            );
            desc.push(format!("{}: {v:.3} at step {s}", curve.name));
        }
    }
    c.text(
        a.l,
        24.0,
        "Bits per byte of val text, one run per corpus; step 0 is off the top",
        Anchor::Start,
        k.ink,
        TITLE,
    );
    c.finish("News against novels in bits per byte", &desc.join("; "))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampler_names_set_their_variable_as_maths() {
        assert_eq!(sampler_label("tau 0.25"), "$τ$ = 0.25");
        assert_eq!(sampler_label("top-k 40"), "top-$k$ 40");
        assert_eq!(sampler_label("top-p 0.9"), "top-$p$ 0.9");
        assert_eq!(sampler_label("greedy"), "greedy");
    }

    #[test]
    fn a_value_label_steps_over_the_reference_line() {
        // Clear of the line on either side: stays where it is.
        assert_eq!(value_label_x(10.0, 20.0, 100.0), 10.0);
        assert_eq!(value_label_x(120.0, 20.0, 100.0), 120.0);
        // Would cross the line: moves to its right.
        assert_eq!(value_label_x(90.0, 20.0, 100.0), 106.0);
    }

    #[test]
    fn marks_collide_only_when_their_rings_would_touch() {
        assert!(marks_collide(6.0)); // τ = 1 and 1.05 on the temperature axis
        assert!(marks_collide(-6.0));
        assert!(!marks_collide(20.0));
    }

    #[test]
    fn a_pair_of_value_labels_fits_side_by_side() {
        // The widest label the corpus figure prints ("3.39") must fit in
        // the distance between the two bar centres, with room to spare.
        let centres = BAR_MAX + PAIR_GAP;
        assert!(value_width("3.39") + 4.0 <= centres, "{centres}");
    }

    #[test]
    fn bin_labels() {
        let bin = |from, to| Bin {
            from,
            to,
            positions: 1,
        };
        assert_eq!(bin(1, Some(1)).label(), "1");
        assert_eq!(bin(3, Some(4)).label(), "3–4");
        assert_eq!(bin(1025, None).label(), "1025+");
    }

    #[test]
    fn empty_bins_at_the_end_are_dropped_but_not_in_the_middle() {
        let bins = vec![
            Bin {
                from: 1,
                to: Some(1),
                positions: 5,
            },
            Bin {
                from: 2,
                to: Some(2),
                positions: 0,
            },
            Bin {
                from: 3,
                to: Some(4),
                positions: 2,
            },
            Bin {
                from: 5,
                to: Some(8),
                positions: 0,
            },
            Bin {
                from: 9,
                to: None,
                positions: 0,
            },
        ];
        assert_eq!(trim_empty_tail(&bins).len(), 3);
    }

    #[test]
    fn every_figure_is_one_complete_svg_in_its_own_theme() {
        use crate::svg::{Background, DARK, LIGHT, Theme};
        for theme in [Theme::Light, Theme::Dark] {
            let bg = Style {
                theme,
                background: Background::Card,
            };
            let other = match theme {
                Theme::Light => &DARK,
                Theme::Dark => &LIGHT,
            };
            for svg in all_figures(bg) {
                assert!(svg.starts_with("<svg "));
                assert!(svg.ends_with("</svg>\n"));
                assert_eq!(svg.matches("<svg").count(), 1);
                // Look past the embedded fonts: their base64 may spell "NaN".
                let drawing = &svg[svg.find("</style>").unwrap()..];
                assert!(!drawing.contains("NaN"), "a value did not compute");
                // No colour of the other theme leaks in. (The two share
                // one value on purpose, light ink = dark surface, so the
                // check is over the roles that differ.)
                for leaked in [other.ink2, other.grid, other.axis, other.orange] {
                    assert!(!drawing.contains(leaked), "{theme:?} figure uses {leaked}");
                }
            }
        }
    }

    /// One of every figure, on small inputs.
    fn all_figures(bg: Style) -> Vec<String> {
        vec![
            temperature(&[(0.5, 5.0), (1.0, 4.0), (1.5, 4.2)], bg),
            repetition(
                0.05,
                &[("greedy".to_string(), 0.7), ("tau 1.0".to_string(), 0.0)],
                bg,
            ),
            nucleus(
                &[
                    Bin {
                        from: 1,
                        to: Some(1),
                        positions: 3,
                    },
                    Bin {
                        from: 2,
                        to: None,
                        positions: 1,
                    },
                ],
                bg,
            ),
            width(&[(32.0, 4.9), (64.0, 4.7)], &[(32.0, 4.9), (64.0, 4.7)], bg),
            depth(
                &[DepthCurve {
                    layers: 0,
                    points: vec![(0.0, 7.0), (1500.0, 4.5)],
                }],
                bg,
            ),
            corpus(
                &[LanguagePair {
                    name: "unigram".to_string(),
                    de: 3.4,
                    en: 3.4,
                }],
                bg,
            ),
            news_novels(
                &CorpusCurve {
                    name: "news".to_string(),
                    points: vec![(0.0, 3.6), (10000.0, 1.9)],
                },
                &CorpusCurve {
                    name: "novels".to_string(),
                    points: vec![(0.0, 3.7), (10000.0, 1.8)],
                },
                bg,
            ),
        ]
    }
}
