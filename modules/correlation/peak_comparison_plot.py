"""
Publication-style figure of the E1-B vs E6-C code-delay comparison.

This is the single source of the style of the SatelliteAuthenticator peak-comparison
figures: both the pipeline (Module_SatelliteAuthenticator) and external scripts call
`plot_code_delay_comparison`.

Style: SciencePlots IEEE, x axis in samples, two panels (zoom +-5 / wide +-40),
smooth curves with markers, dashed black vertical lines at the peaks, Delta arrows
pointing to the centre, a box with Delta and the verdict, and the +-gamma band.
"""
from pathlib import Path
from typing import Optional, Sequence, List
import numpy as np

SPEED_OF_LIGHT = 299_792_458.0

# Palette
_E1C = "#1F6FC0"   # E1-B (blue)
_E6C = "#C0392B"   # E6-C (red)
_GZ = "#1E8449"    # authentication band (green)


def plot_code_delay_comparison(
    prn: int,
    x6: Sequence[float], y6: Sequence[float],
    x1: Sequence[float], y1: Sequence[float],
    delta_samples: float,
    gamma_m: float,
    sample_rate_hz: float,
    output_path,
    time_label: Optional[str] = None,
    ref_label: str = "E6-C (decrypted ECS) — ref.",
    test_label: str = "E1-B (public, BOC)",
) -> List[str]:
    """
    Draw the E1-B vs E6-C comparison for one PRN and save it as PDF + PNG.

    Args:
        prn: PRN/SVID number.
        x6, y6: E6-C correlation profile (x in samples from its peak, y normalised to 1).
        x1, y1: E1-B correlation profile (x in samples from its peak, y normalised to 1).
        delta_samples: offset of the E1-B peak from the E6-C peak [samples]; E1-B is drawn at x1 + delta.
        gamma_m: authentication threshold gamma_auth [m].
        sample_rate_hz: sampling rate [Hz] (to convert samples <-> metres).
        output_path: output path without extension; .pdf and .png are written.
        time_label: optional time label for the title.
        ref_label / test_label: legend labels.

    Returns:
        list of the saved file paths.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator, AutoMinorLocator
    try:
        import scienceplots  # noqa: F401
        plt.style.use(["science", "ieee"])
    except Exception:
        try:
            plt.style.use("seaborn-v0_8-paper")
        except Exception:
            pass
    plt.rcParams.update({"figure.dpi": 300})

    x6 = np.asarray(x6, float); y6 = np.asarray(y6, float)
    x1 = np.asarray(x1, float); y1 = np.asarray(y1, float)
    m_per_smp = SPEED_OF_LIGHT / sample_rate_hz
    delta_m = float(delta_samples) * m_per_smp
    gamma_s = gamma_m / m_per_smp
    auth = abs(delta_m) <= gamma_m
    vcol = _GZ if auth else _E6C
    vword = "Authenticated" if auth else "Not authenticated"

    LBL = 14; TIT = 14; TICK = 9; LEG = 10

    def _peak_parabola(x, y):
        """Parabola (a,b,c) through the 3 samples nearest the max + vertex (xv,yv).
        Returns (None, x[max], y[max]) if the top is not concave."""
        x = np.asarray(x, float); y = np.asarray(y, float)
        k = int(np.argmax(y)); lo = max(0, k - 1); hi = min(len(x), k + 2)
        if hi - lo < 3:
            return None, float(x[k]), float(y[k])
        A = np.polyfit(x[lo:hi], y[lo:hi], 2)
        if A[0] >= 0:
            return None, float(x[k]), float(y[k])
        xv = -A[1] / (2 * A[0])
        return A, float(xv), float(np.polyval(A, xv))

    def _smooth(x, y, xq):
        # Pchip through the samples, but reconstruct the apex from the 3-point
        # parabola so the DRAWN peak sits exactly at the interpolated peak (the
        # marker), instead of at whichever discrete sample happens to be highest.
        x = np.asarray(x, float); y = np.asarray(y, float)
        idx = np.argsort(x); xs, ys = x[idx], y[idx]
        try:
            from scipy.interpolate import PchipInterpolator
            base = PchipInterpolator(xs, ys)(xq)
        except Exception:
            base = np.interp(xq, xs, ys)
        A, xv, yv = _peak_parabola(xs, ys)
        if A is not None:
            k = int(np.argmax(ys)); lo = max(0, k - 1); hi = min(len(xs), k + 2)
            # Use the parabola ONLY between the two side samples it was fit through
            # (interpolation, never extrapolation). Outside that interval we keep
            # the Pchip; both pass through xs[lo] and xs[hi-1], so the curve stays
            # continuous (no line jump where they meet).
            m = (xq >= xs[lo]) & (xq <= xs[hi - 1])
            base = np.where(m, np.polyval(A, xq), base)
        return base

    def _style(a):
        a.grid(which="major", ls="-", lw=0.4, alpha=0.45)
        a.grid(which="minor", ls=":", lw=0.3, alpha=0.28)
        a.yaxis.set_major_locator(MultipleLocator(0.2))
        a.yaxis.set_minor_locator(AutoMinorLocator(2))
        a.xaxis.set_minor_locator(AutoMinorLocator(2))
        a.tick_params(labelsize=TICK)

    # Short tag for the test signal (e.g. "E6-B" / "E1-B") derived from its label,
    # so the title and the wide-panel legend match whichever reference is used.
    test_short = test_label.split(" (")[0].strip() or "E1-B"
    x6p = x6; x1p = x1 + float(delta_samples)

    # Renormalize each curve to its interpolated-peak (parabola vertex) value, so
    # the apex shown is exactly 1.0 at the marked peak and the two samples around
    # the peak sit symmetrically just below it (coherent single peak, no "flat top
    # with the centre lower than a sample" artefact from picking a discrete argmax).
    _a6, _xv6, _yv6 = _peak_parabola(x6p, y6)
    if _yv6 > 0:
        y6 = y6 / _yv6
    _a1, _xv1, _yv1 = _peak_parabola(x1p, y1)
    if _yv1 > 0:
        y1 = y1 / _yv1
    fig, (ax, axw) = plt.subplots(2, 1, figsize=(7.4, 5.9),
                                  gridspec_kw={"height_ratios": [2.3, 1.0]})

    # --- zoom panel (+-5 samples) ---
    xq = np.linspace(-5, 5, 1200)
    ax.axvspan(-gamma_s, gamma_s, color=_GZ, alpha=0.16, lw=0,
               label=rf"$\pm\gamma_{{\rm auth}}={gamma_m:.1f}$ m")
    ax.plot(xq, _smooth(x6p, y6, xq), "--", color=_E6C, lw=1.6, label=ref_label)
    ax.plot(xq, _smooth(x1p, y1, xq), "-", color=_E1C, lw=1.6, label=test_label)
    m6 = (x6p >= -5) & (x6p <= 5); ax.plot(x6p[m6], y6[m6], "s", mfc="white", mec=_E6C, mew=1.0, ms=4.5, zorder=4)
    m1 = (x1p >= -5) & (x1p <= 5); ax.plot(x1p[m1], y1[m1], "o", mfc="white", mec=_E1C, mew=1.0, ms=4.5, zorder=4)
    yA = 1.05
    ax.vlines([0, float(delta_samples)], 0, yA, color="k", lw=0.8, ls=(0, (4, 2)), zorder=5)
    L = 0.7  # short arrows pointing to the centre (heads at each peak)
    ax.annotate("", xy=(0, yA), xytext=(0 - L, yA), arrowprops=dict(arrowstyle="->", color="k", lw=1.3))
    ax.annotate("", xy=(float(delta_samples), yA), xytext=(float(delta_samples) + L, yA),
                arrowprops=dict(arrowstyle="->", color="k", lw=1.3))
    ax.text(float(delta_samples) / 2, yA + 0.02, r"$\Delta$", ha="center", va="bottom", fontsize=14)
    ax.text(0.02, 0.955,
            rf"$\Delta={delta_m:+.2f}$ m  ({float(delta_samples):+.3f} samples)" + "\n" + vword,
            transform=ax.transAxes, ha="left", va="top", fontsize=11, linespacing=1.7,
            bbox=dict(boxstyle="round,pad=0.5", fc="white", ec=vcol, lw=1.6))
    ax.set_xlim(-5, 5); ax.set_ylim(0, 1.15); ax.set_xticks(range(-5, 6))
    ax.set_xlabel("Samples from E6-C — zoom", fontsize=LBL)
    title = f"Code delay comparison ({test_short} vs E6-C) – Galileo E{prn}"
    if time_label:
        title += f"  ({time_label})"
    ax.set_title(title, fontsize=TIT)
    ax.legend(loc="upper right", fontsize=LEG, framealpha=0.92)
    _style(ax)

    # --- wide panel (+-40 samples) ---
    xqw = np.linspace(-40, 40, 2400)
    axw.axvspan(-gamma_s, gamma_s, color=_GZ, alpha=0.16, lw=0)
    axw.plot(xqw, _smooth(x6p, y6, xqw), "--", color=_E6C, lw=1.1, label="E6-C (ref.)")
    axw.plot(xqw, _smooth(x1p, y1, xqw), "-", color=_E1C, lw=1.1, label=test_short)
    axw.set_xlim(-40, 40); axw.set_ylim(0, 1.08); axw.set_xticks(range(-40, 41, 10))
    axw.set_xlabel("Samples (E6-C)", fontsize=LBL)
    axw.legend(loc="upper right", fontsize=LEG)
    _style(axw)

    fig.tight_layout(rect=[0.06, 0, 1, 1], pad=0.5, h_pad=1.2)
    # shared y label, vertically centred between the two panels
    yc = (ax.get_position().y1 + axw.get_position().y0) / 2
    fig.text(0.022, yc, "Normalized correlation", rotation=90, va="center", ha="center", fontsize=LBL + 2)

    out = Path(output_path)
    saved: List[str] = []
    for ext in ("pdf", "png"):
        p = out.with_suffix("." + ext)
        fig.savefig(p, bbox_inches="tight")
        saved.append(str(p))

    # LaTeX export: native PGF vector if a TeX engine is available
    # (matches document fonts, fully editable), else a standalone .tex wrapper
    # that \includegraphics the PDF. Either way the user gets a compilable .tex.
    tex_path = out.with_suffix(".tex")
    pgf_ok = False
    try:
        fig.savefig(out.with_suffix(".pgf"), bbox_inches="tight")
        saved.append(str(out.with_suffix(".pgf")))
        pgf_ok = True
    except Exception:
        pgf_ok = False
    try:
        if pgf_ok:
            tex_path.write_text(
                "\\documentclass[border=2pt]{standalone}\n"
                "\\usepackage{pgf}\n\\begin{document}\n"
                f"  \\input{{{out.with_suffix('.pgf').name}}}\n"
                "\\end{document}\n", encoding="utf-8")
        else:
            tex_path.write_text(
                "\\documentclass[border=2pt]{standalone}\n"
                "\\usepackage{graphicx}\n\\begin{document}\n"
                f"  \\includegraphics[width=\\linewidth]{{{out.with_suffix('.pdf').name}}}\n"
                "\\end{document}\n", encoding="utf-8")
        saved.append(str(tex_path))
    except Exception:
        pass

    # Self-contained HTML that DISPLAYS the PDF (identical to the publication
    # figure) and offers PDF / PNG / TeX downloads — so opening it in a browser
    # shows the real sciplot, not a re-drawn approximation.
    try:
        html_path = out.with_suffix(".html")
        pdf_n = out.with_suffix(".pdf").name
        png_n = out.with_suffix(".png").name
        tex_n = tex_path.name
        links = (f'<a href="{pdf_n}" download>PDF</a> &middot; '
                 f'<a href="{png_n}" download>PNG</a> &middot; '
                 f'<a href="{tex_n}" download>TeX</a>')
        html_path.write_text(
            "<!doctype html><html><head><meta charset='utf-8'>"
            f"<title>Code delay comparison — Galileo E{prn}</title></head>"
            "<body style='margin:0;font-family:sans-serif'>"
            f"<div style='padding:8px 12px'><b>Code delay comparison — Galileo E{prn}</b>"
            f" &nbsp; ({vword}, &Delta;={delta_m:+.2f} m) &nbsp;|&nbsp; download: {links}</div>"
            f"<embed src='{pdf_n}' type='application/pdf' "
            "style='width:100%;height:92vh;border:0'>"
            f"<p style='padding:8px 12px'>If the PDF does not display, open "
            f"<a href='{png_n}'>the PNG</a>.</p>"
            "</body></html>", encoding="utf-8")
        saved.append(str(html_path))
    except Exception:
        pass

    plt.close(fig)
    return saved


def profile_around_peak(power, center, interp_peak, half=60):
    """Extract the normalised profile +-`half` samples around `center` (integer peak).

    Return (x, y) with x in samples from the interpolated peak (`interp_peak`)
    and y normalised to the interpolated peak value (~1 at the maximum)."""
    power = np.asarray(power, float)
    n = power.size
    lo = max(0, int(center) - half); hi = min(n, int(center) + half + 1)
    seg = power[lo:hi]
    norm = float(power[int(np.clip(center, 0, n - 1))])
    if seg.size and seg.max() > norm:
        norm = float(seg.max())
    if norm <= 0:
        norm = 1.0
    x = np.arange(lo, hi) - float(interp_peak)
    return x, seg / norm
