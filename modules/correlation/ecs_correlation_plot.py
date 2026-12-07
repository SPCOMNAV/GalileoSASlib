"""
modules/correlation/ecs_correlation_plot.py
-------------------------------------------
Full-window correlation figure of a decrypted ECS (E6-C) against the loaded E6
snapshot: correlation magnitude |caf| (amplitude) at every lag, the detected peak
and the estimated noise level (median outside the peak).

The Doppler is found with the public E6-B code (coarse 100 Hz search over
+-6 kHz, then 5 Hz around the best bin) and the ECS replica is correlated against
the whole snapshot on a 10 Hz grid around it, one bin at a time.

Output, in ``out_dir``:
    ecs_correlation_PRN<n>.pdf   compiled from the .tex with pdflatex when it is
                                 installed (Latin Modern); otherwise written by
                                 matplotlib
    ecs_correlation_PRN<n>.tex   standalone LaTeX source with the figure as PGF code

The full profile has millions of lags, too many for TeX, so the vector curve is a
stride decimation (~9000 points); the marked peak, its sample index and the noise
level are full-resolution values.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Optional

import numpy as np

from .constants import E6_CARRIER_HZ, E6_CHIP_RATE_HZ
from .latex_export import compile_tex_to_pdf, write_standalone_tex
from .loading import load_e6b_chips
from .signal_processing import perform_acquisition

NPTS = 9000            # points of the vector curve
PAPER_RC = {"text.usetex": False, "font.family": "serif", "axes.linewidth": 0.6,
            "pgf.texsystem": "pdflatex"}


def _decimate(y: np.ndarray, npts: int):
    n = y.size
    if n <= npts:
        return np.arange(n), y
    idx = np.arange(0, n, max(1, n // npts))
    return idx, y[idx]


def ecs_full_correlation(iq: np.ndarray, ecs_chips, prn: int, fs_hz: float = 20e6) -> Dict[str, Any]:
    """|caf| of the ECS replica at every lag of ``iq`` (best Doppler bin), with its
    peak, noise level (median outside the peak) and Doppler."""
    def acquire(chips, dop, ns, n_pdi=1):
        return perform_acquisition(
            signal_rx=iq, replica_chips=chips, fs_hz=fs_hz, doppler_bins=dop,
            chip_rate_hz=E6_CHIP_RATE_HZ, carrier_freq_hz=E6_CARRIER_HZ,
            nc_coherent=1, n_pdi=n_pdi, correct_code_doppler=True, use_boc=False,
            cp_est_ini=0, ns_acq=ns)

    def best_fd(acq):
        pdi = np.abs(acq.caf_pdi) if np.iscomplexobj(acq.caf_pdi) else np.asarray(acq.caf_pdi)
        return int(np.argmax(pdi.max(axis=0)))

    e6b = load_e6b_chips(prn)
    ns_e6b = int(round(len(e6b) * fs_hz / E6_CHIP_RATE_HZ))
    ac = acquire(e6b, np.arange(-6000, 6000, 100.0), 2 * ns_e6b, 16)
    fd0 = float(ac.doppler_bins[best_fd(ac)])
    af = acquire(e6b, np.arange(fd0 - 100, fd0 + 100, 5.0), 2 * ns_e6b, 16)
    fd6 = float(af.doppler_bins[best_fd(af)])

    mag, fd_best = None, None
    for fd in np.arange(fd6 - 80, fd6 + 80, 10.0):          # one bin at a time (memory)
        acq = acquire(ecs_chips, np.array([fd]), int(iq.size), n_pdi=1)
        m = np.abs(acq.caf_coh[:, 0]).astype(np.float64)
        if mag is None or m.max() > mag.max():
            mag, fd_best = m, fd
    peak = int(np.argmax(mag))
    guard = max(50, mag.size // 500)
    msk = np.ones(mag.size, bool)
    msk[max(0, peak - guard):peak + guard] = False
    return {"mag": mag, "peak": peak, "peak_value": float(mag[peak]),
            "noise": float(np.median(mag[msk])), "doppler_hz": fd_best, "doppler_e6b_hz": fd6}


def plot_ecs_full_correlation(iq: np.ndarray, ecs_chips, prn: int, out_dir,
                              fs_hz: float = 20e6,
                              logger: Optional[Callable[[str], None]] = None) -> Dict[str, Any]:
    """Compute the full-window ECS correlation and write ecs_correlation_PRN<n>.pdf/.tex."""
    import matplotlib
    import matplotlib.pyplot as plt

    res = ecs_full_correlation(iq, ecs_chips, prn, fs_hz)
    mag, peak, peak_val, noise = res["mag"], res["peak"], res["peak_value"], res["noise"]
    xd, yd = _decimate(mag, NPTS)
    if peak not in xd:                                      # keep the true peak in the curve
        xd = np.append(xd, peak); yd = np.append(yd, peak_val)
        o = np.argsort(xd); xd, yd = xd[o], yd[o]

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f"ecs_correlation_PRN{prn}"
    with matplotlib.rc_context():                           # leave the caller's style untouched
        matplotlib.rcdefaults()
        matplotlib.rcParams.update(PAPER_RC)
        fig, ax = plt.subplots(figsize=(12.0, 4.6))
        ax.plot(xd, yd, color="#1F77B4", lw=0.5, label="Correlation Magnitude")
        ax.plot([peak], [peak_val], "o", color="#D62728", ms=7, label=f"Peak at sample {peak}")
        ax.axhline(noise, color="0.45", ls="--", lw=1.1, label="Estimated Noise Level")
        ax.set_xlim(0, mag.size - 1)
        ax.set_ylim(0, peak_val * 1.08)
        ax.set_xlabel("Lag Index (samples)", fontsize=15)
        ax.set_ylabel("Correlation Magnitude", fontsize=15)
        ax.set_title(f"Galileo E{prn} — E6-C (ECS) full correlation", fontsize=16)
        ax.tick_params(labelsize=12)
        ax.grid(True, which="both", ls=":", color="0.8", alpha=0.7)
        ax.legend(loc="upper right", framealpha=0.95, fontsize=12)
        fig.tight_layout()
        fig.savefig(str(stem.with_suffix(".pdf")), bbox_inches="tight")
        write_standalone_tex(fig, stem.with_suffix(".tex"))
        plt.close(fig)
    compiled = compile_tex_to_pdf(stem.with_suffix(".tex"))
    if logger:
        logger(f"  ECS correlation figure PRN {prn}: peak at sample {peak} "
               f"({peak / fs_hz * 1e3:.3f} ms), peak/noise {peak_val / noise:.1f}, "
               f"Doppler {res['doppler_hz']:+.0f} Hz -> {stem.name}.pdf "
               f"({'pdflatex' if compiled else 'matplotlib'}) and .tex")
    return {"pdf": str(stem.with_suffix(".pdf")), "tex": str(stem.with_suffix(".tex")),
            "peak_sample": peak, "peak_to_noise": peak_val / noise,
            "doppler_hz": res["doppler_hz"], "compiled": compiled}


__all__ = ["ecs_full_correlation", "plot_ecs_full_correlation"]
