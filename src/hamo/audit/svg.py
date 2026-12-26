"""표준 라이브러리만 쓰는 간단한 SVG 그래프 (matplotlib 없이 집계 결과만 그린다)."""

from __future__ import annotations

from html import escape

PALETTE = ("#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2", "#4b5563", "#ca8a04")
W, H, ML, MR, MT, MB = 760, 420, 70, 200, 40, 60


def _ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    if hi == lo:
        return [lo]
    step = (hi - lo) / n
    return [lo + i * step for i in range(n + 1)]


def _frame(title: str, xlabel: str, ylabel: str, xt: list[tuple[float, str]], yt: list[float], sx, sy) -> list[str]:
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
           f'font-family="sans-serif" font-size="12">', f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
           f'<text x="{W / 2 - MR / 2}" y="22" text-anchor="middle" font-size="15" font-weight="bold">{escape(title)}</text>']
    x0, x1, y0, y1 = ML, W - MR, H - MB, MT
    out.append(f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y0}" stroke="#111"/>')
    out.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}" stroke="#111"/>')
    for v in yt:
        y = sy(v)
        out.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" stroke="#e5e7eb"/>')
        out.append(f'<text x="{x0 - 6}" y="{y + 4:.1f}" text-anchor="end">{v:.4f}</text>')
    for v, lab in xt:
        x = sx(v)
        out.append(f'<text x="{x:.1f}" y="{y0 + 18}" text-anchor="middle">{escape(lab)}</text>')
    out.append(f'<text x="{(x0 + x1) / 2}" y="{H - 15}" text-anchor="middle">{escape(xlabel)}</text>')
    out.append(f'<text x="18" y="{(y0 + y1) / 2}" text-anchor="middle" transform="rotate(-90 18 {(y0 + y1) / 2})">'
               f'{escape(ylabel)}</text>')
    return out


def _legend(out: list[str], names: list[str], dashed: set[str] = frozenset()) -> None:
    for i, n in enumerate(names):
        y = MT + 10 + i * 18
        c = PALETTE[i % len(PALETTE)]
        dash = ' stroke-dasharray="5,4"' if n in dashed else ""
        out.append(f'<line x1="{W - MR + 15}" y1="{y}" x2="{W - MR + 40}" y2="{y}" stroke="{c}" stroke-width="2"{dash}/>')
        out.append(f'<text x="{W - MR + 46}" y="{y + 4}">{escape(n)}</text>')


def line_chart(series: dict[str, list[tuple[float, float]]], title: str, xlabel: str, ylabel: str,
               hlines: dict[str, float] | None = None, xlabels: dict[float, str] | None = None, logx: bool = False) -> str:
    """series: 이름 → [(x, y)]. hlines: 이름 → y (점선 기준선)."""
    import math
    hlines = hlines or {}
    fx = (lambda v: math.log10(v)) if logx else (lambda v: v)
    xs = [fx(x) for s in series.values() for x, _ in s]
    ys = [y for s in series.values() for _, y in s if y is not None] + list(hlines.values())
    xlo, xhi = min(xs), max(xs)
    ylo, yhi = min(ys), max(ys)
    pad = (yhi - ylo) * 0.08 or 0.001
    ylo, yhi = ylo - pad, yhi + pad
    sx = lambda v: ML + (fx(v) - xlo) / ((xhi - xlo) or 1) * (W - ML - MR)  # noqa: E731
    sy = lambda v: H - MB - (v - ylo) / ((yhi - ylo) or 1) * (H - MT - MB)  # noqa: E731
    xvals = sorted({x for s in series.values() for x, _ in s})
    xt = [(x, (xlabels or {}).get(x, f"{x:g}")) for x in xvals]
    out = _frame(title, xlabel, ylabel, xt, _ticks(ylo, yhi), sx, sy)
    names = list(series) + list(hlines)
    for i, (n, pts) in enumerate(series.items()):
        c = PALETTE[i % len(PALETTE)]
        pts = [(x, y) for x, y in pts if y is not None]
        out.append(f'<polyline fill="none" stroke="{c}" stroke-width="2" points="'
                   + " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in pts) + '"/>')
        for x, y in pts:
            out.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="3" fill="{c}"><title>{escape(n)} x={x:g} '
                       f'y={y:.5f}</title></circle>')
    for j, (n, y) in enumerate(hlines.items()):
        c = PALETTE[(len(series) + j) % len(PALETTE)]
        out.append(f'<line x1="{ML}" y1="{sy(y):.1f}" x2="{W - MR}" y2="{sy(y):.1f}" stroke="{c}" stroke-width="2" '
                   f'stroke-dasharray="5,4"/>')
    _legend(out, names, set(hlines))
    out.append("</svg>")
    return "\n".join(out)


def bar_chart(groups: list[str], series: dict[str, list[float | None]], title: str, ylabel: str,
              errors: dict[str, list[tuple[float, float] | None]] | None = None, zero_line: bool = False) -> str:
    """묶음 막대. errors: 이름 → [(low, high)] 신뢰구간(선택)."""
    vals = [v for s in series.values() for v in s if v is not None]
    if errors:
        vals += [e for s in errors.values() for p in s if p for e in p]
    ylo, yhi = min(vals + [0.0]), max(vals + [0.0])
    pad = (yhi - ylo) * 0.08 or 0.001
    ylo, yhi = (ylo - pad if ylo < 0 else 0.0), yhi + pad
    n_g, n_s = len(groups), len(series)
    gw = (W - ML - MR) / max(n_g, 1)
    bw = gw * 0.8 / max(n_s, 1)
    sy = lambda v: H - MB - (v - ylo) / ((yhi - ylo) or 1) * (H - MT - MB)  # noqa: E731
    sx = lambda gi: ML + gw * gi + gw / 2  # noqa: E731
    out = _frame(title, "", ylabel, [(i, g) for i, g in enumerate(groups)], _ticks(ylo, yhi), sx, sy)
    for si, (n, vs) in enumerate(series.items()):
        c = PALETTE[si % len(PALETTE)]
        for gi, v in enumerate(vs):
            if v is None:
                continue
            x = ML + gw * gi + gw * 0.1 + bw * si
            y0, y1 = sy(max(v, 0) if ylo < 0 else v), sy(min(v, 0) if ylo < 0 else 0)
            out.append(f'<rect x="{x:.1f}" y="{min(y0, y1):.1f}" width="{bw * 0.9:.1f}" height="{abs(y1 - y0):.1f}" '
                       f'fill="{c}"><title>{escape(n)} / {escape(groups[gi])}: {v:.5f}</title></rect>')
            e = (errors or {}).get(n, [None] * n_g)[gi]
            if e:
                cx = x + bw * 0.45
                out.append(f'<line x1="{cx:.1f}" y1="{sy(e[0]):.1f}" x2="{cx:.1f}" y2="{sy(e[1]):.1f}" stroke="#111"/>')
                for ev in e:
                    out.append(f'<line x1="{cx - 4:.1f}" y1="{sy(ev):.1f}" x2="{cx + 4:.1f}" y2="{sy(ev):.1f}" stroke="#111"/>')
    if zero_line or ylo < 0:
        out.append(f'<line x1="{ML}" y1="{sy(0):.1f}" x2="{W - MR}" y2="{sy(0):.1f}" stroke="#111" stroke-width="1.5"/>')
    _legend(out, list(series))
    out.append("</svg>")
    return "\n".join(out)
