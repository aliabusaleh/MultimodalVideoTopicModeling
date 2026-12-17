#!/usr/bin/env python3
"""Generate TikZ visualizations of collapsed topic timelines.

Outputs: data/output/collapsed_timeline_viz.tex
"""

import json
from pathlib import Path

ROOT = Path(__file__).parent.parent / "data" / "output"
COLLAPSED_PATH = ROOT / "collapsed_timeline.json"
OUT_PATH = ROOT / "collapsed_timeline_viz.tex"


def load_collapsed_timeline():
    if not COLLAPSED_PATH.exists():
        raise FileNotFoundError(f"Missing {COLLAPSED_PATH}")
    with COLLAPSED_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def color_by_count(count: int, max_count: int) -> str:
    """Return TikZ color from count (grayscale or palette)."""
    ratio = min(count / max_count, 1.0)
    # Use a gradient from light to dark blue
    if ratio < 0.25:
        return "cyan!20"
    elif ratio < 0.5:
        return "cyan!50"
    elif ratio < 0.75:
        return "cyan!70"
    else:
        return "cyan!90"


def sanitize_text(text: str) -> str:
    """Escape special LaTeX characters."""
    if not text:
        return ""
    replacements = {
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\^{}",
        "\\": r"\textbackslash{}",
    }
    result = str(text)
    for old, new in replacements.items():
        result = result.replace(old, new)
    return result


def generate_tikz_bars(clusters, top_n=20):
    """Generate TikZ code for horizontal bar chart."""
    if not clusters:
        return ""

    # Sort by total_count descending and take top_n
    top_clusters = sorted(clusters, key=lambda x: x.get("total_count", 0), reverse=True)[:top_n]
    max_count = max(c.get("total_count", 1) for c in top_clusters)

    tikz_lines = [
        r"\begin{tikzpicture}[scale=1.0]",
        r"\tikzset{every node/.append style={font=\small}}",
        "",
    ]

    # Title
    tikz_lines.append(r"\node at (0, " + str(top_n + 1.5) + r") [anchor=west, font=\large\bfseries] {Top Topics Across Videos};")
    tikz_lines.append("")

    y_pos = top_n
    for i, cluster in enumerate(top_clusters):
        cluster_id = cluster.get("cluster_id", i + 1)
        name = sanitize_text(cluster.get("cluster_name", f"Topic {cluster_id}"))
        count = cluster.get("total_count", 0)
        num_occ = cluster.get("num_occurrences", 0)
        words = cluster.get("rep_words", [])[:5]
        words_str = sanitize_text(", ".join(words)) if words else "(no keywords)"

        # Normalized bar width (0 to 10 cm)
        bar_width = max(0.5, (count / max_count) * 10.0)
        color = color_by_count(count, max_count)

        # Bar rectangle
        tikz_lines.append(
            f"  \\draw[fill={color}, draw=black!30] (0, {y_pos - 0.4}) rectangle ({bar_width}, {y_pos + 0.4});"
        )

        # Cluster label and count
        label_text = f"\\textbf{{C{cluster_id}: {name[:30]}}}"
        tikz_lines.append(
            f"  \\node at (0.1, {y_pos}) [anchor=west] {{{label_text}}};"
        )
        tikz_lines.append(
            f"  \\node at ({bar_width + 0.2}, {y_pos}) [anchor=west, font=\\small\\color{{gray}}] {{n={count} ({num_occ} videos)}};"
        )

        # Keywords below
        tikz_lines.append(
            f"  \\node at (0.1, {y_pos - 0.65}) [anchor=west, font=\\tiny\\color{{gray}}] {{{words_str}}};"
        )

        y_pos -= 1.2

    # X-axis
    tikz_lines.append(f"  \\draw[-] (0, {y_pos}) -- (11, {y_pos});")
    tikz_lines.append(f"  \\node at (-0.3, {y_pos}) [anchor=east, font=\\small] {{0}};")
    tikz_lines.append(f"  \\node at (5, {y_pos - 0.5}) [anchor=north, font=\\small] {{Total topic occurrences}};")

    tikz_lines.append(r"\end{tikzpicture}")
    return "\n".join(tikz_lines)


def generate_occurrence_network(clusters, top_n=10):
    """Generate TikZ code for a simple video co-occurrence network."""
    top_clusters = sorted(clusters, key=lambda x: x.get("total_count", 0), reverse=True)[:top_n]

    tikz_lines = [
        r"\begin{tikzpicture}[scale=0.8, node distance=2cm, every node/.style={circle, draw, minimum size=0.6cm, font=\tiny}]",
        "",
    ]

    tikz_lines.append(r"\node[fill=red!20] (c0) {Main};")

    # Arrange clusters in a circle
    import math
    angle_step = 360.0 / len(top_clusters) if top_clusters else 1
    for i, cluster in enumerate(top_clusters):
        cluster_id = cluster.get("cluster_id", i)
        angle = i * angle_step
        x = 3 * math.cos(math.radians(angle))
        y = 3 * math.sin(math.radians(angle))
        count = cluster.get("total_count", 0)
        color_intensity = min(100, int((count / max([c.get("total_count", 1) for c in top_clusters])) * 100))
        color_val = max(20, min(90, color_intensity))

        tikz_lines.append(
            f'  \\node[fill=blue!{color_val}] (c{cluster_id}) at ({x:.2f}, {y:.2f}) {{T{cluster_id}\\n({count})}};'
        )
        tikz_lines.append(f"  \\draw (c0) -- (c{cluster_id});")

    tikz_lines.append(r"\end{tikzpicture}")
    return "\n".join(tikz_lines)


def main():
    clusters = load_collapsed_timeline()
    print(f"Loaded {len(clusters)} clusters from {COLLAPSED_PATH}")

    # Generate bar chart
    bars_tikz = generate_tikz_bars(clusters, top_n=25)
    network_tikz = generate_occurrence_network(clusters, top_n=12)

    # Wrap in LaTeX document
    doc = r"""\documentclass[12pt]{article}
\usepackage[margin=1in]{geometry}
\usepackage{tikz}
\usetikzlibrary{shapes,arrows,positioning}

\title{Collapsed Topic Timeline Visualization}
\author{Video Topic Modeling Pipeline}
\date{}

\begin{document}
\maketitle

\section*{Top Topics by Occurrence Count}
\vspace{0.5cm}

""" + bars_tikz + r"""

\clearpage

\section*{Topic Co-occurrence Network}
\vspace{0.5cm}

""" + network_tikz + r"""

\end{document}
"""

    OUT_PATH.write_text(doc, encoding="utf-8")
    print(f"Wrote TikZ visualization to {OUT_PATH}")
    print(f"\nTo compile to PDF:")
    print(f"  cd {ROOT}")
    print(f"  pdflatex collapsed_timeline_viz.tex")


if __name__ == "__main__":
    main()
