"""Schematic of how MACE surface energies are evaluated: panel (b) of the step-09 surface-residual figures.

Imported by 09-plot-mace-omat-surface-residuals.py; not a pipeline step of its own.
"""

from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

COLORS = {
    "ink": "#263238",
    "muted": "#607078",
    "dft": "#497C9B",
    "dft_light": "#E6F0F5",
    "mace": "#39816F",
    "mace_light": "#E7F2EE",
    "energy": "#D7824A",
    "energy_light": "#FBF0E6",
    "result": "#B98B32",
    "result_light": "#F8F1DD",
    "oxygen": "#D96B55",
    "metal": "#385F70",
    "white": "#FFFFFF",
}
EQUATION_Y = 1.35


def add_card(
    ax,
    x,
    y,
    width,
    height,
    title,
    subtitle,
    color,
    fill,
    title_size=22,
    title_y=None,
    subtitle_y=None,
    subtitle_size=22,
):
    card = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.04,rounding_size=0.12",
        facecolor=fill,
        edgecolor=color,
        linewidth=1.8,
        zorder=2,
    )
    ax.add_patch(card)
    ax.text(
        x + width / 2,
        y + height - 0.28 if title_y is None else title_y,
        title,
        ha="center",
        va="top" if title_y is None else "center",
        color=COLORS["ink"],
        fontsize=title_size,
        fontweight="bold",
        zorder=3,
    )
    if subtitle:
        ax.text(
            x + width / 2,
            y + 0.18 if subtitle_y is None else subtitle_y,
            subtitle,
            ha="center",
            va="bottom" if subtitle_y is None else "center",
            color=COLORS["muted"],
            fontsize=subtitle_size,
            zorder=3,
        )


def add_arrow(ax, start, end, color):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=15,
            linewidth=1.8,
            color=color,
            connectionstyle="arc3,rad=0",
            zorder=1,
        )
    )


def draw_slab(ax, center_x, center_y, scale=1.0, step=0):
    """Draw a small representative slab; the row positions vary with step."""
    row_offsets = [0.0, 0.015 * step, -0.015 * step]
    x_offsets = [-0.27, -0.09, 0.09, 0.27]
    for row, y_offset in enumerate(row_offsets):
        for column, x_offset in enumerate(x_offsets):
            is_oxygen = (row + column) % 2 == 0
            radius = (0.045 if is_oxygen else 0.065) * scale
            atom = Circle(
                (center_x + x_offset * scale, center_y + row * 0.13 * scale + y_offset),
                radius,
                facecolor=COLORS["oxygen"] if is_oxygen else COLORS["metal"],
                edgecolor=COLORS["white"],
                linewidth=0.7,
                zorder=4,
            )
            ax.add_patch(atom)
    ax.plot(
        [center_x - 0.36 * scale, center_x + 0.36 * scale],
        [center_y - 0.07 * scale, center_y - 0.07 * scale],
        color=COLORS["metal"],
        linewidth=1.2,
        zorder=3,
    )


def draw_bulk(ax, center_x, center_y, scale=1.0):
    for row in range(3):
        for column in range(1, 4):
            is_oxygen = (row + column) % 2 == 0
            atom = Circle(
                (
                    center_x + (column - 2) * 0.15 * scale,
                    center_y + (row - 1) * 0.15 * scale,
                ),
                (0.04 if is_oxygen else 0.055) * scale,
                facecolor=COLORS["oxygen"] if is_oxygen else COLORS["metal"],
                edgecolor=COLORS["white"],
                linewidth=0.7,
                zorder=4,
            )
            ax.add_patch(atom)


def draw_pipeline_schematic(ax, panel_label, from_initial=False):
    """Draw the workflow on ax: static predictions on DFT trajectory frames, or (from_initial) relaxations
    started from the unrelaxed slab."""
    ax.set_xlim(0, 8.8)
    ax.set_ylim(0, 11.5)
    ax.axis("off")
    ax.text(
        -0.02,
        0.99,
        panel_label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=28,
        fontweight="bold",
        color=COLORS["ink"],
        clip_on=False,
    )

    # Two independent structural inputs at the top of the workflow.
    add_card(
        ax,
        0.25,
        8.2,
        4.1,
        2.6,
        "Unrelaxed slab" if from_initial else "DFT slab trajectory",
        "",
        COLORS["dft"],
        COLORS["dft_light"],
    )
    snapshots = [(2.3, "Step 0", 0)] if from_initial else [(1.2, "Step 0", 0), (3.4, "Step N", 1)]
    for x, label, structure_step in snapshots:
        draw_slab(ax, x, 9.2, scale=1.8, step=structure_step)
        ax.text(x, 8.7, label, ha="center", va="top", fontsize=20, color=COLORS["ink"])
    if not from_initial:
        ax.text(2.3, 9.434, "...", ha="center", va="center", fontsize=20, color=COLORS["muted"])
        ax.text(2.3, 8.7, "...", ha="center", va="top", fontsize=20, color=COLORS["muted"])
    add_card(ax, 4.5, 8.2, 4.05, 2.6, "DFT-relaxed bulk", "", COLORS["dft"], COLORS["dft_light"])
    draw_bulk(ax, 6.525, 9.25, scale=2.933)

    # Both structural inputs converge on one MACE prediction stage.
    add_card(
        ax,
        0.8,
        6.4,
        7.2,
        1.3,
        "MACE relaxations" if from_initial else "MACE static predictions",
        "" if from_initial else "(fixed geometry)",
        COLORS["mace"],
        COLORS["mace_light"],
        title_y=7.05 if from_initial else None,
    )
    add_arrow(ax, (2.3, 8.18), (2.3, 7.73), COLORS["dft"])
    add_arrow(ax, (6.525, 8.18), (6.525, 7.73), COLORS["dft"])

    # The common prediction stage yields separate slab and bulk total energies.
    add_card(
        ax,
        0.25,
        3.65,
        4.1,
        1.8,
        "Total slab energy",
        r"$E_{\mathrm{slab}}$" if from_initial else r"$E_{\mathrm{slab},i}$",
        COLORS["energy"],
        COLORS["energy_light"],
        title_size=22,
        subtitle_y=4.25,
        subtitle_size=24,
    )
    add_card(
        ax,
        4.5,
        3.65,
        4.05,
        1.8,
        "Total bulk energy",
        r"$E_{\mathrm{bulk}}$",
        COLORS["energy"],
        COLORS["energy_light"],
        title_size=22,
        subtitle_y=4.25,
        subtitle_size=24,
    )
    ax.plot([4.4, 4.4], [6.4, 6.05], color=COLORS["mace"], linewidth=1.8, zorder=1)
    ax.plot([2.3, 6.525], [6.05, 6.05], color=COLORS["mace"], linewidth=1.8, zorder=1)
    add_arrow(ax, (2.3, 6.05), (2.3, 5.48), COLORS["mace"])
    add_arrow(ax, (6.525, 6.05), (6.525, 5.48), COLORS["mace"])

    # Both energy outputs enter one shared surface-energy calculation/output.
    add_card(ax, 0.25, 0.25, 8.3, 2.5, "Surface energy", "", COLORS["result"], COLORS["result_light"])
    ax.text(
        4.4,
        EQUATION_Y,
        r"$\gamma(T,p_{\mathrm{O}_2}) = "
        r"\frac{"
        + (r"E_{\mathrm{slab}}" if from_initial else r"E_{\mathrm{slab},i}")
        + r" - N E_{\mathrm{bulk}} "
        r"- \Delta N_{\mathrm{O}}\mu_{\mathrm{O}}(T,p_{\mathrm{O}_2})}{2A}$",
        ha="center",
        va="center",
        fontsize=26,
        color=COLORS["ink"],
    )
    add_arrow(ax, (2.3, 3.62), (2.3, 2.73), COLORS["energy"])
    add_arrow(ax, (6.525, 3.62), (6.525, 2.73), COLORS["energy"])
