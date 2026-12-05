import matplotlib.pyplot as plt
import numpy as np


def visualize_sample(
    sample,
    n_points_segment: int,
    title: str = "Graphene Sample",
    bands_reference=None,
    k_path_pristine=None,
    reference_label: str = "Pristine",
    sample_label: str = "Strained",
    save_path: str | None = None,
):
    """Visualizes the crystal structure and band structure of a single graphene sample."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(title, fontsize=16)

    # 1. Crystal structure
    ax1.set_title("Strained Crystal Structure")
    ax1.set_xlabel("x (Å)")
    ax1.set_ylabel("y (Å)")
    ax1.set_aspect("equal")

    pos = sample.pos.numpy()
    a1, a2 = sample.u.numpy().reshape(2, 2)
    edge_index = sample.edge_index.numpy()
    edge_attr = sample.edge_attr.numpy()

    for i in range(-1, 2):
        for j in range(-1, 2):
            shift = i * a1 + j * a2
            cell_corners = np.array([shift, shift + a1, shift + a1 + a2, shift + a2, shift])
            ax1.plot(cell_corners[:, 0], cell_corners[:, 1], "k--", alpha=0.3, lw=1)

    for i in range(sample.num_edges):
        start_node, end_node = edge_index[:, i]
        _, sx, sy = edge_attr[i]
        pos_start = pos[start_node]
        pos_end_actual = pos[end_node] + sx * a1 + sy * a2
        bond_line = np.array([pos_start, pos_end_actual])
        ax1.plot(bond_line[:, 0], bond_line[:, 1], "b-", lw=2.5, zorder=5, alpha=0.7)

    ax1.scatter(
        pos[:, 0],
        pos[:, 1],
        c=["red", "cyan"],
        s=150,
        zorder=10,
        edgecolors="black",
        label="Atoms A & B",
    )
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend()

    # 2. Band structure
    ax2.set_title("Band Structure")
    ax2.set_ylabel("Energy (eV)")
    ax2.axhline(0, color="grey", linestyle="--", lw=1.5)

    if bands_reference is not None:
        k_axis_ref = np.arange(bands_reference.shape[1])
        ax2.plot(k_axis_ref, bands_reference[0, :], "k:", lw=2, label=reference_label)
        ax2.plot(k_axis_ref, bands_reference[1, :], "k:", lw=2)

    bands_sample = sample.y.numpy().reshape(2, -1)
    num_k_points = bands_sample.shape[1]
    k_axis = np.arange(num_k_points)
    ax2.plot(k_axis, bands_sample[0, :], "r-", lw=2, label=sample_label)
    ax2.plot(k_axis, bands_sample[1, :], "r-", lw=2)

    tick_pos = [0, n_points_segment, 2 * n_points_segment, 3 * n_points_segment]
    tick_labels = ["Γ", "K", "M", "Γ"]
    ax2.set_xticks(tick_pos)
    ax2.set_xticklabels(tick_labels, fontsize=14)
    for x_pos in tick_pos:
        ax2.axvline(x=x_pos, color="black", linestyle="--", alpha=0.5)

    ax2.set_xlim(0, num_k_points - 1)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend()

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    if save_path:
        plt.savefig(save_path, dpi=150)
    return fig
