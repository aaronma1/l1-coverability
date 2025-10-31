import numpy as np
import matplotlib.pyplot as plt

def plot_heatmap(mat, xlabel="x coordinate", ylabel="Velocity [-0.7, 0.7]", title=None, show_ticks=True, save_path=None, cmap="turbo"):
    """
    Plot a 2D numpy array `mat` as a heatmap using matplotlib.

    Parameters:
        mat : 2D numpy array
        xlabel, ylabel, title : optional strings for axis labels and title
        show_ticks : whether to show numeric tick labels
        save_path : if provided, saves the figure to this filepath
    """
    if not isinstance(mat, np.ndarray):
        mat = np.array(mat)
    if mat.ndim != 2:
        raise ValueError(f"Input must be a 2D array/matrix. Got ndim={mat.ndim}")

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(mat, aspect='auto', interpolation='nearest', cmap=cmap)
    cbar = fig.colorbar(im, ax=ax)

    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)

    if not show_ticks:
        ax.set_xticks([])
        ax.set_yticks([])
    else:
        rows, cols = mat.shape
        if cols <= 20:
            ax.set_xticks(np.arange(cols))
            ax.set_xticklabels(np.arange(cols))
        else:
            ax.set_xticks([0, cols - 1])
            ax.set_xticklabels([0, cols - 1])
        if rows <= 20:
            ax.set_yticks(np.arange(rows))
            ax.set_yticklabels(np.arange(rows))
        else:
            ax.set_yticks([0, rows - 1])
            ax.set_yticklabels([0, rows - 1])

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        return save_path
    else:
        plt.show()
        return None

# Plot values against their index
def plot_l1(values, save_path=None):
    plt.plot(values, marker='o')  # automatically uses index [0, 1, 2, ...]
    plt.xlabel("Index")
    plt.ylabel("Value")
    plt.title("l1 coverage")
    plt.grid(True)

    if save_path != None:
        plt.savefig(save_path)