from __future__ import annotations
import matplotlib.pyplot as plt
import numpy as np


def plot_pre_post_species_scatter(before: np.ndarray, after: np.ndarray):
    plt.figure()
    plt.scatter(before, after, s=4, alpha=0.5)
    plt.xlabel("Before")
    plt.ylabel("After")
    plt.title("Before vs After (stub)")
    plt.tight_layout()
