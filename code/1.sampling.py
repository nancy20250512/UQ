import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.special import roots_hermite, comb
import itertools
import warnings

warnings.filterwarnings('ignore')


def get_hermite_rule(n):
    """
    Get Gauss-Hermite nodes and weights normalized for
    Standard Normal Distribution N(0,1).
    """
    nodes, weights = roots_hermite(n)
    # Transform from exp(-x^2) to exp(-x^2/2)/sqrt(2pi)
    nodes_std = nodes * np.sqrt(2)
    weights_std = weights / np.sqrt(np.pi)
    return nodes_std, weights_std


def get_1d_m_level(ell):
    """
    Number of nodes for a given 1D level 'ell' using
    the classic Smolyak growth rule: 1, 3, 7, 15...
    """
    if ell == 0:
        return 1
    return 2 ** (ell + 1) - 1


def generate_smolyak_sparse_grid_2d(level):
    """
    Constructs a 2D Smolyak Sparse Grid.
    Formula: G(L, d) = sum_{L-d+1 <= |i| <= L} C(i) * (U^i1 \otimes U^i2)
    """
    dim = 2
    grid_points = {}  # Use dict for point deduplication and weight accumulation

    # Iterate through all possible level combinations (i1, i2)
    # where 0 <= i_j <= level
    for i_indices in itertools.product(range(level + 1), repeat=dim):
        i_sum = sum(i_indices)

        # Smolyak Condition for level L and dimension d:
        # L <= |i| <= L + d - 1 (using 0-based indexing)
        if level <= i_sum <= level + dim - 1:

            # 1. Calculate the Smolyak Coefficient
            # coeff = (-1)^(L + d - 1 - |i|) * (d-1 choose L + d - 1 - |i|)
            diff = (level + dim - 1) - i_sum
            coeff = ((-1) ** diff) * comb(dim - 1, diff)

            # 2. Get 1D rules for each dimension
            n1 = get_1d_m_level(i_indices[0])
            n2 = get_1d_m_level(i_indices[1])
            nodes1, weights1 = get_hermite_rule(n1)
            nodes2, weights2 = get_hermite_rule(n2)

            # 3. Perform Tensor Product of these specific 1D rules
            for r in range(n1):
                for c in range(n2):
                    # Round to avoid floating point duplication issues
                    pt = (round(nodes1[r], 12), round(nodes2[c], 12))
                    w_val = weights1[r] * weights2[c] * coeff

                    if pt in grid_points:
                        grid_points[pt] += w_val
                    else:
                        grid_points[pt] = w_val

    # Convert dictionary back to arrays
    nodes_out = np.array(list(grid_points.keys()))
    weights_out = np.array(list(grid_points.values()))
    return nodes_out, weights_out


# --- Configuration ---
grid_level = 2  # Level 2 Sparse Grid vs 7x7 Tensor Product
mu1, sigma1 = 60, 1.8  # SGFR (6% uncertainty)
mu2, sigma2 = 30, 1.8  # CGFR (6% uncertainty)

# --- Execution ---
sXq, w = generate_smolyak_sparse_grid_2d(grid_level)

# Transform Standard Normal nodes to Physical coordinates
Xq = np.zeros_like(sXq)
Xq[:, 0] = sXq[:, 0] * sigma1 + mu1
Xq[:, 1] = sXq[:, 1] * sigma2 + mu2

# --- Visualization ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# Standard Space Plot
ax1.scatter(sXq[:, 0], sXq[:, 1], s=np.abs(w) * 1000, color='royalblue', alpha=0.6)
ax1.set_title(f'2D Smolyak Sparse Grid (Level {grid_level})\nNodes: {len(sXq)}')
ax1.set_xlabel('Z1 (Standard)')
ax1.set_ylabel('Z2 (Standard)')
ax1.grid(True, linestyle=':', alpha=0.6)

# Physical Space Plot
ax2.scatter(Xq[:, 0], Xq[:, 1], color='crimson', marker='x')
ax2.set_title('Physical Coordinates (6% Uncertainty)')
ax2.set_xlabel('Sheath Gas Flow Rate (sccm)')
ax2.set_ylabel('Carrier Gas Flow Rate (sccm)')
ax2.grid(True, linestyle=':', alpha=0.6)

plt.tight_layout()
plt.show()

# --- Summary Statistics ---
print(f"Grid Level: {grid_level}")
print(f"Sparse Grid Node Count: {len(sXq)}")
print(f"Equivalent Tensor Product Node Count: {get_1d_m_level(grid_level) ** 2}")
print(f"Sum of Weights: {np.sum(w):.6f}")

# Save to CSV
df_sparse = pd.DataFrame({
    'Z1_Std': sXq[:, 0],
    'Z2_Std': sXq[:, 1],
    'SGFR_sccm': Xq[:, 0],
    'CGFR_sccm': Xq[:, 1],
    'Weight': w
})
# df_sparse.to_csv('smolyak_grid_output.csv', index=False)