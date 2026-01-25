# RubiksDiff.py
import numpy as np
import tensorflow as tf

NUM_STICKERS = 54
NUM_CHANNELS = 6
BUFFER_EDGE = "UF"
CORNER_BUFFER = "UFR"

def dist_mse_to_solved(s, S_SOLVED):
    """
    Mean squared error distance between current cube state and solved cube.
    Both are tensors of shape (54,6) or (54,12).
    Lower = closer to solved.
    """
    # If the states have extra concatenation (like 12 channels), take only first 6 (scrambled part)
    if s.shape[-1] > 6:
        s = s[..., :6]
    if S_SOLVED.shape[-1] > 6:
        S_SOLVED = S_SOLVED[..., :6]
    
    return tf.reduce_mean(tf.square(s - S_SOLVED))

# ------------------------------------------------------------
# 1) Permutation utilities
# ------------------------------------------------------------
def mapping_from_cycles(cycles, size=NUM_STICKERS):
    mapping = list(range(size))
    for cyc in cycles:
        for t in range(len(cyc)):
            src = cyc[t]
            dst = cyc[(t + 1) % len(cyc)]
            mapping[src] = dst
    return mapping

def perm_matrix_from_mapping(mapping_54):
    P = np.zeros((NUM_STICKERS, NUM_STICKERS), dtype=np.float32)
    for i, j in enumerate(mapping_54):
        P[j, i] = 1.0
    return tf.constant(P)

def perm_matrix_from_cycles(cycles):
    return perm_matrix_from_mapping(mapping_from_cycles(cycles))

# ------------------------------------------------------------
# 2) Edge map (lock-in)
# ------------------------------------------------------------
edges = {
  "UF": (7, 19),
  "UR": (5, 28),
  "UB": (1, 37),
  "UL": (3, 10),
  "FL": (21, 14),
  "FR": (23, 30),
  "BL": (41, 12),
  "BR": (39, 32),
  "DF": (46, 25),
  "DR": (50, 34),
  "DB": (52, 43),
  "DL": (48, 16)
}
# ------------------------------------------------------------
# Corner map (each corner position -> 3 sticker indices in a fixed orientation order)
# Order convention: [U/D face sticker, second face sticker, third face sticker]
# Twists will be cyclic rotations of this triple.
# ------------------------------------------------------------
corners = {
    "UFR": (8, 27, 20),   # U,R,F
    "UFL": (6, 18, 11),   # U,F,L
    "UBR": (2, 36, 29),   # U,B,R
    "UBL": (0, 9,  38),   # U,L,B

    "DFR": (47, 26, 33),  # D,F,R
    "DFL": (45, 17, 24),  # D,L,F
    "DBR": (53, 35, 42),  # D,R,B
    "DBL": (51, 44, 15),  # D,B,L
}

def validate_edges(edges):
    all_indices = sum([list(v) for v in edges.values()], [])
    dup = len(all_indices) != len(set(all_indices))
    if dup:
        raise ValueError("Duplicate sticker index found in edges map.")
    print(f"✅ Edge map validated ({len(edges)} edges, {len(all_indices)} stickers total).")

# ------------------------------------------------------------
# 3) Directional UF→A→B edge commutators
# ------------------------------------------------------------
def edge_3cycle_matrix_UF_buffer(edges, A_name, B_name, buffer_name=BUFFER_EDGE):
    UF = edges[buffer_name]
    A = edges[A_name]
    B = edges[B_name]
    cycles = [
        [UF[0], A[0], B[0]],
        [UF[1], A[1], B[1]],
    ]
    return perm_matrix_from_cycles(cycles)

def build_all_UF_buffer_edge_commutators(edges):
    all_edges = list(edges.keys())
    non_buffer = [e for e in all_edges if e != BUFFER_EDGE]
    Ms, names = [], []
    for A in non_buffer:
        for B in non_buffer:
            if B == A:
                continue
            M = edge_3cycle_matrix_UF_buffer(edges, A, B, buffer_name=BUFFER_EDGE)
            Ms.append(M)
            names.append(f"UF->{A}->{B}")
    Ms = tf.stack(Ms, axis=0)
    return Ms, names

CORNER_BUFFER = "UFR"

def rotate3(triple, k):
    """Cyclic rotate a length-3 tuple by k (k in {0,1,2})."""
    k %= 3
    if k == 0:
        return triple
    if k == 1:
        return (triple[1], triple[2], triple[0])
    return (triple[2], triple[0], triple[1])

def corner_3cycle_matrix_buffer(
    corners, A_name, B_name,
    buffer_name=CORNER_BUFFER,
    twistA=0, twistB=0
):
    """
    Legal corner 3-cycle with twist variants.
    Enforces global corner twist constraint by twisting the buffer:
        tBUF = (-twistA - twistB) mod 3
    """
    tBUF = (-twistA - twistB) % 3

    BUF = rotate3(corners[buffer_name], tBUF)
    A   = rotate3(corners[A_name], twistA)
    B   = rotate3(corners[B_name], twistB)

    cycles = [
        [BUF[0], A[0], B[0]],
        [BUF[1], A[1], B[1]],
        [BUF[2], A[2], B[2]],
    ]
    return perm_matrix_from_cycles(cycles)

def build_all_UFR_buffer_corner_commutators_378(corners, buffer_name=CORNER_BUFFER):
    all_c = list(corners.keys())
    non_buffer = [c for c in all_c if c != buffer_name]

    Ms, names = [], []
    for A in non_buffer:
        for B in non_buffer:
            if B == A:
                continue
            for tA in (0, 1, 2):
                for tB in (0, 1, 2):
                    M = corner_3cycle_matrix_buffer(
                        corners, A, B,
                        buffer_name=buffer_name,
                        twistA=tA, twistB=tB
                    )
                    Ms.append(M)
                    tBUF = (-tA - tB) % 3
                    names.append(f"{buffer_name}->{A}->{B} | tBUF={tBUF} tA={tA} tB={tB}")
    return tf.stack(Ms, axis=0), names


def validate_corners(corners):
    all_indices = sum([list(v) for v in corners.values()], [])
    if len(all_indices) != len(set(all_indices)):
        raise ValueError("Duplicate sticker index found in corners map.")
    print(f"✅ Corner map validated ({len(corners)} corners, {len(all_indices)} stickers total).")

# ------------------------------------------------------------
# 4) Add identity action
# ------------------------------------------------------------
def add_identity_action(Ms):
    I = tf.eye(NUM_STICKERS, dtype=tf.float32)
    I = tf.reshape(I, (1, NUM_STICKERS, NUM_STICKERS))
    return tf.concat([Ms, I], axis=0)

# ------------------------------------------------------------
# 5) Sanity helpers
# ------------------------------------------------------------
def is_permutation_matrix(P):
    row_ok = np.allclose(tf.reduce_sum(P, axis=1).numpy(), 1.0)
    col_ok = np.allclose(tf.reduce_sum(P, axis=0).numpy(), 1.0)
    bin_ok = np.all(np.isin(P.numpy(), [0.0, 1.0]))
    return row_ok and col_ok and bin_ok

def moved_indices(P):
    mapping = np.argmax(P.numpy(), axis=0)
    return np.where(mapping != np.arange(NUM_STICKERS))[0]
