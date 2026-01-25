# --- RubiksEnv.py ---
import tensorflow as tf
import numpy as np

NUM_STICKERS = 54

def rot3(triple, k):
    """Rotate a 3-tuple cyclically by k steps."""
    k %= 3
    if k == 0:
        return triple
    elif k == 1:
        return (triple[1], triple[2], triple[0])
    else:
        return (triple[2], triple[0], triple[1])

def make_commutator_matrix(mapping_src_to_dest):
    """
    mapping[src] = dest
    We build P so that new = P @ old, i.e. P[dest, src] = 1.
    """
    M = np.zeros((NUM_STICKERS, NUM_STICKERS), dtype=np.float32)
    for src, dest in enumerate(mapping_src_to_dest):
        M[dest, src] = 1.0
    return tf.constant(M, dtype=tf.float32)

def invert_actions(Ms):
    """Inverse of permutation matrix is transpose."""
    return tf.transpose(Ms, perm=[0,2,1])

# -----------------------------
# Edge definitions (UF buffer)
# -----------------------------
edges = {
    "UF": (7, 19), "UR": (5, 28), "UB": (1, 37), "UL": (3, 10),
    "FL": (21, 14), "FR": (23, 30), "BL": (41, 12), "BR": (39, 32),
    "DF": (46, 25), "DR": (50, 34), "DB": (52, 43), "DL": (48, 16)
}
EDGE_ORDER = ["UF","UR","UB","UL","FL","FR","BL","BR","DF","DR","DB","DL"]

def make_edge_commutators_uf_440(invert_direction=True, return_names=True):
    """
    UF-buffer directional 3-cycles on edges with flipA/flipB variants:
      ordered pairs: 11*10 = 110
      flip variants: 2*2 = 4
      total actions: 440
    Returns actions only (NO identity): (440,54,54)
    """
    nonUF = [e for e in EDGE_ORDER if e != "UF"]
    UF = edges["UF"]

    Ms = []
    names = []

    for A in nonUF:
        for B in nonUF:
            if A == B:
                continue

            A_pair = edges[A]
            B_pair = edges[B]

            for flipA in [False, True]:
                for flipB in [False, True]:
                    A0, A1 = (A_pair[1], A_pair[0]) if flipA else (A_pair[0], A_pair[1])
                    B0, B1 = (B_pair[1], B_pair[0]) if flipB else (B_pair[0], B_pair[1])

                    mapping = np.arange(NUM_STICKERS, dtype=np.int32)

                    # Two parallel 3-cycles on the two stickers
                    # UF -> A -> B -> UF
                    mapping[UF[0]] = A0
                    mapping[A0]    = B0
                    mapping[B0]    = UF[0]

                    mapping[UF[1]] = A1
                    mapping[A1]    = B1
                    mapping[B1]    = UF[1]

                    Ms.append(make_commutator_matrix(mapping))
                    if return_names:
                        names.append(f"UF->{A}->{B} | flipA={int(flipA)} flipB={int(flipB)}")

    Ms = tf.stack(Ms, axis=0)  # (440,54,54)

    if invert_direction:
        Ms = invert_actions(Ms)

    if return_names:
        return Ms, names
    return Ms

# -----------------------------
# Corner definitions (UFR buffer)
# Your provided indexing:
# -----------------------------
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
CORNER_ORDER = ["UFR","UFL","UBR","UBL","DFR","DFL","DBR","DBL"]

def make_corner_commutators_ufr_378(
    invert_direction=True,
    return_names=True
):
    buffer_name = "UFR"
    nonBUF = [c for c in CORNER_ORDER if c != buffer_name]

    Ms = []
    names = []

    for A in nonBUF:
        for B in nonBUF:
            if A == B:
                continue

            BUF = corners[buffer_name]  # (b0,b1,b2)
            Atr = corners[A]            # (a0,a1,a2)
            Btr = corners[B]            # (c0,c1,c2)

            for tA in (0,1,2):
                for tB in (0,1,2):
                    tBUF = (-tA - tB) % 3

                    mapping = np.arange(NUM_STICKERS, dtype=np.int32)

                    # 3 parallel 3-cycles, but with *offsets* (this creates 9 distinct variants)
                    for i in range(3):
                        b = BUF[i]
                        a = Atr[(i + tA) % 3]
                        c = Btr[(i + tB) % 3]

                        mapping[b] = a
                        mapping[a] = c
                        mapping[c] = b

                    Ms.append(make_commutator_matrix(mapping))
                    if return_names:
                        names.append(f"UFR->{A}->{B} | tBUF={tBUF} tA={tA} tB={tB}")

    Ms = tf.stack(Ms, axis=0)  # should be exactly (378,54,54)

    if invert_direction:
        Ms = invert_actions(Ms)

    return (Ms, names) if return_names else Ms




def make_parity_moves_uf_ufr(invert_direction=True, return_names=True):
    UF = edges["UF"]  # (7,19)
    UR = edges["UR"]  # (5,28)
    UFR = corners["UFR"]
    nonUFR = [c for c in CORNER_ORDER if c != "UFR"]

    Ms = []
    names = []

    for C in nonUFR:
        T = corners[C]
        for twist in [0,1,2]:
            mapping = np.arange(NUM_STICKERS, dtype=np.int32)

            # Swap UF <-> UR (both stickers)
            mapping[UF[0]], mapping[UR[0]] = UR[0], UF[0]
            mapping[UF[1]], mapping[UR[1]] = UR[1], UF[1]

            # Swap corners UFR <-> C with orientation variant "twist"
            for i in range(3):
                u = UFR[i]
                c = T[(i + twist) % 3]
                mapping[u] = c
                mapping[c] = u

            Ms.append(make_commutator_matrix(mapping))
            if return_names:
                names.append(f"PARITY: UF<->UR & UFR<->{C} twist={twist}")

    Ms = tf.stack(Ms, axis=0)  # (21,54,54)

    if invert_direction:
        Ms = invert_actions(Ms)

    return (Ms, names) if return_names else Ms

def twist_corner_in_place(mapping, tri, dir_pm1):
    """
    Apply an in-place corner twist on the 3 sticker indices in 'tri'.
    dir_pm1: +1 or -1 (mod 3 twist direction).
    """
    p0, p1, p2 = tri
    if dir_pm1 == +1:
        mapping[p0] = p1
        mapping[p1] = p2
        mapping[p2] = p0
    elif dir_pm1 == -1:
        mapping[p0] = p2
        mapping[p2] = p1
        mapping[p1] = p0
    else:
        raise ValueError("dir_pm1 must be +1 or -1")

def make_all_corner_twist_pairs(
    invert_direction=True,
    return_names=True
):
    """
    All 2-twist actions:
      pick any 2 distinct corners (C1,C2) and twist them in opposite directions:
        (C1 +1, C2 -1) and (C1 -1, C2 +1)

    Count = 2 * C(8,2) = 56.

    Physical invariant: sum of corner twists stays 0 mod 3.
    """
    corners_list = CORNER_ORDER[:]  # length 8, uses your CORNER_ORDER

    Ms, names = [], []
    for i in range(len(corners_list)):
        for j in range(i+1, len(corners_list)):
            C1 = corners_list[i]
            C2 = corners_list[j]

            for dirC1 in (+1, -1):
                dirC2 = -dirC1

                mapping = np.arange(NUM_STICKERS, dtype=np.int32)
                twist_corner_in_place(mapping, corners[C1], dirC1)
                twist_corner_in_place(mapping, corners[C2], dirC2)

                Ms.append(make_commutator_matrix(mapping))
                if return_names:
                    names.append(f"TWIST2: {C1}{dirC1:+d} & {C2}{dirC2:+d}")

    Ms = tf.stack(Ms, axis=0)  # (56,54,54)
    if invert_direction:
        Ms = invert_actions(Ms)
    return (Ms, names) if return_names else Ms


def flip_edge_in_place(mapping, pair):
    """Flip an edge by swapping its two stickers."""
    a, b = pair
    mapping[a] = b
    mapping[b] = a

def make_all_edge_flip_pairs(
    invert_direction=True,
    return_names=True
):
    """
    All 2-flip actions:
      pick any 2 distinct edges (E1,E2) and flip both.
    Count = C(12,2)=66.

    Physical invariant: total edge flip parity stays even.
    """
    edges_list = EDGE_ORDER[:]  # length 12, uses your EDGE_ORDER

    Ms, names = [], []
    for i in range(len(edges_list)):
        for j in range(i+1, len(edges_list)):
            E1 = edges_list[i]
            E2 = edges_list[j]

            mapping = np.arange(NUM_STICKERS, dtype=np.int32)
            flip_edge_in_place(mapping, edges[E1])
            flip_edge_in_place(mapping, edges[E2])

            Ms.append(make_commutator_matrix(mapping))
            if return_names:
                names.append(f"FLIP2: {E1} & {E2}")

    Ms = tf.stack(Ms, axis=0)  # (66,54,54)
    if invert_direction:
        Ms = invert_actions(Ms)
    return (Ms, names) if return_names else Ms


# -----------------------------
# Build combined Ms_all (edges + corners) with ONE identity
# -----------------------------
Ms_edges, names_edges     = make_edge_commutators_uf_440(invert_direction=False, return_names=True)
Ms_corners, names_corners = make_corner_commutators_ufr_378(invert_direction=False, return_names=True)
Ms_parity, names_parity   = make_parity_moves_uf_ufr(invert_direction=False, return_names=True)
Ms_twists, names_twists = make_all_corner_twist_pairs(invert_direction=True, return_names=True)
Ms_flips,  names_flips  = make_all_edge_flip_pairs(invert_direction=True, return_names=True)

Ms_actions = tf.concat([Ms_edges, Ms_corners, Ms_twists, Ms_flips, Ms_parity], axis=0)
Ms_names   = names_edges + names_corners + names_twists + names_flips + names_parity

I = tf.eye(NUM_STICKERS, dtype=tf.float32)[None, :, :]
Ms_all = tf.concat([I, Ms_actions], axis=0)  # (840,54,54)
K = Ms_all.shape[0] - 1


