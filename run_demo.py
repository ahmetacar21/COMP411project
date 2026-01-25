"""
Rubik's face capturer and solver demo using webcam.
"""

import time, json, collections
from pathlib import Path

import numpy as np
import cv2
import tensorflow as tf
from tensorflow import keras

# ============================
# CONFIG
# ============================
SCRIPT_DIR = Path(__file__).parent
CORNER_MODEL_PATH  = SCRIPT_DIR / "corner_regressor" / "corner_regressor.keras"
STICKER_MODEL_PATH = SCRIPT_DIR / "sticker_classifier" / "sticker_classifier.keras"
OUT_DIR     = SCRIPT_DIR / "capture_out"
OUT_DIR.mkdir(parents=True, exist_ok=True)

WEBCAM_INDEX = 0

# Inference/voting knobs
INFER_FPS = 40
VOTE_K    = 8
MIN_VOTES_TO_SHOW = 3

# Pipeline knobs
IMG_INFER   = 224
IMG_FACE    = 224
PATCH       = 56

# Warping + patch extraction knobs
WARP_PAD_FRAC = 0.        # expand quad a bit before warp (helps crop)
PATCH_OVERLAP = 0.        # optional overlap grid (helps jitter)
PATCH_INNER   = 1        # inner crop inside each overlapped cell

# ============================
# SOLVER CONFIG (editable)
# ============================
SOLVER_ASSET_DIR = SCRIPT_DIR / "rubikscube" / "solver_assets"
POLICY_MODEL_PATH = SOLVER_ASSET_DIR / "piece_transformer.keras"

BEAM_WIDTH = 8
TOPK_EXPAND = 8
MAX_STEPS = 30
USE_MSE_HEURISTIC = False
LAMBDA_MSE = 3.0

PRINT_SOLVER = True

# UI
USE_SIDE_PANEL = True
PANEL_W = 1000
PANEL_BG = (20, 20, 20)

SHOW_PATCH_DEBUG = False      # toggled with 'p'
SHOW_PATCH_INDICES = False
PATCH_WINDOW_NAME = "Patch Debug (model input)"
PATCH_WIN_SCALE   = 2

SHOW_CORNERS_DEBUG = True     # toggled with 'd'
CORNER_COLOR = (0, 255, 0)    # BGR
CORNER_LINE  = (0, 255, 255)  # BGR

FACE_ORDER = ["U", "L", "F", "R", "B", "D"]

# ============================
# CAPTURE GUIDANCE (editable)
# ============================
# One message per capture phase, in the same order as FACE_ORDER
FACE_GUIDE = {
    "U": "Show WHITE centered face\nwith BLUE centered face on TOP!",
    "L": "Show ORANGE centered face\nwith WHITE centered face on TOP!",
    "F": "Show GREEN centered face\nwith WHITE centered face on TOP!",
    "R": "Show RED centered face\nwith WHITE centered face on TOP!",
    "B": "Show BLUE centered face\nwith WHITE centered face on TOP!",
    "D": "Show YELLOW centered face\nwith GREEN centered face on TOP!",
}

# Optional: message after all faces are captured
DONE_GUIDE = "All faces captured.\nPress 'q' to quit, or wait for solver."

ID_TO_NAME = {0:"W", 1:"O", 2:"G", 3:"R", 4:"B", 5:"Y"}
NAME_TO_ID = {v:k for k,v in ID_TO_NAME.items()}

PALETTE = np.array([
    [245, 245, 245],  # W
    [245, 120,  15],  # O
    [ 30, 160,  60],  # G
    [220,  30,  30],  # R
    [ 30,  80, 220],  # B
    [245, 225,  35],  # Y
], dtype=np.uint8)

# ---------- Corner twist display 
CORNER_TWIST_PRINT = {
    "UFR": ["UFR", "FRU", "RUF"],  # not used for buffer print (buffer forced to "UFR"), but fine to include
    "UFL": ["UFL", "FLU", "LUF"],
    "UBR": ["UBR", "BRU", "RUB"],
    "UBL": ["UBL", "LUB", "BLU"],
    "DFR": ["DFR", "FRD", "RDF"],
    "DFL": ["DFL", "LDF", "FLD"],
    "DBR": ["DBR", "RDB", "BRD"],
    "DBL": ["DBL", "BDL", "LDB"], 
}

# ============================
# Utils (unchanged-ish)
# ============================
def draw_multiline_text(img, text, org, font, scale, color, thickness=2, line_gap=8):
    x, y = org
    for line in str(text).split("\n"):
        cv2.putText(img, line, (x, y), font, scale, color, thickness, cv2.LINE_AA)
        y += int(30 * scale) + line_gap

def patches_to_grid_cv(patches_f32_0_1, patch_size, scale=3, gap=6, border=10, show_indices=True):
    P = int(patch_size)
    cell = P * int(scale)
    H = border*2 + 3*cell + 2*gap
    W = border*2 + 3*cell + 2*gap

    grid = np.zeros((H, W, 3), dtype=np.uint8) + 25
    k = 0
    for r in range(3):
        for c in range(3):
            y0 = border + r*(cell + gap)
            x0 = border + c*(cell + gap)

            p = patches_f32_0_1[k]
            p = np.clip(p * 255.0, 0, 255).astype(np.uint8)  # RGB uint8
            if scale != 1:
                p = cv2.resize(p, (cell, cell), interpolation=cv2.INTER_NEAREST)

            grid[y0:y0+cell, x0:x0+cell] = p

            if show_indices:
                cv2.putText(grid, str(k), (x0+6, y0+22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2, cv2.LINE_AA)
            k += 1

    return grid  # RGB uint8

def show_patch_window(patches_np, patch_size, scale, show_indices=True, win_name="Patch Debug"):
    grid_rgb = patches_to_grid_cv(
        patches_np,
        patch_size=patch_size,
        scale=scale,
        gap=10,
        border=12,
        show_indices=show_indices
    )
    grid_bgr = cv2.cvtColor(grid_rgb, cv2.COLOR_RGB2BGR)
    cv2.imshow(win_name, grid_bgr)

def render_face_preview_cv(labels9):
    cell, gap, border = 52, 6, 10
    size = border*2 + 3*cell + 2*gap
    img = np.zeros((size, size, 3), dtype=np.uint8) + 25

    k = 0
    for r in range(3):
        for c in range(3):
            y1 = border + r*(cell+gap)
            x1 = border + c*(cell+gap)
            lab = int(labels9[k])
            img[y1:y1+cell, x1:x1+cell] = PALETTE[lab]
            k += 1
    return img  # RGB uint8

def majority_vote(pred_history):
    n = len(pred_history)
    if n == 0:
        return None, None, 0
    arr = np.stack(list(pred_history), axis=0)  # [n,9]
    voted = np.zeros((9,), dtype=np.int32)
    counts = np.zeros((9,), dtype=np.int32)
    for k in range(9):
        vals, cts = np.unique(arr[:,k], return_counts=True)
        j = np.argmax(cts)
        voted[k] = vals[j]
        counts[k] = cts[j]
    return voted, counts, n

def faces_to_state54x6(faces_ulfrbd):
    order = ["U","L","F","R","B","D"]
    labels54 = []
    for f in order:
        labels54.extend(list(map(int, faces_ulfrbd[f])))
    labels54 = np.array(labels54, dtype=np.int32)
    state = np.zeros((54,6), dtype=np.float32)
    state[np.arange(54), labels54] = 1.0
    return state

# ============================
# Letterbox + mapping helpers
# ============================
def letterbox_params(H, W, out_size=224):
    s = min(out_size / W, out_size / H)
    newW = int(round(W * s))
    newH = int(round(H * s))
    pad_x = out_size - newW
    pad_y = out_size - newH
    pad_left = pad_x // 2
    pad_top  = pad_y // 2
    return s, pad_left, pad_top, newW, newH

def letterbox_only_rgb_u8(img_rgb_u8, out_size=224):
    img = tf.convert_to_tensor(img_rgb_u8, tf.uint8)
    img = tf.cast(img, tf.float32)
    H0 = tf.cast(tf.shape(img)[0], tf.float32)
    W0 = tf.cast(tf.shape(img)[1], tf.float32)

    s = tf.minimum(out_size / W0, out_size / H0)
    newW = tf.cast(tf.round(W0 * s), tf.int32)
    newH = tf.cast(tf.round(H0 * s), tf.int32)

    resized = tf.image.resize(img, (newH, newW), method="bilinear")
    pad_x = out_size - newW
    pad_y = out_size - newH
    pad_left   = pad_x // 2
    pad_right  = pad_x - pad_left
    pad_top    = pad_y // 2
    pad_bottom = pad_y - pad_top

    padded = tf.pad(resized, [[pad_top, pad_bottom], [pad_left, pad_right], [0,0]], constant_values=0.0)
    x224 = padded / 255.0
    x224 = tf.ensure_shape(x224, [out_size, out_size, 3])
    return x224

def corners224_to_frame_xy(corners_xy_224, frame_h, frame_w, out_size=224):
    """
    corners_xy_224: (4,2) floats in letterboxed 224 coords
    returns: (4,2) floats in original frame coords
    """
    s, pad_left, pad_top, _, _ = letterbox_params(frame_h, frame_w, out_size=out_size)
    c = np.asarray(corners_xy_224, dtype=np.float32).copy()
    c[:,0] = (c[:,0] - pad_left) / s
    c[:,1] = (c[:,1] - pad_top)  / s
    c[:,0] = np.clip(c[:,0], 0, frame_w - 1)
    c[:,1] = np.clip(c[:,1], 0, frame_h - 1)
    return c

# ============================
# Corner model output -> corners in 224 coords
# ============================
def pred_corners_224_from_x224(x224, corner_model):
    """
    x224: [224,224,3] float32 in [0,1]
    returns corners_224: (4,2) float32 in [0,223]
    """
    y = corner_model.predict(x224[None], verbose=0)[0]  # (8,)
    y = np.clip(y, 0.0, 1.0).astype(np.float32)

    pts = y.reshape(4,2)
    pts[:,0] *= (IMG_INFER - 1)
    pts[:,1] *= (IMG_INFER - 1)
    return pts  # (4,2)

def order_corners_tl_tr_br_bl(pts):
    """
    Robust reorder just in case model output isn't perfectly ordered.
    pts: (4,2)
    """
    pts = np.asarray(pts, dtype=np.float32)
    s = pts.sum(axis=1)
    d = (pts[:,0] - pts[:,1])
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmax(d)]
    bl = pts[np.argmin(d)]
    return np.stack([tl,tr,br,bl], axis=0)

def expand_quad(quad, frac=0.06):
    """
    Expand quad around its center by frac (in quad coordinate system).
    quad: (4,2) float
    """
    q = np.asarray(quad, dtype=np.float32)
    c = q.mean(axis=0, keepdims=True)
    return c + (1.0 + frac) * (q - c)

# ============================
# Warp face + split into patches (overlap+inner)
# ============================
def warp_face_from_corners(x224_f32, corners_224, out_size=224, pad_frac=0.06):
    """
    x224_f32: [224,224,3] float32 [0,1]
    corners_224: (4,2) in 224 coords, order tl,tr,br,bl
    returns: face224 float32 [224,224,3]
    """
    img = (np.clip(x224_f32.numpy()*255.0, 0, 255).astype(np.uint8))  # RGB uint8
    src = order_corners_tl_tr_br_bl(corners_224)
    src = expand_quad(src, frac=pad_frac)

    dst = np.array([[0,0],[out_size-1,0],[out_size-1,out_size-1],[0,out_size-1]], dtype=np.float32)

    M = cv2.getPerspectiveTransform(src.astype(np.float32), dst)
    warped = cv2.warpPerspective(img, M, (out_size, out_size), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0))
    face = warped.astype(np.float32) / 255.0
    return tf.convert_to_tensor(face, tf.float32)

def split_face_to_9_patches_overlap(face224, patch_size=56, overlap=0.15, inner=0.55):
    """
    face224: [224,224,3] float32
    returns: [9, patch, patch, 3]
    """
    face224 = tf.convert_to_tensor(face224, tf.float32)
    H = tf.shape(face224)[0]
    W = tf.shape(face224)[1]

    cell_h = tf.cast(H // 3, tf.float32)
    cell_w = tf.cast(W // 3, tf.float32)

    patches = []
    for r in range(3):
        for c in range(3):
            x0 = tf.cast(c, tf.float32) * cell_w
            y0 = tf.cast(r, tf.float32) * cell_h
            x1 = x0 + cell_w
            y1 = y0 + cell_h

            ox = overlap * cell_w
            oy = overlap * cell_h

            x0e = tf.clip_by_value(x0 - ox, 0.0, tf.cast(W, tf.float32) - 1.0)
            x1e = tf.clip_by_value(x1 + ox, 0.0, tf.cast(W, tf.float32) - 1.0)
            y0e = tf.clip_by_value(y0 - oy, 0.0, tf.cast(H, tf.float32) - 1.0)
            y1e = tf.clip_by_value(y1 + oy, 0.0, tf.cast(H, tf.float32) - 1.0)

            cx = (x0 + x1) * 0.5
            cy = (y0 + y1) * 0.5
            iw = inner * cell_w
            ih = inner * cell_h

            x0i = tf.clip_by_value(cx - 0.5 * iw, x0e, x1e)
            x1i = tf.clip_by_value(cx + 0.5 * iw, x0e, x1e)
            y0i = tf.clip_by_value(cy - 0.5 * ih, y0e, y1e)
            y1i = tf.clip_by_value(cy + 0.5 * ih, y0e, y1e)

            x0i = tf.cast(tf.round(x0i), tf.int32)
            x1i = tf.cast(tf.round(x1i), tf.int32)
            y0i = tf.cast(tf.round(y0i), tf.int32)
            y1i = tf.cast(tf.round(y1i), tf.int32)

            w = tf.maximum(2, x1i - x0i)
            h = tf.maximum(2, y1i - y0i)

            cell = tf.image.crop_to_bounding_box(face224, y0i, x0i, h, w)
            p = tf.image.resize(cell, (patch_size, patch_size), method="bilinear")
            p = tf.ensure_shape(p, [patch_size, patch_size, 3])
            patches.append(p)

    return tf.stack(patches, axis=0)

# ============================
# Load models
# ============================
assert CORNER_MODEL_PATH.exists(), f"Missing {CORNER_MODEL_PATH}"
assert STICKER_MODEL_PATH.exists(), f"Missing {STICKER_MODEL_PATH}"

corner_model = keras.models.load_model(CORNER_MODEL_PATH, compile=False)
sticker_model = keras.models.load_model(STICKER_MODEL_PATH, compile=False)

print("✅ Loaded corner model:", CORNER_MODEL_PATH.name)
print("✅ Loaded sticker model:", STICKER_MODEL_PATH.name)

import json

Ms_all_local = np.load(SOLVER_ASSET_DIR / "Ms_all.npy").astype(np.float32)     # (K+1,54,54)
Ms_names_local = json.loads((SOLVER_ASSET_DIR / "Ms_names.json").read_text(encoding="utf-8"))
S_SOLVED_local = np.load(SOLVER_ASSET_DIR / "S_SOLVED.npy").astype(np.float32) # (54,6)
inv_map_local = np.load(SOLVER_ASSET_DIR / "inv_map.npy").astype(np.int32)     # (K,)

policy_model = keras.models.load_model(POLICY_MODEL_PATH, compile=False)

A_solver = tf.constant(Ms_all_local[1:], dtype=tf.float32)  # actions only
S0_tf = tf.constant(S_SOLVED_local, dtype=tf.float32)
K_actions = Ms_all_local.shape[0] - 1

assert inv_map_local.shape[0] == K_actions
assert len(Ms_names_local) == K_actions  # Ms_names corresponds to actions only in your RubiksEnv build
print("✅ Loaded solver assets. K_actions =", K_actions)

# --- piece tokenization indices (must match RubiksDiff exactly) ---
EDGE_ORDER = ["UF","UR","UB","UL","FL","FR","BL","BR","DF","DR","DB","DL"]
EDGE_PAIRS = np.array([
    (7, 19), (5, 28), (1, 37), (3, 10),
    (21,14), (23,30), (41,12), (39,32),
    (46,25), (50,34), (52,43), (48,16)
], dtype=np.int32)  # (12,2)

CORNER_ORDER = ["UFR","UFL","UBR","UBL","DFR","DFL","DBR","DBL"]
CORNER_TRIPLES = np.array([
    (8, 27, 20), (6, 18, 11), (2, 36, 29), (0,  9, 38),
    (47,26, 33), (45,17, 24), (53,35, 42), (51,44, 15)
], dtype=np.int32)  # (8,3)

edge_a_idx = tf.constant(EDGE_PAIRS[:,0], dtype=tf.int32)
edge_b_idx = tf.constant(EDGE_PAIRS[:,1], dtype=tf.int32)
corner_flat_idx = tf.constant(CORNER_TRIPLES.reshape(-1), dtype=tf.int32)
S_SOLVED_tf = tf.constant(S_SOLVED_local, dtype=tf.float32)

def states_to_piece_tokens_np(X_raw):
    X = tf.constant(X_raw, tf.float32)   # (N,54,6)
    N = tf.shape(X)[0]

    # edges
    curr_a = tf.gather(X, edge_a_idx, axis=1)  # (N,12,6)
    curr_b = tf.gather(X, edge_b_idx, axis=1)  # (N,12,6)

    sol = S_SOLVED_tf[None, ...]
    sol_a = tf.tile(tf.gather(sol, edge_a_idx, axis=1), [N,1,1])
    sol_b = tf.tile(tf.gather(sol, edge_b_idx, axis=1), [N,1,1])

    edge_tok_24 = tf.concat([curr_a, curr_b, sol_a, sol_b], axis=-1)   # (N,12,24)
    edge_tok_36 = tf.concat([edge_tok_24, tf.zeros((N,12,12), tf.float32)], axis=-1)

    # corners
    curr_corner_flat = tf.gather(X, corner_flat_idx, axis=1)           # (N,24,6)
    sol_corner_flat  = tf.tile(tf.gather(sol, corner_flat_idx, axis=1), [N,1,1])

    curr_corner = tf.reshape(curr_corner_flat, (N,8,3,6))
    sol_corner  = tf.reshape(sol_corner_flat,  (N,8,3,6))

    curr_corner_vec = tf.reshape(curr_corner, (N,8,18))
    sol_corner_vec  = tf.reshape(sol_corner,  (N,8,18))

    corner_tok_36 = tf.concat([curr_corner_vec, sol_corner_vec], axis=-1)  # (N,8,36)

    tokens = tf.concat([edge_tok_36, corner_tok_36], axis=1)  # (N,20,36)
    return tokens.numpy().astype(np.float32)

PIECE_IDS_1 = tf.constant(np.arange(20, dtype=np.int32)[None, :])

def _state_hash(s_tf):
    return tuple(tf.argmax(s_tf, axis=-1).numpy().tolist())

def mse_to_solved_tf(s_tf):
    return float(tf.reduce_mean(tf.square(s_tf - S0_tf)).numpy())

def transformer_logits_for_states(states_list):
    X = np.stack([s.numpy() for s in states_list]).astype(np.float32)
    tok = states_to_piece_tokens_np(X)
    piece_ids = np.repeat(PIECE_IDS_1.numpy(), repeats=tok.shape[0], axis=0)
    logits = policy_model(
        {"piece_tokens": tf.constant(tok),
         "piece_ids": tf.constant(piece_ids)},  
        training=False
    ).numpy()
    return logits

def beam_search_solve_transformer_pruned(
    s_start,
    *,
    beam_width=8,
    topk_expand=8,
    max_steps=30,
    use_mse_heuristic=False,
    lambda_mse=3.0,
):
    beam = [(tf.identity(s_start), 0.0, [])]
    best_score_seen = {_state_hash(beam[0][0]): 0.0}

    for step in range(1, max_steps + 1):
        for (s, score, path) in beam:
            if tf.reduce_all(tf.equal(s, S0_tf)).numpy().item():
                return True, path

        states = [b[0] for b in beam]
        logits = transformer_logits_for_states(states)
        probs  = tf.nn.softmax(tf.constant(logits), axis=-1).numpy()

        candidates = []
        for bi, (s, score, path) in enumerate(beam):
            p = probs[bi]
            kk = min(topk_expand, p.shape[0])

            top_actions = np.argpartition(-p, kth=kk-1)[:kk]
            top_actions = top_actions[np.argsort(-p[top_actions])]

            for a in top_actions:
                a = int(a)
                s2 = tf.matmul(A_solver[a], s)
                new_score = score + float(-np.log(float(p[a]) + 1e-12))
                if use_mse_heuristic:
                    new_score += float(lambda_mse) * mse_to_solved_tf(s2)

                h = _state_hash(s2)
                prev_best = best_score_seen.get(h, None)
                if prev_best is not None and new_score >= prev_best - 1e-9:
                    continue

                best_score_seen[h] = new_score
                candidates.append((s2, new_score, path + [a]))

        if not candidates:
            return False, None

        candidates.sort(key=lambda x: x[1])
        beam = candidates[:beam_width]

    for (s, score, path) in beam:
        if tf.reduce_all(tf.equal(s, S0_tf)).numpy().item():
            return True, path
    return False, None

import re

_edge_comm_re = re.compile(
    r"^(?P<buf>[A-Z]{2})->(?P<A>[A-Z]{2})->(?P<B>[A-Z]{2})\s*\|\s*flipA=(?P<fa>\d+)\s*flipB=(?P<fb>\d+)\s*$"
)

_corner_comm_re = re.compile(
    r"^(?P<buf>[A-Z]{3})->(?P<A>[A-Z]{3})->(?P<B>[A-Z]{3})\s*\|\s*"
    r"tBUF=(?P<tbuf>\d+)\s*tA=(?P<ta>\d+)\s*tB=(?P<tb>\d+)\s*$"
)

def _flip_edge_name(edge_name: str) -> str:
    # UR -> RU
    return edge_name[::-1]

def _twist_corner_name(corner_name: str, twist: int) -> str:
    twist %= 3
    if corner_name in CORNER_TWIST_PRINT:
        arr = CORNER_TWIST_PRINT[corner_name]
        if len(arr) == 3:
            return arr[twist]
    # fallback: cyclic rotation
    if twist == 0:
        return corner_name
    if twist == 1:
        return corner_name[1:] + corner_name[0]
    return corner_name[2] + corner_name[:2]

def pretty_action(name: str) -> str:
    name = name.strip()

    # ---------- Edge commutators ----------
    m = _edge_comm_re.match(name)
    if m:
        buf = m.group("buf")       # UF stays UF
        A = m.group("A")
        B = m.group("B")
        fa = int(m.group("fa"))
        fb = int(m.group("fb"))

        A2 = _flip_edge_name(A) if fa == 1 else A
        B2 = _flip_edge_name(B) if fb == 1 else B

        return f"{buf}->{A2}->{B2}"

    # ---------- Corner commutators ----------
    m = _corner_comm_re.match(name)
    if m:
        # buffer is always printed as UFR, tBUF is ignored
        buf_print = "UFR"
        A = m.group("A")
        B = m.group("B")
        tA = int(m.group("ta"))
        tB = int(m.group("tb"))

        A2 = _twist_corner_name(A, tA)
        B2 = _twist_corner_name(B, tB)

        return f"{buf_print}->{A2}->{B2}"

    # ---------- Other move types (leave untouched) ----------
    # FLIP2:, TWIST2:, PARITY:, etc.
    return name


def print_solution_from_path(path_actions, names_actions):
    print("\n================ SOLUTION ================\n")
    for i, a in enumerate(path_actions, start=1):
        print(f"{i:2d}. {pretty_action(names_actions[int(a)])}")
    print("\n==========================================\n")


# ============================
# Webcam loop
# ============================
cap = cv2.VideoCapture(WEBCAM_INDEX)
if not cap.isOpened():
    raise RuntimeError(f"Could not open webcam index {WEBCAM_INDEX}")

faces_scanned = {}
face_idx = 0
pred_hist = collections.deque(maxlen=VOTE_K)

last_infer_t = 0.0
infer_period = 1.0 / max(0.1, INFER_FPS)

print("\nControls: c=confirm face | r=reset votes | b=back face | d=debug | p=patches | q=quit\n")

try:
    while True:
        ret, frame_bgr = cap.read()
        if not ret:
            break

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w = frame_bgr.shape[:2]

        now = time.time()
        did_infer = False
        corners_224 = None
        corners_frame = None
        pred9 = None
        voted9 = None
        n_votes = len(pred_hist)
        patches_np = None

        if (now - last_infer_t) >= infer_period:
            last_infer_t = now
            did_infer = True

            # letterbox for model
            x224 = letterbox_only_rgb_u8(frame_rgb, out_size=IMG_INFER)  # [224,224,3] float

            # predict corners in 224 coords
            corners_224 = pred_corners_224_from_x224(x224, corner_model)           # (4,2)
            corners_224 = order_corners_tl_tr_br_bl(corners_224)                   # enforce order

            # warp face
            face224 = warp_face_from_corners(x224, corners_224, out_size=IMG_FACE, pad_frac=WARP_PAD_FRAC)

            # patches
            patches = split_face_to_9_patches_overlap(
                face224, patch_size=PATCH, overlap=PATCH_OVERLAP, inner=PATCH_INNER
            )  # [9,P,P,3]
            patches_np = patches.numpy()

            if SHOW_PATCH_DEBUG and patches_np is not None:
                show_patch_window(
                    patches_np,
                    patch_size=PATCH,
                    scale=PATCH_WIN_SCALE,
                    show_indices=SHOW_PATCH_INDICES,
                    win_name=PATCH_WINDOW_NAME
                )

            probs = sticker_model.predict(patches, verbose=0)  # [9,6]
            pred9 = np.argmax(probs, axis=1).astype(np.int32)

            pred_hist.append(pred9)
            voted9, counts9, n_votes = majority_vote(pred_hist)

            # map corners to frame coords for debug drawing
            corners_frame = corners224_to_frame_xy(corners_224, h, w, out_size=IMG_INFER)

        # --- Debug draw corners ---
        if SHOW_CORNERS_DEBUG and (corners_frame is not None):
            pts = corners_frame.astype(np.int32)
            # poly
            cv2.polylines(frame_bgr, [pts.reshape(-1,1,2)], True, CORNER_LINE, 2)
            # points
            for i,(x,y) in enumerate(pts):
                cv2.circle(frame_bgr, (int(x), int(y)), 5, CORNER_COLOR, -1)
                cv2.putText(frame_bgr, str(i), (int(x)+6, int(y)-6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, CORNER_COLOR, 2, cv2.LINE_AA)

        face_name = FACE_ORDER[face_idx] if face_idx < len(FACE_ORDER) else "DONE"
        # guidance message for current phase
        guide_text = DONE_GUIDE if face_name == "DONE" else FACE_GUIDE.get(face_name, "")


        # --- UI ---
        if USE_SIDE_PANEL:
            panel = np.zeros((h, PANEL_W, 3), dtype=np.uint8)
            panel[:] = PANEL_BG

            cv2.putText(panel, f"Face: {face_name}   ({face_idx+1}/{len(FACE_ORDER)})",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,255), 2, cv2.LINE_AA)
            draw_multiline_text(
                panel,
                guide_text,
                org=(20, 400),   # <-- move up/down as you like
                font=cv2.FONT_HERSHEY_SIMPLEX,
                scale=0.9,
                color=(255, 255, 255),
                thickness=2,
                line_gap=6
            )
            cv2.putText(panel, f"INFER_FPS={INFER_FPS:.1f}  VOTE_K={VOTE_K}  votes={n_votes}",
                        (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2, cv2.LINE_AA)
            #cv2.putText(panel, f"WARP_PAD={WARP_PAD_FRAC}  overlap={PATCH_OVERLAP} inner={PATCH_INNER}",
            #            (20, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2, cv2.LINE_AA)
            cv2.putText(panel, "c=confirm  r=reset  b=back  d=debug  p=patches  q=quit",
                        (20, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2, cv2.LINE_AA)

            cursor_y = 130
            x_left = 20
            max_preview_h = int(h * 0.32)

            def shrink_to_h(img_bgr, max_h):
                ih, iw = img_bgr.shape[:2]
                if ih <= max_h:
                    return img_bgr
                s = max_h / float(ih)
                nw = int(round(iw * s))
                return cv2.resize(img_bgr, (nw, max_h), interpolation=cv2.INTER_AREA)

            if pred9 is not None:
                pimg = render_face_preview_cv(pred9)
                pimg_bgr = cv2.cvtColor(pimg, cv2.COLOR_RGB2BGR)
                pimg_bgr = shrink_to_h(pimg_bgr, max_preview_h)

            if voted9 is not None and n_votes >= MIN_VOTES_TO_SHOW:
                vimg = render_face_preview_cv(voted9)
                vimg_bgr = cv2.cvtColor(vimg, cv2.COLOR_RGB2BGR)
                vimg_bgr = shrink_to_h(vimg_bgr, max_preview_h)

            if pred9 is not None or (voted9 is not None and n_votes >= MIN_VOTES_TO_SHOW):
                row_y = cursor_y
                row_h = 0

                if pred9 is not None:
                    cv2.putText(panel, "Current", (x_left, row_y-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
                    panel[row_y:row_y+pimg_bgr.shape[0], x_left:x_left+pimg_bgr.shape[1]] = pimg_bgr
                    row_h = max(row_h, pimg_bgr.shape[0])

                if voted9 is not None and n_votes >= MIN_VOTES_TO_SHOW:
                    x2 = x_left + (pimg_bgr.shape[1] if pred9 is not None else 0) + 30
                    cv2.putText(panel, "Voted", (x2, row_y-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
                    panel[row_y:row_y+vimg_bgr.shape[0], x2:x2+vimg_bgr.shape[1]] = vimg_bgr
                    row_h = max(row_h, vimg_bgr.shape[0])

                cursor_y = row_y + row_h + 35

            if SHOW_PATCH_DEBUG and (patches_np is not None):
                grid_rgb = patches_to_grid_cv(
                    patches_np, patch_size=PATCH, scale=2, gap=8, border=10, show_indices=SHOW_PATCH_INDICES
                )
                grid_bgr = cv2.cvtColor(grid_rgb, cv2.COLOR_RGB2BGR)
                gh, gw = grid_bgr.shape[:2]
                if cursor_y + gh < h and x_left + gw < PANEL_W:
                    cv2.putText(panel, "Patches", (x_left, cursor_y-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
                    panel[cursor_y:cursor_y+gh, x_left:x_left+gw] = grid_bgr

            ui = np.hstack([frame_bgr, panel])
            cv2.imshow("Rubiks Face Capture (Corners)", ui)
        else:
            cv2.imshow("Rubiks Face Capture (Corners)", frame_bgr)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            print("Quit requested.")
            break

        if key == ord('d'):
            SHOW_CORNERS_DEBUG = not SHOW_CORNERS_DEBUG
            print("🔎 Corner debug:", "ON" if SHOW_CORNERS_DEBUG else "OFF")

        if key == ord('p'):
            SHOW_PATCH_DEBUG = not SHOW_PATCH_DEBUG
            print("🧩 Patch debug:", "ON" if SHOW_PATCH_DEBUG else "OFF")
            if not SHOW_PATCH_DEBUG:
                try:
                    cv2.destroyWindow(PATCH_WINDOW_NAME)
                except:
                    pass

        if key == ord('r'):
            pred_hist.clear()
            print("🔄 Reset votes for current face.")

        if key == ord('b'):
            if face_idx > 0:
                face_idx -= 1
                pred_hist.clear()
                prev_face = FACE_ORDER[face_idx]
                faces_scanned.pop(prev_face, None)
                print(f"⬅️ Back to face {prev_face}. Cleared its saved result.")
            else:
                print("Already at first face.")

        if key == ord('c'):
            if face_idx >= len(FACE_ORDER):
                continue
            if voted9 is None or len(pred_hist) < MIN_VOTES_TO_SHOW:
                print(f"⚠️ Not enough votes yet ({len(pred_hist)}/{MIN_VOTES_TO_SHOW}). Hold steady a bit longer.")
                continue
            f = FACE_ORDER[face_idx]
            faces_scanned[f] = voted9.tolist()
            print(f"✅ Confirmed face {f}: {faces_scanned[f]}")
            face_idx += 1
            pred_hist.clear()

            if face_idx >= len(FACE_ORDER):
                print("🎉 All faces captured.")
                break

finally:
    cap.release()
    cv2.destroyAllWindows()

# ============================
# Save outputs
# ============================
faces_path = OUT_DIR / "faces_ulfrbd.json"
faces_path.write_text(json.dumps(faces_scanned, indent=2), encoding="utf-8")
print("✅ Saved faces json:", faces_path)

if all(f in faces_scanned for f in FACE_ORDER):
    state = faces_to_state54x6(faces_scanned)
    if PRINT_SOLVER:
        s_start = tf.constant(state, dtype=tf.float32)
        ok, path = beam_search_solve_transformer_pruned(
            s_start,
            beam_width=BEAM_WIDTH,
            topk_expand=TOPK_EXPAND,
            max_steps=MAX_STEPS,
            use_mse_heuristic=USE_MSE_HEURISTIC,
            lambda_mse=LAMBDA_MSE,
        )
        if ok:
            print_solution_from_path(path, Ms_names_local)
        else:
            print("\n⛔ Solver failed to solve within max_steps.\n")

    npy_path = OUT_DIR / "state_54x6.npy"
    np.save(npy_path, state)
    print("✅ Saved state matrix:", npy_path, "shape=", state.shape)
else:
    missing = [f for f in FACE_ORDER if f not in faces_scanned]
    print("⚠️ Not all faces captured. Missing:", missing)
    print("   JSON saved anyway; you can resume by re-running and scanning missing faces.")
