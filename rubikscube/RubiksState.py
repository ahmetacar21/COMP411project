# --- RubiksState.py ---
import tensorflow as tf
import numpy as np
NUM_FACES = 6
class RubiksState:
    """
    Minimal Rubik’s Cube state helper with scramble generation and solved reference.
    """

    NUM_FACES = 6
    NUM_STICKERS = 54

    # solved state — 6 faces × 9 stickers per face × one-hot color vector
    S_SOLVED = tf.constant(
        np.concatenate([
            np.tile(np.eye(NUM_FACES)[i], (9, 1)) for i in range(NUM_FACES)
        ], axis=0),
        dtype=tf.float32
    )

    @staticmethod
    def make_batch(batch_size, Ms_all, scramble_len=1, rng=None):
        """
        Create a batch of scrambled cubes by applying random commutators.

        Args:
            batch_size : number of cubes to generate
            Ms_all     : list or array of 55 transformation matrices (54×54)
            scramble_len : how many random commutators to apply
            rng         : np.random.Generator for reproducibility
        """
        if rng is None:
            rng = np.random.default_rng()

        batch = []
        for _ in range(batch_size):
            s = RubiksState.S_SOLVED
            for _ in range(scramble_len):
                idx = int(rng.integers(1, Ms_all.shape[0]))  # skip identity
                s = tf.matmul(Ms_all[idx], s)
            batch.append(s)
        return tf.stack(batch, axis=0)
