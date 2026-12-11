"""
Regularized multi-branch motion-focused temporal neural network for Signia LSC.
100% TFLITE_BUILTINS compatible (FP16 + XNNPACK), < 2 MB, < 5 ms mobile CPU latency.
Modular backbone outputs frame-level embeddings [B, T, d_model] ready for future CTC decoding.
"""

from __future__ import annotations

import math
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from features import (
    DYNAMICS_DIM,
    FACE_DIM,
    FACE_OFFSET,
    FEATURE_DIM,
    HAND_DIM,
    LEFT_HAND_OFFSET,
    MASKS_DIM,
    MASKS_OFFSET,
    POSE_DIM,
    POSE_OFFSET,
    RELATIONS_DIM,
    RELATIONS_OFFSET,
    RIGHT_HAND_OFFSET,
    SEQUENCE_LENGTH,
)


class FeatureSlice(layers.Layer):
    """Slices feature dimension [start:end] using pure TFLite-builtin STRIDED_SLICE."""

    def __init__(self, start: int, end: int, **kwargs):
        super().__init__(**kwargs)
        self.start = start
        self.end = end

    def call(self, inputs):
        return inputs[:, :, self.start : self.end]

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"start": self.start, "end": self.end})
        return cfg


class SinusoidalPositionalEncoding(layers.Layer):
    """Static sinusoidal positional encoding added to [B, T, D] sequence tensors."""

    def __init__(self, seq_len: int, d_model: int, **kwargs):
        super().__init__(**kwargs)
        self.seq_len = seq_len
        self.d_model = d_model
        pe = np.zeros((1, seq_len, d_model), dtype=np.float32)
        position = np.arange(seq_len)[:, np.newaxis]
        div_term = np.exp(np.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe[0, :, 0::2] = np.sin(position * div_term)
        pe[0, :, 1::2] = np.cos(position * div_term)
        self._pe = tf.constant(pe, dtype=tf.float32)

    def call(self, inputs):
        return inputs + self._pe

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"seq_len": self.seq_len, "d_model": self.d_model})
        return cfg


class AttentionPooling1D(layers.Layer):
    """Learnable temporal attention pooling over [B, T, D] -> [B, D]."""

    def __init__(self, hidden_dim: int = 64, **kwargs):
        super().__init__(**kwargs)
        self.hidden_dim = hidden_dim
        self.proj = layers.Dense(hidden_dim, activation="tanh")
        self.score = layers.Dense(1, use_bias=False)

    def call(self, inputs):
        logits = self.score(self.proj(inputs))  # [B, T, 1]
        weights = tf.nn.softmax(logits, axis=1)
        return tf.reduce_sum(inputs * weights, axis=1)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"hidden_dim": self.hidden_dim})
        return cfg


class CosineClassifier(layers.Layer):
    """
    L2-normalized cosine-similarity classifier with learnable temperature scale.
    Forces compact, angularly well-separated class clusters (ArcFace-style) using
    100% pure TFLITE_BUILTINS ops (L2 norm + matmul + scale + softmax).
    """

    def __init__(self, num_classes: int, init_scale: float = 16.0, **kwargs):
        super().__init__(**kwargs)
        self.num_classes = num_classes
        self.init_scale = init_scale

    def build(self, input_shape):
        in_dim = int(input_shape[-1])
        self.w = self.add_weight(
            name="class_prototypes",
            shape=(in_dim, self.num_classes),
            initializer="glorot_uniform",
            trainable=True,
        )
        self.scale = self.add_weight(
            name="logit_scale",
            shape=(),
            initializer=keras.initializers.Constant(self.init_scale),
            trainable=True,
        )

    def call(self, inputs):
        x_norm = tf.math.l2_normalize(inputs, axis=-1, epsilon=1e-6)
        w_norm = tf.math.l2_normalize(self.w, axis=0, epsilon=1e-6)
        logits = tf.matmul(x_norm, w_norm) * tf.clip_by_value(self.scale, 6.0, 28.0)
        return tf.nn.softmax(logits, axis=-1)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"num_classes": self.num_classes, "init_scale": self.init_scale})
        return cfg


def _regional_branch(x, units: int, dropout: float, name: str, gate=None):
    # Input normalization prevents any single coordinate scale from dominating
    h = layers.LayerNormalization(epsilon=1e-5, name=f"{name}_in_ln")(x)
    h = layers.Dense(units, use_bias=False, name=f"{name}_fc")(h)
    h = layers.LayerNormalization(epsilon=1e-5, name=f"{name}_ln")(h)
    h = layers.Activation("gelu", name=f"{name}_gelu")(h)
    h = layers.Dropout(dropout, name=f"{name}_drop")(h)
    if gate is not None:
        h = layers.Multiply(name=f"{name}_gate")([h, gate])
    return h


def _separable_tcn_block(x, d_model: int, kernel_size: int, dilation: int, dropout: float, name: str):
    h = layers.LayerNormalization(epsilon=1e-5, name=f"{name}_ln")(x)
    h = layers.SeparableConv1D(
        filters=d_model,
        kernel_size=kernel_size,
        dilation_rate=dilation,
        padding="same",
        use_bias=False,
        name=f"{name}_sepconv",
    )(h)
    h = layers.Activation("gelu", name=f"{name}_gelu")(h)
    h = layers.SpatialDropout1D(dropout, name=f"{name}_sdrop")(h)
    return layers.Add(name=f"{name}_res")([x, h])


def _transformer_block(x, d_model: int, num_heads: int, ffn_dim: int, dropout: float, name: str):
    h = layers.LayerNormalization(epsilon=1e-5, name=f"{name}_ln1")(x)
    attn = layers.MultiHeadAttention(
        num_heads=num_heads,
        key_dim=d_model // num_heads,
        dropout=dropout,
        name=f"{name}_mha",
    )(h, h)
    x = layers.Add(name=f"{name}_res1")([x, layers.Dropout(dropout)(attn)])

    h2 = layers.LayerNormalization(epsilon=1e-5, name=f"{name}_ln2")(x)
    h2 = layers.Dense(ffn_dim, activation="gelu", name=f"{name}_ffn1")(h2)
    h2 = layers.Dropout(dropout)(h2)
    h2 = layers.Dense(d_model, name=f"{name}_ffn2")(h2)
    return layers.Add(name=f"{name}_res2")([x, layers.Dropout(dropout)(h2)])


def build_signia_model(
    num_classes: int,
    seq_len: int = SEQUENCE_LENGTH,
    feature_dim: int = FEATURE_DIM,
    d_model: int = 160,
    dropout: float = 0.35,
    return_backbone_embeddings: bool = False,
) -> keras.Model:
    """Builds the regularized multi-branch temporal network for robust LSC recognition."""
    inp = keras.Input(shape=(seq_len, feature_dim), dtype="float32", name="holistic_seq")

    # Mild Gaussian noise only active during training for robustness to imperfect landmarks
    x = layers.GaussianNoise(0.03, name="train_noise")(inp)

    # Regional slices
    pose_x = FeatureSlice(POSE_OFFSET, POSE_OFFSET + POSE_DIM, name="slice_pose")(x)
    left_x = FeatureSlice(LEFT_HAND_OFFSET, LEFT_HAND_OFFSET + HAND_DIM, name="slice_left")(x)
    right_x = FeatureSlice(RIGHT_HAND_OFFSET, RIGHT_HAND_OFFSET + HAND_DIM, name="slice_right")(x)
    face_x = FeatureSlice(FACE_OFFSET, FACE_OFFSET + FACE_DIM, name="slice_face")(x)
    rel_x = FeatureSlice(RELATIONS_OFFSET, RELATIONS_OFFSET + RELATIONS_DIM, name="slice_rel")(x)
    dyn_mask_x = FeatureSlice(
        RELATIONS_OFFSET + RELATIONS_DIM,
        RELATIONS_OFFSET + RELATIONS_DIM + DYNAMICS_DIM + MASKS_DIM,
        name="slice_dyn_mask",
    )(x)

    # Explicit tracking gates from Block F (taken from clean input)
    gate_left = FeatureSlice(MASKS_OFFSET, MASKS_OFFSET + 1, name="gate_left")(inp)
    gate_right = FeatureSlice(MASKS_OFFSET + 1, MASKS_OFFSET + 2, name="gate_right")(inp)
    gate_face = FeatureSlice(MASKS_OFFSET + 2, MASKS_OFFSET + 3, name="gate_face")(inp)

    # Multi-branch regional encoders with dedicated motion/trajectory & relations branches
    b_pose = _regional_branch(pose_x, 32, dropout, "pose")
    b_left = _regional_branch(left_x, 48, dropout, "left_hand", gate=gate_left)
    b_right = _regional_branch(right_x, 48, dropout, "right_hand", gate=gate_right)
    b_face = _regional_branch(face_x, 32, dropout, "face_rnm", gate=gate_face)
    b_rel = _regional_branch(rel_x, 32, dropout, "relations")
    b_dyn = _regional_branch(dyn_mask_x, 64, dropout, "motion_dyn")

    fused = layers.Concatenate(axis=-1, name="regional_concat")(
        [b_pose, b_left, b_right, b_face, b_rel, b_dyn]
    )
    h = layers.Dense(d_model, use_bias=False, name="fusion_proj")(fused)
    h = layers.LayerNormalization(epsilon=1e-5, name="fusion_ln")(h)
    h = layers.Activation("gelu", name="fusion_gelu")(h)
    # Time-step dropout during training prevents relying on a single static keyframe
    h = layers.Dropout(0.15, noise_shape=(None, seq_len, 1), name="time_mask")(h)

    # Multi-scale Depthwise Separable TCN (k=3, 5, 7 with dilations 1, 2, 4)
    # Traces complete movement arcs, stops, reversals, and bounces
    h = _separable_tcn_block(h, d_model, kernel_size=3, dilation=1, dropout=dropout, name="tcn1")
    h = _separable_tcn_block(h, d_model, kernel_size=5, dilation=2, dropout=dropout, name="tcn2")
    h = _separable_tcn_block(h, d_model, kernel_size=5, dilation=4, dropout=dropout, name="tcn3")

    # Lightweight Temporal Transformer Encoder (2 layers, 4 heads)
    h = SinusoidalPositionalEncoding(seq_len, d_model, name="pos_enc")(h)
    h = _transformer_block(h, d_model, num_heads=4, ffn_dim=d_model * 2, dropout=dropout, name="tf1")
    h = _transformer_block(h, d_model, num_heads=4, ffn_dim=d_model * 2, dropout=dropout, name="tf2")
    backbone_out = layers.LayerNormalization(epsilon=1e-5, name="backbone_out")(h)

    if return_backbone_embeddings:
        return keras.Model(inputs=inp, outputs=backbone_out, name="signia_backbone_ctc_ready")

    # Combine Attention Pooling + Global Average Pooling for sharper class separation
    attn_pool = AttentionPooling1D(hidden_dim=64, name="attn_pool")(backbone_out)
    avg_pool = layers.GlobalAveragePooling1D(name="avg_pool")(backbone_out)
    pooled = layers.Concatenate(name="pool_concat")([attn_pool, avg_pool])
    pooled = layers.LayerNormalization(epsilon=1e-5, name="head_ln")(pooled)
    pooled = layers.Dropout(dropout, name="head_drop")(pooled)
    probs = CosineClassifier(num_classes=num_classes, init_scale=16.0, name="sign_probs")(pooled)

    return keras.Model(inputs=inp, outputs=probs, name="signia_lsc_classifier")
