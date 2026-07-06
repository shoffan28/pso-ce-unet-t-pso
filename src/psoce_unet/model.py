"""U-Net model definition."""
from __future__ import annotations

from typing import Sequence

from tensorflow.keras import Model
from tensorflow.keras.layers import (
    BatchNormalization,
    Concatenate,
    Conv2D,
    Conv2DTranspose,
    Dropout,
    Input,
    MaxPooling2D,
)


def conv_block(inputs, filters: int, use_batchnorm: bool = True):
    x = Conv2D(filters, 3, padding="same", activation="relu")(inputs)
    if use_batchnorm:
        x = BatchNormalization()(x)
    x = Conv2D(filters, 3, padding="same", activation="relu")(x)
    if use_batchnorm:
        x = BatchNormalization()(x)
    return x


def encoder_block(inputs, filters: int, use_batchnorm: bool = True):
    skip = conv_block(inputs, filters, use_batchnorm=use_batchnorm)
    pooled = MaxPooling2D((2, 2))(skip)
    return skip, pooled


def decoder_block(inputs, skip, filters: int, use_batchnorm: bool = True):
    x = Conv2DTranspose(filters, 2, strides=2, padding="same")(inputs)
    x = Concatenate()([x, skip])
    return conv_block(x, filters, use_batchnorm=use_batchnorm)


def build_unet(
    input_shape: tuple[int, int, int] = (256, 256, 3),
    dropout_rate: float = 0.15,
    filters: Sequence[int] = (64, 128, 256, 512),
    bottleneck_filters: int = 1024,
    use_batchnorm: bool = True,
) -> Model:
    """Build a 2D U-Net with dropout in the bottleneck."""
    inputs = Input(input_shape)

    s1, p1 = encoder_block(inputs, filters[0], use_batchnorm=use_batchnorm)
    s2, p2 = encoder_block(p1, filters[1], use_batchnorm=use_batchnorm)
    s3, p3 = encoder_block(p2, filters[2], use_batchnorm=use_batchnorm)
    s4, p4 = encoder_block(p3, filters[3], use_batchnorm=use_batchnorm)

    b = Conv2D(bottleneck_filters, 3, padding="same", activation="relu")(p4)
    b = Dropout(dropout_rate)(b)
    b = Conv2D(bottleneck_filters, 3, padding="same", activation="relu")(b)

    d1 = decoder_block(b, s4, filters[3], use_batchnorm=use_batchnorm)
    d2 = decoder_block(d1, s3, filters[2], use_batchnorm=use_batchnorm)
    d3 = decoder_block(d2, s2, filters[1], use_batchnorm=use_batchnorm)
    d4 = decoder_block(d3, s1, filters[0], use_batchnorm=use_batchnorm)

    outputs = Conv2D(1, 1, padding="same", activation="sigmoid")(d4)
    return Model(inputs=inputs, outputs=outputs, name="UNet")
