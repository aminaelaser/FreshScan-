"""
FreshScan - Custom Multi-Output CNN (built from scratch)
Owner: Nayera

Team contract:
  Input      : RGB image, 160 x 160 x 3  (Eiad's pipeline already normalizes to [0,1])
  Output 1   : "fruit"      -> Softmax, 8 classes
  Output 2   : "freshness"  -> Softmax, 3 classes
Label order (from Aya's class_labels.csv):
  FRUIT_CLASSES     index 0..7 = Banana, Bittermelon, Cucumber, Eggplant, Orange, Papaya, Pineapple, Tomato
  FRESHNESS_CLASSES index 0..2 = Fresh, Semi-Fresh, Rotten
  (Note: CSV ids for fruit start at 1; the model uses 0-based indices = csv_id - 1.)
"""
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, losses

IMG_SIZE = 160
NUM_FRUITS = 8
NUM_FRESHNESS = 3

FRUIT_CLASSES = ["Banana", "Bittermelon", "Cucumber", "Eggplant",
                 "Orange", "Papaya", "Pineapple", "Tomato"]
FRESHNESS_CLASSES = ["Fresh", "Semi-Fresh", "Rotten"]


def conv_block(x, filters, name, dropout=0.0):
    """Conv -> BN -> ReLU -> Conv -> BN -> ReLU -> MaxPool (one 'Convolutional Block')."""
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"{name}_conv1")(x)
    x = layers.BatchNormalization(name=f"{name}_bn1")(x)
    x = layers.ReLU(name=f"{name}_relu1")(x)
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"{name}_conv2")(x)
    x = layers.BatchNormalization(name=f"{name}_bn2")(x)
    x = layers.ReLU(name=f"{name}_relu2")(x)
    x = layers.MaxPooling2D(2, name=f"{name}_pool")(x)
    if dropout > 0:
        x = layers.Dropout(dropout, name=f"{name}_drop")(x)
    return x


def build_model(img_size=IMG_SIZE, num_fruits=NUM_FRUITS, num_freshness=NUM_FRESHNESS):
    inputs = layers.Input(shape=(img_size, img_size, 3), name="image")

    # 4 convolutional blocks: 160 -> 80 -> 40 -> 20 -> 10
    x = conv_block(inputs, 32, "block1")
    x = conv_block(x, 64, "block2")
    x = conv_block(x, 128, "block3", dropout=0.1)
    x = conv_block(x, 256, "block4", dropout=0.1)

    x = layers.GlobalAveragePooling2D(name="gap")(x)
    shared = layers.Dense(128, activation="relu", name="shared_dense")(x)
    shared = layers.Dropout(0.3, name="shared_drop")(shared)

    # Head 1: fruit type
    f = layers.Dense(64, activation="relu", name="fruit_dense")(shared)
    fruit_out = layers.Dense(num_fruits, activation="softmax", name="fruit")(f)

    # Head 2: freshness
    s = layers.Dense(64, activation="relu", name="freshness_dense")(shared)
    freshness_out = layers.Dense(num_freshness, activation="softmax", name="freshness")(s)

    return models.Model(inputs, {"fruit": fruit_out, "freshness": freshness_out},
                        name="FreshScan_CNN")


def compile_model(model, lr=1e-3):
    model.compile(
        optimizer=optimizers.Adam(learning_rate=lr),
        loss={"fruit": losses.SparseCategoricalCrossentropy(),
              "freshness": losses.SparseCategoricalCrossentropy()},
        loss_weights={"fruit": 1.0, "freshness": 1.0},
        metrics={"fruit": ["accuracy"], "freshness": ["accuracy"]},
    )
    return model


def get_model(lr=1e-3):
    """Entry point for Merna's train.py:  model = get_model()
    Labels must be integer indices (sparse), as dict {"fruit": int, "freshness": int}.
    If Eiad's loader returns one-hot labels, switch to CategoricalCrossentropy."""
    return compile_model(build_model(), lr)


if __name__ == "__main__":
    import numpy as np
    m = get_model()
    m.summary()
    out = m.predict(np.random.rand(2, IMG_SIZE, IMG_SIZE, 3).astype("float32"), verbose=0)
    print({k: v.shape for k, v in out.items()})
