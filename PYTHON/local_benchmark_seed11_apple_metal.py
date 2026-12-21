# -*- coding: utf-8 -*-

import tensorflow as tf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import os
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import r2_score
import random
#from google.colab import drive

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, r2_score
from tensorflow.keras.models import Sequential
#from tensorflow.keras.layers import MLP, Dense, Input
from tensorflow.keras.optimizers import Adam
import math

#from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input, Flatten
from tensorflow.keras.layers import LSTM
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping, ModelCheckpoint

from IPython.display import display

# ============================================================
#  ✅ DEVICE
# ============================================================
#device = "/gpu:0" if tf.config.list_physical_devices('GPU') else "/cpu:0"
#print(f"✅ Using device: {device}")


# ============================================================
#  DEVICE ROUTING — APPLE SILICON / METAL
# ============================================================

import platform
import tensorflow as tf
import torch

# Allow TensorFlow to place operations automatically where possible.
tf.config.set_soft_device_placement(True)

TF_ACCELERATORS = tf.config.list_physical_devices("GPU")
METAL_AVAILABLE = len(TF_ACCELERATORS) > 0

# TensorFlow exposes Apple Metal through its GPU abstraction.
METAL_DEVICE = "/GPU:0" if METAL_AVAILABLE else "/CPU:0"
CPU_DEVICE = "/CPU:0"

# Compatibility alias for any untouched legacy code.
device = METAL_DEVICE

print("=" * 75)
print("APPLE SILICON DEVICE CONFIGURATION")
print("=" * 75)
print("Platform       :", platform.platform())
print("Machine        :", platform.machine())
print("TensorFlow     :", tf.__version__)
print("TF accelerators:", TF_ACCELERATORS)
print("Metal device   :", METAL_DEVICE)
print("CPU device     :", CPU_DEVICE)
print()
print("Model routing:")
print("  MLP   ->", METAL_DEVICE)
print("  LSTM  ->", CPU_DEVICE)
print("  GRU   ->", CPU_DEVICE)
print("  PINN  ->", METAL_DEVICE)
print("  TFKAN ->", METAL_DEVICE)
print("  MOE   ->", METAL_DEVICE)
print("  ARIMA / ETS / Prophet -> CPU")
print("=" * 75)


# ------------------------------------------------------------
# PyTorch
# ------------------------------------------------------------

if torch.backends.mps.is_available():
    TORCH_DEVICE = torch.device("mps")

    print("✅ PyTorch MPS available")
    print("   PyTorch device:", TORCH_DEVICE)

else:
    TORCH_DEVICE = torch.device("cpu")

    print("⚠️ PyTorch MPS unavailable")
    print("   PyTorch device:", TORCH_DEVICE)


# ------------------------------------------------------------
# System information
# ------------------------------------------------------------

print("\nSystem:")
print("   Platform:", platform.platform())
print("   Machine:", platform.machine())
print("   TensorFlow:", tf.__version__)
print("   PyTorch:", torch.__version__)

# ============================================================
#  ✅ DRIVE
# ============================================================
#drive.mount('/content/drive')


FILE_PATH_1 = "ECS-DATA/Used-data-2025-10-15-21_11_53.csv"
FILE_PATH_2 = "ECS-DATA/Used-data-2025-11-07-17_39_45.csv"
FILE_PATH_3 = "ECS-DATA/Used-data-2026-01-07-09_59_59-MOD.csv"
FILE_PATH_4 = "ECS-DATA/Used-data-2026-01-24-21_33_00.csv"
FILE_PATH_5 = "ECS-DATA/Used-data-2026-03-26_21_43_44.csv"
FILE_PATH_6 = "ECS-DATA/Used-data-2026-04-06_11_00_04.csv"
FILE_PATH_7 = "ECS-DATA/Used-data-2026-05-18-22_35_49.csv"
FILE_PATH_8 = "ECS-DATA/Used-data-2026-07-23-20_43_01.csv"
FILE_PATH_9 = "ECS-DATA/Used-data-2026-09-28 21_45_55.csv"

# ============================================================
#  ✅ CONFIG
# ============================================================


TARGET_COLUMN = "Value"
BEST_WINDOW_MLP = 24
BEST_WINDOW_LSTM = 24
BEST_WINDOW_GRU = 24
BEST_WINDOW_PINN = BEST_WINDOW_LSTM
BEST_WINDOW_TFKAN = 24
WINDOW_ARIMA = 24
EPOCHS = 200
EPOCHS_MLP = EPOCHS
EPOCHS_LSTM = EPOCHS
EPOCHS_GRU = EPOCHS
EPOCHS_PINN = EPOCHS
EPOCHS_TFKAN = EPOCHS
BATCH_SIZE = 64
BATCH_SIZE_MLP = BATCH_SIZE
BATCH_SIZE_LSTM = BATCH_SIZE
BATCH_SIZE_GRU = BATCH_SIZE
BATCH_SIZE_PINN = BATCH_SIZE
BATCH_SIZE_TFKAN = BATCH_SIZE
FORECAST_DAYS = 360


# ============================================================
# TFKAN CONFIGURATION
# ============================================================
D_MODEL_TFKAN = 128
LEARNING_RATE_TFKAN = 1e-4

"""#  CONFIG"""

# ============================================================
#  ✅ LOAD DATA & DETECT TIME FREQUENCY
# ============================================================
#df = pd.read_csv(FILE_PATH)
#df.columns = df.columns.str.strip()

df1 = pd.read_csv(FILE_PATH_1)
df2 = pd.read_csv(FILE_PATH_2)
df3 = pd.read_csv(FILE_PATH_3)
df4 = pd.read_csv(FILE_PATH_4)
df5 = pd.read_csv(FILE_PATH_5)
df6 = pd.read_csv(FILE_PATH_6)
df7 = pd.read_csv(FILE_PATH_7)
df8 = pd.read_csv(FILE_PATH_8)
df9 = pd.read_csv(FILE_PATH_9)

# padroniza nomes
df1.columns = df1.columns.str.strip()
df2.columns = df2.columns.str.strip()
df3.columns = df3.columns.str.strip()
df4.columns = df4.columns.str.strip()
df5.columns = df5.columns.str.strip()
df6.columns = df6.columns.str.strip()
df7.columns = df7.columns.str.strip()
df8.columns = df8.columns.str.strip()
df9.columns = df9.columns.str.strip()

'''

# concatena
df = pd.concat([df1, df2, df3, df4, df5, df6, df7, df8, df9], ignore_index=True)
#df = pd.concat([df1,df2], ignore_index=True)

df = df.sort_values("Time").reset_index(drop=True)

# Try to detect if there is a time column
if "Time" in df.columns:
    df["Time"] = pd.to_datetime(df["Time"], errors="coerce")
    df = df.dropna(subset=["Time"])
    interval = df["Time"].diff().median()
    print(f"⏱️ Detected sampling interval: {interval}")
else:
    interval = pd.Timedelta(hours=1)  # fallback assumption
    print("⚠️ No 'Time' column detected — assuming hourly data.")

# Determine if hourly or daily
if interval <= pd.Timedelta(hours=1, minutes=5):
    time_unit = "hour"
    steps_per_day = 24
elif interval <= pd.Timedelta(hours=25):
    time_unit = "day"
    steps_per_day = 1
else:
    time_unit = "unknown"
    steps_per_day = 1
print(f"📏 Detected granularity: {time_unit}-level data")

# Convert logical forecast in days → actual forecast steps
FORECAST_STEPS = FORECAST_DAYS * steps_per_day
print(f"🔮 Forecast horizon: {FORECAST_DAYS} days = {FORECAST_STEPS} {time_unit}s\n")
'''

"""#CONCATENATE DATASETS"""

# ============================================================
# CONCATENATE DATASETS
# ============================================================

df = pd.concat(
    [
        df1,
        df2,
        df3,
        df4,
        df5,
        df6,
        df7,
        df8,
        df9
    ],
    ignore_index=True
)


# ============================================================
# TIME COLUMN — CLEANING AND VALIDATION
# ============================================================

if "Time" in df.columns:

    # --------------------------------------------------------
    # Convert timestamp BEFORE sorting
    # --------------------------------------------------------

    df["Time"] = pd.to_datetime(
        df["Time"],
        errors="coerce"
    )

    # Remove invalid timestamps
    n_invalid_time = int(
        df["Time"].isna().sum()
    )

    if n_invalid_time > 0:

        print(
            f"⚠️ Removing {n_invalid_time} rows "
            "with invalid timestamps."
        )

        df = df.dropna(
            subset=["Time"]
        )


    # --------------------------------------------------------
    # Sort chronologically
    # --------------------------------------------------------

    df = (
        df
        .sort_values("Time")
        .reset_index(drop=True)
    )


    # ========================================================
    # DUPLICATE TIMESTAMP DIAGNOSTICS
    # ========================================================

    duplicate_mask = (
        df["Time"]
        .duplicated(
            keep=False
        )
    )

    n_duplicate_rows = int(
        duplicate_mask.sum()
    )

    n_extra_duplicates = int(
        df["Time"]
        .duplicated()
        .sum()
    )

    n_duplicate_timestamps = int(
        df.loc[
            duplicate_mask,
            "Time"
        ]
        .nunique()
    )


    print(
        "🔎 Duplicate timestamp diagnostics:"
    )

    print(
        f"   Rows involved in duplicates: "
        f"{n_duplicate_rows}"
    )

    print(
        f"   Distinct duplicated timestamps: "
        f"{n_duplicate_timestamps}"
    )

    print(
        f"   Extra duplicate observations: "
        f"{n_extra_duplicates}"
    )


    # --------------------------------------------------------
    # Optional diagnostic display
    # --------------------------------------------------------

    if n_duplicate_rows > 0:

        duplicate_rows = (
            df.loc[
                duplicate_mask
            ]
            .sort_values("Time")
        )

        display(
            duplicate_rows
        )


    # ========================================================
    # REMOVE DUPLICATE TIMESTAMPS
    #
    # Storage utilization is a state variable.
    # For repeated measurements at exactly the same timestamp,
    # retain the last available observation.
    # ========================================================

    if n_extra_duplicates > 0:

        print(
            f"⚠️ Removing {n_extra_duplicates} duplicate "
            "timestamp observations (keeping last)."
        )

        df = (
            df
            .drop_duplicates(
                subset="Time",
                keep="last"
            )
            .sort_values("Time")
            .reset_index(drop=True)
        )


    # ========================================================
    # FINAL TIMESTAMP VALIDATION
    # ========================================================

    if df["Time"].duplicated().any():

        raise RuntimeError(
            "Duplicate timestamps remain after cleaning."
        )


    if not df["Time"].is_monotonic_increasing:

        raise RuntimeError(
            "Timestamps are not chronologically ordered."
        )


    # --------------------------------------------------------
    # Preserve the ORIGINAL clean temporal coordinate.
    #
    # Prophet will use this variable later instead of trying
    # to reconstruct timestamps.
    # --------------------------------------------------------

    ORIGINAL_DATETIME_INDEX = (
        pd.DatetimeIndex(
            df["Time"].copy()
        )
    )


    # ========================================================
    # DETECT SAMPLING INTERVAL
    # ========================================================

    time_deltas = (
        df["Time"]
        .diff()
        .dropna()
    )


    if len(time_deltas) == 0:

        raise RuntimeError(
            "Not enough timestamps to determine "
            "the sampling interval."
        )


    interval = (
        time_deltas.median()
    )


    print(
        f"⏱️ Detected sampling interval: "
        f"{interval}"
    )


    # --------------------------------------------------------
    # Additional regularity diagnostic
    # --------------------------------------------------------

    irregular_intervals = int(
        (
            time_deltas
            != interval
        ).sum()
    )


    print(
        f"📊 Intervals different from median: "
        f"{irregular_intervals}"
    )


else:

    # --------------------------------------------------------
    # Fallback when no timestamp column exists
    # --------------------------------------------------------

    interval = pd.Timedelta(
        hours=1
    )

    ORIGINAL_DATETIME_INDEX = None

    print(
        "⚠️ No 'Time' column detected — "
        "assuming hourly data."
    )


# ============================================================
# DETERMINE TEMPORAL GRANULARITY
# ============================================================

if interval <= pd.Timedelta(
    hours=1,
    minutes=5
):

    time_unit = "hour"
    steps_per_day = 24


elif interval <= pd.Timedelta(
    hours=25
):

    time_unit = "day"
    steps_per_day = 1


else:

    time_unit = "unknown"
    steps_per_day = 1


print(
    f"📏 Detected granularity: "
    f"{time_unit}-level data"
)


# ============================================================
# FORECAST HORIZON
# ============================================================

FORECAST_STEPS = (
    FORECAST_DAYS
    * steps_per_day
)


print(
    f"🔮 Forecast horizon: "
    f"{FORECAST_DAYS} days = "
    f"{FORECAST_STEPS} {time_unit}s\n"
)


# ============================================================
# FINAL DATASET DIAGNOSTICS
# ============================================================

print(
    f"Final dataset observations: "
    f"{len(df)}"
)


if (
    "Time" in df.columns
    and
    ORIGINAL_DATETIME_INDEX is not None
):

    print(
        f"First timestamp: "
        f"{ORIGINAL_DATETIME_INDEX[0]}"
    )

    print(
        f"Last timestamp: "
        f"{ORIGINAL_DATETIME_INDEX[-1]}"
    )

    print(
        "Remaining duplicate timestamps:",
        int(
            ORIGINAL_DATETIME_INDEX
            .duplicated()
            .sum()
        )
    )

"""#DIFFERENCING & NORMALIZATION"""

# ============================================================
#  ✅ DIFFERENCING & NORMALIZATION
# ============================================================
series = df[TARGET_COLUMN].astype(float).values

# Diferenciação
diff_series = np.diff(series).reshape(-1, 1)

# Tamanho do treino (ex: 80%)
train_size = int(len(diff_series) * 0.8)

diff_train = diff_series[:train_size]
diff_test   = diff_series[train_size:]

#Ajustar o scaler somente no treino
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler(feature_range=(-1, 1))
scaler.fit(diff_train)     # ✅ correto

#Normalizar treino e validação separadamente
diff_train_norm = scaler.transform(diff_train)
diff_test_norm   = scaler.transform(diff_test)

diff_norm = diff_train_norm   # <-- cria o nome que sua função espera

#Recriar janelas (sliding window)
def create_windows(data, window):
    X, y = [], []
    for i in range(len(data) - window):
        X.append(data[i:i+window, 0])
        y.append(data[i+window, 0])
    return np.array(X), np.array(y)

X_train_mlp, y_train_mlp = create_windows(diff_train_norm, BEST_WINDOW_MLP)
X_test_mlp,   y_test_mlp  = create_windows(diff_test_norm, BEST_WINDOW_MLP)

X_train_lstm, y_train_lstm = create_windows(diff_train_norm, BEST_WINDOW_LSTM)
X_test_lstm,   y_test_lstm   = create_windows(diff_test_norm, BEST_WINDOW_LSTM)

X_train_gru, y_train_gru = create_windows(diff_train_norm, BEST_WINDOW_GRU)
X_test_gru,   y_test_gru   = create_windows(diff_test_norm, BEST_WINDOW_GRU)


print("series:", series.shape)
print("diff_norm:", diff_norm.shape)
print("diff_train_norm:", diff_train_norm.shape)
print("diff_test_norm:", diff_test_norm.shape)
print("window MLP:", BEST_WINDOW_MLP)
print("window_LSTM:", BEST_WINDOW_LSTM)
print("window_GRU:", BEST_WINDOW_GRU)

"""#PLOT DATA"""

# ============================================================
#  ✅ PLOT DATA
# ============================================================
TO_TB = 1e12   # TB decimal (use 1024**4 se quiser TiB)

y_tb = df[TARGET_COLUMN].values / TO_TB


# ============================================================
#  ✅ PLOT DATA
# ============================================================

# ============================================================
plt.figure(figsize=(12, 5))
if "Time" in df.columns:
    plt.plot(df["Time"], y_tb, label="Uso (TB)")
    plt.xlabel("Tempo")
else:
    plt.plot(y_tb, label="Uso (TB)")
    plt.xlabel("Índice")

plt.ylabel("Storage (TB)")
plt.title("Histórico de uso do storage (TB)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


plt.figure(figsize=(12, 5))
if "Time" in df.columns:
    plt.plot(df["Time"], y_tb, label="Use (TB)")
    plt.xlabel("Time")
else:
    plt.plot(y_tb, label="Use (TB)")
    plt.xlabel("Índice")

plt.ylabel("Storage (TB)")
plt.title("Historical storage use (TB)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

"""#MODEL MLP"""

# ============================================================
#  ✅ MODEL MLP
# ============================================================
def build_mlp(window):
    model = Sequential([
        Input(shape=(window, 1)),   # mesma forma usada no LSTM
        Flatten(),                  # achata (window, 1) -> (window,)
        Dense(128, activation='relu'),
        Dense(64, activation='relu'),
        Dense(1, activation='linear') # saída escalar
    ])
    optimizer = Adam(learning_rate=1e-4, clipnorm=1.0)
    model.compile(optimizer=optimizer, loss='mse')
    return model

"""# MODEL LSTM"""

# ============================================================
#  ✅ MODEL LSTM
# ============================================================
from tensorflow.keras.layers import LSTM
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping, ModelCheckpoint
'''
callbacks = [
    ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=15,
        min_lr=1e-7, verbose=1
    ),
    #EarlyStopping(
    #    monitor="val_loss", patience=20,
    #    restore_best_weights=True, verbose=1
    #),
    ModelCheckpoint(
        "best_lstm_residual.keras", monitor="val_loss",
        save_best_only=True, verbose=0
    )
]'''
def build_lstm(window):
    model = Sequential([
        Input(shape=(window, 1)),
        #LSTM(128, activation='tanh', return_sequences=True),
        LSTM(64, activation='relu', return_sequences=True, use_cudnn=False),
        LSTM(32, activation='relu', return_sequences=False, use_cudnn=False),
        Dense(32, activation='relu'),
        Dense(1, activation='linear')
    ])
    optimizer = Adam(learning_rate=1e-4, clipnorm=1.0)
    model.compile(optimizer=optimizer, loss='mse')
    return model

"""#  MODEL GRU"""

# ============================================================
#  ✅ MODEL GRU
# ============================================================

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense, Input, Dropout, LayerNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.regularizers import l2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense, Input, Dropout, LayerNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.regularizers import l2
from tensorflow.keras.models import Model


callbacks = [
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.3,
        patience=10,
        min_lr=1e-5,
        verbose=1
    ),
    EarlyStopping(
        monitor="val_loss",
        patience=25,
        restore_best_weights=True,
        verbose=1
    ),
    ModelCheckpoint(
        "best_gru.keras",
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    )
]
def build_gru(window):
    inputs = Input(shape=(window, 1))

    # GRU mais forte na primeira camada
    x = GRU(
        128,
        activation='tanh',
        return_sequences=True,
        use_cudnn=False,
        #recurrent_dropout=0.2
    )(inputs)
    x = LayerNormalization()(x)

    # Segunda GRU resumindo a sequência
    x = GRU(
        64,
        activation='tanh',
        return_sequences=False,
        use_cudnn=False,
        #recurrent_dropout=0.2
    )(x)
    x = LayerNormalization()(x)

    # Bloco denso final
    x = Dense(32, activation='tanh', kernel_regularizer=l2(1e-5))(x)
    #x = Dropout(0.2)(x)

    outputs = Dense(1, activation='linear')(x)

    model = Model(inputs, outputs)

    optimizer = Adam(learning_rate=1e-3, clipnorm=1.0)
    model.compile(optimizer=optimizer, loss='mse')
    return model

"""# MODEL PINN"""

# ============================================================
# PINN — PINNSeq
# ============================================================

import math

from tensorflow.keras.layers import (
    LSTM,
    Dropout,
    TimeDistributed,
    Dense,
    Input
)

# ------------------------------------------------------------
# PINN configuration
# ------------------------------------------------------------

BEST_WINDOW_PINN = 24

T_PINN = 24

OMEGA_PINN = (
    2.0
    * math.pi
    / T_PINN
)

LAMBDA_PHYS_PINN = 1e-3

DT_PINN = 1.0


# ------------------------------------------------------------
# LSTM sequence model for PINN
# ------------------------------------------------------------

def build_lstm_pinn_seq(
    window
):

    model = Sequential([

        Input(
            shape=(
                window,
                1
            )
        ),

        LSTM(
            64,
            activation="tanh",
            return_sequences=True
        ),

        Dropout(
            0.1
        ),

        LSTM(
            32,
            activation="tanh",
            return_sequences=True
        ),

        TimeDistributed(
            Dense(
                32,
                activation="relu"
            )
        ),

        TimeDistributed(
            Dense(
                1,
                activation="linear"
            )
        )
    ])

    return model


# ------------------------------------------------------------
# PINN-style wrapper
# ------------------------------------------------------------

class PINNSeq(tf.keras.Model):

    def __init__(
        self,
        net,
        omega,
        lambda_phys=1e-3,
        dt=1.0,
        **kwargs
    ):

        super().__init__(
            **kwargs
        )

        self.net = net

        self.omega = tf.constant(
            omega,
            dtype=tf.float32
        )

        self.lambda_phys = tf.constant(
            lambda_phys,
            dtype=tf.float32
        )

        self.dt = tf.constant(
            dt,
            dtype=tf.float32
        )

        self.loss_tracker = (
            tf.keras.metrics.Mean(
                name="loss"
            )
        )

        self.data_tracker = (
            tf.keras.metrics.Mean(
                name="data_loss"
            )
        )

        self.phys_tracker = (
            tf.keras.metrics.Mean(
                name="phys_loss"
            )
        )


    @property
    def metrics(self):

        return [
            self.loss_tracker,
            self.data_tracker,
            self.phys_tracker
        ]


    def call(
        self,
        x,
        training=False
    ):

        return self.net(
            x,
            training=training
        )


    def _d2_dt2(
        self,
        u
    ):

        u_tm1 = u[
            :,
            :-2,
            :
        ]

        u_t = u[
            :,
            1:-1,
            :
        ]

        u_tp1 = u[
            :,
            2:,
            :
        ]

        return (
            u_tp1
            - 2.0 * u_t
            + u_tm1
        ) / (
            self.dt ** 2
        )


    def train_step(
        self,
        data
    ):

        x, y_true = data

        with tf.GradientTape() as tape:

            y_pred_seq = self(
                x,
                training=True
            )

            y_last = y_pred_seq[
                :,
                -1,
                :
            ]

            data_loss = (
                tf.reduce_mean(
                    tf.square(
                        y_true
                        - y_last
                    )
                )
            )

            u_mid = y_pred_seq[
                :,
                1:-1,
                :
            ]

            u_dd = self._d2_dt2(
                y_pred_seq
            )

            resid = (
                u_dd
                + (
                    self.omega ** 2
                )
                * u_mid
            )

            phys_loss = (
                tf.reduce_mean(
                    tf.square(
                        resid
                    )
                )
            )

            loss = (
                data_loss
                + self.lambda_phys
                * phys_loss
            )


        grads = tape.gradient(
            loss,
            self.trainable_variables
        )

        self.optimizer.apply_gradients(
            zip(
                grads,
                self.trainable_variables
            )
        )

        self.loss_tracker.update_state(
            loss
        )

        self.data_tracker.update_state(
            data_loss
        )

        self.phys_tracker.update_state(
            phys_loss
        )

        return {
            m.name:
                m.result()
            for m
            in self.metrics
        }


    def test_step(
        self,
        data
    ):

        x, y_true = data

        y_pred_seq = self(
            x,
            training=False
        )

        y_last = y_pred_seq[
            :,
            -1,
            :
        ]

        data_loss = (
            tf.reduce_mean(
                tf.square(
                    y_true
                    - y_last
                )
            )
        )

        u_mid = y_pred_seq[
            :,
            1:-1,
            :
        ]

        u_dd = self._d2_dt2(
            y_pred_seq
        )

        resid = (
            u_dd
            + (
                self.omega ** 2
            )
            * u_mid
        )

        phys_loss = (
            tf.reduce_mean(
                tf.square(
                    resid
                )
            )
        )

        loss = (
            data_loss
            + self.lambda_phys
            * phys_loss
        )

        self.loss_tracker.update_state(
            loss
        )

        self.data_tracker.update_state(
            data_loss
        )

        self.phys_tracker.update_state(
            phys_loss
        )

        return {
            m.name:
                m.result()
            for m
            in self.metrics
        }


# ------------------------------------------------------------
# Build complete PINN
# ------------------------------------------------------------

def build_pinn(
    window
):

    net = build_lstm_pinn_seq(
        window
    )

    model = PINNSeq(

        net=net,

        omega=
            OMEGA_PINN,

        lambda_phys=
            LAMBDA_PHYS_PINN,

        dt=
            DT_PINN
    )

    optimizer = Adam(
        learning_rate=1e-4,
        clipnorm=1.0
    )

    model.compile(
        optimizer=optimizer
    )

    return model


# ------------------------------------------------------------
# PINN callbacks
# ------------------------------------------------------------

def criar_callbacks_pinn_robustez():

    reduce_lr = ReduceLROnPlateau(

        monitor="val_loss",

        factor=0.5,

        patience=15,

        min_lr=1e-7,

        verbose=0
    )

    early_stop = EarlyStopping(

        monitor="val_loss",

        patience=30,

        restore_best_weights=True,

        verbose=0
    )

    return [
        reduce_lr,
        early_stop
    ]

"""#MODEL TFKAN 4"""

# ============================================================
# TFKAN — B-SPLINE KAN — STABLE DOMAIN-SAFE BENCHMARK VERSION
#
# Benchmark-oriented corrections:
#
#   1. KAN spline domain = [-1, 1]
#   2. Input values are CLIPPED to [-1,1], not transformed
#      with tanh. Valid Min-Max-scaled values are preserved.
#   3. FFT real/imag are bounded before entering frequency KAN.
#   4. Fusion representation is normalized + bounded before
#      entering the final predictor KAN.
#   5. FINAL prediction is LINEAR / UNBOUNDED.
#      This preserves extrapolation beyond the training
#      Min-Max target range.
#   6. Adam gradient clipping: clipnorm=1.0.
#   7. MSE loss for consistency with benchmark models.
#   8. EarlyStopping + ReduceLROnPlateau + TerminateOnNaN.
#   9. B-spline basis sanity / partition-of-unity diagnostics.
#
# Preserved benchmark hyperparameters:
#   window       = 24
#   d_model      = 128
#   grid_size    = 2
#   spline_order = 1
#   lr           = 1e-4
#   batch        = 64
#   max epochs   = 200
#
# IMPORTANT:
#   This cell DEFINES the corrected TFKAN.
#   It does NOT train the robustness seeds.
# ============================================================


# ============================================================
# 0. IMPORTS
# ============================================================

import gc
import numpy as np
import tensorflow as tf
import keras

from keras import Model, Input
from keras.layers import (
    Dense,
    Reshape,
    LayerNormalization,
    Activation,
    Lambda
)
from keras.optimizers import Adam


# ============================================================
# 1. B-SPLINE KAN LAYER
# ============================================================

class KANLayer(keras.layers.Layer):

    def __init__(
        self,
        units,
        grid_size=2,
        spline_order=1,
        grid_range=(-1.0, 1.0),
        **kwargs
    ):
        super().__init__(**kwargs)

        self.units = int(units)
        self.grid_size = int(grid_size)
        self.spline_order = int(spline_order)

        self.grid_min = float(grid_range[0])
        self.grid_max = float(grid_range[1])

        if self.units < 1:
            raise ValueError(
                "units must be >= 1."
            )

        if self.grid_size < 1:
            raise ValueError(
                "grid_size must be >= 1."
            )

        if self.spline_order < 0:
            raise ValueError(
                "spline_order must be >= 0."
            )

        if self.grid_max <= self.grid_min:
            raise ValueError(
                "grid_range must satisfy max > min."
            )


    # ========================================================
    # BUILD
    # ========================================================

    def build(self, input_shape):

        if input_shape[-1] is None:
            raise ValueError(
                "The last input dimension of KANLayer "
                "must be known."
            )

        self.input_dim = int(
            input_shape[-1]
        )

        # ----------------------------------------------------
        # Base branch
        # ----------------------------------------------------

        self.base_kernel = self.add_weight(
            name="base_kernel",
            shape=(
                self.input_dim,
                self.units
            ),
            initializer="glorot_uniform",
            trainable=True
        )

        self.base_bias = self.add_weight(
            name="base_bias",
            shape=(
                self.units,
            ),
            initializer="zeros",
            trainable=True
        )

        # ----------------------------------------------------
        # B-spline grid
        # ----------------------------------------------------

        grid_step = (
            self.grid_max
            - self.grid_min
        ) / self.grid_size

        knot_start = (
            self.grid_min
            - self.spline_order
            * grid_step
        )

        knot_end = (
            self.grid_max
            + self.spline_order
            * grid_step
        )

        knots = np.arange(
            knot_start,
            knot_end
            + 0.5 * grid_step,
            grid_step,
            dtype=np.float32
        )

        self.n_knots = int(
            knots.shape[0]
        )

        self.n_basis = (
            self.n_knots
            - self.spline_order
            - 1
        )

        if self.n_basis <= 0:
            raise ValueError(
                "Invalid grid_size / "
                "spline_order combination."
            )

        self.knots = self.add_weight(
            name="knots",
            shape=(
                self.n_knots,
            ),
            initializer=(
                keras.initializers.Constant(
                    knots
                )
            ),
            trainable=False
        )

        # ----------------------------------------------------
        # Spline coefficients
        # ----------------------------------------------------

        self.spline_coeff = self.add_weight(
            name="spline_coefficients",
            shape=(
                self.input_dim,
                self.n_basis,
                self.units
            ),
            initializer=(
                keras.initializers.RandomNormal(
                    mean=0.0,
                    stddev=0.01
                )
            ),
            trainable=True
        )

        super().build(
            input_shape
        )


    # ========================================================
    # B-SPLINE BASIS
    # ========================================================

    def _bspline_basis(self, x):

        x = tf.cast(
            x,
            self.compute_dtype
        )

        knots = tf.cast(
            self.knots,
            x.dtype
        )

        x_expanded = tf.expand_dims(
            x,
            axis=-1
        )

        # ----------------------------------------------------
        # Degree-zero basis
        # ----------------------------------------------------

        basis = tf.cast(
            tf.logical_and(
                x_expanded
                >= knots[:-1],

                x_expanded
                < knots[1:]
            ),
            x.dtype
        )

        eps = tf.cast(
            tf.keras.backend.epsilon(),
            x.dtype
        )

        # ----------------------------------------------------
        # Cox-de Boor recursion
        # ----------------------------------------------------

        for degree in range(
            1,
            self.spline_order + 1
        ):

            n_basis_degree = (
                self.n_knots
                - degree
                - 1
            )

            left_basis = basis[
                ...,
                :n_basis_degree
            ]

            right_basis = basis[
                ...,
                1:n_basis_degree + 1
            ]

            t_i = knots[
                :n_basis_degree
            ]

            t_i_plus_k = knots[
                degree:
                degree + n_basis_degree
            ]

            t_i_plus_1 = knots[
                1:
                1 + n_basis_degree
            ]

            t_i_plus_k_plus_1 = knots[
                degree + 1:
                degree + 1 + n_basis_degree
            ]

            left_denominator = (
                t_i_plus_k
                - t_i
            )

            right_denominator = (
                t_i_plus_k_plus_1
                - t_i_plus_1
            )

            left_valid = (
                tf.abs(
                    left_denominator
                )
                > eps
            )

            right_valid = (
                tf.abs(
                    right_denominator
                )
                > eps
            )

            left_safe = tf.where(
                left_valid,
                left_denominator,
                tf.ones_like(
                    left_denominator
                )
            )

            right_safe = tf.where(
                right_valid,
                right_denominator,
                tf.ones_like(
                    right_denominator
                )
            )

            left_weight = (
                x_expanded
                - t_i
            ) / left_safe

            right_weight = (
                t_i_plus_k_plus_1
                - x_expanded
            ) / right_safe

            left_weight = tf.where(
                left_valid,
                left_weight,
                tf.zeros_like(
                    left_weight
                )
            )

            right_weight = tf.where(
                right_valid,
                right_weight,
                tf.zeros_like(
                    right_weight
                )
            )

            basis = (
                left_weight
                * left_basis
                +
                right_weight
                * right_basis
            )

        tf.debugging.assert_equal(
            tf.shape(basis)[-1],
            self.n_basis,
            message=(
                "B-spline basis dimension "
                "does not match coefficient dimension."
            )
        )

        return basis


    # ========================================================
    # FORWARD PASS
    # ========================================================

    def call(self, x):

        x = tf.cast(
            x,
            self.compute_dtype
        )

        # ----------------------------------------------------
        # Base branch
        # ----------------------------------------------------

        base = tf.linalg.matmul(
            tf.nn.silu(x),
            tf.cast(
                self.base_kernel,
                x.dtype
            )
        )

        base = (
            base
            +
            tf.cast(
                self.base_bias,
                x.dtype
            )
        )

        # ----------------------------------------------------
        # Spline branch
        # ----------------------------------------------------

        basis = self._bspline_basis(
            x
        )

        spline = tf.einsum(
            "...ib,ibu->...u",
            basis,
            tf.cast(
                self.spline_coeff,
                basis.dtype
            )
        )

        return (
            base
            + spline
        )


    def compute_output_shape(
        self,
        input_shape
    ):

        return (
            tuple(
                input_shape[:-1]
            )
            +
            (
                self.units,
            )
        )


    def get_config(self):

        config = super().get_config()

        config.update({
            "units":
                self.units,

            "grid_size":
                self.grid_size,

            "spline_order":
                self.spline_order,

            "grid_range":
                (
                    self.grid_min,
                    self.grid_max
                )
        })

        return config


# ============================================================
# 2. FREQUENCY-DOMAIN KAN BLOCK
# ============================================================

class FreqKANBlock(
    keras.layers.Layer
):

    def __init__(
        self,
        d_model,
        window,
        grid_size=2,
        spline_order=1,
        **kwargs
    ):

        super().__init__(
            **kwargs
        )

        self.d_model = int(
            d_model
        )

        self.window = int(
            window
        )

        self.grid_size = int(
            grid_size
        )

        self.spline_order = int(
            spline_order
        )


    def build(
        self,
        input_shape
    ):

        # ----------------------------------------------------
        # Normalization before FFT
        # ----------------------------------------------------

        self.pre_fft_norm = (
            LayerNormalization(
                axis=-1,
                epsilon=1e-6,
                name="pre_fft_norm"
            )
        )

        # ----------------------------------------------------
        # Shared KAN for real and imaginary coefficients
        # ----------------------------------------------------

        self.freq_kan = KANLayer(
            units=self.d_model,
            grid_size=self.grid_size,
            spline_order=self.spline_order,
            grid_range=(-1.0, 1.0),
            name="shared_frequency_kan"
        )

        super().build(
            input_shape
        )


    def call(
        self,
        freq_embed
    ):

        freq_embed = tf.cast(
            freq_embed,
            self.compute_dtype
        )

        # ====================================================
        # Normalize representation before FFT
        # ====================================================

        freq_embed = (
            self.pre_fft_norm(
                freq_embed
            )
        )

        # ====================================================
        # (B,L,d) -> (B,d,L)
        # ====================================================

        freq_t = tf.transpose(
            freq_embed,
            perm=[
                0,
                2,
                1
            ]
        )

        # ====================================================
        # FFT
        # ====================================================

        freq_fft = (
            tf.signal.rfft(
                freq_t
            )
        )

        # ====================================================
        # (B,d,F) -> (B,F,d)
        # ====================================================

        real = tf.transpose(
            tf.math.real(
                freq_fft
            ),
            perm=[
                0,
                2,
                1
            ]
        )

        imag = tf.transpose(
            tf.math.imag(
                freq_fft
            ),
            perm=[
                0,
                2,
                1
            ]
        )

        # ====================================================
        # DOMAIN PROTECTION
        #
        # FFT coefficients are not naturally restricted to
        # the KAN spline domain. Keep tanh here because these
        # tensors ENTER a KAN layer.
        # ====================================================

        real_bounded = tf.tanh(
            real
        )

        imag_bounded = tf.tanh(
            imag
        )

        # ====================================================
        # SHARED FREQUENCY KAN
        # ====================================================

        real_out = self.freq_kan(
            real_bounded
        )

        imag_out = self.freq_kan(
            imag_bounded
        )

        # ====================================================
        # Back to frequency layout
        # ====================================================

        real_out_t = tf.transpose(
            real_out,
            perm=[
                0,
                2,
                1
            ]
        )

        imag_out_t = tf.transpose(
            imag_out,
            perm=[
                0,
                2,
                1
            ]
        )

        z_complex = tf.complex(
            real_out_t,
            imag_out_t
        )

        # ====================================================
        # Inverse FFT
        # ====================================================

        freq_time_t = (
            tf.signal.irfft(
                z_complex,
                fft_length=[
                    self.window
                ]
            )
        )

        freq_time = tf.transpose(
            freq_time_t,
            perm=[
                0,
                2,
                1
            ]
        )

        return freq_time


    def compute_output_shape(
        self,
        input_shape
    ):

        return (
            input_shape[0],
            self.window,
            self.d_model
        )


    def get_config(self):

        config = (
            super().get_config()
        )

        config.update({
            "d_model":
                self.d_model,

            "window":
                self.window,

            "grid_size":
                self.grid_size,

            "spline_order":
                self.spline_order
        })

        return config


# ============================================================
# 3. TFKAN MODEL
# ============================================================

def build_tfkan(
    window,
    n_features=1,
    d_model=128,
    forecast_steps=1,
    learning_rate=1e-4,
    grid_size=2,
    spline_order=1
):

    # ========================================================
    # INPUT
    # ========================================================

    inputs = Input(
        shape=(
            window,
            n_features
        ),
        name="input_series"
    )

    # ========================================================
    # INPUT DOMAIN PROTECTION
    #
    # IMPORTANT:
    # Do NOT use tanh here.
    #
    # The original data are already Min-Max scaled to [-1,1].
    # tanh would transform legitimate values:
    #
    #       1.0 -> 0.7616
    #
    # Clipping preserves every valid observation and only
    # handles excursions outside the spline domain.
    # ========================================================

    bounded_inputs = Lambda(
        lambda x:
            tf.clip_by_value(
                x,
                -1.0,
                1.0
            ),
        name="input_domain_bound"
    )(inputs)

    # ========================================================
    # FREQUENCY EMBEDDING
    # ========================================================

    freq_embed = Dense(
        d_model,
        use_bias=False,
        name="freq_embedding"
    )(
        bounded_inputs
    )

    # ========================================================
    # FREQUENCY KAN
    # ========================================================

    freq_time = FreqKANBlock(
        d_model=d_model,
        window=window,
        grid_size=grid_size,
        spline_order=spline_order,
        name="freq_block"
    )(
        freq_embed
    )

    # ========================================================
    # TIME-DOMAIN KAN
    #
    # bounded_inputs is guaranteed to be inside [-1,1].
    # ========================================================

    time_out = KANLayer(
        units=d_model,
        grid_size=grid_size,
        spline_order=spline_order,
        grid_range=(-1.0, 1.0),
        name="time_kan"
    )(
        bounded_inputs
    )

    # ========================================================
    # FUSION
    # ========================================================

    H = (
        freq_time
        +
        time_out
        +
        freq_embed
    )

    # ========================================================
    # NORMALIZE + BOUND BEFORE PREDICTOR KAN
    #
    # The predictor KAN itself requires an input compatible
    # with its [-1,1] spline domain.
    # ========================================================

    H = LayerNormalization(
        axis=-1,
        epsilon=1e-6,
        name="fusion_norm"
    )(
        H
    )

    H = Activation(
        "tanh",
        name="fusion_bound"
    )(
        H
    )

    # ========================================================
    # FLATTEN
    # ========================================================

    H_flat = Reshape(
        (-1,),
        name="flatten_output"
    )(
        H
    )

    # ========================================================
    # FINAL PREDICTOR KAN
    #
    # IMPORTANT:
    #
    # The INPUT to this KAN is bounded.
    #
    # The OUTPUT does NOT need to be bounded because it does
    # not enter another spline layer.
    #
    # Keeping the final output linear permits transformed
    # validation/future differences to extrapolate outside
    # the Min-Max range observed in training.
    # ========================================================

    outputs = KANLayer(
        units=forecast_steps,
        grid_size=grid_size,
        spline_order=spline_order,
        grid_range=(-1.0, 1.0),
        name="pred_kan"
    )(
        H_flat
    )

    # ========================================================
    # MODEL
    # ========================================================

    model = Model(
        inputs=inputs,
        outputs=outputs,
        name="TFKAN"
    )

    # ========================================================
    # OPTIMIZER
    # ========================================================

    optimizer = Adam(
        learning_rate=learning_rate,
        clipnorm=1.0
    )

    # ========================================================
    # LOSS
    #
    # MSE retained for benchmark consistency.
    # ========================================================

    model.compile(
        optimizer=optimizer,
        loss="mse",
        metrics=[
            keras.metrics.MeanAbsoluteError(
                name="mae"
            )
        ]
    )

    return model


# ============================================================
# 4. CONFIGURATION
# ============================================================

BEST_WINDOW_TFKAN = 24

D_MODEL_TFKAN = 128

GRID_SIZE_TFKAN = 2

SPLINE_ORDER_TFKAN = 1

LEARNING_RATE_TFKAN = 1e-4

EPOCHS_TFKAN = 200

BATCH_SIZE_TFKAN = 64


# ============================================================
# 5. CALLBACK FACTORY
#
# IMPORTANT:
# A NEW callback set must be created for each seed.
# ============================================================

def make_tfkan_callbacks():

    return [

        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            mode="min",
            patience=20,
            min_delta=1e-6,
            restore_best_weights=True,
            verbose=0
        ),

        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            mode="min",
            factor=0.5,
            patience=7,
            min_lr=1e-6,
            verbose=0
        ),

        keras.callbacks.TerminateOnNaN()
    ]


# ============================================================
# 6. MODEL CONSTRUCTION TEST
# ============================================================

tf.keras.backend.clear_session()

gc.collect()


test_tfkan = build_tfkan(
    window=BEST_WINDOW_TFKAN,
    n_features=1,
    d_model=D_MODEL_TFKAN,
    forecast_steps=1,
    learning_rate=LEARNING_RATE_TFKAN,
    grid_size=GRID_SIZE_TFKAN,
    spline_order=SPLINE_ORDER_TFKAN
)


print(
    "\n"
    + "=" * 75
)

print(
    "TFKAN MODEL SUMMARY — "
    "STABLE BENCHMARK VERSION"
)

print(
    "=" * 75
)

test_tfkan.summary()


# ============================================================
# 7. FORWARD-PASS TEST
# ============================================================

x_dummy = tf.random.uniform(
    shape=(
        4,
        BEST_WINDOW_TFKAN,
        1
    ),
    minval=-1.0,
    maxval=1.0,
    dtype=tf.float32
)


y_dummy = test_tfkan(
    x_dummy,
    training=False
)


print(
    "\n"
    + "=" * 75
)

print(
    "FORWARD-PASS SANITY TEST"
)

print(
    "=" * 75
)

print(
    "Input shape:",
    x_dummy.shape
)

print(
    "Output shape:",
    y_dummy.shape
)

print(
    "Expected output shape:",
    (4, 1)
)

print(
    "Output min:",
    float(
        tf.reduce_min(
            y_dummy
        )
    )
)

print(
    "Output max:",
    float(
        tf.reduce_max(
            y_dummy
        )
    )
)

print(
    "All outputs finite:",
    bool(
        tf.reduce_all(
            tf.math.is_finite(
                y_dummy
            )
        )
    )
)

# ------------------------------------------------------------
# NOTE:
# Output is intentionally NOT required to remain in [-1,1].
# ------------------------------------------------------------

print(
    "Final output bounded:",
    "NO — linear/unbounded by design"
)


# ============================================================
# 8. KAN CONFIGURATION TEST
# ============================================================

time_kan_layer = (
    test_tfkan.get_layer(
        "time_kan"
    )
)

pred_kan_layer = (
    test_tfkan.get_layer(
        "pred_kan"
    )
)


print(
    "\n"
    + "=" * 75
)

print(
    "KAN CONFIGURATION"
)

print(
    "=" * 75
)

print(
    "Grid size:",
    time_kan_layer.grid_size
)

print(
    "Spline order:",
    time_kan_layer.spline_order
)

print(
    "Grid range:",
    (
        time_kan_layer.grid_min,
        time_kan_layer.grid_max
    )
)

print(
    "Number of knots:",
    time_kan_layer.n_knots
)

print(
    "Number of B-spline basis functions:",
    time_kan_layer.n_basis
)

print(
    "Predictor input dimension:",
    pred_kan_layer.input_dim
)


# ============================================================
# 9. B-SPLINE PARTITION-OF-UNITY TEST
# ============================================================

# Use values inside the actual KAN domain.
# Avoid exact endpoints for the numerical partition test.

x_basis_test = tf.reshape(
    tf.linspace(
        -0.999,
        0.999,
        201
    ),
    (
        201,
        1
    )
)


basis_test = (
    time_kan_layer._bspline_basis(
        x_basis_test
    )
)


basis_sum = tf.reduce_sum(
    basis_test,
    axis=-1
)


basis_sum_np = (
    basis_sum.numpy()
)


print(
    "\n"
    + "=" * 75
)

print(
    "B-SPLINE BASIS TEST"
)

print(
    "=" * 75
)

print(
    "Basis shape:",
    basis_test.shape
)

print(
    "Basis sum min:",
    float(
        np.min(
            basis_sum_np
        )
    )
)

print(
    "Basis sum max:",
    float(
        np.max(
            basis_sum_np
        )
    )
)

print(
    "Mean |sum(B)-1|:",
    float(
        np.mean(
            np.abs(
                basis_sum_np
                - 1.0
            )
        )
    )
)


# ============================================================
# 10. REAL DATA DOMAIN DIAGNOSTIC
# ============================================================

if "Xtr_tfkan" in globals():

    X_test_tfkan = np.asarray(
        Xtr_tfkan[
            :min(
                256,
                len(Xtr_tfkan)
            )
        ],
        dtype=np.float32
    )

    print(
        "\n"
        + "=" * 75
    )

    print(
        "TFKAN INPUT DOMAIN DIAGNOSTIC"
    )

    print(
        "=" * 75
    )

    print(
        "Input min:",
        float(
            np.min(
                X_test_tfkan
            )
        )
    )

    print(
        "Input max:",
        float(
            np.max(
                X_test_tfkan
            )
        )
    )

    print(
        "% outside [-1,1]:",
        float(
            100.0
            * np.mean(
                np.abs(
                    X_test_tfkan
                )
                > 1.0
            )
        )
    )

    clipped_test_tfkan = np.clip(
        X_test_tfkan,
        -1.0,
        1.0
    )

    print(
        "After clipping min:",
        float(
            np.min(
                clipped_test_tfkan
            )
        )
    )

    print(
        "After clipping max:",
        float(
            np.max(
                clipped_test_tfkan
            )
        )
    )


# ============================================================
# 11. TARGET DOMAIN DIAGNOSTIC
# ============================================================

print(
    "\n"
    + "=" * 75
)

print(
    "TFKAN TARGET DOMAIN DIAGNOSTIC"
)

print(
    "=" * 75
)


if "y_train_tfkan_robust" in globals():

    ytr_diag = np.asarray(
        y_train_tfkan_robust,
        dtype=float
    ).reshape(-1)

    print(
        "Training target min:",
        float(
            np.min(
                ytr_diag
            )
        )
    )

    print(
        "Training target max:",
        float(
            np.max(
                ytr_diag
            )
        )
    )

    print(
        "% training targets outside [-1,1]:",
        float(
            100.0
            * np.mean(
                np.abs(
                    ytr_diag
                )
                > 1.0
            )
        )
    )


if "y_test_tfkan_robust" in globals():

    yva_diag = np.asarray(
        y_test_tfkan_robust,
        dtype=float
    ).reshape(-1)

    print(
        "Validation target min:",
        float(
            np.min(
                yva_diag
            )
        )
    )

    print(
        "Validation target max:",
        float(
            np.max(
                yva_diag
            )
        )
    )

    print(
        "% validation targets outside [-1,1]:",
        float(
            100.0
            * np.mean(
                np.abs(
                    yva_diag
                )
                > 1.0
            )
        )
    )


# ============================================================
# 12. FFT DOMAIN DIAGNOSTIC
# ============================================================

if "Xtr_tfkan" in globals():

    diagnostic_input = np.asarray(
        Xtr_tfkan[
            :min(
                256,
                len(Xtr_tfkan)
            )
        ],
        dtype=np.float32
    )

    diagnostic_source = (
        "Xtr_tfkan"
    )

else:

    diagnostic_input = (
        x_dummy.numpy()
    )

    diagnostic_source = (
        "bounded dummy data"
    )


diagnostic_tensor = (
    tf.convert_to_tensor(
        diagnostic_input,
        dtype=tf.float32
    )
)


# ------------------------------------------------------------
# Apply EXACTLY the same input clipping used by the model.
# ------------------------------------------------------------

bounded_diagnostic = (
    tf.clip_by_value(
        diagnostic_tensor,
        -1.0,
        1.0
    )
)


freq_embedding_layer = (
    test_tfkan.get_layer(
        "freq_embedding"
    )
)


diagnostic_embed = (
    freq_embedding_layer(
        bounded_diagnostic
    )
)


freq_block = (
    test_tfkan.get_layer(
        "freq_block"
    )
)


# ------------------------------------------------------------
# Same normalization used inside FreqKANBlock.
# ------------------------------------------------------------

diagnostic_embed_norm = (
    freq_block.pre_fft_norm(
        diagnostic_embed
    )
)


diagnostic_freq_t = (
    tf.transpose(
        diagnostic_embed_norm,
        perm=[
            0,
            2,
            1
        ]
    )
)


diagnostic_fft = (
    tf.signal.rfft(
        diagnostic_freq_t
    )
)


diagnostic_real = (
    tf.math.real(
        diagnostic_fft
    )
)

diagnostic_imag = (
    tf.math.imag(
        diagnostic_fft
    )
)


real_np = (
    diagnostic_real.numpy()
)

imag_np = (
    diagnostic_imag.numpy()
)


real_outside = (
    100.0
    * np.mean(
        np.abs(
            real_np
        )
        > 1.0
    )
)


imag_outside = (
    100.0
    * np.mean(
        np.abs(
            imag_np
        )
        > 1.0
    )
)


print(
    "\n"
    + "=" * 75
)

print(
    "RAW FFT DOMAIN DIAGNOSTIC"
)

print(
    "=" * 75
)

print(
    "Diagnostic source:",
    diagnostic_source
)


print(
    "\nFFT real:"
)

print(
    f"  min              : "
    f"{real_np.min():.6f}"
)

print(
    f"  max              : "
    f"{real_np.max():.6f}"
)

print(
    f"  mean |x|         : "
    f"{np.mean(np.abs(real_np)):.6f}"
)

print(
    f"  outside [-1,1]   : "
    f"{real_outside:.2f}%"
)


print(
    "\nFFT imaginary:"
)

print(
    f"  min              : "
    f"{imag_np.min():.6f}"
)

print(
    f"  max              : "
    f"{imag_np.max():.6f}"
)

print(
    f"  mean |x|         : "
    f"{np.mean(np.abs(imag_np)):.6f}"
)

print(
    f"  outside [-1,1]   : "
    f"{imag_outside:.2f}%"
)


# ============================================================
# 13. VERIFY FFT BOUNDING
# ============================================================

real_bounded_np = np.tanh(
    real_np
)

imag_bounded_np = np.tanh(
    imag_np
)


print(
    "\n"
    + "=" * 75
)

print(
    "BOUNDED FFT DOMAIN"
)

print(
    "=" * 75
)

print(
    "Bounded real range:",
    (
        float(
            real_bounded_np.min()
        ),
        float(
            real_bounded_np.max()
        )
    )
)

print(
    "Bounded imaginary range:",
    (
        float(
            imag_bounded_np.min()
        ),
        float(
            imag_bounded_np.max()
        )
    )
)


assert np.all(
    np.isfinite(
        real_bounded_np
    )
)

assert np.all(
    np.isfinite(
        imag_bounded_np
    )
)

assert (
    real_bounded_np.min()
    >= -1.0
)

assert (
    real_bounded_np.max()
    <= 1.0
)

assert (
    imag_bounded_np.min()
    >= -1.0
)

assert (
    imag_bounded_np.max()
    <= 1.0
)


print(
    "FFT -> KAN domain compatibility: PASS"
)


# ============================================================
# 14. REAL-DATA FORWARD TEST
# ============================================================

if "Xtr_tfkan" in globals():

    y_forward_tfkan = (
        test_tfkan.predict(
            X_test_tfkan,
            verbose=0
        )
    )


    print(
        "\n"
        + "=" * 75
    )

    print(
        "REAL-DATA FORWARD TEST"
    )

    print(
        "=" * 75
    )

    print(
        "Input shape:",
        X_test_tfkan.shape
    )

    print(
        "Output shape:",
        y_forward_tfkan.shape
    )

    print(
        "Output min:",
        float(
            np.min(
                y_forward_tfkan
            )
        )
    )

    print(
        "Output max:",
        float(
            np.max(
                y_forward_tfkan
            )
        )
    )

    print(
        "Finite:",
        bool(
            np.all(
                np.isfinite(
                    y_forward_tfkan
                )
            )
        )
    )

    print(
        "% initial random predictions outside [-1,1]:",
        float(
            100.0
            * np.mean(
                np.abs(
                    y_forward_tfkan
                )
                > 1.0
            )
        )
    )

    print(
        "NOTE: predictions outside [-1,1] are "
        "allowed by design."
    )


# ============================================================
# 15. PARAMETER / CONFIGURATION SUMMARY
# ============================================================

print(
    "\n"
    + "=" * 75
)

print(
    "TFKAN BENCHMARK CONFIGURATION"
)

print(
    "=" * 75
)

print(
    "Window:",
    BEST_WINDOW_TFKAN
)

print(
    "d_model:",
    D_MODEL_TFKAN
)

print(
    "Grid size:",
    GRID_SIZE_TFKAN
)

print(
    "Spline order:",
    SPLINE_ORDER_TFKAN
)

print(
    "Learning rate:",
    LEARNING_RATE_TFKAN
)

print(
    "Maximum epochs:",
    EPOCHS_TFKAN
)

print(
    "Batch size:",
    BATCH_SIZE_TFKAN
)

print(
    "Loss:",
    "MSE"
)

print(
    "Gradient clipping:",
    "clipnorm=1.0"
)

print(
    "Input domain protection:",
    "clip [-1,1]"
)

print(
    "FFT -> KAN protection:",
    "tanh"
)

print(
    "Fusion -> predictor KAN protection:",
    "LayerNorm + tanh"
)

print(
    "Final prediction:",
    "linear / unbounded"
)

print(
    "Early stopping:",
    "patience=20"
)

print(
    "Reduce LR:",
    "factor=0.5, patience=7, min_lr=1e-6"
)


# ============================================================
# 16. CALLBACK SANITY TEST
# ============================================================

callback_test = (
    make_tfkan_callbacks()
)


print(
    "\nCallbacks:"
)

for callback in callback_test:

    print(
        " ",
        type(
            callback
        ).__name__
    )


del callback_test


# ============================================================
# 17. FINAL STATUS
# ============================================================

print(
    "\n"
    + "=" * 75
)

print(
    "TFKAN STABLE BENCHMARK DEFINITION COMPLETED"
)

print(
    "=" * 75
)

print(
    "build_tfkan() is ready for the robustness loop."
)

print(
    "\nCorrections active:"
)

print(
    "  [1] Input -> clip[-1,1]"
)

print(
    "  [2] Frequency embedding -> normalization -> FFT"
)

print(
    "  [3] FFT real/imag -> tanh -> frequency KAN"
)

print(
    "  [4] Time-domain KAN receives bounded input"
)

print(
    "  [5] Fusion -> LayerNormalization -> tanh"
)

print(
    "  [6] Predictor KAN -> LINEAR output"
)

print(
    "  [7] MSE benchmark loss"
)

print(
    "  [8] Adam gradient clipping: clipnorm=1.0"
)

print(
    "  [9] EarlyStopping / ReduceLROnPlateau / "
    "TerminateOnNaN available"
)


# ============================================================
# 18. CLEAN SANITY-TEST OBJECTS
# ============================================================

del test_tfkan
del x_dummy
del y_dummy

if "y_forward_tfkan" in globals():
    del y_forward_tfkan

gc.collect()


print(
    "\nSanity-test model removed."
)

print(
    "TFKAN classes, build_tfkan(), and "
    "make_tfkan_callbacks() remain available."
)

print("TensorFlow accelerators:", tf.config.list_physical_devices("GPU"))

with tf.device(METAL_DEVICE):
    a = tf.constant([1.0, 2.0, 3.0], dtype=tf.float32)
    b = tf.cast(a, tf.float32)
    c = b * 2.0

print("TensorFlow device sanity test:", c)
print("Tensor device:", c.device)



"""# PREDICTION HELPER"""

# ============================================================
# PREDICTION HELPER
# Scalar-output NN + sequence-output PINN
# ============================================================

def predict_last_step(
    model,
    X
):

    pred = model.predict(
        X,
        verbose=0
    )

    pred = np.asarray(
        pred
    )

    # PINN:
    # (batch, window, 1)
    # -> use last sequence position

    if pred.ndim == 3:

        pred = pred[
            :,
            -1,
            :
        ]

    return pred.reshape(
        -1,
        1
    )

"""#6 MLP / LSTM / GRU / PINN / TFKAN / MOE + ARIMA / ETS / PROPHET"""

# ============================================================
# ROBUSTNESS ANALYSIS
# MLP / LSTM / GRU / PINN / TFKAN / MOE
# + ARIMA / ETS / PROPHET
#
# Neural models:
#   - repeated across independent random seeds
#
# Deterministic baselines:
#   - ARIMA
#   - ETS
#   - Prophet
#
# Validation:
#   - Neural networks: existing validation protocol
#   - ARIMA: rolling one-step-ahead
#   - ETS: rolling one-step-ahead with refitting
#   - Prophet: fixed-origin multi-step
#
# Includes:
#   - Predictive metrics
#   - KS statistic + p-value
#   - PDF
#   - CDF
#   - Residual ACF
#   - Future forecast
#   - CSV outputs
#   - Publication tables
#   - Figures
# ============================================================


# ============================================================
# 0. IMPORTS
# ============================================================

import os
import gc
import random
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from prophet import Prophet

from scipy.stats import (
    ks_2samp,
    gaussian_kde
)

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    median_absolute_error,
    max_error,
    explained_variance_score,
    r2_score,
    mean_pinball_loss,
    d2_pinball_score
)

from statsmodels.tsa.stattools import acf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing


warnings.filterwarnings("ignore")


# ============================================================
# 1. CONFIGURATION
# ============================================================

# Full robustness experiment: 10 independent seeds
SEEDS = [11]  # Apple Metal validation run; restore 10 seeds after verification


FORECAST_DAYS_ROBUSTEZ = FORECAST_DAYS

FORECAST_STEPS_ROBUSTEZ = (
    FORECAST_DAYS_ROBUSTEZ
    * 24
)


MAX_LAG_ACF = 48


RESULTS_DIR = (
    "results_csv"
)


os.makedirs(
    RESULTS_DIR,
    exist_ok=True
)


# ------------------------------------------------------------
# Common validation alignment
# ------------------------------------------------------------

WINDOW_ARIMA = 24


# ------------------------------------------------------------
# Candidate ARIMA orders
# AIC calculated using TRAINING data only
# ------------------------------------------------------------

ARIMA_CANDIDATE_ORDERS = [

    (1, 0, 0),
    (2, 0, 0),
    (3, 0, 0),

    (1, 0, 1),
    (2, 0, 1),
    (3, 0, 1),

    (1, 0, 2),
    (2, 0, 2),

    (1, 0, 3),

    (3, 0, 3)
]


# ------------------------------------------------------------
# ETS configuration
#
# Hourly data:
#   24 observations = one daily seasonal cycle
#
# ETS operates on first differences, consistently with
# the other forecasting models in this experiment.
# ------------------------------------------------------------

ETS_SEASONAL_PERIODS = 24

USE_ETS_SEASONALITY = True


def build_ets(y_train):

    y_train = np.asarray(
        y_train,
        dtype=float
    ).reshape(-1)

    if USE_ETS_SEASONALITY:

        model = ExponentialSmoothing(

            y_train,

            trend=None,

            seasonal="add",

            seasonal_periods=
                ETS_SEASONAL_PERIODS,

            initialization_method=
                "estimated"
        )

    else:

        model = ExponentialSmoothing(

            y_train,

            trend=None,

            seasonal=None,

            initialization_method=
                "estimated"
        )

    return model


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    tf.random.set_seed(seed)


# ============================================================
# 3. GUARANTEE 3D INPUT
# ============================================================

def as_3d(X):

    X = np.asarray(X)

    if X.ndim == 2:

        X = X[
            ...,
            np.newaxis
        ]

    return X


# ============================================================
# 4. SAFE SAMPLE STANDARD DEVIATION
# ============================================================

def safe_std(
    values,
    axis=0
):

    values = np.asarray(values)

    if values.shape[axis] <= 1:

        mean_shape = np.mean(
            values,
            axis=axis
        ).shape

        return np.zeros(
            mean_shape,
            dtype=float
        )

    return np.std(
        values,
        axis=axis,
        ddof=1
    )


def safe_scalar_std(values):

    values = np.asarray(
        values,
        dtype=float
    )

    if len(values) <= 1:

        return 0.0

    return float(
        np.std(
            values,
            ddof=1
        )
    )


# ============================================================
# 5. GRU CALLBACKS
# ============================================================

def criar_callbacks_gru_robustez():

    reduce_lr = (
        tf.keras.callbacks
        .ReduceLROnPlateau(

            monitor="val_loss",

            factor=0.3,

            patience=10,

            min_lr=1e-5,

            verbose=0
        )
    )

    early_stop = (
        tf.keras.callbacks
        .EarlyStopping(

            monitor="val_loss",

            patience=25,

            restore_best_weights=True,

            verbose=0
        )
    )

    return [
        reduce_lr,
        early_stop
    ]


# ============================================================
# 6. COMMON METRIC FUNCTION
# ============================================================

def calcular_metricas(
    y_real_tb,
    y_pred_tb
):

    y_real_tb = np.asarray(
        y_real_tb,
        dtype=float
    )

    y_pred_tb = np.asarray(
        y_pred_tb,
        dtype=float
    )

    mse = mean_squared_error(
        y_real_tb,
        y_pred_tb
    )

    rmse = np.sqrt(mse)

    mae = mean_absolute_error(
        y_real_tb,
        y_pred_tb
    )

    medae = median_absolute_error(
        y_real_tb,
        y_pred_tb
    )

    maxerr = max_error(
        y_real_tb,
        y_pred_tb
    )

    r2 = r2_score(
        y_real_tb,
        y_pred_tb
    )

    explained_variance = (
        explained_variance_score(
            y_real_tb,
            y_pred_tb
        )
    )

    d2_pinball = (
        d2_pinball_score(
            y_real_tb,
            y_pred_tb,
            alpha=0.5
        )
    )

    pinball = (
        mean_pinball_loss(
            y_real_tb,
            y_pred_tb,
            alpha=0.5
        )
    )

    eps = np.finfo(float).eps

    denominator_mape = np.maximum(
        np.abs(y_real_tb),
        eps
    )

    mape = (
        np.mean(
            np.abs(
                (
                    y_real_tb
                    - y_pred_tb
                )
                /
                denominator_mape
            )
        )
        * 100
    )

    denominator_smape = (
        np.abs(y_real_tb)
        +
        np.abs(y_pred_tb)
    )

    smape = (
        100
        *
        np.mean(
            2
            *
            np.abs(
                y_pred_tb
                - y_real_tb
            )
            /
            np.maximum(
                denominator_smape,
                eps
            )
        )
    )

    ks_result = ks_2samp(

        y_real_tb,
        y_pred_tb,

        alternative="two-sided",

        method="auto"
    )

    return {

        "R2":
            float(r2),

        "D2_Pinball":
            float(d2_pinball),

        "Pinball_Loss_TB":
            float(pinball),

        "RMSE_TB":
            float(rmse),

        "MAE_TB":
            float(mae),

        "MSE_TB2":
            float(mse),

        "Median_AE_TB":
            float(medae),

        "Max_Error_TB":
            float(maxerr),

        "MAPE_pct":
            float(mape),

        "sMAPE_pct":
            float(smape),

        "Explained_Variance":
            float(explained_variance),

        "KS_statistic":
            float(
                ks_result.statistic
            ),

        "KS_pvalue":
            float(
                ks_result.pvalue
            )
    }


# ============================================================
# 7. VALIDATION — NEURAL NETWORKS
# ============================================================

def avaliar_escala_absoluta(
    model,
    X_val,
    y_val,
    window
):

    X_val_3d = as_3d(X_val)

    y_pred_norm = (
        predict_last_step(
            model,
            X_val_3d
        )
    )

    y_real_diff = (
        scaler
        .inverse_transform(
            np.asarray(
                y_val
            ).reshape(-1, 1)
        )
        .ravel()
    )

    y_pred_diff = (
        scaler
        .inverse_transform(
            y_pred_norm
        )
        .ravel()
    )

    base_idx = (
        train_size
        + window
    )

    base_value = float(
        series[
            base_idx
        ]
    )

    y_real_abs = (
        base_value
        +
        np.cumsum(
            y_real_diff
        )
    )

    y_pred_abs = (
        base_value
        +
        np.cumsum(
            y_pred_diff
        )
    )

    y_real_tb = (
        y_real_abs
        / 1e12
    )

    y_pred_tb = (
        y_pred_abs
        / 1e12
    )

    metrics = calcular_metricas(
        y_real_tb,
        y_pred_tb
    )

    metrics[
        "N_validation"
    ] = len(y_real_tb)

    metrics[
        "base_index"
    ] = base_idx

    return (
        metrics,
        y_real_tb,
        y_pred_tb
    )


# ============================================================
# 8. RECURSIVE FUTURE FORECAST — NEURAL NETWORKS
# ============================================================

def forecast_future_seed(
    model,
    window,
    forecast_steps=
        FORECAST_STEPS_ROBUSTEZ
):

    last_diff = (
        np.asarray(
            diff_series[
                -window:
            ]
        )
        .reshape(-1, 1)
    )

    rolling_window = (
        scaler
        .transform(
            last_diff
        )
        .reshape(-1)
    )

    current_value = float(
        series[-1]
    )

    forecast_abs = []

    for _ in range(
        forecast_steps
    ):

        x_input = (
            rolling_window
            .reshape(
                1,
                window,
                1
            )
        )

        pred_norm = (
            predict_last_step(
                model,
                x_input
            )[0, 0]
        )

        pred_diff = (
            scaler
            .inverse_transform(
                np.array(
                    [[pred_norm]]
                )
            )[0, 0]
        )

        current_value += pred_diff

        forecast_abs.append(
            current_value
        )

        rolling_window = (
            np.concatenate(
                [
                    rolling_window[
                        1:
                    ],
                    np.array(
                        [pred_norm]
                    )
                ]
            )
        )

    return (
        np.asarray(
            forecast_abs
        )
        / 1e12
    )


# ============================================================
# 9. PREPARE INPUT ARRAYS
# ============================================================

Xtr_mlp = as_3d(
    X_train_mlp
)

Xva_mlp = as_3d(
    X_test_mlp
)


Xtr_lstm = as_3d(
    X_train_lstm
)

Xva_lstm = as_3d(
    X_test_lstm
)


Xtr_gru = as_3d(
    X_train_gru
)

Xva_gru = as_3d(
    X_test_gru
)


Xtr_pinn = as_3d(
    X_train_lstm
)

Xva_pinn = as_3d(
    X_test_lstm
)


y_train_pinn = np.asarray(
    y_train_lstm
)

y_test_pinn = np.asarray(
    y_test_lstm
)


Xtr_tfkan = as_3d(
    X_train_lstm
)

Xva_tfkan = as_3d(
    X_test_lstm
)


y_train_tfkan_robust = np.asarray(
    y_train_lstm
)

y_test_tfkan_robust = np.asarray(
    y_test_lstm
)



# ============================================================
# 10. MOE — LIGHTWEIGHT SPARSE MIXTURE OF EXPERTS
# ============================================================
#
# IMPORTANT:
# This is a lightweight univariate MoE adaptation for the
# present benchmark. It is NOT a full reproduction of
# Time Tracker. The benchmark keeps the same one-step target,
# first-difference preprocessing, scaler, validation protocol,
# recursive reconstruction, and independent-seed procedure.
#
# The routing is sparse top-k over experts. Each input window
# receives gate probabilities, only the top-k experts remain
# active, and their outputs are combined by normalized routing
# weights.
# ============================================================

# Keep MoE on the same window/split used by the recurrent
# benchmark unless BEST_WINDOW_MOE was defined upstream.
BEST_WINDOW_MOE = globals().get(
    "BEST_WINDOW_MOE",
    BEST_WINDOW_LSTM
)

NUM_EXPERTS_MOE = globals().get(
    "NUM_EXPERTS_MOE",
    4
)

TOP_K_MOE = globals().get(
    "TOP_K_MOE",
    2
)

EXPERT_HIDDEN_MOE = globals().get(
    "EXPERT_HIDDEN_MOE",
    64
)

MOE_DIM = globals().get(
    "MOE_DIM",
    32
)

DROPOUT_MOE = globals().get(
    "DROPOUT_MOE",
    0.10
)

LEARNING_RATE_MOE = globals().get(
    "LEARNING_RATE_MOE",
    1e-3
)

EPOCHS_MOE = globals().get(
    "EPOCHS_MOE",
    200
)

BATCH_SIZE_MOE = globals().get(
    "BATCH_SIZE_MOE",
    64
)

PATIENCE_MOE = globals().get(
    "PATIENCE_MOE",
    25
)


@tf.keras.utils.register_keras_serializable(
    package="StorageForecast"
)
class SparseMoELayer(tf.keras.layers.Layer):

    def __init__(
        self,
        num_experts=4,
        top_k=2,
        expert_hidden=64,
        output_dim=32,
        dropout=0.10,
        **kwargs
    ):
        super().__init__(**kwargs)

        self.num_experts = int(num_experts)
        self.top_k = int(
            min(top_k, num_experts)
        )
        self.expert_hidden = int(
            expert_hidden
        )
        self.output_dim = int(
            output_dim
        )
        self.dropout_rate = float(
            dropout
        )

        self.gate = tf.keras.layers.Dense(
            self.num_experts,
            activation=None,
            name="gate"
        )

        self.experts = [
            tf.keras.Sequential(
                [
                    tf.keras.layers.Dense(
                        self.expert_hidden,
                        activation="relu"
                    ),
                    tf.keras.layers.Dropout(
                        self.dropout_rate
                    ),
                    tf.keras.layers.Dense(
                        self.output_dim,
                        activation=None
                    )
                ],
                name=f"expert_{i}"
            )
            for i in range(
                self.num_experts
            )
        ]


    def call(
        self,
        inputs,
        training=None
    ):

        gate_logits = self.gate(
            inputs
        )

        gate_probabilities = tf.nn.softmax(
            gate_logits,
            axis=-1
        )

        top_values, top_indices = (
            tf.math.top_k(
                gate_probabilities,
                k=self.top_k
            )
        )

        top_values = (
            top_values
            /
            (
                tf.reduce_sum(
                    top_values,
                    axis=-1,
                    keepdims=True
                )
                + tf.keras.backend.epsilon()
            )
        )

        routing_weights = tf.reduce_sum(
            tf.one_hot(
                top_indices,
                depth=self.num_experts,
                dtype=inputs.dtype
            )
            *
            tf.expand_dims(
                tf.cast(
                    top_values,
                    inputs.dtype
                ),
                axis=-1
            ),
            axis=1
        )

        expert_outputs = tf.stack(
            [
                expert(
                    inputs,
                    training=training
                )
                for expert in self.experts
            ],
            axis=1
        )

        output = tf.reduce_sum(
            expert_outputs
            *
            tf.expand_dims(
                routing_weights,
                axis=-1
            ),
            axis=1
        )

        return output


    def get_config(self):

        config = super().get_config()

        config.update(
            {
                "num_experts":
                    self.num_experts,
                "top_k":
                    self.top_k,
                "expert_hidden":
                    self.expert_hidden,
                "output_dim":
                    self.output_dim,
                "dropout":
                    self.dropout_rate
            }
        )

        return config


def build_moe(
    window,
    num_experts=NUM_EXPERTS_MOE,
    top_k=TOP_K_MOE,
    expert_hidden=EXPERT_HIDDEN_MOE,
    moe_dim=MOE_DIM,
    dropout=DROPOUT_MOE,
    learning_rate=LEARNING_RATE_MOE
):

    inputs = tf.keras.Input(
        shape=(
            window,
            1
        ),
        name="input_series"
    )

    x = tf.keras.layers.Flatten(
        name="flatten"
    )(inputs)

    x = tf.keras.layers.Dense(
        128,
        activation="relu",
        name="temporal_embedding"
    )(x)

    x = tf.keras.layers.LayerNormalization(
        name="pre_moe_norm"
    )(x)

    x = SparseMoELayer(
        num_experts=num_experts,
        top_k=top_k,
        expert_hidden=expert_hidden,
        output_dim=moe_dim,
        dropout=dropout,
        name="sparse_moe"
    )(x)

    x = tf.keras.layers.LayerNormalization(
        name="post_moe_norm"
    )(x)

    x = tf.keras.layers.Dense(
        32,
        activation="relu",
        name="post_moe_dense"
    )(x)

    outputs = tf.keras.layers.Dense(
        1,
        activation="linear",
        name="forecast"
    )(x)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="MOE"
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=learning_rate
        ),
        loss="mse"
    )

    return model


def criar_callbacks_moe_robustez():

    reduce_lr = (
        tf.keras.callbacks
        .ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.3,
            patience=10,
            min_lr=1e-6,
            verbose=0
        )
    )

    early_stop = (
        tf.keras.callbacks
        .EarlyStopping(
            monitor="val_loss",
            patience=PATIENCE_MOE,
            restore_best_weights=True,
            verbose=0
        )
    )

    return [
        reduce_lr,
        early_stop
    ]


# MoE uses the LSTM-aligned dataset by default so that its
# validation base index remains directly comparable.
Xtr_moe = as_3d(
    X_train_lstm
)

Xva_moe = as_3d(
    X_test_lstm
)

y_train_moe = np.asarray(
    y_train_lstm
)

y_test_moe = np.asarray(
    y_test_lstm
)


# ============================================================
# 11. RESULT CONTAINERS
# ============================================================

resultados_seeds = []


validation_predictions_seeds = {

    "MLP": {},
    "LSTM": {},
    "GRU": {},
    "PINN": {},
    "TFKAN": {},
    "MOE": {}
}


validation_observed = {}


forecasts_seeds = {

    "MLP": {},
    "LSTM": {},
    "GRU": {},
    "PINN": {},
    "TFKAN": {},
    "MOE": {}
}


neural_models = [

    "MLP",
    "LSTM",
    "GRU",
    "PINN",
    "TFKAN",
    "MOE"
]


metricas_exibir = [

    "R2",

    "D2_Pinball",

    "Pinball_Loss_TB",

    "RMSE_TB",

    "MAE_TB",

    "MAPE_pct",

    "sMAPE_pct",

    "KS_statistic",

    "KS_pvalue"
]


# ============================================================
# 12. INDEPENDENT NEURAL-NETWORK RUNS
# ============================================================

print("\nExecution routing confirmed:")
print("  Metal:", ["MLP", "PINN", "TFKAN", "MOE"] if METAL_AVAILABLE else [])
print("  CPU  :", ["LSTM", "GRU", "ARIMA", "ETS", "Prophet"] +
      ([] if METAL_AVAILABLE else ["MLP", "PINN", "TFKAN", "MOE"]))
print("  Seeds:", SEEDS)

for seed in SEEDS:

    print(
        "\n"
        + "=" * 75
    )

    print(
        f"SEED {seed}"
    )

    print(
        "=" * 75
    )


    # ========================================================
    # MLP
    # ========================================================

    tf.keras.backend.clear_session()

    gc.collect()

    set_seed(seed)

    with tf.device(METAL_DEVICE):

        model = build_mlp(
            BEST_WINDOW_MLP
        )

        hist = model.fit(

            Xtr_mlp,

            y_train_mlp,

            epochs=
                EPOCHS_MLP,

            batch_size=
                BATCH_SIZE_MLP,

            validation_data=(
                Xva_mlp,
                y_test_mlp
            ),

            verbose=0
        )

    (
        met,
        y_real_tb,
        y_pred_tb
    ) = avaliar_escala_absoluta(

        model,

        Xva_mlp,

        y_test_mlp,

        BEST_WINDOW_MLP
    )

    met.update({

        "Modelo":
            "MLP",

        "Seed":
            seed,

        "Epochs_executed":
            len(
                hist.history[
                    "loss"
                ]
            )
    })

    resultados_seeds.append(
        met
    )

    validation_predictions_seeds[
        "MLP"
    ][seed] = (
        y_pred_tb.copy()
    )

    validation_observed[
        "MLP"
    ] = (
        y_real_tb.copy()
    )

    print(
        "MLP validation:",
        {
            k:
                round(
                    float(v),
                    6
                )
            for k, v
            in met.items()
            if k in metricas_exibir
        }
    )

    forecast_seed = (
        forecast_future_seed(
            model,
            BEST_WINDOW_MLP
        )
    )

    forecasts_seeds[
        "MLP"
    ][seed] = (
        forecast_seed.copy()
    )

    print(
        "MLP forecast "
        f"day {FORECAST_DAYS_ROBUSTEZ}: "
        f"{forecast_seed[-1]:.3f} TB"
    )

    del model
    del hist
    del forecast_seed

    gc.collect()


    # ========================================================
    # LSTM
    # ========================================================

    tf.keras.backend.clear_session()

    gc.collect()

    set_seed(seed)

    with tf.device(CPU_DEVICE):

        model = build_lstm(
            BEST_WINDOW_LSTM
        )

        hist = model.fit(

            Xtr_lstm,

            y_train_lstm,

            epochs=
                EPOCHS_LSTM,

            batch_size=
                BATCH_SIZE_LSTM,

            validation_data=(
                Xva_lstm,
                y_test_lstm
            ),

            verbose=0
        )

    (
        met,
        y_real_tb,
        y_pred_tb
    ) = avaliar_escala_absoluta(

        model,

        Xva_lstm,

        y_test_lstm,

        BEST_WINDOW_LSTM
    )

    met.update({

        "Modelo":
            "LSTM",

        "Seed":
            seed,

        "Epochs_executed":
            len(
                hist.history[
                    "loss"
                ]
            )
    })

    resultados_seeds.append(
        met
    )

    validation_predictions_seeds[
        "LSTM"
    ][seed] = (
        y_pred_tb.copy()
    )

    validation_observed[
        "LSTM"
    ] = (
        y_real_tb.copy()
    )

    print(
        "LSTM validation:",
        {
            k:
                round(
                    float(v),
                    6
                )
            for k, v
            in met.items()
            if k in metricas_exibir
        }
    )

    forecast_seed = (
        forecast_future_seed(
            model,
            BEST_WINDOW_LSTM
        )
    )

    forecasts_seeds[
        "LSTM"
    ][seed] = (
        forecast_seed.copy()
    )

    print(
        "LSTM forecast "
        f"day {FORECAST_DAYS_ROBUSTEZ}: "
        f"{forecast_seed[-1]:.3f} TB"
    )

    del model
    del hist
    del forecast_seed

    gc.collect()


    # ========================================================
    # GRU
    # ========================================================

    tf.keras.backend.clear_session()

    gc.collect()

    set_seed(seed)

    with tf.device(CPU_DEVICE):

        model = build_gru(
            BEST_WINDOW_GRU
        )

        hist = model.fit(

            Xtr_gru,

            y_train_gru,

            epochs=
                EPOCHS_GRU,

            batch_size=
                BATCH_SIZE_GRU,

            validation_data=(
                Xva_gru,
                y_test_gru
            ),

            callbacks=
                criar_callbacks_gru_robustez(),

            verbose=0
        )

    (
        met,
        y_real_tb,
        y_pred_tb
    ) = avaliar_escala_absoluta(

        model,

        Xva_gru,

        y_test_gru,

        BEST_WINDOW_GRU
    )

    met.update({

        "Modelo":
            "GRU",

        "Seed":
            seed,

        "Epochs_executed":
            len(
                hist.history[
                    "loss"
                ]
            )
    })

    resultados_seeds.append(
        met
    )

    validation_predictions_seeds[
        "GRU"
    ][seed] = (
        y_pred_tb.copy()
    )

    validation_observed[
        "GRU"
    ] = (
        y_real_tb.copy()
    )

    print(
        "GRU validation:",
        {
            k:
                round(
                    float(v),
                    6
                )
            for k, v
            in met.items()
            if k in metricas_exibir
        }
    )

    forecast_seed = (
        forecast_future_seed(
            model,
            BEST_WINDOW_GRU
        )
    )

    forecasts_seeds[
        "GRU"
    ][seed] = (
        forecast_seed.copy()
    )

    print(
        "GRU forecast "
        f"day {FORECAST_DAYS_ROBUSTEZ}: "
        f"{forecast_seed[-1]:.3f} TB"
    )

    del model
    del hist
    del forecast_seed

    gc.collect()


    # ========================================================
    # PINN
    # ========================================================

    tf.keras.backend.clear_session()

    gc.collect()

    set_seed(seed)

    with tf.device(METAL_DEVICE):

        model = build_pinn(
            BEST_WINDOW_PINN
        )

        hist = model.fit(

            Xtr_pinn,

            y_train_pinn,

            epochs=
                EPOCHS_PINN,

            batch_size=
                BATCH_SIZE_PINN,

            validation_data=(
                Xva_pinn,
                y_test_pinn
            ),

            callbacks=
                criar_callbacks_pinn_robustez(),

            verbose=0
        )

    (
        met,
        y_real_tb,
        y_pred_tb
    ) = avaliar_escala_absoluta(

        model,

        Xva_pinn,

        y_test_pinn,

        BEST_WINDOW_PINN
    )

    met.update({

        "Modelo":
            "PINN",

        "Seed":
            seed,

        "Epochs_executed":
            len(
                hist.history[
                    "loss"
                ]
            )
    })

    resultados_seeds.append(
        met
    )

    validation_predictions_seeds[
        "PINN"
    ][seed] = (
        y_pred_tb.copy()
    )

    validation_observed[
        "PINN"
    ] = (
        y_real_tb.copy()
    )

    print(
        "PINN validation:",
        {
            k:
                round(
                    float(v),
                    6
                )
            for k, v
            in met.items()
            if k in metricas_exibir
        }
    )

    forecast_seed = (
        forecast_future_seed(
            model,
            BEST_WINDOW_PINN
        )
    )

    forecasts_seeds[
        "PINN"
    ][seed] = (
        forecast_seed.copy()
    )

    print(
        "PINN forecast "
        f"day {FORECAST_DAYS_ROBUSTEZ}: "
        f"{forecast_seed[-1]:.3f} TB"
    )

    del model
    del hist
    del forecast_seed

    gc.collect()


    # ========================================================
    # TFKAN
    # ========================================================

    tf.keras.backend.clear_session()

    gc.collect()

    set_seed(seed)

    with tf.device(CPU_DEVICE):

        model = build_tfkan(

            window=
                BEST_WINDOW_TFKAN,

            n_features=1,

            d_model=
                D_MODEL_TFKAN,

            forecast_steps=1,

            learning_rate=
                LEARNING_RATE_TFKAN
        )

        hist = model.fit(

            Xtr_tfkan,

            y_train_tfkan_robust,

            epochs=
                EPOCHS_TFKAN,

            batch_size=
                BATCH_SIZE_TFKAN,

            validation_data=(
                Xva_tfkan,
                y_test_tfkan_robust
            ),

            verbose=0
        )

    (
        met,
        y_real_tb,
        y_pred_tb
    ) = avaliar_escala_absoluta(

        model,

        Xva_tfkan,

        y_test_tfkan_robust,

        BEST_WINDOW_TFKAN
    )

    met.update({

        "Modelo":
            "TFKAN",

        "Seed":
            seed,

        "Epochs_executed":
            len(
                hist.history[
                    "loss"
                ]
            )
    })

    resultados_seeds.append(
        met
    )

    validation_predictions_seeds[
        "TFKAN"
    ][seed] = (
        y_pred_tb.copy()
    )

    validation_observed[
        "TFKAN"
    ] = (
        y_real_tb.copy()
    )

    print(
        "TFKAN validation:",
        {
            k:
                round(
                    float(v),
                    6
                )
            for k, v
            in met.items()
            if k in metricas_exibir
        }
    )

    forecast_seed = (
        forecast_future_seed(
            model,
            BEST_WINDOW_TFKAN
        )
    )

    forecasts_seeds[
        "TFKAN"
    ][seed] = (
        forecast_seed.copy()
    )

    print(
        "TFKAN forecast "
        f"day {FORECAST_DAYS_ROBUSTEZ}: "
        f"{forecast_seed[-1]:.3f} TB"
    )

    del model
    del hist
    del forecast_seed

    gc.collect()


    # ========================================================
    # MOE
    # ========================================================

    tf.keras.backend.clear_session()

    gc.collect()

    set_seed(seed)

    with tf.device(METAL_DEVICE):

        model = build_moe(
            window=BEST_WINDOW_MOE
        )

        hist = model.fit(
            Xtr_moe,
            y_train_moe,
            epochs=EPOCHS_MOE,
            batch_size=BATCH_SIZE_MOE,
            validation_data=(
                Xva_moe,
                y_test_moe
            ),
            callbacks=
                criar_callbacks_moe_robustez(),
            verbose=0
        )

    (
        met,
        y_real_tb,
        y_pred_tb
    ) = avaliar_escala_absoluta(
        model,
        Xva_moe,
        y_test_moe,
        BEST_WINDOW_MOE
    )

    met.update({
        "Modelo":
            "MOE",
        "Seed":
            seed,
        "Epochs_executed":
            len(
                hist.history[
                    "loss"
                ]
            )
    })

    resultados_seeds.append(
        met
    )

    validation_predictions_seeds[
        "MOE"
    ][seed] = (
        y_pred_tb.copy()
    )

    validation_observed[
        "MOE"
    ] = (
        y_real_tb.copy()
    )

    print(
        "MOE validation:",
        {
            k:
                round(
                    float(v),
                    6
                )
            for k, v
            in met.items()
            if k in metricas_exibir
        }
    )

    forecast_seed = (
        forecast_future_seed(
            model,
            BEST_WINDOW_MOE
        )
    )

    forecasts_seeds[
        "MOE"
    ][seed] = (
        forecast_seed.copy()
    )

    print(
        "MOE forecast "
        f"day {FORECAST_DAYS_ROBUSTEZ}: "
        f"{forecast_seed[-1]:.3f} TB"
    )

    del model
    del hist
    del forecast_seed

    gc.collect()


# ============================================================
# 13. PREPARE STATISTICAL BASELINE DATA
# ============================================================

train_stat = np.asarray(
    diff_series[
        :train_size
    ],
    dtype=float
).reshape(-1)


test_stat = np.asarray(
    diff_series[
        train_size:
    ],
    dtype=float
).reshape(-1)


# ============================================================
# 13. ARIMA — MODEL SELECTION
# ============================================================

print(
    "\n"
    + "=" * 75
)

print(
    "ARIMA DETERMINISTIC BASELINE"
)

print(
    "=" * 75
)


aic_results = []


for order in ARIMA_CANDIDATE_ORDERS:

    try:

        candidate_model = ARIMA(

            train_stat,

            order=order,

            enforce_stationarity=True,

            enforce_invertibility=True
        )

        candidate_result = (
            candidate_model.fit()
        )

        candidate_aic = float(candidate_result.aic)

        if not np.isfinite(candidate_aic):
            print(f"ARIMA{order} rejected: non-finite AIC")
            continue

        ar_roots = np.asarray(candidate_result.arroots, dtype=complex)
        ma_roots = np.asarray(candidate_result.maroots, dtype=complex)

        min_ar_root = (
            float(np.min(np.abs(ar_roots)))
            if ar_roots.size else np.inf
        )
        min_ma_root = (
            float(np.min(np.abs(ma_roots)))
            if ma_roots.size else np.inf
        )

        aic_results.append({

            "order":
                order,

            "aic":
                candidate_aic,

            "min_abs_AR_root":
                min_ar_root,

            "min_abs_MA_root":
                min_ma_root
        })

        print(
            f"ARIMA{order}"
            f" | AIC = "
            f"{candidate_result.aic:.4f}"
        )

    except Exception as e:

        print(
            f"ARIMA{order}"
            f" failed: "
            f"{e}"
        )


if len(aic_results) == 0:

    raise RuntimeError(
        "No ARIMA candidate could be fitted."
    )


aic_df = (
    pd.DataFrame(
        aic_results
    )
    .sort_values("aic")
    .reset_index(drop=True)
)


BEST_ARIMA_ORDER = tuple(
    aic_df.iloc[
        0
    ]["order"]
)


arima_label = (
    f"ARIMA{BEST_ARIMA_ORDER}"
)


print(
    "\nSelected stable ARIMA:",
    arima_label
)


display(
    aic_df
)


# ============================================================
# 14. ARIMA — ROLLING VALIDATION
# ============================================================

arima_model = ARIMA(

    train_stat,

    order=
        BEST_ARIMA_ORDER,

    enforce_stationarity=True,

    enforce_invertibility=True
)


arima_result = (
    arima_model.fit()
)


arima_rolling = (
    arima_result
)


if WINDOW_ARIMA > 0:

    arima_rolling = (
        arima_rolling.append(

            test_stat[
                :WINDOW_ARIMA
            ],

            refit=False
        )
    )


actual_diff_arima = (
    test_stat[
        WINDOW_ARIMA:
    ]
)


pred_diff_arima = []


for actual_value in actual_diff_arima:

    forecast_one = (
        arima_rolling.forecast(
            steps=1
        )
    )

    pred_value = float(
        np.asarray(
            forecast_one
        ).reshape(-1)[0]
    )

    pred_diff_arima.append(
        pred_value
    )

    arima_rolling = (
        arima_rolling.append(
            [actual_value],
            refit=False
        )
    )


pred_diff_arima = np.asarray(
    pred_diff_arima
)


actual_diff_arima = np.asarray(
    actual_diff_arima
)


base_idx_arima = (
    train_size
    + WINDOW_ARIMA
)


base_value_arima = float(
    series[
        base_idx_arima
    ]
)


y_real_arima_tb = (

    base_value_arima

    +

    np.cumsum(
        actual_diff_arima
    )

) / 1e12


y_pred_arima_tb = (

    base_value_arima

    +

    np.cumsum(
        pred_diff_arima
    )

) / 1e12


arima_metrics = calcular_metricas(
    y_real_arima_tb,
    y_pred_arima_tb
)


arima_metrics.update({

    "Modelo":
        arima_label,

    "Seed":
        np.nan,

    "Epochs_executed":
        np.nan,

    "N_validation":
        len(
            y_real_arima_tb
        ),

    "base_index":
        base_idx_arima
})


print(
    "\nARIMA VALIDATION RESULTS"
)


for metric in metricas_exibir:

    print(
        f"{metric}: "
        f"{arima_metrics[metric]:.6f}"
    )


# ============================================================
# 15. ETS — ROLLING ONE-STEP-AHEAD VALIDATION
# ============================================================

print(
    "\n"
    + "=" * 75
)

print(
    "ETS DETERMINISTIC BASELINE"
)

print(
    "=" * 75
)


print(
    "ETS training observations:",
    len(train_stat)
)


print(
    "ETS validation differences:",
    len(test_stat)
)


print(
    "ETS configuration:",
    (
        f"additive seasonality, "
        f"period={ETS_SEASONAL_PERIODS}"
        if USE_ETS_SEASONALITY
        else
        "non-seasonal"
    )
)


actual_diff_ets = (
    test_stat[
        WINDOW_ARIMA:
    ]
)


ets_history = np.concatenate(
    [
        train_stat,
        test_stat[
            :WINDOW_ARIMA
        ]
    ]
)


pred_diff_ets = []


for step_ets, actual_value in enumerate(
    actual_diff_ets,
    start=1
):

    ets_model = build_ets(
        ets_history
    )

    ets_result = (
        ets_model.fit(
            optimized=True
        )
    )

    forecast_one = (
        ets_result.forecast(
            1
        )
    )

    pred_value = float(
        np.asarray(
            forecast_one
        ).reshape(-1)[0]
    )

    pred_diff_ets.append(
        pred_value
    )

    ets_history = np.append(
        ets_history,
        actual_value
    )


pred_diff_ets = np.asarray(
    pred_diff_ets,
    dtype=float
)


actual_diff_ets = np.asarray(
    actual_diff_ets,
    dtype=float
)


if (
    len(pred_diff_ets)
    !=
    len(actual_diff_ets)
):

    raise RuntimeError(
        "ETS validation prediction length mismatch."
    )


if not np.all(
    np.isfinite(
        pred_diff_ets
    )
):

    raise RuntimeError(
        "ETS generated non-finite validation predictions."
    )


base_idx_ets = (
    train_size
    + WINDOW_ARIMA
)


base_value_ets = float(
    series[
        base_idx_ets
    ]
)


y_real_ets_tb = (

    base_value_ets

    +

    np.cumsum(
        actual_diff_ets
    )

) / 1e12


y_pred_ets_tb = (

    base_value_ets

    +

    np.cumsum(
        pred_diff_ets
    )

) / 1e12


ets_metrics = calcular_metricas(
    y_real_ets_tb,
    y_pred_ets_tb
)


ets_metrics.update({

    "Modelo":
        "ETS",

    "Seed":
        np.nan,

    "Epochs_executed":
        np.nan,

    "N_validation":
        len(
            y_real_ets_tb
        ),

    "base_index":
        base_idx_ets
})


print(
    "\nETS VALIDATION RESULTS"
)


for metric in metricas_exibir:

    print(
        f"{metric}: "
        f"{ets_metrics[metric]:.6f}"
    )


# ============================================================
# 16. PROPHET — ROBUST TIMESTAMP RECOVERY
# ============================================================

print(
    "\n"
    + "=" * 75
)

print(
    "PROPHET DETERMINISTIC BASELINE"
)

print(
    "=" * 75
)


def _extract_datetime_index(obj):

    if obj is None:
        return None

    if isinstance(
        obj,
        pd.DatetimeIndex
    ):

        return pd.DatetimeIndex(
            obj
        )

    if isinstance(
        obj,
        (
            pd.Series,
            pd.DataFrame
        )
    ):

        if isinstance(
            obj.index,
            pd.DatetimeIndex
        ):

            return pd.DatetimeIndex(
                obj.index
            )

    return None


dates_prophet = None

prophet_date_source = None

PROPHET_INDEX_RECONSTRUCTED = False


# ------------------------------------------------------------
# Candidate timestamp sources
# ------------------------------------------------------------

timestamp_candidates = []


if (
    "ORIGINAL_DATETIME_INDEX" in globals()
    and
    ORIGINAL_DATETIME_INDEX is not None
):

    timestamp_candidates.append(
        (
            "ORIGINAL_DATETIME_INDEX",
            ORIGINAL_DATETIME_INDEX
        )
    )


if (
    "dates" in globals()
    and
    dates is not None
):

    timestamp_candidates.append(
        (
            "dates",
            dates
        )
    )


candidate_index = (
    _extract_datetime_index(
        series
    )
)


if candidate_index is not None:

    timestamp_candidates.append(
        (
            "series.index",
            candidate_index
        )
    )


if (
    "df" in globals()
):

    candidate_index = (
        _extract_datetime_index(
            df
        )
    )

    if candidate_index is not None:

        timestamp_candidates.append(
            (
                "df.index",
                candidate_index
            )
        )


# ------------------------------------------------------------
# Accept candidate ONLY when length is compatible
# ------------------------------------------------------------

for source_name, source_values in timestamp_candidates:

    try:

        candidate_dates = pd.DatetimeIndex(
            pd.to_datetime(
                source_values,
                errors="coerce"
            )
        )

        if (
            len(candidate_dates)
            not in
            [
                len(series),
                len(diff_series)
            ]
        ):

            continue

        if candidate_dates.isna().any():

            continue

        if candidate_dates.duplicated().any():

            continue

        dates_prophet = (
            candidate_dates
        )

        prophet_date_source = (
            source_name
        )

        break

    except Exception:

        continue


# ------------------------------------------------------------
# Search DataFrame timestamp columns
# ------------------------------------------------------------

if (
    dates_prophet is None
    and
    "df" in globals()
    and
    isinstance(
        df,
        pd.DataFrame
    )
):

    preferred_date_columns = [

        "timestamp",
        "Timestamp",
        "TIMESTAMP",

        "datetime",
        "Datetime",
        "DATETIME",

        "date",
        "Date",
        "DATE",

        "time",
        "Time",
        "TIME",

        "data",
        "Data",
        "DATA",

        "ds"
    ]


    for column in preferred_date_columns:

        if column not in df.columns:

            continue

        try:

            candidate_dates = pd.DatetimeIndex(
                pd.to_datetime(
                    df[column],
                    errors="coerce"
                )
            )

            if (
                len(candidate_dates)
                in
                [
                    len(series),
                    len(diff_series)
                ]
                and
                not candidate_dates.isna().any()
                and
                not candidate_dates.duplicated().any()
            ):

                dates_prophet = (
                    candidate_dates
                )

                prophet_date_source = (
                    f"df['{column}']"
                )

                break

        except Exception:

            continue


# ------------------------------------------------------------
# Search other plausible datetime columns
# ------------------------------------------------------------

if (
    dates_prophet is None
    and
    "df" in globals()
    and
    isinstance(
        df,
        pd.DataFrame
    )
):

    for column in df.columns:

        column_data = (
            df[column]
        )

        if not (
            pd.api.types
            .is_datetime64_any_dtype(
                column_data
            )
            or
            pd.api.types
            .is_object_dtype(
                column_data
            )
            or
            pd.api.types
            .is_string_dtype(
                column_data
            )
        ):

            continue

        try:

            candidate_dates = pd.DatetimeIndex(
                pd.to_datetime(
                    column_data,
                    errors="coerce"
                )
            )

            if (
                len(candidate_dates)
                in
                [
                    len(series),
                    len(diff_series)
                ]
                and
                not candidate_dates.isna().any()
                and
                not candidate_dates.duplicated().any()
            ):

                dates_prophet = (
                    candidate_dates
                )

                prophet_date_source = (
                    f"df['{column}']"
                )

                break

        except Exception:

            continue


# ------------------------------------------------------------
# Final fallback
# ------------------------------------------------------------

if dates_prophet is None:

    warnings.warn(

        "No compatible original timestamp vector was found. "
        "A regular hourly index will be reconstructed for "
        "Prophet."
    )

    dates_prophet = pd.date_range(

        start=
            "2000-01-01 00:00:00",

        periods=
            len(series),

        freq=
            "h"
    )

    prophet_date_source = (
        "reconstructed hourly index"
    )

    PROPHET_INDEX_RECONSTRUCTED = True


dates_prophet = pd.DatetimeIndex(
    dates_prophet
)


print(
    "Prophet timestamp source:",
    prophet_date_source
)

print(
    "Timestamp observations:",
    len(dates_prophet)
)

print(
    "Series observations:",
    len(series)
)

print(
    "Difference observations:",
    len(diff_series)
)

print(
    "Prophet index reconstructed:",
    PROPHET_INDEX_RECONSTRUCTED
)


if not dates_prophet.is_monotonic_increasing:

    raise ValueError(
        "Prophet timestamps must be chronologically ordered."
    )


if dates_prophet.duplicated().any():

    raise ValueError(
        "Duplicate timestamps found in Prophet input."
    )


if (
    len(dates_prophet)
    ==
    len(series)
):

    diff_dates_prophet = (
        dates_prophet[
            1:
        ]
    )

elif (
    len(dates_prophet)
    ==
    len(diff_series)
):

    diff_dates_prophet = (
        dates_prophet.copy()
    )

else:

    raise ValueError(
        "Prophet timestamp length is incompatible."
    )


if (
    len(diff_dates_prophet)
    !=
    len(diff_series)
):

    raise RuntimeError(
        "Prophet timestamp/difference alignment failed."
    )


timestamp_deltas = (

    pd.Series(
        diff_dates_prophet
    )

    .diff()

    .dropna()
)


sampling_interval = (
    timestamp_deltas
    .median()
)


if (
    pd.isna(sampling_interval)
    or
    sampling_interval
    <=
    pd.Timedelta(0)
):

    raise ValueError(
        "Invalid Prophet sampling interval."
    )


n_irregular = int(
    (
        timestamp_deltas
        !=
        sampling_interval
    ).sum()
)


print(
    "Prophet sampling interval:",
    sampling_interval
)

print(
    "Irregular intervals:",
    n_irregular
)


# ============================================================
# 17. PROPHET — TRAINING
# ============================================================

prophet_train_df = pd.DataFrame({

    "ds":
        diff_dates_prophet[
            :train_size
        ],

    "y":
        np.asarray(
            diff_series[
                :train_size
            ],
            dtype=float
        ).reshape(-1)
})


prophet_train_df = (

    prophet_train_df

    .replace(
        [
            np.inf,
            -np.inf
        ],
        np.nan
    )

    .dropna()

    .reset_index(
        drop=True
    )
)


prophet_model = Prophet(

    growth="linear",

    daily_seasonality=True,

    weekly_seasonality=True,

    yearly_seasonality=False
)


prophet_model.fit(
    prophet_train_df
)


# ============================================================
# 18. PROPHET — FIXED-ORIGIN VALIDATION
# ============================================================

validation_start_prophet = (
    train_size
    + WINDOW_ARIMA
)


prophet_validation_dates = (
    diff_dates_prophet[
        validation_start_prophet:
    ]
)


actual_diff_prophet = np.asarray(

    diff_series[
        validation_start_prophet:
    ],

    dtype=float

).reshape(-1)


prophet_validation_df = pd.DataFrame({

    "ds":
        prophet_validation_dates
})


prophet_validation_prediction = (
    prophet_model.predict(
        prophet_validation_df
    )
)


pred_diff_prophet = (

    prophet_validation_prediction[
        "yhat"
    ]

    .to_numpy(
        dtype=float
    )
)


base_idx_prophet = (
    train_size
    + WINDOW_ARIMA
)


base_value_prophet = float(
    series[
        base_idx_prophet
    ]
)


y_real_prophet_tb = (

    base_value_prophet

    +

    np.cumsum(
        actual_diff_prophet
    )

) / 1e12


y_pred_prophet_tb = (

    base_value_prophet

    +

    np.cumsum(
        pred_diff_prophet
    )

) / 1e12


prophet_metrics = calcular_metricas(
    y_real_prophet_tb,
    y_pred_prophet_tb
)


prophet_metrics.update({

    "Modelo":
        "Prophet",

    "Seed":
        np.nan,

    "Epochs_executed":
        np.nan,

    "N_validation":
        len(
            y_real_prophet_tb
        ),

    "base_index":
        base_idx_prophet
})


print(
    "\nPROPHET VALIDATION RESULTS"
)


for metric in metricas_exibir:

    print(
        f"{metric}: "
        f"{prophet_metrics[metric]:.6f}"
    )


# ============================================================
# 19. ARIMA — FUTURE FORECAST
# ============================================================

diff_full = np.asarray(
    diff_series,
    dtype=float
).reshape(-1)


arima_final_model = ARIMA(

    diff_full,

    order=
        BEST_ARIMA_ORDER,

    enforce_stationarity=True,

    enforce_invertibility=True
)


arima_final_result = (
    arima_final_model.fit()
)


arima_future_diff = np.asarray(

    arima_final_result.forecast(
        steps=
            FORECAST_STEPS_ROBUSTEZ
    )

).reshape(-1)


if not np.all(np.isfinite(arima_future_diff)):
    raise RuntimeError(
        "ARIMA generated non-finite future predictions."
    )


arima_forecast_tb = (

    float(
        series[-1]
    )

    +

    np.cumsum(
        arima_future_diff
    )

) / 1e12


if not np.all(np.isfinite(arima_forecast_tb)):
    raise RuntimeError(
        "ARIMA cumulative reconstruction generated non-finite values."
    )


print(
    f"\nARIMA {FORECAST_DAYS_ROBUSTEZ}-DAY FORECAST"
)
print("Selected model:", arima_label)
print(
    "Initial observed:",
    f"{float(series[-1]) / 1e12:.3f} TB"
)
print(
    "Final forecast:",
    f"{arima_forecast_tb[-1]:.3f} TB"
)
print(
    "Forecast range:",
    f"{np.min(arima_forecast_tb):.3f} – "
    f"{np.max(arima_forecast_tb):.3f} TB"
)


# ============================================================
# 20. ETS — FUTURE FORECAST
# ============================================================

ets_final_model = build_ets(
    diff_full
)


ets_final_result = (
    ets_final_model.fit(
        optimized=True
    )
)


ets_future_diff = np.asarray(

    ets_final_result.forecast(
        FORECAST_STEPS_ROBUSTEZ
    ),

    dtype=float

).reshape(-1)


if not np.all(
    np.isfinite(
        ets_future_diff
    )
):

    raise RuntimeError(
        "ETS generated non-finite future predictions."
    )


ets_forecast_tb = (

    float(
        series[-1]
    )

    +

    np.cumsum(
        ets_future_diff
    )

) / 1e12


print(
    f"\nETS {FORECAST_DAYS_ROBUSTEZ}-DAY FORECAST"
)


print(
    "Final forecast:",
    f"{ets_forecast_tb[-1]:.3f} TB"
)


# ============================================================
# 21. PROPHET — FUTURE FORECAST
# ============================================================

prophet_full_df = pd.DataFrame({

    "ds":
        diff_dates_prophet,

    "y":
        np.asarray(
            diff_series,
            dtype=float
        ).reshape(-1)
})


prophet_full_df = (

    prophet_full_df

    .replace(
        [
            np.inf,
            -np.inf
        ],
        np.nan
    )

    .dropna()

    .reset_index(
        drop=True
    )
)


prophet_final_model = Prophet(

    growth="linear",

    daily_seasonality=True,

    weekly_seasonality=True,

    yearly_seasonality=False
)


prophet_final_model.fit(
    prophet_full_df
)


last_prophet_date = pd.to_datetime(
    diff_dates_prophet[
        -1
    ]
)


prophet_future_dates = pd.date_range(

    start=
        last_prophet_date
        +
        sampling_interval,

    periods=
        FORECAST_STEPS_ROBUSTEZ,

    freq=
        sampling_interval
)


prophet_future_df = pd.DataFrame({

    "ds":
        prophet_future_dates
})


prophet_future_prediction = (
    prophet_final_model.predict(
        prophet_future_df
    )
)


prophet_future_diff = (

    prophet_future_prediction[
        "yhat"
    ]

    .to_numpy(
        dtype=float
    )
)


prophet_forecast_tb = (

    float(
        series[-1]
    )

    +

    np.cumsum(
        prophet_future_diff
    )

) / 1e12


# ============================================================
# 22. COMPLETE VALIDATION DATAFRAME
# ============================================================

df_repeticoes = pd.DataFrame(
    resultados_seeds
)


df_repeticoes = pd.concat(

    [
        df_repeticoes,

        pd.DataFrame(
            [
                arima_metrics,
                ets_metrics,
                prophet_metrics
            ]
        )
    ],

    ignore_index=True
)


cols = [

    "Modelo",
    "Seed",
    "R2",
    "D2_Pinball",
    "Pinball_Loss_TB",
    "RMSE_TB",
    "MAE_TB",
    "MSE_TB2",
    "Median_AE_TB",
    "Max_Error_TB",
    "MAPE_pct",
    "sMAPE_pct",
    "Explained_Variance",
    "KS_statistic",
    "KS_pvalue",
    "Epochs_executed",
    "N_validation",
    "base_index"
]


df_repeticoes = (
    df_repeticoes[
        cols
    ]
)


display(
    df_repeticoes
)


# ============================================================
# 23. NEURAL METRIC SUMMARY
# ============================================================

metric_cols = [

    "R2",
    "D2_Pinball",
    "Pinball_Loss_TB",
    "RMSE_TB",
    "MAE_TB",
    "MSE_TB2",
    "Median_AE_TB",
    "Max_Error_TB",
    "MAPE_pct",
    "sMAPE_pct",
    "Explained_Variance",
    "KS_statistic"
]


df_neural = (
    df_repeticoes[
        df_repeticoes[
            "Modelo"
        ].isin(
            neural_models
        )
    ]
)


df_validation_summary = (

    df_neural

    .groupby(
        "Modelo"
    )[metric_cols]

    .agg(
        [
            "mean",
            "std"
        ]
    )
)


display(
    df_validation_summary
)


# ============================================================
# 24. PUBLICATION VALIDATION TABLE
# ============================================================

publication_models = [

    "MLP",
    "LSTM",
    "GRU",
    "PINN",
    "TFKAN",
    "MOE",
    arima_label,
    "ETS",
    "Prophet"
]


tabela_validacao = pd.DataFrame(
    index=
        publication_models
)


for metric in metric_cols:

    formatted_values = []

    for modelo in publication_models:

        if modelo in neural_models:

            subset = (
                df_neural[
                    df_neural[
                        "Modelo"
                    ] == modelo
                ][metric]
                .to_numpy(
                    dtype=float
                )
            )

            mean_value = np.mean(
                subset
            )

            std_value = (
                safe_scalar_std(
                    subset
                )
            )

            formatted_values.append(
                f"{mean_value:.4f} ± "
                f"{std_value:.4f}"
            )

        elif modelo == arima_label:

            formatted_values.append(
                f"{arima_metrics[metric]:.4f}"
            )

        elif modelo == "ETS":

            formatted_values.append(
                f"{ets_metrics[metric]:.4f}"
            )

        elif modelo == "Prophet":

            formatted_values.append(
                f"{prophet_metrics[metric]:.4f}"
            )

    tabela_validacao[
        metric
    ] = (
        formatted_values
    )


ks_pvalue_publication = []


for modelo in publication_models:

    if modelo in neural_models:

        p_values = (
            df_neural[
                df_neural[
                    "Modelo"
                ] == modelo
            ][
                "KS_pvalue"
            ]
        )

        ks_pvalue_publication.append(
            f"median="
            f"{p_values.median():.6g}"
        )

    elif modelo == arima_label:

        ks_pvalue_publication.append(
            f"{arima_metrics['KS_pvalue']:.6g}"
        )

    elif modelo == "ETS":

        ks_pvalue_publication.append(
            f"{ets_metrics['KS_pvalue']:.6g}"
        )

    elif modelo == "Prophet":

        ks_pvalue_publication.append(
            f"{prophet_metrics['KS_pvalue']:.6g}"
        )


tabela_validacao[
    "KS_pvalue"
] = (
    ks_pvalue_publication
)


tabela_validacao.index.name = (
    "Modelo"
)


display(
    tabela_validacao
)


# ============================================================
# 25. KS SUMMARY
# ============================================================

ks_summary_rows = []


for modelo in neural_models:

    subset = (
        df_neural[
            df_neural[
                "Modelo"
            ] == modelo
        ]
    )

    ks_values = subset[
        "KS_statistic"
    ].to_numpy(dtype=float)

    p_values = subset[
        "KS_pvalue"
    ].to_numpy(dtype=float)

    ks_summary_rows.append({

        "Modelo":
            modelo,

        "Type":
            f"{len(SEEDS)} stochastic runs",

        "KS_mean":
            np.mean(ks_values),

        "KS_std":
            safe_scalar_std(
                ks_values
            ),

        "KS_min":
            np.min(ks_values),

        "KS_max":
            np.max(ks_values),

        "p_median":
            np.median(p_values),

        "p_min":
            np.min(p_values),

        "p_max":
            np.max(p_values),

        "Reject_H0_p_lt_0.05":
            int(
                np.sum(
                    p_values < 0.05
                )
            ),

        "N_runs":
            len(p_values)
    })


for baseline_name, baseline_metrics in [

    (
        arima_label,
        arima_metrics
    ),

    (
        "ETS",
        ets_metrics
    ),

    (
        "Prophet",
        prophet_metrics
    )
]:

    ks_summary_rows.append({

        "Modelo":
            baseline_name,

        "Type":
            "deterministic baseline",

        "KS_mean":
            baseline_metrics[
                "KS_statistic"
            ],

        "KS_std":
            np.nan,

        "KS_min":
            baseline_metrics[
                "KS_statistic"
            ],

        "KS_max":
            baseline_metrics[
                "KS_statistic"
            ],

        "p_median":
            baseline_metrics[
                "KS_pvalue"
            ],

        "p_min":
            baseline_metrics[
                "KS_pvalue"
            ],

        "p_max":
            baseline_metrics[
                "KS_pvalue"
            ],

        "Reject_H0_p_lt_0.05":
            int(
                baseline_metrics[
                    "KS_pvalue"
                ]
                < 0.05
            ),

        "N_runs":
            1
    })


df_ks_summary = pd.DataFrame(
    ks_summary_rows
)


display(
    df_ks_summary
)


# ============================================================
# 26. DIAGNOSTIC SUMMARY
# ============================================================

diagnostic_summary = {}


for modelo in neural_models:

    pred_matrix = np.vstack(
        [
            validation_predictions_seeds[
                modelo
            ][seed]

            for seed in SEEDS
        ]
    )

    observed_model = (
        validation_observed[
            modelo
        ]
    )

    pred_mean = np.mean(
        pred_matrix,
        axis=0
    )

    pred_std = safe_std(
        pred_matrix,
        axis=0
    )

    ks_ensemble = ks_2samp(
        observed_model,
        pred_mean
    )

    diagnostic_summary[
        modelo
    ] = {

        "pred_matrix":
            pred_matrix,

        "observed":
            observed_model,

        "pred_mean":
            pred_mean,

        "pred_std":
            pred_std,

        "KS_ensemble":
            float(
                ks_ensemble.statistic
            ),

        "KS_ensemble_pvalue":
            float(
                ks_ensemble.pvalue
            )
    }


for name, observed_base, predicted_base, metrics_base in [

    (
        "ARIMA",
        y_real_arima_tb,
        y_pred_arima_tb,
        arima_metrics
    ),

    (
        "ETS",
        y_real_ets_tb,
        y_pred_ets_tb,
        ets_metrics
    ),

    (
        "Prophet",
        y_real_prophet_tb,
        y_pred_prophet_tb,
        prophet_metrics
    )
]:

    diagnostic_summary[
        name
    ] = {

        "observed":
            observed_base.copy(),

        "pred_mean":
            predicted_base.copy(),

        "pred_std":
            np.zeros_like(
                predicted_base
            ),

        "KS_ensemble":
            metrics_base[
                "KS_statistic"
            ],

        "KS_ensemble_pvalue":
            metrics_base[
                "KS_pvalue"
            ]
    }


# ============================================================
# 27. COMMON PDF/CDF GRID
# ============================================================

observed = (
    diagnostic_summary[
        "MLP"
    ][
        "observed"
    ]
)


all_values = [
    observed
]


for modelo in neural_models:

    all_values.append(

        diagnostic_summary[
            modelo
        ][
            "pred_matrix"
        ].reshape(-1)
    )


all_values.extend(
    [
        y_pred_arima_tb,
        y_pred_ets_tb,
        y_pred_prophet_tb
    ]
)


all_values = np.concatenate(
    all_values
)


x_grid = np.linspace(

    np.min(
        all_values
    ),

    np.max(
        all_values
    ),

    500
)


# ============================================================
# 28. PDF
# ============================================================

kde_observed = gaussian_kde(
    observed
)


pdf_observed = kde_observed(
    x_grid
)


plt.figure(
    figsize=(
        12,
        7
    )
)


plt.plot(
    x_grid,
    pdf_observed,
    linewidth=2.5,
    label="Observed"
)


for modelo in neural_models:

    matrix = (
        diagnostic_summary[
            modelo
        ][
            "pred_matrix"
        ]
    )

    pdf_seed_list = []

    for i in range(
        matrix.shape[0]
    ):

        kde_seed = gaussian_kde(
            matrix[i]
        )

        pdf_seed_list.append(
            kde_seed(
                x_grid
            )
        )

    pdf_seed_matrix = np.vstack(
        pdf_seed_list
    )

    pdf_mean = np.mean(
        pdf_seed_matrix,
        axis=0
    )

    pdf_std = safe_std(
        pdf_seed_matrix,
        axis=0
    )

    diagnostic_summary[
        modelo
    ][
        "pdf_mean"
    ] = pdf_mean

    diagnostic_summary[
        modelo
    ][
        "pdf_std"
    ] = pdf_std

    line, = plt.plot(
        x_grid,
        pdf_mean,
        linewidth=2,
        label=f"{modelo} — mean"
    )

    plt.fill_between(

        x_grid,

        np.maximum(
            pdf_mean
            - pdf_std,
            0
        ),

        pdf_mean
        + pdf_std,

        alpha=0.15,

        color=
            line.get_color()
    )


baseline_pdf = {}


for name, values, linestyle in [

    (
        arima_label,
        y_pred_arima_tb,
        "--"
    ),

    (
        "ETS",
        y_pred_ets_tb,
        "-."
    ),

    (
        "Prophet",
        y_pred_prophet_tb,
        ":"
    )
]:

    kde_base = gaussian_kde(
        values
    )

    pdf_base = kde_base(
        x_grid
    )

    baseline_pdf[
        name
    ] = pdf_base

    key = (
        "ARIMA"
        if name == arima_label
        else name
    )

    diagnostic_summary[
        key
    ][
        "pdf_mean"
    ] = pdf_base

    diagnostic_summary[
        key
    ][
        "pdf_std"
    ] = np.zeros_like(
        pdf_base
    )

    plt.plot(

        x_grid,

        pdf_base,

        linewidth=2,

        linestyle=
            linestyle,

        label=
            name
    )


plt.xlabel(
    "Storage (TB)"
)

plt.ylabel(
    "Probability density"
)

plt.title(

    "Probability Density Function (PDF)\n"

    f"Neural models: mean ± 1 SD across "
    f"{len(SEEDS)} runs; "

    "ARIMA, ETS and Prophet: deterministic baselines"
)

plt.legend()

plt.grid(
    alpha=0.25
)

plt.tight_layout()


plt.savefig(

    os.path.join(
        RESULTS_DIR,
        "PDF_validation_NN_MOE_ARIMA_ETS_PROPHET.png"
    ),

    dpi=300,

    bbox_inches="tight"
)


plt.show()


# ============================================================
# 29. CDF
# ============================================================

def empirical_cdf_on_grid(
    values,
    grid
):

    sorted_values = np.sort(
        np.asarray(
            values
        )
    )

    return (
        np.searchsorted(
            sorted_values,
            grid,
            side="right"
        )
        /
        len(
            sorted_values
        )
    )


cdf_observed = empirical_cdf_on_grid(
    observed,
    x_grid
)


plt.figure(
    figsize=(
        12,
        7
    )
)


plt.plot(
    x_grid,
    cdf_observed,
    linewidth=2.5,
    label="Observed"
)


for modelo in neural_models:

    matrix = (
        diagnostic_summary[
            modelo
        ][
            "pred_matrix"
        ]
    )

    cdf_seed_list = []

    for i in range(
        matrix.shape[0]
    ):

        cdf_seed_list.append(

            empirical_cdf_on_grid(
                matrix[i],
                x_grid
            )
        )

    cdf_seed_matrix = np.vstack(
        cdf_seed_list
    )

    cdf_mean = np.mean(
        cdf_seed_matrix,
        axis=0
    )

    cdf_std = safe_std(
        cdf_seed_matrix,
        axis=0
    )

    diagnostic_summary[
        modelo
    ][
        "cdf_mean"
    ] = cdf_mean

    diagnostic_summary[
        modelo
    ][
        "cdf_std"
    ] = cdf_std

    line, = plt.plot(

        x_grid,

        cdf_mean,

        linewidth=2,

        label=
            f"{modelo} — mean"
    )

    plt.fill_between(

        x_grid,

        np.clip(
            cdf_mean
            - cdf_std,
            0,
            1
        ),

        np.clip(
            cdf_mean
            + cdf_std,
            0,
            1
        ),

        alpha=0.15,

        color=
            line.get_color()
    )


baseline_cdf = {}


for name, values, linestyle in [

    (
        arima_label,
        y_pred_arima_tb,
        "--"
    ),

    (
        "ETS",
        y_pred_ets_tb,
        "-."
    ),

    (
        "Prophet",
        y_pred_prophet_tb,
        ":"
    )
]:

    cdf_base = empirical_cdf_on_grid(
        values,
        x_grid
    )

    baseline_cdf[
        name
    ] = cdf_base

    key = (
        "ARIMA"
        if name == arima_label
        else name
    )

    diagnostic_summary[
        key
    ][
        "cdf_mean"
    ] = cdf_base

    diagnostic_summary[
        key
    ][
        "cdf_std"
    ] = np.zeros_like(
        cdf_base
    )

    plt.plot(

        x_grid,

        cdf_base,

        linewidth=2,

        linestyle=
            linestyle,

        label=
            name
    )


plt.xlabel(
    "Storage (TB)"
)

plt.ylabel(
    "Cumulative probability"
)

plt.title(

    "Cumulative Distribution Function (CDF)\n"

    f"Neural models: mean ± 1 SD across "
    f"{len(SEEDS)} runs; "

    "ARIMA, ETS and Prophet: deterministic baselines"
)

plt.legend()

plt.grid(
    alpha=0.25
)

plt.tight_layout()


plt.savefig(

    os.path.join(
        RESULTS_DIR,
        "CDF_validation_NN_MOE_ARIMA_ETS_PROPHET.png"
    ),

    dpi=300,

    bbox_inches="tight"
)


plt.show()


# ============================================================
# 30. RESIDUAL ACF
# ============================================================
# Residuals are defined as observed - predicted.  This is a
# diagnostic of remaining temporal dependence; unlike the ACF
# of cumulative storage levels, it is not dominated by the
# persistence inherent in the reconstructed series.

plt.figure(figsize=(12, 7))

# Neural models: residual ACF for every seed, summarized as mean ± SD
for modelo in neural_models:

    matrix = diagnostic_summary[modelo]["pred_matrix"]
    observed_model = np.asarray(
        diagnostic_summary[modelo]["observed"],
        dtype=float
    )

    acf_seed_list = []

    for i in range(matrix.shape[0]):

        predicted = np.asarray(matrix[i], dtype=float)
        residuals = observed_model - predicted
        residuals = residuals[np.isfinite(residuals)]

        if len(residuals) <= MAX_LAG_ACF:
            raise RuntimeError(
                f"Not enough residual observations for {modelo} ACF."
            )

        acf_seed_list.append(
            acf(
                residuals,
                nlags=MAX_LAG_ACF,
                fft=True
            )
        )

    acf_seed_matrix = np.vstack(acf_seed_list)
    acf_mean = np.mean(acf_seed_matrix, axis=0)
    acf_std = safe_std(acf_seed_matrix, axis=0)

    diagnostic_summary[modelo]["acf_mean"] = acf_mean
    diagnostic_summary[modelo]["acf_std"] = acf_std

    lags = np.arange(len(acf_mean))

    line, = plt.plot(
        lags,
        acf_mean,
        linewidth=2,
        marker="o",
        markersize=3,
        label=f"{modelo} — mean"
    )

    plt.fill_between(
        lags,
        acf_mean - acf_std,
        acf_mean + acf_std,
        alpha=0.15,
        color=line.get_color()
    )


# Deterministic baselines
baseline_acf = {}

baseline_residual_data = [
    (arima_label, "ARIMA", y_real_arima_tb, y_pred_arima_tb, "--"),
    ("ETS", "ETS", y_real_ets_tb, y_pred_ets_tb, "-."),
    ("Prophet", "Prophet", y_real_prophet_tb, y_pred_prophet_tb, ":")
]

for name, key, observed_base, predicted_base, linestyle in baseline_residual_data:

    residuals = (
        np.asarray(observed_base, dtype=float)
        - np.asarray(predicted_base, dtype=float)
    )
    residuals = residuals[np.isfinite(residuals)]

    if len(residuals) <= MAX_LAG_ACF:
        raise RuntimeError(
            f"Not enough residual observations for {name} ACF."
        )

    acf_base = acf(
        residuals,
        nlags=MAX_LAG_ACF,
        fft=True
    )

    baseline_acf[name] = acf_base
    diagnostic_summary[key]["acf_mean"] = acf_base
    diagnostic_summary[key]["acf_std"] = np.zeros_like(acf_base)

    lags_base = np.arange(len(acf_base))

    plt.plot(
        lags_base,
        acf_base,
        linewidth=2,
        linestyle=linestyle,
        marker="o",
        markersize=3,
        label=name
    )


# Approximate 95% white-noise reference bounds.
# These are visual reference limits, not simultaneous confidence bands.
n_acf = min(
    len(diagnostic_summary[m]["observed"])
    for m in neural_models
)
acf_confidence = 1.96 / np.sqrt(n_acf)

plt.axhline(acf_confidence, linestyle="--", linewidth=1)
plt.axhline(-acf_confidence, linestyle="--", linewidth=1)
plt.axhline(0, linewidth=1)

plt.xlabel("Lag (hours)")
plt.ylabel("Residual autocorrelation")
plt.title(
    "Residual Autocorrelation Function (ACF)\n"
    f"Neural models: mean ± 1 SD across {len(SEEDS)} runs; "
    "ARIMA, ETS and Prophet: deterministic baselines"
)
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "ACF_residuals_NN_MOE_ARIMA_ETS_PROPHET.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 31. AGGREGATE FUTURE FORECASTS
# ============================================================

forecast_summary = {}

forecast_final_rows = []


for modelo in neural_models:

    matrix = np.vstack(
        [
            forecasts_seeds[
                modelo
            ][seed]

            for seed in SEEDS
        ]
    )

    mean_forecast = np.mean(
        matrix,
        axis=0
    )

    std_forecast = safe_std(
        matrix,
        axis=0
    )

    median_forecast = np.median(
        matrix,
        axis=0
    )

    min_forecast = np.min(
        matrix,
        axis=0
    )

    max_forecast = np.max(
        matrix,
        axis=0
    )

    p025_forecast = np.percentile(
        matrix,
        2.5,
        axis=0
    )

    p975_forecast = np.percentile(
        matrix,
        97.5,
        axis=0
    )

    forecast_summary[
        modelo
    ] = {

        "matrix":
            matrix,

        "mean":
            mean_forecast,

        "std":
            std_forecast,

        "median":
            median_forecast,

        "min":
            min_forecast,

        "max":
            max_forecast,

        "p025":
            p025_forecast,

        "p975":
            p975_forecast
    }

    final_values = (
        matrix[
            :,
            -1
        ]
    )

    forecast_final_rows.append({

        "Modelo":
            modelo,

        "Mean_Final_TB":
            np.mean(
                final_values
            ),

        "Std_Final_TB":
            safe_scalar_std(
                final_values
            ),

        "Median_Final_TB":
            np.median(
                final_values
            ),

        "P2.5_Final_TB":
            np.percentile(
                final_values,
                2.5
            ),

        "P97.5_Final_TB":
            np.percentile(
                final_values,
                97.5
            ),

        "Min_Final_TB":
            np.min(
                final_values
            ),

        "Max_Final_TB":
            np.max(
                final_values
            )
    })


# ------------------------------------------------------------
# Deterministic baseline forecasts
# ------------------------------------------------------------

baseline_forecasts = [

    (
        arima_label,
        "ARIMA",
        arima_forecast_tb
    ),

    (
        "ETS",
        "ETS",
        ets_forecast_tb
    ),

    (
        "Prophet",
        "Prophet",
        prophet_forecast_tb
    )
]


for display_name, key, trajectory in baseline_forecasts:

    forecast_summary[
        key
    ] = {

        "matrix":
            trajectory.reshape(
                1,
                -1
            ),

        "mean":
            trajectory,

        "std":
            np.zeros_like(
                trajectory
            ),

        "median":
            trajectory,

        "min":
            trajectory,

        "max":
            trajectory,

        "p025":
            trajectory,

        "p975":
            trajectory
    }

    forecast_final_rows.append({

        "Modelo":
            display_name,

        "Mean_Final_TB":
            float(
                trajectory[-1]
            ),

        "Std_Final_TB":
            np.nan,

        "Median_Final_TB":
            float(
                trajectory[-1]
            ),

        "P2.5_Final_TB":
            np.nan,

        "P97.5_Final_TB":
            np.nan,

        "Min_Final_TB":
            float(
                trajectory[-1]
            ),

        "Max_Final_TB":
            float(
                trajectory[-1]
            )
    })


df_forecast_final = pd.DataFrame(
    forecast_final_rows
)


display(
    df_forecast_final
)


# ============================================================
# 32. PUBLICATION FORECAST TABLE
# ============================================================

tabela_forecast = (
    df_forecast_final.copy()
)


def is_deterministic_baseline(model_name):

    return (
        str(
            model_name
        ).startswith(
            "ARIMA"
        )
        or
        model_name
        in
        [
            "ETS",
            "Prophet"
        ]
    )


def format_forecast_mean_sd(row):

    if is_deterministic_baseline(
        row[
            "Modelo"
        ]
    ):

        return (
            f"{row['Mean_Final_TB']:.3f}"
        )

    return (
        f"{row['Mean_Final_TB']:.3f}"
        " ± "
        f"{row['Std_Final_TB']:.3f}"
    )


def format_forecast_range(row):

    if is_deterministic_baseline(
        row[
            "Modelo"
        ]
    ):

        return "—"

    return (
        f"{row['Min_Final_TB']:.3f}"
        " – "
        f"{row['Max_Final_TB']:.3f}"
    )


def format_forecast_percentile(row):

    if is_deterministic_baseline(
        row[
            "Modelo"
        ]
    ):

        return "—"

    return (
        f"{row['P2.5_Final_TB']:.3f}"
        " – "
        f"{row['P97.5_Final_TB']:.3f}"
    )


tabela_forecast[
    "Mean_SD_TB"
] = tabela_forecast.apply(
    format_forecast_mean_sd,
    axis=1
)


tabela_forecast[
    "Min_Max_TB"
] = tabela_forecast.apply(
    format_forecast_range,
    axis=1
)


tabela_forecast[
    "P2.5_P97.5_TB"
] = tabela_forecast.apply(
    format_forecast_percentile,
    axis=1
)


display(

    tabela_forecast[
        [
            "Modelo",
            "Mean_SD_TB",
            "Min_Max_TB",
            "P2.5_P97.5_TB"
        ]
    ]
)


# ============================================================
# 33. FUTURE FORECAST FIGURE
# ============================================================

hours = np.arange(
    1,
    FORECAST_STEPS_ROBUSTEZ
    + 1
)


days = (
    hours
    / 24
)


plt.figure(
    figsize=(
        14,
        7
    )
)


for modelo in neural_models:

    mean = (
        forecast_summary[
            modelo
        ][
            "mean"
        ]
    )

    std = (
        forecast_summary[
            modelo
        ][
            "std"
        ]
    )

    line, = plt.plot(

        days,

        mean,

        linewidth=2,

        label=
            f"{modelo} — mean"
    )

    plt.fill_between(

        days,

        mean
        - std,

        mean
        + std,

        alpha=0.15,

        color=
            line.get_color()
    )


plt.plot(

    days,

    arima_forecast_tb,

    linewidth=2.2,

    linestyle="--",

    label=
        arima_label
)


plt.plot(

    days,

    ets_forecast_tb,

    linewidth=2.2,

    linestyle="-.",

    label="ETS"
)


plt.plot(

    days,

    prophet_forecast_tb,

    linewidth=2.2,

    linestyle=":",

    label="Prophet"
)


last_observed_tb = (
    float(
        series[-1]
    )
    / 1e12
)


plt.axhline(

    last_observed_tb,

    linestyle="--",

    linewidth=1.5,

    label=(
        "Last observed "
        f"({last_observed_tb:.3f} TB)"
    )
)


plt.xlabel(
    "Forecast horizon (days)"
)

plt.ylabel(
    "Storage (TB)"
)

plt.title(

    f"{FORECAST_DAYS_ROBUSTEZ}-day storage forecast\n"

    f"Neural models: mean ± 1 SD across "
    f"{len(SEEDS)} runs; "

    "ARIMA, ETS and Prophet: deterministic baselines"
)

plt.legend()

plt.grid(
    alpha=0.25
)

plt.tight_layout()


plt.savefig(

    os.path.join(
        RESULTS_DIR,
        "forecast_NN_MOE_ARIMA_ETS_PROPHET.png"
    ),

    dpi=300,

    bbox_inches="tight"
)


plt.show()


# ============================================================
# 34. ALL FORECAST TRAJECTORIES
# ============================================================

forecast_rows = []


for modelo in neural_models:

    for seed in SEEDS:

        trajectory = (
            forecasts_seeds[
                modelo
            ][seed]
        )

        for step, value in enumerate(
            trajectory,
            start=1
        ):

            forecast_rows.append({

                "Modelo":
                    modelo,

                "Seed":
                    seed,

                "Step_hour":
                    step,

                "Day":
                    step / 24,

                "Forecast_TB":
                    float(value)
            })


for display_name, trajectory in [

    (
        arima_label,
        arima_forecast_tb
    ),

    (
        "ETS",
        ets_forecast_tb
    ),

    (
        "Prophet",
        prophet_forecast_tb
    )
]:

    for step, value in enumerate(
        trajectory,
        start=1
    ):

        forecast_rows.append({

            "Modelo":
                display_name,

            "Seed":
                np.nan,

            "Step_hour":
                step,

            "Day":
                step / 24,

            "Forecast_TB":
                float(value)
        })


df_forecasts_all = pd.DataFrame(
    forecast_rows
)


# ============================================================
# 35. FORECAST TRAJECTORY SUMMARY
# ============================================================

trajectory_summary_rows = []


for modelo in neural_models:

    s = forecast_summary[
        modelo
    ]

    for step in range(
        FORECAST_STEPS_ROBUSTEZ
    ):

        trajectory_summary_rows.append({

            "Modelo":
                modelo,

            "Step_hour":
                step + 1,

            "Day":
                (
                    step + 1
                )
                / 24,

            "Mean_TB":
                s["mean"][step],

            "Std_TB":
                s["std"][step],

            "Median_TB":
                s["median"][step],

            "Min_TB":
                s["min"][step],

            "Max_TB":
                s["max"][step],

            "P2.5_TB":
                s["p025"][step],

            "P97.5_TB":
                s["p975"][step]
        })


for display_name, trajectory in [

    (
        arima_label,
        arima_forecast_tb
    ),

    (
        "ETS",
        ets_forecast_tb
    ),

    (
        "Prophet",
        prophet_forecast_tb
    )
]:

    for step in range(
        FORECAST_STEPS_ROBUSTEZ
    ):

        value = float(
            trajectory[
                step
            ]
        )

        trajectory_summary_rows.append({

            "Modelo":
                display_name,

            "Step_hour":
                step + 1,

            "Day":
                (
                    step + 1
                )
                / 24,

            "Mean_TB":
                value,

            "Std_TB":
                np.nan,

            "Median_TB":
                value,

            "Min_TB":
                value,

            "Max_TB":
                value,

            "P2.5_TB":
                np.nan,

            "P97.5_TB":
                np.nan
        })


df_forecast_trajectory_summary = (
    pd.DataFrame(
        trajectory_summary_rows
    )
)


# ============================================================
# 36. DIAGNOSTIC CURVES DATAFRAME
# ============================================================

diagnostic_curve_rows = []


for modelo in neural_models:

    for i, x_value in enumerate(
        x_grid
    ):

        diagnostic_curve_rows.append({

            "Modelo":
                modelo,

            "Diagnostic":
                "PDF",

            "X":
                float(x_value),

            "Mean":
                float(
                    diagnostic_summary[
                        modelo
                    ][
                        "pdf_mean"
                    ][i]
                ),

            "Std":
                float(
                    diagnostic_summary[
                        modelo
                    ][
                        "pdf_std"
                    ][i]
                )
        })

        diagnostic_curve_rows.append({

            "Modelo":
                modelo,

            "Diagnostic":
                "CDF",

            "X":
                float(x_value),

            "Mean":
                float(
                    diagnostic_summary[
                        modelo
                    ][
                        "cdf_mean"
                    ][i]
                ),

            "Std":
                float(
                    diagnostic_summary[
                        modelo
                    ][
                        "cdf_std"
                    ][i]
                )
        })

    for i, lag in enumerate(
        lags
    ):

        diagnostic_curve_rows.append({

            "Modelo":
                modelo,

            "Diagnostic":
                "Residual_ACF",

            "X":
                int(lag),

            "Mean":
                float(
                    diagnostic_summary[
                        modelo
                    ][
                        "acf_mean"
                    ][i]
                ),

            "Std":
                float(
                    diagnostic_summary[
                        modelo
                    ][
                        "acf_std"
                    ][i]
                )
        })


for display_name, key in [

    (
        arima_label,
        "ARIMA"
    ),

    (
        "ETS",
        "ETS"
    ),

    (
        "Prophet",
        "Prophet"
    )
]:

    for i, x_value in enumerate(
        x_grid
    ):

        diagnostic_curve_rows.append({

            "Modelo":
                display_name,

            "Diagnostic":
                "PDF",

            "X":
                float(x_value),

            "Mean":
                float(
                    diagnostic_summary[
                        key
                    ][
                        "pdf_mean"
                    ][i]
                ),

            "Std":
                np.nan
        })

        diagnostic_curve_rows.append({

            "Modelo":
                display_name,

            "Diagnostic":
                "CDF",

            "X":
                float(x_value),

            "Mean":
                float(
                    diagnostic_summary[
                        key
                    ][
                        "cdf_mean"
                    ][i]
                ),

            "Std":
                np.nan
        })

    for i, lag in enumerate(
        lags
    ):

        diagnostic_curve_rows.append({

            "Modelo":
                display_name,

            "Diagnostic":
                "Residual_ACF",

            "X":
                int(lag),

            "Mean":
                float(
                    diagnostic_summary[
                        key
                    ][
                        "acf_mean"
                    ][i]
                ),

            "Std":
                np.nan
        })


df_diagnostic_curves = pd.DataFrame(
    diagnostic_curve_rows
)


# ============================================================
# 37. VALIDATION OBSERVED / PREDICTED
# ============================================================

validation_rows = []


for modelo in neural_models:

    observed_model = (
        validation_observed[
            modelo
        ]
    )

    for seed in SEEDS:

        prediction_model = (
            validation_predictions_seeds[
                modelo
            ][seed]
        )

        for i in range(
            len(
                prediction_model
            )
        ):

            validation_rows.append({

                "Modelo":
                    modelo,

                "Seed":
                    seed,

                "Validation_index":
                    i,

                "Observed_TB":
                    float(
                        observed_model[i]
                    ),

                "Predicted_TB":
                    float(
                        prediction_model[i]
                    ),

                "Error_TB":
                    float(
                        prediction_model[i]
                        -
                        observed_model[i]
                    )
            })


for display_name, observed_base, predicted_base in [

    (
        arima_label,
        y_real_arima_tb,
        y_pred_arima_tb
    ),

    (
        "ETS",
        y_real_ets_tb,
        y_pred_ets_tb
    ),

    (
        "Prophet",
        y_real_prophet_tb,
        y_pred_prophet_tb
    )
]:

    for i in range(
        len(
            predicted_base
        )
    ):

        validation_rows.append({

            "Modelo":
                display_name,

            "Seed":
                np.nan,

            "Validation_index":
                i,

            "Observed_TB":
                float(
                    observed_base[i]
                ),

            "Predicted_TB":
                float(
                    predicted_base[i]
                ),

            "Error_TB":
                float(
                    predicted_base[i]
                    -
                    observed_base[i]
                )
        })


df_validation_predictions = pd.DataFrame(
    validation_rows
)


# ============================================================
# 38. FINAL FORECAST BY SEED
# ============================================================

final_seed_rows = []


for modelo in neural_models:

    for seed in SEEDS:

        final_seed_rows.append({

            "Modelo":
                modelo,

            "Seed":
                seed,

            "Forecast_Final_TB":
                float(
                    forecasts_seeds[
                        modelo
                    ][seed][-1]
                )
        })


for display_name, trajectory in [

    (
        arima_label,
        arima_forecast_tb
    ),

    (
        "ETS",
        ets_forecast_tb
    ),

    (
        "Prophet",
        prophet_forecast_tb
    )
]:

    final_seed_rows.append({

        "Modelo":
            display_name,

        "Seed":
            np.nan,

        "Forecast_Final_TB":
            float(
                trajectory[-1]
            )
    })


df_final_forecast_by_seed = pd.DataFrame(
    final_seed_rows
)


# ============================================================
# 39. SAVE ALL CSV FILES
# ============================================================

PREFIX = (
    "NN_MOE_ARIMA_ETS_PROPHET"
)


df_repeticoes.to_csv(

    os.path.join(
        RESULTS_DIR,
        f"validation_all_runs_{PREFIX}.csv"
    ),

    index=False
)


df_validation_summary.to_csv(

    os.path.join(
        RESULTS_DIR,
        "neural_seeds_mean_sd.csv"
    )
)


tabela_validacao.to_csv(

    os.path.join(
        RESULTS_DIR,
        f"validation_publication_table_{PREFIX}.csv"
    )
)


df_ks_summary.to_csv(

    os.path.join(
        RESULTS_DIR,
        f"ks_summary_{PREFIX}.csv"
    ),

    index=False
)


df_validation_predictions.to_csv(

    os.path.join(
        RESULTS_DIR,
        f"validation_predictions_all_{PREFIX}.csv"
    ),

    index=False
)


df_diagnostic_curves.to_csv(

    os.path.join(
        RESULTS_DIR,
        f"diagnostic_curves_PDF_CDF_residualACF_{PREFIX}.csv"
    ),

    index=False
)


df_forecasts_all.to_csv(

    os.path.join(
        RESULTS_DIR,
        f"forecast_all_trajectories_{PREFIX}.csv"
    ),

    index=False
)


df_forecast_trajectory_summary.to_csv(

    os.path.join(
        RESULTS_DIR,
        f"forecast_trajectory_summary_{PREFIX}.csv"
    ),

    index=False
)


df_forecast_final.to_csv(

    os.path.join(
        RESULTS_DIR,
        f"forecast_final_summary_{PREFIX}.csv"
    ),

    index=False
)


tabela_forecast.to_csv(

    os.path.join(
        RESULTS_DIR,
        f"forecast_publication_table_{PREFIX}.csv"
    ),

    index=False
)


df_final_forecast_by_seed.to_csv(

    os.path.join(
        RESULTS_DIR,
        f"forecast_final_by_seed_{PREFIX}.csv"
    ),

    index=False
)


# ============================================================
# 40. SAVE ARIMA DETAILS
# ============================================================

aic_df_save = (
    aic_df.copy()
)


aic_df_save[
    "order"
] = (
    aic_df_save[
        "order"
    ].astype(str)
)


aic_df_save.to_csv(

    os.path.join(
        RESULTS_DIR,
        "ARIMA_candidate_orders_AIC.csv"
    ),

    index=False
)


pd.DataFrame({

    "Observed_TB":
        y_real_arima_tb,

    "Predicted_TB":
        y_pred_arima_tb,

    "Error_TB":
        (
            y_pred_arima_tb
            -
            y_real_arima_tb
        )

}).to_csv(

    os.path.join(
        RESULTS_DIR,
        "ARIMA_validation_observed_predicted.csv"
    ),

    index=False
)


pd.DataFrame({

    "Step_hour":
        np.arange(
            1,
            FORECAST_STEPS_ROBUSTEZ
            + 1
        ),

    "Day":
        np.arange(
            1,
            FORECAST_STEPS_ROBUSTEZ
            + 1
        )
        / 24,

    "Forecast_Difference":
        arima_future_diff,

    "Forecast_TB":
        arima_forecast_tb

}).to_csv(

    os.path.join(
        RESULTS_DIR,
        "ARIMA_future_forecast.csv"
    ),

    index=False
)


# ============================================================
# 41. SAVE ETS DETAILS
# ============================================================

pd.DataFrame({

    "Observed_TB":
        y_real_ets_tb,

    "Predicted_TB":
        y_pred_ets_tb,

    "Error_TB":
        (
            y_pred_ets_tb
            -
            y_real_ets_tb
        )

}).to_csv(

    os.path.join(
        RESULTS_DIR,
        "ETS_validation_observed_predicted.csv"
    ),

    index=False
)


pd.DataFrame({

    "Step_hour":
        np.arange(
            1,
            FORECAST_STEPS_ROBUSTEZ
            + 1
        ),

    "Day":
        np.arange(
            1,
            FORECAST_STEPS_ROBUSTEZ
            + 1
        )
        / 24,

    "Forecast_Difference":
        ets_future_diff,

    "Forecast_TB":
        ets_forecast_tb

}).to_csv(

    os.path.join(
        RESULTS_DIR,
        "ETS_future_forecast.csv"
    ),

    index=False
)


# ============================================================
# 42. SAVE PROPHET DETAILS
# ============================================================

pd.DataFrame({

    "Timestamp":
        prophet_validation_dates,

    "Observed_TB":
        y_real_prophet_tb,

    "Predicted_TB":
        y_pred_prophet_tb,

    "Error_TB":
        (
            y_pred_prophet_tb
            -
            y_real_prophet_tb
        )

}).to_csv(

    os.path.join(
        RESULTS_DIR,
        "PROPHET_validation_observed_predicted.csv"
    ),

    index=False
)


pd.DataFrame({

    "Timestamp":
        prophet_future_dates,

    "Step_hour":
        np.arange(
            1,
            FORECAST_STEPS_ROBUSTEZ
            + 1
        ),

    "Day":
        np.arange(
            1,
            FORECAST_STEPS_ROBUSTEZ
            + 1
        )
        / 24,

    "Forecast_Difference":
        prophet_future_diff,

    "Forecast_TB":
        prophet_forecast_tb

}).to_csv(

    os.path.join(
        RESULTS_DIR,
        "PROPHET_future_forecast.csv"
    ),

    index=False
)


# ============================================================
# 43. FINAL SUMMARY
# ============================================================

print(
    "\n"
    + "=" * 75
)

print(
    "EXPERIMENT COMPLETED"
)

print(
    "=" * 75
)


print(
    f"Neural seeds: "
    f"{len(SEEDS)}"
)


print(
    "Models: "
    "MLP, LSTM, GRU, PINN, TFKAN, MOE, "
    f"{arima_label}, ETS, Prophet"
)


print(
    "Total neural training runs:",
    len(SEEDS)
    *
    len(neural_models)
)


print(
    "ARIMA runs: "
    "1 deterministic baseline"
)


print(
    "ETS runs: "
    "1 deterministic baseline"
)


print(
    "Prophet runs: "
    "1 deterministic baseline"
)


print(
    "Selected ARIMA:",
    arima_label
)


print(
    "ETS seasonality:",
    (
        f"additive, period="
        f"{ETS_SEASONAL_PERIODS}"
        if USE_ETS_SEASONALITY
        else
        "disabled"
    )
)


print(
    "Forecast horizon:",
    FORECAST_STEPS_ROBUSTEZ,
    "hours"
)


print(
    "Forecast horizon:",
    FORECAST_DAYS_ROBUSTEZ,
    "days"
)


print(
    "Last observed value:",
    f"{last_observed_tb:.3f} TB"
)


# ============================================================
# 44. FINAL VALIDATION TABLE
# ============================================================

print(
    "\n"
    + "=" * 75
)

print(
    "VALIDATION — MAIN METRICS"
)

print(
    "=" * 75
)


display(

    tabela_validacao[
        [
            "R2",
            "D2_Pinball",
            "Pinball_Loss_TB",
            "RMSE_TB",
            "MAE_TB",
            "KS_statistic",
            "KS_pvalue"
        ]
    ]
)


# ============================================================
# 45. FINAL KS TABLE
# ============================================================

print(
    "\n"
    + "=" * 75
)

print(
    "KS — HYPOTHESIS TEST SUMMARY"
)

print(
    "=" * 75
)


display(
    df_ks_summary
)


# ============================================================
# 46. FINAL FORECAST TABLE
# ============================================================

print(
    "\n"
    + "=" * 75
)

print(
    f"FORECAST — DAY "
    f"{FORECAST_DAYS_ROBUSTEZ}"
)

print(
    "=" * 75
)


display(

    tabela_forecast[
        [
            "Modelo",
            "Mean_SD_TB",
            "Min_Max_TB",
            "P2.5_P97.5_TB"
        ]
    ]
)


# ============================================================
# 47. ARIMA DETAILS
# ============================================================

print(
    "\n"
    + "=" * 75
)

print(
    "ARIMA DETAILS"
)

print(
    "=" * 75
)


print(
    "Validation protocol:",
    "rolling one-step-ahead"
)


print(
    "Selected order:",
    BEST_ARIMA_ORDER
)


print(
    "Training AIC:",
    f"{aic_df.iloc[0]['aic']:.6f}"
)


print(
    "Validation R²:",
    f"{arima_metrics['R2']:.6f}"
)


print(
    "Validation RMSE:",
    f"{arima_metrics['RMSE_TB']:.6f} TB"
)


print(
    "Validation MAE:",
    f"{arima_metrics['MAE_TB']:.6f} TB"
)


print(
    "KS:",
    f"{arima_metrics['KS_statistic']:.6f}"
)


print(
    "KS p-value:",
    f"{arima_metrics['KS_pvalue']:.8g}"
)


print(
    f"Forecast day "
    f"{FORECAST_DAYS_ROBUSTEZ}:",
    f"{arima_forecast_tb[-1]:.3f} TB"
)


# ============================================================
# 48. ETS DETAILS
# ============================================================

print(
    "\n"
    + "=" * 75
)

print(
    "ETS DETAILS"
)

print(
    "=" * 75
)


print(
    "Validation protocol:",
    "rolling one-step-ahead"
)


print(
    "Trend:",
    "None"
)


print(
    "Seasonality:",
    (
        "additive"
        if USE_ETS_SEASONALITY
        else
        "None"
    )
)


print(
    "Seasonal period:",
    (
        ETS_SEASONAL_PERIODS
        if USE_ETS_SEASONALITY
        else
        "None"
    )
)


print(
    "Validation R²:",
    f"{ets_metrics['R2']:.6f}"
)


print(
    "Validation D² Pinball:",
    f"{ets_metrics['D2_Pinball']:.6f}"
)


print(
    "Validation Pinball Loss:",
    f"{ets_metrics['Pinball_Loss_TB']:.6f} TB"
)


print(
    "Validation RMSE:",
    f"{ets_metrics['RMSE_TB']:.6f} TB"
)


print(
    "Validation MAE:",
    f"{ets_metrics['MAE_TB']:.6f} TB"
)


print(
    "KS:",
    f"{ets_metrics['KS_statistic']:.6f}"
)


print(
    "KS p-value:",
    f"{ets_metrics['KS_pvalue']:.8g}"
)


print(
    f"Forecast day "
    f"{FORECAST_DAYS_ROBUSTEZ}:",
    f"{ets_forecast_tb[-1]:.3f} TB"
)


# ============================================================
# 49. PROPHET DETAILS
# ============================================================

print(
    "\n"
    + "=" * 75
)

print(
    "PROPHET DETAILS"
)

print(
    "=" * 75
)


print(
    "Validation protocol:",
    "fixed-origin"
)


print(
    "Training observations:",
    len(
        prophet_train_df
    )
)


print(
    "Validation observations:",
    len(
        y_real_prophet_tb
    )
)


print(
    "Sampling interval:",
    sampling_interval
)


print(
    "Timestamp source:",
    prophet_date_source
)


print(
    "Validation R²:",
    f"{prophet_metrics['R2']:.6f}"
)


print(
    "Validation RMSE:",
    f"{prophet_metrics['RMSE_TB']:.6f} TB"
)


print(
    "Validation MAE:",
    f"{prophet_metrics['MAE_TB']:.6f} TB"
)


print(
    "KS:",
    f"{prophet_metrics['KS_statistic']:.6f}"
)


print(
    "KS p-value:",
    f"{prophet_metrics['KS_pvalue']:.8g}"
)


print(
    f"Forecast day "
    f"{FORECAST_DAYS_ROBUSTEZ}:",
    f"{prophet_forecast_tb[-1]:.3f} TB"
)


# ============================================================
# 50. FILES SAVED
# ============================================================

print(
    "\n"
    + "=" * 75
)

print(
    "FILES SAVED"
)

print(
    "=" * 75
)


print(
    "\nDirectory:",
    RESULTS_DIR
)


print(
    "\nFigures:"
)

print(
    "  - PDF_validation_NN_MOE_ARIMA_ETS_PROPHET.png"
)

print(
    "  - CDF_validation_NN_MOE_ARIMA_ETS_PROPHET.png"
)

print(
    "  - ACF_validation_NN_MOE_ARIMA_ETS_PROPHET.png"
)

print(
    "  - forecast_NN_MOE_ARIMA_ETS_PROPHET.png"
)


print(
    "\nBaseline-specific CSVs:"
)

print(
    "  - ARIMA_candidate_orders_AIC.csv"
)

print(
    "  - ARIMA_validation_observed_predicted.csv"
)

print(
    "  - ARIMA_future_forecast.csv"
)

print(
    "  - ETS_validation_observed_predicted.csv"
)

print(
    "  - ETS_future_forecast.csv"
)

print(
    "  - PROPHET_validation_observed_predicted.csv"
)

print(
    "  - PROPHET_future_forecast.csv"
)


print(
    "\n"
    + "=" * 75
)

print(
    "DONE"
)

print(
    "=" * 75
)

"""#6 - RESULTS"""
