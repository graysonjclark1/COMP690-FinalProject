import numpy as np
import tensorflow as tf

from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import ModelCheckpoint

from EEGModels import EEGNet


npz_path = r"C:\Users\Grayson\comp690finalproject\bci_iv_2a_npz\A01_preprocessed_official.npz"

data = np.load(npz_path, allow_pickle=True)

X_train = data["X_train_4d"][:, :, :, :1000]
X_test  = data["X_test_4d"][:, :, :, :1000]

y_train = data["y_train"]
y_test = data["y_test"]

# Convert PyTorch-style 4D format to Keras EEGNet format:
# (trials, 1, channels, time) -> (trials, channels, time, 1)
X_train = np.transpose(X_train, (0, 2, 3, 1))
X_test = np.transpose(X_test, (0, 2, 3, 1))

y_train_cat = to_categorical(y_train, num_classes=4)
y_test_cat = to_categorical(y_test, num_classes=4)

model = EEGNet(
    nb_classes=4,
    Chans=22,
    Samples=1000,
    dropoutRate=0.5,
    kernLength=64,
    F1=8,
    D=2,
    F2=16,
    dropoutType="Dropout",
)

total_params = model.count_params()

trainable_params = np.sum([
    np.prod(v.shape) for v in model.trainable_weights
])

non_trainable_params = np.sum([
    np.prod(v.shape) for v in model.non_trainable_weights
])

print("Total params:", total_params)
print("Trainable params:", trainable_params)
print("Non-trainable params:", non_trainable_params)

model.compile(
    loss="categorical_crossentropy",
    optimizer="adam",
    metrics=["accuracy"],
)

checkpointer = ModelCheckpoint(
    filepath="A01_EEGNet_best.weights.h5",
    monitor="val_accuracy",
    save_best_only=True,
    save_weights_only=True,
    mode="max",
    verbose=1,
)

history = model.fit(
    X_train,
    y_train_cat,
    batch_size=32,
    epochs=300,
    validation_data=(X_test, y_test_cat),
    callbacks=[checkpointer],
    verbose=1,
)

model.load_weights("A01_EEGNet_best.weights.h5")

test_loss, test_acc = model.evaluate(X_test, y_test_cat, verbose=0)

print("Final test loss:", test_loss)
print("Final test accuracy:", test_acc)


# Final test loss: 0.5833117961883545
# Final test accuracy: 0.7534722089767456
#     TMIN = 0.5
# TMAX = 4.0
# LOW_CUT = 4.0
# # HIGH_CUT = 38.0
# X_train = data["X_train_4d"]  # (trials, 1, channels, time)
# X_test = data["X_test_4d"]
# samples = 876





# Final test loss: 0.5243123173713684
# Final test accuracy: 0.8229166865348816





