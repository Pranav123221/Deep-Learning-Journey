import tensorflow as tf

# 1. Define the optimizer with momentum
optimizer = tf.keras.optimizers.SGD(
    learning_rate=0.01,
    momentum=0.9,
    nesterov=False  # Set to True for Nesterov Accelerated Gradient (NAG)
)

# 2. Build a sample model
model = tf.keras.Sequential([
    tf.keras.layers.Dense(64, activation='relu', input_shape=(10,)),
    tf.keras.layers.Dense(1)
])

# 3. Compile the model with the optimizer
model.compile(
    optimizer=optimizer,
    loss='mse',
    metrics=['mae']
)
