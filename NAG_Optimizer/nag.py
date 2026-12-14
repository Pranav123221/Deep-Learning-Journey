import tensorflow as tf

# Define SGD with Nesterov Accelerated Gradient (NAG)
optimizer = tf.keras.optimizers.SGD(
    learning_rate=0.01,
    momentum=0.9,
    nesterov=True
)

# Build and compile your model
model = tf.keras.Sequential([
    tf.keras.layers.Dense(64, activation='relu', input_shape=(10,)),
    tf.keras.layers.Dense(1)
])

model.compile(
    optimizer=optimizer,
    loss='mse',
    metrics=['mae']
)
