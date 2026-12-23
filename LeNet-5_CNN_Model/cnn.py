


import tensorflow as tf
from tensorflow import keras
from keras.layers import Dense , flatten , conv2D
from keras.datasets import mnist
import numpy as np
from keras import sequential

(x_train , y_train) , (x_test , y_test) = mnist.load_data()


model = sequential()
model.add(conv2D(6 , kernal_size = (5,5) , activation = "tanh" , padding = 'valid' , input_shape = (32,32,1))
model.add(AveragePooling2D(pool_size = (2,2) , strides = 2 , padding ='valid'))

model.add(conv2D(16  , kernal_size = (5,5) , activation = "tanh" , padding = 'valid')
model.add(AveragePooling2D(pool_size = (2,2) , strides = 2 , padding = 'valid'))


model.flatten()

model.add(Dense (120 , activation='tanh'))
model.add(Dense(84 , activation = 'tanh'))
model.add(Dense(10 , activation = 'softmax'))


model.compile(loss = "sparse_categoricalentropy" , optimizers='rmsprop' , metrics = ['accuracy'])
model.fit(x_train , y_train , validation_data = (x_test , y_test) , epochs=100)
