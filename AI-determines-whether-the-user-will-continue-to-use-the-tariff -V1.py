import pandas as pd
import tensorflow as tf
import numpy as np

from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import confusion_matrix


#Фио, номер, стоимость тарифа, продолжительность пользования
X_data = np.array([
    #остались 20
    ['АВ1', '+79998887766', 899.0, 3.0],
    ['АВ1', '+79998887766', 699.0, 6.0],
    ['АВ1', '+79998887766', 499.0, 4.0],
    ['АВ1', '+79998887766', 499.0, 5.0],
    ['АВ1', '+79998887766', 399.0, 5.0],
    ['АВ1', '+79998887766', 999.0, 3.0],
    ['АВ1', '+79998887766', 599.0, 4.0],
    ['АВ1', '+79998887766', 799.0, 2.0],
    ['АВ1', '+79998887766', 899.0, 4.0],
    ['АВ1', '+79998887766', 999.0, 6.0],
    ['АВ1', '+79998887766', 1050.0, 4.0],
    ['АВ1', '+79998887766', 2099.0, 5.0],
    ['АВ1', '+79998887766', 1299.0, 7.0],
    ['АВ1', '+79998887766', 699.0, 9.0],
    ['АВ1', '+79998887766', 599.0, 6.0],
    ['АВ1', '+79998887766', 999.0, 9.0],
    ['АВ1', '+79998887766', 899.0, 10.0],
    ['АВ1', '+79998887766', 1099.0, 6.0],
    ['АВ1', '+79998887766', 799.0, 7.0],
    ['АВ1', '+79998887766', 2999.0, 5.0],
    #ушли 20
    ['АВ1', '+79998887766', 399.0, 3.0],
    ['АВ1', '+79998887766', 299.0, 2.0],
    ['АВ1', '+79998887766', 399.0, 1.0],
    ['АВ1', '+79998887766', 299.0, 2.0],
    ['АВ1', '+79998887766', 499.0, 4.0],
    ['АВ1', '+79998887766', 299.0, 5.0],
    ['АВ1', '+79998887766', 199.0, 2.0],
    ['АВ1', '+79998887766', 99.0, 2.0],
    ['АВ1', '+79998887766', 299.0, 2.0],
    ['АВ1', '+79998887766', 499.0, 2.0],
    ['АВ1', '+79998887766', 599.0, 1.0],
    ['АВ1', '+79998887766', 699.0, 3.0],
    ['АВ1', '+79998887766', 499.0, 2.0],
    ['АВ1', '+79998887766', 399.0, 2.0],
    ['АВ1', '+79998887766', 299.0, 4.0],
    ['АВ1', '+79998887766', 199.0, 3.0],
    ['АВ1', '+79998887766', 699.0, 3.0],
    ['АВ1', '+79998887766', 799.0, 1.0],
    ['АВ1', '+79998887766', 399.0, 5.0],
    ['АВ1', '+79998887766', 599.0, 2.0],
])

X_1 = np.delete(X_data, 0, axis = 1 )
X_2 = np.delete(X_1, 0, axis = 1 )

X = X_2.astype(np.float32)
#Кто ушел а кто нет
y = np.array([1] * 20 + [0] * 20)

peremeska = np.arange(X.shape[0])
np.random.shuffle(peremeska)
X = X[peremeska]
y = y[peremeska]

norm_l = tf.keras.layers.Normalization(axis = -1 )
norm_l.adapt(X)

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape = (2,)),
    norm_l,
    tf.keras.layers.Dense(8, activation='relu'),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(4, activation='relu'),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

stopping = EarlyStopping(
    monitor = 'val_loss',
    patience = 5,
    restore_best_weights = True,
)

oprimizer = tf.keras.optimizers.Adam(learning_rate = 0.001)

model.compile(
    optimizer = oprimizer,
    loss = 'binary_crossentropy',
    metrics = ['accuracy']
)

model.fit(X,y,
    epochs = 20,
    shuffle = True,
    validation_split = 0.2,
    callbacks = [stopping], 
    verbose = 1,
)

X_train = np.array([
    [899.0, 5.0],
    [799.0, 3.0],
    [999.0, 6.0],
    [1099.0, 4.0],
    [2999.0, 3.0],

    [499.0, 2.0],
    [399.0, 1.0],
    [599.0, 2.0],
    [699.0, 3.0],
    [799.0, 2.0],
],dtype=np.float32)

y_train = np.array([1] * 5 + [0] * 5)

predict = model.predict(X_train)
y_pred = np.where(predict > 0.5, 1, 0).flatten()

matrix = confusion_matrix(y_train, y_pred)

print('МАТРИЦА ОШИБОК')
print(matrix)

print(y_pred.flatten())
