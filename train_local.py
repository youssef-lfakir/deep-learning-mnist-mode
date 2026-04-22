import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten

print("⏳ L'PC k-y-jib l'Data dial l'ar9am...")
mnist = tf.keras.datasets.mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train, x_test = x_train / 255.0, x_test / 255.0

print("🧠 L'IA k-t-t-bna...")
model = Sequential([
  Flatten(input_shape=(28, 28)),
  Dense(128, activation='relu'),
  Dense(10, activation='softmax')
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

print("🔥 L'Entraînement bda (ghadi y-akhoud dqiqa)...")
model.fit(x_train, y_train, epochs=5)

# L'modèle ghadi y-t-sauvegarda b l'version dial l'PC dialk!
model.save('modele_mnist_v1.h5')
print("✅ Safi l'modèle wajed w 100% compatible m3a l'PC dialk!")