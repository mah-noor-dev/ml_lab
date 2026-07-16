from keras.datasets import mnist
from keras import models, layers
from keras.utils import to_categorical

# Load dataset
(train_images, train_labels), (test_images, test_labels) = mnist.load_data()

# Preprocess
train_images = train_images.reshape((60000, 28*28)).astype('float32') / 255
test_images = test_images.reshape((10000, 28*28)).astype('float32') / 255

train_labels = to_categorical(train_labels)
test_labels = to_categorical(test_labels)

# Model
network = models.Sequential()
network.add(layers.Dense(512, activation='relu', input_shape=(28*28,)))
network.add(layers.Dense(10, activation='softmax'))

# Compile
network.compile(
    optimizer='rmsprop',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Train (silent)
network.fit(
    train_images,
    train_labels,
    epochs=5,
    batch_size=128,
    verbose=0
)

# Evaluate (silent)
test_loss, test_acc = network.evaluate(test_images, test_labels, verbose=0)

print(test_acc)