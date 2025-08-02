import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical
from scipy.ndimage import zoom

# Activation functions
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_deriv(x):
    s = sigmoid(x)
    return s * (1 - s)

# Neural network class
class MNISTNet:
    def __init__(self, input_size, hidden_size, output_size, lr=0.1):
        self.W1 = np.random.randn(input_size, hidden_size) * np.sqrt(1 / input_size)
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size) * np.sqrt(1 / hidden_size)
        self.b2 = np.zeros((1, output_size))
        self.lr = lr

    def forward(self, X):
        self.z1 = X @ self.W1 + self.b1
        self.a1 = sigmoid(self.z1)
        self.z2 = self.a1 @ self.W2 + self.b2
        self.a2 = sigmoid(self.z2)
        return self.a2

    def backward(self, X, y):
        m = X.shape[0]
        dz2 = (self.a2 - y) * sigmoid_deriv(self.z2)
        dW2 = self.a1.T @ dz2 / m
        db2 = np.sum(dz2, axis=0, keepdims=True) / m

        dz1 = dz2 @ self.W2.T * sigmoid_deriv(self.z1)
        dW1 = X.T @ dz1 / m
        db1 = np.sum(dz1, axis=0, keepdims=True) / m

        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1

    def train(self, X, y, epochs=20, batch_size=128):
        for epoch in range(epochs):
            indices = np.arange(X.shape[0])
            np.random.shuffle(indices)
            for start in range(0, X.shape[0], batch_size):
                end = start + batch_size
                X_batch = X[indices[start:end]]
                y_batch = y[indices[start:end]]
                self.forward(X_batch)
                self.backward(X_batch, y_batch)

            loss = np.mean((self.forward(X) - y) ** 2)
            print(f"Epoch {epoch+1}/{epochs} - Loss: {loss:.4f}")

    def predict(self, X):
        probs = self.forward(X)
        return np.argmax(probs, axis=1)

# Load and preprocess full MNIST dataset
(X_train, y_train), (_, _) = mnist.load_data()
X_train = X_train.reshape(-1, 784) / 255.0
y_train_ohe = to_categorical(y_train, 10)

# Train a stronger model
np.random.seed(42)
model = MNISTNet(input_size=784, hidden_size=128, output_size=10, lr=0.1)
model.train(X_train, y_train_ohe, epochs=20)

# Drawing tool with left-click only
def draw_and_predict():
    canvas = np.zeros((280, 280))  # high-res drawing canvas
    fig, ax = plt.subplots()
    ax.set_title("Draw a digit (hold left mouse button)")
    image = ax.imshow(canvas, cmap='gray', vmin=0, vmax=1)
    is_drawing = [False]

    def on_press(event):
        if event.button == 1:
            is_drawing[0] = True

    def on_release(event):
        if event.button == 1:
            is_drawing[0] = False

    def on_move(event):
        if is_drawing[0] and event.xdata and event.ydata:
            x, y = int(event.xdata), int(event.ydata)
            if 0 <= x < 280 and 0 <= y < 280:
                canvas[y-5:y+5, x-5:x+5] = 1.0  # Brush stroke
                image.set_data(canvas)
                fig.canvas.draw_idle()

    fig.canvas.mpl_connect('button_press_event', on_press)
    fig.canvas.mpl_connect('button_release_event', on_release)
    fig.canvas.mpl_connect('motion_notify_event', on_move)

    plt.show()

    # Resize canvas to 28x28 like MNIST
    digit = zoom(canvas, (28/280, 28/280))
    digit = digit.reshape(1, 784)
    digit = digit / np.max(digit) if np.max(digit) > 0 else digit

    prediction = model.predict(digit)[0]

    plt.imshow(digit.reshape(28, 28), cmap='gray')
    plt.title(f"Predicted Digit: {prediction}")
    plt.axis('off')
    plt.show()

    print(f"🧠 Your drawn digit is predicted to be: {prediction}")

# Run the drawing + prediction
draw_and_predict()
