from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

# Carregar o dataset MNIST
X, y = fetch_openml('mnist_784', version=1, return_X_y=True, as_frame=False)

# Normalizar os dados
X = X / 255.0

# Dividir em treino e teste
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Criar e treinar o MLP
mlp = MLPClassifier(hidden_layer_sizes=(100,), max_iter=20, random_state=42)
mlp.fit(X_train, y_train)

# Avaliar
y_pred = mlp.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f'Acurácia: {acc*100:.2f}%')
