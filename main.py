# 1. Import necessary libraries
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# 2. Load the dataset
# The Iris dataset is built-in to scikit-learn
iris = load_iris()

# X contains the measurements (sepal length, sepal width, petal length, petal width)
# y contains the labels (0=setosa, 1=versicolor, 2=virginica)
X = iris.data
y = iris.target

print(f"Dataset loaded: {len(X)} samples found.")

# 3. Split data into Training (80%) and Testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 4. Initialize the model (K-Nearest Neighbors)
# n_neighbors=3 means it looks at the 3 closest data points to decide
knn = KNeighborsClassifier(n_neighbors=3)

# 5. Train the model
print("Training the model...")
knn.fit(X_train, y_train)

# 6. Test the model
predictions = knn.predict(X_test)

# 7. Evaluate accuracy
accuracy = accuracy_score(y_test, predictions)
print(f"Model Accuracy: {accuracy * 100:.2f}%")

# ---------------------------------------------------------
# 8. Real-world test: Predict a new, random flower
# Example data: [Sepal Length, Sepal Width, Petal Length, Petal Width]
new_flower = [[5.9, 3.5, 1.4, 1.2]] 
prediction_index = knn.predict(new_flower)
species_name = iris.target_names[prediction_index[0]]

print(f"\nPrediction for new flower {new_flower}: {species_name}")