import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import pandas as pd

# --- Q1 --- #

# On read nos datas -> Déjà fait pour nous sur Ingi
train_df = pd.read_csv("DrugImmunity_train.csv")
test_df = pd.read_csv("DrugImmunity_test.csv")

# train/test set
X_train = train_df.drop(columns=["Label"])
y_train = train_df["Label"]
X_test = test_df.drop(columns=["Label"])
y_test = test_df["Label"]

# On teste 1000 valeurs entre 0 et 0.05
potential_values = np.linspace(0, 0.05, 2000)
best_test_acc = 0
best_v = 0

for v in potential_values:
    cart = DecisionTreeClassifier(min_impurity_decrease=v, random_state=0)
    cart.fit(X_train, y_train)
    acc = accuracy_score(y_test, cart.predict(X_test))
    
    if acc > best_test_acc:
        best_test_acc = acc
        best_v = v

print(f"Meilleure valeur : {best_v}")
print(f"Meilleure Accuracy : {best_test_acc}")