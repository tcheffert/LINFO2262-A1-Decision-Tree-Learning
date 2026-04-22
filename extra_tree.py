import pandas as pd
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score
import itertools

# --- 1. Chargement des données ---
train_df = pd.read_csv("DrugImmunity_train.csv")
test_df = pd.read_csv("DrugImmunity_test.csv")

X_train = train_df.drop(columns=["Label"])
y_train = train_df["Label"]
X_test = test_df.drop(columns=["Label"])
y_test = test_df["Label"]

# --- 2. Grille de paramètres (Tailles moyennes) ---
# == 1ere grille de test
# param_grid = {
#     'n_estimators': [50, 100, 200],
#     'max_depth': [None, 4, 6, 8],
#     'min_samples_split': [2, 5, 10],
#     'min_samples_leaf': [1, 2, 4],
#     'min_impurity_decrease': [0.0, 0.01, 0.02]
# }
# == 2eme grille de test
param_grid = {
    'n_estimators': [150, 200],
    'max_depth': [None],
    'min_samples_split': [4, 5],
    'min_samples_leaf': [1, 2, 3],
    'min_impurity_decrease': [0.0, 0.00001, 0.0001]
}

keys, values = zip(*param_grid.items())
combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]

best_median_acc = -1
my_best_params = {}

print(f"Recherche sur {len(combinations)} combinaisons...")

# --- 3. Recherche de la meilleure médiane sur 30 runs ---
for params in combinations:
    accuracies = []
    for i in range(30):
        # On respecte STRICTEMENT la consigne :
        # Uniquement les params de la liste + max_features='log2'
        # On laisse bootstrap=False (le défaut de sklearn)
        clf = ExtraTreesClassifier(
            **params,
            max_features='log2',
            random_state=i,
            n_jobs=-1
        )
        clf.fit(X_train, y_train)
        acc = accuracy_score(y_test, clf.predict(X_test))
        accuracies.append(acc)
    
    current_median = np.median(accuracies)
    
    if current_median > best_median_acc:
        best_median_acc = current_median
        my_best_params = params
        print(f"Record: {best_median_acc:.4f} -> {params}")

print("\n--- PARAMÈTRES POUR INGINIOUS ---")
print(my_best_params)
