import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# 1. Chargement
train_df = pd.read_csv("DrugImmunity_train.csv")
test_df = pd.read_csv("DrugImmunity_test.csv")
X_train, y_train = train_df.drop(columns=["Label"]), train_df["Label"]
X_test, y_test = test_df.drop(columns=["Label"]), test_df["Label"]

# 2. Grille de recherche
# On élargit un peu par rapport à l'arbre seul
# === 1ere grille de test
# grid = {
#     'n_estimators': [25, 50, 100],
#     'max_depth': [1, 5, 8, 10, None],
#     'min_samples_split': [2, 4, 6],
#     'min_samples_leaf': [1, 2, 4],
#     'min_impurity_decrease': [0, 0.005, 0.01, 0.015, 0.025, 0.05]
# }
# === 2eme grille de test
# grid = {
#     'n_estimators':  [40, 50, 60, 70, 80, 90],
#     'max_depth':     [6, 7, 8, 9, 10, 12],
#     'min_samples_split':     [2, 3, 4],   # déjà au minimum
#     'min_samples_leaf':      [1, 2, 3],   # déjà au minimum
#     'min_impurity_decrease': [0.0, 0.001, 0.005], # déjà au minimum
# }
# === 3eme grille de test
grid = {
    'n_estimators':  [50, 60, 80, 100],
    'max_depth':     [9, 10, None],
    'min_samples_split':     [2, 3],   # déjà au minimum
    'min_samples_leaf':      [1, 2],   # déjà au minimum
    'min_impurity_decrease': [0.0, 0.0003, 0.0005], # déjà au minimum
}

best_median_acc = 0
best_params = {}

print("Début de la recherche RF (30 runs par combo)...")

for ne in grid['n_estimators']:
    print(f"\n--- n_estimators={ne} ---")
    for md in grid['max_depth']:
        print(f"  max_depth={md} ---")
        for mss in grid['min_samples_split']:
            print(f"    min_samples_split={mss} ---")
            for msl in grid['min_samples_leaf']:
                print(f"      min_samples_leaf={msl} ---")
                for mid in grid['min_impurity_decrease']:
                    
                    test_accuracies = []
                    # Consigne : 30 runs avec random_state=i
                    for i in range(30):
                        rf = RandomForestClassifier(
                            n_estimators=ne,
                            max_depth=md,
                            min_samples_split=mss,
                            min_samples_leaf=msl,
                            min_impurity_decrease=mid,
                            random_state=i,
                            n_jobs=-1 # Pour aller plus vite sur ta machine
                        )
                        rf.fit(X_train, y_train)
                        acc = accuracy_score(y_test, rf.predict(X_test))
                        test_accuracies.append(acc)
                    
                    current_median = np.median(test_accuracies)
                    
                    if current_median > best_median_acc:
                        best_median_acc = current_median
                        best_params = {
                            'n_estimators': ne,
                            'max_depth': md,
                            'min_samples_split': mss,
                            'min_samples_leaf': msl,
                            'min_impurity_decrease': mid
                        }
                        print(f"➡️​ Nouveau record : Médiane={best_median_acc:.4f} avec {best_params}")

print("\n--- MEILLEURS PARAMÈTRES TROUVÉS ---")
print(best_params)
print(f"Médiane associée : {best_median_acc:.4f}")