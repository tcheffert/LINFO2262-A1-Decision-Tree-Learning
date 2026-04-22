from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import pandas as pd
import numpy as np

# --- Q1 --- #

# # On read nos datas -> Déjà fait pour nous sur Ingi
# train_df = pd.read_csv("DrugImmunity_train.csv")
# test_df = pd.read_csv("DrugImmunity_test.csv")

# # train/test set
# X_train = train_df.drop(columns=["Label"])
# y_train = train_df["Label"]
# X_test = test_df.drop(columns=["Label"])
# y_test = test_df["Label"]

# # valeurs du meta paramtere de min impurity decrease (worst, medium, best)
# # val_parameter = [0, 0.00001, 0.0001, 0.001, 0.005, 0.008, 0.01, 0.015, 0.02, 0.022, 0.0225, 0.023, 0.025, 0.026, 0.05, 0.075, 0.1, 0.5, 1]
# # worst: 0 -> overfitting (45 noeuds, TrainAcc=1.0, TestAcc=0.61)
# # medium: 0.01 -> mid (25 noeuds, TestAcc=0.72)
# # best: 0.022 -> meilleure TestAcc avec un vrai arbre (11 noeuds, TestAcc=0.76)

# val_parameter = [0.022661, 0.01, 0]  #Best, mid, worst

# res_all = []

# for v in val_parameter:
#     res_val = {}  # les res pr une certaine val de min impurity decrease

#     # le modele qu'on utilise, tjrs cart
#     cart = DecisionTreeClassifier(min_impurity_decrease=v, random_state=0)

#     cart.fit(X_train, y_train) # on train

#     # on predit
#     y_train_pred = cart.predict(X_train)
#     y_test_pred = cart.predict(X_test)

#     #on add le res
#     res_val["min_impurity_decrease"] = v
#     res_val["NodeCount"] = cart.tree_.node_count
#     res_val["TrainAcc"] = accuracy_score(y_train, y_train_pred)
#     res_val["TestAcc"] = accuracy_score(y_test, y_test_pred)

#     print(res_val)

#     res_all.append(res_val)

# # res final ds le df
# frame = pd.DataFrame(res_all)
# #print(frame)

# --- Q2 --- #
# voir script pruning_tree_Q2plots.py

# --- Q3 --- #

# 1. Chargement des données
train_df = pd.read_csv("DrugImmunity_train.csv")
test_df = pd.read_csv("DrugImmunity_test.csv")

X_train, y_train = train_df.drop(columns=["Label"]), train_df["Label"]
X_test, y_test = test_df.drop(columns=["Label"]), test_df["Label"]

# 2. Définition de la grille de recherche (Basée sur tes plots)
# On se concentre sur les zones qui ont montré du potentiel
grid = {
    'max_depth': [None, 1, 2, 3, 4, 5, 6, 7, 8],
    'min_impurity_decrease': [0.0, 0.001, 0.005, 0.01, 0.02, 0.022, 0.022661, 0.025],
    'min_samples_split': [2, 3, 4, 5, 8, 10, 20],
    'min_samples_leaf': [1, 2, 3, 4, 5, 10]
}

best_median_acc = 0
best_params = {}

print("Début de la recherche combinatoire...")

# Parcours de toutes les combinaisons
for md in grid['max_depth']:
    for mid in grid['min_impurity_decrease']:
        for mss in grid['min_samples_split']:
            for msl in grid['min_samples_leaf']:
                
                train_accuracies = []
                test_accuracies = []
                # 10 runs par combinaison (consigne)
                for i in range(10):
                    cart = DecisionTreeClassifier(
                        max_depth=md,
                        min_impurity_decrease=mid,
                        min_samples_split=mss,
                        min_samples_leaf=msl,
                        random_state=i,
                        criterion='gini',    # Consigne
                        splitter='best',     # Consigne
                        max_features=None    # Consigne
                    )
                    cart.fit(X_train, y_train)
                    train_accuracies.append(accuracy_score(y_train, cart.predict(X_train)))
                    test_accuracies.append(accuracy_score(y_test, cart.predict(X_test)))
                
                # On évalue la qualité par la médiane (consigne)
                current_median = np.median(test_accuracies)
                
                all_accuracies = test_accuracies
                global_median = np.median(all_accuracies)

                if current_median > best_median_acc:
                    best_median_acc = current_median
                    best_median_train_acc = np.median(train_accuracies)
                    best_params = {
                        'max_depth': md,
                        'min_impurity_decrease': mid,
                        'min_samples_split': mss,
                        'min_samples_leaf': msl
                    }
                    print(f"Nouveau record : MedianeGlobale={global_median:.4f}, TrainAcc={best_median_train_acc:.4f}, TestAcc={best_median_acc:.4f} avec {best_params}")

print("\n--- RÉSULTAT FINAL ---")
print(f"Meilleure médiane globale : {best_median_acc:.4f}")
print(f"TrainAcc associée        : {best_median_train_acc:.4f}")
print(f"TestAcc associée         : {best_median_acc:.4f}")
print(f"Paramètres à utiliser    : {best_params}")

# --- Soumission Q3 --- #
# max depth est le parametre le plus important dans notre cas de figure
my_best_tree = DecisionTreeClassifier(
    max_depth=4,
    min_impurity_decrease=0.0,
    min_samples_split=2,
    min_samples_leaf=1,
    random_state=0,
    criterion='gini',
    splitter='best',
    max_features=None
)