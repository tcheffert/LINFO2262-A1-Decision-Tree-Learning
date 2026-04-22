import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from collections import Counter

# --- 1. Tes fonctions de Bagging (version optimisée pour le plot) ---

def bagging_fit(x_train, y_train, nb_trees, i_run):
    tree_lst = []
    for i in range(nb_trees):
        indices = x_train.sample(frac=1, replace=True, random_state=i).index    # générations d'indices pour l'alignement X/y
        X_train_sampeled = x_train.loc[indices]                                 # et on prend tt le dataset ET replace True (cf consigne)
        y_train_sampeled = y_train.loc[indices]

        cart = DecisionTreeClassifier(random_state=i_run) 

        cart.fit(X_train_sampeled, y_train_sampeled) # on train

        tree_lst.append(cart) # on add notre tree à la lst res

    return tree_lst


def bagging_predict(tree_list, x_test):
    res_lst = [] # lst qui va stocker ts les pred de ts les trees
    for i in range(len(x_test)):
        lst_votes = []

        for tree in tree_list:
            pred_i_tree = tree.predict(x_test.iloc[[i]]) # on prédit avec le tree i 
            lst_votes.append(pred_i_tree[0]) # on add la pred du tree i à

        # Elire classe majoritaire
        counts = Counter(lst_votes)         # on compte les votes
        max_count = max(counts.values())    # on trouve le max de votes

        toAddLst = []
        for key, value in counts.items():     # on trouve la classe ds le dico de counts
            if value == max_count:
                toAddLst.append(key)

        toAdd = sorted(toAddLst)[0]    # pour départager le tie j'ai: get ts les candidats avec le max de votes,
        # trié ceux-ci par ordre croissant et puis get le 1er (le + petit)
        res_lst.append(toAdd)

    return res_lst 

# --- 2. Préparation de l'expérience ---

train_df = pd.read_csv("DrugImmunity_train.csv")
test_df = pd.read_csv("DrugImmunity_test.csv")
X_train, y_train = train_df.drop(columns=["Label"]), train_df["Label"]
X_test, y_test = test_df.drop(columns=["Label"]), test_df["Label"]

# Valeurs de nb_trees à tester
nb_trees_values = [1, 2, 5, 10, 20, 50, 100]
nb_runs = 30
results = []

print(f"Lancement des simulations ({nb_runs} runs par configuration)...")

for n_trees in nb_trees_values:
    print(f"Calcul pour nb_trees = {n_trees}...")
    for r in range(nb_runs):
        # On entraîne
        trees = bagging_fit(X_train, y_train, n_trees, i_run=r)
        # On prédit
        preds = bagging_predict(trees, X_test)
        # On calcule l'accuracy
        acc = accuracy_score(y_test, preds)
        
        results.append({"nb_trees": n_trees, "TestAcc": acc})

df_results = pd.DataFrame(results)

# --- 3. Création du graphique ---

plt.figure(figsize=(10, 6))
df_results.boxplot(column='TestAcc', by='nb_trees', grid=True, patch_artist=True,
                   boxprops=dict(facecolor="lavender"))

plt.title("Évolution de l'accuracy en fonction du nombre d'arbres (Bagging)")
plt.suptitle("") # Enlever le titre auto de pandas
plt.xlabel("Nombre d'arbres (nb_trees)")
plt.ylabel("Précision sur le Test Set")

# Tracer la médiane pour mieux voir la tendance
medians = df_results.groupby('nb_trees')['TestAcc'].median()
plt.plot(range(1, len(nb_trees_values) + 1), medians, color='red', marker='o', label='Médiane')

plt.legend()
plt.savefig("Bagging_analysis.pdf")
plt.show()