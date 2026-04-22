import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# --- 1. Chargement des données ---
try:
    train_df = pd.read_csv("DrugImmunity_train.csv")
    test_df = pd.read_csv("DrugImmunity_test.csv")
except FileNotFoundError:
    print("Erreur : Assure-toi que les fichiers CSV sont présents.")
    exit()

# --- 2. Paramètres de l'expérience ---
fractions = [0.05, 0.1, 0.2, 0.5, 0.99]
depths = [1, 2, 3, 4, 5, None]
n_runs = 100
res_all = []

print("Calcul en cours pour différentes profondeurs...")

for d in depths:
    for frac in fractions:
        for i in range(n_runs):
            # Échantillonnage
            train_sub = train_df.sample(frac=frac, random_state=i)
            X_train, y_train = train_sub.drop(columns=["Label"]), train_sub["Label"]
            X_test, y_test = test_df.drop(columns=["Label"]), test_df["Label"]

            # Modèle
            cart = DecisionTreeClassifier(max_depth=d, random_state=0)
            cart.fit(X_train, y_train)

            # Résultats
            res_all.append({
                "MaxDepth": str(d),
                "Fraction": frac,
                "NodeCount": cart.tree_.node_count,
                "TestAcc": accuracy_score(y_test, cart.predict(X_test)),
                "TrainAcc": accuracy_score(y_train, cart.predict(X_train))
            })

df_res = pd.DataFrame(res_all)

# --- 3. Visualisation Comparative ---
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Graphique A : Nombre de nœuds (Logique de taille)
sns.lineplot(data=df_res, x="Fraction", y="NodeCount", hue="MaxDepth", ax=axes[0], marker="o")
axes[0].set_title("Taille de l'arbre (Nombre de nœuds)")
axes[0].set_ylabel("Nombre de nœuds moyen")

# Graphique B : Learning Curves (Précision)
sns.lineplot(data=df_res, x="Fraction", y="TestAcc", hue="MaxDepth", ax=axes[1], marker="o")
axes[1].set_title("Courbes d'apprentissage (Test Accuracy)")
axes[1].set_ylabel("Précision Test moyenne")

plt.suptitle("Impact du paramètre max_depth sur CART", fontsize=16)
plt.tight_layout()
plt.savefig("CART_pruning_comparison.pdf")
plt.show()

# Petit calcul pour vérifier max_depth=1
stump = DecisionTreeClassifier(max_depth=1).fit(X_train, y_train)
print(f"Nombre de nœuds pour max_depth=1 : {stump.tree_.node_count}")