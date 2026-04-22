import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# --- 1. Chargement des données ---
try:
    train_df = pd.read_csv("DrugImmunity_train.csv")
    test_df = pd.read_csv("DrugImmunity_test.csv")
except FileNotFoundError:
    print("Erreur : Assure-toi que les fichiers CSV sont dans le même dossier que ce script.")
    exit()

# --- 2. Génération des données (Ta Question 4 corrigée) ---
fraction_dataset = [0.01, 0.05, 0.1, 0.2, 0.5, 0.99]
res_all = [] 

print("Calcul des arbres en cours... Cela peut prendre quelques secondes.")

for frac_data in fraction_dataset:
    for i in range(100):
        res_i = {}
        # Ton correctif est bien là : random_state=i
        train_df_frac = train_df.sample(frac=frac_data, random_state=i) 

        X_train = train_df_frac.drop(columns=["Label"])
        X_test = test_df.drop(columns=["Label"])
        y_train = train_df_frac["Label"]
        y_test = test_df["Label"]

        cart = DecisionTreeClassifier(random_state=0)
        cart.fit(X_train, y_train)

        y_train_pred = cart.predict(X_train)
        y_test_pred = cart.predict(X_test)

        res_i["Frac"] = frac_data
        res_i["NodeCount"] = cart.tree_.node_count
        res_i["TestAcc"] = accuracy_score(y_test, y_test_pred)

        res_all.append(res_i)

# Création du DataFrame avec tous les résultats
frame = pd.DataFrame(res_all)

# --- 3. Création des graphiques (Boxplots) ---

# Configuration de la figure avec 2 sous-graphiques (1 ligne, 2 colonnes)
fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(14, 6))

# Graphique 1 : Évolution du nombre de nœuds
frame.boxplot(column='NodeCount', by='Frac', ax=axes[0], grid=True, 
              patch_artist=True, boxprops=dict(facecolor="lightblue"))
axes[0].set_title('Évolution du nombre de nœuds')
axes[0].set_xlabel('Fraction du Training Set')
axes[0].set_ylabel('Nombre de Nœuds')

# Graphique 2 : Learning Curve (Précision sur le Test Set)
frame.boxplot(column='TestAcc', by='Frac', ax=axes[1], grid=True, 
              patch_artist=True, boxprops=dict(facecolor="lightgreen"))
axes[1].set_title('Learning Curve (Test Accuracy)')
axes[1].set_xlabel('Fraction du Training Set')
axes[1].set_ylabel('Précision (Accuracy)')

# Nettoyage du titre automatique généré par pandas
plt.suptitle('Analyse des performances de CART en fonction de la taille des données', fontsize=14, fontweight='bold')

# Affichage
plt.tight_layout()
plt.savefig("CART_analysis.pdf")  # Sauvegarde de la figure en pdf
plt.show()
