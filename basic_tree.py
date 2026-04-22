from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import numpy as np
import pandas as pd

# --- Q1 --- #

# On read nos datas -> Déjà fait pour nous sur Ingi
train_df = pd.read_csv("DrugImmunity_train.csv")
test_df = pd.read_csv("DrugImmunity_test.csv")

X_train = train_df.drop(columns=["Label"])
X_test = test_df.drop(columns=["Label"])
y_train = train_df["Label"]
y_test = test_df["Label"]

cart = DecisionTreeClassifier(random_state=0)

# Mtn, on va fit et predict avec notre CART modèle
cart.fit(X_train, y_train) # on train

# on prédit
y_train_pred = cart.predict(X_train) 
y_test_pred = cart.predict(X_test)

# --- Q2 --- #
# Q2 (j'ai dmd à ChatGPT s'il existait des packages/fcts qui pouvaient m'aider donc vraiment comme une doc)
#(je mets le lien de mon chat pour preuve ici: https://chatgpt.com/share/6995cd9c-cb5c-800c-8ac2-d84e9fbaf7d3)
# (j'ai évidemment codé le reste c'était pour trouver les bonnes fcts à utiliser)
print("Nbr nodes = " + str(cart.tree_.node_count))
print("Accuracy train = " + str(accuracy_score(y_train, y_train_pred)))
print("Accuracy test = " + str(accuracy_score(y_test, y_test_pred)))

print("#=====================================#")

# --- Q3 --- #
# On read nos datas -> Déjà fait pour nous sur Ingi
train_df = pd.read_csv("DrugImmunity_train.csv")
test_df = pd.read_csv("DrugImmunity_test.csv")

#frame = pd.DataFrame(columns = ["Run", "NodeCount", "TrainAcc", "TestAcc"]) # le res

res_all = [] # lst qui va stocker ts les dicos i

for i in range(100):
    res_i = {}  # dico avec les res à l'iter i
    train_df_25 = train_df.sample(frac=0.25, random_state=i) # 25% du train set avec random diff à chaq iter

    X_train = train_df_25.drop(columns=["Label"])
    X_test = test_df.drop(columns=["Label"])
    y_train = train_df_25["Label"]
    y_test = test_df["Label"]

    cart = DecisionTreeClassifier(random_state=0)

    cart.fit(X_train, y_train) # on train

    # on prédit
    y_train_pred = cart.predict(X_train)
    y_test_pred = cart.predict(X_test)

    # on save nos res
    res_i["Run"] = i
    res_i["NodeCount"] = cart.tree_.node_count
    res_i["TrainAcc"] = accuracy_score(y_train, y_train_pred)
    res_i["TestAcc"] = accuracy_score(y_test, y_test_pred)

    res_all.append(res_i)


frame = pd.DataFrame(res_all) # on met nos res dans un df

mean_nb_nodes = frame["NodeCount"].mean()
mean_train_accur = frame["TrainAcc"].mean()
mean_test_accur = frame["TestAcc"].mean()

print("Mean nbr nodes = " + str(mean_nb_nodes))
print("Mean train accuracy = " + str(mean_train_accur))
print("Mean test accuracy = " + str(mean_test_accur))

print("#=====================================#")

# --- Q4 --- #
# On read nos datas -> Déjà fait pour nous sur Ingi
train_df = pd.read_csv("DrugImmunity_train.csv")
test_df = pd.read_csv("DrugImmunity_test.csv")

fraction_dataset = [0.01, 0.05, 0.1, 0.2, 0.5, 0.99]
res_all = [] # lst qui va stocker ts les dicos i

for frac_data in fraction_dataset:
    for i in range(100):
        res_i = {}  # dico avec les res à l'iter i
        train_df_frac = train_df.sample(frac=frac_data, random_state=i) # on prend une fraction du train set

        X_train = train_df_frac.drop(columns=["Label"])
        X_test = test_df.drop(columns=["Label"])
        y_train = train_df_frac["Label"]
        y_test = test_df["Label"]

        cart = DecisionTreeClassifier(random_state=0)

        cart.fit(X_train, y_train) # on train

        # on prédit
        y_train_pred = cart.predict(X_train)
        y_test_pred = cart.predict(X_test)

        # on save nos res
        res_i["Frac"] = frac_data
        res_i["Run"] = i
        res_i["NodeCount"] = cart.tree_.node_count
        res_i["TrainAcc"] = accuracy_score(y_train, y_train_pred)
        res_i["TestAcc"] = accuracy_score(y_test, y_test_pred)

        res_all.append(res_i)

frame = pd.DataFrame(res_all) # on met nos res dans un df

mean_nb_nodes = frame["NodeCount"].mean()
mean_train_accur = frame["TrainAcc"].mean()
mean_test_accur = frame["TestAcc"].mean()

print("Mean nbr nodes = " + str(mean_nb_nodes))
print("Mean train accuracy = " + str(mean_train_accur))
print("Mean test accuracy = " + str(mean_test_accur))

