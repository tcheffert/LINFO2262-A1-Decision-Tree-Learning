from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import pandas as pd
import numpy as np

# # --- Q1 --- #

# # On read nos datas -> Déjà fait pour nous sur Ingi
# train_df = pd.read_csv("DrugImmunity_train.csv")
# test_df = pd.read_csv("DrugImmunity_test.csv")

# res_all_TestAcc = []    #lst qui va stocker ts les TestAcc pr les 30 iter

# for i in range(30):
#     res_TestAcc_i = {}    #TestAcc pr l'iter i

#     X_train = train_df.drop(columns=["Label"])  #entire dataset
#     X_test = test_df.drop(columns=["Label"])
#     y_train = train_df["Label"]
#     y_test = test_df["Label"]

#     cart = DecisionTreeClassifier(random_state=i)

#     cart.fit(X_train, y_train) # on train

#     # on prédit
#     y_train_pred = cart.predict(X_train)
#     y_test_pred = cart.predict(X_test)

#     # on save nos res
#     res_TestAcc_i["Run"] = i
#     res_TestAcc_i["TestAcc"] = accuracy_score(y_test, y_test_pred)

#     res_all_TestAcc.append(res_TestAcc_i)

# frame = pd.DataFrame(res_all_TestAcc)
# print(frame["TestAcc"].mean())


# --- Q2 --- #
# J'ai dmd de l'aide à ChatGPT pour m'aider à la compréhension de la consigne. J'avais un peu de mal à visualiser 
# ce qu'on me demandait clairement. Pour preuve je mets le lien de mon chat ici : https://chatgpt.com/share/6995cd9c-cb5c-800c-8ac2-d84e9fbaf7d3
# C'est le chat que j'ai utilisé pour le projet donc il y a pe d'autres questions ds celui-ci

from collections import Counter 

# On read nos datas -> Déjà fait pour nous sur Ingi
train_df = pd.read_csv("DrugImmunity_train.csv")
test_df = pd.read_csv("DrugImmunity_test.csv")

X_train = train_df.drop(columns=["Label"])
X_test = test_df.drop(columns=["Label"])
y_train = train_df["Label"]
y_test = test_df["Label"]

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

    

tree_lst = bagging_fit(X_train, y_train, 10, 0) # on fit notre bagging avec 10 trees et random_state 0
y_test_pred = bagging_predict(tree_lst, X_test) # on prédit avec notre bagging