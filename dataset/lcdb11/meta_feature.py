"""Learners of LCDB 1.1 and the learner subset of LCDB 1.1 Curated (Appendix E.1)."""

# Learner axis of the HDF5 array.
learner_zoo_26 = [
    "SVM_Linear",
    "SVM_Poly",
    "SVM_RBF",
    "SVM_Sigmoid",
    "DecisionTree",
    "ExtraTree",
    "LogisticRegression",
    "PassiveAggressive",
    "Perceptron",
    "RidgeClassifier",
    "SGDClassifier",
    "MLP",
    "LDA",
    "QDA",
    "BernoulliNB",
    "MultinomialNB",
    "ComplementNB",
    "GaussianNB",
    "KNN",
    "NearestCentroid",
    "ens.ExtraTrees",
    "ens.RandomForest",
    "ens.GradientBoosting",
    "DummyClassifier",
    "CatBoost",
    "RealMLP",
]

# The 15 learners of LCDB 1.1 Curated. The 126 datasets are listed in curated_datasets.csv.
lcdb11_clean_learner_ids = [1, 2, 4, 5, 6, 9, 12, 17, 18, 19, 20, 21, 22, 24, 25]
lcdb11_clean_learner_names = [learner_zoo_26[i] for i in lcdb11_clean_learner_ids]


def resolve_lcdb11_learner_ids() -> list[int]:
    return list(lcdb11_clean_learner_ids)


def resolve_lcdb11_learner_names() -> list[str]:
    return list(lcdb11_clean_learner_names)
