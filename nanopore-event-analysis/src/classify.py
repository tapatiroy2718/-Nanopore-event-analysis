"""
classify.py — tell the two molecule types apart.

Unsupervised: Gaussian Mixture Model on (depth, log dwell). This is what you do
in a real experiment when you do NOT know the labels — do the events form
separate populations?

Supervised: Random Forest on all features, scored with stratified 5-fold
cross-validation. Possible here because the simulation gives us true labels.
"""
import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, adjusted_rand_score


def gmm_cluster(features, n_components=2, seed=0):
    X = StandardScaler().fit_transform(features[["depth_pA", "log_dwell"]])
    gmm = GaussianMixture(n_components=n_components, random_state=seed).fit(X)
    labels = gmm.predict(X)
    # name clusters so that the deeper one is "B" (makes comparison with truth easy)
    deeper = np.argmax([features["depth_pA"][labels == k].mean() for k in range(n_components)])
    return np.where(labels == deeper, "B", "A")


def random_forest_cv(X, y, seed=0):
    clf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=seed)
    n_splits = min(5, np.bincount(np.unique(y, return_inverse=True)[1]).min())
    if n_splits < 2:
        return None
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    pred = cross_val_predict(clf, X, y, cv=cv)
    clf.fit(X, y)
    return {"pred": pred, "accuracy": accuracy_score(y, pred),
            "confusion": confusion_matrix(y, pred, labels=["A", "B"]),
            "importances": clf.feature_importances_}


def gmm_scores(y_true, y_gmm):
    return {"accuracy": accuracy_score(y_true, y_gmm), "ARI": adjusted_rand_score(y_true, y_gmm)}
