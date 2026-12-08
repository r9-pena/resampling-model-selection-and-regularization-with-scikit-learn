"""
Resampling, Model Selection and Regularization with Scikit-Learn

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - load_data
import pandas as pd
from sklearn.datasets import load_diabetes

def load_data():
    # TODO: load_diabetes(as_frame=True); return (X DataFrame, y Series)
    df = load_diabetes(as_frame=True)
    x = df.data
    y = df.target
    return (x,y)

def describe_data(X, y):
    # TODO: {'n', 'p', 'features', 'y_mean' rounded to 2}
    n,p = X.shape
    features = X.columns.to_list()
    y_mean = round(float(y.mean()),2)
    return {'n':n,'p':p,'features':features,'y_mean':y_mean}

# Step 2 - train_test
from sklearn.model_selection import train_test_split

def train_test(X, y, test_size=0.25, random_state=0):
    # TODO: train_test_split; return (X_train, X_test, y_train, y_test)
    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=test_size,random_state=random_state)
    return X_train,X_test,y_train,y_test

# Step 3 - validation_set_curve
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

def poly_model(degree):
    # TODO: PolynomialFeatures(degree) -> LinearRegression
    poly = PolynomialFeatures(degree)
    return make_pipeline(poly,LinearRegression())

def validation_set_curve(X, y, feature, degrees, random_state):
    # TODO: 50/50 split of X[[feature]]; {degree: validation MSE rounded to 1 decimal}
    x_train, x_test, y_train, y_test = train_test_split(X[[feature]],y,test_size=0.5,random_state=random_state)
    dic = {}
    for degree in degrees:
        model=poly_model(degree)
        model.fit(x_train,y_train)
        y_pred = np.round(model.predict(x_test),1)
        dic[degree]=mean_squared_error(y_test,y_pred)
    return dic

def curve_spread(X, y, feature, degrees, seeds):
    # TODO: per degree, max - min of the validation MSE across seeds, rounded to 1 decimal
    s,d = len(seeds),len(degrees)
    dic = np.empty(shape=(s,d))
    for i, seed in enumerate(seeds):
        mse = validation_set_curve(X,y,feature,degrees,seed)
        dic[i,:] = [mse[d] for d in degrees]

    diff_mean = dic.max(axis=0) - dic.min(axis=0)
    key = {}
    for i,degree in enumerate(degrees):
        key[degree] = np.round(float(diff_mean[i]),1)
    return key

# Step 4 - cv_mse
import numpy as np
from sklearn.model_selection import KFold, LeaveOneOut, cross_val_score

def cv_mse(estimator, X, y, k=5, random_state=0):
    # TODO: shuffled KFold; cross_val_score with neg MSE; return (mean, se) rounded to 2 decimals
    kf = KFold(n_splits=k,shuffle=True,random_state=random_state)
    scores = -cross_val_score(estimator,X,y,cv=kf,scoring='neg_mean_squared_error')
    mean = np.round(scores.mean(),2)
    se = scores.std(ddof=1)/np.sqrt(k)
    se = np.round(se,2)
    return mean,se

def loocv_mse(estimator, X, y):
    # TODO: LeaveOneOut; mean squared error over held-out points, rounded to 2 decimals
    loo = LeaveOneOut()
    scores = -cross_val_score(estimator,X,y,cv=loo,scoring='neg_mean_squared_error')
    mean = np.round(scores.mean(),2)
    return mean

# Step 5 - cv_spread_by_k
import numpy as np

def cv_spread_by_k(estimator, X, y, ks, seeds):
    # TODO: {k: (mean of cv estimate over seeds, std ddof=1 over seeds)} rounded to 1 decimal
    k_mean = {}
    for k in ks:
        values = np.asarray([cv_mse(estimator,X,y,k,seed)[0] for seed in seeds])
        mean = np.mean(values).round(1)
        std = np.std(values,ddof=1).round(1)
        k_mean[k]= (mean,std)
    return k_mean

def compare_with_loocv(estimator, X, y, ks, seeds):
    # TODO: {'loocv': loocv_mse(...), 'kfold': cv_spread_by_k(...)}
    k_mean = {}
    k_mean['loocv'] = loocv_mse(estimator,X,y)
    k_mean['kfold'] = cv_spread_by_k(estimator,X,y,ks,seeds)
    return k_mean

# Step 6 - bootstrap_coefficients
import numpy as np
from sklearn.linear_model import LinearRegression

def bootstrap_coefficients(X, y, n_boot=200, random_state=0):
    # TODO: rng.integers(0, n, n) per replicate; fit LinearRegression on the resample; (n_boot, p) coefs
    n,p = X.shape
    coef = np.empty((n_boot,p))
    rng = np.random.default_rng(random_state)
    for i in range(n_boot):
        idx = rng.integers(0,n,n)
        x_boot = X.iloc[idx]
        y_boot = y.iloc[idx]

        model = LinearRegression()
        model.fit(x_boot,y_boot)
        coef[i] = model.coef_

    return coef

def bootstrap_se(coefs):
    # TODO: std over replicates (ddof=1), rounded to 2 decimals
    std = np.std(coefs,axis=0,ddof=1).round(2)
    return std

def ols_standard_errors(X, y):
    # TODO: sqrt(sigma2 * diag((A^T A)^-1)) without the intercept entry, rounded to 2 decimals
    n,p = X.shape
    model = LinearRegression()
    model.fit(X,y)
    A = np.column_stack((np.ones(n), X))
    y_hat = model.predict(X)
    residuals = y-y_hat
    sigma2 = np.sum(residuals**2)/(n-p-1)
    se = np.sqrt(sigma2*np.diagonal(np.linalg.inv((A.T@A)))).round(2)
    return se[1:]

# Step 7 - stepwise_path
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.linear_model import LinearRegression

def select_features(X, y, k, direction, cv):
    # TODO: SequentialFeatureSelector with neg MSE scoring; return the selected column names
    model = SequentialFeatureSelector(LinearRegression(),n_features_to_select=k,direction=direction,cv=cv,scoring='neg_mean_squared_error')
    model.fit(X,y)
    result = []
    mask = model.get_support()
    return X.columns[mask].tolist()

def stepwise_path(X, y, direction, cv):
    # TODO: {k: selected features} for k = 1..p-1, plus k = p -> all columns
    x = {}
    n,p = X.shape
    for i in range(p-1):
        features = select_features(X,y,i+1,direction,cv)
        x[i+1] = features
    x[p] = X.columns.to_list()
    return x

# Step 8 - score_path (not yet solved)
# TODO: implement

# Step 9 - one_se_rule (not yet solved)
# TODO: implement

# Step 10 - ridge_path (not yet solved)
# TODO: implement

# Step 11 - cv_curve (not yet solved)
# TODO: implement

# Step 12 - lasso_path (not yet solved)
# TODO: implement

# Step 13 - pcr_model (not yet solved)
# TODO: implement

# Step 14 - pls_model (not yet solved)
# TODO: implement

# Step 15 - fit_all (not yet solved)
# TODO: implement

# Step 16 - test_report (not yet solved)
# TODO: implement

