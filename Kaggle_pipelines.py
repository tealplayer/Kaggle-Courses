import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.preprocessing import OrdinalEncoder
from sklearn.preprocessing import OneHotEncoder

from sklearn.impute import SimpleImputer

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.model_selection import cross_val_score

melb_data = pd.read_csv('/Users/srgtchuckles/Documents/melbourne_ml/melb_data.csv')

y = melb_data.Price

melb_preds = melb_data.drop(['Price'], axis=1)
X = melb_data.drop(['Price'], axis=1)

train_X, val_X, train_y, val_y = train_test_split(X, y, random_state=1)

def score_dataset(X_train, X_valid, y_train, y_valid):
    model = RandomForestRegressor(n_estimators=10, random_state=0)
    model.fit(X_train, y_train)

    preds = model.predict(X_valid)
    return mean_absolute_error(y_valid, preds)

low_cardinality_cols = [cname for cname in train_X.columns if train_X[cname].nunique() < 10 and train_X[cname].dtype == "object"]

numerical_cols = [cname for cname in train_X.columns if train_X[cname].dtype in ['int64', 'float64']]

my_cols = low_cardinality_cols + numerical_cols
X_train = train_X[my_cols].copy()
X_valid = val_X[my_cols].copy()

s = (X_train.dtypes == 'object')
object_cols = list(s[s].index)

num_transformer = SimpleImputer()

cat_transformer = Pipeline(steps=[('impute', SimpleImputer(strategy='most_frequent')), 
                                  ('Onehot', OneHotEncoder(handle_unknown='ignore'))])

preprocessor = ColumnTransformer(transformers=[('num', num_transformer, numerical_cols), 
                                               ('cat', cat_transformer, object_cols)])

model = RandomForestRegressor(n_estimators=100, random_state=0)

pipeline = Pipeline(steps=[('preprocessor', preprocessor), 
                           ('model', model)])

print(model.get_params())

scores = -1 * cross_val_score(pipeline, X, y, cv=5, scoring="neg_mean_absolute_error")

print(f"MAE using cross-validation:\n {scores}")
print(f"Average MAE: {scores.mean()}")

xg_model = XGBRegressor(n_estimators=1000, learning_rate=0.05, random_state=0)

xg_pipeline = Pipeline(steps=[('preprocessor', preprocessor), 
                             ('model', xg_model)])
xg_pipeline2 = Pipeline(steps=[('preprocessor', preprocessor),
                               ('model', xg_model)])

xg_pipeline.fit(X_train, train_y)

preds = xg_pipeline.predict(X_valid)
mae = mean_absolute_error(preds, val_y)

print(f"XGBoost model MAE: {mae}")

xg_scores = -1 * cross_val_score(xg_pipeline2, X, y, cv=5, scoring="neg_mean_absolute_error", error_score='raise')

print(f"Average ME for XGBoost model using cross validation: {xg_scores.mean()}")
