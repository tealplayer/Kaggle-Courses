import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

from sklearn.ensemble import RandomForestRegressor

from sklearn.preprocessing import OrdinalEncoder
from sklearn.preprocessing import OneHotEncoder

from sklearn.impute import SimpleImputer

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

iowa_file_path = '/Users/srgtchuckles/projects/kaggle/input/home-data-for-ml-course/train.csv'
home_data = pd.read_csv(iowa_file_path)

melb_data = pd.read_csv('/Users/srgtchuckles/Documents/melbourne_ml/melb_data.csv')

y = melb_data.Price

melb_preds = melb_data.drop(['Price'], axis=1)
X = melb_data.drop(['Price'], axis=1)

train_X, val_X, train_y, val_y = train_test_split(X, y, random_state=1)

def score_dataset(X_train, X_valid, y_train, y_valid):
    model = RandomForestRegressor(n_estimators=100, random_state=0)
    model.fit(X_train, y_train)

    preds = model.predict(X_valid)
    return mean_absolute_error(y_valid, preds)

# Drop columns w/ missing values
cols_with_missing = [col for col in train_X.columns if train_X[col].isnull().any()] 

train_X.drop(cols_with_missing, axis=1, inplace=True)
val_X.drop(cols_with_missing, axis=1, inplace=True)

# Use train_X here, not X
low_cardinality_cols = [cname for cname in train_X.columns if train_X[cname].nunique() < 10 and train_X[cname].dtype == "object"]

numerical_cols = [cname for cname in train_X.columns if train_X[cname].dtype in ['int64', 'float64']]

my_cols = low_cardinality_cols + numerical_cols
X_train = train_X[my_cols].copy()
X_valid = val_X[my_cols].copy()

s = (X_train.dtypes == 'object')
object_cols = list(s[s].index)

print(object_cols)

# Approach 1
dropped_X_train = X_train.select_dtypes(exclude=['object'])
dropped_X_val = X_valid.select_dtypes(exclude=['object'])

print(f"MAE for Approach 1 of dropping columns w/ categorical variables: {score_dataset(dropped_X_train, dropped_X_val, train_y, val_y)}")

# Approach 2
label_Xtrain = X_train.copy()
label_Xval = X_valid.copy()

ordinalEncoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)

label_Xtrain[object_cols] = ordinalEncoder.fit_transform(X_train[object_cols])
label_Xval[object_cols] = ordinalEncoder.transform(X_valid[object_cols])

print(f"MAE for Approach 2 of Ordinal Encoding: {score_dataset(label_Xtrain, label_Xval, train_y, val_y)}")

# Approach 3
OHEncoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)

OH_train = pd.DataFrame(OHEncoder.fit_transform(X_train[object_cols]))
OH_val = pd.DataFrame(OHEncoder.transform(X_valid[object_cols]))

OH_train.index = X_train.index
OH_val.index = X_valid.index

num_train = X_train.drop(object_cols, axis=1)
num_val = X_valid.drop(object_cols, axis=1)

OH_X_train = pd.concat([num_train, OH_train], axis=1)
OH_X_val = pd.concat([num_val, OH_val], axis=1)

OH_X_train.columns = OH_X_train.columns.astype("str")
OH_X_val.columns = OH_X_val.columns.astype("str")

print(f"MAE for Approach 3 of One-Hot Encoding: {score_dataset(OH_X_train, OH_X_val, train_y, val_y)}")

# Pipelines
num_transformer = SimpleImputer()

cat_transformer = Pipeline(steps=[('imputer', SimpleImputer(strategy='most_frequent')), 
                                  ('Onehot', OneHotEncoder(handle_unknown='ignore'))])

preprocessor = ColumnTransformer(transformers=[('num', num_transformer, numerical_cols), 
                                               ('cat', cat_transformer, object_cols)])

model = RandomForestRegressor(n_estimators=100, random_state=0)

pipeline = Pipeline(steps=[('preprocessor', preprocessor), 
                     ('model', model)])

pipeline.fit(X_train, train_y)
preds = pipeline.predict(X_valid)
mae = mean_absolute_error(preds, val_y)

print(f"MAE using pipelines: {mae}")

# Go back and switch the method used to address missing values, as the reason previous approaches had lower MAE scores 
# than the pipeline method was that they dropped cols w/ missing vals while pipeline used Imputation
