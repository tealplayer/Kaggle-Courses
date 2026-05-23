import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from sklearn.impute import SimpleImputer

from sklearn.ensemble import RandomForestRegressor

iowa_file_path = '/Users/srgtchuckles/projects/kaggle/input/home-data-for-ml-course/train.csv'
home_data = pd.read_csv(iowa_file_path)

y = home_data.SalePrice

features = ['LotArea', 'YearBuilt', '1stFlrSF', '2ndFlrSF', 'FullBath', 'BedroomAbvGr', 'TotRmsAbvGrd']

X = home_data.drop(['SalePrice'], axis=1)
#print(X.head())

X_train, X_val, y_train, y_val = train_test_split(X, y, random_state=0)

model = RandomForestRegressor(random_state=1)
model.fit(X_train, y_train)

model_preds = model.predict(X_val)
mae = mean_absolute_error(model_preds, y_val)
print(f"First MAE: {mae}")

#melb_preds = home_data.drop(['SalePrice'], axis=1)
#X = melb_preds.select_dtypes(exclude=['object'])

train_X, val_X, train_y, val_y = train_test_split(X, y, random_state=1)

def score_dataset(X_train, X_valid, y_train, y_valid):
    model = RandomForestRegressor(n_estimators=10, random_state=0)
    model.fit(X_train, y_train)

    preds = model.predict(X_valid)
    return mean_absolute_error(y_valid, preds)

# Approach 1
cols_with_missing = [col for col in X.columns if X[col].isnull().any()]

reduced_train_X = train_X.drop(cols_with_missing, axis=1)
reduced_val_X = val_X.drop(cols_with_missing, axis=1)

print(f"MAE by dropping cols with missing values: {score_dataset(train_X, val_X, train_y, val_y)}")
# MAE is worse if just dropping the columns

# Approach 2
imputer = SimpleImputer()

imputed_train_X = pd.DataFrame(imputer.fit_transform(train_X))
imputed_val_X = pd.DataFrame(imputer.transform(val_X))

imputed_train_X.columns = train_X.columns
imputed_val_X.columns = val_X.columns

print(f"MAE from Imputation: {score_dataset(imputed_train_X, imputed_val_X, train_y, val_y)}")
# MAE is the same as in Approach 1

# Approach 3
train_X_plus = train_X.copy()
val_X_plus = val_X.copy()

for col in cols_with_missing:
    train_X_plus[col + '_was_missing'] = train_X_plus[col].isnull()
    val_X_plus[col + '_was_missing'] = val_X_plus[col].isnull()

imputed_train_X_plus = pd.DataFrame(imputer.fit_transform(train_X_plus))
imputed_val_X_plus = pd.DataFrame(imputer.transform(val_X_plus))

print(f"MAE for extended imputation: {score_dataset(imputed_train_X_plus, imputed_val_X_plus, train_y, val_y)}")
# MAE is better than Approaches 1 and 2

print(train_X.shape)
missing_val_count_by_column = (train_X.isnull().sum())
print(missing_val_count_by_column[missing_val_count_by_column > 0])
