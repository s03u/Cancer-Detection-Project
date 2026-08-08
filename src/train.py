from pathlib import Path
import sys
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score
from sklearn.model_selection import train_test_split
import mlflow
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from xgboost import XGBClassifier


mlflow.set_experiment("cancer detection model experiment")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preprocessing.preprocess import Data

PATH = ROOT / 'data' / 'data.csv'
data = pd.read_csv(PATH)

x = data.drop(['diagnosis', 'id', 'Unnamed: 32'], axis = 1)
y = data['diagnosis']
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.2, random_state = 42)

preprocessor = Data()
preprocessor_transformer = preprocessor.preprocess_data(x_train)

x_train = preprocessor_transformer.fit_transform(x_train)

models = {
    'Logistic Regression': LogisticRegression(max_iter = 100),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Naive Bayes': MultinomialNB()
}

x_test = preprocessor_transformer.transform(x_test)
for name, algo in models.items():
    with mlflow.start_run(run_name = name):
        algo.fit(x_train, y_train)

        y_pred = algo.predict(x_test)

        # calculate metrics
        acc_score = accuracy_score(y_test, y_pred)
        pre_score = precision_score(y_test, y_pred, pos_label='M')
        rec_score = recall_score(y_test, y_pred, pos_label='M')
        f1 = f1_score(y_test, y_pred, pos_label='M')

        # store metrics in mlflow
        mlflow.log_metric('accuracy', acc_score)
        mlflow.log_metric('precision', pre_score)
        mlflow.log_metric('recall', rec_score)
        mlflow.log_metric('f1_score', f1)

        # log model
        mlflow.sklearn.log_model(algo, name = name)

        # message
        print(f'{name} saved successfully in mlflow')
    

# model = LogisticRegression()
# model.fit(x_train, y_train)

# x_test = preprocessor_transformer.transform(x_test)
# y_pred = model.predict(x_test)

# score = accuracy_score(y_test, y_pred)

# print(score)
# print(f1_score(y_test, y_pred))