#%% Importando Dataset

import pandas as pd

df = pd.read_csv("student_habits_performance.csv")

#%% Importando libs

import matplotlib.pyplot as plt 
import seaborn as sns 
import numpy as np 

sns.set(style="whitegrid")

#%% Limpando nulos

print(df.isnull().sum().sum)

df.dropna(inplace = True)

df.isnull().sum()

#%% desativando warnings 

import warnings
warnings.filterwarnings("ignore")

#%% Explorando stats das variaveis metricas 

stats = df.describe().T      #T = Transcrever para melhor vizualização

#%% quantidade de valores das variaves categoricas
categorical_cols = df.describe(include = "object").columns
categorical_cols = categorical_cols.drop( "student_id")

for col in categorical_cols:
    print(f"Quantidade de valores diferentes da {col}: \n {df[col].value_counts()}")

#%% histograma 

df.hist(bins= 20, edgecolor="black")
plt.tight_layout()


#%% Criando Matriz de Correlação

sns.heatmap(df.corr(numeric_only = True), annot=True, cmap= "coolwarm", fmt=".2f")
plt.title("Matriz de Correlação")

#%% Scatter Plots

numeric_cols = df.describe().columns
numeric_cols = numeric_cols.drop("exam_score")

for col in numeric_cols:
    sns.scatterplot(data= df, x=col, y= "exam_score")
    plt.title(f"Scatter plot da variavel{col} vs Exam Score: ")
    plt.show()

#%% Feature Eng lib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor

#%% 
features = ["study_hours_per_day", "attendance_percentage", "mental_health_rating", "sleep_hours", "part_time_job"]

#%% 
target = "exam_score"

#%%
df_model = df[features + [target]].copy()
print(df_model)

#%%
le = LabelEncoder()

df_model["part_time_job"]= le.fit_transform(df_model["part_time_job"])

#%%
X = df_model[features]
y = df_model[target]

#%%

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

#%%

models = {
    "LinearRegression": {
        "model": LinearRegression(),
        "params": {}
        },    
    "DecisionTree":{
        "model": DecisionTreeRegressor(),
        "params": {"max_depth": [3,5,10], "min_samples_split": [2,5]}
        },
    "RandomForest": {
        "model": RandomForestRegressor(),
        "params": {"n_estimators": [50,100], "max_depth": [5,10]}        
        }
    }

#%%

top_models = []

#%%

for name, config in models.items():
    print(f"Tranining: {name}")
    
    grid = GridSearchCV(config["model"],config["params"], cv = 5, scoring= "neg_mean_squared_error")
    grid.fit(X_train,y_train)
    
    y_pred = grid.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    top_models.append({
        "model": name,
        "top_params": grid.best_params_,
        "rmse": rmse,
        "r2": r2
        })
    
#%%

resultado_df = pd.DataFrame(top_models)

#%%

resultado_df.sort_values(by="rmse")

#%%
import joblib

melhor_modelo = resultado_df.sort_values(by="rmse").iloc[0]

melhor_modelo_nome = melhor_modelo["model"]

melhor_modelo_config = models[melhor_modelo_nome]

#%%

final_model = melhor_modelo_config["model"]

final_model.fit(X,y)

#%%

joblib.dump(final_model, "best_model.pkl")

#%%
joblib.load("best_model.pkl").predict(X_test)
