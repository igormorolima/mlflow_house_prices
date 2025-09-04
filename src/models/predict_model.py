import mlflow
logged_model = 'file:///C:/Users/igor_/OneDrive/%C3%81rea%20de%20Trabalho/Dados/Alura/MLflow/mlflow/mlruns/656840857922972844/models/m-6f31df713fa84f638b32fb7e555e95a5/artifacts'

# Load model as a PyFuncModel
loaded_model = mlflow.pyfunc.load_model(logged_model)

# Predict on a Pandas DataFrame
import pandas as pd

data = pd.read_csv('data/processed/casas_X.csv')
predicted = loaded_model.predict(data)

data['predicted'] = predicted
data.to_csv('precos.csv')