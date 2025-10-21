import pickle
import bz2
from flask import Flask, request, jsonify, render_template
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from app_logger import log
from mongodb import mongodbconnection
import warnings
warnings.filterwarnings("ignore")


app = Flask(__name__)

FEATURE_ORDER = [
    'sea_surface_temperature',
    'wind_gust_speed',
    'wave_height',
    'visibility_range',
    'barometric_pressure'
]

FEATURE_ORDER_REG = [
    'sea_surface_temperature_reg',
    'wind_gust_speed_reg',
    'wave_height_reg',
    'visibility_range_reg',
    'barometric_pressure_reg'
]

# Import Classification and Regression model file
pickle_in = bz2.BZ2File('model/classification.pkl', 'rb')
R_pickle_in = bz2.BZ2File('model/regression.pkl', 'rb')
model_C = pickle.load(pickle_in)
model_R = pickle.load(R_pickle_in)

# Data retrieved from DB using mongoconnection module
dbcon = mongodbconnection(username='mongodb', password='12345')
list_cursor = dbcon.getdata(dbName='FireDataML', collectionName='ml_task')
log.info('Connected to Mongodb and data retrieved')

# Data From MongoDB is used for Standardization
df = pd.DataFrame(list_cursor)
df.drop('_id', axis=1, inplace=True)
log.info('DataFrame created')
scaler = StandardScaler()
X = df.drop(['FWI', 'Classes'], axis=1)
# Standardize
X_reg_scaled = scaler.fit_transform(X)
log.info('Standardization done')


# Route for homepage
@app.route('/')
def home():
    log.info('Home page loaded successfully')
    return render_template('index.html')


# Route for API Testing
@app.route('/predict_api', methods=['POST'])
def predict_api():
    try:
        data = request.json['data']
        log.info('Input from Api testing %s', data)
        new_data = [[float(data[feature]) for feature in FEATURE_ORDER]]
        final_data = scaler.transform(new_data)
        output = int(model_C.predict(final_data)[0])
        if output == 1:
            text = 'Platform operating outside safe limits'
        else:
            text = 'Platform conditions nominal'
        return jsonify(text, output)
    except Exception as e:
        output = 'Check the in input again!'
        log.error('error in input from Postman', e)
        return jsonify(output)


# Route for Classification Model
@app.route('/predict', methods=['POST'])
def predict():
    try:
        values = []
        for feature in FEATURE_ORDER:
            raw_value = request.form.get(feature)
            if raw_value is None:
                raise ValueError(f"Missing form field: {feature}")
            values.append(float(raw_value))
        final_features = [np.array(values)]
        final_features = scaler.transform(final_features)
        output = model_C.predict(final_features)[0]
        log.info('Prediction done for Classification model')
        if output == 0:
            text = 'Conditions nominal — continue standard operations.'
        else:
            text = 'Elevated risk detected — initiate mitigation protocols.'
        return render_template('index.html', prediction_text1="{} --- Incident probability score: {}".format(text, output))
    except Exception as e:
        log.error('Input error, check input', e)
        return render_template('index.html', prediction_text1="Check the Input again!!!")


# Route for Regression Model
@app.route('/predictR', methods=['POST'])
def predictR():
    try:
        values = []
        for feature in FEATURE_ORDER_REG:
            raw_value = request.form.get(feature)
            if raw_value is None:
                raise ValueError(f"Missing form field: {feature}")
            values.append(float(raw_value))
        data = scaler.transform([np.array(values)])
        output = model_R.predict(data)[0]
        log.info('Prediction done for Regression model')
        if output > 15:
            return render_template('index.html', prediction_text2="Composite stress index is {:.4f} ---- Warning! Schedule immediate inspection.".format(output))
        else:
            return render_template('index.html', prediction_text2="Composite stress index is {:.4f} ---- Stable operating window.".format(output))
    except Exception as e:
        log.error('Input error, check input', e)
        return render_template('index.html', prediction_text2="Check the Input again!!!")


# Run APP in Debug mode
if __name__ == "__main__":
    app.run(debug=False)
