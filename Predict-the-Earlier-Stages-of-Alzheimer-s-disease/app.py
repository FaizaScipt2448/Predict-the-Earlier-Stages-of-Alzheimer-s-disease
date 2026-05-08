import sys
import os
import math
import pickle
import numpy as np
from flask import Flask, request, render_template

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------
# Compatibility fixes for old sklearn models
# ----------------------------------
import sklearn.preprocessing
import sklearn.svm
import sklearn.linear_model

sys.modules['sklearn.preprocessing.data'] = sklearn.preprocessing
sys.modules['sklearn.svm.classes'] = sklearn.svm
sys.modules['sklearn.linear_model.logistic'] = sklearn.linear_model
# ----------------------------------
app = Flask(__name__)

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

# ----------------------------------
# Load scaler
with open(os.path.join(BASE_DIR, "scaler.bin"), "rb") as fp:
    scaler = pickle.load(fp)

# Load Linear SVM
with open(os.path.join(BASE_DIR, "LinearSVM.bin"), "rb") as fp:
    model1 = pickle.load(fp)

# Load Logistic Regression
with open(os.path.join(BASE_DIR, "LogisticRegression.bin"), "rb") as fp:
    model2 = pickle.load(fp)

# ----------------------------------
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():

    cystatin_c = request.form.get('Cystatin_C')
    mmp10      = request.form.get('MMP10')
    tau        = request.form.get('tau')

    int_features = [[float(cystatin_c), float(mmp10), float(tau)]]

    # Scale features
    final_features = scaler.transform(int_features)

    # SVM probability
    out1 = sigmoid(model1.decision_function(final_features))

    # Logistic regression probability
    out2 = model2.predict_proba(final_features)[:, 1]

    # Average prediction
    final_output = np.mean((out1, out2), axis=0)

    output = str(round(final_output[0] * 100, 2))

    return render_template(
        'index.html',
        prediction_text=f'Chance of Alzheimer disease {output}%',
        cystatin_c=cystatin_c,
        mmp10=mmp10,
        tau=tau,
    )

# ----------------------------------
if __name__ == "__main__":
    app.run(debug=True)