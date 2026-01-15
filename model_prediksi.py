# model_prediksi.py
import pickle
import numpy as np

def load_model():
    with open('model_regresi.pkl', 'rb') as f:
        model = pickle.load(f)
    return model

def predict(tugas, kuis, uts, uas):
    model = load_model()
    input_data = np.array([[tugas, kuis, uts, uas]])
    prediksi = model.predict(input_data)[0]
    return round(prediksi, 2)