# train_model.py
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import pickle

# Load data
df = pd.read_csv('data_nilai.csv')

# Fitur: Tugas, Kuis, UTS, UAS | Target: Nilai_Akhir
X = df[['Tugas', 'Kuis', 'UTS', 'UAS']]
y = df['Nilai_Akhir']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Evaluasi
pred = model.predict(X_test)
print("MSE:", mean_squared_error(y_test, pred))
print("R² Score:", r2_score(y_test, pred))
print("Koefisien:", model.coef_)
print("Intercept:", model.intercept_)

# Simpan model
with open('model_regresi.pkl', 'wb') as f:
    pickle.dump(model, f)

print("Model berhasil disimpan sebagai model_regresi.pkl")