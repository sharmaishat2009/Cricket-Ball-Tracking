import joblib
import pandas as pd

model = joblib.load("telecom_tower_model.pkl")

new_data = pd.DataFrame({
    "Tower_ID": [1001],
    "Temperature_C": [55],
    "Battery_Voltage": [11.2],
    "Power_Consumption_W": [420],
    "Signal_Strength_Percent": [82],
    "Fan_Speed_RPM": [2500],
    "Humidity_Percent": [60],
    "Traffic_Load": [75],
    "Tower_Age_Years": [8]
})

prediction = model.predict(new_data)

if prediction[0] == 1:
    print("Hardware Failure Predicted")
else:
    print("Tower is Healthy")

