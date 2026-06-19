# 🏠 House Price Prediction – Streamlit App

Predict Boston house prices using an XGBoost model, served via a Streamlit web interface.

---

## 📁 Project Structure

```
house_price_app/
├── app.py            ← Streamlit front-end
├── train_model.py    ← Trains & saves model.pkl
├── requirements.txt  ← Python dependencies
├── .gitignore
└── README.md
```

---

## 🚀 Step-by-Step Setup (VS Code)

### Step 1 – Open the folder in VS Code
```
File → Open Folder → select the house_price_app folder
```

### Step 2 – Create & activate a virtual environment
Open the **VS Code Terminal** (`Ctrl + `` ` ``) and run:

**Windows**
```bash
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux**
```bash
python -m venv venv
source venv/bin/activate
```

### Step 3 – Install dependencies
```bash
pip install -r requirements.txt
```

### Step 4 – Train the model (creates model.pkl)
```bash
python train_model.py
```
You should see R² and MAE scores printed, and a `model.pkl` file will appear.

### Step 5 – Launch the Streamlit app
```bash
streamlit run app.py
```
Your browser will open automatically at **http://localhost:8501**

---

## 🎯 How to use the app

1. Use the **sliders** to set the 13 housing features.
2. Click **🔮 Predict Price**.
3. The estimated price (in USD) appears instantly.
4. Expand **📋 View input summary** to review your inputs.

---

## 📊 Features (Boston Housing Dataset)

| Feature  | Description |
|----------|-------------|
| CRIM     | Per capita crime rate |
| ZN       | % residential land zoned for large lots |
| INDUS    | % non-retail business acres |
| CHAS     | Charles River adjacency (0/1) |
| NOX      | Nitric oxides concentration |
| RM       | Average rooms per dwelling |
| AGE      | % units built before 1940 |
| DIS      | Distance to employment centres |
| RAD      | Highway accessibility index |
| TAX      | Property-tax rate per $10,000 |
| PTRATIO  | Pupil-teacher ratio |
| B        | Black population proportion index |
| LSTAT    | % lower-status population |

---

## 🛠 Troubleshooting

| Problem | Fix |
|---------|-----|
| `model.pkl not found` | Run `python train_model.py` first |
| Module not found | Make sure your venv is activated and `pip install -r requirements.txt` was run |
| Port already in use | Run `streamlit run app.py --server.port 8502` |
