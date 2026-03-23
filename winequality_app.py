from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse
import pickle
import uvicorn

app = FastAPI()

# Load model
with open("winequality_model.pkl", "rb") as f:
    classifier = pickle.load(f)

# ---------------- UI ----------------
@app.get("/", response_class=HTMLResponse)
def main_page():
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Wine Quality Predictor</title>
        <style>
            body {
                font-family: Arial;
                background: #f4f4f4;
                padding: 40px;
            }
            h1 { color: #7B1E3C; }
            .container {
                display: flex;
                gap: 40px;
                flex-wrap: wrap;
            }
            .box {
                background: white;
                padding: 20px;
                border-radius: 12px;
                width: 350px;
                box-shadow: 0 0 10px rgba(0,0,0,0.2);
            }
            input, button {
                width: 100%;
                padding: 8px;
                margin: 6px 0;
            }
            button {
                background: #7B1E3C;
                color: white;
                border: none;
                border-radius: 6px;
                cursor: pointer;
            }
            button:hover {
                background: #B11226;
            }
            .result {
                margin-top: 10px;
                font-weight: bold;
            }
        </style>
    </head>

    <body>
        <h1>🍷 Wine Quality Predictor</h1>

        <div class="container">

            <!-- Manual Input -->
            <div class="box">
                <h3>Predict from Input</h3>

                <input type="number" step="any" id="alcoho" placeholder="Alcohol">
                <input type="number" step="any" id="volatile_acidity" placeholder="Volatile Acidity">
                <input type="number" step="any" id="sulphates" placeholder="Sulphates">
                <input type="number" step="any" id="total_sulfur_dioxide" placeholder="Total Sulfur Dioxide">
                <input type="number" step="any" id="density" placeholder="Density">

                <button onclick="predict()">Predict</button>
                <div class="result" id="result"></div>
            </div>

            <!-- CSV Upload -->
            <div class="box">
                <h3>Predict from CSV</h3>

                <input type="file" id="csvFile">
                <button onclick="predictFile()">Upload & Predict</button>
                <div class="result" id="fileResult"></div>
            </div>

        </div>

        <script>
            async function predict() {
                const alcoho = document.getElementById("alcoho").value;
                const volatile_acidity = document.getElementById("volatile_acidity").value;
                const sulphates = document.getElementById("sulphates").value;
                const total_sulfur_dioxide = document.getElementById("total_sulfur_dioxide").value;
                const density = document.getElementById("density").value;

                const response = await fetch(
                    `/predict?alcoho=${alcoho}&volatile_acidity=${volatile_acidity}&sulphates=${sulphates}&total_sulfur_dioxide=${total_sulfur_dioxide}&density=${density}`
                );

                const data = await response.json();
                document.getElementById("result").innerText =
                    "Predicted Wine Quality: " + data.prediction;
            }

            async function predictFile() {
                const fileInput = document.getElementById("csvFile");
                const file = fileInput.files[0];

                const formData = new FormData();
                formData.append("file", file);

                const response = await fetch("/predict_file", {
                    method: "POST",
                    body: formData
                });

                const data = await response.json();
                document.getElementById("fileResult").innerText =
                    "Predictions: " + data.predictions.join(", ");
            }
        </script>
    </body>
    </html>
    """

# ---------------- Predict API ----------------
@app.get("/predict")
def predict(alcoho: float,
            volatile_acidity: float,
            sulphates: float,
            total_sulfur_dioxide: float,
            density: float):

    input_data = [[
        alcoho,
        volatile_acidity,
        sulphates,
        total_sulfur_dioxide,
        density
    ]]

    prediction = classifier.predict(input_data)
    return {"prediction": float(prediction[0])}

# ---------------- CSV Predict API ----------------
@app.post("/predict_file")
def predict_file(file: UploadFile = File(...)):
    df = pd.read_csv(file.file)
    prediction = classifier.predict(df)
    return {"predictions": prediction.tolist()}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
