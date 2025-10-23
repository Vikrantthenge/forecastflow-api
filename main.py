from fastapi import FastAPI, UploadFile, Form
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import tempfile
import os
from model_utils import preprocess_data, train_model

app = FastAPI(title="ForecastFlow API")

# Enable CORS for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Replace with frontend domain in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/forecast/")
async def forecast(
    file: UploadFile,
    model_type: str = Form(...),
    forecast_horizon: int = Form(...),
    test_size: float = Form(0.2)
):
    try:
        df = pd.read_csv(file.file)
        df_transformed = preprocess_data(df)
        preds, metrics = train_model(df_transformed, model_type, forecast_horizon, test_size)

        # Save predictions to temp CSV
        with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
            preds.to_csv(tmp.name, index=False)
            tmp_path = tmp.name

        return {
            "metrics": metrics,
            "download_url": f"/download/{os.path.basename(tmp_path)}"
        }

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.get("/download/{filename}")
def download_file(filename: str):
    file_path = os.path.join(tempfile.gettempdir(), filename)
    if os.path.exists(file_path):
        return FileResponse(file_path, media_type="text/csv", filename=filename)
    return JSONResponse(status_code=404, content={"error": "File not found"})