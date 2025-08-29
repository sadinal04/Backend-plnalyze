from fastapi import FastAPI, UploadFile, File, HTTPException
import pandas as pd
import tempfile
import sys, os
sys.path.append(os.path.dirname(__file__))
from inference import run_inference

app = FastAPI()

@app.post("/predict-serpo")
async def predict_serpo(
    file_gangguan: UploadFile = File(...)
):
    try:
        # Simpan file upload ke temporary file
        with tempfile.NamedTemporaryFile(delete=False) as tmp_gangguan:
            tmp_gangguan.write(await file_gangguan.read())
            tmp_gangguan.flush()

            # Panggil fungsi inference
            result = run_inference(
                file_gangguan=tmp_gangguan.name,
                file_serpo="backend/Datasets/DATA MARKING SERPO LAYANAN IPVPN.xlsx",
                model_path="backend/model_GradientBoosting.pkl",
                encoder_path="backend/label_encoder.pkl"
            )
    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=f"File tidak ditemukan: {e}")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {e}")

    # Kembalikan hasil overview, daftar tim, dan data detail per kasus
    raw_df = result["raw"]
    
    # Konversi DataFrame ke format yang bisa di-serialize
    detail_kasus = []
    for _, row in raw_df.iterrows():
        detail_kasus.append({
            "no_tiket": str(row.get("No Tiket", "")),
            "nama_service": str(row.get("Nama Service", "")),
            "sid": str(row.get("SID", "")),
            "durasi_total_menit": float(row.get("Durasi Total", 0)),
            "durasi_jam": float(row.get("durasi_jam", 0)),
            "penyebab": str(row.get("Penyebab", "")),
            "keterangan": str(row.get("Keterangan.1", "")),
            "tim_serpo": str(row.get("tim_serpo", "")),
            "kategori_penyebab": str(row.get("Kategori", "")),
            "prediksi_kinerja": str(row.get("Prediksi_Kinerja", "")),
            "ada_kendala": bool(row.get("ada_kendala", False))
        })
    
    return {
        "overview": result["overview"],
        "daftar_tim": result["daftar_tim"],
        "detail_kasus": detail_kasus
    }