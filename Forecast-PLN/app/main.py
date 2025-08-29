# main.py
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor
import joblib
import os
from fastapi import FastAPI, HTTPException, UploadFile, File
from typing import List
import io
from fastapi.responses import JSONResponse
from datetime import datetime
import json
import glob

# ===============================================
# --- Inisialisasi FastAPI ---
# ===============================================
app = FastAPI()

# ===============================================
# --- Load & persiapkan data ---
# ===============================================
BASE_DIR = os.path.dirname(__file__)
DATA_PATH = os.path.abspath(os.path.join(BASE_DIR, '..', 'data_lengkap.xlsx'))
MODELS_DIR = os.path.abspath(os.path.join(BASE_DIR, '..', 'models'))
os.makedirs(MODELS_DIR, exist_ok=True)
df = pd.read_excel(DATA_PATH)
# Normalize data types saat load awal
df['Tiket Open'] = pd.to_datetime(df['Tiket Open'], errors='coerce')
df['Durasi (Menit)'] = pd.to_numeric(df['Durasi (Menit)'], errors='coerce')
df['SID'] = df['SID'].astype(str).str.strip().str.upper()
df.loc[df['SID'].isin(['NAN', 'NONE', '']), 'SID'] = np.nan
if 'TIM SERPO' in df.columns:
    df['TIM SERPO'] = df['TIM SERPO'].astype(str).str.strip()
    df.loc[df['TIM SERPO'].isin(['nan', 'NONE', '']), 'TIM SERPO'] = np.nan

# Filter data
df = df.dropna(subset=['Tiket Open'])
df = df[df['Tiket Open'].dt.year >= 2000]
df = df[(df['Durasi (Menit)'] >= 1) & (df['Durasi (Menit)'] <= 1000)]

print(f"Data loaded: {len(df)} rows")

# Buat folder untuk simpan model
os.makedirs("models", exist_ok=True)

lag_weeks = 3

# Cache untuk plotting setelah training
trained_weekly_dict = {}
trained_model_dict = {}
model_meta_path = os.path.join(MODELS_DIR, "metadata.json")

def _load_metadata():
    try:
        if os.path.exists(model_meta_path):
            with open(model_meta_path, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        pass
    return {}

def _save_metadata(meta: dict):
    try:
        with open(model_meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
    except Exception:
        pass

# Helper: sanitize service name to model filename
def _service_to_model_path(service_name: str) -> str:
    sanitized = service_name.replace(' ', '_').replace('/', '_')
    return os.path.join(MODELS_DIR, f"model_{sanitized}.joblib")

def _load_model_for_service(service_name: str):
    path = _service_to_model_path(service_name)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail={
            "code": "MODEL_NOT_FOUND",
            "message": f"Model untuk service '{service_name}' belum dilatih",
            "service": service_name
        })
    try:
        return joblib.load(path)
    except Exception as e:
        raise HTTPException(status_code=500, detail={
            "code": "MODEL_LOAD_ERROR",
            "message": f"Gagal load model: {e}",
            "service": service_name
        })

def _get_tim_serpo_for_service(service_name: str):
    sub = df[df['Nama Service'] == service_name]
    if 'TIM SERPO' not in sub.columns or sub.empty:
        return None
    ser = sub['TIM SERPO'].dropna()
    if ser.empty:
        return None
    mode = ser.mode()
    return mode.iat[0] if not mode.empty else ser.iloc[-1]

# ===============================================
# --- Data ingestion/update from a folder ---
# ===============================================
def _read_even_sheets(folder_path: str) -> list[pd.DataFrame]:
    all_dfs: list[pd.DataFrame] = []
    excel_files = glob.glob(os.path.join(folder_path, "*.xlsx"))
    for file_path in excel_files:
        try:
            xls = pd.ExcelFile(file_path)
            sheet_names = xls.sheet_names
            even_sheets = [sheet_names[i] for i in range(len(sheet_names)) if i % 2 == 0]
            for sheet in even_sheets:
                temp_df = pd.read_excel(file_path, sheet_name=sheet, header=2)
                all_dfs.append(temp_df)
        except Exception:
            continue
    return all_dfs

def _normalize_columns(df_in: pd.DataFrame) -> pd.DataFrame:
    # Keep only required columns if present
    cols_map = {
        'Tiket Open': 'Tiket Open',
        'Durasi (Menit)': 'Durasi (Menit)',
        'Nama Service': 'Nama Service',
        'SID': 'SID',
    }
    present = [c for c in cols_map.keys() if c in df_in.columns]
    df_sel = df_in[present].copy()
    
    # Ensure types
    if 'Tiket Open' in df_sel.columns:
        df_sel['Tiket Open'] = pd.to_datetime(df_sel['Tiket Open'], errors='coerce')
    if 'Durasi (Menit)' in df_sel.columns:
        df_sel['Durasi (Menit)'] = pd.to_numeric(df_sel['Durasi (Menit)'], errors='coerce')
    
    # Normalize SID format: remove spaces, convert to uppercase, remove .0
    if 'SID' in df_sel.columns:
        df_sel['SID'] = df_sel['SID'].astype(str).str.strip().str.upper()
        # Remove .0 at the end of SID
        df_sel['SID'] = df_sel['SID'].replace(r'\.0$', '', regex=True)
        # Replace common variations
        df_sel['SID'] = df_sel['SID'].replace('NAN', np.nan)
        df_sel['SID'] = df_sel['SID'].replace('NONE', np.nan)
        df_sel['SID'] = df_sel['SID'].replace('', np.nan)
    
    if 'Nama Service' in df_sel.columns:
        df_sel['Nama Service'] = df_sel['Nama Service'].astype(str).str.strip()
        
    # Copy TIM SERPO if present
    if 'TIM SERPO' in df_in.columns:
        df_sel['TIM SERPO'] = df_in['TIM SERPO'].astype(str).str.strip()
        df_sel.loc[df_sel['TIM SERPO'].isin(['nan', 'NONE', '']), 'TIM SERPO'] = np.nan
        
    return df_sel

@app.post("/update_dataset")
def update_dataset(payload: dict):
    folder_path = payload.get('folder_path')
    if not folder_path or not os.path.isdir(folder_path):
        raise HTTPException(status_code=400, detail={"code":"INVALID_FOLDER","message":"Folder path tidak valid"})

    new_dfs = _read_even_sheets(folder_path)
    if not new_dfs:
        return {"success": False, "message": "Tidak ada file .xlsx valid pada folder"}

    # Normalize and concat
    normalized_list = [_normalize_columns(d) for d in new_dfs]
    new_concat = pd.concat(normalized_list, ignore_index=True)
    read_rows = int(sum(len(d) for d in normalized_list))
    # Drop rows with nulls in required columns
    required_cols = ['Tiket Open','Durasi (Menit)','Nama Service','SID']
    for col in required_cols:
        if col not in new_concat.columns:
            raise HTTPException(status_code=400, detail={"code":"MISSING_COLUMN","message":f"Kolom {col} tidak ditemukan"})
    new_concat = new_concat.dropna(subset=required_cols)
    valid_rows = int(len(new_concat))

    # Enrich TIM SERPO via existing df by SID
    global df
    has_tim_serpo = 'TIM SERPO' in df.columns
    tim_map = {}
    if has_tim_serpo:
        base = df[['SID','TIM SERPO']].dropna()
        tim_map = base.drop_duplicates(subset=['SID']).set_index('SID')['TIM SERPO'].to_dict()
    new_concat['TIM SERPO'] = new_concat['SID'].map(tim_map)
    dropped_tim = int(new_concat['TIM SERPO'].isna().sum())
    # drop rows with null after enrichment if any required
    new_concat = new_concat.dropna(subset=['TIM SERPO'])

    # Determine last dates
    existing_last = pd.to_datetime(df['Tiket Open'], errors='coerce').max() if 'Tiket Open' in df.columns else None
    new_last = pd.to_datetime(new_concat['Tiket Open'], errors='coerce').max()

    if existing_last is not None and new_last is not None and new_last <= existing_last:
        return {"success": True, "updated": False, "reason": "NOT_NEWER", "last_date": existing_last.date().isoformat(), "new_last": new_last.date().isoformat(), "read_rows": read_rows, "valid_rows": valid_rows, "dropped_tim_serpo": dropped_tim, "added_rows": 0}

    # Append only rows newer than existing_last
    if existing_last is not None:
        to_add = new_concat[new_concat['Tiket Open'] > existing_last].copy()
    else:
        to_add = new_concat.copy()
    added_rows = int(len(to_add))
    if added_rows == 0:
        return {"success": True, "updated": False, "reason": "NO_NEW_ROWS_AFTER_FILTER", "last_date": existing_last.date().isoformat() if existing_last is not None else None, "new_last": new_last.date().isoformat() if new_last is not None else None, "read_rows": read_rows, "valid_rows": valid_rows, "dropped_tim_serpo": dropped_tim, "added_rows": 0}

    # Update in-memory df and persist to excel
    df = pd.concat([df, to_add], ignore_index=True)
    # Reorder columns if needed
    col_order = ['Tiket Open','Durasi (Menit)','Nama Service','SID'] + (["TIM SERPO"] if 'TIM SERPO' in df.columns else [])
    col_order = [c for c in col_order if c in df.columns] + [c for c in df.columns if c not in col_order]
    df = df[col_order]
    df.to_excel(DATA_PATH, index=False)

    # Update metadata last_data_date
    meta = _load_metadata()
    last_data_date = pd.to_datetime(df['Tiket Open'], errors='coerce').max()
    if last_data_date is not None:
        last_iso = last_data_date.date().isoformat()
        for service in df['Nama Service'].dropna().unique():
            if service not in meta:
                meta[service] = {"service": service}
            meta[service]['last_data_date'] = last_iso
        _save_metadata(meta)

    return {"success": True, "updated": True, "last_date": last_iso if last_data_date is not None else None, "read_rows": read_rows, "valid_rows": valid_rows, "dropped_tim_serpo": dropped_tim, "added_rows": added_rows}

# Upload-based update: accept multiple Excel files directly
@app.post("/update_dataset_files")
async def update_dataset_files(files: List[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail={"code":"NO_FILES","message":"Tidak ada file yang diupload"})
    all_dfs: list[pd.DataFrame] = []
    for uf in files:
        try:
            content = await uf.read()
            bio = io.BytesIO(content)
            xls = pd.ExcelFile(bio)
            sheet_names = xls.sheet_names
            even_sheets = [sheet_names[i] for i in range(len(sheet_names)) if i % 2 == 0]
            for sheet in even_sheets:
                bio.seek(0)
                temp_df = pd.read_excel(bio, sheet_name=sheet, header=2)
                all_dfs.append(temp_df)
        except Exception:
            continue
    if not all_dfs:
        return {"success": False, "message": "Tidak ada sheet valid dari file yang diupload"}

    # Normalize and keep original for possible TIM SERPO column
    normalized = [_normalize_columns(d) for d in all_dfs]
    new_concat = pd.concat(normalized, ignore_index=True)
    read_rows = int(sum(len(d) for d in normalized))
    required_cols = ['Tiket Open','Durasi (Menit)','Nama Service','SID']
    for col in required_cols:
        if col not in new_concat.columns:
            raise HTTPException(status_code=400, detail={"code":"MISSING_COLUMN","message":f"Kolom {col} tidak ditemukan"})
    new_concat = new_concat.dropna(subset=required_cols)
    valid_rows = int(len(new_concat))

    global df
    # Fill TIM SERPO: prefer uploaded value if present, else map from existing df by SID
    if 'TIM SERPO' not in new_concat.columns:
        new_concat['TIM SERPO'] = None
    
    # Print data types dan sample sebelum mapping
    print("\nBefore mapping:")
    print(f"SID dtype in existing data: {df['SID'].dtype}")
    print(f"SID dtype in new data: {new_concat['SID'].dtype}")
    print("\nSample SIDs from existing data:")
    print(df['SID'].head().to_string())
    print("\nSample SIDs from new data:")
    print(new_concat['SID'].head().to_string())

    # Create mapping dari data yang sudah ada
    tim_map = {}
    if 'TIM SERPO' in df.columns:
        # Ambil data yang valid (SID dan TIM SERPO tidak null)
        base = df[df['SID'].notna() & df['TIM SERPO'].notna()][['SID','TIM SERPO']]
        if not base.empty:
            # Pastikan format SID konsisten
            base['SID'] = base['SID'].astype(str).str.strip().str.upper()
            # Ambil data terbaru untuk setiap SID
            base = base.sort_values('SID').groupby('SID').last()
            tim_map = base['TIM SERPO'].to_dict()
            print(f"\nFound {len(tim_map)} unique SIDs with TIM SERPO mappings")
    
    # Pastikan format SID di data baru konsisten
    new_concat['SID'] = new_concat['SID'].astype(str).str.strip().str.upper()
    new_concat.loc[new_concat['SID'].isin(['NAN', 'NONE', '']), 'SID'] = np.nan
    
    # Simpan jumlah TIM SERPO yang null sebelum mapping
    initial_null_tim = int(new_concat['TIM SERPO'].isna().sum())
    print(f"\nInitial null TIM SERPO count: {initial_null_tim}")
    
    # Apply mapping untuk SID yang sama
    new_concat['TIM SERPO'] = new_concat.apply(
        lambda row: row['TIM SERPO'] if pd.notna(row['TIM SERPO']) 
        else tim_map.get(row['SID']) if pd.notna(row['SID']) and row['SID'] in tim_map
        else None,
        axis=1
    )
    
    # Hitung berapa yang masih null setelah mapping
    dropped_tim = int(new_concat['TIM SERPO'].isna().sum())
    
    # Tidak menghapus baris yang TIM SERPO masih null
    # new_concat = new_concat.dropna(subset=['TIM SERPO'])

    existing_last = pd.to_datetime(df['Tiket Open'], errors='coerce').max() if 'Tiket Open' in df.columns else None
    new_last = pd.to_datetime(new_concat['Tiket Open'], errors='coerce').max()

    if existing_last is not None and new_last is not None and new_last <= existing_last:
        return {"success": True, "updated": False, "reason": "NOT_NEWER", "last_date": existing_last.date().isoformat(), "new_last": new_last.date().isoformat(), "read_rows": read_rows, "valid_rows": valid_rows, "dropped_tim_serpo": dropped_tim, "added_rows": 0}

    if existing_last is not None:
        to_add = new_concat[new_concat['Tiket Open'] > existing_last].copy()
    else:
        to_add = new_concat.copy()
    added_rows = int(len(to_add))
    if added_rows == 0:
        return {"success": True, "updated": False, "reason": "NO_NEW_ROWS_AFTER_FILTER", "last_date": existing_last.date().isoformat() if existing_last is not None else None, "new_last": new_last.date().isoformat() if new_last is not None else None, "read_rows": read_rows, "valid_rows": valid_rows, "dropped_tim_serpo": dropped_tim, "added_rows": 0}

    df = pd.concat([df, to_add], ignore_index=True)
    col_order = ['Tiket Open','Durasi (Menit)','Nama Service','SID'] + (["TIM SERPO"] if 'TIM SERPO' in df.columns else [])
    col_order = [c for c in col_order if c in df.columns] + [c for c in df.columns if c not in col_order]
    df = df[col_order]
    df.to_excel(DATA_PATH, index=False)

    meta = _load_metadata()
    last_data_date = pd.to_datetime(df['Tiket Open'], errors='coerce').max()
    last_iso = last_data_date.date().isoformat() if last_data_date is not None else None
    
    # Latih ulang model untuk service yang memiliki data baru
    print("\nMelatih ulang model untuk service yang memiliki data baru...")
    updated_services = []
    for service in df['Nama Service'].dropna().unique():
        if service not in meta:
            meta[service] = {"service": service}
        meta[service]['last_data_date'] = last_iso
        
        # Check if service has enough data and no null values in required columns
        df_service = df[df['Nama Service'] == service].copy()
        if df_service.empty or df_service['TIM SERPO'].isna().any():
            print(f"Skipping {service}: Missing TIM SERPO values")
            continue
            
        try:
            print(f"\nMelatih model untuk service: {service}")
            result = train_service(service)
            if result['success']:
                updated_services.append(service)
                print(f"Berhasil melatih ulang model {service}")
        except Exception as e:
            print(f"Gagal melatih model {service}: {str(e)}")
    
    _save_metadata(meta)

    return {
        "success": True, 
        "updated": True, 
        "last_date": last_iso, 
        "read_rows": read_rows, 
        "valid_rows": valid_rows, 
        "dropped_tim_serpo": dropped_tim, 
        "added_rows": added_rows,
        "retrained_services": updated_services
    }

# ===============================================
# --- Fungsi Forecast 4 Minggu dari Tanggal Sekarang ---
# ===============================================
def forecast_4_weeks_from_now(weekly_dict, model_dict, lag_weeks=3, future_weeks=4):
    all_future_preds = {}
    current_date = pd.Timestamp.now()
    
    for service, weekly in weekly_dict.items():
        model = model_dict[service]
        if len(weekly) < lag_weeks:
            # Skip service dengan data terlalu sedikit
            continue

        # Ambil data terakhir untuk lag features
        current_lags = weekly['y'].values[-lag_weeks:].tolist()
        future_dates = []
        future_preds = []
        future_weeks_range = []

        # Mulai prediksi dari minggu ini (atau minggu depan jika sudah pertengahan minggu)
        start_date = current_date.to_period('W').start_time
        
        for i in range(future_weeks):
            # Hitung tanggal untuk minggu ke-i dari sekarang
            if i == 0:
                # Minggu ini
                next_date = start_date
            else:
                # Minggu berikutnya
                next_date = start_date + pd.Timedelta(weeks=i)
            
            weekofyear = next_date.isocalendar()[1]
            month = next_date.month
            year = next_date.year
            dayofweek = next_date.dayofweek

            # Gunakan tepat lag_weeks fitur lag agar sesuai dengan skema pelatihan
            lag_features = {f'lag_{j}': current_lags[-j] for j in range(1, lag_weeks+1)}
            X_next = pd.DataFrame([{
                'weekofyear': weekofyear,
                'month': month,
                'year': year,
                'dayofweek': dayofweek,
                **lag_features
            }])
            y_next = model.predict(X_next)[0]

            future_dates.append(next_date)
            future_preds.append(float(y_next))
            future_weeks_range.append(f"{next_date.date()} - {(next_date + pd.Timedelta(days=6)).date()}")

            # Update window lag: tambahkan prediksi terbaru dan jaga panjang window tetap lag_weeks
            current_lags.append(y_next)
            if len(current_lags) > lag_weeks:
                current_lags = current_lags[-lag_weeks:]

        all_future_preds[service] = {
            'Minggu': future_weeks_range,
            'ds': [d.strftime('%Y-%m-%d') for d in future_dates],
            'yhat': future_preds,
            'Prediksi (Menit)': future_preds
        }

    return all_future_preds

# Fungsi lama untuk backward compatibility
def forecast_4_weeks(weekly_dict, model_dict, lag_weeks=3, future_weeks=4):
    all_future_preds = {}
    for service, weekly in weekly_dict.items():
        model = model_dict[service]
        if len(weekly) < lag_weeks:
            # Skip service dengan data terlalu sedikit
            continue

        last_date = weekly['ds'].max()
        current_lags = weekly['y'].values[-lag_weeks:].tolist()
        future_dates = []
        future_preds = []
        future_weeks_range = []

        for i in range(future_weeks):
            next_date = last_date + pd.Timedelta(weeks=1)
            weekofyear = next_date.isocalendar()[1]
            month = next_date.month
            year = next_date.year
            dayofweek = next_date.dayofweek

            # Gunakan tepat lag_weeks fitur lag agar sesuai dengan skema pelatihan
            lag_features = {f'lag_{j}': current_lags[-j] for j in range(1, lag_weeks+1)}
            X_next = pd.DataFrame([{
                'weekofyear': weekofyear,
                'month': month,
                'year': year,
                'dayofweek': dayofweek,
                **lag_features
            }])
            y_next = model.predict(X_next)[0]

            future_dates.append(next_date)
            future_preds.append(float(y_next))
            future_weeks_range.append(f"{next_date.date()} - {(next_date + pd.Timedelta(days=6)).date()}")

            # Update window lag: tambahkan prediksi terbaru dan jaga panjang window tetap lag_weeks
            current_lags.append(y_next)
            if len(current_lags) > lag_weeks:
                current_lags = current_lags[-lag_weeks:]
            last_date = next_date

        all_future_preds[service] = {
            'Minggu': future_weeks_range,
            'ds': [d.strftime('%Y-%m-%d') for d in future_dates],
            'yhat': future_preds,
            'Prediksi (Menit)': future_preds
        }

    return all_future_preds

# ===============================================
# --- Endpoint FastAPI: train & forecast ---
# ===============================================
@app.get("/train_and_forecast")
def train_and_forecast_endpoint():
    results = []
    eval_detail = {}
    weekly_dict = {}
    model_dict = {}

    meta = _load_metadata()

    for service in df['Nama Service'].unique():
        df_service = df[df['Nama Service'] == service].copy()
        df_service.set_index('Tiket Open', inplace=True)
        weekly = df_service['Durasi (Menit)'].resample('W').mean().ffill().reset_index()
        weekly.columns = ['ds','y']
        weekly = weekly.sort_values('ds').reset_index(drop=True)

        # Feature engineering
        weekly['weekofyear'] = weekly['ds'].dt.isocalendar().week
        weekly['month'] = weekly['ds'].dt.month
        weekly['year'] = weekly['ds'].dt.year
        weekly['dayofweek'] = weekly['ds'].dt.dayofweek

        # Lag features
        if len(weekly) < lag_weeks + 2:  # pastikan cukup data
            continue
        for i in range(1, lag_weeks+1):
            weekly[f'lag_{i}'] = weekly['y'].shift(i)
        weekly = weekly.dropna().reset_index(drop=True)

        if len(weekly) < 5:
            continue

        # Split train-test
        train_size = int(len(weekly)*0.8)
        train = weekly.iloc[:train_size]
        test = weekly.iloc[train_size:]

        feature_cols = ['weekofyear','month','year','dayofweek'] + [f'lag_{i}' for i in range(1, lag_weeks+1)]
        X_train, y_train = train[feature_cols], train['y']
        X_test, y_test = test[feature_cols], test['y']

        # Train model
        model = XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=3, random_state=42)
        model.fit(X_train, y_train)

        # Evaluasi
        y_pred = model.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        # Hindari pembagian 0 pada MAPE
        y_test_safe = y_test.replace(0, np.nan)
        mape = float(np.nanmean(np.abs((y_test_safe - y_pred) / y_test_safe)) * 100)
        results.append({"Nama Service": service, "MAE": float(mae), "MAPE": mape})

        # Simpan detail evaluasi untuk visualisasi/inspeksi
        test_with_pred = test.copy()
        test_with_pred['Prediksi'] = y_pred
        # label minggu sesuai notebook (start - end)
        test_with_pred['Minggu'] = test_with_pred['ds'].dt.to_period('W').apply(lambda r: f"{r.start_time.date()} - {r.end_time.date()}")
        eval_detail[service] = test_with_pred[['Minggu', 'y', 'Prediksi']].rename(columns={'y': 'Aktual'})

        # Simpan
        weekly_dict[service] = weekly
        model_dict[service] = model
        joblib.dump(model, _service_to_model_path(service))
        # Update metadata
        last_data_date = None
        try:
            last_data_date = weekly['ds'].max().date().isoformat()
        except Exception:
            pass
        meta[service] = {
            "service": service,
            "mae": float(mae),
            "mape": float(mape) if not np.isnan(mape) else None,
            "last_trained_at": datetime.utcnow().isoformat() + "Z",
            "last_data_date": last_data_date
        }

    # Cache trained artifacts for plotting endpoint
    global trained_weekly_dict, trained_model_dict
    trained_weekly_dict = weekly_dict
    trained_model_dict = model_dict

    # Persist metadata
    _save_metadata(meta)

    # Forecast 4 minggu dari tanggal sekarang
    future_preds = forecast_4_weeks_from_now(weekly_dict, model_dict, lag_weeks=lag_weeks)

    # Urutkan evaluasi seperti notebook (berdasarkan MAPE naik)
    results_sorted = sorted(results, key=lambda r: (np.inf if np.isnan(r["MAPE"]) else r["MAPE"]))

    return JSONResponse(content={
        "evaluasi": results_sorted,
        "evaluasi_detail": {k: v.to_dict(orient='records') for k, v in eval_detail.items()},
        "forecast_4_minggu": future_preds
    })

# New: Forecast 4 weeks only, lazy-load model from folder
@app.get("/forecast/{service_name}")
def forecast_service(service_name: str):
    # Always predict exactly 4 weeks ahead per requirement
    future_weeks = 4

    # Load model from disk if not in memory
    model = trained_model_dict.get(service_name)
    if model is None:
        model = _load_model_for_service(service_name)
        trained_model_dict[service_name] = model

    # Build weekly history to seed lags
    df_service = df[df['Nama Service'] == service_name].copy()
    if df_service.empty:
        raise HTTPException(status_code=404, detail={
            "code": "DATA_NOT_FOUND",
            "message": "Data service tidak ditemukan dalam dataset",
            "service": service_name
        })
    df_service.set_index('Tiket Open', inplace=True)
    weekly = df_service['Durasi (Menit)'].resample('W').mean().ffill().reset_index()
    weekly.columns = ['ds','y']
    weekly = weekly.sort_values('ds').reset_index(drop=True)

    if len(weekly) < lag_weeks:
        raise HTTPException(status_code=400, detail={
            "code": "INSUFFICIENT_HISTORY",
            "message": f"Data mingguan kurang dari {lag_weeks} untuk melakukan forecast",
            "service": service_name,
            "required_weeks": lag_weeks,
            "available_weeks": int(len(weekly))
        })

    preds = forecast_4_weeks_from_now({service_name: weekly}, {service_name: model}, lag_weeks=lag_weeks, future_weeks=future_weeks)
    fp = preds.get(service_name, {"Minggu": [], "ds": [], "yhat": [], "Prediksi (Menit)": []})

    # Kembalikan data numerik untuk dipakai chart di Next.js
    history = [{"ds": d.strftime('%Y-%m-%d'), "y": float(v)} for d, v in zip(weekly['ds'], weekly['y'])]
    forecast = [{"ds": d, "yhat": y, "week_label": lbl} for d, y, lbl in zip(fp.get('ds', []), fp.get('yhat', []), fp.get('Minggu', []))]

    meta = _load_metadata()
    svc_meta = meta.get(service_name, {}) if isinstance(meta, dict) else {}

    return {
        "service": service_name,
        "tim_serpo": _get_tim_serpo_for_service(service_name),
        "history": history,
        "forecast": forecast,
        "mae": svc_meta.get("mae"),
        "last_trained_at": svc_meta.get("last_trained_at"),
        "last_data_date": svc_meta.get("last_data_date")
    }

# Train single service
@app.post("/train/{service_name}")
def train_service(service_name: str):
    # Filter data untuk service dan pastikan tidak ada null values
    df_service = df[df['Nama Service'] == service_name].copy()
    if df_service.empty:
        raise HTTPException(status_code=404, detail={
            "code": "DATA_NOT_FOUND",
            "message": "Data service tidak ditemukan dalam dataset",
            "service": service_name
        })
    
    # Check for null values in required columns
    if df_service['TIM SERPO'].isna().any():
        raise HTTPException(status_code=400, detail={
            "code": "MISSING_TIM_SERPO",
            "message": "Ada data TIM SERPO yang kosong. Mohon lengkapi data terlebih dahulu",
            "service": service_name
        })

    df_service.set_index('Tiket Open', inplace=True)
    weekly = df_service['Durasi (Menit)'].resample('W').mean().ffill().reset_index()
    weekly.columns = ['ds','y']
    weekly = weekly.sort_values('ds').reset_index(drop=True)

    # Features
    weekly['weekofyear'] = weekly['ds'].dt.isocalendar().week
    weekly['month'] = weekly['ds'].dt.month
    weekly['year'] = weekly['ds'].dt.year
    weekly['dayofweek'] = weekly['ds'].dt.dayofweek

    if len(weekly) < lag_weeks + 2:
        raise HTTPException(status_code=400, detail={
            "code": "INSUFFICIENT_HISTORY",
            "message": f"Data mingguan kurang untuk melatih model (butuh setidaknya {lag_weeks + 2})",
            "service": service_name
        })

    for i in range(1, lag_weeks+1):
        weekly[f'lag_{i}'] = weekly['y'].shift(i)
    weekly = weekly.dropna().reset_index(drop=True)
    if len(weekly) < 5:
        raise HTTPException(status_code=400, detail={
            "code": "INSUFFICIENT_HISTORY",
            "message": "Data setelah pembuatan fitur terlalu sedikit untuk melatih",
            "service": service_name
        })

    # Split
    train_size = int(len(weekly)*0.8)
    train = weekly.iloc[:train_size]
    test = weekly.iloc[train_size:]
    feature_cols = ['weekofyear','month','year','dayofweek'] + [f'lag_{i}' for i in range(1, lag_weeks+1)]
    X_train, y_train = train[feature_cols], train['y']
    X_test, y_test = test[feature_cols], test['y']

    # Train
    print(f"\nTraining model for service: {service_name}")
    print(f"Training data size: {len(X_train)} rows")
    print(f"Test data size: {len(X_test)} rows")
    
    model = XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=3, random_state=42)
    model.fit(X_train, y_train)
    
    # Eval
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    y_test_safe = y_test.replace(0, np.nan)
    mape = float(np.nanmean(np.abs((y_test_safe - y_pred) / y_test_safe)) * 100)
    
    print(f"Training completed:")
    print(f"MAE: {mae:.2f}")
    print(f"MAPE: {mape:.2f}%")

    # Save
    joblib.dump(model, _service_to_model_path(service_name))
    trained_model_dict[service_name] = model
    trained_weekly_dict[service_name] = weekly

    meta = _load_metadata()
    last_data_date = None
    try:
        last_data_date = weekly['ds'].max().date().isoformat()
    except Exception:
        pass
    meta[service_name] = {
        "service": service_name,
        "mae": float(mae),
        "mape": float(mape) if not np.isnan(mape) else None,
        "last_trained_at": datetime.utcnow().isoformat() + "Z",
        "last_data_date": last_data_date
    }
    _save_metadata(meta)

    return {
        "success": True,
        "service": service_name,
        "mae": float(mae),
        "mape": float(mape) if not np.isnan(mape) else None,
        "last_trained_at": meta[service_name]["last_trained_at"],
        "last_data_date": meta[service_name].get("last_data_date")
    }

# List models with metadata
@app.get("/models")
def list_models():
    meta = _load_metadata()
    models = []
    try:
        for fname in os.listdir(MODELS_DIR):
            if not fname.lower().endswith('.joblib'):
                continue
            base = fname[len('model_'):-len('.joblib')]
            service = base.replace('_', ' ')
            item = {"filename": fname, "service": service}
            if isinstance(meta, dict) and service in meta:
                item.update({
                    "mae": meta[service].get("mae"),
                    "mape": meta[service].get("mape"),
                    "last_trained_at": meta[service].get("last_trained_at"),
                    "last_data_date": meta[service].get("last_data_date")
                })
            models.append(item)
        models.sort(key=lambda m: m.get("service", ""))
    except FileNotFoundError:
        pass
    return {"success": True, "models": models}

