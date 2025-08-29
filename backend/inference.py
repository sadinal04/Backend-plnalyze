import pandas as pd
import joblib

def classify_penyebab(text):
    text = str(text).upper()
    if any(kw in text for kw in ["FO", "PATCH CORD", "FIBER", "KABEL FO", "PUTUS FO", "CORE", "PATCHCORD", "SFP", "KABEL"]):
        return "FOC"
    elif any(kw in text for kw in ["UTP", "SWITCH", "CONVERTER", "JALUR", "WIRING", "TERMINAL", "PORT", "MODEM", "ROUTER"]):
        return "FOT"
    elif any(kw in text for kw in ["POWER", "LOSS POWER", "SUPPLY", "LISTRIK"]):
        return "PowerSupply"
    else:
        return "Lainnya"

def run_inference(
    file_gangguan,
    file_serpo=None,
    model_path=None,
    encoder_path=None
):
    # 1. Load data gangguan - ambil sheets di urutan ganjil (index 0, 2, 4, dst)
    xls = pd.ExcelFile(file_gangguan)
    all_sheets = xls.sheet_names
    # Pilih sheets dengan index ganjil (0, 2, 4, 6, ...)
    sheets = [all_sheets[i] for i in range(len(all_sheets)) if i % 2 == 0]
    
    print(f"📋 Total sheets tersedia: {len(all_sheets)}")
    print(f"📋 Sheets yang dipilih (urutan ganjil): {sheets}")
    
    df_list = []
    for sheet in sheets:
        try:
            df_tmp = pd.read_excel(file_gangguan, sheet_name=sheet, header=2)
            df_list.append(df_tmp)
            print(f"✅ Sheet '{sheet}' berhasil dibaca")
        except Exception as e:
            print(f"⚠️ Sheet '{sheet}' dilewati, error: {e}")
    
    if not df_list:
        raise ValueError(f"Tidak ada sheet yang berhasil dibaca dari sheets: {sheets}")
    
    # Filter df_list agar hanya berisi DataFrame yang tidak kosong dan punya kolom valid
    df_list = [df for df in df_list if not df.empty and df.dropna(axis=1, how='all').shape[1] > 0]
    if not df_list:
        raise ValueError("Tidak ada data valid untuk digabungkan.")
    df_test = pd.concat(df_list, ignore_index=True)

    # 2. Pilih kolom penting
    cols_needed = ['No Tiket', 'Nama Service', 'SID', 'Durasi Total', 'Penyebab', 'Keterangan.1']
    df_test = df_test[cols_needed].copy()
    df_test = df_test.dropna(subset=['SID', 'Durasi Total'])

    # 3. Merge dengan data Serpo
    import os
    BASE_DIR = os.path.dirname(__file__)
    default_serpo_path = os.path.abspath(os.path.join(BASE_DIR, 'Datasets', 'DATA MARKING SERPO LAYANAN IPVPN.xlsx'))
    serpo_path = file_serpo or default_serpo_path
    df_serpo = pd.read_excel(serpo_path, skiprows=1)
    df_serpo.columns = [c.strip().replace(" ", "_").replace(".", "").lower() for c in df_serpo.columns]
    df_serpo_needed = df_serpo[['service_id', 'tim_serpo']]
    df_test = df_test.merge(
        df_serpo_needed,
        left_on="SID",
        right_on="service_id",
        how="left"
    ).drop(columns=["service_id"])

    # 4. Klasifikasi penyebab
    df_test["Kategori"] = df_test["Penyebab"].apply(classify_penyebab)

    # 5. Feature engineering
    df_test['ada_kendala'] = df_test['Keterangan.1'].notna().astype(int)
    df_test['durasi_jam'] = df_test['Durasi Total'] / 60
    df_test = pd.get_dummies(df_test, columns=['Kategori'], prefix='Kat')

    # 6. Pastikan fitur sesuai model
    feature_cols = ['durasi_jam', 'ada_kendala', 'Kat_FOC', 'Kat_FOT', 'Kat_PowerSupply']
    for col in feature_cols:
        if col not in df_test.columns:
            df_test[col] = 0
    X_test = df_test[feature_cols]

    # 7. Load model dan encoder
    model_path = model_path or "model_GradientBoosting.pkl"
    encoder_path = encoder_path or "label_encoder.pkl"
    model = joblib.load(model_path)
    le = joblib.load(encoder_path)

    # 8. Prediksi
    y_pred = model.predict(X_test)
    y_pred_labels = le.inverse_transform(y_pred)
    df_test["Prediksi_Kinerja"] = y_pred_labels

    # 9. Overview keseluruhan
    overview = {
        "total_kasus": int(len(df_test)),
        "durasi_rata2_all": float(df_test['durasi_jam'].mean()),
        "distribusi_kinerja": df_test['Prediksi_Kinerja'].value_counts(normalize=True).to_dict()
    }

    # 10. Daftar tim
    ringkasan_tim = []
    for tim in df_test['tim_serpo'].dropna().unique():
        df_tim = df_test[df_test['tim_serpo'] == tim]
        durasi_rata2 = df_tim['durasi_jam'].mean()
        kinerja_mayor = df_tim['Prediksi_Kinerja'].value_counts().idxmax()
        penyebab_mayor = df_tim['Penyebab'].value_counts().idxmax()
        penyebab_counts = df_tim['Penyebab'].value_counts().to_dict()
        ringkasan_tim.append({
            "nama_tim": tim,
            "jumlah_kasus": int(len(df_tim)),
            "durasi_rata2": round(durasi_rata2, 2),
            "kinerja_mayoritas": kinerja_mayor,
            "penyebab_mayoritas": penyebab_mayor,
            "frekuensi_penyebab": penyebab_counts
        })

    # 11. Fungsi detail tim
    def get_detail_tim(tim_pilih):
        df_tim = df_test[df_test['tim_serpo'] == tim_pilih]
        penyebab_counts = df_tim['Penyebab'].value_counts().to_dict()
        return {
            "nama_tim": tim_pilih,
            "jumlah_kasus": int(len(df_tim)),
            "durasi_rata2": float(df_tim['durasi_jam'].mean()),
            "distribusi_kinerja": df_tim['Prediksi_Kinerja'].value_counts(normalize=True).to_dict(),
            "penyebab_terbanyak": df_tim['Penyebab'].value_counts().idxmax(),
            "frekuensi_penyebab": penyebab_counts
        }

    return {
        "overview": overview,
        "daftar_tim": ringkasan_tim,
        "get_detail_tim": get_detail_tim,
        "raw": df_test  # opsional
    }


if __name__ == "__main__":
    result = run_inference(
        file_gangguan="Datasets/SLA GANGGUAN STI ACEH 2023/Log Gangguan dan Log Keluhan STI ACEH SEPTEMBER Tahun 2023.xlsx",
        file_serpo="Datasets/DATA MARKING SERPO LAYANAN IPVPN.xlsx",
        model_path="model_GradientBoosting.pkl",
        encoder_path="label_encoder.pkl"
    )
    print("Overview:", result["overview"])
    print("Daftar Tim:", result["daftar_tim"])
    # Contoh detail tim
    if result["daftar_tim"]:
        tim = result["daftar_tim"][0]["nama_tim"]
        print("Detail Tim:", result["get_detail_tim"](tim))