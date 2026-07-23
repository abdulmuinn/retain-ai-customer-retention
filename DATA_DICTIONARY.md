# RetainAI Data Dictionary

## Dataset Context

Dataset berisi satu snapshot informasi pelanggan perusahaan
telekomunikasi dan status apakah pelanggan berhenti menggunakan
layanan atau tidak.

Satu baris mewakili satu pelanggan.

## Prediction Assumption

Model diasumsikan membuat prediksi menggunakan informasi pelanggan

yang tersedia sebelum keputusan churn diketahui.

| Column | Business Meaning | Raw Type | ML Role | Initial Decision |
|---|---|---|---|---|
| `customerID` | Identitas unik pelanggan | Object | Identifier | Tidak digunakan sebagai fitur model |
| `gender` | Jenis kelamin pelanggan | Object | Categorical | Dipertahankan untuk eksperimen dan evaluasi fairness |
| `SeniorCitizen` | Apakah pelanggan termasuk lansia | Integer | Binary categorical | Diperlakukan sebagai kategori, bukan angka kontinu |
| `Partner` | Apakah pelanggan memiliki pasangan | Object | Binary categorical | Digunakan sebagai fitur |
| `Dependents` | Apakah pelanggan memiliki tanggungan | Object | Binary categorical | Digunakan sebagai fitur |
| `tenure` | Lama pelanggan berlangganan dalam bulan | Integer | Numerical | Digunakan jika tersedia sebelum prediksi |
| `PhoneService` | Apakah pelanggan memiliki layanan telepon | Object | Binary categorical | Digunakan sebagai fitur |
| `MultipleLines` | Status penggunaan lebih dari satu saluran telepon | Object | Categorical | Pertahankan kategori `No phone service` |
| `InternetService` | Jenis layanan internet | Object | Categorical | Digunakan sebagai fitur |
| `OnlineSecurity` | Status layanan keamanan online | Object | Categorical | Pertahankan kategori `No internet service` |
| `OnlineBackup` | Status layanan pencadangan online | Object | Categorical | Pertahankan kategori `No internet service` |
| `DeviceProtection` | Status perlindungan perangkat | Object | Categorical | Pertahankan kategori `No internet service` |
| `TechSupport` | Status layanan dukungan teknis | Object | Categorical | Pertahankan kategori `No internet service` |
| `StreamingTV` | Status layanan streaming televisi | Object | Categorical | Pertahankan kategori `No internet service` |
| `StreamingMovies` | Status layanan streaming film | Object | Categorical | Pertahankan kategori `No internet service` |
| `Contract` | Jenis kontrak pelanggan | Object | Categorical | Digunakan sebagai fitur |
| `PaperlessBilling` | Apakah pelanggan menggunakan tagihan digital | Object | Binary categorical | Digunakan sebagai fitur |
| `PaymentMethod` | Metode pembayaran pelanggan | Object | Categorical | Digunakan sebagai fitur |
| `MonthlyCharges` | Biaya layanan pelanggan per bulan | Float | Numerical | Digunakan sebagai fitur |
| `TotalCharges` | Total biaya selama menjadi pelanggan | Object | Numerical after cleaning | Konversi menjadi numerik saat preprocessing |
| `Churn` | Apakah pelanggan berhenti menggunakan layanan | Object | Target | Tidak boleh digunakan sebagai input model |

## Known Data Quality Issues

### TotalCharges

Kolom `TotalCharges` tersimpan sebagai tipe `object`, walaupun
secara bisnis merupakan fitur numerik.

Terdapat 11 nilai whitespace. Seluruh baris tersebut memiliki
`tenure = 0`, sehingga kemungkinan merupakan pelanggan baru.

Penanganan final akan dilakukan di dalam preprocessing pipeline.

### Duplicate Data

- Duplicate rows: 0
- Duplicate customer IDs: 0
- Unique customer IDs: 7,043

### Target Distribution

- No churn: 5,174 pelanggan atau 73.46%
- Churn: 1,869 pelanggan atau 26.54%

Target memiliki ketidakseimbangan kelas moderat.
Accuracy tidak akan digunakan sebagai satu-satunya metrik.