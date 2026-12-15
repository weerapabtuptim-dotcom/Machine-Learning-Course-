# ML-02-Clustering: การจัดกลุ่มสัญญาณไฟฟ้าสมองเพื่อวิเคราะห์ระดับความเครียด (EEG Stress Level Clustering)

โปรเจกต์รายวิชา **04-624-201 Machine Learning** ภาควิชาวิศวกรรมคอมพิวเตอร์ คณะวิศวกรรมศาสตร์ มหาวิทยาลัยเทคโนโลยีราชมงคลธัญบุรี

โปรเจกต์นี้ประยุกต์ใช้อัลกอริทึม **K-Means Clustering** เพื่อจัดกลุ่มคุณลักษณะของสัญญาณไฟฟ้าสมอง (Electroencephalography: EEG) และวิเคราะห์ความสัมพันธ์กับระดับความเครียด ครอบคลุมกระบวนการตั้งแต่การโหลดข้อมูล (Data Loading), การเตรียมข้อมูล (Preprocessing), การจัดกลุ่มแบบไม่มีผู้สอน (Unsupervised Clustering), การประเมินผล (Evaluation), การปรับจูนพารามิเตอร์ (Parameter Tuning) และการแสดงผลด้วยแผนภาพ (Visualization) โดยบันทึกผลลัพธ์เชิงตัวเลขเป็นไฟล์ `.csv` ในโฟลเดอร์ `results/` และรูปกราฟ `.png` ในโฟลเดอร์ `figures/`

---

## 1. ข้อมูลนำเข้าและการตั้งค่าการทดลอง (Dataset and Experiment Setup)

| รายการ (Setting) | รายละเอียด (Value) |
| :--- | :--- |
| **ชุดข้อมูล (Dataset)** | [EEG Dataset (Kaggle)](https://www.kaggle.com/datasets/freshersstaff/eeg-emotion-and-stress-recognition-dataset) (`data_set/eeg_dataset.csv`) |
| **จำนวนตัวอย่าง (Samples)** | `2,000` แถว (Instances) และไม่พบข้อมูลสูญหาย (`Missing Values = 0`) |
| **คุณลักษณะ (Features)** | ฟีเจอร์เชิงสถิติในโดเมนเวลา (Time-Domain) 4 ตัว: `eeg_mean`, `eeg_std`, `eeg_max`, `eeg_min` |
| **ป้ายกำกับอ้างอิง (Reference Label)** | `stress` แบ่งเป็น 3 ระดับ: `0` (เครียดต่ำ), `1` (เครียดปานกลาง), `2` (เครียดสูง) *(ใช้เฉพาะขั้นตอนการประเมินผลภายนอกเท่านั้น)* |
| **การเตรียมข้อมูล (Preprocessing)** | ตรวจสอบค่าว่างและปรับมาตราส่วนด้วย `StandardScaler` ($\mu = 0, \sigma = 1$) |
| **อัลกอริทึม (Algorithm)** | K-Means (`n_init=10`, `random_state=42`) |
| **โมเดลที่ทดสอบ (Models)** | `k = 3` (ข้อสมมติหลักตามจำนวนระดับความเครียด 3 ระดับ) และ `k = 5` (ค่าที่ให้คะแนน Silhouette สูงสุด) |
| **การเลือกจำนวนกลุ่ม (Choosing k)** | วิธี Elbow Method (ดูค่า Inertia / WCSS) ร่วมกับ Silhouette Score ในช่วง `k = 2–10` |
| **การลดมิติเพื่อแสดงผล (Visualization)** | ลดมิติจาก 4 มิติเหลือ 2 มิติด้วย **PCA** (`PC1` + `PC2` อธิบายความแปรปรวนรวมได้ **57.6%**: `30.4%` + `27.2%`) |

---

## 2. ผังงานการทำงาน (Workflow Flowchart)

```mermaid
flowchart TD
    A[เริ่มต้น: load_data.py] --> B[โหลดข้อมูล eeg_dataset.csv ขนาด 2,000 x 4]
    B --> C[preprocess.py: ตรวจค่าว่าง Missing Values & ปรับสเกลด้วย StandardScaler]
    C --> D[k_mean.py: ทดสอบ Elbow/Silhouette k=2..10 & เทรน K-Means k=3, k=5]
    D --> E[ลดมิติข้อมูลด้วย PCA 2D เพื่อเตรียมพล็อตกราฟ]
    E --> F[evaluation.py: คำนวณ Silhouette, DBI, CH, ARI, NMI, Purity & ตารางไขว้ Crosstab]
    F --> G[tune_kmean.py: ทดลอง Grid Search 540 รูปแบบ & ทดสอบความเสถียร 10 Seeds]
    G --> H[plot_result.py: สร้างแผนภาพวิเคราะห์ผล 9 รูปลงโฟลเดอร์ figures/]
    H --> I[สิ้นสุดการทำงาน]
```

---

## 3. โครงสร้างไฟล์ในโปรเจกต์ (Project Structure)

```text
ML_02/
├── k_cluster_run.py      # สคริปต์หลักสำหรับสั่งรันทุกขั้นตอนต่อเนื่องอัตโนมัติ
├── load_data.py          # ขั้นตอนที่ 1: โหลดข้อมูลดิบจาก data_set/eeg_dataset.csv
├── preprocess.py         # ขั้นตอนที่ 2: คัดเลือก 4 ฟีเจอร์และปรับสเกลด้วย StandardScaler
├── k_mean.py             # ขั้นตอนที่ 3: วิเคราะห์ Elbow/Silhouette, เทรน K-Means (k=3, 5) และทำ PCA
├── evaluation.py         # ขั้นตอนที่ 4: ประเมินผลด้วยตัวชี้วัดภายใน/ภายนอก และสร้างตารางไขว้
├── tune_kmean.py         # ขั้นตอนที่ 5: ปรับจูนพารามิเตอร์ (Grid Search) และทดสอบความเสถียร
├── plot_result.py        # ขั้นตอนที่ 6: อ่านผลลัพธ์ .csv และวาดกราฟ 9 รูปลง figures/
├── requirements.txt      # รายชื่อไลบรารี Python ที่ต้องติดตั้ง
├── data_set/             # โฟลเดอร์เก็บชุดข้อมูลดิบ (eeg_dataset.csv)
├── results/              # โฟลเดอร์เก็บไฟล์ตารางผลลัพธ์ .csv ทั้งหมด
└── figures/              # โฟลเดอร์เก็บไฟล์รูปภาพกราฟ .png ทั้งหมด
```

---

## 4. ผลการประเมินประสิทธิภาพการจัดกลุ่ม (Clustering Performance)

| โมเดล (Model) | เทียบกับป้ายกำกับ | Silhouette | Davies-Bouldin | Calinski-Harabasz | ARI | NMI | Purity |
| :--- | :--- |---:|---:|---:|---:|---:|---:|
| **K-Means, k = 3** | Stress (`0, 1, 2`) | 0.1849 | 1.6123 | 455.3283 | -0.0000 | 0.0010 | **0.3585** |
| **K-Means, k = 5** | Stress (`0, 1, 2`) | **0.1930** | **1.3534** | 455.1091 | -0.0002 | **0.0017** | 0.3580 |

**สรุปผลการทดลอง (Summary):** โมเดล K-Means (`k = 3`) แบ่งข้อมูลทั้ง 2,000 ตัวอย่างออกเป็น 3 กลุ่มที่มีขนาดใกล้เคียงกัน (`499`, `661` และ `840` ตัวอย่าง) อย่างไรก็ตาม ค่าคะแนนภายในอย่าง **Silhouette Score (`0.1849`)** ค่อนข้างต่ำ และค่าความสอดคล้องกับป้ายเฉลยอย่าง **ARI (`-0.0000`)**, **NMI (`0.0010`)** และ **Purity (`0.3585`)** มีค่าใกล้เคียงกับการสุ่มแบ่ง 3 กลุ่ม (`0.333`) แสดงให้เห็นว่าคุณลักษณะเชิงสถิติในโดเมนเวลาเพียง 4 ตัวมีลักษณะการกระจายตัวต่อเนื่องเป็นกลุ่มก้อนเดียวกัน ยังไม่สามารถแยกขอบเขตของระดับความเครียดทั้ง 3 ระดับออกจากกันได้อย่างชัดเจน

<table>
  <tr>
    <td align="center" width="50%"><img src="figures/3_cluster_pca_k3.png" alt="แผนภาพ PCA เทียบป้าย stress จริงกับกลุ่ม K-Means"></td>
    <td align="center" width="50%"><img src="figures/4_crosstab_k3.png" alt="ตารางไขว้ Crosstab k=3"></td>
  </tr>
  <tr>
    <td align="center"><b>แผนภาพ PCA: ป้าย Stress จริง เทียบกับ K-Means (k = 3)</b><br/>ข้อมูลกระจายตัวต่อเนื่องเป็นกลุ่มเดียว ไม่มีช่องว่างแยกกลุ่มชัดเจน</td>
    <td align="center"><b>ตารางไขว้ (Crosstab): ป้าย Stress จริง เทียบกับ Cluster (k = 3)</b><br/>ระดับความเครียดทั้ง 3 ระดับกระจายตัวปนอยู่ในทุกกลุ่มในสัดส่วนใกล้เคียงกัน</td>
  </tr>
</table>

---

## 5. ผลการปรับจูนพารามิเตอร์ (Fine-Tuning K-Means Parameters)

| พารามิเตอร์ (Parameter) | ค่าที่ทดสอบ (Values Tested) | ผลกระทบต่อผลลัพธ์ (Effect on Result) |
| :--- | :--- | :--- |
| `scaler` | `standard`, `minmax`, `robust` | `minmax` (`0.2009`) และ `robust` (`0.2006`) ให้ค่า Silhouette สูงกว่า `standard` (`0.1941`) เล็กน้อย แต่ค่า `ARI` ยังคงใกล้ `0.000` ในทุกตัวปรับสเกล |
| `n_clusters` | `2, 3, 4, 5, 6` | `k = 3` สอดคล้องกับจำนวนระดับความเครียดจริง ส่วน `k = 2` และ `k = 5` ให้คะแนน Silhouette ภายในสูงกว่าเล็กน้อย |
| `n_init` | `1, 10, 20` | การเพิ่ม `n_init` จาก `1` เป็น `20` ช่วยลดค่าเบี่ยงเบนมาตรฐานของ Inertia (`inertia_std`) จาก `13.2766` เหลือเพียง `1.0104` ทำให้โมเดลเสถียรขึ้นมาก |
| `init` | `k-means++`, `random` | `k-means++` ร่วมกับ `n_init=20` ให้ค่า Inertia ต่ำและนิ่งที่สุด (`5493.3488 ± 1.0104`) |
| `max_iter` | `10, 100, 300` | การวนรอบ `100` รอบเพียงพอต่อการลู่เข้า (Convergence) ของจุดศูนย์กลางกลุ่ม |
| `algorithm` | `lloyd`, `elkan` | ทั้งสองอัลกอริทึมให้ผลลัพธ์การจัดกลุ่มที่เหมือนกันทุกประการ |

**ข้อสรุปจากการปรับจูน (Conclusion):** การปรับจูนพารามิเตอร์ช่วยเพิ่มความเสถียรของการคำนวณ (ลดความผันผวนของค่า Inertia เมื่อเปลี่ยนค่าสุ่มเริ่มต้น) แต่ไม่ได้ทำให้ความแม่นยำในการแยกแยะระดับความเครียด (`ARI` / `Purity`) สูงขึ้น สะท้อนว่าการปรับปรุงคุณภาพของฟีเจอร์ (Feature Engineering) มีความสำคัญมากกว่าการจูนพารามิเตอร์ของ K-Means

<table>
  <tr>
    <td align="center" width="50%"><img src="figures/7_tuning_scaler_k.png" alt="ผลของ Scaler และค่า k"></td>
    <td align="center" width="50%"><img src="figures/8_tuning_stability.png" alt="การทดสอบความเสถียร 10 Random Seeds"></td>
  </tr>
  <tr>
    <td align="center"><b>เปรียบเทียบ Scaler และจำนวนกลุ่ม k</b><br/>แสดงแนวโน้มค่า Silhouette, ARI และ Purity ของแต่ละ Scaler</td>
    <td align="center"><b>การทดสอบความเสถียร (10 Seeds, k = 3)</b><br/>การเพิ่มค่า <code>n_init</code> ช่วยลดช่วงการแกว่งของค่า Inertia ได้ชัดเจน</td>
  </tr>
</table>

---

## 6. การอภิปรายผล ข้อจำกัด และแนวทางการประยุกต์ใช้งาน (Discussion, Limitations & Applications)

### ประสิทธิภาพและข้อจำกัดของวิธีการ (Performance & Limitations)
1. **ข้อจำกัดของฟีเจอร์เชิงเวลา (Feature Representation Bottleneck):** การใช้ค่าสถิติพื้นฐานในโดเมนเวลาเพียง 4 ตัว (`eeg_mean`, `eeg_std`, `eeg_max`, `eeg_min`) ทำให้สูญเสียข้อมูลเชิงความถี่ (Frequency Domain) ซึ่งเป็นหัวใจสำคัญของการวิเคราะห์คลื่นสมอง โดยทั่วไปสภาวะความเครียดจะสะท้อนผ่านพลังงานของคลื่น **Beta (`13–30 Hz`)** ที่สูงขึ้นและคลื่น **Alpha (`8–13 Hz`)** ที่ลดลง ซึ่งค่าเฉลี่ยหรือค่าสูงสุด-ต่ำสุดไม่สามารถจับพฤติกรรมนี้ได้
2. **สมมติฐานรูปทรงกลุ่มของ K-Means:** K-Means ใช้ระยะทางแบบยุคลิด (Euclidean Distance) และสมมติให้กลุ่มข้อมูลมีลักษณะเป็นทรงกลมขนาดใกล้เคียงกัน แต่สัญญาณสมองมีการเปลี่ยนแปลงอย่างต่อเนื่อง (Continuum) ทำให้เส้นแบ่งกลุ่มตัดผ่านบริเวณที่ข้อมูลซ้อนทับกันหนาแน่น
3. **แนวทางการพัฒนาต่อในอนาคต:** ควรเพิ่มขั้นตอนการสกัดฟีเจอร์ในโดเมนความถี่ เช่น การคำนวณค่าความหนาแน่นสเปกตรัมกำลัง (Power Spectral Density: PSD) ในย่าน Delta, Theta, Alpha, Beta และ Gamma รวมถึงทดลองใช้อัลกอริทึมจัดกลุ่มเชิงความน่าจะเป็น เช่น **Gaussian Mixture Models (GMM)** เพื่อรองรับกลุ่มข้อมูลที่ซ้อนทับกัน

### แนวทางการประยุกต์ใช้งาน (Practical Applications)
- **การคัดกรองสัญญาณรบกวนอัตโนมัติ (Unsupervised Artifact & Anomaly Screening):** แม้ไม่มีป้ายกำกับความเครียด โมเดล K-Means สามารถจัดกลุ่มข้อมูลตามความแรงและความผันผวนของสัญญาณ (`Cluster 0, 1, 2`) ได้ดี จึงนำไปใช้คัดแยกช่วงสัญญาณที่มีสัญญาณรบกวนสูง (Artifacts) หรือขั้วไฟฟ้าหลุดออกจากชุดข้อมูลก่อนนำไปเทรนโมเดลขั้นสูงต่อไป
- **การจัดกลุ่มพฤติกรรมเบื้องต้น (Baseline Behavioral Profiling):** ใช้เป็นเครื่องมือสำรวจโครงสร้างข้อมูลทางประสาทสรีรวิทยาเบื้องต้น เพื่อลดเวลาและต้นทุนในการติดป้ายกำกับข้อมูลโดยผู้เชี่ยวชาญ

---

## 7. เครื่องมือและไลบรารีที่ใช้ (Tech Stack)

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)

## 8. วิธีการติดตั้งและใช้งานบน Windows (Installation & Usage)

เปิดโปรแกรม PowerShell ที่โฟลเดอร์หลักของโปรเจกต์ (`ML_02/`) แล้วรันคำสั่งตามลำดับดังนี้:

### 1. สร้างสภาพแวดล้อมเสมือน (Virtual Environment)
```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

### 2. ติดตั้งไลบรารีที่จำเป็น
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. เตรียมชุดข้อมูล
ดาวน์โหลดไฟล์ `eeg_dataset.csv` จาก [Kaggle](https://www.kaggle.com/datasets/freshersstaff/eeg-emotion-and-stress-recognition-dataset ) แล้วนำไปวางไว้ในโฟลเดอร์ `data_set/`:
```text
data_set/eeg_dataset.csv
```

### 4. สั่งรันโปรเจกต์ทั้งหมด
```powershell
.\.venv\Scripts\python.exe k_cluster_run.py
```

---

## เอกสารอ้างอิง (References)
[1] Freshersstaff. *EEG Dataset* [Data set]. Kaggle. [https://www.kaggle.com/datasets/freshersstaff/eeg-emotion-and-stress-recognition-dataset ](https://www.kaggle.com/datasets/freshersstaff/eeg-emotion-and-stress-recognition-dataset )  
