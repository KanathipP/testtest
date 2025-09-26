# 0) นำเข้าไลบรารี
import numpy as np
import mne
from moabb.datasets import BNCI2014_001
from moabb.paradigms import MotorImagery
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline
from mne.decoding import CSP
from sklearn.model_selection import StratifiedKFold, cross_val_score
import pickle

# 1) โหลดชุดข้อมูล: เลือกเฉพาะ class ซ้าย/ขวา และใช้ทุก subject
dataset = BNCI2014_001()  # BCIC IV-2a
paradigm = MotorImagery(events=['left_hand', 'right_hand'], n_classes=2, fmin=8, fmax=30)

# คืนค่าเป็น X (trials x channels x time), y (labels), metadata (subject, session, run)
X, y, meta = paradigm.get_data(dataset, subjects=dataset.subject_list)

# (ออปชัน) เลือกเฉพาะช่องมอเตอร์หลักให้เหลือมิติน้อยลง
# บางเวอร์ชันของ MOABB จะให้แชนเนลครบ 22 ช่องอยู่แล้ว หากอยากบีบเหลือ C3/Cz/C4/CP3/CP4 ใช้ MNE epoch picks แทน

# 2) เตรียม pipeline: CSP -> LDA
pipe = Pipeline([
    ('csp', CSP(n_components=4, reg='ledoit_wolf', log=True, norm_trace=False)),
    ('lda', LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto')),
])

# 3) ประเมิน "ภายในคน" (within-subject): รันทีละ subject เพื่อเห็นความต่างระหว่างคน
subjects = meta.subject.unique()
scores_per_subj = []
for s in subjects:
    idx = meta.subject == s
    Xs, ys = X[idx], y[idx]
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    sc = cross_val_score(pipe, Xs, ys, cv=cv)
    scores_per_subj.append((int(s), sc.mean(), sc.std()))
    print(f"Subject {int(s)} | CV acc = {sc.mean():.2%} ± {sc.std():.2%}")

# 4) ฝึกโมเดลสุดท้าย “รายบุคคล” ตัวอย่าง: ฝึกของ subject แรกแล้วบันทึกโมเดล
first_subject = int(subjects[0])
idx = meta.subject == first_subject
pipe.fit(X[idx], y[idx])

with open(f"csp_lda_subj{first_subject}.pkl", "wb") as f:
    pickle.dump(pipe, f)

print("Saved model:", f"csp_lda_subj{first_subject}.pkl")
