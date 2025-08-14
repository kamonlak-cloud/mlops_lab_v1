# สร้างและเทรนโมเดลด้วยชุดข้อมูล Iris (scikit-learn)
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle  # ใช้ pickle สำหรับบันทึก/โหลด .pkl

def main():
    # 1) โหลดข้อมูล
    iris = load_iris()
    X, y = iris.data, iris.target
    target_names = iris.target_names

    # 2) สร้างโมเดลที่เลือกได้ (เลือก 1 โมเดลด้านล่าง)
    models = {
        "logreg": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42))
        ]),
        "svm_rbf": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42))
        ]),
        "rf": RandomForestClassifier(
            n_estimators=200, max_depth=None, random_state=42
        )
    }

    model_name = "logreg"  # เปลี่ยนเป็น "svm_rbf" หรือ "rf" ได้
    model = models[model_name]

    # 3) ประเมินแบบ cross-validation คร่าวๆ บนทั้งชุดข้อมูล
    cv_scores = cross_val_score(model, X, y, cv=5)
    print(f"[CV] {model_name} ความแม่นยำเฉลี่ย: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # 4) แบ่ง Train/Test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # 5) เทรนโมเดล
    model.fit(X_train, y_train)

    # 6) ทำนายและประเมินผลบน Test set
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"[TEST] {model_name} ความแม่นยำ: {acc:.4f}\n")

    print("Classification report:")
    print(classification_report(y_test, y_pred, target_names=target_names))

    cm = confusion_matrix(y_test, y_pred)
    print("Confusion matrix (แถว=จริง, คอลัมน์=ทำนาย):")
    print(cm)

    # 7) บันทึกโมเดลเป็น .pkl ด้วย pickle
    save_path = f"iris_model.pkl"
    with open(save_path, "wb") as f:
        pickle.dump(model, f)
    print(f"\nบันทึกโมเดลที่ฝึกแล้วไว้ที่: {save_path}")

    # ตัวอย่างการโหลดโมเดลกลับมาใช้จาก .pkl
    with open(save_path, "rb") as f:
        loaded_model = pickle.load(f)
    sample_pred = loaded_model.predict([X_test[0]])
    print(f"ทำนายตัวอย่าง X_test[0]: {target_names[sample_pred[0]]}")

if __name__ == "__main__":
    main()