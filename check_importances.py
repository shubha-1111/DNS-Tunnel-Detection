import joblib
import pandas as pd
from core.config import MODEL_PATH_XGB

model = joblib.load(MODEL_PATH_XGB)

if hasattr(model, "feature_importances_"):
    importances = model.feature_importances_
    features = model.feature_names_in_
    df = pd.DataFrame({"Feature": features, "Importance": importances})
    df = df.sort_values(by="Importance", ascending=False)
    print("Feature Importances:")
    print(df.head(10))
else:
    print("Model has no feature_importances_ attribute.")
