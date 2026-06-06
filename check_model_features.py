import joblib
import pandas as pd
from core.config import MODEL_PATH_XGB

model = joblib.load(MODEL_PATH_XGB)
print(f"Model type: {type(model)}")
if hasattr(model, "feature_names_in_"):
    print("\nModel Features (feature_names_in_):")
    for i, f in enumerate(model.feature_names_in_):
        print(f"  {i}: {f}")
else:
    print("\nModel does not have feature_names_in_ attribute.")
