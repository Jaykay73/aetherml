# Washington House Price Predictor (ONNX Example)

Real-world tabular regression pipeline (`house_price_mobile.onnx`, ~287.5 KB) baking `SimpleImputer`, `StandardScaler`, `OneHotEncoder`, a Gradient Boosting + Ridge stacking regressor, and `Expm1` inverse log-transform into one self-contained ONNX graph, paired with a 908-row hold-out dataset (`test.csv`).

## Commands

```bash
# Check Android compatibility and verify all 3 reference examples
aether check examples/house_price/app.py

# Evaluate regression metrics (R2, MAE, RMSE) against bundled test.csv
aether eval examples/house_price/app.py -o desktop_eval.json

# Serve to the AetherML Android companion app via QR code
aether serve examples/house_price/app.py

# Export as an installable standalone Android APK (strips LiteRT runtime)
aether export-apk examples/house_price/app.py -o house-price.apk
```
