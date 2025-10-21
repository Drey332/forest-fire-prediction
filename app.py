import pickle
import bz2
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from flask import Flask, request, jsonify, render_template
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from app_logger import log
from mongodb import mongodbconnection

import warnings

warnings.filterwarnings("ignore")


app = Flask(__name__)


LOCAL_DATA_PATH = Path("dataset/fire_weather_dims_reference.csv")

FEATURE_COLUMNS: List[str] = [
    "ambient_temperature_c",
    "relative_humidity_pct",
    "wind_speed_kmh",
    "rainfall_mm",
    "fine_fuel_moisture_code",
    "duff_moisture_code",
    "drought_code",
    "initial_spread_index",
    "build_up_index",
]

CLASSIFICATION_LABEL = "fire_status_code"
CLASSIFICATION_TEXT_LABEL = "fire_status"
REGRESSION_LABEL = "fire_weather_index"

_COLUMN_RENAMES: Dict[str, str] = {
    "temperature": "ambient_temperature_c",
    "ambient_temperature": "ambient_temperature_c",
    "ambient_temperature_c": "ambient_temperature_c",
    "ambienttemperature": "ambient_temperature_c",
    "ambienttemperaturec": "ambient_temperature_c",
    "temperature1": "ambient_temperature_c",
    "rh": "relative_humidity_pct",
    "relative_humidity": "relative_humidity_pct",
    "relative humidity": "relative_humidity_pct",
    "relative_humidity_pct": "relative_humidity_pct",
    "relativehumidity": "relative_humidity_pct",
    "relativehumiditypct": "relative_humidity_pct",
    "ws": "wind_speed_kmh",
    "wind_speed": "wind_speed_kmh",
    "windspeed": "wind_speed_kmh",
    "wind_speed_kmh": "wind_speed_kmh",
    "wind_speed_km_h": "wind_speed_kmh",
    "wind_speed_ms": "wind_speed_kmh",
    "wind_speed_mps": "wind_speed_kmh",
    "wind_speed_knot": "wind_speed_kmh",
    "wind_speed_knots": "wind_speed_kmh",
    "wind_speed_10m": "wind_speed_kmh",
    "wind_speed1": "wind_speed_kmh",
    "rain": "rainfall_mm",
    "rain_mm": "rainfall_mm",
    "rainfall": "rainfall_mm",
    "rainfall_mm": "rainfall_mm",
    "precipitation": "rainfall_mm",
    "precipitation_mm": "rainfall_mm",
    "ffmc": "fine_fuel_moisture_code",
    "fine_fuel_moisture_code": "fine_fuel_moisture_code",
    "finefuelmoisturecode": "fine_fuel_moisture_code",
    "ffmc1": "fine_fuel_moisture_code",
    "dmc": "duff_moisture_code",
    "duff_moisture_code": "duff_moisture_code",
    "duffmoisturecode": "duff_moisture_code",
    "dmc1": "duff_moisture_code",
    "dc": "drought_code",
    "drought_code": "drought_code",
    "droughtcode": "drought_code",
    "isi": "initial_spread_index",
    "initial_spread_index": "initial_spread_index",
    "initialspreadindex": "initial_spread_index",
    "isi1": "initial_spread_index",
    "bui": "build_up_index",
    "build_up_index": "build_up_index",
    "buildupindex": "build_up_index",
    "fwi": "fire_weather_index",
    "fire_weather_index": "fire_weather_index",
    "fireweatherindex": "fire_weather_index",
    "classes": "fire_status",
    "class": "fire_status",
    "fire_status": "fire_status",
    "firestatus": "fire_status",
    "fire_status_text": "fire_status",
    "fire_status_label": "fire_status",
    "fire_status_code": "fire_status_code",
    "firestatuscode": "fire_status_code",
    "fire_status_numeric": "fire_status_code",
    "region": "region_id",
    "region_id": "region_id",
    "_id": "_id",
}

_CLASS_LABEL_ALIASES: Dict[Any, int] = {
    "fire": 1,
    "true": 1,
    "1": 1,
    "danger": 1,
    "alert": 1,
    "hazard": 1,
    1: 1,
    True: 1,
    "not_fire": 0,
    "not fire": 0,
    "safe": 0,
    "0": 0,
    "false": 0,
    "no_fire": 0,
    0: 0,
    False: 0,
}

_MEASUREMENT_NAME_KEYS: tuple = (
    "feature",
    "feature_code",
    "featurecode",
    "metric",
    "name",
    "tag",
    "field",
    "sensor",
)

_MEASUREMENT_VALUE_KEYS: tuple = (
    "value",
    "reading",
    "measure",
    "measurement",
    "val",
    "metricvalue",
    "data",
)

CLASS_STATUS_TEXT = {
    0: "SAFE",
    1: "ALERT",
}


def _canonical_key(name: Any) -> Optional[str]:
    """Translate arbitrary feature or label identifiers into canonical column names."""

    if not isinstance(name, str):
        return None

    key = name.strip().lower()
    for token in ("-", "/", "\\", " "):
        key = key.replace(token, "_")
    while "__" in key:
        key = key.replace("__", "_")

    if key in FEATURE_COLUMNS:
        return key
    if key in {CLASSIFICATION_LABEL, CLASSIFICATION_TEXT_LABEL, REGRESSION_LABEL, "region_id", "_id"}:
        return key

    return _COLUMN_RENAMES.get(key)


def _normalize_class_label(value: Any) -> int:
    if pd.isna(value):
        return 0
    if value in _CLASS_LABEL_ALIASES:
        return _CLASS_LABEL_ALIASES[value]
    if isinstance(value, str):
        normalized = value.strip().lower().replace("-", "_").replace(" ", "_")
        return _CLASS_LABEL_ALIASES.get(normalized, _CLASS_LABEL_ALIASES.get(value.strip().lower(), 0))
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def _normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure a dataframe conforms to the industrial schema expected by the models."""

    normalized_df = df.copy()
    drop_candidates = [col for col in normalized_df.columns if _canonical_key(col) == "_id"]
    if drop_candidates:
        normalized_df = normalized_df.drop(columns=drop_candidates)

    rename_map: Dict[str, str] = {}
    for column in normalized_df.columns:
        canonical = _canonical_key(column)
        if canonical and canonical != column:
            rename_map[column] = canonical
    if rename_map:
        normalized_df = normalized_df.rename(columns=rename_map)

    if CLASSIFICATION_LABEL not in normalized_df.columns and CLASSIFICATION_TEXT_LABEL in normalized_df.columns:
        normalized_df[CLASSIFICATION_LABEL] = normalized_df[CLASSIFICATION_TEXT_LABEL].map(_normalize_class_label)
    elif CLASSIFICATION_LABEL in normalized_df.columns:
        normalized_df[CLASSIFICATION_LABEL] = normalized_df[CLASSIFICATION_LABEL].map(_normalize_class_label)

    for column in FEATURE_COLUMNS + [REGRESSION_LABEL]:
        if column in normalized_df.columns:
            normalized_df[column] = pd.to_numeric(normalized_df[column], errors="coerce")

    normalized_df = normalized_df.dropna(subset=FEATURE_COLUMNS)
    return normalized_df.reset_index(drop=True)


def _traverse_payload(payload: Any) -> Iterable[Any]:
    stack: List[Any] = [payload]
    seen_ids: set = set()
    while stack:
        current = stack.pop()
        identifier = id(current)
        if identifier in seen_ids:
            continue
        seen_ids.add(identifier)
        yield current
        if isinstance(current, Mapping):
            stack.extend(current.values())
        elif isinstance(current, list):
            stack.extend(current)


def _canonicalize_feature_name(name: Any) -> Optional[str]:
    canonical = _canonical_key(name)
    return canonical if canonical in FEATURE_COLUMNS else None


def _coerce_feature_value(value: Any) -> float:
    if isinstance(value, (int, float, np.number)):
        return float(value)
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ValueError("Empty string cannot be converted to float")
        return float(stripped)
    if isinstance(value, Mapping):
        for candidate in _MEASUREMENT_VALUE_KEYS:
            if candidate in value:
                return _coerce_feature_value(value[candidate])
    raise ValueError(f"Unable to coerce value '{value}' to float")


def _normalize_feature_mapping(payload: Any) -> Dict[str, float]:
    feature_map: Dict[str, float] = {}
    for node in _traverse_payload(payload):
        if isinstance(node, Mapping):
            name_key = next((key for key in _MEASUREMENT_NAME_KEYS if key in node), None)
            if name_key:
                canonical_name = _canonicalize_feature_name(node[name_key])
                if canonical_name and canonical_name not in feature_map:
                    for value_key in _MEASUREMENT_VALUE_KEYS:
                        if value_key in node:
                            try:
                                feature_map[canonical_name] = _coerce_feature_value(node[value_key])
                            except ValueError:
                                pass
                            break
            for key, value in node.items():
                canonical_name = _canonicalize_feature_name(key)
                if canonical_name:
                    try:
                        feature_map[canonical_name] = _coerce_feature_value(value)
                    except ValueError:
                        continue
    return feature_map


def _assemble_feature_vector(
    feature_map: Mapping[str, float],
    defaults: Optional[Mapping[str, float]] = None,
) -> List[float]:
    missing: List[str] = []
    vector: List[float] = []
    for column in FEATURE_COLUMNS:
        if column in feature_map:
            vector.append(float(feature_map[column]))
        elif defaults and column in defaults:
            vector.append(float(defaults[column]))
            missing.append(column)
        else:
            missing.append(column)
    if missing and not defaults:
        raise ValueError(f"Missing feature values for: {', '.join(missing)}")
    if missing and defaults:
        log.warning(
            "Missing features %s in payload; substituting defaults from reference dataset.",
            missing,
        )
    return vector


def build_feature_vector(payload: Any, allow_defaults: bool = False) -> List[float]:
    feature_map = _normalize_feature_mapping(payload)
    defaults = REFERENCE_FEATURE_DEFAULTS if allow_defaults else None
    return _assemble_feature_vector(feature_map, defaults)


def load_reference_dataframe() -> pd.DataFrame:
    reference_df: Optional[pd.DataFrame] = None
    if dbcon is not None:
        try:
            list_cursor = dbcon.getdata(dbName='FireDataML', collectionName='ml_task')
            if list_cursor:
                reference_df = pd.DataFrame(list_cursor)
                log.info('Connected to MongoDB and data retrieved for reference dataframe')
            else:
                log.warning('MongoDB returned no records; falling back to local dataset')
        except Exception as exc:
            log.warning('Unable to load reference data from MongoDB, using local fallback.', exc_info=exc)
    if reference_df is None:
        try:
            reference_df = pd.read_csv(LOCAL_DATA_PATH)
            log.info('Loaded reference data from %s', LOCAL_DATA_PATH)
        except Exception as exc:
            log.error('Failed to load local reference data at %s', LOCAL_DATA_PATH, exc_info=exc)
            raise
    normalized_df = _normalize_dataframe(reference_df)
    log.info('Reference dataframe prepared with %d records', len(normalized_df))
    return normalized_df


def get_feature_columns() -> List[str]:
    return list(FEATURE_COLUMNS)


def get_scaler(reference_df: Optional[pd.DataFrame] = None) -> StandardScaler:
    dataset = reference_df if reference_df is not None else load_reference_dataframe()
    scaler_instance = StandardScaler()
    scaler_instance.fit(dataset[get_feature_columns()])
    return scaler_instance


# Import Classification and Regression model file
pickle_in = bz2.BZ2File('model/classification.pkl', 'rb')
R_pickle_in = bz2.BZ2File('model/regression.pkl', 'rb')
model_C = pickle.load(pickle_in)
model_R = pickle.load(R_pickle_in)


try:
    dbcon = mongodbconnection(username='mongodb', password='12345')
except Exception as exc:
    log.warning('Failed to initialise MongoDB connection; local fallback will be used.', exc_info=exc)
    dbcon = None


REFERENCE_DF = load_reference_dataframe()
REFERENCE_FEATURE_DEFAULTS = {
    column: float(REFERENCE_DF[column].mean()) for column in FEATURE_COLUMNS
}
SCALER = get_scaler(REFERENCE_DF)


def _format_classification_response(code: int) -> Dict[str, Any]:
    return {
        "status_code": int(code),
        "status_text": CLASS_STATUS_TEXT.get(int(code), "UNKNOWN"),
    }


def _hazard_message_from_fwi(fwi_value: float) -> str:
    if fwi_value >= 30:
        return "EXTREME hazard rating"
    if fwi_value >= 15:
        return "HIGH hazard rating"
    if fwi_value >= 7:
        return "MODERATE hazard rating"
    return "LOW hazard rating"


def _get_request_payload() -> Tuple[Any, bool]:
    json_payload = request.get_json(silent=True)
    if json_payload is not None:
        return json_payload, False
    form_payload = request.form.to_dict(flat=True)
    if form_payload:
        return form_payload, True
    raise ValueError('No payload supplied in request')


# Route for homepage
@app.route('/')
def home():
    log.info('Home page loaded successfully')
    return render_template('index.html')


# Route for API Testing
@app.route('/predict_api', methods=['POST'])
def predict_api():
    try:
        payload, is_form = _get_request_payload()
        if is_form:
            raise ValueError('DIMS payload must be provided as JSON for the predict_api endpoint')
        feature_vector = build_feature_vector(payload, allow_defaults=False)
        transformed = SCALER.transform([feature_vector])
        classification_code = int(model_C.predict(transformed)[0])
        fwi_value = float(model_R.predict(transformed)[0])
        response = {
            "classification": _format_classification_response(classification_code),
            "fire_weather_index": round(fwi_value, 4),
            "hazard": _hazard_message_from_fwi(fwi_value),
        }
        log.info('API prediction computed successfully: %s', response)
        return jsonify(response)
    except Exception as exc:
        log.error('Error processing predict_api request', exc_info=exc)
        return jsonify({
            "error": "Invalid payload",
            "details": str(exc),
        }), 400


# Route for Classification Model
@app.route('/predict', methods=['POST'])
def predict():
    try:
        payload, is_form = _get_request_payload()
        feature_vector = build_feature_vector(payload, allow_defaults=is_form)
        transformed = SCALER.transform([feature_vector])
        output = int(model_C.predict(transformed)[0])
        response = _format_classification_response(output)
        log.info('Prediction done for classification model: %s', response)
        if is_form:
            message = f"{response['status_text']} — Alert code {response['status_code']}"
            return render_template('index.html', prediction_text1=message)
        return jsonify({"classification": response})
    except Exception as exc:
        log.error('Input error during classification prediction', exc_info=exc)
        if request.is_json:
            return jsonify({"error": "Invalid payload", "details": str(exc)}), 400
        return render_template('index.html', prediction_text1="Check the Input again!!!")


# Route for Regression Model
@app.route('/predictR', methods=['POST'])
def predictR():
    try:
        payload, is_form = _get_request_payload()
        feature_vector = build_feature_vector(payload, allow_defaults=is_form)
        transformed = SCALER.transform([feature_vector])
        output = float(model_R.predict(transformed)[0])
        hazard_text = _hazard_message_from_fwi(output)
        log.info('Prediction done for regression model: FWI=%s, hazard=%s', output, hazard_text)
        if is_form:
            message = f"Fire Weather Index is {output:.4f} — {hazard_text}"
            return render_template('index.html', prediction_text2=message)
        return jsonify({
            "fire_weather_index": round(output, 4),
            "hazard": hazard_text,
        })
    except Exception as exc:
        log.error('Input error during regression prediction', exc_info=exc)
        if request.is_json:
            return jsonify({"error": "Invalid payload", "details": str(exc)}), 400
        return render_template('index.html', prediction_text2="Check the Input again!!!")


# Run APP in Debug mode
if __name__ == "__main__":
    app.run(debug=False)
