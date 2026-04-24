# inference.py — SageMaker calls these functions when serving predictions

import pickle, json, os, numpy as np

def model_fn(model_dir):
    """Load model + scaler when endpoint starts up."""
    with open(os.path.join(model_dir, 'model.pkl'), 'rb') as f:
        model = pickle.load(f)
    with open(os.path.join(model_dir, 'scaler.pkl'), 'rb') as f:
        scaler = pickle.load(f)
    return {'model': model, 'scaler': scaler}

def input_fn(request_body, content_type='application/json'):
    """Parse the incoming request body into a numpy array."""
    if isinstance(request_body, (bytes, bytearray)):
        request_body = request_body.decode('utf-8')

    if isinstance(request_body, str):
        data = json.loads(request_body)
    else:
        data = request_body

    # Accept both {"features": [...]} and a raw feature list [...].
    features = data['features'] if isinstance(data, dict) else data
    arr = np.array(features, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr

def predict_fn(input_data, model_dict):
    """Run the actual prediction."""
    model  = model_dict['model']
    scaler = model_dict['scaler']
    scaled = scaler.transform(input_data)

    # If training data had only one class, predict_proba has a single column.
    if hasattr(model, 'classes_') and len(model.classes_) == 1:
        prob = 1.0 if int(model.classes_[0]) == 1 else 0.0
    else:
        prob = model.predict_proba(scaled)[0][1]  # probability of class 1 (overload)

    pred   = int(model.predict(scaled)[0])
    return {'overload_probability': float(prob), 'prediction': pred}

def output_fn(prediction, accept='application/json'):
    """Convert prediction to JSON string for HTTP response."""
    return json.dumps(prediction), 'application/json'
