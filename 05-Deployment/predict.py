import pickle
from flask import Flask, request, jsonify


model_file = 'model_C=1.bin'

with open(model_file, 'rb') as f_in:
    dv, model = pickle.load(f_in)

app = Flask('churn')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        customer = request.get_json()
        if customer is None:
            return jsonify({'error': 'no JSON body provided'}), 400

        X = dv.transform([customer])
        y_pred = model.predict_proba(X)[:, 1]
        churn = y_pred >= 0.5

        result = {
            'churn_probability': float(y_pred[0]),
            'churn': bool(churn[0])
        }

        return jsonify(result)

    except Exception as e:
        import traceback, logging
        logging.exception('Prediction failed')
        tb = traceback.format_exc()
        return jsonify({'error': str(e), 'traceback': tb}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=9696)