from flask import Flask, request, jsonify, render_template
import joblib
import re

app = Flask(__name__)

# Load the trained model
try:
    model = joblib.load('spam_link_model.pkl')
except FileNotFoundError:
    print("Error: Run train.py first to generate the model.")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    original_link = data.get('link', '')
    
    if not original_link:
        return jsonify({'error': 'No link provided'}), 400

    # 1. Clean the link to match how the training data looks
    # This removes http://, https://, and www.
    clean_link = re.sub(r'^https?://', '', original_link)
    clean_link = re.sub(r'^www\.', '', clean_link)

    # 2. Predict using the cleaned link
    prediction = model.predict([clean_link])[0]
    
    # 3. Determine if it is spam based on the prediction
    # (Checking against common spam labels in datasets)
    is_spam = True if str(prediction).lower() in ['bad', '1', 'spam', 'phishing'] else False

    # 4. Get the confidence score for the EXACT prediction
    classes = list(model.classes_)
    predicted_index = classes.index(prediction)
    probability = model.predict_proba([clean_link])[0][predicted_index]

    result = {
        'link': original_link,
        'is_spam': is_spam,
        'confidence': round(probability * 100, 2)
    }
    
    return jsonify(result)

if __name__ == '__main__':
    app.run(debug=True, port=5000)