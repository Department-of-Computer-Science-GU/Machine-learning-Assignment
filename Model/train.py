import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib

# 1. Load your dataset
try:
    df = pd.read_csv('phishing_site_urls.csv')
    print(f"Initial dataset size: {len(df)} rows")
except FileNotFoundError:
    print("Error: Could not find 'phishing_site_urls.csv'. Ensure it is in the same folder.")
    exit()

# Update these to match your CSV's exact column headers
url_column = 'URL' 
label_column = 'Label'

# 2. Data Cleaning: Remove null values and duplicates
df = df.dropna(subset=[url_column, label_column])
df = df.drop_duplicates()
print(f"Dataset size after cleaning: {len(df)} rows")

# 3. Split the data (80% training, 20% testing)
X = df[url_column]
y = df[label_column]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Training on {len(X_train)} links, Testing on {len(X_test)} links.")

# 4. Create pipeline and train
model = make_pipeline(
    TfidfVectorizer(analyzer='char', ngram_range=(2, 5)),
    LogisticRegression(max_iter=100000)
)

print("Training the Logistic Regression model... (Please wait)")
model.fit(X_train, y_train)

# 5. Evaluate the model
print("Evaluating the model...")
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("\n--- Model Performance ---")
print(f"Accuracy on 20% Test Data: {accuracy * 100:.2f}%")
print("Classification Report:\n", classification_report(y_test, y_pred))

# 6. Save the model
joblib.dump(model, 'spam_link_model.pkl')
print("\nSuccess! Model trained and saved as 'spam_link_model.pkl'.")