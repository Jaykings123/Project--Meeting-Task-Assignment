import pandas as pd
import pickle
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

def train_task_classifier():
    print("Training Task Classifier (SVM)...")
    
    # Dataset Path
    action_items_path = 'data/action-items.csv'
    
    if not os.path.exists(action_items_path):
        print(f"Error: {action_items_path} not found. Cannot train Task Classifier.")
        return

    print(f"Loading data from {action_items_path}...")
    try:
        # Load Dataset
        df = pd.read_csv(action_items_path, nrows=10000)
        
        # Standardize Columns
        if 'sentences' in df.columns and 'label' in df.columns:
            df = df.rename(columns={'sentences': 'text'})
            df = df.dropna(subset=['text', 'label'])
            print(f"Loaded {len(df)} examples.")
        else:
            print(f"Error: {action_items_path} missing required columns ('sentences', 'label').")
            return

        # Train/Test Split
        X_train, X_test, y_train, y_test = train_test_split(
            df['text'], df['label'], test_size=0.25, random_state=42, stratify=df['label']
        )
        
        # Build Pipeline
        pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(stop_words='english')),
            ('clf', SVC(probability=True))
        ])

        # Train
        pipeline.fit(X_train, y_train.astype('int'))
        
        # Evaluate
        print("Task Classifier Performance:")
        print(classification_report(y_test.astype('int'), pipeline.predict(X_test)))
        
        # Save
        os.makedirs('data/models', exist_ok=True)
        with open('data/models/task_classifier.pkl', 'wb') as f:
            pickle.dump(pipeline, f)
        print("Saved data/models/task_classifier.pkl")
        
    except Exception as e:
        print(f"Error processing {action_items_path}: {e}")

def train_priority_classifier():
    print("Training Priority Classifier (RandomForest)...")
    
    # Dataset Path
    eclipse_path = 'data/eclipse_bug_report_data.csv'
    
    if not os.path.exists(eclipse_path):
        print(f"Error: {eclipse_path} not found. Cannot train Priority Classifier.")
        return

    print(f"Loading data from {eclipse_path}...")
    try:
        # Load Dataset
        df = pd.read_csv(eclipse_path, nrows=15000)
        
        # Preprocessing: Merge Descriptions
        df['long_description'] = df['long_description'].fillna('')
        df['text'] = df['short_description'].astype(str) + " " + df['long_description'].astype(str)
        
        # Preprocessing: Map Severity -> Priority
        severity_map = {
            'blocker': 'Critical',
            'critical': 'Critical',
            'major': 'High',
            'normal': 'Medium',
            'minor': 'Low',
            'trivial': 'Low'
        }
        
        # Filter & Map
        df = df[df['severity_category'].isin(severity_map.keys())]
        df['priority'] = df['severity_category'].map(severity_map)
        df = df[['text', 'priority']].dropna()
        
        print(f"Loaded {len(df)} examples (Mapped severities).")

        # Train/Test Split
        X_train, X_test, y_train, y_test = train_test_split(
            df['text'], df['priority'], test_size=0.25, random_state=42, stratify=df['priority']
        )

        # Build Pipeline
        pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(stop_words='english', max_features=5000)),
            ('clf', RandomForestClassifier(n_estimators=100, n_jobs=-1))
        ])

        # Train
        pipeline.fit(X_train, y_train)
        
        # Evaluate
        print("Priority Classifier Performance:")
        print(classification_report(y_test, pipeline.predict(X_test)))
        
        # Save
        os.makedirs('data/models', exist_ok=True)
        with open('data/models/priority_model.pkl', 'wb') as f:
            pickle.dump(pipeline, f)
        print("Saved data/models/priority_model.pkl")

    except Exception as e:
        print(f"Error processing {eclipse_path}: {e}")

if __name__ == "__main__":
    train_task_classifier()
    print("-" * 20)
    train_priority_classifier()
