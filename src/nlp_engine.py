import pickle
import os
import spacy

class NLPEngine:
    def __init__(self, models_dir="data/models"):
        self.models_dir = models_dir
        self.task_classifier = self._load_model("task_classifier.pkl")
        self.priority_classifier = self._load_model("priority_model.pkl")
        # Load spaCy for NER (Dates/Deadlines)
        try:
            self.nlp = spacy.load("en_core_web_md")
        except:
            self.nlp = spacy.blank("en")

    def _load_model(self, filename):
        path = os.path.join(self.models_dir, filename)
        if not os.path.exists(path):
            print(f"Warning: Model {filename} not found at {path}. Predictions will be dummy.")
            return None
        with open(path, 'rb') as f:
            return pickle.load(f)

    def is_task(self, text):
        """
        Returns True if the sentence is identifying a task.
        """
        if not self.task_classifier:
            # Fallback heuristic if model missing
            return any(w in text.lower() for w in ['fix', 'bug', 'create', 'update', 'design', 'write'])
        
        # Predict uses the pipeline (Vectorize -> Predict)
        # Using probability with a lower threshold (0.3) to improve recall
        try:
            probs = self.task_classifier.predict_proba([text])[0]
            # Class 1 is 'Task', usually index 1
            task_index = list(self.task_classifier.classes_).index(1)
            is_model_task = bool(probs[task_index] > 0.25) # slightly lower threshold
        except Exception as e:
            print(f"Warning: predict_proba failed ({e}), using predict.")
            prediction = self.task_classifier.predict([text])[0]
            is_model_task = bool(prediction == 1)

        # Heuristic Backup: usage of dataset might be too strict for conversational "requests"
        # If model says NO, but we have strong keywords, override.
        text_lower = text.lower()
        keywords = ['please fix', 'can you update', 'need to', 'assign', 'task', 'todo', 'to-do', 'action item']
        is_heuristic_task = any(kw in text_lower for kw in keywords)

        return is_model_task or is_heuristic_task

    def predict_priority(self, text):
        """
        Returns predicted priority: Critical, High, Medium, Low.
        """
        # Heuristic Override: If text explicitly says "critical", "urgent", "blocker"
        text_lower = text.lower()
        if any(w in text_lower for w in ['critical', 'urgent', 'blocker', 'showstopper']):
            return "Critical"
        if 'high priority' in text_lower or 'major' in text_lower:
            return "High"

        if not self.priority_classifier:
            return "Medium"
        
        return self.priority_classifier.predict([text])[0]

    def extract_deadline(self, text):
        """
        Extracts dates using spaCy NER.
        """
        doc = self.nlp(text)
        dates = [ent.text for ent in doc.ents if ent.label_ == "DATE"]
        return dates[0] if dates else None

    def extract_dependencies(self, text):
        """
        Simple dependency extraction based on keywords.
        """
        text_lower = text.lower()
        if "depend" in text_lower or "after" in text_lower or "block" in text_lower:
             return "Inferred dependency from context"
        return None
