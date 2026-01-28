import spacy
import numpy as np
import json
import os

class TaskAssigner:
    def __init__(self, team_data_path="data/team_members.json"):
        # Load spaCy large model for vectors
        print("Loading spaCy model for Assignment Engine...")
        try:
            self.nlp = spacy.load("en_core_web_md")
        except:
            print("Warning: en_core_web_md not found. Run 'python -m spacy download en_core_web_md'")
            self.nlp = spacy.blank("en") # Fallback

        self.team_members = self._load_team(team_data_path)
        self.team_vectors = self._precompute_team_vectors()

    def _load_team(self, path):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Team data not found at {path}")
        with open(path, 'r') as f:
            return json.load(f)

    def _precompute_team_vectors(self):
        """
        Create a vector representation for each team member based on their Role + Skills.
        """
        vectors = {}
        for member in self.team_members:
            # Combine Role and Skills into a rich description
            desc = f"{member['role']} " + " ".join(member['skills'])
            vectors[member['name']] = self.nlp(desc).vector
        return vectors

    def assign_task(self, task_description):
        """
        Assigns a task to the best matching team member.
        Returns: (Member Name, Reason)
        """
        # 1. Check for Explicit Mentions (Heuristic/NER)
        # We can implement simple name matching here
        for member in self.team_members:
            if member['name'].lower() in task_description.lower():
                return member, "Explicitly mentioned in task"

        # 2. Semantic Matching (Cosine Similarity)
        task_vector = self.nlp(task_description).vector
        
        best_member = None
        best_score = -1

        for member_name, team_vector in self.team_vectors.items():
            # Cosine similarity
            score = np.dot(task_vector, team_vector) / (np.linalg.norm(task_vector) * np.linalg.norm(team_vector))
            
            if score > best_score:
                best_score = score
                # Find the full member object
                best_member = next(m for m in self.team_members if m['name'] == member_name)

        return best_member, f"Matched skills with score {best_score:.2f}"
