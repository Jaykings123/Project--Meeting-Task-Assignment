import sys
import os
import json

# Add project root to path so we can import src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.nlp_engine import NLPEngine
from src.assigner import TaskAssigner
from src.utils import clean_text, parse_meeting_text

def test_pipeline_with_text(text):
    print("\n--- Testing with Provided Text ---\n")
    print(f"Input: {text}")
    print("\n----------------------------------\n")

    # Initialize Engines
    print("Loading models...")
    nlp = NLPEngine()
    assigner = TaskAssigner()
    
    sentences = parse_meeting_text(text)
    identified_tasks = []

    print("\nProcessing sentences...")
    for i, sent in enumerate(sentences):
        cleaned_sent = clean_text(sent)
        if not cleaned_sent:
            continue

        print(f"\n[Sentence]: {sent}")
        
        # Check if it's a task
        is_task = nlp.is_task(cleaned_sent)
        print(f"  -> Is Task? {is_task}")

        if is_task:
            # Extract attributes
            priority = nlp.predict_priority(cleaned_sent)
            deadline = nlp.extract_deadline(sent)
            dependency = nlp.extract_dependencies(sent)
            
            # Assign
            assignee, reason = assigner.assign_task(cleaned_sent)
            
            print(f"  -> Priority: {priority}")
            print(f"  -> Assigned To: {assignee['name']} ({assignee['role']})")
            print(f"  -> Reason: {reason}")
            
            task_obj = {
                "id": len(identified_tasks) + 1,
                "description": sent,
                "assigned_to": assignee['name'],
                "role": assignee['role'],
                "priority": priority,
                "deadline": deadline,
                "dependencies": dependency,
                "assignment_reason": reason
            }
            identified_tasks.append(task_obj)

    # Output
    print("\n--- Final JSON Output ---\n")
    print(json.dumps(identified_tasks, indent=2))

if __name__ == "__main__":
    if len(sys.argv) < 2:
        # Default test text if no argument provided
        default_text = "Sakshi, please fix the critical login bug by tomorrow. Also, Mohit needs to optimize the database query."
        test_pipeline_with_text(default_text)
    else:
        # User provided text
        user_text = " ".join(sys.argv[1:])
        test_pipeline_with_text(user_text)
