import sys
import os
import json
from src.stt_engine import STTEngine
from src.nlp_engine import NLPEngine
from src.assigner import TaskAssigner
from src.utils import clean_text, parse_meeting_text

def main():
    if len(sys.argv) < 2:
        print("Usage: python main.py <audio_file_path>")
        return

    audio_path = sys.argv[1]
    if not os.path.exists(audio_path):
        print(f"Error: File {audio_path} not found.")
        return

    # 1. Transcribe
    stt = STTEngine(model_size="base")
    full_text = stt.transcribe(audio_path)
    print("\n--- Transcription ---\n")
    print(full_text)
    print("\n---------------------\n")

    # 2. Parse & Analyze
    nlp = NLPEngine()
    assigner = TaskAssigner()
    
    sentences = parse_meeting_text(full_text)
    identified_tasks = []

    print("Processing sentences...")
    for i, sent in enumerate(sentences):
        cleaned_sent = clean_text(sent)
        if not cleaned_sent:
            continue

        # Check if it's a task
        if nlp.is_task(cleaned_sent):
            print(f"Found Task: {sent}")
            
            # Extract attributes
            priority = nlp.predict_priority(cleaned_sent)
            deadline = nlp.extract_deadline(sent)
            dependency = nlp.extract_dependencies(sent)
            
            # Assign
            assignee, reason = assigner.assign_task(cleaned_sent)
            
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

    # 3. Output
    print("\n--- Final Task List ---\n")
    print(json.dumps(identified_tasks, indent=2))
    
    # Save to file
    with open("output_tasks.json", "w") as f:
        json.dump(identified_tasks, f, indent=2)
    print("\nSaved to output_tasks.json")

if __name__ == "__main__":
    main()
