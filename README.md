# College FAQ Chatbot (Mini Project)

A desktop chatbot that answers common college questions (timing, admission,
fees, library, exams, hostel, placements, sports, contact, greetings) using
a TF-IDF + Logistic Regression intent classifier.

## Files
- `dataset.csv` — training data: `question, intent, answer`
- `trainmodel.py` — trains the model, saves `model.pkl` and a confusion
  matrix chart (`confusion_matrix.png`)
- `app.py` — Tkinter desktop GUI chatbot (loads `model.pkl`)

## Setup

```bash
pip install pandas scikit-learn matplotlib
```

(Tkinter ships with the standard Python installer on Windows/macOS, so no
extra install is usually needed for the GUI itself.)

## How to run

1. Train the model (creates `model.pkl`):
   ```bash
   python trainmodel.py
   ```
2. Launch the chatbot:
   ```bash
   python app.py
   ```
3. Type a question (e.g. "What is the college timing?") and press
   **Enter** or click **Send**.

## Notes
- To add more Q&A pairs, just add rows to `dataset.csv` (keep the same
  3 columns) and re-run `trainmodel.py`.
- If the chatbot isn't confident about an answer, it will ask you to
  rephrase instead of guessing.
