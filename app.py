"""
app.py
------
College FAQ Chatbot - Desktop GUI (Tkinter)

A simple, clean chatbot window where a student can type a question about
college (timing, admission, fees, library, exams, hostel, placements,
etc.) and get an instant answer. The reply is produced by the machine
learning model trained in trainmodel.py (TF-IDF + Logistic Regression),
which is loaded from model.pkl.

Before running this app, train the model once:
    python trainmodel.py

Then start the chatbot:
    python app.py
"""

import os
import pickle
import tkinter as tk
from tkinter import font as tkfont

MODEL_FILE = "model.pkl"

# ---------- Color palette (matches the mockup design) ----------
COLOR_HEADER = "#12225c"        # dark navy header
COLOR_HEADER_SUB = "#1b2f7a"
COLOR_BG = "#eef1fb"            # light lavender chat background
COLOR_BOT_BUBBLE = "#ffffff"
COLOR_BOT_TEXT = "#1a1a1a"
COLOR_USER_BUBBLE = "#2a3fbf"
COLOR_USER_TEXT = "#ffffff"
COLOR_SIDEBAR = "#0b1638"
COLOR_SIDEBAR_ACTIVE = "#2a3fbf"
COLOR_INPUT_BG = "#ffffff"
COLOR_SEND_BTN = "#2a3fbf"
COLOR_SEND_BTN_HOVER = "#1e2f99"

FALLBACK_ANSWER = (
    "Sorry, I didn't quite understand that. Could you rephrase your "
    "question about college timing, admission, fees, library, exams, "
    "hostel or placements?"
)
CONFIDENCE_THRESHOLD = 0.18  # below this, use the fallback answer


class FAQBrain:
    """Loads the trained model and answers questions."""

    def __init__(self, model_path):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"'{model_path}' not found. Please run 'python trainmodel.py' first."
            )
        with open(model_path, "rb") as f:
            data = pickle.load(f)
        self.vectorizer = data["vectorizer"]
        self.classifier = data["classifier"]
        self.intent_answers = data["intent_answers"]

    def get_answer(self, question: str) -> str:
        question = question.strip()
        if not question:
            return "Please type a question so I can help you."

        vec = self.vectorizer.transform([question])
        probs = self.classifier.predict_proba(vec)[0]
        best_idx = probs.argmax()
        best_intent = self.classifier.classes_[best_idx]
        confidence = probs[best_idx]

        if confidence < CONFIDENCE_THRESHOLD:
            return FALLBACK_ANSWER

        return self.intent_answers.get(best_intent, FALLBACK_ANSWER)


class ChatBubble(tk.Frame):
    """A single chat message bubble, aligned left (bot) or right (user)."""

    def __init__(self, master, text, is_user, wraplength=300):
        super().__init__(master, bg=COLOR_BG)

        bubble_bg = COLOR_USER_BUBBLE if is_user else COLOR_BOT_BUBBLE
        text_color = COLOR_USER_TEXT if is_user else COLOR_BOT_TEXT
        anchor_side = "e" if is_user else "w"

        container = tk.Frame(self, bg=COLOR_BG)
        container.pack(fill="x", pady=4, padx=10)

        bubble = tk.Label(
            container,
            text=text,
            bg=bubble_bg,
            fg=text_color,
            font=("Segoe UI", 10),
            wraplength=wraplength,
            justify="left",
            padx=12,
            pady=8,
        )

        if is_user:
            bubble.pack(side="right")
        else:
            avatar = tk.Label(
                container, text="\U0001F916", bg=COLOR_BG, font=("Segoe UI Emoji", 14)
            )
            avatar.pack(side="left", padx=(0, 6), anchor="n")
            bubble.pack(side="left")

        container.pack_configure(anchor=anchor_side)


class CollegeFAQChatbotApp:
    def __init__(self, root):
        self.root = root
        self.root.title("College FAQ Chatbot")
        self.root.geometry("520x680")
        self.root.minsize(420, 560)
        self.root.configure(bg=COLOR_BG)

        try:
            self.brain = FAQBrain(MODEL_FILE)
            self.model_error = None
        except FileNotFoundError as e:
            self.brain = None
            self.model_error = str(e)

        self._build_sidebar()
        self._build_header()
        self._build_chat_area()
        self._build_input_bar()

        self._show_bot_message("Hello! I am your college assistant.")
        self._show_bot_message("Ask me anything about the college.")

        if self.model_error:
            self._show_bot_message(
                "(Model not found yet. Run 'python trainmodel.py' once, "
                "then restart this app.)"
            )

    # ---------------- UI building blocks ----------------

    def _build_sidebar(self):
        sidebar = tk.Frame(self.root, bg=COLOR_SIDEBAR, width=48)
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)

        home_btn = tk.Label(
            sidebar, text="\U0001F3E0", bg=COLOR_SIDEBAR, fg="white",
            font=("Segoe UI Emoji", 16)
        )
        home_btn.pack(pady=(16, 10))

        chat_btn = tk.Label(
            sidebar, text="\U0001F4AC", bg=COLOR_SIDEBAR_ACTIVE, fg="white",
            font=("Segoe UI Emoji", 16), width=3, height=1
        )
        chat_btn.pack(pady=6)

    def _build_header(self):
        header = tk.Frame(self.root, bg=COLOR_HEADER, height=70)
        header.pack(side="top", fill="x")
        header.pack_propagate(False)

        avatar = tk.Label(
            header, text="\U0001F916", bg=COLOR_HEADER_SUB, fg="white",
            font=("Segoe UI Emoji", 20), width=2, height=1
        )
        avatar.pack(side="left", padx=(16, 10), pady=14)

        title = tk.Label(
            header, text="College FAQ Chatbot", bg=COLOR_HEADER, fg="white",
            font=("Segoe UI", 14, "bold")
        )
        title.pack(side="left", pady=14)

    def _build_chat_area(self):
        outer = tk.Frame(self.root, bg=COLOR_BG)
        outer.pack(side="top", fill="both", expand=True)

        self.canvas = tk.Canvas(outer, bg=COLOR_BG, highlightthickness=0)
        scrollbar = tk.Scrollbar(outer, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=scrollbar.set)

        scrollbar.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)

        self.messages_frame = tk.Frame(self.canvas, bg=COLOR_BG)
        self.canvas_window = self.canvas.create_window(
            (0, 0), window=self.messages_frame, anchor="nw"
        )

        self.messages_frame.bind(
            "<Configure>",
            lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")),
        )
        self.canvas.bind(
            "<Configure>",
            lambda e: self.canvas.itemconfig(self.canvas_window, width=e.width),
        )
        # Mouse wheel scrolling
        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)

    def _build_input_bar(self):
        bar = tk.Frame(self.root, bg=COLOR_BG, height=60)
        bar.pack(side="bottom", fill="x", padx=10, pady=10)

        entry_font = tkfont.Font(family="Segoe UI", size=10)
        self.entry = tk.Entry(
            bar, font=entry_font, bg=COLOR_INPUT_BG, relief="flat",
            highlightthickness=1, highlightbackground="#cfd3ec",
            highlightcolor="#2a3fbf",
        )
        self.entry.insert(0, "")
        self.entry.pack(side="left", fill="x", expand=True, ipady=8, padx=(0, 8))
        self.entry.bind("<Return>", lambda e: self._on_send())
        self.entry.focus_set()

        self.send_btn = tk.Label(
            bar, text="Send", bg=COLOR_SEND_BTN, fg="white",
            font=("Segoe UI", 10, "bold"), padx=18, pady=8, cursor="hand2"
        )
        self.send_btn.pack(side="right")
        self.send_btn.bind("<Button-1>", lambda e: self._on_send())
        self.send_btn.bind("<Enter>", lambda e: self.send_btn.configure(bg=COLOR_SEND_BTN_HOVER))
        self.send_btn.bind("<Leave>", lambda e: self.send_btn.configure(bg=COLOR_SEND_BTN))

    # ---------------- Behaviour ----------------

    def _on_mousewheel(self, event):
        self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def _show_bot_message(self, text):
        bubble = ChatBubble(self.messages_frame, text, is_user=False)
        bubble.pack(fill="x")
        self._scroll_to_bottom()

    def _show_user_message(self, text):
        bubble = ChatBubble(self.messages_frame, text, is_user=True)
        bubble.pack(fill="x")
        self._scroll_to_bottom()

    def _scroll_to_bottom(self):
        self.root.update_idletasks()
        self.canvas.yview_moveto(1.0)

    def _on_send(self):
        question = self.entry.get().strip()
        if not question:
            return
        self.entry.delete(0, tk.END)
        self._show_user_message(question)

        if self.brain is None:
            self._show_bot_message(
                "Model not loaded. Please run 'python trainmodel.py' first."
            )
            return

        answer = self.brain.get_answer(question)
        self.root.after(150, lambda: self._show_bot_message(answer))


def main():
    root = tk.Tk()
    CollegeFAQChatbotApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
