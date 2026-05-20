"""
===========================================================================
CE-AI-Ind Project: Retrieval-Based FAQ Chatbot
Domain   : Industrial Automation (PLC, Edge Computing, Modbus, AI, Networking)
Libraries: pandas, sentence-transformers, scikit-learn, numpy, nltk
===========================================================================
"""

import json
import logging
import os
import re
import string
import time
import warnings
from pathlib import Path

# Suppress noisy TensorFlow / Hugging Face startup logs before any deep imports
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent

_nltk_ready = False
_stop_words_cache: set[str] | None = None


def _ensure_nltk() -> None:
    global _nltk_ready
    if not _nltk_ready:
        import nltk
        nltk.download('stopwords', quiet=True)
        nltk.download('punkt', quiet=True)
        _nltk_ready = True


def _get_stop_words() -> set[str]:
    global _stop_words_cache
    if _stop_words_cache is None:
        _ensure_nltk()
        from nltk.corpus import stopwords
        _stop_words_cache = set(stopwords.words('english'))
    return _stop_words_cache


def _import_ml():
    """Lazy-load heavy ML libraries (torch, sentence-transformers)."""
    from sentence_transformers import SentenceTransformer
    from sklearn.metrics.pairwise import cosine_similarity
    return SentenceTransformer, cosine_similarity


def resolve_dataset_path(path: str) -> Path:
    """Resolve dataset path relative to this script's folder."""
    p = Path(path)
    return p if p.is_absolute() else SCRIPT_DIR / p


# region agent log
def _debug_log(location: str, message: str, data: dict | None = None, hypothesis_id: str = "") -> None:
    try:
        entry = {
            "sessionId": "f772c7",
            "timestamp": int(time.time() * 1000),
            "location": location,
            "message": message,
            "data": data or {},
            "hypothesisId": hypothesis_id,
        }
        with open(SCRIPT_DIR / "debug-f772c7.log", "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
    except OSError:
        pass
# endregion


def _suppress_gui_console() -> None:
    """Reduce HuggingFace / library noise in the terminal during GUI mode."""
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
    warnings.filterwarnings("ignore")
    for name in ("sentence_transformers", "transformers", "huggingface_hub", "torch", "tensorflow"):
        logging.getLogger(name).setLevel(logging.ERROR)

# ==========================================
# 1. DATASET GENERATION (50 QA Pairs)
# ==========================================
faq_data = {
    "Question": [
        # PLC & Hardware
        "What is a PLC?", "How do I connect a Boseng PLC?", "What voltage does a standard industrial relay use?",
        "Can a PLC directly control high-power loads?", "How do I wire an 8-channel relay module?",
        "What is the scan time of a PLC?", "How do I troubleshoot a red fault light on my PLC?",
        "What is ladder logic?", "Can I connect a PLC to a local network?", "How do I reset a PLC to factory settings?",
        # Edge Computing & Raspberry Pi
        "What is an edge device?", "How do I power a Raspberry Pi 4 for industrial use?",
        "Can a Raspberry Pi run machine learning models?", "How do I install minimalmodbus on a Raspberry Pi?",
        "What is the operating temperature of a Raspberry Pi 4?", "How do I run Docker containers on Raspberry Pi?",
        "Can I use a Raspberry Pi for 24/7 load management?", "What is the best OS for Raspberry Pi edge computing?",
        "How do I fix a Raspberry Pi under-voltage warning?", "How do I connect a PZEM sensor to a Pi?",
        # Modbus & Communication
        "What is the Modbus protocol?", "What is the difference between Modbus RTU and TCP?",
        "How do I read holding registers in Modbus?", "What is a Modbus slave ID?",
        "How do I fix a Modbus timeout error?", "What baud rate should I use for Modbus RTU?",
        "Can I use Python to communicate via Modbus?", "What is a parity bit in Modbus?",
        "How do I write to a Modbus coil?", "What cable is used for RS485 Modbus?",
        # AI & Load Management
        "What is a load management system?", "How can AI predict power outages?",
        "What is Q-learning used for in energy management?", "Can Random Forest predict hourly power consumption?",
        "What is fuzzy logic in automation?", "How do I optimize load shedding using historical data?",
        "What is the benefit of a two-layer IoT architecture?", "How frequently should a load management system poll data?",
        "What is an energy threshold?", "How do I handle missing sensor data in ML training?",
        # Networking & General IT
        "How do I configure a Huawei EG8145V5 router?", "What does a solid blue PON light mean?",
        "What is a Dynamic IP connection?", "How do I set up port forwarding for an edge device?",
        "What is the difference between Dynamic IP and PPPoE?", "How do I secure an industrial IoT network?",
        "What is n8n used for?", "How can I automate WhatsApp alerts for system faults?",
        "Why is my router dropping connection?", "How do I check the IP address of my headless Pi?"
    ],
    "Answer": [
        # PLC & Hardware
        "A Programmable Logic Controller (PLC) is an industrial digital computer adapted for manufacturing processes.",
        "Connect the Boseng PLC using its RS485 or Ethernet port depending on your network architecture.",
        "Standard industrial relays typically operate on 24V DC.",
        "No, PLCs use relays or contactors to switch high-power loads to avoid frying the internal circuits.",
        "Connect the VCC and GND to a power supply, and wire the IN pins to your controller's digital outputs.",
        "Scan time is the time it takes for the PLC to read inputs, execute the program, and update outputs.",
        "Check the diagnostic buffer in the programming software; it usually indicates a hardware or logic fault.",
        "Ladder logic is a programming language that represents a program by a graphical diagram based on relay circuits.",
        "Yes, modern PLCs have Ethernet ports to connect to local IT networks.",
        "You can usually perform a factory reset via the programming software or a physical hardware switch sequence.",
        # Edge Computing & Raspberry Pi
        "An edge device processes data closer to where it is generated rather than sending it to a centralized cloud.",
        "Use a high-quality 5V 3A USB-C power supply, or a DIN-rail industrial power supply with a step-down converter.",
        "Yes, using frameworks like TensorFlow Lite, a Raspberry Pi can run lightweight AI models for real-time inference.",
        "Run 'pip install minimalmodbus' in your terminal.",
        "The Pi 4 can safely operate between 0°C and 50°C, but active cooling is recommended under heavy loads.",
        "Install Docker engine via the official script, then use 'docker run' to deploy your containerized applications.",
        "Yes, but ensure you use a high-endurance SD card or boot from an SSD to prevent read/write failures.",
        "Raspberry Pi OS Lite (64-bit) is highly recommended for headless edge computing tasks.",
        "Replace the power supply with a reliable 15W+ adapter and use a thicker gauge USB-C cable.",
        "Connect the PZEM's TX/RX pins to a USB-to-TTL adapter, then plug it into the Raspberry Pi.",
        # Modbus & Communication
        "Modbus is a serial communication protocol used for transmitting information over serial lines between electronic devices.",
        "Modbus RTU uses serial communication (RS485/RS232), while Modbus TCP transmits data over Ethernet networks.",
        "Use function code 03 to read the contents of contiguous block of holding registers.",
        "A slave ID is a unique address (1-247) assigned to each device on a Modbus RTU network.",
        "Check wiring polarity (A/B lines), verify the baud rate, and ensure termination resistors are in place.",
        "9600 or 19200 bps are the most common baud rates for industrial Modbus RTU networks.",
        "Yes, libraries like minimalmodbus or pymodbus are excellent for Python-based Modbus communication.",
        "A parity bit is used for error checking to ensure data hasn't been corrupted during transmission.",
        "Use function code 05 to write a single coil, or function code 15 for multiple coils.",
        "Use a shielded twisted pair cable specifically rated for RS485 communication.",
        # AI & Load Management
        "It is a system designed to balance the supply of electricity on the network with the electrical load by regulating consumption.",
        "AI can analyze historical consumption data, weather patterns, and grid health to forecast when demand will exceed supply.",
        "Q-learning is a reinforcement learning algorithm that can learn optimal load switching strategies through trial and error.",
        "Yes, Random Forest regression is highly effective at forecasting hourly consumption based on time and environmental features.",
        "Fuzzy logic maps input values to degrees of truth, allowing control systems to make nuanced decisions rather than strict binary ones.",
        "Train an ML model on historical hourly consumption data to identify peak times and automatically trigger relays before overloads occur.",
        "A two-layer architecture separates low-level control (PLC) from high-level decision making and AI inference (Edge/Cloud).",
        "For real-time load management, polling every 1 to 5 seconds is standard, though AI models may aggregate this into hourly data.",
        "An energy threshold is a predefined power limit that, when exceeded, triggers automated load shedding protocols.",
        "Use interpolation techniques or forward-fill methods in Pandas to replace missing sensor readings before training.",
        # Networking & General IT
        "Access the default gateway IP in your browser, log in with admin credentials, and navigate to the WAN configuration tab.",
        "On a Huawei router, a solid blue PON light indicates a successful, stable fiber optic connection to the ISP.",
        "A Dynamic IP connection means your ISP automatically assigns your router an IP address via DHCP.",
        "Log into your router, find the NAT/Port Forwarding section, and route the desired external port to your device's internal IP.",
        "Dynamic IP uses DHCP for automatic assignment, whereas PPPoE requires a username and password to authenticate the connection.",
        "Change default passwords, disable unused ports, implement a firewall, and use VPNs for remote access.",
        "n8n is a workflow automation tool that can connect different APIs and services, useful for triggering alerts.",
        "You can use n8n or Python with the Twilio API to send automated WhatsApp messages when a system fault is detected.",
        "Check for physical cable damage, verify ISP stability, or check if the connection type (e.g., Dynamic IP) needs a DHCP lease renewal.",
        "Check your router's connected devices list, or use a network scanning tool like 'nmap' or 'arp -a'."
    ]
}

def save_faq_dataset(path: str = 'faq_dataset.csv', verbose: bool = True) -> None:
    """Build the FAQ DataFrame and persist it to CSV."""
    df = pd.DataFrame(faq_data)
    df.to_csv(path, index=False)
    if verbose:
        print(f"Dataset '{path}' generated successfully with {len(df)} pairs.")


# ==========================================
# 2. TEXT PREPROCESSING UTILITIES
# ==========================================

def preprocess_text(text: str) -> str:
    """
    Apply a multi-step NLP preprocessing pipeline to a raw text string.

    Steps performed (in order):
      1. Lowercase  — normalises character case so 'PLC' == 'plc'
      2. Punctuation removal — strips all punctuation characters
      3. Stopword removal   — removes common English function words
                              (e.g. 'the', 'is', 'a') that carry little
                              semantic signal for retrieval tasks

    Note on tokenisation:
      Full word tokenisation is intentionally delegated to the SentenceTransformer
      model (all-MiniLM-L6-v2), which uses a sub-word WordPiece tokeniser
      internally. Performing a separate heavy tokenisation step here would be
      redundant and could degrade embedding quality.

    Parameters
    ----------
    text : str
        Raw input string (user query or FAQ question).

    Returns
    -------
    str
        The preprocessed, cleaned string ready for embedding.
    """
    # Step 1: Lowercase — ensures 'Modbus' and 'modbus' map to the same token
    text = text.lower()

    # Step 2: Remove punctuation using str.translate for efficiency
    text = text.translate(str.maketrans('', '', string.punctuation))

    # Step 3: Remove English stopwords — split on whitespace, filter, rejoin
    tokens = text.split()
    tokens = [word for word in tokens if word not in _get_stop_words()]
    text = ' '.join(tokens)

    return text


# ==========================================
# 3. CHATBOT IMPLEMENTATION
# ==========================================

class FAQChatbot:
    """
    A retrieval-based FAQ chatbot powered by semantic sentence embeddings.

    Architecture overview:
      1. At construction time, the chatbot loads a CSV dataset, preprocesses
         every FAQ question, and precomputes dense vector embeddings using a
         pretrained SentenceTransformer model (all-MiniLM-L6-v2).
      2. At query time, the user's input is preprocessed and embedded, then
         compared against all stored question embeddings via cosine similarity.
      3. The question with the highest similarity score is returned together
         with its answer.  If the score falls below a configurable threshold,
         a fallback response is returned instead.

    Attributes
    ----------
    df               : pd.DataFrame  — the loaded FAQ dataset
    questions        : list[str]     — raw FAQ question strings
    answers          : list[str]     — corresponding answer strings
    model            : SentenceTransformer — embedding model
    question_embeddings : np.ndarray  — precomputed (N, 384) embedding matrix
    threshold        : float         — minimum cosine similarity to accept
    """

    def __init__(self, dataset_path: str, threshold: float = 0.5, verbose: bool = True):
        """
        Initialise the chatbot by loading data, the embedding model, and
        precomputing all FAQ question embeddings.

        Parameters
        ----------
        dataset_path : str
            Path to the CSV file containing 'Question' and 'Answer' columns.
        threshold : float, optional
            Cosine similarity cutoff below which the chatbot returns a fallback
            response.  Default is 0.5 (empirically tuned for this dataset).
        """
        # --- Load dataset from CSV -------------------------------------------
        self.df = pd.read_csv(dataset_path)
        self.questions = self.df['Question'].tolist()   # raw question strings
        self.answers   = self.df['Answer'].tolist()     # paired answer strings

        # --- Preprocess all FAQ questions ------------------------------------
        # Preprocessed versions are used for embedding so that query and FAQ
        # questions are compared in the same normalised representation space.
        self.preprocessed_questions = [
            preprocess_text(q) for q in self.questions
        ]

        # --- Load pretrained embedding model ---------------------------------
        # all-MiniLM-L6-v2 is a lightweight (22 M parameters) but highly
        # capable model, producing 384-dimensional sentence vectors.
        # It is optimised for semantic textual similarity tasks.
        SentenceTransformer, cosine_similarity = _import_ml()
        self._cosine_similarity = cosine_similarity

        if verbose:
            print("Loading embedding model (all-MiniLM-L6-v2)...")
        self.model = SentenceTransformer('all-MiniLM-L6-v2')

        # --- Precompute FAQ embeddings (done once at startup) ----------------
        # Encoding all N questions up-front avoids repeated inference at
        # query time, making each individual query very fast (< 5 ms).
        if verbose:
            print("Computing embeddings for FAQ dataset...")
        self.question_embeddings = self.model.encode(
            self.preprocessed_questions,
            show_progress_bar=False,  # suppress tqdm bar for clean output
            convert_to_numpy=True,
        )

        # --- Store similarity threshold --------------------------------------
        self.threshold = threshold
        if verbose:
            print(f"Chatbot ready. Confidence threshold = {self.threshold}\n")

    # -------------------------------------------------------------------------
    def get_response(self, user_query: str):
        """
        Retrieve the most semantically similar FAQ answer for a given query.

        Processing pipeline:
          1. Preprocess the raw user query (lowercase, remove punctuation,
             remove stopwords).
          2. Encode the preprocessed query into a 384-D embedding vector.
          3. Compute cosine similarity between the query vector and every
             precomputed FAQ question vector.
          4. Select the FAQ with the highest similarity score.
          5. Apply confidence threshold — return fallback if score is too low.

        Parameters
        ----------
        user_query : str
            The raw natural-language question entered by the user.

        Returns
        -------
        answer      : str   — the matched answer, or a fallback message
        score       : float — the highest cosine similarity score found
        matched_q   : str | None — the matched FAQ question, or None on fallback
        """
        # Step 1: Preprocess the user query using the same pipeline
        # applied to the FAQ questions at startup (ensures fair comparison)
        cleaned_query = preprocess_text(user_query)

        # Step 2: Encode the cleaned query into a dense embedding vector
        # Shape: (1, 384)
        query_embedding = self.model.encode([cleaned_query], convert_to_numpy=True)

        # Step 3: Compute cosine similarity between the query embedding and
        # every row of the precomputed FAQ embedding matrix.
        # cosine_similarity returns a (1, N) array; [0] gives a 1-D array of N scores.
        similarities = self._cosine_similarity(query_embedding, self.question_embeddings)[0]

        # Step 4: Identify the FAQ with the highest similarity score
        best_match_idx = int(np.argmax(similarities))  # index of best matching FAQ
        highest_score  = float(similarities[best_match_idx])

        # Step 5: Apply confidence threshold
        if highest_score < self.threshold:
            # Score is too low — the query is likely out-of-domain or too vague
            return "Sorry, I could not find a reliable answer.", highest_score, None
        else:
            # Return the matched answer, its score, and the original FAQ question
            return self.answers[best_match_idx], highest_score, self.questions[best_match_idx]


# ==========================================
# 4. GRAPHICAL USER INTERFACE
# ==========================================

def run_gui(dataset_path: str = 'faq_dataset.csv', threshold: float = 0.5) -> None:
    """
    Launch a separate window for interactive FAQ chat (no terminal output).
    Uses tkinter (included with Python on Windows).
    """
    import io
    import threading
    from contextlib import redirect_stderr, redirect_stdout

    import tkinter as tk
    from tkinter import messagebox, scrolledtext, ttk

    _suppress_gui_console()
    resolved_path = str(resolve_dataset_path(dataset_path))

    root = tk.Tk()
    # region agent log
    _debug_log(
        "run_gui:entry",
        "Tk window created",
        {"dataset": resolved_path, "exists": Path(resolved_path).is_file()},
        "H6",
    )
    # endregion
    root.title("CE-AI-Ind FAQ Chatbot — Industrial Automation")
    root.geometry("920x680")
    root.minsize(720, 520)
    root.configure(bg="#f4f7fb")

    header = tk.Frame(root, bg="#1a3a5c", height=56)
    header.pack(fill=tk.X)
    header.pack_propagate(False)
    tk.Label(
        header,
        text="Industrial Automation FAQ Assistant",
        font=("Segoe UI", 14, "bold"),
        fg="white",
        bg="#1a3a5c",
    ).pack(side=tk.LEFT, padx=16, pady=12)
    status_var = tk.StringVar(value="Starting... loading AI libraries (first run may take 1-2 min)")
    root.update_idletasks()
    status_lbl = tk.Label(
        header,
        textvariable=status_var,
        font=("Segoe UI", 9),
        fg="#b8d4f0",
        bg="#1a3a5c",
    )
    status_lbl.pack(side=tk.RIGHT, padx=16)

    main = tk.Frame(root, bg="#f4f7fb", padx=14, pady=10)
    main.pack(fill=tk.BOTH, expand=True)

    tk.Label(
        main,
        text="Conversation",
        font=("Segoe UI", 10, "bold"),
        bg="#f4f7fb",
        fg="#1a3a5c",
    ).pack(anchor=tk.W)

    chat_display = scrolledtext.ScrolledText(
        main,
        wrap=tk.WORD,
        font=("Segoe UI", 11),
        bg="white",
        fg="#1e2a35",
        relief=tk.FLAT,
        padx=12,
        pady=12,
        state=tk.DISABLED,
    )
    chat_display.pack(fill=tk.BOTH, expand=True, pady=(4, 10))
    chat_display.tag_configure("user", foreground="#2980b9", font=("Segoe UI", 11, "bold"))
    chat_display.tag_configure("bot", foreground="#1e2a35")
    chat_display.tag_configure("meta", foreground="#5a6a7a", font=("Segoe UI", 9))
    chat_display.tag_configure("fallback", foreground="#721c24")

    input_frame = tk.Frame(main, bg="#f4f7fb")
    input_frame.pack(fill=tk.X)

    tk.Label(
        input_frame,
        text="Your question:",
        font=("Segoe UI", 10),
        bg="#f4f7fb",
        fg="#1a3a5c",
    ).pack(anchor=tk.W)

    entry_row = tk.Frame(input_frame, bg="#f4f7fb")
    entry_row.pack(fill=tk.X, pady=(4, 0))

    query_entry = tk.Entry(
        entry_row,
        font=("Segoe UI", 12),
        relief=tk.SOLID,
        bd=1,
    )
    query_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=8, padx=(0, 8))

    chatbot_holder: list = [None]
    busy = {"value": False}

    def append_message(text: str, tag: str = "bot") -> None:
        chat_display.configure(state=tk.NORMAL)
        chat_display.insert(tk.END, text + "\n\n", tag)
        chat_display.configure(state=tk.DISABLED)
        chat_display.see(tk.END)

    def set_ready() -> None:
        # region agent log
        _debug_log("run_gui:ready", "Chatbot loaded; UI enabled", {}, "H3")
        # endregion
        status_var.set(f"Ready  ·  threshold = {threshold}")
        query_entry.configure(state=tk.NORMAL)
        ask_btn.configure(state=tk.NORMAL)
        query_entry.focus_set()
        root.lift()
        root.attributes("-topmost", True)
        root.after(400, lambda: root.attributes("-topmost", False))
        append_message(
            "Welcome! Ask any question about PLCs, Raspberry Pi, Modbus, "
            "load management, or industrial networking.\n"
            "Type your question below and press Ask or Enter.",
            "meta",
        )

    def show_response(query: str, answer: str, score: float, matched_q: str | None) -> None:
        if matched_q:
            append_message(f"Answer: {answer}", "bot")
            append_message(
                f"Matched FAQ: {matched_q}\nSimilarity score: {score:.4f}",
                "meta",
            )
        else:
            append_message(f"{answer}", "fallback")
            append_message(
                f"Similarity score: {score:.4f} (below threshold {threshold})",
                "meta",
            )
        busy["value"] = False
        status_var.set(f"Ready  ·  threshold = {threshold}")
        ask_btn.configure(state=tk.NORMAL)
        query_entry.configure(state=tk.NORMAL)
        query_entry.focus_set()

    def submit_query() -> None:
        if chatbot_holder[0] is None:
            messagebox.showinfo("Loading", "The chatbot is still loading. Please wait a moment.")
            return
        if busy["value"]:
            return

        query = query_entry.get().strip()
        if not query:
            return

        query_entry.delete(0, tk.END)
        append_message(f"You: {query}", "user")
        busy["value"] = True
        status_var.set("Thinking...")
        ask_btn.configure(state=tk.DISABLED)
        query_entry.configure(state=tk.DISABLED)
        # region agent log
        _debug_log("submit_query:start", "Query submitted", {"query_len": len(query)}, "H2")
        # endregion

        def worker() -> None:
            try:
                answer, score, matched_q = chatbot_holder[0].get_response(query)
                # region agent log
                _debug_log(
                    "submit_query:done",
                    "Query answered",
                    {"score": score, "matched": matched_q is not None},
                    "H2",
                )
                # endregion
                root.after(0, lambda: show_response(query, answer, score, matched_q))
            except Exception as exc:
                # region agent log
                _debug_log("submit_query:error", str(exc), {}, "H2")
                # endregion
                def on_err(e=exc) -> None:
                    busy["value"] = False
                    status_var.set(f"Ready  ·  threshold = {threshold}")
                    ask_btn.configure(state=tk.NORMAL)
                    query_entry.configure(state=tk.NORMAL)
                    messagebox.showerror("Error", f"Could not process your question:\n{e}")
                root.after(0, on_err)

        threading.Thread(target=worker, daemon=True).start()

    ask_btn = ttk.Button(entry_row, text="Ask", command=submit_query)
    ask_btn.pack(side=tk.RIGHT)
    query_entry.bind("<Return>", lambda _e: submit_query())
    query_entry.configure(state=tk.DISABLED)
    ask_btn.configure(state=tk.DISABLED)

    def load_chatbot() -> None:
        # region agent log
        _debug_log("load_chatbot:start", "Background model load", {"path": resolved_path}, "H3")
        # endregion
        try:
            root.after(0, lambda: status_var.set("Loading AI libraries..."))
            buf_out, buf_err = io.StringIO(), io.StringIO()
            with redirect_stdout(buf_out), redirect_stderr(buf_err):
                # region agent log
                _debug_log("load_chatbot:import_ml", "Importing sentence-transformers", {}, "H6")
                # endregion
                _import_ml()
                root.after(0, lambda: status_var.set("Loading embedding model..."))
                chatbot_holder[0] = FAQChatbot(resolved_path, threshold=threshold, verbose=False)
            # region agent log
            _debug_log(
                "load_chatbot:ok",
                "Model loaded",
                {"stderr_chars": len(buf_err.getvalue())},
                "H1",
            )
            # endregion
            root.after(0, set_ready)
        except Exception as exc:
            # region agent log
            _debug_log("load_chatbot:error", str(exc), {}, "H3")
            # endregion
            def on_load_error(e=exc) -> None:
                messagebox.showerror("Error", f"Failed to load chatbot:\n{e}")
            root.after(0, on_load_error)

    threading.Thread(target=load_chatbot, daemon=True).start()
    root.mainloop()
    # region agent log
    _debug_log("run_gui:exit", "GUI closed", {}, "H5")
    # endregion


# ==========================================
# 5. BATCH EVALUATION (optional, terminal)
# ==========================================

def run_evaluation(dataset_path: str = 'faq_dataset.csv', threshold: float = 0.5) -> None:
    """Run the 17-query evaluation suite in the terminal (--eval mode)."""
    chatbot = FAQChatbot(dataset_path, threshold=threshold, verbose=True)

    # -----------------------------------------------------------------------
    # Test query set — 17 queries across three difficulty categories:
    #   A) Direct / near-exact matches  (expected: high score, correct answer)
    #   B) Paraphrased / noisy / spelling errors  (expected: correct but lower)
    #   C) Out-of-domain / ambiguous  (expected: fallback triggered)
    # -----------------------------------------------------------------------
    test_queries = [
        # --- Category A: Successful / Direct matches -----------------------
        ("A", "What is a PLC?"),
        ("A", "How do I set up a Boseng PLC?"),
        ("A", "Can a Pi run ML models?"),
        ("A", "What's a solid blue PON light?"),
        ("A", "Difference between Dynamic IP and PPPoE?"),
        ("A", "How to do load shedding with historical data?"),
        ("A", "Explain Modbus protocol"),
        # --- Category B: Paraphrased / Incomplete / Spelling mistakes -------
        ("B", "How to wire 8 channel relay?"),
        ("B", "raspery pi temp limit"),          # Spelling error
        ("B", "modbus timeout fix"),
        ("B", "what is n8n"),
        ("B", "how to get whatsapp alerts"),
        ("B", "pzmm sensor connect"),            # Spelling error
        ("B", "industrial relay voltage"),
        # --- Category C: Ambiguous / Out-of-domain -------------------------
        ("C", "What is the weather today?"),
        ("C", "How do I bake a cake?"),
        ("C", "Tell me a joke"),
    ]

    print("=" * 70)
    print("           CHATBOT EVALUATION -- 17 TEST QUERIES")
    print("=" * 70)

    # Tracking variables for summary statistics
    total          = len(test_queries)
    answered       = 0    # queries that received a real answer (not fallback)
    fallbacks      = 0    # queries that triggered the fallback response
    scores_answered = []  # collect similarity scores of answered queries

    for category, query in test_queries:
        answer, score, matched_q = chatbot.get_response(query)

        # Print formatted result
        print(f"\n[Category {category}] Query : {query}")
        if matched_q:
            print(f"  Matched FAQ  : {matched_q}")
            print(f"  Score        : {score:.4f}")
            print(f"  Answer       : {answer}")
            answered += 1
            scores_answered.append(score)
        else:
            print(f"  Score        : {score:.4f}  [below threshold {chatbot.threshold}]")
            print(f"  Response     : {answer}")
            fallbacks += 1

    # -----------------------------------------------------------------------
    # Summary Statistics
    # -----------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("                    EVALUATION SUMMARY")
    print("=" * 70)
    print(f"  Total queries          : {total}")
    print(f"  Answered (score >= {chatbot.threshold}) : {answered}")
    print(f"  Fallback triggered     : {fallbacks}")
    if scores_answered:
        print(f"  Avg similarity (answered): {np.mean(scores_answered):.4f}")
        print(f"  Min similarity (answered): {np.min(scores_answered):.4f}")
        print(f"  Max similarity (answered): {np.max(scores_answered):.4f}")
    print("=" * 70)


# ==========================================
# 6. ENTRY POINT
# ==========================================

if __name__ == "__main__":
    import argparse
    import sys
    import traceback

    # region agent log
    _debug_log("main:entry", "Script started", {"argv": sys.argv}, "H6")
    # endregion

    parser = argparse.ArgumentParser(
        description="CE-AI-Ind retrieval-based FAQ chatbot for Industrial Automation."
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        help="Run 17-query batch evaluation in the terminal (default: GUI window).",
    )
    parser.add_argument(
        "--dataset",
        default="faq_dataset.csv",
        help="Path to FAQ CSV file (default: faq_dataset.csv).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Cosine similarity confidence threshold (default: 0.5).",
    )
    try:
        _suppress_gui_console()
        args = parser.parse_args()
        dataset_path = str(resolve_dataset_path(args.dataset))

        if args.eval:
            save_faq_dataset(dataset_path, verbose=True)
            run_evaluation(dataset_path, threshold=args.threshold)
        else:
            save_faq_dataset(dataset_path, verbose=False)
            # region agent log
            _debug_log("main:launch_gui", "Opening GUI", {"dataset": dataset_path}, "H6")
            # endregion
            run_gui(dataset_path, threshold=args.threshold)
    except Exception as exc:
        # region agent log
        _debug_log(
            "main:fatal",
            str(exc),
            {"type": type(exc).__name__, "trace": traceback.format_exc()[-500:]},
            "H6",
        )
        # endregion
        raise