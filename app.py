"""
Chat Safety: Unwanted Advances & Harassment Detector
------------------------------------------------------
A Trust & Safety style text classifier for chat platforms.

Data-science approach:
  - TF-IDF + Logistic Regression classifies each message into:
        safe / unwanted_advance / harassment_persistent
  - Rule-based signal detectors flag specific patterns (photo
    requests, appearance comments, coercive language)
  - A conversation-level analyzer tracks escalation: it flags when
    advances continue *after* the other person signaled rejection
    (e.g. "no", "stop", "not interested") — a key severity signal
    that a single-message classifier alone would miss.

This is a moderation / chat-safety tool. Training examples are kept
suggestive-but-non-graphic, at the same level real moderation
datasets use — there is no explicit sexual content here.

Run locally with:
    streamlit run app.py
"""

import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

st.set_page_config(page_title="Chat Safety Detector", page_icon="🛡️", layout="wide")

# ------------------------------------------------------------------
# THEME
# ------------------------------------------------------------------

st.markdown("""
<style>
    .app-header {
        background: linear-gradient(90deg, #3d1a1a 0%, #5c2323 60%, #7a2f2f 100%);
        padding: 20px 26px; border-radius: 14px; margin-bottom: 18px;
        border: 1px solid rgba(255,255,255,0.08);
    }
    .app-header h1 { color: #f5f5f0; margin: 0; font-size: 28px; }
    .app-header p { color: #e8d0d0; margin: 4px 0 0 0; font-size: 14px; }
    .badge {
        display: inline-block; padding: 3px 12px; border-radius: 999px;
        font-size: 12px; font-weight: 700;
    }
    .badge-safe { background: #14361f; color: #6fd18a; }
    .badge-advance { background: #3d3410; color: #e8c15a; }
    .badge-harassment { background: #3d1414; color: #f08080; }
    .msg-bubble {
        background: #161b22; border: 1px solid #2a2f3a; border-radius: 10px;
        padding: 10px 14px; margin-bottom: 8px;
    }
    .signal-tag {
        display: inline-block; background: #2a2f3a; color: #cdd5e0;
        padding: 1px 8px; border-radius: 6px; font-size: 11px; margin-right: 4px;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="app-header">
  <h1>🛡️ Chat Safety: Unwanted Advances &amp; Harassment Detector</h1>
  <p>NLP-based classifier for flagging unwanted sexual advances and escalating harassment in chat messages.</p>
</div>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------
# TRAINING DATA (suggestive-but-non-graphic, moderation-dataset style)
# ------------------------------------------------------------------

CLASS_EXAMPLES = {
    "safe": [
        "hey, are we still on for the meeting tomorrow",
        "thanks for helping me out earlier, really appreciate it",
        "did you watch the game last night",
        "can you send me the report by end of day",
        "happy birthday! hope you have a great one",
        "let's grab coffee and talk about the project",
        "nice job on the presentation today",
        "what time does the store close",
        "i'm running a bit late, be there in 10",
        "can we reschedule our call to friday",
        "good morning, hope you slept well",
        "great seeing you at the party last night",
        "let me know if you need anything for the trip",
        "congrats on the promotion, well deserved",
        "are you free to chat about the budget",
        "i really enjoyed our conversation earlier",
        "see you at the office tomorrow",
        "thanks for the birthday wishes",
        "how was your weekend",
        "let's catch up soon, it's been a while",
        "no worries, take your time with the reply",
        "sounds good, talk soon",
        "sure, i'm not interested but thanks for asking",
        "i'd rather keep things professional, hope that's okay",
    ],
    "unwanted_advance": [
        "you looked really hot in that photo you posted",
        "i can't stop thinking about your body",
        "send me a picture of yourself, i want to see more",
        "you should wear something more revealing next time",
        "what are you wearing right now",
        "i bet you look amazing without that jacket",
        "we should meet up tonight, just the two of us ;)",
        "you have such a sexy smile, i think about it a lot",
        "i've been imagining what you look like undressed",
        "can you send me a private picture, just for me",
        "i think you and i would be great in bed together",
        "you're so attractive it's distracting me at work",
        "let's skip the small talk, are you into me or not",
        "i noticed how good your body looks in that dress",
        "you should come over, i promise it'll be worth it",
        "i keep thinking about kissing you",
        "how about we get a hotel room this weekend",
        "you'd look even better with less clothes on",
        "i want to know what you look like in private",
        "message me something a little more intimate",
    ],
    "harassment_persistent": [
        "i already said no, why do you keep messaging me",
        "you're being so cold, just give me a chance",
        "stop ignoring me, i know you saw my message",
        "why won't you just answer, i'm not going away",
        "you're going to regret blowing me off like this",
        "i've messaged you five times, answer me now",
        "don't be such a tease, just talk to me",
        "everyone else would be flattered, what's your problem",
        "i said please stop and you keep messaging anyway",
        "you owe me a response after all i've done for you",
        "i'm not leaving you alone until you reply",
        "quit playing hard to get and just say yes",
        "you can't just ignore me forever, i'll keep trying",
        "fine, be that way, but i'm not done with you",
        "i know where you work, i could just show up",
        "why are you acting so uptight, relax a little",
        "i told you already i'm interested, stop rejecting me",
        "you're overreacting, i was just being nice",
        "i'll keep asking until you finally say yes",
        "don't you dare block me, we're not finished talking",
    ],
}


@st.cache_resource
def train_classifier(n_augment=2, seed=42):
    rng = np.random.RandomState(seed)
    fillers_prefix = ["", "hey, ", "so, ", "listen, ", "lol ", "omg "]
    texts, labels = [], []
    for label, examples in CLASS_EXAMPLES.items():
        for ex in examples:
            texts.append(ex)
            labels.append(label)
            for _ in range(n_augment):
                prefix = rng.choice(fillers_prefix)
                texts.append((prefix + ex).strip())
                labels.append(label)

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    X = vectorizer.fit_transform(texts)
    clf = LogisticRegression(max_iter=1000, class_weight="balanced", C=4.0)
    clf.fit(X, labels)
    return vectorizer, clf


vectorizer, clf = train_classifier()

# ------------------------------------------------------------------
# RULE-BASED SIGNAL DETECTORS
# ------------------------------------------------------------------

PHOTO_REQUEST_PATTERNS = [r"\bpic\b", r"\bpics\b", r"\bphoto\b", r"\bphotos\b",
                            r"\bselfie\b", r"send.*pic", r"show.*yourself"]
APPEARANCE_PATTERNS = [r"\bhot\b", r"\bsexy\b", r"\bbody\b", r"\bbeautiful\b",
                         r"\battractive\b", r"undress", r"\bnaked\b", r"\bswimsuit\b"]
COERCIVE_PATTERNS = [r"stop ignoring", r"why won't you", r"you owe me", r"don't be such a",
                       r"\bregret\b", r"i'm not (going away|leaving)", r"i know where you",
                       r"quit playing hard to get", r"until you (finally )?say yes",
                       r"i said please stop", r"not (done|finished) with you", r"i'll keep (asking|trying)"]
REJECTION_SIGNALS = [r"\bno\b", r"\bstop\b", r"not interested", r"leave me alone",
                       r"please don't", r"i'd rather not", r"not okay", r"back off"]


def check_patterns(text, patterns):
    text_lower = text.lower()
    return any(re.search(p, text_lower) for p in patterns)


def analyze_signals(text):
    return {
        "Requests photo": check_patterns(text, PHOTO_REQUEST_PATTERNS),
        "Appearance comment": check_patterns(text, APPEARANCE_PATTERNS),
        "Coercive language": check_patterns(text, COERCIVE_PATTERNS),
    }


def is_rejection(text):
    return check_patterns(text, REJECTION_SIGNALS)


def classify_message(text):
    X = vectorizer.transform([text])
    probs = clf.predict_proba(X)[0]
    classes = clf.classes_
    best_idx = np.argmax(probs)
    return classes[best_idx], probs[best_idx], dict(zip(classes, probs))


LABEL_DISPLAY = {
    "safe": ("Safe", "badge-safe"),
    "unwanted_advance": ("Unwanted advance", "badge-advance"),
    "harassment_persistent": ("Persistent harassment", "badge-harassment"),
}


def badge_html(label):
    text, cls = LABEL_DISPLAY.get(label, (label, "badge-safe"))
    return f'<span class="badge {cls}">{text}</span>'


# ------------------------------------------------------------------
# SIDEBAR
# ------------------------------------------------------------------

st.sidebar.title("🛡️ Navigation")
page = st.sidebar.radio("Go to", ["Single Message Check", "Conversation Analyzer", "Model Info"])

st.sidebar.markdown("---")
st.sidebar.caption(
    "This is a pattern-recognition safety tool, not a legal or clinical judgment. "
    "Training data is synthetic and intentionally non-graphic. Always use human "
    "review for real moderation decisions."
)

# ------------------------------------------------------------------
# PAGE: SINGLE MESSAGE CHECK
# ------------------------------------------------------------------

if page == "Single Message Check":
    st.title("Single Message Check")
    st.write("Paste a message to classify it and see which safety signals it triggers.")

    default_text = "you looked really hot in that photo, send me more"
    text = st.text_area("Message", value=default_text, height=100)

    if st.button("Analyze message") and text.strip():
        label, confidence, all_probs = classify_message(text)
        signals = analyze_signals(text)

        c1, c2 = st.columns([1, 1])
        with c1:
            st.subheader("Classification")
            st.markdown(badge_html(label), unsafe_allow_html=True)
            st.metric("Confidence", f"{confidence*100:.1f}%")

            st.write("**Class probabilities:**")
            prob_df = pd.DataFrame({
                "Class": [LABEL_DISPLAY[k][0] for k in all_probs.keys()],
                "Probability": list(all_probs.values())
            }).sort_values("Probability", ascending=False)
            fig, ax = plt.subplots(figsize=(5, 2.5))
            ax.barh(prob_df["Class"], prob_df["Probability"], color="#7a2f2f")
            ax.set_xlim(0, 1)
            st.pyplot(fig)

        with c2:
            st.subheader("Rule-based signals")
            active_signals = [k for k, v in signals.items() if v]
            if active_signals:
                for s in active_signals:
                    st.markdown(f'<span class="signal-tag">⚠️ {s}</span>', unsafe_allow_html=True)
            else:
                st.write("No specific rule-based signals triggered.")

            st.write("")
            if label == "safe":
                st.success("No action needed.")
            elif label == "unwanted_advance":
                st.warning("Consider flagging for review — unsolicited sexual/romantic content.")
            else:
                st.error("High priority — persistent harassment pattern detected. Recommend escalation.")

# ------------------------------------------------------------------
# PAGE: CONVERSATION ANALYZER
# ------------------------------------------------------------------

elif page == "Conversation Analyzer":
    st.title("Conversation Analyzer")
    st.write(
        "Paste a conversation, one message per line, in the format `Sender: message`. "
        "This detects escalation — specifically, advances or pressure that continue "
        "**after** the other person signals rejection (a key severity signal)."
    )

    default_convo = """Alex: hey, how's your day going
Jordan: pretty good, just busy with work
Alex: you looked really hot in that photo you posted
Jordan: i'd rather keep things professional, please don't say that
Alex: come on, don't be so uptight, i was just being nice
Alex: send me a picture, i want to see more
Jordan: no, stop messaging me like this
Alex: i'm not going away until you reply properly"""

    convo_text = st.text_area("Conversation", value=default_convo, height=220)

    if st.button("Analyze conversation") and convo_text.strip():
        lines = [l for l in convo_text.strip().split("\n") if l.strip()]
        parsed = []
        for line in lines:
            if ":" in line:
                sender, msg = line.split(":", 1)
                parsed.append((sender.strip(), msg.strip()))
            else:
                parsed.append(("Unknown", line.strip()))

        results = []
        rejection_seen_by_recipient = {}
        escalation_flags = []

        for i, (sender, msg) in enumerate(parsed):
            label, confidence, _ = classify_message(msg)
            signals = analyze_signals(msg)
            rejected = is_rejection(msg)

            # Track whether THIS sender has previously received a rejection
            # from anyone else in the conversation (i.e. someone told them "no"/"stop")
            escalates_after_rejection = False
            if label in ("unwanted_advance", "harassment_persistent"):
                if rejection_seen_by_recipient.get(sender, False):
                    escalates_after_rejection = True
                    escalation_flags.append(i)

            if rejected:
                # everyone else in the conversation should now be considered "on notice"
                for other_sender in set(s for s, _ in parsed) - {sender}:
                    rejection_seen_by_recipient[other_sender] = True

            results.append({
                "idx": i, "sender": sender, "message": msg, "label": label,
                "confidence": confidence, "signals": signals,
                "escalates_after_rejection": escalates_after_rejection
            })

        st.subheader("Message-by-message breakdown")
        for r in results:
            border_color = "#f08080" if r["escalates_after_rejection"] else "#2a2f3a"
            st.markdown(f"""
            <div class="msg-bubble" style="border-color:{border_color};">
              <b>{r['sender']}:</b> {r['message']}<br>
              {badge_html(r['label'])}
              {'<span class="signal-tag">⚠️ continued after rejection</span>' if r['escalates_after_rejection'] else ''}
            </div>
            """, unsafe_allow_html=True)

        st.subheader("Summary")
        n_unwanted = sum(1 for r in results if r["label"] == "unwanted_advance")
        n_harass = sum(1 for r in results if r["label"] == "harassment_persistent")
        n_escalations = sum(1 for r in results if r["escalates_after_rejection"])

        c1, c2, c3 = st.columns(3)
        c1.metric("Unwanted advance messages", n_unwanted)
        c2.metric("Persistent harassment messages", n_harass)
        c3.metric("Messages continuing after rejection", n_escalations)

        if n_escalations > 0:
            st.error(
                f"⚠️ Escalation detected: {n_escalations} message(s) pushed further "
                "after a clear rejection signal was given. This is a strong indicator "
                "of harassment and should be prioritized for review."
            )
        elif n_unwanted > 0:
            st.warning("Unwanted advances detected, but no clear escalation after rejection yet.")
        else:
            st.success("No harassment patterns detected in this conversation.")

        # Timeline chart
        st.subheader("Conversation timeline")
        label_to_y = {"safe": 0, "unwanted_advance": 1, "harassment_persistent": 2}
        fig, ax = plt.subplots(figsize=(9, 3))
        colors = {"safe": "#6fd18a", "unwanted_advance": "#e8c15a", "harassment_persistent": "#f08080"}
        for r in results:
            ax.scatter(r["idx"], label_to_y[r["label"]], color=colors[r["label"]], s=100,
                       edgecolors="#f08080" if r["escalates_after_rejection"] else "none", linewidths=2)
        ax.set_yticks([0, 1, 2])
        ax.set_yticklabels(["Safe", "Unwanted advance", "Harassment"])
        ax.set_xlabel("Message #")
        ax.set_xticks(range(len(results)))
        st.pyplot(fig)

# ------------------------------------------------------------------
# PAGE: MODEL INFO
# ------------------------------------------------------------------

elif page == "Model Info":
    st.title("Model Info & Methodology")

    st.markdown("""
    **Approach:** TF-IDF (word + bigram features) + Logistic Regression, trained on
    labeled example messages across three classes:

    - **Safe** — normal conversation
    - **Unwanted advance** — unsolicited sexual/romantic comments, requests for
      photos, appearance-focused remarks without reciprocation
    - **Harassment (persistent)** — continuing to push after being told no,
      guilt-tripping, coercive or threatening language

    **Rule-based signals** run alongside the ML classifier to catch specific
    patterns regardless of overall message phrasing:
    - Requests for photos/pictures
    - Unsolicited appearance/body comments
    - Coercive language (guilt-tripping, refusing to accept "no")

    **Conversation-level escalation detection** is the most important layer for
    real harassment detection: a single inappropriate message is concerning, but
    **the same behavior continuing after an explicit rejection** ("no", "stop",
    "not interested") is a much stronger and more actionable signal. The
    Conversation Analyzer tracks this across the whole thread.
    """)

    st.subheader("Training data size")
    counts = {k: len(v) for k, v in CLASS_EXAMPLES.items()}
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.bar([LABEL_DISPLAY[k][0] for k in counts], counts.values(), color="#7a2f2f")
    ax.set_ylabel("Base examples (before augmentation)")
    st.pyplot(fig)

    st.warning(
        "This is a demonstration/prototype built on a small synthetic dataset. "
        "A production moderation system would need a much larger, professionally "
        "reviewed and continuously updated dataset, human-in-the-loop review for "
        "flagged content, appeals processes, and legal/policy guidance — this tool "
        "is a starting point for the ML architecture, not a deployable moderation "
        "system on its own."
    )
