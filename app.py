from flask import Flask, request, jsonify, send_from_directory
import anthropic
import json
import os
import re
from datetime import datetime

# ─────────────────────────────────────────────
#  TASKBLAST v3  —  Pre-deployment build
#
#  Upgrades from v2:
#  - Single API call (was two) — faster + cheaper
#  - Persistent checkboxes — survive page refresh
#  - Deployment-ready — reads API key from environment
#
#  LOCAL:  python app.py → http://localhost:5000
#  DEPLOY: set ANTHROPIC_API_KEY in host environment
# ─────────────────────────────────────────────

app = Flask(__name__, static_folder=".")
TASKS_FILE = "tasks.json"


# ── Helpers ───────────────────────────────────

def load_data():
    if not os.path.exists(TASKS_FILE):
        return []
    try:
        with open(TASKS_FILE, "r") as f:
            return json.load(f)
    except Exception:
        return []


def save_data(data):
    with open(TASKS_FILE, "w") as f:
        json.dump(data, f, indent=2)


def parse_json_from_response(text):
    """
    Safely extract JSON from Claude's response.
    Handles markdown code fences, leading/trailing text.
    """
    text = re.sub(r"```json\s*", "", text)
    text = re.sub(r"```\s*", "", text)
    text = text.strip()

    # Direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Find first [ ... ] block
    start = text.find("[")
    end = text.rfind("]") + 1
    if start != -1 and end > start:
        try:
            return json.loads(text[start:end])
        except json.JSONDecodeError:
            pass

    raise ValueError(f"Could not parse JSON from response: {text[:200]}")


# ── Routes ────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory(".", "index.html")


@app.route("/extract", methods=["POST"])
def extract():
    data = request.get_json()
    paragraph = data.get("paragraph", "").strip()

    if not paragraph:
        return jsonify({"error": "No paragraph provided"}), 400

    # Read API key from environment — never hardcode
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return jsonify({"error": "ANTHROPIC_API_KEY not set on server."}), 500

    client = anthropic.Anthropic(api_key=api_key)

    # ── Single API call — extracts tasks AND next actions together ──
    # v2 made two separate calls. This does both in one, saving time and cost.
    try:
        response = client.messages.create(
            model="claude-opus-4-5",
            max_tokens=2048,
            system="""You are a task intelligence engine.

Read the user's paragraph and return ONLY a valid JSON array. No explanation, no markdown, no code fences.

For each task found, return this exact structure:
[
  {
    "task": "Clear actionable task starting with a verb",
    "priority": "high|medium|low",
    "category": "COMMS|ADMIN|TECH|MEETING|FINANCE|PERSONAL",
    "deadline": "specific deadline string or null",
    "owner": "person responsible or null",
    "next_action": "One specific, concrete first step to start this task"
  }
]

Priority rules:
- high: urgent, financial, production issues, or imminent deadline
- medium: important but not urgent
- low: no deadline, nice-to-do

Next action rules:
- Must be ONE specific action (not vague like "start working on it")
- Should name a real tool, website, or person where possible
- Example: "Open council website and search pay parking fine" not "Handle the fine"

If the paragraph contains no real tasks, return an empty array: []

Return ONLY the JSON array. Nothing else.""",
            messages=[
                {
                    "role": "user",
                    "content": f"Extract tasks and next actions from this:\n\n{paragraph}"
                }
            ]
        )

        raw = response.content[0].text
        tasks = parse_json_from_response(raw)

    except ValueError as e:
        return jsonify({"error": f"Could not parse Claude's response. Try again. ({str(e)[:80]})"}), 500
    except anthropic.AuthenticationError:
        return jsonify({"error": "Invalid API key."}), 401
    except anthropic.RateLimitError:
        return jsonify({"error": "Rate limit hit. Wait a moment and try again."}), 429
    except Exception as e:
        return jsonify({"error": f"Unexpected error: {str(e)[:120]}"}), 500

    # ── Sort by priority ──
    order = {"high": 0, "medium": 1, "low": 2}
    tasks.sort(key=lambda t: order.get(t.get("priority", "low"), 2))

    # ── Add completion state (default unchecked) ──
    for task in tasks:
        task["completed"] = False

    # ── Persist session ──
    session = {
        "id": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "source": paragraph,
        "extracted_at": datetime.now().isoformat(),
        "tasks": tasks
    }

    all_sessions = load_data()
    all_sessions.append(session)
    save_data(all_sessions)

    return jsonify({
        "tasks": tasks,
        "session_id": session["id"]
    })


@app.route("/complete", methods=["POST"])
def complete():
    """
    Persist a checkbox toggle to disk.
    Called when user ticks/unticks a task in the UI.
    Body: { session_id, task_index, completed }
    """
    data = request.get_json()
    session_id = data.get("session_id")
    task_index = data.get("task_index")
    completed = data.get("completed", False)

    all_sessions = load_data()

    for session in all_sessions:
        if session["id"] == session_id:
            if 0 <= task_index < len(session["tasks"]):
                session["tasks"][task_index]["completed"] = completed
                break

    save_data(all_sessions)
    return jsonify({"saved": True})


@app.route("/history", methods=["GET"])
def history():
    return jsonify(load_data())


@app.route("/history", methods=["DELETE"])
def clear_history():
    save_data([])
    return jsonify({"cleared": True})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_ENV") != "production"
    print("\n" + "═" * 45)
    print("  TaskBlast v3")
    print(f"  Running on http://localhost:{port}")
    print("═" * 45 + "\n")
    app.run(debug=debug, host="0.0.0.0", port=port)
