"""Web interface: python app.py, then open http://127.0.0.1:5000"""

from io import BytesIO

from flask import Flask, Response, render_template, request, send_file

from keyword_assistant import KeywordResearchAssistant

app = Flask(__name__)


def run(seed):
    assistant = KeywordResearchAssistant()
    assistant.research(seed)
    assistant.cluster()
    return assistant


@app.route("/", methods=["GET", "POST"])
def index():
    seed = request.form.get("seed", "").strip()[:80]
    competitors = request.form.get("competitors", "")[:5000]
    context = {"seed": seed, "competitors": competitors, "results": None, "error": None}
    if request.method == "POST":
        try:
            assistant = run(seed)
            context["results"] = assistant.keywords
            context["clusters"] = assistant.clusters
            if competitors.strip():
                context["gap"] = assistant.competitor_gap(competitors.splitlines())
        except ValueError as error:
            context["error"] = str(error)
    return render_template("index.html", **context)


@app.route("/export/<fmt>")
def export(fmt):
    try:
        df = run(request.args.get("seed", "")[:80]).to_dataframe()
    except ValueError as error:
        return str(error), 400
    if fmt == "csv":
        return Response(df.to_csv(index=False), mimetype="text/csv",
                        headers={"Content-Disposition": "attachment; filename=keywords.csv"})
    if fmt == "xlsx":
        buffer = BytesIO()
        df.to_excel(buffer, index=False)
        buffer.seek(0)
        return send_file(buffer, as_attachment=True, download_name="keywords.xlsx")
    return "Unknown format", 404


if __name__ == "__main__":
    app.run()
