from Model import recommend_top5_for_user
from flask import Flask, render_template, request, redirect, url_for, flash
# from recommender import recommend_topN_for_user

app = Flask(__name__)
# app.secret_key = "dev-secret-key"  # for flash messages; change for production

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        if not username:
            flash("Please enter a username.", "warning")
            return redirect(url_for("index"))
        # get top 5 recommendations
        try:
            recs = recommend_top5_for_user(username)
        except Exception as e:
            # handle errors from recommender gracefully
            flash(f"Error generating recommendations: {e}", "danger")
            return redirect(url_for("index"))
        return render_template("results.html", username=username, recommendations=recs)
    # GET
    return render_template("index.html")

@app.route("/health")
def health():
    return "OK", 200

if __name__ == "__main__":
    # debug=True for development; set to False in production
    app.run(host="127.0.0.1", port=5000, debug=True)