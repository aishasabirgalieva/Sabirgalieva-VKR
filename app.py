from __future__ import annotations

import base64
import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import pandas as pd
from flask import Flask, render_template, request, send_file, redirect, url_for

from analyzer import analyze_dataframe
from simulate_data import generate_corporate_activity

BASE_DIR = Path(__file__).resolve().parent
TMP_DIR = BASE_DIR / "tmp"
TMP_DIR.mkdir(exist_ok=True)

app = Flask(__name__, static_folder="static")
app.secret_key = "ueba-demo-secret-key"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#fafafa",
    "axes.edgecolor": "#d1d5db",
    "axes.grid": True,
    "grid.color": "#e5e7eb",
    "grid.linewidth": 0.6,
    "font.family": "sans-serif",
    "font.size": 11,
})


def fig_to_base64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=140)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    use_demo = request.form.get("use_demo") == "1"
    try:
        if use_demo:
            df = generate_corporate_activity(seed=42)
            filename = "demo_data.csv"
        else:
            upload = request.files.get("file")
            if not upload or upload.filename == "":
                raise ValueError("Не выбран CSV-файл. Загрузите файл или используйте демо-набор.")
            df = pd.read_csv(upload)
            filename = upload.filename

        result = analyze_dataframe(df)
        scored = result.scored.copy()

        # --- график: аномалии по дням ---
        by_day = scored.groupby(scored["timestamp"].dt.strftime("%Y-%m-%d"))["is_anomaly"].sum()
        fig, ax = plt.subplots(figsize=(9, 3.5))
        ax.fill_between(range(len(by_day)), by_day.values, alpha=0.18, color="#4f46e5")
        ax.plot(range(len(by_day)), by_day.values, marker="o", markersize=5,
                color="#4f46e5", linewidth=1.8)
        ax.set_xticks(range(len(by_day)))
        ax.set_xticklabels(by_day.index, rotation=55, fontsize=7.5, ha="right")
        ax.set_ylabel("Обнаружено аномалий")
        ax.set_title("Количество обнаруженных аномалий по дням", fontsize=13, fontweight="bold")
        ax.yaxis.set_major_locator(ticker.MaxNLocator(integer=True))
        fig.tight_layout()
        day_chart_b64 = fig_to_base64(fig)

        # --- график: причины срабатываний ---
        reasons = (scored[scored["is_anomaly"] == 1]["reason"]
                   .str.split(";").explode().str.strip())
        reason_counts = reasons.value_counts().head(6)
        fig, ax = plt.subplots(figsize=(8, 3.8))
        colors = ["#4f46e5", "#6366f1", "#818cf8", "#a5b4fc", "#c7d2fe", "#e0e7ff"]
        bars = ax.barh(reason_counts.index[::-1], reason_counts.values[::-1],
                       color=colors[:len(reason_counts)], edgecolor="white", linewidth=0.5)
        ax.set_xlabel("Срабатывания")
        ax.set_title("Частые причины срабатываний", fontsize=13, fontweight="bold")
        for bar in bars:
            w = bar.get_width()
            ax.text(w + 0.5, bar.get_y() + bar.get_height() / 2, str(int(w)),
                    va="center", fontsize=10, color="#374151")
        fig.tight_layout()
        reason_chart_b64 = fig_to_base64(fig)

        # --- график: сравнение метрик ---
        metrics_chart_b64 = None
        if result.metrics and result.metrics_base:
            fig, ax = plt.subplots(figsize=(7, 3.5))
            names = ["Precision", "Recall", "F1", "FPR"]
            base_vals = [result.metrics_base[n] for n in names]
            refined_vals = [result.metrics[n] for n in names]
            x = range(len(names))
            width = 0.33
            ax.bar([i - width / 2 for i in x], base_vals, width=width,
                   label="Базовая модель", color="#94a3b8", edgecolor="white")
            ax.bar([i + width / 2 for i in x], refined_vals, width=width,
                   label="После фильтрации FP", color="#4f46e5", edgecolor="white")
            ax.set_xticks(list(x))
            ax.set_xticklabels(names, fontsize=11)
            ax.set_ylim(0, 1.08)
            ax.legend(frameon=True, fancybox=True, shadow=False, fontsize=10)
            ax.set_title("Сравнение метрик до и после минимизации FP",
                         fontsize=13, fontweight="bold")
            for i, (b, r) in enumerate(zip(base_vals, refined_vals)):
                ax.text(i - width / 2, b + 0.02, f"{b:.3f}", ha="center", fontsize=8, color="#64748b")
                ax.text(i + width / 2, r + 0.02, f"{r:.3f}", ha="center", fontsize=8, color="#312e81")
            fig.tight_layout()
            metrics_chart_b64 = fig_to_base64(fig)

        # --- график: распределение risk_score ---
        fig, ax = plt.subplots(figsize=(7, 3.2))
        ax.hist(scored["risk_score"], bins=60, color="#c7d2fe", edgecolor="#818cf8", linewidth=0.4)
        ax.axvline(result.threshold, color="#dc2626", linewidth=1.5, linestyle="--",
                   label=f"Порог = {result.threshold:.4f}")
        ax.set_xlabel("Риск-скор")
        ax.set_ylabel("Число записей")
        ax.set_title("Распределение риск-скора", fontsize=13, fontweight="bold")
        ax.legend(fontsize=10)
        fig.tight_layout()
        risk_hist_b64 = fig_to_base64(fig)

        # --- график: доли по типам атак (если есть attack_type) ---
        attack_chart_b64 = None
        if "attack_type" in scored.columns:
            atk = scored[scored["label"] == 1].copy() if "label" in scored.columns else None
            if atk is not None and len(atk) > 0:
                total_by_type = atk.groupby("attack_type").size()
                detected = atk[atk["is_anomaly"] == 1].groupby("attack_type").size()
                recall_by_type = (detected / total_by_type).fillna(0).sort_values(ascending=True)
                fig, ax = plt.subplots(figsize=(6.5, 3.2))
                bar_colors = ["#4f46e5" if v >= 0.9 else "#f59e0b" if v >= 0.7 else "#ef4444"
                              for v in recall_by_type.values]
                bars = ax.barh(recall_by_type.index, recall_by_type.values * 100,
                               color=bar_colors, edgecolor="white")
                for bar in bars:
                    w = bar.get_width()
                    ax.text(w + 1, bar.get_y() + bar.get_height() / 2,
                            f"{w:.1f}%", va="center", fontsize=10)
                ax.set_xlim(0, 115)
                ax.set_xlabel("Доля выявления, %")
                ax.set_title("Выявление по типам сценариев", fontsize=13, fontweight="bold")
                fig.tight_layout()
                attack_chart_b64 = fig_to_base64(fig)

        # --- сохранение CSV-отчёта ---
        anomalies_path = TMP_DIR / "anomalies_report.csv"
        result.anomalies.to_csv(anomalies_path, index=False)

        # --- подготовка данных для таблицы ---
        anomaly_rows = []
        for _, row in result.anomalies.iterrows():
            ts = row["timestamp"]
            if hasattr(ts, "strftime"):
                ts = ts.strftime("%Y-%m-%d")
            anomaly_rows.append({
                "timestamp": ts,
                "user_id": row["user_id"],
                "department": row["department"],
                "risk_score": row["risk_score"],
                "reason": row["reason"],
            })

        return render_template(
            "index.html",
            filename=filename,
            summary=result.summary,
            metrics=result.metrics,
            metrics_base=result.metrics_base,
            anomalies=anomaly_rows,
            day_chart_b64=day_chart_b64,
            reason_chart_b64=reason_chart_b64,
            metrics_chart_b64=metrics_chart_b64,
            risk_hist_b64=risk_hist_b64,
            attack_chart_b64=attack_chart_b64,
        )
    except Exception as exc:
        return render_template("index.html", error=str(exc))


@app.route("/download/report", methods=["GET"])
def download_report():
    path = TMP_DIR / "anomalies_report.csv"
    if not path.exists():
        return redirect(url_for("index"))
    return send_file(path, as_attachment=True, download_name="anomalies_report.csv")


if __name__ == "__main__":
    app.run(debug=True)
