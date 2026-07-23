import os
import json
import traceback
from datetime import datetime

from dotenv import load_dotenv
load_dotenv()

from flask import Flask, render_template, request, jsonify, session
import pandas as pd
from groq import Groq

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", os.urandom(24).hex())

UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024

def get_groq_client():
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        return None
    return Groq(api_key=api_key)


def compute_metrics(df):
    total = len(df)
    columnas = list(df.columns)
    tipos = {col: str(dtype) for col, dtype in df.dtype.items()} if hasattr(df, 'dtype') else {col: str(df[col].dtype) for col in columnas}

    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

    numeric_stats = {}
    for col in numeric_cols:
        numeric_stats[col] = {
            "promedio": round(float(df[col].mean()), 2) if not df[col].isna().all() else None,
            "maximo": round(float(df[col].max()), 2) if not df[col].isna().all() else None,
            "minimo": round(float(df[col].min()), 2) if not df[col].isna().all() else None,
            "mediana": round(float(df[col].median()), 2) if not df[col].isna().all() else None,
            "suma": round(float(df[col].sum()), 2) if not df[col].isna().all() else None,
        }

    cat_stats = {}
    for col in cat_cols:
        cat_stats[col] = {
            "valores_unicos": int(df[col].nunique()),
            "valor_mas_frecuente": str(df[col].mode().iloc[0]) if not df[col].mode().empty else None,
            "frecuencia_top": int(df[col].value_counts().iloc[0]) if not df[col].empty else 0,
        }

    missing = {}
    for col in columnas:
        n_missing = int(df[col].isna().sum())
        if n_missing > 0:
            missing[col] = {
                "cantidad": n_missing,
                "porcentaje": round((n_missing / total) * 100, 2),
            }

    preview = df.head(15).fillna("N/A").to_dict("records")

    metrics = {
        "total_registros": total,
        "total_columnas": len(columnas),
        "columnas": columnas,
        "tipos": tipos,
        "numericas": numeric_stats,
        "categoricas": cat_stats,
        "valores_faltantes": missing,
        "preview": preview,
    }
    return metrics


def build_data_summary(df, metrics):
    sample = df.head(20).to_string(index=False)
    stats_text = json.dumps(metrics["numericas"], indent=2, ensure_ascii=False)
    cat_text = json.dumps(metrics["categoricas"], indent=2, ensure_ascii=False)
    missing_text = json.dumps(metrics["valores_faltantes"], indent=2, ensure_ascii=False) if metrics["valores_faltantes"] else "No hay valores faltantes."

    return f"""DATOS DEL ARCHIVO:
- Total de registros: {metrics['total_registros']}
- Total de columnas: {metrics['total_columnas']}
- Columnas: {', '.join(metrics['columnas'])}

ESTADÍSTICAS NUMÉRICAS:
{stats_text}

ESTADÍSTICAS CATEGÓRICAS:
{cat_text}

VALORES FALTANTES:
{missing_text}

MUESTRA DE LOS PRIMEROS 20 REGISTROS:
{sample}"""


PROMPT_ANALISIS = """Eres un experto analista de datos. Analiza la siguiente información y responde ÚNICAMENTE con un JSON válido (sin texto adicional, sin markdown, sin ```) con esta estructura exacta:

{{
  "analisis_informacion": {{
    "titulo": "Análisis de la Información",
    "descripcion": "Evaluación general de la calidad de los datos, completitud y estructura.",
    "puntos": ["punto1", "punto2", "punto3"]
  }},
  "kpis": {{
    "titulo": "KPIs Clave",
    "descripcion": "Métricas principales calculadas y su interpretación.",
    "puntos": ["punto1", "punto2", "punto3"]
  }},
  "tendencias": {{
    "titulo": "Tendencias y Patrones",
    "descripcion": "Patrones identificados, distribuciones y comportamientos relevantes.",
    "puntos": ["punto1", "punto2", "punto3"]
  }},
  "riesgos": {{
    "titulo": "Riesgos y Observaciones",
    "descripcion": "Posibles problemas, sesgos, falta de diversidad o datos atípicos.",
    "puntos": ["punto1", "punto2", "punto3"]
  }}
}}

DATOS:
{data_summary}"""


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/upload", methods=["POST"])
def upload_file():
    if "file" not in request.files:
        return jsonify({"error": "No se seleccionó ningún archivo."}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "El archivo no tiene nombre."}), 400

    ext = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if ext not in ("csv", "xlsx", "xls"):
        return jsonify({"error": "Formato no soportado. Use CSV o Excel (.xlsx/.xls)."}), 400

    filepath = os.path.join(app.config["UPLOAD_FOLDER"], f"{datetime.now().strftime('%Y%m%d%H%M%S')}_{file.filename}")
    file.save(filepath)

    try:
        if ext == "csv":
            df = pd.read_csv(filepath)
        else:
            df = pd.read_excel(filepath)

        metrics = compute_metrics(df)
        session["filepath"] = filepath

        return jsonify({
            "success": True,
            "filename": file.filename,
            "metrics": metrics,
        })
    except Exception as e:
        return jsonify({"error": f"Error al leer el archivo: {str(e)}"}), 400


@app.route("/api/analyze", methods=["POST"])
def analyze_data():
    filepath = session.get("filepath")
    if not filepath or not os.path.exists(filepath):
        return jsonify({"error": "No hay archivo cargado. Suba un archivo primero."}), 400

    client = get_groq_client()
    if not client:
        return jsonify({"error": "No se configuró la API Key de Groq. Configure GROQ_API_KEY en las variables de entorno."}), 500

    try:
        if filepath.endswith(".csv"):
            df = pd.read_csv(filepath)
        else:
            df = pd.read_excel(filepath)

        metrics = compute_metrics(df)
        data_summary = build_data_summary(df, metrics)
        prompt = PROMPT_ANALISIS.format(data_summary=data_summary)

        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": "Eres un analista de datos experto. Respondes ÚNICAMENTE con JSON válido."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            max_tokens=2000,
        )

        raw = response.choices[0].message.content.strip()

        if raw.startswith("```"):
            raw = raw.split("\n", 1)[1] if "\n" in raw else raw[3:]
            if raw.endswith("```"):
                raw = raw[:-3]
            raw = raw.strip()

        result = json.loads(raw)

        required_keys = ["analisis_informacion", "kpis", "tendencias", "riesgos"]
        for key in required_keys:
            if key not in result:
                result[key] = {"titulo": key.replace("_", " ").title(), "descripcion": "No disponible.", "puntos": ["Sin datos."]}

        return jsonify({"success": True, "analysis": result})

    except json.JSONDecodeError:
        return jsonify({"error": "La IA devolvió un formato inválido. Intente nuevamente."}), 500
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"Error al analizar: {str(e)}"}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)
