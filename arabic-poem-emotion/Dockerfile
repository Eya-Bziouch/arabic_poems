# Streamlit demo of the Arabic poem emotion model.
#   docker build -t poem-emotion .
#   docker run -p 8501:8501 poem-emotion        → http://localhost:8501
FROM python:3.13-slim

WORKDIR /app
COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

# only what prediction needs: code, model, seed lexicon
COPY src/ src/
COPY app/ app/
COPY models/emotion_model.joblib models/model_card.json models/
COPY data/external/arabic_emotion_lexicon_seed.csv data/external/

EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
