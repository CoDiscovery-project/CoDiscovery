FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /demo
COPY deploy/requirements.lock /tmp/requirements.lock
RUN pip install --no-cache-dir -r /tmp/requirements.lock
COPY backend/app backend/app
COPY backend/prompts backend/prompts
COPY backend/data/demo_history.jsonl backend/data/demo_history.jsonl
COPY ["index.html", "./"]
WORKDIR /demo/backend
USER 65534:65534
EXPOSE 8080
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]
