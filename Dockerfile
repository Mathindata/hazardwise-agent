FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

COPY pyproject.toml README.md ./
COPY hwagent ./hwagent
RUN pip install --no-cache-dir .

COPY fixtures ./fixtures
COPY evals ./evals

# Cached mode by default: the image runs anywhere, no HazardWise data cache needed.
# Choose the model at run time, e.g.
#   docker run -p 8000:8000 -e HW_PROVIDER=anthropic -e ANTHROPIC_API_KEY=... hazardwise-agent
#   docker run -p 8000:8000 -e OLLAMA_BASE_URL=http://host.docker.internal:11434 hazardwise-agent
ENV HW_BACKEND=cached HW_FIXTURES=/app/fixtures/reports HW_PROVIDER=ollama

RUN useradd --create-home app && chown -R app /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "hwagent.api:app", "--host", "0.0.0.0", "--port", "8000"]
