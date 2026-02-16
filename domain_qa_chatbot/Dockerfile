FROM python:3.11-slim
WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY evals ./evals
COPY data ./data

RUN pip install --no-cache-dir uv && uv pip install --system .

EXPOSE 8080
ENV PORT=8080
CMD ["python", "-m", "domain_qa_chatbot.app"]
