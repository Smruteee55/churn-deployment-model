# A small official Python image (same Python version as on your laptop)
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

# Install the libraries first. Docker saves this step, so rebuilds are fast.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy only what the API needs: the code and the saved model
COPY src ./src
COPY model ./model

# Do not run as the root user inside the container
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000

# Hosting websites set PORT. On your laptop it uses 8000.
# WORKERS sets how many copies of the API run (default 2).
CMD ["sh", "-c", "exec gunicorn --workers ${WORKERS:-2} --timeout 60 --bind 0.0.0.0:${PORT:-8000} 'churn.api:create_app()'"]